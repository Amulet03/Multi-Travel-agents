"""SQLite 业务存储。

- 用户长期资料按 user_id；旅行数据按 trip_id 隔离。
- 原始笔记 / OCR 结果 / 提取实体 / 地点匹配 分表保存，便于追溯错误出在哪一层。
- 工作流进度由 LangGraph 的 SqliteSaver 另存（checkpoints.db），不与这里混用。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from travel_agent.config import get_settings
from travel_agent.models import (CandidatePlace, Fact, Itinerary, NoteExtraction, NoteRecord, Requirement,
                                 TripParams, now_iso)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  user_id TEXT PRIMARY KEY, profile_json TEXT NOT NULL DEFAULT '{}', updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS trips (
  trip_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, params_json TEXT NOT NULL DEFAULT '{}',
  city TEXT, timezone TEXT, status TEXT NOT NULL DEFAULT 'planning',
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS notes (
  user_id TEXT NOT NULL, note_key TEXT NOT NULL, json TEXT NOT NULL, updated_at TEXT NOT NULL,
  PRIMARY KEY (user_id, note_key));
CREATE TABLE IF NOT EXISTS trip_notes (
  trip_id TEXT NOT NULL, note_key TEXT NOT NULL, PRIMARY KEY (trip_id, note_key));
CREATE TABLE IF NOT EXISTS import_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT, user_id TEXT, trip_id TEXT, source_url TEXT,
  final_url TEXT, note_key TEXT, status TEXT, reason TEXT, duplicate INTEGER DEFAULT 0, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ocr_results (
  user_id TEXT NOT NULL, note_key TEXT NOT NULL, image_index INTEGER NOT NULL, json TEXT NOT NULL,
  edited_text TEXT, PRIMARY KEY (user_id, note_key, image_index));
CREATE TABLE IF NOT EXISTS extractions (
  user_id TEXT NOT NULL, note_key TEXT NOT NULL, variant TEXT NOT NULL DEFAULT 'joint',
  json TEXT NOT NULL, model TEXT, input_hash TEXT, created_at TEXT NOT NULL,
  PRIMARY KEY (user_id, note_key, variant));
CREATE TABLE IF NOT EXISTS places (
  place_id TEXT PRIMARY KEY, trip_id TEXT NOT NULL, json TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS facts (
  key TEXT PRIMARY KEY, json TEXT NOT NULL, fetched_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS requirements (
  req_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, trip_id TEXT, status TEXT NOT NULL, json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS requirement_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, trip_id TEXT, at TEXT NOT NULL,
  origin_text TEXT, op_json TEXT NOT NULL, result TEXT);
CREATE TABLE IF NOT EXISTS itineraries (
  trip_id TEXT NOT NULL, version INTEGER NOT NULL, json TEXT NOT NULL, change_reason TEXT,
  diff_json TEXT, created_at TEXT NOT NULL, PRIMARY KEY (trip_id, version));
CREATE TABLE IF NOT EXISTS drafts (
  draft_id TEXT PRIMARY KEY, trip_id TEXT NOT NULL, base_version INTEGER, json TEXT NOT NULL,
  diff_json TEXT, reason TEXT, origin TEXT, status TEXT NOT NULL DEFAULT 'pending', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS scheduled_events (
  event_key TEXT PRIMARY KEY, trip_id TEXT NOT NULL, check_date TEXT NOT NULL, target_date TEXT NOT NULL,
  trigger TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
  base_version INTEGER, result_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS call_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT, kind TEXT, name TEXT, ok INTEGER, elapsed_s REAL,
  tokens_in INTEGER, tokens_out INTEGER, detail TEXT, at TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else get_settings().db_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=15)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._conn() as c:
            return c.execute(sql, args).fetchall()

    def _x(self, sql: str, args: tuple = ()) -> int:
        with self._conn() as c:
            cur = c.execute(sql, args)
            return cur.rowcount

    # ---------------------------------------------------------------- 用户长期资料
    def get_profile(self, user_id: str) -> dict[str, Any]:
        r = self._q("SELECT profile_json FROM users WHERE user_id=?", (user_id,))
        return json.loads(r[0]["profile_json"]) if r else {}

    def save_profile(self, user_id: str, profile: dict[str, Any]) -> None:
        self._x("INSERT INTO users(user_id, profile_json, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET profile_json=excluded.profile_json, updated_at=excluded.updated_at",
                (user_id, json.dumps(profile, ensure_ascii=False), now_iso()))

    # ---------------------------------------------------------------- 旅行
    def create_trip(self, trip_id: str, user_id: str, params: Optional[TripParams] = None) -> None:
        t = now_iso()
        self._x("INSERT OR IGNORE INTO trips(trip_id,user_id,params_json,created_at,updated_at) VALUES(?,?,?,?,?)",
                (trip_id, user_id, (params or TripParams()).model_dump_json(), t, t))
        if not self._q("SELECT 1 FROM users WHERE user_id=?", (user_id,)):
            self.save_profile(user_id, {})

    def get_trip(self, trip_id: str) -> Optional[dict[str, Any]]:
        r = self._q("SELECT * FROM trips WHERE trip_id=?", (trip_id,))
        if not r:
            return None
        d = dict(r[0])
        d["params"] = TripParams.model_validate_json(d.pop("params_json"))
        return d

    def update_trip(self, trip_id: str, **fields: Any) -> None:
        if "params" in fields:
            fields["params_json"] = fields.pop("params").model_dump_json()
        fields["updated_at"] = now_iso()
        cols = ", ".join(f"{k}=?" for k in fields)
        self._x(f"UPDATE trips SET {cols} WHERE trip_id=?", (*fields.values(), trip_id))

    def list_trips(self, user_id: Optional[str] = None, status: Optional[str] = None) -> list[dict[str, Any]]:
        sql, args = "SELECT trip_id FROM trips WHERE 1=1", []
        if user_id:
            sql += " AND user_id=?"; args.append(user_id)
        if status:
            sql += " AND status=?"; args.append(status)
        return [self.get_trip(r["trip_id"]) for r in self._q(sql + " ORDER BY created_at", tuple(args))]

    # ---------------------------------------------------------------- 笔记 / OCR / 提取
    def get_note(self, user_id: str, note_key: str) -> Optional[NoteRecord]:
        r = self._q("SELECT json FROM notes WHERE user_id=? AND note_key=?", (user_id, note_key))
        return NoteRecord.model_validate_json(r[0]["json"]) if r else None

    def save_note(self, user_id: str, note: NoteRecord, trip_id: Optional[str] = None) -> None:
        self._x("INSERT INTO notes(user_id,note_key,json,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(user_id,note_key) DO UPDATE SET json=excluded.json, updated_at=excluded.updated_at",
                (user_id, note.note_key, note.model_dump_json(), now_iso()))
        if trip_id:
            self._x("INSERT OR IGNORE INTO trip_notes(trip_id,note_key) VALUES(?,?)", (trip_id, note.note_key))

    def trip_notes(self, user_id: str, trip_id: str) -> list[NoteRecord]:
        rows = self._q("SELECT n.json FROM trip_notes t JOIN notes n ON n.note_key=t.note_key AND n.user_id=? "
                       "WHERE t.trip_id=? ORDER BY n.updated_at", (user_id, trip_id))
        return [NoteRecord.model_validate_json(r["json"]) for r in rows]

    def log_import(self, **kw: Any) -> None:
        kw.setdefault("at", now_iso())
        cols = ",".join(kw)
        self._x(f"INSERT INTO import_log({cols}) VALUES({','.join('?' * len(kw))})", tuple(kw.values()))

    def import_log(self, trip_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._q("SELECT * FROM import_log WHERE trip_id=? ORDER BY id", (trip_id,))]

    def save_ocr(self, user_id: str, note_key: str, image_index: int, result_json: str) -> None:
        self._x("INSERT INTO ocr_results(user_id,note_key,image_index,json) VALUES(?,?,?,?) "
                "ON CONFLICT(user_id,note_key,image_index) DO UPDATE SET json=excluded.json",
                (user_id, note_key, image_index, result_json))

    def set_ocr_edit(self, user_id: str, note_key: str, image_index: int, text: Optional[str]) -> None:
        self._x("UPDATE ocr_results SET edited_text=? WHERE user_id=? AND note_key=? AND image_index=?",
                (text, user_id, note_key, image_index))

    def get_ocr(self, user_id: str, note_key: str) -> list[dict[str, Any]]:
        rows = self._q("SELECT image_index, json, edited_text FROM ocr_results WHERE user_id=? AND note_key=? ORDER BY image_index",
                       (user_id, note_key))
        return [{"image_index": r["image_index"], "result": json.loads(r["json"]), "edited_text": r["edited_text"]} for r in rows]

    def save_extraction(self, user_id: str, note_key: str, ext: NoteExtraction, model: str, input_hash: str,
                        variant: str = "joint") -> None:
        self._x("INSERT INTO extractions(user_id,note_key,variant,json,model,input_hash,created_at) VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(user_id,note_key,variant) DO UPDATE SET json=excluded.json, model=excluded.model, "
                "input_hash=excluded.input_hash, created_at=excluded.created_at",
                (user_id, note_key, variant, ext.model_dump_json(), model, input_hash, now_iso()))

    def get_extraction(self, user_id: str, note_key: str, variant: str = "joint") -> Optional[dict[str, Any]]:
        r = self._q("SELECT json, model, input_hash, created_at FROM extractions WHERE user_id=? AND note_key=? AND variant=?",
                    (user_id, note_key, variant))
        if not r:
            return None
        return {"extraction": NoteExtraction.model_validate_json(r[0]["json"]), "model": r[0]["model"],
                "input_hash": r[0]["input_hash"], "created_at": r[0]["created_at"]}

    # ---------------------------------------------------------------- 候选地点
    def save_place(self, trip_id: str, place: CandidatePlace) -> None:
        self._x("INSERT INTO places(place_id,trip_id,json,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(place_id) DO UPDATE SET json=excluded.json, updated_at=excluded.updated_at",
                (place.place_id, trip_id, place.model_dump_json(), now_iso()))

    def get_places(self, trip_id: str) -> list[CandidatePlace]:
        return [CandidatePlace.model_validate_json(r["json"])
                for r in self._q("SELECT json FROM places WHERE trip_id=? ORDER BY rowid", (trip_id,))]

    def get_place(self, place_id: str) -> Optional[CandidatePlace]:
        r = self._q("SELECT json FROM places WHERE place_id=?", (place_id,))
        return CandidatePlace.model_validate_json(r[0]["json"]) if r else None

    def delete_place(self, place_id: str) -> None:
        self._x("DELETE FROM places WHERE place_id=?", (place_id,))

    # ---------------------------------------------------------------- 外部事实
    def put_fact(self, fact: Fact) -> None:
        self._x("INSERT INTO facts(key,json,fetched_at) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET "
                "json=excluded.json, fetched_at=excluded.fetched_at", (fact.key, fact.model_dump_json(), fact.fetched_at))

    def get_fact(self, key: str) -> Optional[Fact]:
        r = self._q("SELECT json FROM facts WHERE key=?", (key,))
        return Fact.model_validate_json(r[0]["json"]) if r else None

    def facts_like(self, prefix: str) -> list[Fact]:
        return [Fact.model_validate_json(r["json"]) for r in self._q("SELECT json FROM facts WHERE key LIKE ?", (prefix + "%",))]

    # ---------------------------------------------------------------- 要求账本
    def save_requirement(self, req: Requirement) -> None:
        self._x("INSERT INTO requirements(req_id,user_id,trip_id,status,json) VALUES(?,?,?,?,?) "
                "ON CONFLICT(req_id) DO UPDATE SET status=excluded.status, json=excluded.json",
                (req.req_id, req.user_id, req.trip_id, req.status, req.model_dump_json()))

    def get_requirement(self, req_id: str) -> Optional[Requirement]:
        r = self._q("SELECT json FROM requirements WHERE req_id=?", (req_id,))
        return Requirement.model_validate_json(r[0]["json"]) if r else None

    def list_requirements(self, user_id: str, trip_id: Optional[str], include_inactive: bool = False) -> list[Requirement]:
        """长期要求（trip_id 为空）+ 本次旅行的要求。"""
        rows = self._q("SELECT json FROM requirements WHERE user_id=? AND (trip_id IS NULL OR trip_id=?) ORDER BY rowid",
                       (user_id, trip_id))
        reqs = [Requirement.model_validate_json(r["json"]) for r in rows]
        return reqs if include_inactive else [r for r in reqs if r.status == "active"]

    def log_requirement_event(self, user_id: str, trip_id: Optional[str], origin_text: str, op: dict[str, Any], result: str) -> None:
        self._x("INSERT INTO requirement_events(user_id,trip_id,at,origin_text,op_json,result) VALUES(?,?,?,?,?,?)",
                (user_id, trip_id, now_iso(), origin_text, json.dumps(op, ensure_ascii=False), result))

    def requirement_events(self, user_id: str, trip_id: Optional[str]) -> list[dict[str, Any]]:
        return [dict(r) for r in self._q("SELECT * FROM requirement_events WHERE user_id=? AND (trip_id IS NULL OR trip_id=?) ORDER BY id",
                                         (user_id, trip_id))]

    # ---------------------------------------------------------------- 行程版本
    def current_version(self, trip_id: str) -> int:
        r = self._q("SELECT MAX(version) AS v FROM itineraries WHERE trip_id=?", (trip_id,))
        return int(r[0]["v"] or 0)

    def get_itinerary(self, trip_id: str, version: Optional[int] = None) -> Optional[Itinerary]:
        v = version if version is not None else self.current_version(trip_id)
        r = self._q("SELECT json FROM itineraries WHERE trip_id=? AND version=?", (trip_id, v))
        return Itinerary.model_validate_json(r[0]["json"]) if r else None

    def list_versions(self, trip_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._q("SELECT version, change_reason, diff_json, created_at FROM itineraries WHERE trip_id=? ORDER BY version", (trip_id,))]

    def commit_itinerary(self, itin: Itinerary, expected_base: Optional[int], diff_json: Optional[str] = None) -> tuple[bool, int, str]:
        """把草案保存为新的已确认版本。

        并发保护：草案生成时记录了 base_version；若此时库里的最新版本已不是它，
        说明期间有更新的修改被确认，旧草案不得覆盖（返回 False）。
        """
        with self._conn() as c:
            cur = int(c.execute("SELECT MAX(version) AS v FROM itineraries WHERE trip_id=?", (itin.trip_id,)).fetchone()["v"] or 0)
            if expected_base is not None and cur != expected_base:
                return False, cur, f"草案基于版本 v{expected_base}，但当前已是 v{cur}：旧草案已过期，未覆盖新版本。"
            new_v = cur + 1
            saved = itin.model_copy(update={"version": new_v, "status": "confirmed", "base_version": cur, "created_at": now_iso()})
            c.execute("INSERT INTO itineraries(trip_id,version,json,change_reason,diff_json,created_at) VALUES(?,?,?,?,?,?)",
                      (itin.trip_id, new_v, saved.model_dump_json(), itin.change_reason, diff_json, saved.created_at))
            return True, new_v, ""

    def save_draft(self, draft_id: str, itin: Itinerary, diff_json: Optional[str], reason: str, origin: str) -> None:
        self._x("INSERT INTO drafts(draft_id,trip_id,base_version,json,diff_json,reason,origin,status,created_at) "
                "VALUES(?,?,?,?,?,?,?,'pending',?) ON CONFLICT(draft_id) DO UPDATE SET json=excluded.json, "
                "diff_json=excluded.diff_json, reason=excluded.reason, base_version=excluded.base_version",
                (draft_id, itin.trip_id, itin.base_version, itin.model_dump_json(), diff_json, reason, origin, now_iso()))

    def set_draft_status(self, draft_id: str, status: str) -> None:
        self._x("UPDATE drafts SET status=? WHERE draft_id=?", (status, draft_id))

    def get_draft(self, draft_id: str) -> Optional[dict[str, Any]]:
        r = self._q("SELECT * FROM drafts WHERE draft_id=?", (draft_id,))
        if not r:
            return None
        d = dict(r[0])
        d["itinerary"] = Itinerary.model_validate_json(d.pop("json"))
        return d

    def pending_drafts(self, trip_id: str) -> list[dict[str, Any]]:
        return [self.get_draft(r["draft_id"]) for r in
                self._q("SELECT draft_id FROM drafts WHERE trip_id=? AND status='pending' ORDER BY created_at", (trip_id,))]

    # ---------------------------------------------------------------- 定时事件
    def claim_scheduled_event(self, event_key: str, trip_id: str, check_date: str, target_date: str, trigger: str,
                              base_version: int, max_attempts: int = 3) -> tuple[bool, str]:
        """去重 + 有限重试。返回 (是否可以执行, 说明)。"""
        with self._conn() as c:
            row = c.execute("SELECT status, attempts FROM scheduled_events WHERE event_key=?", (event_key,)).fetchone()
            t = now_iso()
            if row is None:
                c.execute("INSERT INTO scheduled_events(event_key,trip_id,check_date,target_date,trigger,status,attempts,base_version,created_at,updated_at) "
                          "VALUES(?,?,?,?,?,'running',1,?,?,?)", (event_key, trip_id, check_date, target_date, trigger, base_version, t, t))
                return True, "first_run"
            if row["status"] in ("done_no_change", "done_draft", "done_conflict", "stale", "running"):
                return False, f"duplicate:{row['status']}"
            if row["attempts"] >= max_attempts:
                return False, "max_attempts_reached"
            c.execute("UPDATE scheduled_events SET status='running', attempts=attempts+1, base_version=?, updated_at=? WHERE event_key=?",
                      (base_version, t, event_key))
            return True, f"retry:{row['attempts'] + 1}"

    def finish_scheduled_event(self, event_key: str, status: str, result: dict[str, Any]) -> None:
        self._x("UPDATE scheduled_events SET status=?, result_json=?, updated_at=? WHERE event_key=?",
                (status, json.dumps(result, ensure_ascii=False), now_iso(), event_key))

    def scheduled_events(self, trip_id: str) -> list[dict[str, Any]]:
        out = []
        for r in self._q("SELECT * FROM scheduled_events WHERE trip_id=? ORDER BY created_at", (trip_id,)):
            d = dict(r)
            d["result"] = json.loads(d.pop("result_json") or "{}")
            out.append(d)
        return out

    # ---------------------------------------------------------------- 调用开销
    def log_call(self, trace_id: str, kind: str, name: str, ok: bool, elapsed_s: float, tokens_in: int = 0,
                 tokens_out: int = 0, detail: str = "") -> None:
        self._x("INSERT INTO call_log(trace_id,kind,name,ok,elapsed_s,tokens_in,tokens_out,detail,at) VALUES(?,?,?,?,?,?,?,?,?)",
                (trace_id, kind, name, int(ok), round(elapsed_s, 3), tokens_in, tokens_out, detail[:300], now_iso()))

    def call_stats(self, trace_id: Optional[str] = None) -> list[dict[str, Any]]:
        sql = ("SELECT kind, name, COUNT(*) AS calls, SUM(ok) AS ok, ROUND(SUM(elapsed_s),2) AS total_s, "
               "SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out FROM call_log")
        args: tuple = ()
        if trace_id:
            sql += " WHERE trace_id=?"; args = (trace_id,)
        return [dict(r) for r in self._q(sql + " GROUP BY kind, name ORDER BY kind, name", args)]


_store: Optional[Store] = None


def get_store() -> Store:
    global _store
    if _store is None or _store.path != get_settings().db_path:
        _store = Store()
    return _store
