"""应用服务层：界面、命令行、调度器和测试都通过它驱动同一个 LangGraph 工作流。

- thread_id = trip_id：每个旅行一条独立的工作流线程，进度保存在 SQLite 检查点里。
- 业务数据（笔记、地点、要求、行程版本）在业务库里，按 user_id / trip_id 隔离。
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Optional

from langgraph.types import Command

from travel_agent import demo
from travel_agent.graph.workflow import build_graph, open_checkpointer
from travel_agent.ingest import pipeline
from travel_agent.ingest.places import choose_poi, dedupe_by_poi, match_place
from travel_agent.memory.requirements import Ledger
from travel_agent.models import CandidatePlace, Itinerary, TripParams, new_id
from travel_agent.providers.hub import DataHub
from travel_agent.scheduler import nightly
from travel_agent.storage.db import Store, get_store

log = logging.getLogger(__name__)


class TripService:
    def __init__(self, store: Optional[Store] = None, checkpointer=None):
        self.store = store or get_store()
        self.checkpointer = checkpointer or open_checkpointer()
        self.graph = build_graph(self.checkpointer)

    # ------------------------------------------------------------ 基础
    def hub(self, trace_id: str = "") -> DataHub:
        return DataHub(self.store, trace_id=trace_id)

    def create_trip(self, user_id: str, params: Optional[TripParams] = None, trip_id: Optional[str] = None) -> str:
        trip_id = trip_id or new_id("trip")
        self.store.create_trip(trip_id, user_id, params)
        return trip_id

    def set_params(self, trip_id: str, params: TripParams) -> None:
        self.store.update_trip(trip_id, params=params)

    def _cfg(self, trip_id: str) -> dict:
        return {"configurable": {"thread_id": trip_id}}

    def _user(self, trip_id: str) -> str:
        trip = self.store.get_trip(trip_id)
        if trip is None:
            raise KeyError(f"没有这个旅行：{trip_id}")
        return trip["user_id"]

    # ------------------------------------------------------------ 工作流
    def pending(self, trip_id: str) -> Optional[dict[str, Any]]:
        """当前是否停在等待用户决定的中断点（选城 / 确认草案）。重启进程后同样可查。"""
        snap = self.graph.get_state(self._cfg(trip_id))
        for task in snap.tasks or ():
            for it in task.interrupts or ():
                return dict(it.value)
        return None

    def state(self, trip_id: str) -> dict[str, Any]:
        return dict(self.graph.get_state(self._cfg(trip_id)).values or {})

    def _result(self, trip_id: str, trace_id: str) -> dict[str, Any]:
        st = self.state(trip_id)
        return {"trip_id": trip_id, "trace_id": trace_id, "pending": self.pending(trip_id), "outcome": st.get("outcome") or {},
                "log": st.get("log", []), "city_options": st.get("city_options", []), "intent": st.get("intent")}

    def send(self, trip_id: str, event: dict[str, Any]) -> dict[str, Any]:
        """提交一个新事件（推荐城市 / 规划 / 反馈 / 定时复核）。若有未处理的中断，它会被新事件取代。"""
        trace_id = uuid.uuid4().hex[:12]
        user_id = self._user(trip_id)
        prev = self.state(trip_id)
        if self.pending(trip_id) and prev.get("draft_id"):
            self.store.set_draft_status(prev["draft_id"], "superseded")
        log.info("event trace=%s trip=%s type=%s", trace_id, trip_id, event.get("type"))
        self.graph.invoke({"user_id": user_id, "trip_id": trip_id, "trace_id": trace_id, "event": event}, self._cfg(trip_id))
        return self._result(trip_id, trace_id)

    def resume(self, trip_id: str, value: dict[str, Any]) -> dict[str, Any]:
        """对中断点作答后继续原任务（不会从头重跑、不会重新导入笔记）。"""
        if not self.pending(trip_id):
            raise RuntimeError("当前没有等待确认的事项")
        self.graph.invoke(Command(resume=value), self._cfg(trip_id))
        return self._result(trip_id, self.state(trip_id).get("trace_id", ""))

    # 便捷封装
    def recommend(self, trip_id: str, text: str = "", today: Optional[str] = None) -> dict[str, Any]:
        return self.send(trip_id, {"type": "recommend", "text": text, "today": today})

    def plan_city(self, trip_id: str, city: str, today: Optional[str] = None, preferred_hotel_id: Optional[str] = None) -> dict[str, Any]:
        return self.send(trip_id, {"type": "plan", "city": city, "today": today, "preferred_hotel_id": preferred_hotel_id})

    def feedback(self, trip_id: str, text: str, today: Optional[str] = None) -> dict[str, Any]:
        if (p := self.pending(trip_id)) and p.get("kind") == "confirm_plan":
            return self.resume(trip_id, {"action": "modify", "text": text})
        return self.send(trip_id, {"type": "feedback", "text": text, "today": today})

    def choose_city(self, trip_id: str, city: str) -> dict[str, Any]:
        return self.resume(trip_id, {"city": city})

    def confirm(self, trip_id: str) -> dict[str, Any]:
        return self.resume(trip_id, {"action": "confirm"})

    def reject(self, trip_id: str) -> dict[str, Any]:
        return self.resume(trip_id, {"action": "reject"})

    # ------------------------------------------------------------ 笔记与地点
    def import_links(self, trip_id: str, text: str) -> list[pipeline.ImportResult]:
        trace_id = uuid.uuid4().hex[:12]
        return pipeline.import_text(self.store, self.hub(trace_id), self._user(trip_id), trip_id, text, trace_id)

    def import_manual(self, trip_id: str, text: str = "", title: str = "", image_paths: Optional[list[str]] = None) -> pipeline.ImportResult:
        return pipeline.import_manual(self.store, self.hub(), self._user(trip_id), trip_id, text, title, image_paths)

    def supplement(self, trip_id: str, note_key: str, text: str = "", image_paths: Optional[list[str]] = None) -> pipeline.ImportResult:
        return pipeline.supplement(self.store, self.hub(), self._user(trip_id), trip_id, note_key, text, image_paths)

    def import_demo(self, trip_id: str, with_priorities: bool = False) -> list[pipeline.ImportResult]:
        out = demo.import_demo_notes(self.store, self.hub(), self._user(trip_id), trip_id)
        if with_priorities:
            demo.apply_demo_priorities(self.store, trip_id)
        return out

    def places(self, trip_id: str) -> list[CandidatePlace]:
        return self.store.get_places(trip_id)

    def set_priority(self, place_id: str, priority: str) -> None:
        p = self.store.get_place(place_id)
        p.priority = priority  # type: ignore[assignment]
        self.store.save_place(self._trip_of(place_id), p)

    def _trip_of(self, place_id: str) -> str:
        return self.store._q("SELECT trip_id FROM places WHERE place_id=?", (place_id,))[0]["trip_id"]

    def select_branch(self, place_id: str, poi_id: str) -> None:
        """用户为歧义地点选择分店；若因此与另一条收藏指向同一 POI，则合并并保留全部来源。"""
        trip_id = self._trip_of(place_id)
        p = choose_poi(self.store.get_place(place_id), poi_id)
        self.store.save_place(trip_id, p)
        places, removed = dedupe_by_poi(self.store.get_places(trip_id))
        for pid in removed:
            self.store.delete_place(pid)
        for x in places:
            self.store.save_place(trip_id, x)

    def add_place(self, trip_id: str, name: str, city: str, category: str = "attraction", priority: str = "optional") -> CandidatePlace:
        """手动添加地点（模型不可用或笔记里没有时）。同样要经过地图匹配。"""
        p = match_place(CandidatePlace(name=name, city=city, category=category, priority=priority), self.hub())  # type: ignore[arg-type]
        p.match_note = "用户手动添加；" + p.match_note
        self.store.save_place(trip_id, p)
        return p

    # ------------------------------------------------------------ 行程与要求
    def itinerary(self, trip_id: str, version: Optional[int] = None) -> Optional[Itinerary]:
        return self.store.get_itinerary(trip_id, version)

    def ledger(self, trip_id: str) -> Ledger:
        return Ledger(self.store, self._user(trip_id), trip_id)

    def mark_reserved(self, trip_id: str, item_id: str, slot_start: Optional[str] = None, slot_end: Optional[str] = None) -> bool:
        """用户登记“这项我已预约”（系统不代订）。直接更新正式行程中的该项并锁定。"""
        itin = self.store.get_itinerary(trip_id)
        if itin is None:
            return False
        for _, it in itin.all_items():
            if it.item_id == item_id:
                it.booking.status, it.locked = "reserved", True
                it.booking.slot_start, it.booking.slot_end = slot_start or it.start, slot_end or it.end
                self.store._x("UPDATE itineraries SET json=? WHERE trip_id=? AND version=?", (itin.model_dump_json(), trip_id, itin.version))
                return True
        return False

    def set_packed(self, trip_id: str, items: list[str]) -> None:
        user_id = self._user(trip_id)
        prof = self.store.get_profile(user_id)
        prof.setdefault("packed", {})[trip_id] = items
        self.store.save_profile(user_id, prof)

    # ------------------------------------------------------------ 21:00 复核（真实调度与“模拟”按钮共用）
    def nightly_check(self, trip_id: str, now: Optional[datetime] = None, trigger: str = "scheduled") -> dict[str, Any]:
        trip = self.store.get_trip(trip_id)
        itin = self.store.get_itinerary(trip_id)
        due = nightly.due_check(trip, itin, now)
        if due is None:
            return {"trip_id": trip_id, "status": "not_due", "message": "当前不需要复核（不是有效旅行、未到当地 21:00，或次日不在行程内）。"}
        check_day, target = due
        key = f"{trip_id}|{check_day}"
        ok, why = self.store.claim_scheduled_event(key, trip_id, check_day, target, trigger, itin.version)
        if not ok:
            return {"trip_id": trip_id, "status": "duplicate", "event_key": key, "message": f"{check_day} 的复核已执行过（{why}），不重复修改。"}
        if self.pending(trip_id):
            self.store.finish_scheduled_event(key, "deferred", {"reason": "用户有待确认的事项，稍后重试"})
            return {"trip_id": trip_id, "status": "deferred", "event_key": key, "message": "你有尚未确认的草案或选择，复核已顺延（稍后重试）。"}
        try:
            res = self.send(trip_id, {"type": "scheduled_check", "target_date": target, "today": check_day, "base_version": itin.version,
                                      "event_key": key, "trigger": trigger})
        except Exception as e:  # 记录失败，下次唤醒时有限重试
            log.exception("21:00 复核失败 trip=%s", trip_id)
            self.store.finish_scheduled_event(key, "failed", {"error": f"{type(e).__name__}: {e}"})
            return {"trip_id": trip_id, "status": "failed", "event_key": key, "message": f"复核失败，已记录并将重试：{type(e).__name__}"}
        st = res["outcome"].get("status")
        status = {"no_change": "done_no_change", "awaiting_confirm": "done_draft", "stale": "stale", "conflict": "done_conflict"}.get(st, "failed")
        self.store.finish_scheduled_event(key, status, {"outcome": st, "checks": res["outcome"].get("checks", []), "trigger": trigger,
                                                        "draft_id": res["outcome"].get("draft_id"), "base_version": itin.version})
        return {**res, "status": status, "event_key": key, "target_date": target, "trigger": trigger,
                "message": res["outcome"].get("message", "")}
