"""演示数据入口：载入自编合成笔记（明确标注，不冒充真实联网结果）。"""
from __future__ import annotations

import json

from travel_agent.config import PROJECT_ROOT
from travel_agent.ingest.pipeline import ImportResult, process_note
from travel_agent.models import ImageRef, NoteRecord
from travel_agent.providers.hub import DataHub
from travel_agent.storage.db import Store

NOTES_DIR = PROJECT_ROOT / "demo_data" / "notes"
DEMO_NOTE_KEYS = ["demo_datong_route", "demo_datong_food", "demo_datong_food2", "demo_tianjin", "demo_luoyang", "demo_blurry"]
# 演示时用户勾选的“必去 / 可选”（笔记推荐不等于必去，所以这里是显式的用户选择）
DEMO_PRIORITIES = {"云冈石窟": "must", "华严寺": "optional", "凤临阁": "must", "大同古城墙": "optional", "善化寺": "optional",
                   "九龙壁": "optional", "鼓楼东街夜市": "optional", "大同市博物馆": "optional", "龙聚祥": "optional",
                   "老街麻辣兔头": "optional", "凯鸽酒楼": "optional", "东方削面": "optional",
                   "五大道": "must", "瓷房子": "optional", "意式风情区": "optional", "天津之眼": "must", "耳朵眼炸糕": "optional",
                   "狗不理": "skip", "龙门石窟": "must", "洛阳博物馆": "must", "洛邑古城": "optional", "白马寺": "optional", "真不同": "optional"}


def load_demo_note(key: str) -> NoteRecord:
    d = json.loads((NOTES_DIR / f"{key}.json").read_text(encoding="utf-8"))
    imgs = [ImageRef(index=i, local_path=str(NOTES_DIR / name), status="uploaded") for i, name in enumerate(d["images"], start=1)]
    return NoteRecord(note_key=d["note_key"], source_url="", final_url="", status="manual", reason="演示样本：自编合成笔记（非真实小红书内容）",
                      title=d["title"], body=d["body"], images=imgs, origin="manual")


def import_demo_notes(store: Store, hub: DataHub, user_id: str, trip_id: str, keys: list[str] | None = None,
                      trace_id: str = "") -> list[ImportResult]:
    out = []
    for key in keys or DEMO_NOTE_KEYS:
        note = load_demo_note(key)
        store.save_note(user_id, note, trip_id)
        store.log_import(trace_id=trace_id, user_id=user_id, trip_id=trip_id, source_url="demo:" + key, final_url="", note_key=key,
                         status="manual", reason=note.reason)
        out.append(process_note(store, hub, user_id, trip_id, note, trace_id))
    return out


def apply_demo_priorities(store: Store, trip_id: str) -> None:
    for p in store.get_places(trip_id):
        if p.name in DEMO_PRIORITIES:
            p.priority = DEMO_PRIORITIES[p.name]  # type: ignore[assignment]
            store.save_place(trip_id, p)
