"""排程与校验共用的数据结构和上下文构建（不含排程或校验逻辑本身）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

from pydantic import BaseModel

from travel_agent.memory.requirements import Ledger, collect, effective
from travel_agent.models import CandidatePlace, Fact, HotelChoice, PlanItem, POI, Requirement
from travel_agent.providers.hub import DataHub
from travel_agent.storage.db import Store

# 12:00-13:00 视为午间，不算“下午”（避免上午的安排稍微超过 12 点就被判为占用下午）
PARTS = {"morning": (6 * 60, 12 * 60), "afternoon": (13 * 60, 18 * 60), "evening": (18 * 60, 24 * 60),
         "night": (21 * 60, 24 * 60), "all_day": (0, 24 * 60)}
PART_CN = {"morning": "上午", "afternoon": "下午", "evening": "晚上", "night": "夜间", "all_day": "全天"}
MEAL_WINDOWS = {"lunch": (11 * 60, 14 * 60), "dinner": (17 * 60, 19 * 60 + 30)}   # 允许的开始时间范围
MEAL_CN = {"lunch": "午餐", "dinner": "晚餐"}
DEFAULT_DAY_START, DEFAULT_DAY_END = 9 * 60, 21 * 60 + 30
RELAXED_DAY_END, RELAXED_MAX_VISITS, RELAXED_WALK_M = 20 * 60, 3, 600
STATION_EXIT_MIN, STATION_BUFFER_MIN = 20, 30
DEFAULT_DURATION = {"attraction": 90, "restaurant": 60, "other": 60, "hotel": 0, "transport": 0}
PLACEHOLDER_MEAL_COST, UNKNOWN_MEAL_COST = 40.0, 50.0


def hm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def fmt(m: int) -> str:
    m = max(0, min(int(m), 24 * 60 - 1))
    return f"{m // 60:02d}:{m % 60:02d}"


def overlaps(a0: int, a1: int, b0: int, b1: int) -> bool:
    return min(a1, b1) - max(a0, b0) > 0


class Stop(BaseModel):
    """排程用的地点。未知字段保持 None，由排程器使用默认并标注、由校验器报告“未知”。"""
    place_id: str
    name: str
    category: str = "attraction"
    lat: Optional[float] = None
    lng: Optional[float] = None
    indoor: Optional[bool] = None
    duration_min: int = 60
    duration_known: bool = False
    ticket: Optional[float] = None
    open: Optional[str] = None
    close: Optional[str] = None
    closed_weekdays: list[int] = []
    booking: Optional[dict[str, Any]] = None
    avg_meal_cost: Optional[float] = None
    spicy: Optional[bool] = None
    priority: str = "optional"
    info_status: str = "unverified"
    info_source: str = ""
    pref_part: Optional[str] = None
    meal_slot: Optional[str] = None
    placeholder: bool = False
    # 局部重排时被固定的既有安排
    fixed_start: Optional[int] = None
    source_item: Optional[PlanItem] = None
    notes: list[str] = []


@dataclass
class PlanContext:
    trip_id: str
    city: str
    dates: list[str]
    people: int
    reqs: list[Requirement]
    stops: list[Stop]
    hotels: list[HotelChoice]
    hub: DataHub
    station: Optional[POI] = None
    arrive_time: Optional[str] = None
    return_time: Optional[str] = None
    weather: dict[str, Fact] = field(default_factory=dict)
    # 不能排室外活动的时段：{日期: {时段: 原因}}（来自用户“只排室内”的要求，或降雨等事实）
    blocks: dict[str, dict[str, str]] = field(default_factory=dict)
    intercity: Optional[Fact] = None
    preferred_hotel_id: Optional[str] = None
    excluded: list[tuple[str, str, str]] = field(default_factory=list)  # (place_id, name, 原因)：进入排程前就被排除的
    today: Optional[str] = None
    budget: Optional[float] = None
    # 重排时尽量把地点留在原来的日期与先后顺序，减少无关改动：{place_id: (日期, 原开始分钟)}
    prefer: dict[str, tuple[str, int]] = field(default_factory=dict)

    def weekday(self, d: str) -> int:
        return date.fromisoformat(d).weekday()


def _pref_part(place: CandidatePlace) -> Optional[str]:
    text = " ".join(place.time_hints)
    if any(w in text for w in ("晚上", "夜", "傍晚", "日落")):
        return "evening"
    if any(w in text for w in ("上午", "早上", "清晨")):
        return "morning"
    return None


def stop_from_place(place: CandidatePlace, hub: DataHub) -> Optional[Stop]:
    if place.poi is None:
        return None
    info = hub.place_info(place.poi)
    dur = info["duration_min"]
    s = Stop(place_id=place.place_id, name=place.poi.name if place.category in ("restaurant", "hotel") else place.name,
             category=place.category, lat=place.poi.lat, lng=place.poi.lng, indoor=info["indoor"],
             duration_min=dur or DEFAULT_DURATION.get(place.category, 60), duration_known=bool(dur), ticket=info["ticket"],
             open=info["open"], close=info["close"], closed_weekdays=info["closed_weekdays"] or [], booking=info["booking"],
             avg_meal_cost=info["avg_meal_cost"], spicy=info["spicy"], priority=place.priority if place.priority != "unset" else "optional",
             info_status=info["status"], info_source=info["source"], pref_part=_pref_part(place))
    if not dur:
        s.notes.append("停留时长未知，按默认值估计")
    if info["source"] and info["status"] == "unverified" and info["indoor"] is not None:
        s.notes.append(info["source"])
    # 地图没有票价/人均时，用笔记里的价格线索估算费用，并标明是历史线索
    key = "avg_meal_cost" if place.category == "restaurant" else "ticket"
    if getattr(s, key) is None:
        v = _price_from_hints(place.price_hints, place.category)
        if v is not None:
            setattr(s, key, v)
            s.info_status = "historical_hint"
            s.notes.append(f"费用约 {v:.0f} 元/人，取自笔记里的说法（{place.price_hints[0]}），不是当前价格")
    return s


def _price_from_hints(hints: list[str], category: str) -> Optional[float]:
    import re
    for h in hints:
        if category == "restaurant" and not any(k in h for k in ("人均", "/人", "一碗", "每人")):
            continue
        m = re.search(r"(\d+(?:\.\d+)?)", h)
        if m and 0 < float(m.group(1)) < 2000:
            return float(m.group(1))
    return None


def build_context(store: Store, hub: DataHub, user_id: str, trip_id: str, city: str,
                  extra_blocks: Optional[dict[str, dict[str, str]]] = None, today: Optional[str] = None,
                  preferred_hotel_id: Optional[str] = None, dates: Optional[list[str]] = None) -> PlanContext:
    """每次规划都从存储里读取【完整的】有效要求和候选地点，而不是依赖对话历史。"""
    trip = store.get_trip(trip_id)
    params = trip["params"]
    reqs = Ledger(store, user_id, trip_id).active()
    dates = dates or params.dates()
    ctx = PlanContext(trip_id=trip_id, city=city, dates=dates, people=max(1, params.people), reqs=reqs, stops=[],
                      hotels=hub.hotels(city), hub=hub, station=hub.station(city), today=today,
                      preferred_hotel_id=preferred_hotel_id)
    r = effective(reqs, "arrive_at")
    ctx.arrive_time = (r.params.get("time") if r else None) or params.arrive_time
    r = effective(reqs, "return_by")
    ctx.return_time = (r.params.get("time") if r else None) or params.return_time
    r = effective(reqs, "budget_total")
    ctx.budget = (r.params.get("amount") if r else None) or params.budget_total
    ctx.intercity = hub.intercity(params.origin, city) if params.origin else None

    avoid = {x.params.get("name") for x in collect(reqs, "avoid_place")}
    must = {x.params.get("name") for x in collect(reqs, "must_visit")}
    for p in store.get_places(trip_id):
        if (p.city or "").rstrip("市") != city.rstrip("市") or p.category in ("hotel", "transport"):
            continue
        if p.name in avoid:
            ctx.excluded.append((p.place_id, p.name, "你要求不去这里"))
            continue
        if p.priority == "skip":
            continue
        if p.name in must:
            p.priority = "must"
        s = stop_from_place(p, hub)
        if s is None:
            why = {"ambiguous": "有多家同名店，尚未选择分店", "unmatched": "地图中未找到，位置未知"}.get(p.match_status, "尚未匹配到地图位置")
            ctx.excluded.append((p.place_id, p.name, why + "，无法计算路程"))
            continue
        ctx.stops.append(s)

    for d in dates:
        ctx.weather[d] = hub.weather(city, d)
        for part in ("morning", "afternoon", "evening", "all_day"):
            for rq in collect(reqs, "indoor_only", d, part):
                if (rq.scope_part or "all_day") == part:
                    ctx.blocks.setdefault(d, {})[part] = f"你的要求：{rq.content}"
    for d, parts in (extra_blocks or {}).items():
        for part, why in parts.items():
            ctx.blocks.setdefault(d, {}).setdefault(part, why)
    return ctx
