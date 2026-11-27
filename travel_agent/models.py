"""领域数据模型（Pydantic）。

分层：原始笔记 → OCR 结果（见 ingest/ocr.py）→ 提取实体 → 候选地点（含地图匹配）
      → 外部事实 → 有效要求 → 行程（草案 / 已确认 / 历史版本）。
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


# --------------------------------------------------------------------------- 笔记
FetchStatus = Literal["success", "partial", "login_required", "gone", "failed", "manual"]


class ImageRef(BaseModel):
    index: int
    url: str = ""
    local_path: str = ""
    sha256: str = ""
    status: Literal["downloaded", "failed", "uploaded", "pending"] = "pending"
    error: str = ""
    width: int = 0
    height: int = 0


class NoteRecord(BaseModel):
    note_key: str = Field(description="去重键：小红书 note_id，或手工内容的哈希")
    source_url: str = ""
    final_url: str = ""
    fetched_at: str = Field(default_factory=now_iso)
    status: FetchStatus = "failed"
    reason: str = ""
    title: str = ""
    body: str = ""
    published_at: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    note_type: str = ""
    images: list[ImageRef] = Field(default_factory=list)
    origin: Literal["link", "manual"] = "link"
    manual_supplement: bool = False

    @property
    def has_content(self) -> bool:
        return bool(self.title.strip() or self.body.strip() or any(i.status in ("downloaded", "uploaded") for i in self.images))


# --------------------------------------------------------------------------- 提取
PlaceCategory = Literal["attraction", "restaurant", "hotel", "transport", "other"]


class Evidence(BaseModel):
    source: Literal["title", "body", "image"]
    image_index: Optional[int] = Field(default=None, description="source=image 时的图片编号")
    quote: str = Field(description="原文片段，必须能在对应来源中找到")
    verified: Optional[bool] = Field(default=None, description="程序核对 quote 是否出现在来源文本中")


class Dish(BaseModel):
    name: str
    price_hint: Optional[str] = None


class ExtractedPlace(BaseModel):
    name: str
    category: PlaceCategory
    city: Optional[str] = None
    branch: Optional[str] = Field(default=None, description="分店名，如“迎泽街店”；原文没有则为空")
    address_hint: Optional[str] = None
    dishes: list[Dish] = Field(default_factory=list)
    price_hint: Optional[str] = Field(default=None, description="门票/人均等价格线索，保留原文说法")
    season_hint: Optional[str] = None
    time_hint: Optional[str] = Field(default=None, description="推荐时段/日期线索")
    duration_hint: Optional[str] = None
    conditions: list[str] = Field(default_factory=list, description="预约、营业、交通等条件性描述")
    sentiment: Optional[Literal["recommended", "not_recommended", "neutral"]] = None
    evidence: list[Evidence] = Field(default_factory=list)
    uncertain: list[str] = Field(default_factory=list, description="待确认事项，如菜品归属不明确")


class NoteExtraction(BaseModel):
    cities: list[str] = Field(default_factory=list)
    places: list[ExtractedPlace] = Field(default_factory=list)
    pending: list[str] = Field(default_factory=list, description="笔记级待确认事项")


# --------------------------------------------------------------------------- 地点与 POI
class POI(BaseModel):
    poi_id: str
    name: str
    city: str = ""
    district: str = ""
    address: str = ""
    lat: float
    lng: float
    type: str = ""
    provider: str = ""
    fetched_at: str = Field(default_factory=now_iso)


class PlaceSource(BaseModel):
    note_key: str
    note_title: str = ""
    evidence: list[Evidence] = Field(default_factory=list)
    extracted: dict[str, Any] = Field(default_factory=dict)


MatchStatus = Literal["matched", "ambiguous", "unmatched", "user_selected", "not_tried"]
Priority = Literal["must", "optional", "skip", "unset"]


class CandidatePlace(BaseModel):
    place_id: str = Field(default_factory=lambda: new_id("pl"))
    name: str
    category: PlaceCategory = "other"
    city: Optional[str] = None
    city_candidates: list[str] = Field(default_factory=list, description="笔记涉及多个城市且该地点未写明城市时的候选城市")
    branch: Optional[str] = None
    address_hint: Optional[str] = None
    dishes: list[Dish] = Field(default_factory=list)
    price_hints: list[str] = Field(default_factory=list)
    time_hints: list[str] = Field(default_factory=list)
    duration_hints: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    uncertain: list[str] = Field(default_factory=list)
    not_recommended: bool = False
    sources: list[PlaceSource] = Field(default_factory=list)
    match_status: MatchStatus = "not_tried"
    poi: Optional[POI] = None
    poi_candidates: list[POI] = Field(default_factory=list)
    match_note: str = ""
    # 用户意愿：笔记推荐 ≠ 必去。默认 unset，由用户在界面选择。
    priority: Priority = "unset"


# --------------------------------------------------------------------------- 外部事实
FactStatus = Literal["confirmed", "unverified", "historical_hint", "seasonal", "estimated", "demo", "invalid"]


class Fact(BaseModel):
    """一条外部事实：必须带来源、查询时间、适用日期与确认状态。"""
    key: str = Field(description="如 weather:大同:2026-12-05 / hours:<place_id> / route:a->b:walk")
    value: Any = None
    source: str = ""
    fetched_at: str = Field(default_factory=now_iso)
    applies_to: Optional[str] = Field(default=None, description="适用日期或日期范围")
    status: FactStatus = "unverified"
    ttl_hours: Optional[float] = None
    note: str = ""

    def is_fresh(self, now: Optional[datetime] = None) -> bool:
        if self.ttl_hours is None:
            return True
        now = now or datetime.now(timezone.utc)
        return (now - datetime.fromisoformat(self.fetched_at)).total_seconds() < self.ttl_hours * 3600


# --------------------------------------------------------------------------- 要求
Scope = Literal["long_term", "trip", "day", "segment"]
Strength = Literal["hard", "soft"]
ReqSource = Literal["user_explicit", "system_inferred", "note_hint"]
DayPart = Literal["morning", "afternoon", "evening", "night", "all_day"]

# 结构化的要求类别；params 的含义由 kind 决定（见 memory/requirements.py）。
ReqKind = Literal[
    "diet_avoid",        # params: {"items": ["辣"]}
    "budget_total",      # params: {"amount": 3000}
    "hotel_price_max",   # params: {"amount": 400}  每晚
    "walking_limit_km",  # params: {"km": 8}       每天
    "pace_relaxed",      # params: {}              少走点/轻松些（不凭空设定公里数）
    "return_by",         # params: {"time": "18:30", "station": "大同南站"}
    "arrive_at",         # params: {"time": "10:06", "station": "大同南站"}
    "indoor_only",       # params: {}              某天某时段只排室内
    "must_visit",        # params: {"place_id": ...}
    "avoid_place",       # params: {"place_id": ..., "name": ...}
    "day_start_after",   # params: {"time": "10:00"}
    "day_end_before",    # params: {"time": "20:00"}
    "rewear_ok",         # params: {"ok": true}  衣物复穿意愿
    "other",             # params: {"text": ...}   无法结构化，交给人工/模型参考，不参与硬校验
]


class Requirement(BaseModel):
    req_id: str = Field(default_factory=lambda: new_id("rq"))
    user_id: str
    trip_id: Optional[str] = Field(default=None, description="long_term 要求为空")
    kind: ReqKind
    content: str = Field(description="用户原话或可读描述")
    params: dict[str, Any] = Field(default_factory=dict)
    scope: Scope
    scope_date: Optional[str] = Field(default=None, description="scope=day/segment 时的日期 YYYY-MM-DD")
    scope_part: Optional[DayPart] = None
    source: ReqSource = "user_explicit"
    strength: Strength = "hard"
    confirm_status: Literal["confirmed", "pending"] = "confirmed"
    status: Literal["active", "revoked", "superseded"] = "active"
    created_at: str = Field(default_factory=now_iso)
    expires_at: Optional[str] = None
    replaced_by: Optional[str] = None
    origin_text: str = ""


class ChangeOp(BaseModel):
    """Feedback 模块的输出：对要求账本的一次明确变更（由程序执行合并）。"""
    op: Literal["add", "replace", "revoke", "override_day"]
    kind: ReqKind
    content: str
    params: dict[str, Any] = Field(default_factory=dict)
    scope: Scope = "trip"
    scope_date: Optional[str] = None
    scope_part: Optional[DayPart] = None
    strength: Strength = "hard"
    explicit: bool = Field(default=True, description="用户明确表达为 True；系统推测为 False")
    target_req_id: Optional[str] = Field(default=None, description="replace/revoke 指向的已有要求")
    long_term_candidate: bool = Field(default=False, description="可能是长期偏好但表述未明确，需向用户确认")


class FeedbackParse(BaseModel):
    ops: list[ChangeOp] = Field(default_factory=list)
    clarification: Optional[str] = Field(default=None, description="无法确定含义时向用户提出的问题")
    summary: str = ""


# --------------------------------------------------------------------------- 行程
ItemKind = Literal["arrive", "visit", "meal", "rest", "hotel", "depart"]
TransitBasis = Literal["routed", "straight_line_estimate", "none"]


class Transit(BaseModel):
    minutes: int = 0
    distance_m: int = 0
    mode: Literal["walk", "transit", "taxi", "none"] = "none"
    basis: TransitBasis = "none"
    source: str = ""


class Booking(BaseModel):
    required: Optional[bool] = Field(default=None, description="None=未知是否需要预约")
    status: Literal["none", "reserved", "cancelled"] = "none"
    slot_start: Optional[str] = None  # HH:MM
    slot_end: Optional[str] = None
    entry_url: str = ""
    rule: str = ""
    rule_status: FactStatus = "unverified"


class PlanItem(BaseModel):
    item_id: str = Field(default_factory=lambda: new_id("it"))
    kind: ItemKind
    place_id: Optional[str] = None
    name: str
    category: Optional[PlaceCategory] = None
    start: str  # HH:MM
    end: str
    lat: Optional[float] = None
    lng: Optional[float] = None
    indoor: Optional[bool] = Field(default=None, description="None=未知")
    cost: float = 0.0
    cost_status: FactStatus = "estimated"
    transit_from_prev: Transit = Field(default_factory=Transit)
    locked: bool = False
    completed: bool = False
    booking: Booking = Field(default_factory=Booking)
    open_time: Optional[str] = None
    close_time: Optional[str] = None
    hours_status: FactStatus = "unverified"
    notes: list[str] = Field(default_factory=list)
    invalid_reason: str = ""


class DayPlan(BaseModel):
    date: str
    items: list[PlanItem] = Field(default_factory=list)
    weather: Optional[dict[str, Any]] = None
    clothing: list[str] = Field(default_factory=list)


class HotelChoice(BaseModel):
    place_id: str
    name: str
    lat: float
    lng: float
    nightly_price: Optional[float] = None
    price_status: FactStatus = "unverified"
    price_by_date: dict[str, float] = Field(default_factory=dict)
    laundry: Literal["self_service_verified", "service_only", "unknown", "none"] = "unknown"
    laundry_note: str = ""
    source: str = ""
    reason: str = ""


class Unscheduled(BaseModel):
    place_id: str
    name: str
    priority: Priority = "unset"
    reason: str


class Violation(BaseModel):
    code: str
    severity: Literal["hard", "soft", "unknown"]
    message: str
    date: Optional[str] = None
    item_ids: list[str] = Field(default_factory=list)
    req_id: Optional[str] = None


class CostSummary(BaseModel):
    intercity: float = 0.0
    hotel: float = 0.0
    tickets: float = 0.0
    meals: float = 0.0
    local_transport: float = 0.0
    total: float = 0.0
    people: int = 1
    notes: list[str] = Field(default_factory=list)


class Itinerary(BaseModel):
    trip_id: str
    version: int = 0
    status: Literal["draft", "confirmed", "superseded"] = "draft"
    city: str
    start_date: str
    end_date: str
    days: list[DayPlan] = Field(default_factory=list)
    hotel: Optional[HotelChoice] = None
    cost: CostSummary = Field(default_factory=CostSummary)
    unscheduled: list[Unscheduled] = Field(default_factory=list)
    violations: list[Violation] = Field(default_factory=list)
    created_at: str = Field(default_factory=now_iso)
    base_version: Optional[int] = Field(default=None, description="草案基于哪个已确认版本生成（并发检查用）")
    change_reason: str = ""
    planner_notes: list[str] = Field(default_factory=list)
    packing: list[str] = Field(default_factory=list)
    clothing_notes: list[str] = Field(default_factory=list)

    def all_items(self) -> list[tuple[str, PlanItem]]:
        return [(d.date, it) for d in self.days for it in d.items]

    @property
    def hard_violations(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == "hard"]


class ItemChange(BaseModel):
    change: Literal["added", "removed", "moved", "modified", "kept"]
    name: str
    date: Optional[str] = None
    before: Optional[str] = None
    after: Optional[str] = None
    reason: str = ""


class ItineraryDiff(BaseModel):
    changes: list[ItemChange] = Field(default_factory=list)
    kept_count: int = 0
    summary: str = ""
    cost_before: float = 0.0
    cost_after: float = 0.0
    scope_note: str = ""


# --------------------------------------------------------------------------- 旅行与选城
class TripParams(BaseModel):
    origin: str = ""
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    people: int = 1
    budget_total: Optional[float] = None
    arrive_time: Optional[str] = None   # 到达目的地时间 HH:MM（第一天）
    return_time: Optional[str] = None   # 返程出发时间 HH:MM（最后一天）
    notes: str = ""

    def dates(self) -> list[str]:
        if not (self.start_date and self.end_date):
            return []
        from datetime import timedelta
        d0, d1 = date.fromisoformat(self.start_date), date.fromisoformat(self.end_date)
        return [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


class CityOption(BaseModel):
    city: str
    score: float
    rank: int = 0
    feasible: bool = True
    must_total: int = 0
    must_scheduled: int = 0
    favorites_total: int = 0
    favorites_scheduled: int = 0
    scheduled_names: list[str] = Field(default_factory=list)
    dropped: list[Unscheduled] = Field(default_factory=list)
    roundtrip_hours: Optional[float] = None
    intercity_cost: Optional[float] = None
    intercity_status: FactStatus = "unverified"
    est_total_cost: Optional[float] = None
    usable_hours: Optional[float] = None
    weather_summary: str = ""
    weather_status: FactStatus = "unverified"
    booking_alerts: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
