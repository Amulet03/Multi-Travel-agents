"""局部重排、全局复检与新旧差异。

流程：定位受影响的安排 → 局部重排（其余安排固定不动）→ 用全部有效要求全局复检
      → 不通过则逐级扩大范围（有上限）→ 输出差异与原因。
保留规则：已完成的活动、仍有效的预约/锁定项不动；预约已取消、场馆关闭的安排即使“锁定”也标记失效并移除。
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from travel_agent.memory.requirements import Ledger, collect, effective
from travel_agent.models import ItemChange, Itinerary, ItineraryDiff, PlanItem, Requirement, Violation
from travel_agent.planning.common import PART_CN, PARTS, RELAXED_MAX_VISITS, Stop, build_context, hm, overlaps
from travel_agent.planning.scheduler import plan
from travel_agent.planning.validator import validate
from travel_agent.providers.hub import DataHub
from travel_agent.storage.db import Store

MAX_LEVEL = 3
LEVEL_NOTE = {
    1: "局部调整：只改动受影响的安排，其余安排的时间保持不变。",
    2: "局部调整无法满足全部要求，已扩大为重排受影响的那一天（已完成和已预约的安排仍保留）。",
    3: "已扩大为重排剩余全部行程（已完成和已预约的安排仍保留）。",
}


def run_validate(store: Store, hub: DataHub, user_id: str, trip_id: str, itin: Itinerary, base: Optional[Itinerary] = None,
                 today: Optional[str] = None, invalidated: Optional[set[str]] = None) -> list[Violation]:
    """汇集【全部】当前有效要求后调用独立校验器。"""
    reqs = Ledger(store, user_id, trip_id).active()
    params = store.get_trip(trip_id)["params"]
    b, r, a = effective(reqs, "budget_total"), effective(reqs, "return_by"), effective(reqs, "arrive_at")
    must_req = {x.params.get("name") for x in collect(reqs, "must_visit")}
    avoid = {x.params.get("name") for x in collect(reqs, "avoid_place")}
    must = {p.place_id: p.name for p in store.get_places(trip_id)
            if (p.city or "").rstrip("市") == itin.city.rstrip("市") and (p.priority == "must" or p.name in must_req) and p.name not in avoid}
    return validate(itin, reqs, hub, budget=(b.params.get("amount") if b else None) or params.budget_total,
                    return_time=(r.params.get("time") if r else None) or params.return_time,
                    arrive_time=(a.params.get("time") if a else None) or params.arrive_time, base=base, today=today,
                    must_names={k: v for k, v in must.items() if k not in (invalidated or set())}, invalidated=invalidated)


def is_keep(it: PlanItem, d: str, today: Optional[str]) -> bool:
    if it.invalid_reason or it.booking.status == "cancelled":
        return False
    return it.completed or (today is not None and d < today) or it.locked or it.booking.status == "reserved"


def find_affected(base: Itinerary, reqs: list[Requirement], violations: list[Violation], blocks: dict[str, dict[str, str]],
                  invalidated: dict[str, str], today: Optional[str]) -> tuple[dict[str, str], list[str]]:
    """返回 ({item_id: 受影响原因}, [提示])。只考虑今天及以后的安排。"""
    affected: dict[str, str] = {}
    notes: list[str] = []
    by_id = {it.item_id: (d, it) for d, it in base.all_items()}
    for d, it in base.all_items():
        if today and d < today or it.kind not in ("visit", "meal"):
            continue
        if it.place_id and it.place_id in invalidated:
            affected[it.item_id] = invalidated[it.place_id]          # 关闭/取消：锁定也不保留
            continue
        if it.booking.status == "cancelled" or it.invalid_reason:
            affected[it.item_id] = it.invalid_reason or "预约已取消"
            continue
        if it.indoor is not True and it.place_id:
            for part, why in blocks.get(d, {}).items():
                if overlaps(hm(it.start), hm(it.end), *PARTS[part]):
                    if is_keep(it, d, today) and why.startswith("你的要求"):
                        notes.append(f"「{it.name}」已预约/锁定，与“{d[5:]}{PART_CN[part]}只排室内”的要求冲突，系统没有擅自取消")
                    elif is_keep(it, d, today):
                        notes.append(f"「{it.name}」已预约/锁定，{d[5:]}{PART_CN[part]}{why}，仍保留，请注意雨具或自行决定是否改期")
                    elif not is_keep(it, d, today):
                        affected[it.item_id] = f"{d[5:]}{PART_CN[part]}需改为室内（{why}）"
    for v in violations:
        if v.severity != "hard" or v.code in ("kept_removed", "kept_moved", "must_missing", "budget", "hotel_price"):
            continue
        for iid in v.item_ids:
            d, it = by_id.get(iid, (None, None))
            if it is None or (today and d < today) or it.kind not in ("visit", "meal") or is_keep(it, d, today):
                continue
            if v.code in ("overlap", "transit_gap") and iid != v.item_ids[-1]:
                continue
            affected.setdefault(iid, v.message)
    # 当天要求少走：只保留前几个景点，移除靠后的可选景点
    for dp in base.days:
        if today and dp.date < today:
            continue
        if effective(reqs, "pace_relaxed", dp.date):
            visits = [it for it in dp.items if it.kind == "visit" and it.item_id not in affected]
            for it in [x for x in reversed(visits) if not is_keep(x, dp.date, today)][:max(0, len(visits) - RELAXED_MAX_VISITS)]:
                affected[it.item_id] = "当天希望少走，减少景点数量"
    return affected, notes


def _pin(it: PlanItem) -> Stop:
    return Stop(place_id=it.place_id or it.item_id, name=it.name, category=it.category or ("restaurant" if it.kind == "meal" else "attraction"),
                lat=it.lat, lng=it.lng, indoor=it.indoor, duration_min=hm(it.end) - hm(it.start), duration_known=True,
                fixed_start=hm(it.start), source_item=it, placeholder=False)


def _add_indoor_alternatives(ctx, store: Store, hub: DataHub, trip_id: str) -> None:
    """候选里室内地点不够时，由系统补充室内备选（标注为系统建议，不算用户收藏）。"""
    have = {p.poi.poi_id for p in store.get_places(trip_id) if p.poi}
    known = {s.place_id for s in ctx.stops}
    for poi, info in hub.indoor_alternatives(ctx.city, have):
        pid = f"alt_{poi.poi_id}"
        if pid in known:
            continue
        ctx.stops.append(Stop(place_id=pid, name=poi.name, category="attraction", lat=poi.lat, lng=poi.lng, indoor=True,
                              duration_min=info.get("duration_min") or 90, duration_known=bool(info.get("duration_min")),
                              ticket=info.get("ticket"), open=info.get("open"), close=info.get("close"),
                              closed_weekdays=info.get("closed_weekdays") or [], booking=info.get("booking"), priority="optional",
                              info_status=info.get("status", "unverified"), info_source=info.get("source", ""),
                              notes=["系统补充的室内备选，不在你的收藏里"]))


def diff(old: Optional[Itinerary], new: Itinerary, reasons: Optional[dict[str, str]] = None, scope_note: str = "") -> ItineraryDiff:
    reasons = reasons or {}
    out = ItineraryDiff(scope_note=scope_note, cost_after=new.cost.total, cost_before=old.cost.total if old else 0.0)
    if old is None:
        out.summary = "首次生成的行程"
        return out
    o = {it.item_id: (d, it) for d, it in old.all_items()}
    n = {it.item_id: (d, it) for d, it in new.all_items()}
    unsched = {f"it_{u.place_id}": u.reason for u in new.unscheduled}
    for iid, (d, it) in o.items():
        if iid not in n:
            if it.kind == "hotel" or (it.kind == "meal" and not it.place_id):
                continue  # 回酒店、占位餐不单列
            out.changes.append(ItemChange(change="removed", name=it.name, date=d, before=f"{d[5:]} {it.start}-{it.end}",
                                          reason=reasons.get(iid) or unsched.get(iid) or "重排后未能保留"))
        else:
            nd, nit = n[iid]
            if (nd, nit.start, nit.end) != (d, it.start, it.end):
                if it.kind in ("hotel", "depart", "arrive"):
                    if nit.start != it.start:
                        out.changes.append(ItemChange(change="modified", name=it.name, date=nd, before=it.start, after=nit.start,
                                                      reason="前面的安排变化，到达时间随之变化"))
                else:
                    out.changes.append(ItemChange(change="moved", name=it.name, date=nd, before=f"{d[5:]} {it.start}-{it.end}",
                                                  after=f"{nd[5:]} {nit.start}-{nit.end}", reason=reasons.get(iid) or "为衔接其他变化而调整时间"))
            else:
                out.kept_count += 1
    for iid, (d, it) in n.items():
        if iid not in o:
            if it.kind == "meal" and not it.place_id:
                continue
            out.changes.append(ItemChange(change="added", name=it.name, date=d, after=f"{d[5:]} {it.start}-{it.end}",
                                          reason=reasons.get("+" + iid) or "填补调整后空出的时间"))
    if old.hotel and new.hotel and old.hotel.place_id != new.hotel.place_id:
        out.changes.append(ItemChange(change="modified", name="酒店", before=old.hotel.name, after=new.hotel.name,
                                      reason=reasons.get("hotel") or new.hotel.reason))
    c = {k: sum(1 for x in out.changes if x.change == k) for k in ("added", "removed", "moved", "modified")}
    out.summary = (f"新增 {c['added']} 项、移除 {c['removed']} 项、调整时间 {c['moved']} 项、其他变化 {c['modified']} 项；"
                   f"{out.kept_count} 项安排保持不变。预计花费 {out.cost_before:.0f} → {out.cost_after:.0f} 元。") if out.changes \
        else "行程没有变化。"
    return out


class Located(BaseModel):
    """“定位受影响安排”这一步的结果（可序列化，保存在工作流状态里）。"""
    affected: dict[str, str] = Field(default_factory=dict)      # item_id -> 原因
    affected_names: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    aff_dates: list[str] = Field(default_factory=list)
    start_level: int = 1
    hotel_issue: bool = False
    started: bool = False
    nothing_to_do: bool = False
    base_hard: list[str] = Field(default_factory=list)


def locate(store: Store, hub: DataHub, user_id: str, trip_id: str, base: Itinerary, today: Optional[str] = None,
           extra_blocks: Optional[dict[str, dict[str, str]]] = None, invalidated: Optional[dict[str, str]] = None,
           touch_dates: Optional[list[str]] = None) -> Located:
    invalidated = invalidated or {}
    ctx0 = build_context(store, hub, user_id, trip_id, base.city, extra_blocks, today, dates=[d.date for d in base.days],
                         preferred_hotel_id=base.hotel.place_id if base.hotel else None)
    v0 = run_validate(store, hub, user_id, trip_id, base, today=today)
    affected, notes = find_affected(base, ctx0.reqs, v0, ctx0.blocks, invalidated, today)
    codes = {v.code for v in v0 if v.severity == "hard"}
    started = today is not None and today >= base.start_date
    hotel_issue = "hotel_price" in codes
    need_global = bool(codes & {"budget", "must_missing"}) or (hotel_issue and not started)
    future = [d.date for d in base.days if not today or d.date >= today]
    aff_dates = sorted({d for d, it in base.all_items() if it.item_id in affected} | set(touch_dates or []))
    aff_dates = [d for d in aff_dates if d in future]
    names = {it.item_id: it.name for _, it in base.all_items()}
    return Located(affected=affected, affected_names=[names[i] for i in affected], notes=notes, aff_dates=aff_dates,
                   start_level=3 if need_global else 1, hotel_issue=hotel_issue, started=started,
                   nothing_to_do=not affected and not need_global and not aff_dates,
                   base_hard=[v.message for v in v0 if v.severity == "hard"])


def replan_level(store: Store, hub: DataHub, user_id: str, trip_id: str, base: Itinerary, loc: Located, level: int,
                 today: Optional[str] = None, extra_blocks: Optional[dict[str, dict[str, str]]] = None,
                 invalidated: Optional[dict[str, str]] = None, reason: str = "") -> Itinerary:
    """按给定范围级别重排一次，并用全部有效要求做全局复检（结果写在 draft.violations）。"""
    invalidated = invalidated or {}
    affected = loc.affected
    future = [d.date for d in base.days if not today or d.date >= today]
    open_dates = future if (level == 3 or not loc.aff_dates) else loc.aff_dates
    frozen = {d.date: d for d in base.days if d.date not in open_dates}
    pinned: dict[str, list[Stop]] = {}
    for dp in base.days:
        if dp.date not in open_dates:
            continue
        for it in dp.items:
            if it.kind not in ("visit", "meal") or it.item_id in affected:
                continue
            if level == 1 and it.place_id is None:
                continue  # 占位餐不固定，给替代安排留出餐段
            if is_keep(it, dp.date, today) or level == 1:
                pinned.setdefault(dp.date, []).append(_pin(it))
    free_hotel = loc.hotel_issue and not loc.started and level == 3
    ctx = build_context(store, hub, user_id, trip_id, base.city, extra_blocks, today, dates=[d.date for d in base.days],
                        preferred_hotel_id=None if free_hotel else (base.hotel.place_id if base.hotel else None))
    ctx.prefer = {it.place_id: (d, hm(it.start)) for d, it in base.all_items() if it.place_id and it.item_id not in affected}
    if ctx.blocks and affected:
        _add_indoor_alternatives(ctx, store, hub, trip_id)
    ctx.stops = [s for s in ctx.stops if s.place_id not in invalidated]   # 失效地点不再进入候选
    for pid, why in invalidated.items():
        pl = store.get_place(pid)
        ctx.excluded.append((pid, pl.name if pl else pid, why))
    draft = plan(ctx, pinned=pinned, frozen=frozen, base_version=base.version, reason=reason)
    draft.violations = run_validate(store, hub, user_id, trip_id, draft, base=base, today=today, invalidated=set(invalidated))
    return draft


def kept_conflicts(base: Itinerary, draft: Itinerary, today: Optional[str]) -> list[Violation]:
    """硬冲突中，只涉及“已完成/已预约/锁定”安排的那部分：重排解决不了，需要用户取舍。"""
    keep_ids = {it.item_id for d, it in base.all_items() if is_keep(it, d, today)}
    return [v for v in draft.hard_violations if v.item_ids and all(i in keep_ids for i in v.item_ids)]


def fixable_hard(base: Itinerary, draft: Itinerary, today: Optional[str]) -> int:
    return len(draft.hard_violations) - len(kept_conflicts(base, draft, today))


def conclude(base: Itinerary, draft: Itinerary, level: int, loc: Located, today: Optional[str] = None) -> ItineraryDiff:
    note = LEVEL_NOTE[level]
    kc = kept_conflicts(base, draft, today)
    rest = len(draft.hard_violations) - len(kc)
    if kc:
        note += (" 有 " + str(len(kc)) + " 项冲突来自你已预约/锁定的安排与当前要求之间的矛盾（" + "；".join(v.message for v in kc[:2]) +
                 "）。系统保留了这些安排，需要你决定：维持预约，或自行取消后再让我调整。")
    if rest:
        note += (f" 另有 {rest} 项冲突未能解决：这是启发式排程没有找到满足全部条件的安排，不代表一定无解。"
                 "可调整的方向：放宽预算或时间要求、把某些地点改为可选、修改返程时间。")
    reasons = dict(loc.affected)
    for _, it in draft.all_items():
        if it.item_id.startswith("it_alt_"):
            reasons["+" + it.item_id] = "替代受影响的安排：系统补充的室内备选（不在你的收藏里），营业与预约信息需核验"
    if base.hotel and draft.hotel and base.hotel.place_id != draft.hotel.place_id:
        reasons["hotel"] = next((m for m in loc.base_hard if "上限" in m), draft.hotel.reason)
    return diff(base, draft, reasons, note)


def unchanged(base: Itinerary, reason: str = "") -> tuple[Itinerary, ItineraryDiff]:
    same = base.model_copy(deep=True, update={"status": "draft", "base_version": base.version, "change_reason": reason})
    return same, diff(base, same, scope_note="现有行程仍满足全部有效要求，无需修改。")


def replan(store: Store, hub: DataHub, user_id: str, trip_id: str, base: Itinerary, today: Optional[str] = None,
           extra_blocks: Optional[dict[str, dict[str, str]]] = None, invalidated: Optional[dict[str, str]] = None,
           touch_dates: Optional[list[str]] = None, reason: str = "") -> tuple[Itinerary, ItineraryDiff, list[str]]:
    """一步到位的封装（工作流里是分节点执行的同一套逻辑）。返回 (草案, 差异, 提示)。"""
    loc = locate(store, hub, user_id, trip_id, base, today, extra_blocks, invalidated, touch_dates)
    if loc.nothing_to_do:
        same, d = unchanged(base, reason)
        return same, d, loc.notes
    best: Optional[tuple[int, Itinerary, int]] = None
    for level in range(loc.start_level, MAX_LEVEL + 1):
        draft = replan_level(store, hub, user_id, trip_id, base, loc, level, today, extra_blocks, invalidated, reason)
        hard = len(draft.hard_violations)
        if best is None or hard < best[0]:
            best = (hard, draft, level)
        if fixable_hard(base, draft, today) == 0:
            break   # 没有冲突，或剩下的冲突扩大范围也解决不了
    _, draft, level = best  # type: ignore[misc]
    return draft, conclude(base, draft, level, loc, today), loc.notes
