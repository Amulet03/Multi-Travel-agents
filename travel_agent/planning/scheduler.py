"""Python 启发式排程器（时间、路程、费用都由程序计算，不交给大模型）。

做法（可解释的贪心插入）：
1. 先放固定项：已完成的活动、仍有效的预约/锁定项（时间不动）。
2. 每天预留午餐/晚餐占位，保证有吃饭时间。
3. 按 必去 → 可选 的顺序，把每个地点试插到每一天的每个位置，模拟整天时间线
   （交通耗时、营业窗口、停留时长、用餐时段、返程/回酒店期限、室内要求），
   选“增加的路程+等待”最小的可行位置；餐厅替换对应餐段的占位。
4. 放不进去的地点记录原因，不硬塞。
5. 对少量候选酒店各排一遍，综合 房价是否合规、必去是否排上、接驳耗时 选择。
6. 超出总预算时，按费用从高到低移除可选项并说明原因。

这是启发式：排不出来只代表“没有找到满足条件的安排”，不代表数学上无解。
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from travel_agent.memory.requirements import diet_items, effective
from travel_agent.models import (Booking, CostSummary, DayPlan, HotelChoice, Itinerary, PlanItem, Transit, Unscheduled)
from travel_agent.planning.common import (DEFAULT_DAY_END, DEFAULT_DAY_START, MEAL_CN, MEAL_WINDOWS, PART_CN, PARTS,
                                          PLACEHOLDER_MEAL_COST, RELAXED_DAY_END, RELAXED_MAX_VISITS, RELAXED_WALK_M,
                                          STATION_BUFFER_MIN, STATION_EXIT_MIN, UNKNOWN_MEAL_COST, PlanContext, Stop, fmt, hm, overlaps)
from travel_agent.providers.hub import DETOUR

WD_CN = "一二三四五六日"


@dataclass
class Leg:
    stop: Stop
    start: int
    end: int
    transit: Transit


@dataclass
class Sim:
    ok: bool
    reason: str = ""
    legs: list[Leg] = field(default_factory=list)
    end_transit: Transit = field(default_factory=Transit)
    end_arrive: int = 0
    score: float = 0.0
    walk_m: int = 0


@dataclass
class DayFrame:
    date: str
    index: int
    start_loc: Optional[tuple[float, float]]
    t0: int
    end_loc: Optional[tuple[float, float]]
    deadline: int
    end_kind: str      # hotel | depart | none
    relaxed: bool
    start_kind: str    # arrive | hotel


def day_frame(ctx: PlanContext, di: int, hotel: Optional[HotelChoice]) -> DayFrame:
    d = ctx.dates[di]
    hotel_loc = (hotel.lat, hotel.lng) if hotel else None
    station_loc = (ctx.station.lat, ctx.station.lng) if ctx.station else None
    relaxed = effective(ctx.reqs, "pace_relaxed", d) is not None
    start_loc, t0, start_kind = hotel_loc, DEFAULT_DAY_START, "hotel"
    if di == 0 and ctx.arrive_time:
        start_loc, t0, start_kind = station_loc or hotel_loc, hm(ctx.arrive_time) + STATION_EXIT_MIN, "arrive"
    r = effective(ctx.reqs, "day_start_after", d)
    if r and r.params.get("time"):
        t0 = max(t0, hm(r.params["time"]))
    end_loc, deadline, end_kind = hotel_loc, (RELAXED_DAY_END if relaxed else DEFAULT_DAY_END), "hotel" if hotel else "none"
    r = effective(ctx.reqs, "day_end_before", d)
    if r and r.params.get("time"):
        deadline = min(deadline, hm(r.params["time"]))
    if di == len(ctx.dates) - 1 and ctx.return_time:
        end_loc, deadline, end_kind = station_loc or hotel_loc, hm(ctx.return_time) - STATION_BUFFER_MIN, "depart"
    return DayFrame(d, di, start_loc, t0, end_loc, deadline, end_kind, relaxed, start_kind)


def _route(ctx: PlanContext, a, b, relaxed: bool, force_taxi: bool = False) -> Transit:
    if a is None or b is None:
        return Transit()
    tr = ctx.hub.route(a, b)
    if tr.mode == "walk" and (force_taxi or (relaxed and tr.distance_m * (DETOUR if tr.basis != "routed" else 1) > RELAXED_WALK_M)):
        tr = ctx.hub.route(a, b, "taxi")
    return tr


def simulate(ctx: PlanContext, fr: DayFrame, seq: list[Stop], taxi_legs: frozenset[int] = frozenset()) -> Sim:
    """模拟一天的时间线。任何一处不满足都返回不可行及原因。"""
    sim = Sim(ok=True)
    loc, t = fr.start_loc, fr.t0
    wd = ctx.weekday(fr.date)
    used_slots: set[str] = set()
    visits = 0
    for i, s in enumerate(seq):
        fixed = s.fixed_start is not None
        if not fixed and wd in s.closed_weekdays:
            return Sim(False, f"{s.name} 周{WD_CN[wd]}闭馆")
        here = (s.lat, s.lng) if s.lat is not None else loc
        tr = Transit() if s.placeholder else _route(ctx, loc, here, fr.relaxed, i in taxi_legs)
        arr = t + tr.minutes
        dur = s.duration_min
        is_meal = s.placeholder or s.category == "restaurant"
        if fixed:
            if arr > s.fixed_start:
                return Sim(False, f"会赶不上已固定的安排「{s.name}」({fmt(s.fixed_start)})")
            start = s.fixed_start
        else:
            lo, hi = arr, 24 * 60
            if is_meal:
                slot = s.meal_slot or ("lunch" if arr <= MEAL_WINDOWS["lunch"][1] else "dinner")
                lo, hi = max(lo, MEAL_WINDOWS[slot][0]), min(hi, MEAL_WINDOWS[slot][1])
            if s.open:
                lo = max(lo, hm(s.open))
            if s.close:
                hi = min(hi, hm(s.close) - dur)
            if lo > hi:
                return Sim(False, f"{s.name} 在{'用餐时段/' if is_meal else ''}营业时间内放不下")
            start = lo
        end = start + dur
        if is_meal:
            slot = "lunch" if start < 15 * 60 else "dinner"
            if slot in used_slots:
                return Sim(False, f"当天{MEAL_CN[slot]}已有安排")
            used_slots.add(slot)
        else:
            visits += 1
        if not fixed and not s.placeholder and s.indoor is not True:
            for part, why in ctx.blocks.get(fr.date, {}).items():
                if overlaps(start, end, *PARTS[part]):
                    kind = "室外活动" if s.indoor is False else "不确定是否室内"
                    return Sim(False, f"{fr.date[5:]}{PART_CN[part]}需安排室内（{why}），{s.name} 是{kind}")
        wait = max(0, start - arr)
        sim.score += tr.minutes + (0 if s.placeholder else 0.3 * wait)
        if s.pref_part == "evening" and start < 16 * 60:
            sim.score += 45
        if s.pref_part == "morning" and start >= 12 * 60:
            sim.score += 45
        if tr.mode == "walk":
            sim.walk_m += tr.distance_m
        sim.legs.append(Leg(s, start, end, tr))
        t, loc = end, here
    if fr.relaxed and visits > RELAXED_MAX_VISITS:
        return Sim(False, "当天要求少走/轻松，已限制景点数量")
    tr = _route(ctx, loc, fr.end_loc, fr.relaxed, len(seq) in taxi_legs)
    sim.end_transit, sim.end_arrive = tr, t + tr.minutes
    if tr.mode == "walk":
        sim.walk_m += tr.distance_m
    if sim.end_arrive > fr.deadline:
        what = "赶到车站" if fr.end_kind == "depart" else "回到酒店"
        return Sim(False, f"来不及在 {fmt(fr.deadline)} 前{what}")
    sim.score += tr.minutes
    return sim


def _placeholder(d: str, slot: str) -> Stop:
    return Stop(place_id=f"meal_{d}_{slot}", name=f"{MEAL_CN[slot]}（就近自行安排）", category="restaurant", duration_min=60,
                duration_known=True, placeholder=True, meal_slot=slot, indoor=True, priority="optional")


def _initial_seq(ctx: PlanContext, fr: DayFrame, pinned: list[Stop]) -> list[Stop]:
    seq = sorted(pinned, key=lambda s: s.fixed_start or 0)
    taken = set()
    for s in seq:
        if s.category == "restaurant" or (s.source_item and s.source_item.kind == "meal"):
            taken.add("lunch" if (s.fixed_start or 0) < 15 * 60 else "dinner")
    want = []
    if "lunch" not in taken and fr.t0 <= 13 * 60 and fr.deadline >= 12 * 60 + 60:
        want.append("lunch")
    if "dinner" not in taken and fr.t0 <= 19 * 60 + 30 and fr.deadline >= 19 * 60 + 30:   # 傍晚就要返程的日子不强留晚餐时段
        want.append("dinner")
    for slot in want:
        ph = _placeholder(fr.date, slot)
        best = None
        for pos in range(len(seq) + 1):
            trial = seq[:pos] + [ph] + seq[pos:]
            sm = simulate(ctx, fr, trial)
            if sm.ok and (best is None or sm.score < best[0]):
                best = (sm.score, trial)
        if best:
            seq = best[1]
    return seq


def _try_insert(ctx: PlanContext, fr: DayFrame, seq: list[Stop], s: Stop, base_score: float) -> tuple[Optional[list[Stop]], float, list[str]]:
    best, best_delta, reasons = None, math.inf, []
    variants: list[tuple[list[Stop], Stop]] = []
    if s.category == "restaurant":
        for i, x in enumerate(seq):
            if x.placeholder:
                variants.append((seq[:i] + seq[i + 1:], s.model_copy(update={"meal_slot": x.meal_slot})))
        if not variants:
            return None, math.inf, ["当天两餐都已有安排"]
    else:
        variants.append((seq, s))
    for rest, cand in variants:
        for pos in range(len(rest) + 1):
            trial = rest[:pos] + [cand] + rest[pos:]
            sm = simulate(ctx, fr, trial)
            if sm.ok:
                if sm.score - base_score < best_delta:
                    best, best_delta = trial, sm.score - base_score
            else:
                reasons.append(sm.reason)
    return best, best_delta, reasons


def _insert_must_over_meals(ctx: PlanContext, frames, seqs, open_dates, s: Stop):
    """必去地点优先于“预留的吃饭时间”：先去掉当天的占位餐把必去排进去，再把放得回去的占位餐放回去；
    放不回去的那一餐在该地点上注明“需路上简餐”。只动占位餐，不动具体餐厅和固定项。"""
    best = None
    for d in open_dates:
        phs = [x for x in seqs[d] if x.placeholder]
        if not phs:
            continue
        slim = [x for x in seqs[d] if not x.placeholder]
        trial, delta, _ = _try_insert(ctx, frames[d], slim, s, 0.0)
        if trial is None:
            continue
        lost = []
        for ph in phs:
            opt = None
            for pos in range(len(trial) + 1):
                t2 = trial[:pos] + [ph] + trial[pos:]
                sm = simulate(ctx, frames[d], t2)
                if sm.ok and (opt is None or sm.score < opt[0]):
                    opt = (sm.score, t2)
            if opt:
                trial = opt[1]
            else:
                lost.append(MEAL_CN[ph.meal_slot or "lunch"])
        if lost:
            i = trial.index(s)
            trial[i] = s.model_copy(update={"notes": s.notes + [f"为了排进这个必去地点，当天没有预留{'、'.join(lost)}时间，请在路上简餐"]})
        if best is None or len(lost) < best[3]:
            best = (d, delta, trial, len(lost))
    return best[:3] if best else None


def _stop_cost(ctx: PlanContext, s: Stop) -> tuple[float, str]:
    if s.source_item is not None:
        return s.source_item.cost, s.source_item.cost_status
    if s.placeholder:
        return PLACEHOLDER_MEAL_COST * ctx.people, "estimated"
    if s.category == "restaurant":
        return ((s.avg_meal_cost, s.info_status) if s.avg_meal_cost is not None else (UNKNOWN_MEAL_COST, "estimated"))[0] * ctx.people, \
               (s.info_status if s.avg_meal_cost is not None else "estimated")
    if s.ticket is None:
        return 0.0, "unverified"
    return s.ticket * ctx.people, s.info_status


def _taxi_cost(tr: Transit, people: int) -> float:
    if tr.mode != "taxi":
        return 0.0
    km = tr.distance_m * (DETOUR if tr.basis != "routed" else 1) / 1000
    return round((8 + 2.2 * km) * math.ceil(people / 4), 1)


def _to_item(ctx: PlanContext, d: str, leg: Leg) -> PlanItem:
    s = leg.stop
    if s.source_item is not None:  # 固定项：原样保留，只更新到达它的交通
        return s.source_item.model_copy(update={"transit_from_prev": leg.transit})
    cost, cstat = _stop_cost(ctx, s)
    bk = s.booking or {}
    notes = list(s.notes)
    if s.placeholder:
        notes.append("未指定餐厅，费用为估算")
    return PlanItem(
        item_id=s.place_id if s.placeholder else f"it_{s.place_id}", kind="meal" if (s.placeholder or s.category == "restaurant") else "visit",
        place_id=None if s.placeholder else s.place_id, name=s.name, category=None if s.placeholder else s.category,  # type: ignore[arg-type]
        start=fmt(leg.start), end=fmt(leg.end), lat=s.lat, lng=s.lng, indoor=s.indoor, cost=cost, cost_status=cstat,  # type: ignore[arg-type]
        transit_from_prev=leg.transit, open_time=s.open, close_time=s.close,
        hours_status="confirmed" if s.placeholder else (s.info_status if (s.open and s.close) else "unverified"),  # type: ignore[arg-type]
        booking=Booking(required=bk.get("required") if bk else (False if s.placeholder else None), entry_url="", rule=(bk.get("rule") or "") + (
            f"｜入口：{bk['entry']}" if bk.get("entry") and bk.get("required") else ""), rule_status=s.info_status if bk else "unverified"),  # type: ignore[arg-type]
        notes=notes)


def _build_days(ctx: PlanContext, hotel: Optional[HotelChoice], pinned: dict[str, list[Stop]], frozen: dict[str, DayPlan]):
    frames = {d: day_frame(ctx, i, hotel) for i, d in enumerate(ctx.dates)}
    open_dates = [d for d in ctx.dates if d not in frozen]
    seqs = {d: _initial_seq(ctx, frames[d], pinned.get(d, [])) for d in open_dates}
    used = {it.place_id for dp in frozen.values() for it in dp.items if it.place_id} | \
           {s.place_id for ss in pinned.values() for s in ss}
    diet = diet_items(ctx.reqs)
    unscheduled: list[Unscheduled] = [Unscheduled(place_id=p, name=n, reason=why) for p, n, why in ctx.excluded]
    pool = [s for s in ctx.stops if s.place_id not in used]
    order = sorted(pool, key=lambda s: (0 if s.priority == "must" else 1, 0 if s.place_id in ctx.prefer else 1,
                                        0 if s.category != "restaurant" else 1, ctx.prefer.get(s.place_id, ("", 0))))
    for s in order:
        if s.category == "restaurant" and s.spicy is True and ("辣" in diet):
            unscheduled.append(Unscheduled(place_id=s.place_id, name=s.name, priority=s.priority, reason="以辣味为主，与“不吃辣”的要求冲突"))  # type: ignore[arg-type]
            continue
        best, reasons = None, []
        for d in open_dates:
            base = simulate(ctx, frames[d], seqs[d])
            trial, delta, rs = _try_insert(ctx, frames[d], seqs[d], s, base.score if base.ok else 0.0)
            reasons += rs
            if trial is not None and ctx.prefer.get(s.place_id, ("",))[0] == d:
                delta -= 45  # 尽量留在原来的日期
            if trial is not None and (best is None or delta < best[1]):
                best = (d, delta, trial)
        if best is None and s.priority == "must" and s.category != "restaurant":
            best = _insert_must_over_meals(ctx, frames, seqs, open_dates, s)
        if best:
            seqs[best[0]] = best[2]
        else:
            why = Counter(reasons).most_common(1)[0][0] if reasons else "没有可安排的日期"
            unscheduled.append(Unscheduled(place_id=s.place_id, name=s.name, priority=s.priority,  # type: ignore[arg-type]
                                           reason=f"未找到可行的时间：{why}"))
    return frames, seqs, unscheduled


def _finalize(ctx: PlanContext, hotel: Optional[HotelChoice], frames, seqs, frozen: dict[str, DayPlan]) -> tuple[list[DayPlan], list[str]]:
    days, notes = [], []
    for d in ctx.dates:
        if d in frozen:
            days.append(frozen[d].model_copy(deep=True))
            continue
        fr, seq = frames[d], seqs[d]
        sm = simulate(ctx, fr, seq)
        taxi: set[int] = set()
        lim = effective(ctx.reqs, "walking_limit_km", d)
        if sm.ok and lim and lim.params.get("km") is not None:
            for _ in range(len(seq) + 1):  # 超过步行上限：把最长的步行段改为打车
                if sm.walk_m / 1000 <= float(lim.params["km"]):
                    break
                walks = [(lg.transit.distance_m, i) for i, lg in enumerate(sm.legs) if lg.transit.mode == "walk"]
                if sm.end_transit.mode == "walk":
                    walks.append((sm.end_transit.distance_m, len(seq)))
                if not walks:
                    break
                taxi.add(max(walks)[1])
                sm2 = simulate(ctx, fr, seq, frozenset(taxi))
                if not sm2.ok:
                    break
                sm = sm2
        items: list[PlanItem] = []
        if fr.start_kind == "arrive" and ctx.station:
            items.append(PlanItem(item_id=f"arrive_{d}", kind="arrive", name=f"到达 {ctx.station.name}", start=ctx.arrive_time or fmt(fr.t0),
                                  end=fmt(fr.t0), lat=ctx.station.lat, lng=ctx.station.lng, indoor=True, cost_status="confirmed",
                                  hours_status="confirmed", booking=Booking(required=False), locked=True, notes=["到达时间由你提供"]))
        if not sm.ok:
            notes.append(f"{d}：固定安排之间存在冲突（{sm.reason}），需要你来取舍")
            for s in seq:  # 仍然输出固定项，交给校验器报告冲突
                if s.source_item is not None:
                    items.append(s.source_item)
        else:
            items += [_to_item(ctx, d, lg) for lg in sm.legs]
            if fr.end_kind == "hotel" and hotel:
                items.append(PlanItem(item_id=f"hotel_{d}", kind="hotel", place_id=hotel.place_id, name=f"回酒店：{hotel.name}", category="hotel",
                                      start=fmt(sm.end_arrive), end=fmt(sm.end_arrive), lat=hotel.lat, lng=hotel.lng, indoor=True,
                                      transit_from_prev=sm.end_transit, cost_status="confirmed", hours_status="confirmed",
                                      booking=Booking(required=False)))
            elif fr.end_kind == "depart" and ctx.station:
                items.append(PlanItem(item_id=f"depart_{d}", kind="depart", name=f"返程：{ctx.station.name} 出发", start=fmt(sm.end_arrive),
                                      end=ctx.return_time or fmt(sm.end_arrive), lat=ctx.station.lat, lng=ctx.station.lng, indoor=True,
                                      transit_from_prev=sm.end_transit, locked=True, cost_status="confirmed", hours_status="confirmed",
                                      booking=Booking(required=False), notes=["返程时间由你提供"]))
        w = ctx.weather.get(d)
        days.append(DayPlan(date=d, items=items, weather=({**(w.value or {}), "status": w.status, "source": w.source, "note": w.note}
                                                           if w is not None else None)))
    return days, notes


def compute_cost(ctx: PlanContext, days: list[DayPlan], hotel: Optional[HotelChoice]) -> CostSummary:
    c = CostSummary(people=ctx.people)
    for dp in days:
        for it in dp.items:
            if it.kind == "visit":
                c.tickets += it.cost
            elif it.kind == "meal":
                c.meals += it.cost
            c.local_transport += _taxi_cost(it.transit_from_prev, ctx.people)
    nights = ctx.dates[:-1]
    if hotel and nights:
        rooms = math.ceil(ctx.people / 2)
        if hotel.nightly_price is None:
            c.notes.append("酒店价格未知，未计入总费用")
        else:
            c.hotel = sum(hotel.price_by_date.get(d, hotel.nightly_price) for d in nights) * rooms
            if hotel.price_status != "confirmed":
                c.notes.append("酒店价格不是指定日期的实时房价（演示/未核实），预订前需复核")
    ic = ctx.intercity
    if ic is not None and ic.value:
        c.intercity = ic.value["cost_one_way"] * 2 * ctx.people
        if ic.status != "confirmed":
            c.notes.append("城际交通费用为演示/估算值，以实际购票为准")
    elif ic is not None:
        c.notes.append("城际交通费用未知，未计入总费用")
    c.notes.append("市内打车费用按直线距离估算" if any(it.transit_from_prev.basis == "straight_line_estimate" for dp in days for it in dp.items)
                   else "市内交通费用按算路结果估算")
    c.tickets, c.meals, c.local_transport = round(c.tickets, 1), round(c.meals, 1), round(c.local_transport, 1)
    c.total = round(c.intercity + c.hotel + c.tickets + c.meals + c.local_transport, 1)
    return c


def _hotel_ok(ctx: PlanContext, h: HotelChoice) -> tuple[bool, str]:
    for d in ctx.dates[:-1]:
        lim = effective(ctx.reqs, "hotel_price_max", d)
        price = h.price_by_date.get(d, h.nightly_price)
        if lim and price is not None and price > float(lim.params["amount"]):
            return False, f"{d} 晚 {price:.0f} 元，超过当晚上限 {float(lim.params['amount']):.0f} 元"
    return True, ""


def plan(ctx: PlanContext, pinned: Optional[dict[str, list[Stop]]] = None, frozen: Optional[dict[str, DayPlan]] = None,
         base_version: Optional[int] = None, reason: str = "") -> Itinerary:
    pinned, frozen = pinned or {}, frozen or {}
    hotels: list[Optional[HotelChoice]] = list(ctx.hotels) if len(ctx.dates) > 1 else [None]
    if ctx.preferred_hotel_id:
        hotels = [h for h in hotels if h and h.place_id == ctx.preferred_hotel_id] or hotels
    if not hotels:
        hotels = [None]
    results = []
    for h in hotels:
        frames, seqs, unscheduled = _build_days(ctx, h, pinned, frozen)
        days, notes = _finalize(ctx, h, frames, seqs, frozen)
        cost = compute_cost(ctx, days, h)
        # 超预算：从费用最高的可选项开始移除
        for _ in range(12):
            if ctx.budget is None or cost.total <= ctx.budget:
                break
            cands = []
            for d, seq in seqs.items():
                for s in seq:
                    if s.fixed_start is None and not s.placeholder and s.priority != "must":
                        extra = _stop_cost(ctx, s)[0] - (PLACEHOLDER_MEAL_COST * ctx.people if s.category == "restaurant" else 0)
                        if extra > 0:
                            cands.append((extra, d, s))
            if not cands:
                break
            extra, d, s = max(cands, key=lambda x: x[0])
            i = seqs[d].index(s)
            seqs[d] = seqs[d][:i] + ([_placeholder(d, s.meal_slot or "lunch")] if s.category == "restaurant" else []) + seqs[d][i + 1:]
            unscheduled.append(Unscheduled(place_id=s.place_id, name=s.name, priority=s.priority,  # type: ignore[arg-type]
                                           reason=f"为满足总预算 {ctx.budget:.0f} 元而移除（可省约 {extra:.0f} 元）"))
            days, notes = _finalize(ctx, h, frames, seqs, frozen)
            cost = compute_cost(ctx, days, h)
        ok, why = _hotel_ok(ctx, h) if h else (True, "")
        must_missing = sum(1 for u in unscheduled if u.priority == "must")
        n_sched = sum(1 for dp in days for it in dp.items if it.place_id and it.kind in ("visit", "meal"))
        travel = sum(it.transit_from_prev.minutes for dp in days for it in dp.items)
        over = 1 if (ctx.budget is not None and cost.total > ctx.budget) else 0
        key = (0 if ok else 1, must_missing, over, -n_sched, travel + (cost.hotel / 10))
        results.append((key, h, days, unscheduled, cost, notes, why, travel))
    results.sort(key=lambda r: r[0])
    key, h, days, unscheduled, cost, notes, why, travel = results[0]
    if h is not None:
        h = h.model_copy(deep=True)
        parts = [f"每天往返与景点间接驳共约 {travel} 分钟"]
        if h.nightly_price is not None:
            parts.append(f"房价 {h.nightly_price:.0f} 元/晚（{ '演示价' if h.price_status == 'demo' else '未核实'}）")
        if len(results) > 1:
            others = "；".join(f"{r[1].name}：{'房价超限（' + r[6] + '）' if r[6] else '接驳约 ' + str(r[7]) + ' 分钟、房价 ' + (format(r[1].nightly_price, '.0f') if r[1].nightly_price is not None else '未知')}"
                               for r in results[1:] if r[1])
            parts.append(f"对比了 {len(results)} 家候选（{others}）")
        if why:
            parts.append(f"注意：{why}")
        h.reason = "；".join(parts)
    itin = Itinerary(trip_id=ctx.trip_id, city=ctx.city, start_date=ctx.dates[0], end_date=ctx.dates[-1], days=days, hotel=h,
                     cost=cost, unscheduled=unscheduled, base_version=base_version, change_reason=reason, planner_notes=notes)
    return itin
