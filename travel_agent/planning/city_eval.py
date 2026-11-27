"""目的地评估：按“本次条件下重点收藏能兑现多少”比较候选城市，而不是按收藏数量。

每个城市：查询往返交通与天气（相互独立，线程池并行）→ 用同一个排程器粗排
→ 统计必去/可选收藏实际排上了多少、预计花费、可用游玩时间、预约与天气风险 → 打分并给出理由。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from travel_agent.models import CityOption, Unscheduled
from travel_agent.planning.common import DEFAULT_DAY_END, build_context, fmt, hm
from travel_agent.planning.replan import run_validate
from travel_agent.planning.scheduler import day_frame, plan
from travel_agent.providers.hub import DataHub
from travel_agent.storage.db import Store

W_MUST, W_OPT = 3.0, 1.0
HOME_BY, LEAVE_HOME = 21 * 60 + 30, 8 * 60     # 没有给出车次时的粗略假设：早 8 点出发、晚 9 点半前到家


def candidate_cities(store: Store, trip_id: str) -> dict[str, list]:
    out: dict[str, list] = {}
    for p in store.get_places(trip_id):
        if p.city and p.priority != "skip" and p.category in ("attraction", "restaurant", "other"):
            out.setdefault(p.city.rstrip("市"), []).append(p)
    return out


def _evaluate(store: Store, hub: DataHub, user_id: str, trip_id: str, city: str, places: list) -> CityOption:
    trip = store.get_trip(trip_id)
    params = trip["params"]
    opt = CityOption(city=city, score=0.0)
    ctx = build_context(store, hub, user_id, trip_id, city)
    if not ctx.dates:
        opt.feasible = False
        opt.unknowns.append("还没有填写出行日期")
        return opt
    ic = ctx.intercity
    assumed = []
    if ic is not None and ic.value:
        h = float(ic.value["hours_one_way"])
        opt.roundtrip_hours, opt.intercity_cost, opt.intercity_status = round(2 * h, 1), ic.value["cost_one_way"] * 2 * ctx.people, ic.status
        if not ctx.arrive_time:
            ctx.arrive_time = fmt(LEAVE_HOME + int(h * 60))
            assumed.append(f"假设早 8 点出发，约 {ctx.arrive_time} 到达")
        if not ctx.return_time:
            ctx.return_time = fmt(HOME_BY - int(h * 60))
            assumed.append(f"假设 21:30 前到家，需乘 {ctx.return_time} 前后的车返程")
    else:
        opt.unknowns.append(f"从{params.origin or '出发地'}到{city}的往返耗时和费用未知，无法判断时间是否够用")
        opt.intercity_status = "unverified"

    itin = plan(ctx)
    sched = {it.place_id for _, it in itin.all_items() if it.place_id}
    for p in places:
        is_must = p.priority == "must"
        opt.must_total += is_must
        opt.favorites_total += 1
        if p.place_id in sched:
            opt.must_scheduled += is_must
            opt.favorites_scheduled += 1
            opt.scheduled_names.append(p.name)
    opt.dropped = [u for u in itin.unscheduled if any(p.place_id == u.place_id for p in places)]
    opt.est_total_cost = itin.cost.total
    frames = [day_frame(ctx, i, itin.hotel) for i in range(len(ctx.dates))]
    opt.usable_hours = round(sum(max(0, f.deadline - f.t0) for f in frames) / 60, 1)

    wet = []
    statuses = set()
    descs = []
    for d in ctx.dates:
        w = ctx.weather.get(d)
        if w is None or w.value is None:
            opt.unknowns.append(f"{d} 天气未知")
            continue
        statuses.add(w.status)
        v = w.value
        descs.append(f"{d[5:]} {v.get('condition')} {v.get('temp_min')}~{v.get('temp_max')}℃")
        wet += [(d, p) for p in v.get("wet_parts", [])]
    opt.weather_summary = "；".join(descs)
    opt.weather_status = "confirmed" if statuses == {"confirmed"} else ("seasonal" if "seasonal" in statuses else (next(iter(statuses)) if statuses else "unverified"))  # type: ignore[assignment]
    if opt.weather_status == "seasonal":
        opt.risks.append("日期较远，天气只是季节参考，不是预报")
    if wet:
        opt.risks.append(f"{len(wet)} 个时段有降水可能，室外安排可能受影响")
    for dp in itin.days:
        for it in dp.items:
            if it.booking.required is True:
                opt.booking_alerts.append(f"{it.name}：{it.booking.rule or '需预约'}")

    budget = ctx.budget
    over = budget is not None and itin.cost.total > budget
    missing = opt.must_total - opt.must_scheduled
    opt.feasible = not over and missing == 0 and ic is not None and bool(ic.value)
    opt.score = round(W_MUST * opt.must_scheduled + W_OPT * (opt.favorites_scheduled - opt.must_scheduled) - 2 * W_MUST * missing
                      - (5 if over else 0) - 1.0 * len(wet) - 0.3 * (opt.roundtrip_hours or 0) - (3 if not (ic and ic.value) else 0), 2)

    opt.reasons.append(f"收藏 {opt.favorites_total} 处，本次能安排 {opt.favorites_scheduled} 处；必去 {opt.must_total} 处中排上 {opt.must_scheduled} 处")
    if opt.roundtrip_hours is not None:
        opt.reasons.append(f"往返约 {opt.roundtrip_hours} 小时，两天里可游玩时间约 {opt.usable_hours} 小时" + (f"（{'；'.join(assumed)}）" if assumed else ""))
    opt.reasons.append(f"预计总花费约 {itin.cost.total:.0f} 元" + (f"，{'超出' if over else '不超过'}预算 {budget:.0f} 元" if budget is not None else "（未设预算）"))
    if missing:
        opt.risks.append("有必去地点排不进去：" + "；".join(f"{u.name}（{u.reason}）" for u in opt.dropped if u.priority == "must"))
    if over:
        opt.risks.append("按当前预算无法完成这些安排")
    hard = [v for v in run_validate(store, hub, user_id, trip_id, itin) if v.severity == "hard" and v.code not in ("must_missing", "budget")]
    if hard:
        opt.risks.append("粗排存在冲突：" + "；".join(v.message for v in hard[:2]))
    if any(n for n in itin.cost.notes if "演示" in n or "估算" in n):
        opt.unknowns.append("费用含演示/估算数据，以实际预订为准")
    return opt


def evaluate_cities(store: Store, hub: DataHub, user_id: str, trip_id: str, max_cities: int = 3) -> list[CityOption]:
    cands = candidate_cities(store, trip_id)
    # 收藏数量只用于截取候选范围，不参与排名
    cities = sorted(cands, key=lambda c: -sum(3 if p.priority == "must" else 1 for p in cands[c]))[:max_cities]
    if not cities:
        return []
    with ThreadPoolExecutor(max_workers=min(4, len(cities))) as ex:   # 各城市的查询与粗排互不依赖，可并行
        opts = list(ex.map(lambda c: _evaluate(store, hub, user_id, trip_id, c, cands[c]), cities))
    opts.sort(key=lambda o: (not o.feasible, -o.score))
    for i, o in enumerate(opts, start=1):
        o.rank = i
    return opts
