"""排程、独立校验、选城、衣物、外部数据标注。"""
import httpx

from tests.conftest import D1, D2, PRE, make_trip, resolve_ambiguous
from travel_agent.models import Booking, DayPlan, Itinerary, PlanItem, Requirement, Transit
from travel_agent.planning import clothing
from travel_agent.planning.city_eval import evaluate_cities
from travel_agent.planning.common import build_context
from travel_agent.planning.scheduler import plan
from travel_agent.planning.validator import validate
from travel_agent.providers.hub import AMapMaps, DataHub, OpenMeteoWeather, estimate_route


def setup(svc, text="我不吃辣，总预算3000元，酒店每晚不超过400元", **kw):
    trip = make_trip(svc, **kw)
    svc.import_demo(trip, with_priorities=True)
    resolve_ambiguous(svc, trip)
    if text:
        svc.feedback(trip, text, today=PRE)
    return trip


def codes(vs, sev=None):
    return {v.code for v in vs if sev is None or v.severity == sev}


def test_plan_respects_requirements_and_explains_unscheduled(svc):
    trip = setup(svc)
    ctx = build_context(svc.store, svc.hub(), "u1", trip, "大同")
    it = plan(ctx)
    names = [x.name for _, x in it.all_items()]
    assert "云冈石窟" in names and "凤临阁" in names                           # 必去都排上
    assert "老街麻辣兔头" not in names
    assert any(u.name == "老街麻辣兔头" and "不吃辣" in u.reason for u in it.unscheduled)   # 放不进去的说明原因
    assert all(u.reason for u in it.unscheduled)
    assert it.hotel.nightly_price <= 400 and "对比了 3 家候选" in it.hotel.reason and it.hotel.price_status == "demo"
    assert it.cost.total <= 3000 and it.cost.total == round(it.cost.intercity + it.cost.hotel + it.cost.tickets + it.cost.meals + it.cost.local_transport, 1)
    dep = it.days[-1].items[-1]
    assert dep.kind == "depart" and dep.end == "18:30" and dep.start <= "18:00"
    assert it.days[0].items[0].kind == "arrive" and it.days[0].items[1].start >= "10:26"
    for d in it.days:                                                          # 每天都留了吃饭时间
        assert sum(x.kind == "meal" for x in d.items) >= 1
        for a, b in zip(d.items, d.items[1:]):
            assert a.end <= b.start
    # 没有算路数据时明确标为直线估算
    assert all(x.transit_from_prev.basis in ("straight_line_estimate", "none") for _, x in it.all_items())


def test_closed_weekday_is_not_scheduled(svc):
    trip = setup(svc, start_date="2026-12-07", end_date="2026-12-07", arrive_time="09:00", return_time="21:00")   # 周一
    it = plan(build_context(svc.store, svc.hub(), "u1", trip, "大同"))
    assert "大同市博物馆" not in [x.name for _, x in it.all_items()]
    assert any(u.name == "大同市博物馆" and "闭馆" in u.reason for u in it.unscheduled)


def item(name, start, end, lat=40.09, lng=113.30, **kw):
    kw.setdefault("booking", Booking(required=False))
    kw.setdefault("hours_status", "confirmed")
    kw.setdefault("open_time", "08:00"); kw.setdefault("close_time", "22:00")
    return PlanItem(kind=kw.pop("kind", "visit"), place_id=kw.pop("place_id", "p_" + name), name=name, start=start, end=end, lat=lat, lng=lng,
                    indoor=kw.pop("indoor", True), **kw)


def itin(items, cost_total=0.0, **kw):
    it = Itinerary(trip_id="t", city="大同", start_date=D1, end_date=D1, days=[DayPlan(date=D1, items=items)], **kw)
    it.cost.total = cost_total
    return it


def req(kind, params, **kw):
    return Requirement(user_id="u", trip_id="t", kind=kind, content=kind, params=params, scope=kw.pop("scope", "trip"), **kw)


def test_validator_detects_each_violation_type(svc):
    hub = svc.hub()
    far = dict(lat=40.11, lng=113.13)   # 云冈一带，离市区约 14 公里
    its = [item("A", "09:00", "10:30"), item("B", "10:00", "11:00"),                       # 重叠
           item("C", "11:05", "12:00", **far),                                              # 交通衔接不够
           item("D", "12:40", "13:30", open_time="14:00", close_time="17:00", **far),       # 营业时间
           item("E", "14:00", "15:00", booking=Booking(required=True, status="reserved", slot_start="16:00", slot_end="17:00"), **far),  # 预约时段
           item("F", "15:00", "16:00", booking=Booking(required=True), **far),              # 需预约未预约 → 提醒
           item("G", "16:00", "17:00", open_time=None, close_time=None, hours_status="unverified", booking=Booking(), **far),  # 未知 → 不算通过
           item("H", "17:00", "17:30", indoor=False, **far),
           PlanItem(kind="depart", name="返程", start="18:20", end="18:30", lat=40.006, lng=113.353)]
    reqs = [req("budget_total", {"amount": 1000}), req("indoor_only", {}, scope="segment", scope_date=D1, scope_part="afternoon")]
    vs = validate(itin(its, cost_total=1500), reqs, hub, budget=1000, return_time="18:30", must_names={"p_missing": "必去X"})
    hard, soft, unk = codes(vs, "hard"), codes(vs, "soft"), codes(vs, "unknown")
    assert {"overlap", "transit_gap", "opening_hours", "booking_slot", "budget", "return", "indoor", "must_missing"} <= hard
    assert "booking_todo" in soft
    assert {"hours_unknown", "booking_unknown"} <= unk                       # 未知条件单列，不视为通过
    assert not any(v.code in ("hours_unknown", "booking_unknown") and v.severity != "unknown" for v in vs)


def test_validator_walking_limit_and_locked_items(svc):
    hub = svc.hub()
    walk = Transit(minutes=30, distance_m=2600, mode="walk", basis="straight_line_estimate")
    its = [item("A", "09:00", "10:00"), item("B", "10:40", "11:30", transit_from_prev=walk), item("C", "12:10", "13:00", transit_from_prev=walk)]
    vs = validate(itin(its), [req("walking_limit_km", {"km": 3})], hub)
    assert "walking" in codes(vs, "hard")
    base = itin([item("A", "09:00", "10:00", item_id="x", locked=True, booking=Booking(required=True, status="reserved")),
                 item("Done", "07:00", "08:00", item_id="y", completed=True)])
    moved = itin([item("A", "11:00", "12:00", item_id="x", locked=True)])
    vs = validate(moved, [], hub, base=base)
    assert {"kept_moved", "kept_removed"} <= codes(vs, "hard")
    cancelled = itin([item("A", "09:00", "10:00", booking=Booking(required=True, status="cancelled"))])
    assert "booking_cancelled" in codes(validate(cancelled, [], hub), "hard")


def test_planner_output_passes_independent_validator(svc):
    trip = setup(svc)
    res = svc.plan_city(trip, "大同", today=PRE)
    draft = svc.store.get_draft(res["outcome"]["draft_id"])["itinerary"]
    assert draft.hard_violations == []
    assert {"hours_unverified", "hotel_price_unverified"} <= codes(draft.violations, "unknown")   # 演示数据被如实标为未核实
    assert "booking_todo" in codes(draft.violations, "soft")


def test_city_ranking_is_not_by_favorite_count(svc):
    trip = setup(svc)
    opts = evaluate_cities(svc.store, svc.hub(), "u1", trip)
    assert [o.city for o in opts][0] == "大同" and all(o.feasible for o in opts)
    by = {o.city: o for o in opts}
    assert by["大同"].favorites_total > by["大同"].favorites_scheduled               # 收藏多 ≠ 都能安排
    assert by["洛阳"].roundtrip_hours == 8.0 and by["天津"].roundtrip_hours == 1.2
    assert by["洛阳"].score < by["天津"].score                                       # 收藏数相同，往返更久的排后面
    # 预算收紧后：收藏最多的大同超预算，不再是首选
    svc.feedback(trip, "预算改成1500", today=PRE)
    opts = evaluate_cities(svc.store, svc.hub(), "u1", trip)
    assert opts[0].city == "天津" and opts[0].feasible
    dt = next(o for o in opts if o.city == "大同")
    assert not dt.feasible and dt.favorites_total == max(o.favorites_total for o in opts) and any("预算" in r for r in dt.risks)


def test_unknown_origin_is_reported_not_assumed(svc):
    trip = setup(svc, origin="乌鲁木齐")
    o = evaluate_cities(svc.store, svc.hub(), "u1", trip)[0]
    assert not o.feasible and o.roundtrip_hours is None and any("未知" in u for u in o.unknowns)


def test_clothing_uses_only_verified_laundry_and_no_repacking(svc):
    trip = setup(svc, text="我愿意复穿衣服")
    reqs = svc.ledger(trip).active()
    it = plan(build_context(svc.store, svc.hub(), "u1", trip, "大同"))
    it.hotel.laundry = "service_only"
    out = clothing.advise(it.model_copy(deep=True), reqs)
    assert any("洗烘条件未核实，不按可清洗来减量" in p for p in out.packing)        # “洗衣服务”≠ 自助洗烘
    assert any("羽绒服" in t for t in out.days[0].clothing) and any("演示数据" in n for n in out.clothing_notes)
    it.hotel.laundry = "self_service_verified"
    assert any("只住 1 晚" in p or "复穿" in p for p in clothing.advise(it.model_copy(deep=True), reqs).packing)
    during = clothing.advise(it.model_copy(deep=True), reqs, today=D1, packed=["羽绒服", "毛衣2件"])
    text = " ".join(during.packing + during.clothing_notes)
    assert "不再建议多带" in text and "已带衣物：羽绒服、毛衣2件" in text and "件即可" not in text


def test_route_estimate_is_labelled_not_fake_navigation():
    tr = estimate_route((40.0903, 113.3003), (40.1102, 113.1326))
    assert tr.basis == "straight_line_estimate" and "非真实算路" in tr.source and tr.mode == "taxi" and 14000 < tr.distance_m < 15000


def test_weather_far_date_is_seasonal_not_forecast(env):
    from datetime import date
    seen = []

    def handler(req):
        seen.append(req.url.host)
        if req.url.host == "archive-api.open-meteo.com":
            return httpx.Response(200, json={"daily": {"temperature_2m_max": [3, 4, 2, 1, 5, 3, 2], "temperature_2m_min": [-8] * 7,
                                                       "precipitation_sum": [0, 0, 2.5, 0, 0, 0, 0]}})
        return httpx.Response(200, json={"daily": {"weather_code": [61], "temperature_2m_max": [5], "temperature_2m_min": [-2],
                                                   "precipitation_probability_max": [80]},
                                         "hourly": {"precipitation_probability": [0] * 8 + [80] * 4 + [10] * 12}})
    w = OpenMeteoWeather(transport=httpx.MockTransport(handler))
    far = w.daily("大同", 40.09, 113.3, "2027-05-01", today=date(2026, 11, 27))
    assert far.status == "seasonal" and "不是该日期的天气预报" in far.note and far.value["precip_prob"] is None
    near = w.daily("大同", 40.09, 113.3, "2026-11-29", today=date(2026, 11, 27))
    assert near.status == "confirmed" and near.value["wet_parts"] == ["morning"] and near.value["condition"] == "小雨"
    assert seen == ["archive-api.open-meteo.com", "api.open-meteo.com"]


def test_amap_adapter_parses_mocked_responses(env):
    def handler(req):
        if "place/text" in str(req.url):
            return httpx.Response(200, json={"status": "1", "pois": [{"id": "B0", "name": "华严寺", "location": "113.2916,40.0933",
                                                                       "cityname": "大同市", "adname": "平城区", "address": "下寺坡街", "type": "风景名胜"}]})
        return httpx.Response(200, json={"status": "1", "route": {"paths": [{"distance": "900", "duration": "720"}]}})
    m = AMapMaps("k", transport=httpx.MockTransport(handler))
    poi = m.search_poi("大同", "华严寺")[0]
    assert (poi.lat, poi.lng, poi.district) == (40.0933, 113.2916, "平城区")
    tr = m.route((40.0933, 113.2916), (40.0949, 113.3026))
    assert tr.basis == "routed" and tr.distance_m == 900 and tr.minutes == 12 and tr.mode == "walk"


def test_hotel_poi_without_dated_price_is_unverified(env):
    from travel_agent.planning.scheduler import compute_cost
    from travel_agent.models import HotelChoice
    from travel_agent.planning.common import PlanContext
    ctx = PlanContext(trip_id="t", city="大同", dates=[D1, D2], people=2, reqs=[], stops=[], hotels=[], hub=DataHub())
    c = compute_cost(ctx, [], HotelChoice(place_id="h", name="某酒店", lat=40.0, lng=113.0, nightly_price=None))
    assert c.hotel == 0 and any("酒店价格未知，未计入" in n for n in c.notes)
