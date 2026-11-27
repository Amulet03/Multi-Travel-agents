"""LangGraph 工作流：选城/确认中断、直接规划、多轮修改保留约束、局部调整、21:00 复核、重启恢复、去重与版本冲突。"""
from datetime import datetime, timezone

from tests.conftest import D0, D1, D2, PRE, make_trip, resolve_ambiguous
from travel_agent.memory.requirements import diet_items, effective
from travel_agent.scheduler.nightly import due_check, inject_sim_event, tick
from travel_agent.storage import db


def names(it, d=None):
    return [x.name for dd, x in it.all_items() if d is None or dd == d]


def find(it, name):
    return next((d, x) for d, x in it.all_items() if x.name == name)


def at(day, hhmm="21:00"):
    return datetime.fromisoformat(f"{day}T{hhmm}:00")       # 未带时区：按目的地当地时间


def test_graph_is_real_langgraph_with_expected_nodes(svc):
    g = svc.graph.get_graph()
    assert {"main_router", "load_requirements", "parse_notes", "evaluate_cities", "select_city", "prepare_planning", "schedule", "validate",
            "revise", "present_draft", "confirm_draft", "save_itinerary", "apply_feedback", "refresh_facts", "locate_affected",
            "local_replan", "global_check", "widen", "present_changes"} <= set(g.nodes)
    assert type(svc.graph).__module__.startswith("langgraph")


def test_recommend_select_plan_confirm_full_loop(svc):
    trip = make_trip(svc)
    svc.import_demo(trip, with_priorities=True)
    resolve_ambiguous(svc, trip)
    res = svc.feedback(trip, "我不吃辣，总预算3000元，酒店每晚不超过400元", today=PRE)
    assert res["outcome"]["status"] == "requirements_updated" and res["pending"] is None
    res = svc.recommend(trip, today=PRE)
    assert res["pending"]["kind"] == "select_city" and [o["city"] for o in res["city_options"]][0] == "大同"
    assert svc.itinerary(trip) is None                                   # 选城前没有正式行程
    res = svc.choose_city(trip, "大同")
    assert res["pending"]["kind"] == "confirm_plan" and svc.itinerary(trip) is None   # 草案未确认前不落正式行程
    res = svc.confirm(trip)
    assert res["outcome"] == {"status": "saved", "version": 1, "message": "已保存为正式行程 v1。"}
    it = svc.itinerary(trip)
    assert it.version == 1 and it.status == "confirmed" and it.city == "大同" and len(it.days) == 2 and it.packing
    assert svc.store.get_trip(trip)["status"] == "active" and svc.store.get_trip(trip)["timezone"] == "Asia/Shanghai"


def test_explicit_city_goes_straight_to_planning(svc):
    trip = make_trip(svc)
    svc.import_demo(trip, with_priorities=True)
    res = svc.plan_city(trip, "天津", today=PRE)
    assert res["pending"]["kind"] == "confirm_plan" and res["city_options"] == []     # 没有经过选城
    assert not any("候选城市" in l for l in res["log"])
    svc.confirm(trip)
    assert svc.itinerary(trip).city == "天津" and "狗不理(山东路总店)" not in names(svc.itinerary(trip))   # 用户标为不去的没有排


def test_invalid_city_choice_and_reject_leave_no_itinerary(svc):
    trip = make_trip(svc)
    svc.import_demo(trip, with_priorities=True)
    svc.recommend(trip, today=PRE)
    assert svc.choose_city(trip, "火星")["outcome"]["status"] == "cancelled"
    svc.plan_city(trip, "大同", today=PRE)
    assert svc.reject(trip)["outcome"]["status"] == "rejected" and svc.itinerary(trip) is None


def test_modify_during_draft_replans_with_new_requirement(svc):
    trip = make_trip(svc)
    svc.import_demo(trip, with_priorities=True)
    resolve_ambiguous(svc, trip)
    svc.plan_city(trip, "大同", today=PRE)
    res = svc.feedback(trip, "我不吃辣，不去九龙壁", today=PRE)           # 在确认草案时直接提修改
    assert res["pending"]["kind"] == "confirm_plan"
    svc.confirm(trip)
    it = svc.itinerary(trip)
    assert it.version == 1 and "九龙壁" not in names(it) and "老街麻辣兔头" not in names(it)


def test_one_sentence_change_keeps_unrelated_constraints(svc, planned):
    trip = planned
    v1 = svc.itinerary(trip)
    d, yg = find(v1, "云冈石窟")
    assert d == D2
    svc.mark_reserved(trip, yg.item_id)
    assert find(v1, "华严寺")[1].start >= "13:00"
    res = svc.feedback(trip, "明天下午换室内", today=D1)
    assert res["pending"]["kind"] == "confirm_plan"
    assert svc.itinerary(trip).version == 1                               # 确认前正式行程不变
    assert svc.confirm(trip)["outcome"]["version"] == 2
    v2 = svc.itinerary(trip)
    a = svc.ledger(trip).active()
    # 旧要求全部还在
    assert diet_items(a) == {"辣"} and effective(a, "budget_total").params["amount"] == 3000
    assert effective(a, "hotel_price_max", D1).params["amount"] == 400
    assert effective(a, "indoor_only", D2, "afternoon") and effective(a, "indoor_only", D1, "afternoon") is None
    # 新要求被满足：第二天下午没有室外/未知活动
    for x in v2.days[1].items:
        if x.kind == "visit" and x.end > "13:00":
            assert x.indoor is True, x.name
    assert "华严寺" not in names(v2, D2)
    # 旧约束仍被满足：预约、返程、预算、不吃辣
    _, yg2 = find(v2, "云冈石窟")
    assert (yg2.start, yg2.end, yg2.booking.status) == (yg.start, yg.end, "reserved")
    assert v2.days[-1].items[-1].kind == "depart" and v2.days[-1].items[-1].end == "18:30"
    assert v2.cost.total <= 3000 and "老街麻辣兔头" not in names(v2) and v2.hard_violations == []
    # 局部调整：第一天完全没动
    assert [(x.name, x.start, x.end) for x in v2.days[0].items] == [(x.name, x.start, x.end) for x in v1.days[0].items]
    diff = svc.store.list_versions(trip)[-1]["diff_json"]                 # 每个版本都留有“改了什么、为什么”
    assert "华严寺" in diff and "明天下午换室内" in diff and "局部调整" in diff   # 说明改了什么、为什么


def test_multi_round_changes_accumulate_without_losing_earlier_ones(svc, planned):
    trip = planned
    for text in ["明天下午换室内", "今天累了，少走点", "今晚酒店可以600元"]:
        res = svc.feedback(trip, text, today=D1)
        if res["pending"]:
            svc.confirm(trip)
    a = svc.ledger(trip).active()
    assert diet_items(a) == {"辣"} and effective(a, "budget_total").params["amount"] == 3000
    assert effective(a, "indoor_only", D2, "afternoon") and effective(a, "pace_relaxed", D1) and not effective(a, "pace_relaxed", D2)
    assert effective(a, "hotel_price_max", D1).params["amount"] == 600 and effective(a, "hotel_price_max", D2).params["amount"] == 400
    it = svc.itinerary(trip)
    assert it.hard_violations == [] and it.cost.total <= 3000 and it.days[-1].items[-1].end == "18:30"
    assert sum(x.kind == "visit" for x in it.days[0].items) <= 3          # “今天少走”只收紧了今天
    res = svc.feedback(trip, "取消今晚的酒店例外", today=D1)
    assert effective(svc.ledger(trip).active(), "hotel_price_max", D1).params["amount"] == 400
    assert res["outcome"]["status"] in ("no_change", "awaiting_confirm")


def test_feedback_that_changes_nothing_keeps_plan_without_asking(svc, planned):
    res = svc.feedback(planned, "总预算3000元", today=D1)
    assert res["outcome"]["status"] == "no_change" and res["pending"] is None and svc.itinerary(planned).version == 1


def test_budget_cut_triggers_wider_replan_within_budget(svc, planned):
    trip = planned
    before = svc.itinerary(trip).cost.total
    res = svc.feedback(trip, "预算改成1800", today=PRE)
    assert res["pending"]["kind"] == "confirm_plan" and "扩大为重排剩余全部行程" in res["outcome"]["message"]
    svc.confirm(trip)
    it = svc.itinerary(trip)
    assert it.cost.total <= 1800 < before and it.hard_violations == []
    assert {"云冈石窟", "凤临阁"} <= set(names(it))                         # 必去仍保留
    assert any("为满足总预算" in u.reason for u in it.unscheduled)


def test_nightly_rain_adjusts_and_keeps_reservation(svc, planned):
    trip = planned
    v1 = svc.itinerary(trip)
    assert find(v1, "善化寺")[1].start < "12:00" and find(v1, "善化寺")[0] == D1
    svc.mark_reserved(trip, find(v1, "云冈石窟")[1].item_id)
    inject_sim_event(svc.store, "rain_morning", "大同", D1)
    res = svc.nightly_check(trip, now=at(D0), trigger="simulated")
    assert res["status"] == "done_draft" and res["pending"]["kind"] == "confirm_plan" and res["target_date"] == D1
    assert "模拟注入的天气事件（非真实预报）" in res["message"] and "善化寺" in res["message"]
    assert any(c["item"] == "天气" and c["changed"] for c in res["outcome"]["checks"])
    assert svc.itinerary(trip).version == 1                               # 等待确认，未自动替换
    svc.confirm(trip)
    v2 = svc.itinerary(trip)
    assert not any(x.kind == "visit" and x.indoor is not True and x.start < "12:00" for x in v2.days[0].items)
    assert find(v2, "云冈石窟")[1].booking.status == "reserved"
    assert [(x.name, x.start) for x in v2.days[1].items] == [(x.name, x.start) for x in svc.itinerary(trip, 1).days[1].items]
    assert v2.hard_violations == [] and any("雨" in t for t in v2.days[0].clothing)


def test_nightly_no_change_is_recorded_and_duplicates_are_ignored(svc, planned):
    trip = planned
    res = svc.nightly_check(trip, now=at(D1), trigger="simulated")
    assert res["status"] == "done_no_change" and res["pending"] is None and svc.itinerary(trip).version == 1
    ev = svc.store.scheduled_events(trip)
    assert len(ev) == 1 and ev[0]["status"] == "done_no_change" and ev[0]["target_date"] == D2 and ev[0]["result"]["checks"]
    again = svc.nightly_check(trip, now=at(D1, "21:07"), trigger="scheduled")
    assert again["status"] == "duplicate" and len(svc.store.scheduled_events(trip)) == 1 and svc.itinerary(trip).version == 1


def test_due_check_uses_destination_local_time_and_active_trips_only(svc, planned):
    trip = svc.store.get_trip(planned)
    it = svc.itinerary(planned)
    utc = lambda h: datetime(2026, 12, 5, h, 0, tzinfo=timezone.utc)   # noqa: E731
    assert due_check(trip, it, utc(12)) is None                         # 北京时间 20:00
    assert due_check(trip, it, utc(13)) == (D1, D2)                     # 北京时间 21:00
    assert due_check(trip, it, datetime(2026, 12, 6, 13, 0, tzinfo=timezone.utc)) is None   # 最后一晚：次日不在行程内
    assert due_check({**trip, "status": "planning"}, it, utc(13)) is None
    assert due_check({**trip, "timezone": "America/New_York"}, it, utc(13)) is None          # 按目的地时区，纽约此时是早上
    out = tick(now=utc(13))                                             # 独立调度器入口：扫描全部有效旅行
    assert [o["status"] for o in out] == ["done_no_change"]
    assert [o["status"] for o in tick(now=utc(13))] == ["duplicate"]     # 5 分钟后再次唤醒：不重复执行
    assert [e["trigger"] for e in svc.store.scheduled_events(planned)] == ["scheduled"]


def test_closed_venue_and_cancelled_booking_invalidate_even_locked_items(svc, planned):
    trip = planned
    v1 = svc.itinerary(trip)
    d, mu = find(v1, "大同市博物馆")
    svc.mark_reserved(trip, mu.item_id)                                   # 已预约并锁定
    inject_sim_event(svc.store, "booking_cancelled", "大同", d, place_id=mu.place_id, reason="场馆临时闭馆，预约取消")
    res = svc.nightly_check(trip, now=at(D0), trigger="simulated")
    assert res["status"] == "done_draft" and "预约已取消" in res["message"]
    svc.confirm(trip)
    v2 = svc.itinerary(trip)
    assert "大同市博物馆" not in names(v2)                                # 不因“锁定”保留不可执行的安排
    assert not any(v.code in ("kept_removed", "booking_cancelled") for v in v2.violations)
    d2, hy = find(v2, "华严寺")
    inject_sim_event(svc.store, "venue_closed", "大同", d2, place_id=hy.place_id, reason="临时维修")
    res = svc.nightly_check(trip, now=at(D1), trigger="simulated")
    assert res["status"] == "done_draft" and "临时关闭" in res["message"]
    svc.confirm(trip)
    assert "华严寺" not in names(svc.itinerary(trip)) and svc.itinerary(trip).version == 3


def test_reservation_conflict_is_reported_not_silently_dropped(svc, planned):
    trip = planned
    _, hy = find(svc.itinerary(trip), "华严寺")                            # 室外、在第二天下午
    svc.mark_reserved(trip, hy.item_id)
    res = svc.feedback(trip, "明天下午换室内", today=D1)
    msg = res["outcome"]["message"]
    assert "已预约/锁定的安排与当前要求之间的矛盾" in msg and "华严寺" in msg and "需要你决定" in msg
    if res["pending"]:
        draft = svc.store.get_draft(res["outcome"]["draft_id"])["itinerary"]
        assert find(draft, "华严寺")[1].booking.status == "reserved"      # 预约仍保留，交给用户取舍


def test_restart_resumes_pending_choice_without_reimport(svc, env):
    from travel_agent.service import TripService
    trip = make_trip(svc)
    svc.import_demo(trip, with_priorities=True)
    resolve_ambiguous(svc, trip)
    svc.feedback(trip, "我不吃辣", today=PRE)
    assert svc.recommend(trip, today=PRE)["pending"]["kind"] == "select_city"
    n_log, n_llm = len(svc.store.import_log(trip)), sum(c["calls"] for c in svc.store.call_stats() if c["kind"] == "llm")
    del svc
    db._store = None                                                      # 模拟服务重启：丢掉全部内存对象
    svc2 = TripService()
    p = svc2.pending(trip)
    assert p and p["kind"] == "select_city" and [o["city"] for o in p["options"]][0] == "大同"
    res = svc2.choose_city(trip, "大同")
    assert res["pending"]["kind"] == "confirm_plan"
    assert len(svc2.store.import_log(trip)) == n_log                      # 没有重新导入笔记
    assert sum(c["calls"] for c in svc2.store.call_stats() if c["kind"] == "llm") == n_llm   # 没有重新提取
    del svc2
    db._store = None
    svc3 = TripService()
    assert svc3.pending(trip)["kind"] == "confirm_plan"
    assert svc3.confirm(trip)["outcome"]["status"] == "saved"
    assert diet_items(svc3.ledger(trip).active()) == {"辣"} and svc3.itinerary(trip).version == 1


def test_stale_draft_cannot_overwrite_newer_version(svc, planned):
    trip = planned
    inject_sim_event(svc.store, "rain_morning", "大同", D1)
    res = svc.nightly_check(trip, now=at(D0), trigger="simulated")       # 旧任务：基于 v1 的草案，等待确认
    assert res["pending"]["kind"] == "confirm_plan"
    newer = svc.itinerary(trip).model_copy(deep=True)
    newer.change_reason = "用户在另一处确认的新修改"
    ok, v, _ = svc.store.commit_itinerary(newer, expected_base=1)        # 期间用户的新修改先确认成了 v2
    assert ok and v == 2
    out = svc.confirm(trip)                                               # 再确认旧草案
    assert out["outcome"]["status"] == "stale" and "未覆盖新版本" in out["outcome"]["message"]
    cur = svc.itinerary(trip)
    assert cur.version == 2 and cur.change_reason == "用户在另一处确认的新修改"
    assert [v["version"] for v in svc.store.list_versions(trip)] == [1, 2]


def test_scheduled_event_with_old_version_is_discarded(svc, planned):
    res = svc.send(planned, {"type": "scheduled_check", "target_date": D2, "today": D1, "base_version": 0})
    assert res["outcome"]["status"] == "stale" and res["pending"] is None and svc.itinerary(planned).version == 1


def test_failed_check_is_recorded_and_retried_with_limit(svc, planned, monkeypatch):
    trip = planned
    monkeypatch.setattr(svc, "send", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("天气接口超时")))
    for _ in range(3):
        assert svc.nightly_check(trip, now=at(D1))["status"] == "failed"
    ev = svc.store.scheduled_events(trip)[0]
    assert ev["attempts"] == 3 and ev["status"] == "failed" and "天气接口超时" in ev["result"]["error"]
    assert svc.nightly_check(trip, now=at(D1))["status"] == "duplicate"   # 达到上限后不再重试
    monkeypatch.undo()


def test_trips_and_users_are_isolated(svc, planned):
    other = make_trip(svc, user="u2")
    assert svc.places(other) == [] and svc.itinerary(other) is None and svc.ledger(other).active() == []
    assert svc.pending(other) is None and svc.state(other) == {}
    svc.feedback(other, "总预算500元", today=PRE)
    assert effective(svc.ledger(planned).active(), "budget_total").params["amount"] == 3000


def test_day_reference_outside_trip_asks_instead_of_recording(svc, planned):
    res = svc.feedback(planned, "明天下午换室内", today=PRE)              # 出发前一周说“明天”
    assert res["outcome"]["status"] == "need_clarification" and "不在本次行程" in res["outcome"]["message"]
    assert not [r for r in svc.ledger(planned).active() if r.kind == "indoor_only"] and svc.itinerary(planned).version == 1
    res = svc.feedback(planned, "第二天下午换室内", today=PRE)
    assert res["pending"]["kind"] == "confirm_plan" and effective(svc.ledger(planned).active(), "indoor_only", D2, "afternoon")
