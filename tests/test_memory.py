"""要求账本与反馈解析：范围、替换、撤销、单日例外、长期候选。"""
from tests.conftest import D1, D2, make_trip
from travel_agent.memory.feedback import parse_feedback, parse_with_rules
from travel_agent.memory.requirements import Ledger, diet_items, effective

DATES = [D1, D2]


def say(led, text, today=D1):
    fp = parse_with_rules(text, today, DATES, led.active(), ["云冈石窟", "华严寺"])
    return fp, led.apply(fp.ops, text)


def test_diet_is_recorded_and_long_term_needs_confirmation(svc):
    trip = make_trip(svc)
    led = svc.ledger(trip)
    say(led, "我不吃辣")
    r = effective(led.active(), "diet_avoid")
    assert r.kind == "diet_avoid" and r.params == {"items": ["辣"]} and r.scope == "trip" and r.source == "user_explicit" and r.created_at
    pend = led.pending()
    assert len(pend) == 1 and pend[0].scope == "long_term" and pend[0].confirm_status == "pending"
    other = make_trip(svc)                                    # 同一用户的另一趟旅行：未确认的候选不生效
    assert diet_items(svc.ledger(other).active()) == set()
    led.confirm_pending(pend[0].req_id, True)
    assert diet_items(svc.ledger(other).active()) == {"辣"}    # 确认后才成为长期偏好
    assert diet_items(Ledger(svc.store, "someone_else", make_trip(svc, user="someone_else")).active()) == set()   # 不串用户


def test_explicit_long_term_wording(svc):
    led = svc.ledger(make_trip(svc))
    say(led, "我以后都不吃香菜")
    r = effective(led.active(), "diet_avoid")
    assert r.scope == "long_term" and r.trip_id is None and not led.pending()


def test_tired_today_is_day_scoped_without_invented_distance(svc):
    trip = make_trip(svc)
    led = svc.ledger(trip)
    fp, _ = say(led, "今天累了，少走点")
    assert [(o.op, o.kind, o.scope, o.scope_date) for o in fp.ops] == [("override_day", "pace_relaxed", "day", D1)]
    assert fp.ops[0].params == {}                                        # 没有凭空设定公里数
    a = led.active()
    assert effective(a, "pace_relaxed", D1) and effective(a, "pace_relaxed", D2) is None
    assert effective(a, "walking_limit_km", D1) is None and not led.pending()
    assert effective(svc.ledger(make_trip(svc)).active(), "pace_relaxed", D1) is None     # 没有变成长期偏好


def test_hotel_override_tonight_only_then_revoke_restores(svc):
    led = svc.ledger(make_trip(svc))
    say(led, "总预算3000元")
    say(led, "酒店每晚不超过400元，今晚可以600元")
    a = led.active()
    assert effective(a, "hotel_price_max", D1).params["amount"] == 600
    assert effective(a, "hotel_price_max", D2).params["amount"] == 400       # 其余日期仍是 400
    assert effective(a, "budget_total").params["amount"] == 3000             # 放宽今晚房价不取消总预算
    _, msgs = say(led, "取消今晚的酒店例外")
    assert "撤销" in msgs[0]
    a = led.active()
    assert effective(a, "hotel_price_max", D1).params["amount"] == 400       # 恢复原有规则
    assert effective(a, "budget_total").params["amount"] == 3000
    revoked = [r for r in led.all(include_inactive=True) if r.status == "revoked"]
    assert len(revoked) == 1 and revoked[0].params["amount"] == 600          # 历史可追溯


def test_replace_keeps_only_latest_and_unrelated_untouched(svc):
    led = svc.ledger(make_trip(svc))
    say(led, "我不吃辣")
    say(led, "总预算3000元，返程是后天18:30的高铁")
    say(led, "预算改成2500")
    a = led.active()
    assert effective(a, "budget_total").params["amount"] == 2500
    assert sum(r.kind == "budget_total" for r in a) == 1
    assert [r.status for r in led.all(True) if r.kind == "budget_total"].count("superseded") == 1
    assert diet_items(a) == {"辣"} and effective(a, "return_by").params["time"] == "18:30"
    assert len(svc.store.requirement_events("u1", led.trip_id)) == 4          # 每次变更都有事件记录


def test_segment_indoor_and_clarification(svc):
    led = svc.ledger(make_trip(svc))
    fp, _ = say(led, "明天下午换室内")
    o = fp.ops[0]
    assert (o.kind, o.scope, o.scope_date, o.scope_part) == ("indoor_only", "segment", D2, "afternoon")
    fp, msgs = say(led, "换室内")                                            # 没说哪天：不猜，反问
    assert fp.ops == [] and fp.clarification and msgs == []


def test_unparseable_is_kept_soft_not_guessed(svc):
    led = svc.ledger(make_trip(svc))
    fp, _ = say(led, "帮我安排得浪漫一点")
    assert [(o.kind, o.strength) for o in fp.ops] == [("other", "soft")] and "未能结构化" in fp.summary


def test_feedback_path_is_labelled_without_real_llm(svc):
    _, path = parse_feedback("我不吃辣", D1, DATES, [])
    assert "规则解析" in path and "未配置真实大模型" in path


def test_llm_path_is_used_when_real_model_configured(svc):
    from tests.conftest import FakeLLM
    from travel_agent.llm.client import set_llm
    llm = FakeLLM([{"ops": [{"op": "override_day", "kind": "hotel_price_max", "content": "今晚可以600", "params": {"amount": 600},
                             "scope": "day", "scope_date": D1}], "summary": "ok"}])
    set_llm(llm)
    fp, path = parse_feedback("今晚住好点，600以内都行", D1, DATES, [])
    assert "大模型解析" in path and fp.ops[0].params["amount"] == 600 and llm.calls == 1
    assert "<user_message>" in llm.prompts[0] and D1 in llm.prompts[0]
