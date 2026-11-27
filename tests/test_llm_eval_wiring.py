"""run_llm_eval.py 需要真实模型才有意义；这里只用假模型验证脚本的接线和计分逻辑能跑通。"""
import json
import sys

import pytest

from tests.conftest import PRE, FakeLLM, make_trip, resolve_ambiguous
from travel_agent.config import PROJECT_ROOT
from travel_agent.llm.client import set_llm
from travel_agent.models import NoteExtraction

sys.path.insert(0, str(PROJECT_ROOT / "eval"))


def test_refuses_to_run_without_real_model(env):
    import run_llm_eval
    with pytest.raises(SystemExit) as e:
        run_llm_eval.main()
    assert "不会用回放数据冒充" in str(e.value)


def test_scoring_and_direct_plan_wiring(svc):
    import run_llm_eval
    gold = NoteExtraction.model_validate_json(json.loads((run_llm_eval.REPLAY / "demo_datong_food.joint.json").read_text(encoding="utf-8"))["output"])
    pred = gold.model_copy(deep=True)
    pred.places = pred.places[:3]
    pred.places[0].dishes = []
    s = run_llm_eval.score_extraction(pred, gold)
    assert (s["gold_places"], s["place_hit"], s["branch_hit"], s["price_gold"], s["price_hit"]) == (5, 3, 1, 3, 2) and (s["dish_gold"], s["dish_hit"]) == (7, 3)
    trip = make_trip(svc)
    svc.import_demo(trip, with_priorities=True)
    resolve_ambiguous(svc, trip)
    svc.feedback(trip, "我不吃辣，总预算3000元", today=PRE)
    set_llm(FakeLLM([{"hotel_name": "演示酒店·城墙景观店", "days": [{"date": "2026-12-05", "items": [
        {"name": "云冈石窟", "start": "10:10", "end": "12:00"}, {"name": "老街麻辣兔头", "start": "12:10", "end": "13:00"},
        {"name": "编造的景点", "start": "13:00", "end": "14:00"}]}, {"date": "2026-12-06", "items": [{"name": "华严寺", "start": "17:30", "end": "18:20"}]}]}]))
    it = run_llm_eval.direct_llm_plan(svc, trip, "u1", "大同")
    from travel_agent.planning.replan import run_validate
    codes = {v.code for v in run_validate(svc.store, svc.hub(), "u1", trip, it) if v.severity == "hard"}
    assert {"transit_gap", "diet", "return_missing", "must_missing"} <= codes and "编造的景点" not in [x.name for _, x in it.all_items()]
