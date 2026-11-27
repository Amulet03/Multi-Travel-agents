"""需要真实大模型的两组对照（配置 LLM_API_KEY 后运行；本仓库提交时【尚未运行】，因此没有结果文件）。

    python eval/run_llm_eval.py

A. 信息提取：同一模型、同一提示词，对比“只读正文”与“正文 + 图片 OCR”。
   金标准 = demo_data/llm_replay 里人工编写的条目（5 篇自编合成笔记）。
   指标：地点名的精确率/召回率；分店、菜品、价格条目的召回；被证据核对清除/标记的条目数。
B. 行程生成：让同一模型“直接根据要求和候选地点写出两日行程（JSON）”，
   与本系统（结构化要求 + Python 排程 + 独立校验）用同一个校验器计数硬冲突。

样本很小（5 篇合成笔记、SCENARIOS 中的场景），结论只能说明趋势。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
os.environ.setdefault("TRAVEL_DATA_DIR", tempfile.mkdtemp(prefix="ta_llm_eval_"))
os.environ.setdefault("WEATHER_PROVIDER", "fixture")
os.environ.setdefault("MAP_PROVIDER", "fixture")

from pydantic import BaseModel  # noqa: E402

from travel_agent.demo import DEMO_NOTE_KEYS, load_demo_note  # noqa: E402
from travel_agent.ingest import ocr  # noqa: E402
from travel_agent.ingest.extract import _squash, extract_note  # noqa: E402
from travel_agent.llm.client import get_llm, structured_call  # noqa: E402
from travel_agent.memory.requirements import describe  # noqa: E402
from travel_agent.models import Booking, DayPlan, Itinerary, NoteExtraction, PlanItem  # noqa: E402
from travel_agent.planning.common import build_context  # noqa: E402
from travel_agent.planning.replan import run_validate  # noqa: E402
from travel_agent.planning.scheduler import compute_cost  # noqa: E402

REPLAY = ROOT / "demo_data" / "llm_replay" / "extract_note"


def score_extraction(pred: NoteExtraction, gold: NoteExtraction) -> dict:
    key = lambda p: (_squash(p.name.split("(")[0].split("（")[0]), _squash(p.branch or ""))  # noqa: E731
    g, p = {key(x) for x in gold.places}, {key(x) for x in pred.places}
    gn, pn = {k[0] for k in g}, {k[0] for k in p}
    gd = {(key(x)[0], _squash(d.name)) for x in gold.places for d in x.dishes}
    pd_ = {(key(x)[0], _squash(d.name)) for x in pred.places for d in x.dishes}
    gp = {(key(x)[0], _squash(d.name), _squash(d.price_hint)) for x in gold.places for d in x.dishes if d.price_hint}
    pp = {(key(x)[0], _squash(d.name), _squash(d.price_hint or "")) for x in pred.places for d in x.dishes if d.price_hint}
    return {"gold_places": len(gn), "pred_places": len(pn), "place_hit": len(gn & pn), "branch_gold": sum(1 for k in g if k[1]),
            "branch_hit": len({k for k in g if k[1]} & p), "dish_gold": len(gd), "dish_hit": len(gd & pd_), "dish_wrong_owner": len(
                {d for _, d in pd_} & {d for _, d in gd}) - len(gd & pd_), "price_gold": len(gp), "price_hit": len(gp & pp),
            "flagged_uncertain": sum(bool(x.uncertain) for x in pred.places)}


def eval_extraction() -> dict:
    rows = []
    for key in DEMO_NOTE_KEYS:
        f = REPLAY / f"{key}.joint.json"
        if not f.exists():
            continue
        gold = NoteExtraction.model_validate_json(json.loads(f.read_text(encoding="utf-8"))["output"])
        note = load_demo_note(key)
        o = [ocr.image_to_text(i.local_path, image_index=i.index) for i in note.images]
        row = {"note": key}
        for variant, text_only in (("text_only", True), ("joint", False)):
            t0 = time.time()
            pred, _ = extract_note(note, o, trace_id="llm_eval", text_only=text_only)
            row[variant] = {**score_extraction(pred, gold), "elapsed_s": round(time.time() - t0, 2)}
        rows.append(row)
    agg = {v: {k: sum(r[v][k] for r in rows) for k in rows[0][v] if k != "elapsed_s"} for v in ("text_only", "joint")} if rows else {}
    return {"rows": rows, "total": agg}


class DirectItem(BaseModel):
    name: str
    start: str
    end: str


class DirectDay(BaseModel):
    date: str
    items: list[DirectItem]


class DirectPlan(BaseModel):
    hotel_name: str = ""
    days: list[DirectDay]


DIRECT_PROMPT = """你是旅行规划助手。请根据用户要求和候选地点，直接给出完整的分日行程。
只能使用候选地点和候选酒店列表里的名称（原样照抄）；时间用 HH:MM。"""


def direct_llm_plan(svc, trip: str, uid: str, city: str) -> Itinerary:
    """对照组：把同样的候选地点信息和要求（自然语言）交给模型直接生成行程，不做程序排程与校验。"""
    ctx = build_context(svc.store, svc.hub(), uid, trip, city)
    cands = [{"名称": s.name, "类型": s.category, "营业": f"{s.open}-{s.close}" if s.open else "未知", "门票或人均": s.ticket if s.ticket is not None else s.avg_meal_cost,
              "建议时长分钟": s.duration_min, "室内": s.indoor, "必去": s.priority == "must", "坐标": [s.lat, s.lng]} for s in ctx.stops]
    user = json.dumps({"城市": city, "日期": ctx.dates, "人数": ctx.people, "到达": ctx.arrive_time, "返程": ctx.return_time,
                       "要求": [describe(r) for r in ctx.reqs], "候选地点": cands,
                       "候选酒店": [{"名称": h.name, "每晚": h.nightly_price, "坐标": [h.lat, h.lng]} for h in ctx.hotels]}, ensure_ascii=False)
    out = structured_call("direct_plan", DIRECT_PROMPT, user, DirectPlan, trace_id="llm_eval")
    by = {s.name: s for s in ctx.stops}
    days = []
    for d in out.days:
        items = []
        for x in d.items:
            s = by.get(x.name)
            if s is None:
                continue   # 模型编出的地点无法定位，不计入（会体现在必去缺失上）
            items.append(PlanItem(item_id=f"it_{s.place_id}", kind="meal" if s.category == "restaurant" else "visit", place_id=s.place_id, name=s.name,
                                  category=s.category, start=x.start, end=x.end, lat=s.lat, lng=s.lng, indoor=s.indoor, open_time=s.open, close_time=s.close,
                                  hours_status=s.info_status, cost=((s.avg_meal_cost or 0) if s.category == "restaurant" else (s.ticket or 0)) * ctx.people,
                                  booking=Booking(required=(s.booking or {}).get("required"))))
        days.append(DayPlan(date=d.date, items=sorted(items, key=lambda i: i.start)))
    hotel = next((h for h in ctx.hotels if h.name == out.hotel_name), None)
    it = Itinerary(trip_id=trip, city=city, start_date=ctx.dates[0], end_date=ctx.dates[-1], days=days, hotel=hotel)
    it.cost = compute_cost(ctx, days, hotel)
    return it


def eval_direct_planning() -> dict:
    from run_offline_eval import PRE, SCENARIOS, count, new_trip
    from travel_agent.service import TripService
    svc, rows = TripService(), []
    uid = "eval_llm"      # 各场景共用一个用户：同一篇笔记只调用一次模型提取
    for sc in SCENARIOS:
        trip = new_trip(svc, sc, user=uid)
        direct = direct_llm_plan(svc, trip, uid, sc["city"])
        res = svc.plan_city(trip, sc["city"], today=PRE)
        system = svc.store.get_draft(res["outcome"]["draft_id"])["itinerary"]
        from travel_agent.memory.requirements import describe as _d
        rows.append({"id": sc["id"], "requirements": sc["req"], "parsed_requirements": [_d(r) for r in svc.ledger(trip).active()],
                     "direct_llm": count(run_validate(svc.store, svc.hub(), uid, trip, direct)), "system": count(system.violations)})
        print(rows[-1]["id"], "direct", rows[-1]["direct_llm"]["hard"], rows[-1]["direct_llm"]["hard_codes"], "| system", rows[-1]["system"]["hard"], flush=True)
        svc.reject(trip)
    return {"rows": rows, "total_hard_direct_llm": sum(r["direct_llm"]["hard"] for r in rows), "total_hard_system": sum(r["system"]["hard"] for r in rows)}


def main() -> None:
    llm = get_llm()
    if not llm.is_real:
        raise SystemExit("未配置真实大模型（LLM_API_KEY）。这组对照不会用回放数据冒充，请配置后再运行。")
    part = (sys.argv[1:] or ["all"])[0]      # extraction | planning | all（分开跑可避免单次运行过久）
    f = ROOT / "eval" / "results" / "llm_eval.json"
    out = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    out.update({"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "model": llm.name})
    from travel_agent.storage.db import get_store
    if part in ("extraction", "all"):
        out["extraction"] = eval_extraction()
        out["extraction_calls"] = get_store().call_stats("llm_eval")
    if part in ("planning", "all"):
        out["direct_planning"] = eval_direct_planning()
        out["planning_calls"] = get_store().call_stats()
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "direct_planning"}, ensure_ascii=False, indent=1)[:6000])
    if "direct_planning" in out:
        print({k: out["direct_planning"][k] for k in ("total_hard_direct_llm", "total_hard_system")})


if __name__ == "__main__":
    main()
