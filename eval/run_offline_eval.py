"""离线评测（固定样本，可复现，不需要网络和模型密钥）。

    python eval/run_offline_eval.py        # 结果写入 eval/results/offline_eval.json 和 .md

注意：这里用的是【自编合成笔记 + 固定演示数据】。它验证的是程序逻辑（排程、校验、约束保留、局部调整），
不代表真实联网数据下的效果，也不代表任何大模型的提取能力。真实联网结果见 run_live_checks.py。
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
os.environ["TRAVEL_DATA_DIR"] = tempfile.mkdtemp(prefix="ta_eval_")
os.environ.update({"WEATHER_PROVIDER": "fixture", "MAP_PROVIDER": "fixture", "LLM_PROVIDER": "replay", "LLM_API_KEY": "", "AMAP_KEY": ""})

from travel_agent.demo import DEMO_NOTE_KEYS, load_demo_note  # noqa: E402
from travel_agent.ingest import ocr  # noqa: E402
from travel_agent.ingest.extract import _squash  # noqa: E402
from travel_agent.memory.requirements import describe  # noqa: E402
from travel_agent.models import Booking, DayPlan, Itinerary, NoteExtraction, PlanItem, TripParams  # noqa: E402
from travel_agent.planning.common import build_context, fmt  # noqa: E402
from travel_agent.planning.replan import run_validate  # noqa: E402
from travel_agent.planning.scheduler import compute_cost, plan  # noqa: E402
from travel_agent.service import TripService  # noqa: E402

REPLAY = ROOT / "demo_data" / "llm_replay" / "extract_note"
PRE = "2026-11-27"


# ------------------------------------------------------------------ 1. 只读正文 vs 加入图片 OCR：关键信息可得性
def eval_ocr_coverage() -> dict:
    rows, tot = [], {"gold": 0, "text": 0, "joint": 0, "dish_gold": 0, "dish_text": 0, "dish_joint": 0}
    for key in DEMO_NOTE_KEYS:
        f = REPLAY / f"{key}.joint.json"
        if not f.exists():
            continue
        gold = NoteExtraction.model_validate_json(json.loads(f.read_text(encoding="utf-8"))["output"])
        note = load_demo_note(key)
        body = _squash(note.title + note.body)
        ocr_text = "".join(_squash(r.text) for r in ocr.images_to_text([i.local_path for i in note.images]) if r.usable)   # 真实 PaddleOCR
        names = [_squash(p.name) for p in gold.places]
        dishes = [_squash(d.name) for p in gold.places for d in p.dishes] + \
                 [_squash(d.price_hint) for p in gold.places for d in p.dishes if d.price_hint]
        row = {"note": key, "gold_places": len(names), "in_text_only": sum(n in body for n in names),
               "in_text_plus_ocr": sum(n in body + ocr_text for n in names), "gold_dish_price_items": len(dishes),
               "dish_in_text_only": sum(d in body for d in dishes), "dish_in_text_plus_ocr": sum(d in body + ocr_text for d in dishes)}
        rows.append(row)
        for a, b in (("gold", "gold_places"), ("text", "in_text_only"), ("joint", "in_text_plus_ocr"), ("dish_gold", "gold_dish_price_items"),
                     ("dish_text", "dish_in_text_only"), ("dish_joint", "dish_in_text_plus_ocr")):
            tot[a] += row[b]
    return {"what": "人工标注的地点/菜品价格条目，有多少能在“标题+正文”里逐字找到，对比加上真实 PaddleOCR 文字之后",
            "sample": "5 篇自编合成笔记（3 篇带文字图片）；标注=demo_data/llm_replay 中人工编写的条目", "rows": rows, "total": tot}


# ------------------------------------------------------------------ 2. 排程 + 独立校验 vs 无约束基线
SCENARIOS = [
    dict(id="S1", city="大同", start="2026-12-05", end="2026-12-06", arrive="10:06", ret="18:30", req="我不吃辣，总预算3000元，酒店每晚不超过400元"),
    dict(id="S2", city="大同", start="2026-12-05", end="2026-12-06", arrive="10:06", ret="18:30", req="我不吃辣，总预算1800元"),
    dict(id="S3", city="大同", start="2026-12-06", end="2026-12-07", arrive="10:06", ret="18:30", req="总预算3000元"),            # 第二天是周一（博物馆闭馆）
    dict(id="S4", city="大同", start="2026-12-05", end="2026-12-05", arrive="09:30", ret="19:00", req="我不吃辣"),                 # 一日往返
    dict(id="S5", city="大同", start="2026-12-05", end="2026-12-06", arrive="12:30", ret="15:00", req="每天步行不超过3公里，酒店每晚不超过300元"),
    dict(id="S6", city="天津", start="2026-12-06", end="2026-12-07", arrive="09:00", ret="20:00", req="总预算1500元"),            # 周一天津之眼停运
    dict(id="S7", city="天津", start="2026-12-05", end="2026-12-05", arrive="09:00", ret="17:00", req="总预算600元"),
    dict(id="S8", city="洛阳", start="2026-12-05", end="2026-12-06", arrive="12:00", ret="16:00", req="总预算2600元，酒店每晚不超过400元"),
]


def new_trip(svc: TripService, sc: dict, user: str | None = None) -> str:
    trip = svc.create_trip(user or "eval_" + sc["id"], TripParams(origin="北京", start_date=sc["start"], end_date=sc["end"], people=2,
                                                          arrive_time=sc["arrive"], return_time=sc["ret"]))
    svc.import_demo(trip, with_priorities=True)
    for p in svc.places(trip):
        if p.match_status == "ambiguous":
            svc.select_branch(p.place_id, p.poi_candidates[0].poi_id)
    svc.feedback(trip, sc["req"], today=PRE)
    return trip


def naive_baseline(svc: TripService, trip: str, sc: dict) -> Itinerary:
    """无约束基线：按收藏顺序、每天 09:00 起每项 90 分钟连排，不看营业时间/路程/预算/饮食/返程，也不做校验。
    用来说明“没有结构化要求和程序校验”时会出什么问题；它不是大模型基线。"""
    ctx = build_context(svc.store, svc.hub(), "eval_" + sc["id"], trip, sc["city"])
    per_day = -(-len(ctx.stops) // len(ctx.dates))
    days = []
    for i, d in enumerate(ctx.dates):
        t, items = 9 * 60, []
        for s in ctx.stops[i * per_day:(i + 1) * per_day]:
            items.append(PlanItem(item_id=f"it_{s.place_id}", kind="meal" if s.category == "restaurant" else "visit", place_id=s.place_id, name=s.name,
                                  category=s.category, start=fmt(t), end=fmt(t + 90), lat=s.lat, lng=s.lng, indoor=s.indoor,
                                  cost=(s.avg_meal_cost or 0) * ctx.people if s.category == "restaurant" else (s.ticket or 0) * ctx.people,
                                  open_time=s.open, close_time=s.close, hours_status=s.info_status,
                                  booking=Booking(required=(s.booking or {}).get("required"))))
            t += 90
        days.append(DayPlan(date=d, items=items))
    hotel = max(ctx.hotels, key=lambda h: h.nightly_price or 0) if ctx.hotels and len(ctx.dates) > 1 else None
    it = Itinerary(trip_id=trip, city=sc["city"], start_date=ctx.dates[0], end_date=ctx.dates[-1], days=days, hotel=hotel)
    it.cost = compute_cost(ctx, days, hotel)
    return it


def count(vs) -> dict:
    out = {"hard": 0, "soft": 0, "unknown": 0, "hard_codes": {}}
    for v in vs:
        out[v.severity] += 1
        if v.severity == "hard":
            out["hard_codes"][v.code] = out["hard_codes"].get(v.code, 0) + 1
    return out


def eval_planning(svc: TripService) -> dict:
    rows = []
    for sc in SCENARIOS:
        trip = new_trip(svc, sc)
        uid = "eval_" + sc["id"]
        t0 = time.time()
        res = svc.plan_city(trip, sc["city"], today=PRE)
        elapsed = time.time() - t0
        draft = svc.store.get_draft(res["outcome"]["draft_id"])["itinerary"]
        base = naive_baseline(svc, trip, sc)
        vb = run_validate(svc.store, svc.hub(), uid, trip, base)
        must = [p for p in svc.places(trip) if p.priority == "must" and p.city == sc["city"]]
        sched = {it.place_id for _, it in draft.all_items()}
        rows.append({"id": sc["id"], "city": sc["city"], "dates": f"{sc['start']}~{sc['end']}", "requirements": sc["req"],
                     "system": {**count(draft.violations), "must_scheduled": f"{sum(p.place_id in sched for p in must)}/{len(must)}",
                                "places_scheduled": sum(1 for _, it in draft.all_items() if it.place_id and it.kind in ("visit", "meal")),
                                "unscheduled_with_reason": len(draft.unscheduled), "cost": draft.cost.total, "elapsed_s": round(elapsed, 2),
                                "revisions": sum("修订第" in l for l in res["log"])},
                     "naive_baseline": {**count(vb), "cost": base.cost.total}})
        svc.reject(trip)
    return {"what": "同一组候选地点和要求下：本系统（Python 排程 + 独立校验 + 有限修订）与无约束基线，都用同一个独立校验器计数",
            "note": "基线是不含任何约束处理的程序化朴素排法，不是“直接让大模型生成”的结果；后者需要模型密钥，见 run_llm_eval.py（尚未运行）",
            "rows": rows, "total_hard_system": sum(r["system"]["hard"] for r in rows),
            "total_hard_baseline": sum(r["naive_baseline"]["hard"] for r in rows)}


# ------------------------------------------------------------------ 3. 多轮修改：约束保留、局部 vs 全量重排
SEQUENCES = [["明天下午换室内"], ["今天累了，少走点"], ["今晚酒店可以600元", "取消今晚的酒店例外"], ["预算改成2500", "明天下午换室内"],
             ["不去九龙壁", "今天累了，少走点", "明天下午换室内"], ["明天上午换室内"]]


def changed_items(a: Itinerary, b: Itinerary) -> int:
    key = lambda it_: {x.item_id: (d, x.start, x.end) for d, x in it_.all_items() if x.kind in ("visit", "meal") and x.place_id}  # noqa: E731
    ka, kb = key(a), key(b)
    return sum(1 for k in set(ka) | set(kb) if ka.get(k) != kb.get(k))


def eval_modification(svc: TripService) -> dict:
    rows = []
    for si, seq in enumerate(SEQUENCES, start=1):
        sc = dict(SCENARIOS[0], id=f"M{si}")
        trip, uid = new_trip(svc, sc), f"eval_M{si}"
        svc.plan_city(trip, "大同", today=PRE)
        svc.confirm(trip)
        yg = next(x for _, x in svc.itinerary(trip).all_items() if x.name == "云冈石窟")
        svc.mark_reserved(trip, yg.item_id)
        for text in seq:
            base = svc.itinerary(trip)
            before = {r.req_id: describe(r) for r in svc.ledger(trip).active()}
            t0 = time.time()
            res = svc.feedback(trip, text, today="2026-12-05")
            elapsed = time.time() - t0
            status = res["outcome"]["status"]
            local_changed = full_changed = None
            if res["pending"]:
                draft = svc.store.get_draft(res["outcome"]["draft_id"])["itinerary"]
                local_changed = changed_items(base, draft)
                full = plan(build_context(svc.store, svc.hub(), uid, trip, "大同", today="2026-12-05"))      # 对照：不保留原安排的全量重排
                full_changed = changed_items(base, full)
                svc.confirm(trip)
            after = {r.req_id for r in svc.ledger(trip).active()}
            targeted = {e["op_json"] for e in svc.store.requirement_events(uid, trip) if e["origin_text"] == text and ("替换" in (e["result"] or "") or "撤销" in (e["result"] or ""))}
            lost = [d for rid, d in before.items() if rid not in after]
            cur = svc.itinerary(trip)
            vs = run_validate(svc.store, svc.hub(), uid, trip, cur, today="2026-12-05")
            yg2 = next((x for _, x in cur.all_items() if x.name == "云冈石窟"), None)
            rows.append({"seq": si, "utterance": text, "status": status, "old_requirements": len(before),
                         "old_requirements_kept": len(before) - len(lost), "retired_by_this_utterance": len(lost), "expected_retired": len(targeted),
                         "hard_violations_after": sum(v.severity == "hard" for v in vs), "reservation_kept": bool(yg2 and yg2.booking.status == "reserved" and yg2.start == yg.start),
                         "return_time_kept": cur.days[-1].items[-1].end == "18:30", "changed_items_local": local_changed,
                         "changed_items_full_replan": full_changed, "elapsed_s": round(elapsed, 2)})
    n = len(rows)
    loc = [r for r in rows if r["changed_items_local"] is not None]
    return {"what": "已确认行程（云冈石窟已登记预约）上的多轮自然语言修改；反馈解析走规则路径（未配置真实模型）",
            "rows": rows,
            "summary": {"turns": n, "unintended_requirement_loss": sum(r["retired_by_this_utterance"] - r["expected_retired"] for r in rows),
                        "turns_with_hard_violation_after": sum(r["hard_violations_after"] > 0 for r in rows),
                        "reservation_kept": f"{sum(r['reservation_kept'] for r in rows)}/{n}", "return_time_kept": f"{sum(r['return_time_kept'] for r in rows)}/{n}",
                        "mean_changed_items_local": round(sum(r["changed_items_local"] for r in loc) / len(loc), 2) if loc else None,
                        "mean_changed_items_full_replan": round(sum(r["changed_items_full_replan"] for r in loc) / len(loc), 2) if loc else None,
                        "mean_elapsed_s": round(sum(r["elapsed_s"] for r in rows) / n, 2)}}


def main() -> None:
    t0 = time.time()
    cov = eval_ocr_coverage()
    svc = TripService()
    out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "disclaimer": "固定样本离线评测：自编合成笔记 + 固定演示数据（坐标近似、营业/票价/房价为假设值）。不是真实联网效果，也不是大模型效果。",
           "ocr_coverage": cov, "planning": eval_planning(svc), "modification": eval_modification(svc)}
    out["calls"] = svc.store.call_stats()
    out["total_elapsed_s"] = round(time.time() - t0, 1)
    res = ROOT / "eval" / "results"
    (res / "offline_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    c, p, m = cov["total"], out["planning"], out["modification"]["summary"]
    md = [f"# 离线评测结果（{out['run_at']}）", "", f"> {out['disclaimer']}", "",
          "## 1. 只读正文 vs 加入图片 OCR（关键信息可得性）", "", "| 笔记 | 标注地点 | 正文可得 | 正文+OCR 可得 | 标注菜品/价格 | 正文可得 | 正文+OCR 可得 |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r['note']} | {r['gold_places']} | {r['in_text_only']} | {r['in_text_plus_ocr']} | {r['gold_dish_price_items']} | {r['dish_in_text_only']} | {r['dish_in_text_plus_ocr']} |" for r in cov["rows"]]
    md += [f"| **合计** | {c['gold']} | {c['text']} | {c['joint']} | {c['dish_gold']} | {c['dish_text']} | {c['dish_joint']} |", "",
           "## 2. 行程约束违反数：本系统 vs 无约束基线（同一独立校验器）", "", "| 场景 | 要求 | 系统硬冲突 | 基线硬冲突 | 系统必去 | 系统待确认项 | 系统耗时(s) |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r['id']} {r['city']} {r['dates']} | {r['requirements']} | {r['system']['hard']} | {r['naive_baseline']['hard']} | {r['system']['must_scheduled']} | {r['system']['unknown']} | {r['system']['elapsed_s']} |" for r in p["rows"]]
    md += [f"| **合计** | | {p['total_hard_system']} | {p['total_hard_baseline']} | | | |", "", f"> {p['note']}", "",
           "## 3. 多轮修改后的约束保留", "", "| 序列 | 用户说 | 结果 | 原有要求保留 | 修改后硬冲突 | 预约保留 | 返程保留 | 局部改动项 | 全量重排改动项 |", "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['seq']} | {r['utterance']} | {r['status']} | {r['old_requirements_kept']}/{r['old_requirements']}（本句主动替换/撤销 {r['expected_retired']}） | {r['hard_violations_after']} | {'是' if r['reservation_kept'] else '否'} | {'是' if r['return_time_kept'] else '否'} | {r['changed_items_local']} | {r['changed_items_full_replan']} |" for r in out["modification"]["rows"]]
    md += ["", "汇总：" + json.dumps(m, ensure_ascii=False), "", "## 4. 调用开销（本次评测全程）", "", "| 类型 | 名称 | 次数 | 成功 | 总耗时(s) | 输入 token | 输出 token |", "|---|---|---|---|---|---|---|"]
    md += [f"| {x['kind']} | {x['name']} | {x['calls']} | {x['ok']} | {x['total_s']} | {x['tokens_in']} | {x['tokens_out']} |" for x in out["calls"]]
    md += ["", "> 回放模式下 llm 调用读取的是预存结果，token 为 0；直线距离估算是本地计算，不计入工具调用。真实模型与真实算路的开销需配置密钥后测量。", ""]
    (res / "offline_eval.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
