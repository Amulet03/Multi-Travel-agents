"""真实数据端到端：真实小红书笔记 → 真实 OCR → 真实大模型提取 → 高德匹配 →（可选）规划与修改。

需要 .env 里的 LLM_API_KEY 与 AMAP_KEY。数据写入 eval/real_samples/e2e_data（不入库）；
结果文件只保存统计与地点名，不保存笔记正文。
    python eval/run_real_e2e.py import      # 第一步：导入与提取
    python eval/run_real_e2e.py plan        # 第二步：规划、确认、修改（在第一步之后）
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["TRAVEL_DATA_DIR"] = str(ROOT / "eval" / "real_samples" / "e2e_data")

from travel_agent.config import get_settings  # noqa: E402
from travel_agent.models import TripParams  # noqa: E402
from travel_agent.service import TripService  # noqa: E402

LINKS = """刷到几篇大同攻略 https://www.xiaohongshu.com/explore/6a539bf2000000001101ea3b，
https://www.xiaohongshu.com/explore/695181970000000022022b55
https://www.xiaohongshu.com/explore/6923f4b3000000001e02cee4 还有这个 https://www.xiaohongshu.com/explore/6a536863000000002103d2e7"""
USER, RES = "real_user", ROOT / "eval" / "results"


def get_trip(svc: TripService) -> str:
    trips = svc.store.list_trips(user_id=USER)
    if trips:
        return trips[-1]["trip_id"]
    return svc.create_trip(USER, TripParams(origin="北京", start_date="2026-12-05", end_date="2026-12-06", people=2,
                                            arrive_time="10:06", return_time="18:30"))


def do_import(svc: TripService) -> None:
    trip = get_trip(svc)
    t0 = time.time()
    results = svc.import_links(trip, LINKS)
    out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "modes": get_settings().mode_report(), "elapsed_s": round(time.time() - t0, 1), "notes": [], "places": []}
    for r in results:
        out["notes"].append(r.model_dump())
        print(f"[{r.fetch_status}] {r.title} | 图 {r.images_ok}/{r.images_total} | OCR 可用{r.ocr_ok} 低质{r.ocr_low_quality} 无字{r.ocr_no_text} 失败{r.ocr_failed} | 提取 {r.extraction} {r.places_found} 个 | {r.extraction_note[:80]}")
    for p in svc.places(trip):
        ev = [e for s in p.sources for e in s.evidence]
        row = {"name": p.name, "branch": p.branch, "category": p.category, "city": p.city, "notes": len(p.sources), "match": p.match_status,
               "poi": p.poi.name if p.poi else None, "poi_addr": (p.poi.district + p.poi.address) if p.poi else None,
               "candidates": [c.name for c in p.poi_candidates], "dishes": [f"{d.name}{'(' + d.price_hint + ')' if d.price_hint else ''}" for d in p.dishes],
               "price_hints": p.price_hints, "conditions": p.conditions, "not_recommended": p.not_recommended,
               "evidence_total": len(ev), "evidence_verified": sum(bool(e.verified) for e in ev),
               "evidence_from_image": sum(e.source == "image" for e in ev), "uncertain": p.uncertain}
        out["places"].append(row)
    out["calls"] = svc.store.call_stats()
    RES.mkdir(exist_ok=True)
    (RES / "real_e2e_import.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    pl = out["places"]
    print(f"\n候选地点 {len(pl)} 个；匹配：", {k: sum(p['match'] == k for p in pl) for k in ("matched", "ambiguous", "unmatched")})
    print("证据核对：", sum(p["evidence_verified"] for p in pl), "/", sum(p["evidence_total"] for p in pl), "；来自图片的证据", sum(p["evidence_from_image"] for p in pl))
    for p in pl:
        print(f" - {p['city']}｜{p['name']}{'（' + p['branch'] + '）' if p['branch'] else ''}｜{p['category']}｜{p['match']} → {p['poi'] or p['candidates'][:3]}"
              f"｜菜:{p['dishes'][:3]}｜价:{p['price_hints'][:2]}{'｜不推荐' if p['not_recommended'] else ''}{'｜❓' + '；'.join(p['uncertain'])[:70] if p['uncertain'] else ''}")
    print("\n调用：", out["calls"], "\n总耗时", out["elapsed_s"], "秒")


MUST = ["云冈石窟", "华严寺"]
PICK = {"凤临阁": "凤临阁", "城墙": "大同古城墙", "善化寺": "善化古寺"}     # 脚本代替用户做的分店/地点选择（界面里由用户点选）
SKIP = ["东方削面", "花园大饭店"]                                          # 笔记作者明确不推荐的


def show(tag: str, res: dict) -> None:
    oc = res.get("outcome", {})
    print(f"\n===== {tag} | 状态 {oc.get('status')} | 等待 {(res.get('pending') or {}).get('kind')}")
    print((oc.get("message") or "")[:2600])


def do_plan(svc: TripService) -> None:
    from travel_agent.ingest.places import rebuild_places
    trip = get_trip(svc)
    t0 = time.time()
    places = rebuild_places(svc.store, svc.hub(), USER, trip)
    print("重新匹配后：", {k: sum(p.match_status == k for p in places) for k in ("matched", "ambiguous", "unmatched")})
    for p in places:
        print(f" - {p.city}｜{p.name}{'（' + p.branch + '）' if p.branch else ''}｜{p.category}｜{p.match_status} → {p.poi.name if p.poi else [c.name for c in p.poi_candidates][:4]}｜{p.match_note[:40]}")
    for p in svc.places(trip):
        if p.match_status == "ambiguous" and p.name in PICK:
            c = next((c for c in p.poi_candidates if c.name == PICK[p.name]), None)
            if c:
                svc.select_branch(p.place_id, c.poi_id)
    for p in svc.places(trip):
        if p.category in ("attraction", "restaurant") and p.city == "大同":
            svc.set_priority(p.place_id, "must" if p.name in MUST else "skip" if p.name in SKIP else ("optional" if p.poi else "unset"))
    out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "modes": get_settings().mode_report(),
           "match_after_fix": {k: sum(p.match_status == k for p in places) for k in ("matched", "ambiguous", "unmatched")}, "steps": []}

    def step(tag, res):
        show(tag, res)
        out["steps"].append({"step": tag, "status": res.get("outcome", {}).get("status"), "pending": (res.get("pending") or {}).get("kind")})
        return res

    step("要求", svc.feedback(trip, "我不吃辣，总预算3000元，酒店每晚不超过400元", today="2026-11-27"))
    res = step("规划大同", svc.plan_city(trip, "大同", today="2026-11-27"))
    if res["pending"]:
        d = svc.store.get_draft(res["outcome"]["draft_id"])["itinerary"]
        step("确认", svc.confirm(trip))
    it = svc.itinerary(trip)
    if it:
        dump_plan(it, out, "v1")
        res = step("修改：第二天下午换室内", svc.feedback(trip, "第二天下午换室内", today="2026-11-27"))
        if res["pending"]:
            step("确认修改", svc.confirm(trip))
            dump_plan(svc.itinerary(trip), out, "v2")
        from travel_agent.memory.requirements import describe
        out["requirements_after"] = [describe(r) for r in svc.ledger(trip).active()]
        print("\n仍有效的要求：", *out["requirements_after"], sep="\n  ")
    out["calls"] = svc.store.call_stats()
    out["elapsed_s"] = round(time.time() - t0, 1)
    (RES / "real_e2e_plan.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n调用：", out["calls"], "\n耗时", out["elapsed_s"], "秒")


def dump_plan(it, out: dict, tag: str) -> None:
    rows = []
    print(f"\n--- 正式行程 {tag}（v{it.version}）花费 {it.cost.total:.0f} 元；{'；'.join(it.cost.notes)}")
    print("    酒店：", it.hotel.name if it.hotel else None, "|", it.hotel.reason if it.hotel else "")
    for d in it.days:
        w = d.weather or {}
        print(f"  {d.date} 天气 {w.get('condition')} {w.get('temp_min')}~{w.get('temp_max')}℃〔{w.get('status')}｜{w.get('source')}〕")
        for x in d.items:
            tr = x.transit_from_prev
            leg = f" ←{tr.mode} {tr.minutes}分 {tr.distance_m}m〔{tr.basis}〕" if tr.minutes else ""
            print(f"    {x.start}-{x.end} {x.name} 室内={x.indoor} ¥{x.cost:.0f}〔{x.cost_status}〕{leg}")
            rows.append({"date": d.date, "start": x.start, "end": x.end, "name": x.name, "indoor": x.indoor, "cost": x.cost, "cost_status": x.cost_status,
                         "transit": tr.model_dump()})
    hard = [v.message for v in it.violations if v.severity == "hard"]
    unk = sum(v.severity == "unknown" for v in it.violations)
    print("    硬冲突：", hard or "无", "| 待确认", unk, "项 | 未排入：", [(u.name, u.reason[:30]) for u in it.unscheduled][:8])
    out[tag] = {"items": rows, "cost": it.cost.model_dump(), "hotel": it.hotel.name if it.hotel else None, "hard": hard, "unknown": unk,
                "unscheduled": [u.model_dump() for u in it.unscheduled],
                "routed_legs": sum(r["transit"]["basis"] == "routed" for r in rows), "estimated_legs": sum(r["transit"]["basis"] == "straight_line_estimate" for r in rows)}


if __name__ == "__main__":
    svc = TripService()
    if (sys.argv[1:] or ["import"])[0] == "import":
        do_import(svc)
    else:
        do_plan(svc)
