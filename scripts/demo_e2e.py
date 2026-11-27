"""命令行端到端演示（离线可复现）：使用自编合成笔记 + 固定演示数据 + 演示回放的提取结果。

    TRAVEL_DATA_DIR=/tmp/ta_demo python scripts/demo_e2e.py

演示的是业务逻辑闭环，不代表真实联网/真实模型能力（输出里的数据来源均有标注）。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import os
import sys
from datetime import datetime

os.environ.setdefault("WEATHER_PROVIDER", "fixture")
os.environ.setdefault("MAP_PROVIDER", "fixture")

from travel_agent.config import get_settings  # noqa: E402
from travel_agent.memory.requirements import describe  # noqa: E402
from travel_agent.models import TripParams  # noqa: E402
from travel_agent.scheduler.nightly import inject_sim_event  # noqa: E402
from travel_agent.service import TripService  # noqa: E402

D0, D1, D2, PRE = "2026-12-04", "2026-12-05", "2026-12-06", "2026-11-27"


def show(title: str, res: dict) -> None:
    print(f"\n{'=' * 8} {title} {'=' * 8}")
    print("状态:", res.get("outcome", {}).get("status") or res.get("status"), "| 等待:", (res.get("pending") or {}).get("kind"))
    print(res.get("outcome", {}).get("message") or res.get("message", ""))


def show_plan(svc: TripService, trip: str) -> None:
    it = svc.itinerary(trip)
    print(f"\n--- 正式行程 v{it.version} ---")
    for d in it.days:
        print(d.date)
        for x in d.items:
            tr = x.transit_from_prev
            leg = f" ←{ {'walk': '步行', 'taxi': '打车'}.get(tr.mode, '') }{tr.minutes}分" if tr.minutes else ""
            print(f"  {x.start}-{x.end} {x.name}{leg}{' [已预约]' if x.booking.status == 'reserved' else ''}")


def main() -> None:
    print("运行模式：", get_settings().mode_report())
    svc = TripService()
    trip = svc.create_trip("demo_user", TripParams(origin="北京", start_date=D1, end_date=D2, people=2, arrive_time="10:06", return_time="18:30"))
    print("\n[1] 导入演示笔记（自编合成样本）")
    for r in svc.import_demo(trip, with_priorities=True):
        print(f"  {r.note_key}: 图片 {r.images_ok} 张，OCR 可用 {r.ocr_ok}/无文字 {r.ocr_no_text}，提取 {r.extraction}，地点 {r.places_found} {r.extraction_note}")
    amb = [p for p in svc.places(trip) if p.match_status == "ambiguous"]
    for p in amb:
        print(f"  歧义地点「{p.name}」候选：{[c.name for c in p.poi_candidates]} → 用户选择 {p.poi_candidates[0].name}")
        svc.select_branch(p.place_id, p.poi_candidates[0].poi_id)

    show("[2] 提出要求", svc.feedback(trip, "我不吃辣，总预算3000元，酒店每晚不超过400元", today=PRE))
    res = svc.recommend(trip, today=PRE)
    show("[3] 候选城市比较", res)
    res = svc.choose_city(trip, "大同")
    show("[4] 选择大同后的行程草案", res)
    res = svc.confirm(trip)
    show("[5] 确认", res)
    show_plan(svc, trip)

    it = svc.itinerary(trip)
    yg = next(x for _, x in it.all_items() if x.name == "云冈石窟")
    svc.mark_reserved(trip, yg.item_id)
    print("\n用户登记：云冈石窟已预约", yg.start, "（系统不代订，只记录）")

    # 出发前一晚 21:00：模拟次日（第一天）上午降水
    inject_sim_event(svc.store, "rain_morning", "大同", D1)
    res = svc.nightly_check(trip, now=datetime.fromisoformat(f"{D0}T21:00:00"), trigger="simulated")
    show("[6] 模拟 21:00 复核（注入事件：次日上午降水）", res)
    for c in res.get("outcome", {}).get("checks", []):
        print(f"   检查 {c['item']}：{c['result']}〔{c['status']}｜{c['source']}〕")
    again = svc.nightly_check(trip, now=datetime.fromisoformat(f"{D0}T21:05:00"), trigger="simulated")
    print("\n重复触发：", again["status"], again["message"])
    if res.get("pending"):
        show("确认复核修订", svc.confirm(trip))
        show_plan(svc, trip)

    res = svc.feedback(trip, "明天下午换室内", today=D1)
    show("[7] 旅中修改：只说一句“明天下午换室内”", res)
    if res["pending"]:
        show("确认修改", svc.confirm(trip))
        show_plan(svc, trip)
    print("\n修改后仍然有效的要求（未被提到的都还在）：")
    for r in svc.ledger(trip).active():
        print("  ", describe(r))

    res = svc.nightly_check(trip, now=datetime.fromisoformat(f"{D1}T21:00:00"), trigger="simulated")
    show("[8] 第一天 21:00 复核（没有新变化）", res)
    print("\n复核事件记录：", [(e["event_key"], e["trigger"], e["status"]) for e in svc.store.scheduled_events(trip)])
    print("\n调用统计：", svc.store.call_stats())


if __name__ == "__main__":
    sys.exit(main())
