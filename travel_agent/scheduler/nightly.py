"""每日 21:00（目的地当地时间）复核次日行程。

- 独立于前端页面运行：`python -m travel_agent.scheduler.nightly`（APScheduler，每 5 分钟检查一次是否有旅行到了当地 21:00）。
- 界面上的“模拟 21:00 检查”按钮调用的是同一个 run_nightly_check，只是 trigger="simulated"、时间由人指定。
- 去重：同一旅行同一天只执行一次（scheduled_events 主键）；失败会记录并有限重试（最多 3 次）。
- 并发：事件带着触发时的行程版本号；保存时版本不一致则作废，旧任务不会覆盖用户的新修改。
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any, Optional
from zoneinfo import ZoneInfo

from travel_agent.config import get_settings
from travel_agent.models import Fact, Itinerary
from travel_agent.providers.hub import DataHub
from travel_agent.storage.db import Store

log = logging.getLogger(__name__)
PART_CN = {"morning": "上午", "afternoon": "下午", "evening": "晚上"}
WD_CN = "一二三四五六日"


def refresh_for_date(store: Store, hub: DataHub, itin: Itinerary, target: str) -> tuple[dict, dict, list[dict[str, Any]]]:
    """刷新与 target 当天安排相关的事实。返回 (不宜室外的时段, 失效地点, 检查记录)。"""
    blocks: dict[str, dict[str, str]] = {}
    invalid: dict[str, str] = {}
    checks: list[dict[str, Any]] = []
    w = hub.weather(itin.city, target, refresh=True)
    if w.value is None:
        checks.append({"item": "天气", "result": f"未能获取（{w.note}）", "status": "unverified", "source": w.source, "changed": False})
    else:
        wet = w.value.get("wet_parts", [])
        for p in wet:
            blocks.setdefault(target, {})[p] = f"{w.source}：{w.value.get('condition')}，降水概率 {w.value.get('precip_prob')}%"
        checks.append({"item": "天气", "result": f"{w.value.get('condition')}，{w.value.get('temp_min')}~{w.value.get('temp_max')}℃" +
                       (f"；{'、'.join(PART_CN[p] for p in wet)}有降水" if wet else "；无明显降水"),
                       "status": w.status, "source": w.source, "fetched_at": w.fetched_at, "changed": bool(wet)})
    dp = next((d for d in itin.days if d.date == target), None)
    wd = date.fromisoformat(target).weekday()
    for it in (dp.items if dp else []):
        if it.kind not in ("visit", "meal") or not it.place_id:
            continue
        place = store.get_place(it.place_id)
        info = hub.place_info(place.poi if place else None)
        closed = store.get_fact(f"venue_closed:{it.place_id}:{target}")
        if closed and closed.value:
            invalid[it.place_id] = f"{it.name} {target[5:]} 临时关闭（{closed.value}；来源：{closed.source}）"
            checks.append({"item": f"营业：{it.name}", "result": f"临时关闭：{closed.value}", "status": closed.status, "source": closed.source, "changed": True})
        elif wd in (info.get("closed_weekdays") or []):
            invalid[it.place_id] = f"{it.name} 周{WD_CN[wd]}闭馆"
            checks.append({"item": f"营业：{it.name}", "result": f"周{WD_CN[wd]}闭馆", "status": info["status"], "source": info["source"], "changed": True})
        elif info.get("open") and info.get("close"):
            checks.append({"item": f"营业：{it.name}", "result": f"{info['open']}-{info['close']}，与安排 {it.start}-{it.end} 相符" , "status": info["status"],
                           "source": info["source"], "changed": False})
        else:
            checks.append({"item": f"营业：{it.name}", "result": "营业时间未知，无法复核", "status": "unverified", "source": info.get("source", ""), "changed": False})
        cancelled = store.get_fact(f"booking_cancelled:{it.place_id}")
        if it.booking.status == "reserved":
            if cancelled and cancelled.value:
                invalid[it.place_id] = f"{it.name} 的预约已取消（{cancelled.value}；来源：{cancelled.source}）"
                checks.append({"item": f"预约：{it.name}", "result": f"已取消：{cancelled.value}", "status": cancelled.status, "source": cancelled.source, "changed": True})
            else:
                checks.append({"item": f"预约：{it.name}", "result": f"已预约 {it.booking.slot_start or it.start}，未发现变化（系统不能自动查询预约平台，请以预约平台为准）",
                               "status": "unverified", "source": "用户登记的预约", "changed": False})
    dep = next((it for it in (dp.items if dp else []) if it.kind == "depart"), None)
    if dep:
        checks.append({"item": "返程交通", "result": f"{dep.end} 出发；系统未接入实时车次，停运/晚点请以购票平台通知为准", "status": "unverified",
                       "source": "用户提供的返程时间", "changed": False})
    return blocks, invalid, checks


def inject_sim_event(store: Store, kind: str, city: str, target: str, place_id: str = "", reason: str = "") -> None:
    """答辩演示/测试：注入一个明确标注为“模拟”的外部变化。"""
    src = "模拟注入的事件（非真实数据）"
    if kind == "rain_morning":
        store.put_fact(Fact(key=f"weather_override:{city}:{target}", value="rain_morning", source=src, status="demo", applies_to=target))
    elif kind == "clear":
        store.put_fact(Fact(key=f"weather_override:{city}:{target}", value="default", source=src, status="demo", applies_to=target))
    elif kind == "venue_closed":
        store.put_fact(Fact(key=f"venue_closed:{place_id}:{target}", value=reason or "临时闭馆", source=src, status="demo", applies_to=target))
    elif kind == "booking_cancelled":
        store.put_fact(Fact(key=f"booking_cancelled:{place_id}", value=reason or "场馆通知取消", source=src, status="demo", applies_to=target))
    else:
        raise ValueError(kind)


def local_now(tz: str, now: Optional[datetime] = None) -> datetime:
    now = now or datetime.now(ZoneInfo("UTC"))
    if now.tzinfo is None:
        now = now.replace(tzinfo=ZoneInfo(tz))  # 未带时区的时间按目的地当地时间理解
    return now.astimezone(ZoneInfo(tz))


def due_check(trip: dict[str, Any], itin: Optional[Itinerary], now: Optional[datetime] = None) -> Optional[tuple[str, str]]:
    """这个旅行此刻是否该做 21:00 复核？返回 (复核日, 次日) 或 None。只对有效旅行、且次日仍在行程内时触发。"""
    if trip.get("status") != "active" or itin is None:
        return None
    ln = local_now(trip.get("timezone") or "Asia/Shanghai", now)
    if ln.hour < get_settings().nightly_hour:
        return None
    check_day = ln.date()
    target = (check_day + timedelta(days=1)).isoformat()
    # 出发前一晚到行程倒数第二晚：次日必须是行程中的一天
    if not (itin.start_date <= target <= itin.end_date):
        return None
    return check_day.isoformat(), target


def tick(now: Optional[datetime] = None) -> list[dict[str, Any]]:
    """调度器每次唤醒执行：找出到点的旅行并逐个复核。"""
    from travel_agent.service import TripService
    svc = TripService()
    out = []
    for trip in svc.store.list_trips(status="active"):
        itin = svc.store.get_itinerary(trip["trip_id"])
        if due_check(trip, itin, now):
            out.append(svc.nightly_check(trip["trip_id"], now=now, trigger="scheduled"))
    return out


def main() -> None:
    from apscheduler.schedulers.blocking import BlockingScheduler
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    sched = BlockingScheduler(timezone="UTC")
    sched.add_job(tick, "interval", minutes=5, id="nightly_tick", max_instances=1, coalesce=True, next_run_time=datetime.now(ZoneInfo("UTC")))
    log.info("21:00 复核调度器已启动（每 5 分钟检查一次各旅行的当地时间）")
    try:
        sched.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("调度器已停止")


if __name__ == "__main__":
    main()
