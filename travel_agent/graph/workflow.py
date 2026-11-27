"""LangGraph 工作流（真实 StateGraph + SQLite 检查点 + interrupt/resume）。

角色与节点（借鉴参考项目的 Main / Planner / Executor / Summarizer / Feedback 分工，但节点按本项目流程划分；
多数节点是普通 Python 函数，只有理解和解释类工作调用大模型）：

    main_router（Main）→ load_requirements
      ├─ 分支一 选城：parse_notes → evaluate_cities → select_city〔interrupt〕→ prepare_planning
      ├─ 分支二 规划：prepare_planning（Planner/Executor：复用有效数据、补查缺失）→ schedule（Python 排程）
      │            → validate（独立校验）⇄ revise（有限修订）→ present_draft（Summarizer）
      │            → confirm_draft〔interrupt〕→ save_itinerary
      └─ 分支三 调整：apply_feedback（Feedback）/ refresh_facts（定时事件）→ locate_affected → local_replan
                   → global_check ⇄ widen（扩大范围，有上限）→ present_changes → confirm_draft〔interrupt〕→ save_itinerary

状态里只放轻量的控制信息和 ID；笔记、地点、要求、行程等业务数据在 SQLite 业务库里（按 user_id / trip_id）。
"""
from __future__ import annotations

import operator
import sqlite3
from datetime import datetime
from typing import Annotated, Any, Optional, TypedDict
from zoneinfo import ZoneInfo

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from travel_agent.config import get_settings
from travel_agent.graph import summarizer
from travel_agent.ingest.links import extract_links
from travel_agent.ingest.pipeline import import_text, process_note
from travel_agent.ingest.places import match_place
from travel_agent.memory.feedback import parse_feedback
from travel_agent.memory.requirements import Ledger, describe
from travel_agent.models import Itinerary, ItineraryDiff, new_id
from travel_agent.planning import clothing
from travel_agent.planning.city_eval import evaluate_cities
from travel_agent.planning.common import build_context
from travel_agent.planning.replan import (MAX_LEVEL, Located, conclude, diff as make_diff, fixable_hard, locate, replan_level,
                                          run_validate, unchanged)
from travel_agent.planning.scheduler import plan
from travel_agent.providers.hub import DataHub
from travel_agent.scheduler.nightly import refresh_for_date
from travel_agent.storage.db import Store, get_store

MAX_REVISIONS = 2


class TravelState(TypedDict, total=False):
    user_id: str
    trip_id: str
    trace_id: str
    event: dict[str, Any]
    intent: str
    today: str
    req_snapshot: list[str]
    import_summary: list[dict[str, Any]]
    city_options: list[dict[str, Any]]
    chosen_city: Optional[str]
    draft_id: Optional[str]
    revision: int
    dropped: list[str]
    located: dict[str, Any]
    level: int
    best: dict[str, Any]
    extra_blocks: dict[str, dict[str, str]]
    invalidated: dict[str, str]
    touch_dates: list[str]
    checks: list[dict[str, Any]]
    decision: dict[str, Any]
    change_reason: str
    origin: str
    outcome: dict[str, Any]
    log: Annotated[list[str], operator.add]


def _env(state: TravelState) -> tuple[Store, DataHub, str, str]:
    store = get_store()
    return store, DataHub(store, trace_id=state.get("trace_id", "")), state["user_id"], state["trip_id"]


def _today(store: Store, state: TravelState) -> str:
    ev = state.get("event") or {}
    if ev.get("today"):
        return ev["today"]
    trip = store.get_trip(state["trip_id"]) or {}
    return datetime.now(ZoneInfo(trip.get("timezone") or "Asia/Shanghai")).date().isoformat()


# =========================================================================== 入口
def main_router(state: TravelState) -> dict:
    """Main：识别本次事件属于哪条分支。界面按钮直接给出类型；自由文本按内容判断。"""
    store, _, _, trip_id = _env(state)
    ev = state.get("event") or {}
    t = ev.get("type", "message")
    if t == "message":
        text = ev.get("text", "")
        if extract_links(text):
            t = "recommend"
        elif store.current_version(trip_id) > 0:
            t = "feedback"
        elif any(k in text for k in ("去哪", "哪个城市", "推荐城市", "推荐目的地")):
            t = "recommend"
        else:
            t = "feedback"
    reset = {"draft_id": None, "revision": 0, "dropped": [], "located": {}, "level": 0, "best": {}, "extra_blocks": {},
             "invalidated": {}, "touch_dates": [], "checks": [], "decision": {}, "outcome": {}, "change_reason": "", "origin": t}
    return {**reset, "intent": t, "today": _today(store, state), "log": [f"入口识别：{t}"]}


def load_requirements(state: TravelState) -> dict:
    store, _, user_id, trip_id = _env(state)
    led = Ledger(store, user_id, trip_id)
    snap = [describe(r) for r in led.active()]
    profile = store.get_profile(user_id)
    return {"req_snapshot": snap, "log": [f"读取到 {len(snap)} 条有效要求" + (f"，用户资料 {len(profile)} 项" if profile else "")]}


def route_intent(state: TravelState) -> str:
    return {"recommend": "parse_notes", "plan": "prepare_planning", "feedback": "apply_feedback",
            "scheduled_check": "refresh_facts"}.get(state.get("intent", ""), END)


# =========================================================================== 分支一：从笔记推荐城市
def parse_notes(state: TravelState) -> dict:
    """解析笔记：导入事件里新带来的链接；已导入并提取过的笔记直接复用（不重复获取、不重复调用模型）。"""
    store, hub, user_id, trip_id = _env(state)
    ev = state.get("event") or {}
    summary = []
    if ev.get("text") and extract_links(ev["text"]):
        summary += [r.model_dump() for r in import_text(store, hub, user_id, trip_id, ev["text"], state.get("trace_id", ""))]
    for note in store.trip_notes(user_id, trip_id):
        if note.has_content and not store.get_extraction(user_id, note.note_key):
            summary.append(process_note(store, hub, user_id, trip_id, note, state.get("trace_id", "")).model_dump())
    places = store.get_places(trip_id)
    return {"import_summary": summary, "log": [f"笔记解析完成：候选地点 {len(places)} 个（本次新处理 {len(summary)} 篇）"]}


def evaluate_cities_node(state: TravelState) -> dict:
    """形成候选城市 → 查询关键条件 → 粗排 → 比较可兑现的重点收藏 → 给出理由。"""
    store, hub, user_id, trip_id = _env(state)
    opts = evaluate_cities(store, hub, user_id, trip_id)
    if not opts:
        return {"city_options": [], "outcome": {"status": "no_candidates", "message": "还没有可用于比较的城市：请先导入笔记，并确认识别到的地点。"},
                "log": ["没有候选城市"]}
    text = summarizer.explain_cities(opts, state.get("trace_id", ""))
    return {"city_options": [o.model_dump() for o in opts], "outcome": {"status": "awaiting_city", "message": text},
            "log": [f"候选城市评估完成：{'、'.join(f'{o.city}({o.score})' for o in opts)}"]}


def route_after_cities(state: TravelState) -> str:
    return "select_city" if state.get("city_options") else END


def select_city(state: TravelState) -> dict:
    """等待用户选择目的地（interrupt）。恢复后从这里继续，不会重新导入笔记。"""
    choice = interrupt({"kind": "select_city", "options": state.get("city_options", []),
                        "message": (state.get("outcome") or {}).get("message", "")})
    city = (choice or {}).get("city") if isinstance(choice, dict) else choice
    valid = {o["city"] for o in state.get("city_options", [])}
    if not city or city not in valid:
        return {"chosen_city": None, "outcome": {"status": "cancelled", "message": "没有选择目的地，本次推荐结束。"}, "log": ["用户未选择城市"]}
    return {"chosen_city": city, "log": [f"用户选择目的地：{city}"]}


def route_after_select(state: TravelState) -> str:
    return "prepare_planning" if state.get("chosen_city") else END


# =========================================================================== 分支二：详细规划
def prepare_planning(state: TravelState) -> dict:
    """确定城市与日期；复用仍有效的数据，只补查缺失或过期的信息。"""
    store, hub, user_id, trip_id = _env(state)
    ev = state.get("event") or {}
    trip = store.get_trip(trip_id)
    city = state.get("chosen_city") or ev.get("city") or trip.get("city")
    params = trip["params"]
    problems = []
    if not city:
        problems.append("还没有确定目的地城市")
    if not params.dates():
        problems.append("还没有填写出行日期")
    if problems:
        return {"outcome": {"status": "need_input", "message": "；".join(problems) + "。"}, "log": ["规划前信息不足"]}
    city = city.rstrip("市")
    store.update_trip(trip_id, city=city, timezone=hub.city_timezone(city))
    rematched = 0
    for p in store.get_places(trip_id):
        if (p.city or "").rstrip("市") == city and p.match_status in ("not_tried",):
            store.save_place(trip_id, match_place(p, hub))
            rematched += 1
    reused, fetched = 0, 0
    for d in params.dates():
        f = store.get_fact(f"weather:{city}:{d}")
        if f and f.ttl_hours not in (0, None) and f.is_fresh():
            reused += 1
        else:
            fetched += 1
        hub.weather(city, d)
    return {"chosen_city": city, "revision": 0, "dropped": [],
            "log": [f"规划准备：城市 {city}，日期 {params.start_date}~{params.end_date}；天气复用 {reused} 天、新查 {fetched} 天；补匹配地点 {rematched} 个"]}


def route_after_prepare(state: TravelState) -> str:
    return END if (state.get("outcome") or {}).get("status") == "need_input" else "schedule"


def _save_draft(store: Store, state: TravelState, itin: Itinerary, d: Optional[ItineraryDiff], reason: str) -> str:
    draft_id = state.get("draft_id") or new_id("dr")
    store.save_draft(draft_id, itin, d.model_dump_json() if d else None, reason, state.get("origin", ""))
    return draft_id


def schedule(state: TravelState) -> dict:
    """Python 排程：读取完整的有效要求和候选地点，生成草案。"""
    store, hub, user_id, trip_id = _env(state)
    ev = state.get("event") or {}
    ctx = build_context(store, hub, user_id, trip_id, state["chosen_city"], today=state.get("today"),
                        preferred_hotel_id=ev.get("preferred_hotel_id"))
    dropped = set(state.get("dropped") or [])
    for s in [s for s in ctx.stops if s.place_id in dropped]:
        ctx.excluded.append((s.place_id, s.name, "修订时为消除冲突而移除"))
    ctx.stops = [s for s in ctx.stops if s.place_id not in dropped]
    itin = plan(ctx, base_version=store.current_version(trip_id), reason=state.get("change_reason") or "首次规划")
    draft_id = _save_draft(store, state, itin, None, itin.change_reason)
    n = sum(1 for _, it in itin.all_items() if it.place_id and it.kind in ("visit", "meal"))
    return {"draft_id": draft_id, "log": [f"排程完成（第 {state.get('revision', 0) + 1} 次）：安排 {n} 个地点，未排入 {len(itin.unscheduled)} 个"]}


def validate_node(state: TravelState) -> dict:
    """独立可行性校验：用全部有效要求检查草案。"""
    store, hub, user_id, trip_id = _env(state)
    d = store.get_draft(state["draft_id"])
    itin: Itinerary = d["itinerary"]
    itin.violations = run_validate(store, hub, user_id, trip_id, itin, today=state.get("today"))
    store.save_draft(state["draft_id"], itin, d["diff_json"], d["reason"], d["origin"])
    hard = itin.hard_violations
    return {"log": [f"校验：硬冲突 {len(hard)} 项，待确认 {sum(v.severity == 'unknown' for v in itin.violations)} 项"]}


def route_after_validate(state: TravelState) -> str:
    itin: Itinerary = get_store().get_draft(state["draft_id"])["itinerary"]
    if itin.hard_violations and state.get("revision", 0) < MAX_REVISIONS:
        return "revise"
    return "present_draft"


def revise(state: TravelState) -> dict:
    """有限修订：把卷入硬冲突的非必去地点移出候选后重排；次数有上限，避免无限循环。"""
    store, _, _, trip_id = _env(state)
    itin: Itinerary = store.get_draft(state["draft_id"])["itinerary"]
    by_id = {it.item_id: it for _, it in itin.all_items()}
    must = {p.place_id for p in store.get_places(trip_id) if p.priority == "must"}
    drop = set(state.get("dropped") or [])
    before = len(drop)
    for v in itin.hard_violations:
        for iid in v.item_ids:
            it = by_id.get(iid)
            if it and it.place_id and it.place_id not in must and not it.locked:
                drop.add(it.place_id)
    if len(drop) == before:  # 没有可移除的具体项（如超预算/必去排不上）：移除全部可选景点后再试一次
        drop |= {it.place_id for it in by_id.values() if it.place_id and it.place_id not in must and it.kind == "visit"}
    return {"dropped": sorted(drop), "revision": state.get("revision", 0) + 1,
            "log": [f"修订第 {state.get('revision', 0) + 1} 次：移出 {len(drop) - before} 个卷入冲突的可选地点后重排"]}


def present_draft(state: TravelState) -> dict:
    """Summarizer：补充衣物建议，组织草案说明（解释的是程序算出的结构化结果）。"""
    store, hub, user_id, trip_id = _env(state)
    d = store.get_draft(state["draft_id"])
    itin: Itinerary = d["itinerary"]
    base = store.get_itinerary(trip_id)
    trip = store.get_trip(trip_id)
    itin = clothing.advise(itin, Ledger(store, user_id, trip_id).active(), today=state.get("today"),
                           packed=(store.get_profile(user_id).get("packed") or {}).get(trip_id))
    df = make_diff(base, itin) if base else make_diff(None, itin)
    store.save_draft(state["draft_id"], itin, df.model_dump_json(), d["reason"], d["origin"])
    msg = summarizer.explain_plan(itin, df, state.get("req_snapshot", []), state.get("trace_id", ""))
    if itin.hard_violations:
        msg += ("\n\n⚠️ 经过有限次修订仍有冲突未解决（启发式未找到满足全部条件的安排，不代表无解）。你可以调整要求后再试，或确认带着这些冲突保存。")
    return {"outcome": {"status": "awaiting_confirm", "message": msg, "draft_id": state["draft_id"]}, "log": ["已生成草案，等待用户确认"]}


def confirm_draft(state: TravelState) -> dict:
    """等待用户确认草案（interrupt）。可确认、放弃，或直接提出修改意见。"""
    decision = interrupt({"kind": "confirm_plan", "draft_id": state.get("draft_id"),
                          "message": (state.get("outcome") or {}).get("message", "")})
    if not isinstance(decision, dict):
        decision = {"action": str(decision)}
    return {"decision": decision, "log": [f"用户决定：{decision.get('action')}"]}


def route_after_confirm(state: TravelState) -> str:
    a = (state.get("decision") or {}).get("action")
    if a == "confirm":
        return "save_itinerary"
    if a == "modify" and (state.get("decision") or {}).get("text"):
        return "apply_feedback"
    return "discard_draft"


def discard_draft(state: TravelState) -> dict:
    store = get_store()
    if state.get("draft_id"):
        store.set_draft_status(state["draft_id"], "rejected")
    return {"draft_id": None, "outcome": {"status": "rejected", "message": "已放弃这份草案，正式行程没有变化。"}, "log": ["草案被放弃"]}


def save_itinerary(state: TravelState) -> dict:
    """保存为新的正式版本。版本号不一致（期间已有更新的确认）时作废，不覆盖。"""
    store, hub, user_id, trip_id = _env(state)
    d = store.get_draft(state["draft_id"])
    itin: Itinerary = d["itinerary"]
    ok, version, why = store.commit_itinerary(itin, expected_base=itin.base_version, diff_json=d["diff_json"])
    if not ok:
        store.set_draft_status(state["draft_id"], "stale")
        return {"draft_id": None, "outcome": {"status": "stale", "message": why}, "log": ["保存失败：草案已过期（版本冲突）"]}
    store.set_draft_status(state["draft_id"], "confirmed")
    store.update_trip(trip_id, city=itin.city, timezone=hub.city_timezone(itin.city), status="active")
    for other in store.pending_drafts(trip_id):   # 其余基于旧版本的待确认草案一并作废
        store.set_draft_status(other["draft_id"], "stale")
    return {"draft_id": None, "outcome": {"status": "saved", "version": version, "message": f"已保存为正式行程 v{version}。"},
            "log": [f"保存正式行程 v{version}"]}


# =========================================================================== 分支三：反馈与旅中调整
def apply_feedback(state: TravelState) -> dict:
    """Feedback：把用户的话转成明确的要求变更，由程序合并进账本；未提到的要求保持不变。"""
    store, hub, user_id, trip_id = _env(state)
    ev = state.get("event") or {}
    text = (state.get("decision") or {}).get("text") or ev.get("text", "")
    if state.get("draft_id"):
        store.set_draft_status(state["draft_id"], "superseded")
    trip = store.get_trip(trip_id)
    led = Ledger(store, user_id, trip_id)
    names = [p.name for p in store.get_places(trip_id)]
    if text.strip():
        fp, path = parse_feedback(text, state["today"], trip["params"].dates(), led.active(), names, state.get("trace_id", ""))
    else:   # 没有新的话：只按当前有效要求重新检查（例如用户刚在界面上撤销了某条要求）
        from travel_agent.models import FeedbackParse
        fp, path, text = FeedbackParse(), "未解析", "按当前要求重新检查"
    # 单日要求的日期必须落在本次行程内；否则多半是“今天/明天”指代不清，先问清楚，不写入无效日期
    tdates = trip["params"].dates()
    off = [o for o in fp.ops if o.scope_date and tdates and o.scope_date not in tdates and o.op != "revoke"]
    if off:
        fp.ops = [o for o in fp.ops if o not in off]
        fp.clarification = (f"你提到的日期（{'、'.join(sorted({o.scope_date for o in off}))}）不在本次行程（{tdates[0]} ~ {tdates[-1]}）内，"
                            f"“{off[0].content}”是指行程中的哪一天？可以说“第一天/第二天”或具体日期。")
    results = led.apply(fp.ops, origin_text=text)
    touch = sorted({o.scope_date for o in fp.ops if o.scope_date})
    snap = [describe(r) for r in led.active()]
    msg = ("要求更新（" + path + "）：\n" + "\n".join(f"- {r}" for r in results)) if results else (
        "按当前有效要求重新检查。" if path == "未解析" else "没有识别到需要更新的要求。")
    if fp.summary and "未能结构化" in fp.summary:
        msg += "\n" + fp.summary
    out: dict[str, Any] = {"touch_dates": touch, "req_snapshot": snap, "change_reason": text, "decision": {}, "draft_id": None,
                           "revision": 0, "dropped": [], "log": [f"反馈解析（{path}）：{len(fp.ops)} 项变更"]}
    pend = [r for r in led.pending()]
    extra = {"pending_long_term": [{"req_id": r.req_id, "content": r.content} for r in pend]} if pend else {}
    if fp.clarification:
        out["outcome"] = {"status": "need_clarification", "message": msg + "\n\n需要你补充：" + fp.clarification, **extra}
    elif store.current_version(trip_id) == 0 and not state.get("chosen_city") and not trip.get("city"):
        out["outcome"] = {"status": "requirements_updated", "message": msg + "\n\n还没有行程，这些要求会在规划时生效。", **extra}
    else:
        out["outcome"] = {"status": "replanning", "message": msg, **extra}
    return out


def route_after_feedback(state: TravelState) -> str:
    st = (state.get("outcome") or {}).get("status")
    if st != "replanning":
        return END
    if get_store().current_version(state["trip_id"]) > 0:
        return "locate_affected"
    return "prepare_planning"   # 还没有正式行程（在草案阶段提出修改）：带着新要求重新规划


def refresh_facts(state: TravelState) -> dict:
    """定时事件：刷新次日相关的天气、营业、预约、交通信息。"""
    store, hub, user_id, trip_id = _env(state)
    ev = state.get("event") or {}
    base = store.get_itinerary(trip_id)
    if base is None:
        return {"outcome": {"status": "skipped", "message": "没有正式行程，跳过复核。"}, "log": ["定时复核：无正式行程"]}
    if ev.get("base_version") is not None and ev["base_version"] != base.version:
        return {"outcome": {"status": "stale", "message": f"复核任务基于 v{ev['base_version']}，当前已是 v{base.version}，任务作废。"},
                "log": ["定时复核：版本已变化，作废"]}
    target = ev["target_date"]
    blocks, invalid, checks = refresh_for_date(store, hub, base, target)
    return {"extra_blocks": blocks, "invalidated": invalid, "checks": checks, "touch_dates": [],
            "change_reason": f"21:00 复核 {target} 的安排", "log": [f"刷新 {target} 的事实：{len(checks)} 项检查，{sum(c['changed'] for c in checks)} 项有变化"]}


def route_after_refresh(state: TravelState) -> str:
    return END if (state.get("outcome") or {}).get("status") in ("skipped", "stale") else "locate_affected"


def locate_affected(state: TravelState) -> dict:
    """定位受影响的安排（程序判断，不靠模型猜）。"""
    store, hub, user_id, trip_id = _env(state)
    base = store.get_itinerary(trip_id)
    loc = locate(store, hub, user_id, trip_id, base, state.get("today"), state.get("extra_blocks"), state.get("invalidated"),
                 state.get("touch_dates"))
    return {"located": loc.model_dump(), "level": loc.start_level, "best": {},
            "log": ["受影响的安排：" + ("、".join(loc.affected_names) if loc.affected_names else "无") +
                    (f"；涉及日期 {loc.aff_dates}" if loc.aff_dates else "")]}


def route_after_locate(state: TravelState) -> str:
    return "no_change" if state["located"].get("nothing_to_do") else "local_replan"


def no_change(state: TravelState) -> dict:
    """无需修改：记录检查结果，保留原行程，不打扰用户确认。"""
    prev = (state.get("outcome") or {}).get("message", "")
    msg = (prev + "\n\n" if prev and state.get("intent") == "feedback" else "") + "现有行程仍满足全部有效要求，无需修改。"
    notes = state["located"].get("notes") or []
    if notes:
        msg += "\n提示：" + "；".join(notes)
    return {"outcome": {"status": "no_change", "message": msg, "checks": state.get("checks", [])}, "log": ["无需修改，保留原行程"]}


def local_replan(state: TravelState) -> dict:
    """按当前范围级别重排（1=只动受影响项，2=重排受影响的日期，3=重排剩余全部），保留已完成与有效预约。"""
    store, hub, user_id, trip_id = _env(state)
    base = store.get_itinerary(trip_id)
    loc = Located.model_validate(state["located"])
    draft = replan_level(store, hub, user_id, trip_id, base, loc, state["level"], state.get("today"), state.get("extra_blocks"),
                         state.get("invalidated"), state.get("change_reason", ""))
    draft_id = state.get("draft_id") or new_id("dr")
    best = state.get("best") or {}
    hard = len(draft.hard_violations)
    if not best or hard < best["hard"]:
        store.save_draft(draft_id, draft, None, state.get("change_reason", ""), state.get("origin", ""))
        best = {"hard": hard, "level": state["level"], "fixable": fixable_hard(base, draft, state.get("today"))}
    return {"draft_id": draft_id, "best": best, "log": [f"重排（范围级别 {state['level']}）：硬冲突 {hard} 项"]}


def global_check(state: TravelState) -> dict:
    """全局复检结果汇总（复检本身已对整份行程、全部有效要求执行）。"""
    b = state["best"]
    return {"log": [f"全局复检：当前最优方案硬冲突 {b['hard']} 项（级别 {b['level']}）"]}


def route_after_check(state: TravelState) -> str:
    # 只有“扩大范围可能解决”的冲突才值得扩大；与已预约/锁定安排的矛盾交给用户取舍
    if state["best"]["fixable"] > 0 and state["level"] < MAX_LEVEL:
        return "widen"
    return "present_changes"


def widen(state: TravelState) -> dict:
    return {"level": state["level"] + 1, "log": [f"局部修复未通过，扩大调整范围到级别 {state['level'] + 1}"]}


def present_changes(state: TravelState) -> dict:
    """展示变化、原因与影响，等待确认。草案不覆盖正式行程。"""
    store, hub, user_id, trip_id = _env(state)
    base = store.get_itinerary(trip_id)
    d = store.get_draft(state["draft_id"])
    draft: Itinerary = d["itinerary"]
    loc = Located.model_validate(state["located"])
    draft = clothing.advise(draft, Ledger(store, user_id, trip_id).active(), today=state.get("today"),
                            packed=(store.get_profile(user_id).get("packed") or {}).get(trip_id))
    df = conclude(base, draft, state["best"]["level"], loc, state.get("today"))
    head = (state.get("outcome") or {}).get("message", "") if state.get("intent") == "feedback" else ""
    if not df.changes:
        store.set_draft_status(state["draft_id"], "rejected")
        tips = ("\n提示：" + "；".join(loc.notes)) if loc.notes else ""
        if draft.hard_violations:   # 行程没法改，但冲突真实存在：必须告诉用户，不能当作“无需修改”
            msg = ((head + "\n\n") if head else "") + "行程没有改动，但存在需要你取舍的冲突：\n" + \
                "\n".join(f"- {v.message}" for v in draft.hard_violations) + "\n\n" + df.scope_note.split(" ", 1)[-1] + tips
            return {"draft_id": None, "outcome": {"status": "conflict", "message": msg, "checks": state.get("checks", [])},
                    "log": ["重排未能改动行程，存在需用户取舍的冲突"]}
        return {"draft_id": None, "outcome": {"status": "no_change", "message": ((head + "\n\n") if head else "") +
                                              "重新检查后行程无需改动。" + tips, "checks": state.get("checks", [])},
                "log": ["重排结果与原行程一致"]}
    store.save_draft(state["draft_id"], draft, df.model_dump_json(), state.get("change_reason", ""), state.get("origin", ""))
    msg = (head + "\n\n" if head else "") + summarizer.explain_changes(draft, df, loc.notes, state.get("req_snapshot", []),
                                                                      state.get("change_reason", ""), state.get("trace_id", ""))
    return {"outcome": {"status": "awaiting_confirm", "message": msg, "draft_id": state["draft_id"], "checks": state.get("checks", [])},
            "log": ["已生成修订草案，等待用户确认"]}


def route_after_present_changes(state: TravelState) -> str:
    return "confirm_draft" if state.get("draft_id") else END


# =========================================================================== 组图
def build_graph(checkpointer=None):
    g = StateGraph(TravelState)
    for name, fn in [("main_router", main_router), ("load_requirements", load_requirements), ("parse_notes", parse_notes),
                     ("evaluate_cities", evaluate_cities_node), ("select_city", select_city), ("prepare_planning", prepare_planning),
                     ("schedule", schedule), ("validate", validate_node), ("revise", revise), ("present_draft", present_draft),
                     ("confirm_draft", confirm_draft), ("save_itinerary", save_itinerary), ("discard_draft", discard_draft),
                     ("apply_feedback", apply_feedback), ("refresh_facts", refresh_facts), ("locate_affected", locate_affected),
                     ("no_change", no_change), ("local_replan", local_replan), ("global_check", global_check), ("widen", widen),
                     ("present_changes", present_changes)]:
        g.add_node(name, fn)
    g.add_edge(START, "main_router")
    g.add_edge("main_router", "load_requirements")
    g.add_conditional_edges("load_requirements", route_intent, ["parse_notes", "prepare_planning", "apply_feedback", "refresh_facts", END])
    g.add_edge("parse_notes", "evaluate_cities")
    g.add_conditional_edges("evaluate_cities", route_after_cities, ["select_city", END])
    g.add_conditional_edges("select_city", route_after_select, ["prepare_planning", END])
    g.add_conditional_edges("prepare_planning", route_after_prepare, ["schedule", END])
    g.add_edge("schedule", "validate")
    g.add_conditional_edges("validate", route_after_validate, ["revise", "present_draft"])
    g.add_edge("revise", "schedule")
    g.add_edge("present_draft", "confirm_draft")
    g.add_conditional_edges("confirm_draft", route_after_confirm, ["save_itinerary", "apply_feedback", "discard_draft"])
    g.add_edge("save_itinerary", END)
    g.add_edge("discard_draft", END)
    g.add_conditional_edges("apply_feedback", route_after_feedback, ["locate_affected", "prepare_planning", END])
    g.add_conditional_edges("refresh_facts", route_after_refresh, ["locate_affected", END])
    g.add_conditional_edges("locate_affected", route_after_locate, ["no_change", "local_replan"])
    g.add_edge("no_change", END)
    g.add_edge("local_replan", "global_check")
    g.add_conditional_edges("global_check", route_after_check, ["widen", "present_changes"])
    g.add_edge("widen", "local_replan")
    g.add_conditional_edges("present_changes", route_after_present_changes, ["confirm_draft", END])
    return g.compile(checkpointer=checkpointer)


def open_checkpointer(path=None) -> SqliteSaver:
    """持久化检查点：进程重启后可按 thread_id（= trip_id）恢复到中断处。"""
    path = path or get_settings().checkpoint_path
    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver
