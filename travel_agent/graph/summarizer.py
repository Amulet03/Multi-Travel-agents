"""Summarizer：把程序算出的结构化结果解释给用户。

事实（时间、费用、冲突、差异）全部来自程序；模板版本总是可用。
配置了真实大模型时，可让模型把同一份结构化内容润色成更自然的说明——只允许复述，不允许新增事实；
模型失败或未配置时退回模板。
"""
from __future__ import annotations

import json

from pydantic import BaseModel

from travel_agent.llm.client import LLMOutputError, LLMUnavailable, get_llm, structured_call
from travel_agent.models import CityOption, Itinerary, ItineraryDiff

CHANGE_CN = {"added": "新增", "removed": "移除", "moved": "调整时间", "modified": "变化", "kept": "保留"}


class Explanation(BaseModel):
    text: str


POLISH_PROMPT = """你是旅行助手的说明撰写者。下面是程序已经算好的结构化结果（JSON）和一份模板说明。
请把说明改写得更自然、简洁，使用中文。严格要求：只复述 JSON 和模板里已有的事实与数字，
不得新增地点、时间、价格、天气或任何判断；标注为“演示/估算/未核实/季节参考”的信息必须保留这些标注。"""


def _polish(task: str, template: str, data: dict, trace_id: str) -> str:
    if not get_llm().is_real:
        return template
    try:
        user = "结构化结果：\n" + json.dumps(data, ensure_ascii=False)[:6000] + "\n\n模板说明：\n" + template
        return structured_call(task, POLISH_PROMPT, user, Explanation, trace_id=trace_id, max_retries=1).text
    except (LLMUnavailable, LLMOutputError):
        return template


def explain_cities(opts: list[CityOption], trace_id: str = "") -> str:
    lines = ["按“这次能兑现多少重点收藏”比较（不是按收藏数量）："]
    for o in opts:
        tag = "推荐" if o.rank == 1 and o.feasible else ("可行" if o.feasible else "有硬伤")
        lines.append(f"\n**{o.rank}. {o.city}**（{tag}，综合分 {o.score}）")
        lines += [f"- {r}" for r in o.reasons]
        if o.weather_summary:
            lines.append(f"- 天气：{o.weather_summary}（{ {'confirmed': '预报', 'seasonal': '季节参考，非预报', 'demo': '演示数据'}.get(o.weather_status, '未核实') }）")
        if o.booking_alerts:
            lines.append("- 需预约：" + "；".join(o.booking_alerts[:3]))
        lines += [f"- 风险：{r}" for r in o.risks]
        lines += [f"- 未知：{u}" for u in o.unknowns]
    return _polish("explain_cities", "\n".join(lines), {"options": [o.model_dump() for o in opts]}, trace_id)


def _violations_text(itin: Itinerary) -> list[str]:
    out = []
    hard = [v for v in itin.violations if v.severity == "hard"]
    soft = [v for v in itin.violations if v.severity == "soft"]
    unk = [v for v in itin.violations if v.severity == "unknown"]
    if hard:
        out.append("**冲突（需处理）：**")
        out += [f"- {v.message}" for v in hard]
    if soft:
        out.append("**提醒：**")
        out += [f"- {v.message}" for v in soft]
    if unk:
        out.append(f"**待确认（{len(unk)} 项信息未核实，未知不算通过）：**")
        out += [f"- {v.message}" for v in unk[:6]]
        if len(unk) > 6:
            out.append(f"- ……其余 {len(unk) - 6} 项见行程页")
    return out


def explain_plan(itin: Itinerary, df: ItineraryDiff, reqs: list[str], trace_id: str = "") -> str:
    n = sum(1 for _, it in itin.all_items() if it.place_id and it.kind in ("visit", "meal"))
    lines = [f"**{itin.city} {itin.start_date} ~ {itin.end_date} 行程草案**：安排了 {n} 个收藏地点，预计总花费约 {itin.cost.total:.0f} 元（{itin.cost.people} 人）。"]
    if itin.hotel:
        lines.append(f"住宿建议：{itin.hotel.name}——{itin.hotel.reason}")
    if itin.unscheduled:
        lines.append("**没有排进去的地点：**")
        lines += [f"- {u.name}：{u.reason}" for u in itin.unscheduled]
    lines += _violations_text(itin)
    if reqs:
        lines.append(f"本次规划读取并检查了全部 {len(reqs)} 条有效要求。")
    return _polish("explain_plan", "\n".join(lines), {"itinerary": itin.model_dump(exclude={"days": {"__all__": {"items": {"__all__": {"notes", "booking"}}}}}),
                                                      "requirements": reqs}, trace_id)


def explain_changes(itin: Itinerary, df: ItineraryDiff, notes: list[str], reqs: list[str], reason: str, trace_id: str = "") -> str:
    lines = [f"**修订草案**（原因：{reason or '条件变化'}）", df.scope_note, df.summary, ""]
    for c in df.changes:
        when = f"{c.before or ''}{' → ' if c.before and c.after else ''}{c.after or ''}"
        lines.append(f"- {CHANGE_CN[c.change]}「{c.name}」{when}：{c.reason}")
    if notes:
        lines.append("")
        lines += [f"- 提示：{x}" for x in notes]
    lines.append("")
    lines += _violations_text(itin)
    if reqs:
        lines.append(f"\n修订后已用全部 {len(reqs)} 条有效要求重新检查，未被提到的要求保持不变：")
        lines += [f"- {r}" for r in reqs]
    lines.append("\n确认前不会替换正式行程；如涉及改订或新增支出，请你自行操作，系统不会自动下单。")
    return _polish("explain_changes", "\n".join(lines), {"diff": df.model_dump(), "notes": notes, "requirements": reqs}, trace_id)
