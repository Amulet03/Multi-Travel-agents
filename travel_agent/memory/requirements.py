"""要求账本：长期偏好 / 本次旅行要求 / 单日（或某时段）例外。

- 每条要求独立保存：内容、适用范围、来源、创建时间、有效期限、强制程度、确认状态。
- Feedback 只产出明确的变更（ChangeOp）；合并由本模块的程序完成，未被提到的要求原样保留。
- “生效值”按范围从窄到宽取：时段 > 单日 > 本次旅行 > 长期。撤销窄范围的例外后，自然恢复到上一层。
- 不同类别互不影响：放宽今晚房价（hotel_price_max 的单日例外）不会动总预算（budget_total）。
"""
from __future__ import annotations

from typing import Any, Optional

from travel_agent.models import ChangeOp, Requirement, now_iso
from travel_agent.storage.db import Store

# 同一范围内只应有一个生效值的类别
SINGLETON = {"budget_total", "hotel_price_max", "walking_limit_km", "return_by", "arrive_at", "day_start_after",
             "day_end_before", "rewear_ok"}
SPECIFICITY = {"long_term": 1, "trip": 2, "day": 3, "segment": 4}
KIND_LABEL = {"diet_avoid": "饮食禁忌", "budget_total": "总预算", "hotel_price_max": "酒店每晚上限", "walking_limit_km": "每日步行上限",
              "pace_relaxed": "少走/轻松", "return_by": "返程时间", "arrive_at": "到达时间", "indoor_only": "只排室内",
              "must_visit": "必去", "avoid_place": "不去", "day_start_after": "最早出发", "day_end_before": "最晚结束",
              "rewear_ok": "衣物复穿", "other": "其他要求"}
SCOPE_LABEL = {"long_term": "长期", "trip": "本次旅行", "day": "单日", "segment": "某时段"}
PART_LABEL = {"morning": "上午", "afternoon": "下午", "evening": "晚上", "night": "夜间", "all_day": "全天", None: ""}


def describe(r: Requirement) -> str:
    where = SCOPE_LABEL[r.scope]
    if r.scope in ("day", "segment"):
        where = f"{r.scope_date or '?'}{PART_LABEL.get(r.scope_part, '')}"
    tag = "硬" if r.strength == "hard" else "软"
    src = {"user_explicit": "用户明确", "system_inferred": "系统推测", "note_hint": "笔记线索"}[r.source]
    return f"[{where}｜{KIND_LABEL.get(r.kind, r.kind)}｜{tag}｜{src}] {r.content}"


def _applies(r: Requirement, day: Optional[str], part: Optional[str]) -> bool:
    if r.scope in ("long_term", "trip"):
        return True
    if day is None or r.scope_date != day:
        return False
    if r.scope == "segment" or r.scope_part not in (None, "all_day"):
        return part is None or r.scope_part == part or part == "all_day"
    return True


class Ledger:
    def __init__(self, store: Store, user_id: str, trip_id: Optional[str]):
        self.store, self.user_id, self.trip_id = store, user_id, trip_id

    # ------------------------------------------------------------ 读取
    def all(self, include_inactive: bool = False) -> list[Requirement]:
        return self.store.list_requirements(self.user_id, self.trip_id, include_inactive)

    def active(self) -> list[Requirement]:
        """当前有效且已确认的要求（待确认的长期候选不参与规划）。"""
        return [r for r in self.all() if r.confirm_status == "confirmed"]

    def pending(self) -> list[Requirement]:
        return [r for r in self.all() if r.confirm_status == "pending"]

    # ------------------------------------------------------------ 变更
    def apply(self, ops: list[ChangeOp], origin_text: str = "", source: str = "user_explicit") -> list[str]:
        """逐条执行变更，返回可读的执行结果。只动 ops 涉及的要求。"""
        results = []
        for op in ops:
            msg = self._apply_one(op, origin_text, source)
            self.store.log_requirement_event(self.user_id, self.trip_id, origin_text, op.model_dump(), msg)
            results.append(msg)
        return results

    def _new(self, op: ChangeOp, origin_text: str, source: str, **over: Any) -> Requirement:
        scope = over.get("scope", op.scope)
        r = Requirement(
            user_id=self.user_id, trip_id=None if scope == "long_term" else self.trip_id, kind=op.kind, content=op.content,
            params=op.params, scope=scope, scope_date=op.scope_date if scope in ("day", "segment") else None,
            scope_part=op.scope_part if scope in ("day", "segment") else None,
            source=("user_explicit" if op.explicit else "system_inferred") if source == "user_explicit" else source,  # type: ignore[arg-type]
            strength=op.strength, confirm_status=over.get("confirm_status", "confirmed"),
            expires_at=op.scope_date if scope in ("day", "segment") else None, origin_text=origin_text)
        self.store.save_requirement(r)
        return r

    def _same_slot(self, op: ChangeOp) -> list[Requirement]:
        out = []
        for r in self.all():
            if r.kind != op.kind or r.scope != op.scope:
                continue
            if op.scope in ("day", "segment") and (r.scope_date != op.scope_date or (r.scope_part or "all_day") != (op.scope_part or "all_day")):
                continue
            out.append(r)
        return out

    def _retire(self, r: Requirement, status: str, replaced_by: Optional[str] = None) -> None:
        r.status, r.replaced_by = status, replaced_by  # type: ignore[assignment]
        self.store.save_requirement(r)

    def _apply_one(self, op: ChangeOp, origin_text: str, source: str) -> str:
        if op.op == "override_day":
            op = op.model_copy(update={"scope": "segment" if op.scope_part not in (None, "all_day") else "day"})
            if not op.scope_date:
                return f"未执行：单日例外缺少日期（{op.content}）"
        if op.op in ("add", "replace", "override_day"):
            if op.scope in ("day", "segment") and not op.scope_date:
                return f"未执行：单日要求缺少日期（{op.content}）"
            old: list[Requirement] = []
            if op.target_req_id and (t := self.store.get_requirement(op.target_req_id)) and t.status == "active":
                old = [t]
            elif op.kind in SINGLETON:
                old = self._same_slot(op)
            elif op.kind != "other":
                old = [r for r in self._same_slot(op) if r.params == op.params]
                if old and op.op != "replace":
                    return f"已存在相同要求，未重复记录：{describe(old[0])}"
            new = self._new(op, origin_text, source)
            for r in old:
                self._retire(r, "superseded", new.req_id)
            extra = ""
            if op.long_term_candidate and op.scope != "long_term":
                cand = self._new(op, origin_text, source, scope="long_term", confirm_status="pending")
                extra = f"；另记为待确认的长期偏好候选（{cand.req_id}），确认前不会用于其他旅行"
            verb = "替换" if old else ("记录单日例外" if op.op == "override_day" else "新增")
            return f"{verb}：{describe(new)}" + (f"（原：{old[0].content}）" if old else "") + extra
        if op.op == "revoke":
            targets: list[Requirement] = []
            if op.target_req_id and (t := self.store.get_requirement(op.target_req_id)) and t.status == "active":
                targets = [t]
            else:
                for r in self.all():
                    if r.kind != op.kind and not (op.kind == "other" and op.params.get("any_kind")):
                        continue
                    if op.scope_date and r.scope_date != op.scope_date:
                        continue
                    if op.scope in ("day", "segment") and r.scope not in ("day", "segment"):
                        continue
                    if op.scope in ("trip", "long_term") and r.scope != op.scope and not op.params.get("any_scope"):
                        continue
                    if op.params.get("items") and r.params.get("items") and not set(op.params["items"]) & set(r.params["items"]):
                        continue
                    if op.params.get("name") and r.params.get("name") != op.params["name"]:
                        continue
                    targets.append(r)
            if not targets:
                return f"未找到可撤销的要求：{op.content}"
            for r in targets:
                self._retire(r, "revoked")
            return "撤销：" + "；".join(describe(r) for r in targets)
        return f"未知操作：{op.op}"

    def confirm_pending(self, req_id: str, accept: bool) -> str:
        r = self.store.get_requirement(req_id)
        if not r or r.confirm_status != "pending":
            return "没有这条待确认的偏好"
        if accept:
            r.confirm_status = "confirmed"
            self.store.save_requirement(r)
            return f"已保存为长期偏好：{r.content}"
        self._retire(r, "revoked")
        return f"未保存为长期偏好（仅本次旅行有效）：{r.content}"


# ---------------------------------------------------------------- 生效值解析（纯函数，供排程与校验共用）
def effective(reqs: list[Requirement], kind: str, day: Optional[str] = None, part: Optional[str] = None) -> Optional[Requirement]:
    """单值类别在某天（某时段）的生效要求：范围最窄者优先，同范围取最新。"""
    cands = [r for r in reqs if r.kind == kind and r.status == "active" and r.confirm_status == "confirmed" and _applies(r, day, part)]
    if not cands:
        return None
    return max(cands, key=lambda r: (SPECIFICITY[r.scope], r.created_at))


def collect(reqs: list[Requirement], kind: str, day: Optional[str] = None, part: Optional[str] = None) -> list[Requirement]:
    """集合类别（饮食禁忌、必去、不去、室内等）在某天适用的全部要求。"""
    return [r for r in reqs if r.kind == kind and r.status == "active" and r.confirm_status == "confirmed" and _applies(r, day, part)]


def day_scoped(reqs: list[Requirement], kind: str, day: str) -> list[Requirement]:
    return [r for r in reqs if r.kind == kind and r.status == "active" and r.confirm_status == "confirmed"
            and r.scope in ("day", "segment") and r.scope_date == day]


def diet_items(reqs: list[Requirement], day: Optional[str] = None) -> set[str]:
    return {i for r in collect(reqs, "diet_avoid", day) for i in r.params.get("items", [])}
