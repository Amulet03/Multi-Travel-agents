"""提取实体 → 候选地点：合并去重、地图 POI 匹配与消歧。

规则：
- 同名 + 同分店（或都没有分店信息的景点）才合并；餐厅/酒店同名但分店不同或一方缺分店时不按名称合并。
- 地图匹配后，若两个候选地点匹配到同一个 POI，则合并记录并保留全部来源。
- 候选 POI 不唯一 → ambiguous，由用户选择；找不到 → unmatched，保留为未确认地点。
- 笔记推荐不等于必去：priority 默认为 unset。
"""
from __future__ import annotations

import re
from typing import Optional

from travel_agent.models import CandidatePlace, ExtractedPlace, NoteExtraction, NoteRecord, POI, PlaceSource
from travel_agent.providers.hub import DataHub
from travel_agent.storage.db import Store

_BR = re.compile(r"[（(]([^（()）]+)[)）]")


def norm_name(s: str) -> str:
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def split_branch(name: str, branch: Optional[str]) -> tuple[str, Optional[str]]:
    """“东方削面(迎泽街店)” → (“东方削面”, “迎泽街店”)。只拆分名称里已有的括号，不新增信息。"""
    m = _BR.search(name or "")
    if m and (m.group(1).endswith(("店", "分店", "总店", "馆")) or branch):
        return _BR.sub("", name).strip(), branch or m.group(1).strip()
    return (name or "").strip(), (branch or None)


def _same_place(a: CandidatePlace, name: str, branch: Optional[str], city: Optional[str], category: str) -> bool:
    if norm_name(a.name) != norm_name(name):
        return False
    if a.city and city and a.city.rstrip("市") != city.rstrip("市"):
        return False
    ab, bb = norm_name(a.branch or ""), norm_name(branch or "")
    if ab and bb:
        return ab == bb
    if ab or bb:
        return False  # 一方有分店信息、一方没有：不能只按名称合并
    return True       # 都没有分店信息且同城同名：视为同一条收藏（地图匹配阶段仍可能提示多分店）


def _merge_fields(place: CandidatePlace, ex: ExtractedPlace, note: NoteRecord) -> None:
    place.sources.append(PlaceSource(note_key=note.note_key, note_title=note.title, evidence=ex.evidence,
                                     extracted=ex.model_dump(exclude={"evidence"})))
    have = {d.name for d in place.dishes}
    place.dishes += [d for d in ex.dishes if d.name not in have]
    for attr, val in (("price_hints", ex.price_hint), ("time_hints", ex.time_hint), ("duration_hints", ex.duration_hint)):
        if val and val not in getattr(place, attr):
            getattr(place, attr).append(val)
    place.conditions += [c for c in ex.conditions if c not in place.conditions]
    place.uncertain += [u for u in ex.uncertain if u not in place.uncertain]
    place.address_hint = place.address_hint or ex.address_hint
    place.city = place.city or ex.city
    if ex.sentiment == "not_recommended":
        place.not_recommended = True


def merge_extraction(existing: list[CandidatePlace], note: NoteRecord, ext: NoteExtraction) -> tuple[list[CandidatePlace], list[CandidatePlace]]:
    """把一篇笔记的提取结果并入候选地点。返回 (全部地点, 本次新增或更新的地点)。重复导入同一笔记不会重复计来源。"""
    places = list(existing)
    touched: list[CandidatePlace] = []
    default_city = ext.cities[0] if len(ext.cities) == 1 else None
    for ex in ext.places:
        name, branch = split_branch(ex.name, ex.branch)
        if not name:
            continue
        city = ex.city or default_city
        hit = next((p for p in places if _same_place(p, name, branch, city, ex.category)), None)
        if hit is None:
            hit = CandidatePlace(name=name, category=ex.category, city=city, branch=branch)
            if not city and len(ext.cities) > 1:
                hit.uncertain.append(f"笔记涉及多个城市（{'、'.join(ext.cities)}），该地点属于哪个城市待确认")
            places.append(hit)
        if any(s.note_key == note.note_key for s in hit.sources):
            continue  # 同一笔记重复导入
        _merge_fields(hit, ex, note)
        touched.append(hit)
    return places, touched


def _score(place: CandidatePlace, poi: POI) -> int:
    """名称匹配强度：3=名称+分店都吻合，2=名称完全吻合，1=包含关系，0=不相关。"""
    pname, pbranch = split_branch(poi.name, None)
    n, pn = norm_name(place.name), norm_name(pname)
    if not n or not pn:
        return 0
    name_eq = n == pn
    name_in = n in norm_name(poi.name) or pn in n
    if place.branch:
        b = norm_name(place.branch)
        if b and (b in norm_name(poi.name) or (pbranch and norm_name(pbranch) == b)):
            return 3 if (name_eq or name_in) else 0
        return 0 if (pbranch and name_eq) else (1 if name_in else 0)
    if name_eq:
        return 2
    return 1 if name_in else 0


def match_place(place: CandidatePlace, hub: DataHub) -> CandidatePlace:
    """用 城市 + 名称 + 分店/地址线索 匹配地图 POI。"""
    if place.match_status == "user_selected":
        return place
    kw = place.name + (place.branch or "")
    try:
        cands = hub.search_poi(place.city, kw, place.category) or (hub.search_poi(place.city, place.name, place.category) if place.branch else [])
    except Exception as e:
        place.match_status, place.match_note = "unmatched", f"地图查询失败：{e}"
        return place
    scored = sorted(((s, c) for c in cands if (s := _score(place, c)) > 0), key=lambda x: -x[0])
    if place.address_hint and len(scored) > 1:
        hint = norm_name(place.address_hint)
        narrowed = [(s, c) for s, c in scored if hint and (hint in norm_name(c.address + c.district) or norm_name(c.address) in hint and c.address)]
        if narrowed:
            scored = narrowed
    if not scored:
        place.match_status, place.poi, place.poi_candidates = "unmatched", None, []
        place.match_note = "地图中没有找到对应地点，保留为未确认地点（无法参与排程，可手动补充）"
        return place
    top = scored[0][0]
    best = [c for s, c in scored if s == top]
    if len(best) == 1 and (top >= 2 or len(scored) == 1):
        place.match_status, place.poi, place.poi_candidates = "matched", best[0], []
        place.city = place.city or best[0].city
        place.match_note = "名称与分店均吻合" if top == 3 else "名称吻合且候选唯一"
        if place.branch is None and "(" in best[0].name:
            place.match_note += "；笔记未写分店，地图中只找到这一家"
    else:
        place.match_status, place.poi = "ambiguous", None
        place.poi_candidates = [c for _, c in scored][:6]
        place.match_note = ("笔记没有写明分店，地图中有多家同名店，请选择" if not place.branch
                            else "找到多个可能的地点，请选择")
    return place


def choose_poi(place: CandidatePlace, poi_id: str) -> CandidatePlace:
    poi = next((c for c in place.poi_candidates if c.poi_id == poi_id), None)
    if poi is None:
        raise ValueError("所选 POI 不在候选列表中")
    place.poi, place.match_status, place.match_note = poi, "user_selected", "用户选择的分店/地点"
    place.poi_candidates = []
    _, b = split_branch(poi.name, None)
    place.branch = place.branch or b
    place.city = place.city or poi.city
    return place


def dedupe_by_poi(places: list[CandidatePlace]) -> tuple[list[CandidatePlace], list[str]]:
    """匹配到同一 POI 的候选地点合并为一条，来源全部保留。返回 (合并后列表, 被合并掉的 place_id)。"""
    by_poi: dict[str, CandidatePlace] = {}
    out, removed = [], []
    for p in places:
        pid = p.poi.poi_id if p.poi else None
        if pid and pid in by_poi:
            keep = by_poi[pid]
            keys = {s.note_key for s in keep.sources}
            keep.sources += [s for s in p.sources if s.note_key not in keys]
            have = {d.name for d in keep.dishes}
            keep.dishes += [d for d in p.dishes if d.name not in have]
            for attr in ("price_hints", "time_hints", "duration_hints", "conditions", "uncertain"):
                cur = getattr(keep, attr)
                cur += [x for x in getattr(p, attr) if x not in cur]
            keep.not_recommended = keep.not_recommended or p.not_recommended
            if p.priority == "must" or (p.priority != "unset" and keep.priority == "unset"):
                keep.priority = p.priority
            removed.append(p.place_id)
            continue
        if pid:
            by_poi[pid] = p
        out.append(p)
    return out, removed


def integrate_note(store: Store, hub: DataHub, trip_id: str, note: NoteRecord, ext: NoteExtraction) -> list[CandidatePlace]:
    """合并 → 匹配 → 按 POI 去重 → 保存。返回该旅行当前的全部候选地点。"""
    places, touched = merge_extraction(store.get_places(trip_id), note, ext)
    for p in touched:
        if p.match_status in ("not_tried", "unmatched", "ambiguous"):
            match_place(p, hub)
    places, removed = dedupe_by_poi(places)
    for pid in removed:
        store.delete_place(pid)
    for p in places:
        store.save_place(trip_id, p)
    return places
