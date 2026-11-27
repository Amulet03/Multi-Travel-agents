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
        city = (ex.city or default_city or "").rstrip("市") or None
        hit = next((p for p in places if _same_place(p, name, branch, city, ex.category)), None)
        if hit is None:
            hit = CandidatePlace(name=name, category=ex.category, city=city, branch=branch)
            if not city and len(ext.cities) > 1:
                hit.city_candidates = list(ext.cities)
                hit.uncertain.append(f"笔记涉及多个城市（{'、'.join(ext.cities)}），该地点属于哪个城市待确认")
            places.append(hit)
        if any(s.note_key == note.note_key for s in hit.sources):
            continue  # 同一笔记重复导入
        _merge_fields(hit, ex, note)
        touched.append(hit)
    return places, touched


JUNK_WORDS = ("停车", "公交站", "地铁站", "洗手间", "卫生间", "出入口", "入口)", "(入口", "大堂", "落客区", "检票处", "售票处", "游客服务中心",
              "游客中心", "文创", "充电", "招商中心")
JUNK_TYPES = ("交通设施服务", "公共设施", "通行设施", "道路附属设施", "生活服务;共享设备", "汽车服务", "金融保险服务")
NEED_TYPE = {"restaurant": "餐饮", "hotel": "住宿"}


def plausible(place: CandidatePlace, poi: POI) -> bool:
    """地图返回的结果里混有停车场、公交站、充电宝网点等：按 POI 类型和名称过滤掉明显不是目标的。"""
    if place.category == "transport":
        return True
    if any(w in poi.name for w in JUNK_WORDS) and not any(w in place.name for w in JUNK_WORDS):
        return False
    if ";" not in poi.type:          # 固定演示数据等没有高德类型体系的来源
        return True
    if poi.type.startswith(JUNK_TYPES):
        return False
    need = NEED_TYPE.get(place.category)
    return need in poi.type if need else True


def _char_sim(a: str, b: str) -> float:
    """字符集合相似度：能对上“刘姥姥豆面老号 / 豆面老号刘姥姥”“善化寺 / 善化古寺”这类写法差异。"""
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def _score(place: CandidatePlace, poi: POI) -> float:
    """名称匹配强度：3=名称+分店吻合；2=名称完全一致；1.5=名称写法略有不同；1=包含关系；0=不相关。子地点（“A-B”）降权。"""
    pname, pbranch = split_branch(poi.name, None)
    child = "-" in pname or "·" in pname
    base = pname.split("-")[0].split("·")[0] if child else pname
    n, pn = norm_name(place.name), norm_name(base)
    if not n or not pn:
        return 0
    name_eq = n == pn
    name_in = n in norm_name(poi.name) or pn in n
    fuzzy = _char_sim(n, pn) >= 0.7
    penalty = 0.6 if child else 1.0
    if place.branch:
        b = norm_name(place.branch)
        core = b[:-1] if b.endswith("店") and len(b) > 2 else b
        if core and (core in norm_name(poi.name)):
            return 3 * penalty if (name_eq or name_in or fuzzy) else 0
        return 0 if (pbranch and (name_eq or fuzzy)) else (1 if name_in else 0)
    if name_eq:
        return 2 * penalty
    if fuzzy:
        return 1.5 * penalty
    return 1 * penalty if name_in else 0


def _search_cities(place: CandidatePlace) -> list[Optional[str]]:
    if place.city:
        return [place.city]
    return list(place.city_candidates)      # 城市未知：只在笔记涉及的城市里找，绝不做全国搜索


def match_place(place: CandidatePlace, hub: DataHub) -> CandidatePlace:
    """用 城市 + 名称 + 分店/地址线索 匹配地图 POI。"""
    if place.match_status == "user_selected":
        return place
    cities = _search_cities(place)
    if not cities:
        place.match_status, place.poi, place.poi_candidates = "unmatched", None, []
        place.match_note = "笔记没有写明这个地点在哪个城市，无法在地图上查找（可手动补充城市）"
        return place
    cands: list[POI] = []
    try:
        for c in cities:
            found = hub.search_poi(c, place.name + (place.branch or ""), place.category)
            if place.branch and not any(_score(place, x) > 0 and plausible(place, x) for x in found):
                found += hub.search_poi(c, place.name, place.category)
            cands += found
    except Exception as e:
        place.match_status, place.match_note = "unmatched", f"地图查询失败：{e}"
        return place
    seen: set[str] = set()
    cands = [c for c in cands if plausible(place, c) and not (c.poi_id in seen or seen.add(c.poi_id))]
    scored = sorted(((s, c) for c in cands if (s := _score(place, c)) > 0), key=lambda x: -x[0])
    if place.address_hint and len(scored) > 1:
        hint = norm_name(place.address_hint)
        narrowed = [(s, c) for s, c in scored if hint and (hint in norm_name(c.address + c.district) or (c.address and norm_name(c.address) in hint))]
        if narrowed:
            scored = narrowed
    if not scored:
        place.match_status, place.poi, place.poi_candidates = "unmatched", None, []
        place.match_note = "地图中没有找到对应地点，保留为未确认地点（无法参与排程，可手动补充）"
        return place
    top = scored[0][0]
    best = [c for s, c in scored if s == top]
    if len(best) == 1 and top >= 1.5:
        poi = best[0]
        place.match_status, place.poi, place.poi_candidates = "matched", poi, []
        place.match_note = "名称与分店均吻合" if top >= 3 else ("名称吻合且候选唯一" if top >= 2 else f"名称写法与地图略有不同（地图：{poi.name}），请留意是否同一处")
        if place.branch is None and "(" in poi.name:
            place.match_note += "；笔记未写分店，地图中只找到这一家"
    else:
        place.match_status, place.poi = "ambiguous", None
        place.poi_candidates = [c for _, c in scored][:6]
        place.match_note = ("笔记没有写明分店，地图中有多家同名店，请选择" if (not place.branch and top >= 2)
                            else "地图上有多个可能的地点，请选择")
    if place.poi is not None and place.poi.city:
        place.city = place.poi.city.rstrip("市")      # 以地图为准（如应县木塔在朔州而不是大同）
    return place


def choose_poi(place: CandidatePlace, poi_id: str) -> CandidatePlace:
    poi = next((c for c in place.poi_candidates if c.poi_id == poi_id), None)
    if poi is None:
        raise ValueError("所选 POI 不在候选列表中")
    place.poi, place.match_status, place.match_note = poi, "user_selected", "用户选择的分店/地点"
    place.poi_candidates = []
    _, b = split_branch(poi.name, None)
    place.branch = place.branch or b
    place.city = (poi.city or place.city or "").rstrip("市") or None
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


def rebuild_places(store: Store, hub: DataHub, user_id: str, trip_id: str) -> list[CandidatePlace]:
    """用已保存的提取结果重新合并与匹配（不重新获取、不重新调用模型）。保留用户已做的“必去/可选/不去”标记。"""
    old = store.get_places(trip_id)
    prio = {(norm_name(p.name), norm_name(p.branch or "")): p.priority for p in old if p.priority != "unset"}
    for p in old:
        store.delete_place(p.place_id)
    for note in store.trip_notes(user_id, trip_id):
        ext = store.get_extraction(user_id, note.note_key)
        if ext:
            integrate_note(store, hub, trip_id, note, ext["extraction"])
    out = store.get_places(trip_id)
    for p in out:
        k = (norm_name(p.name), norm_name(p.branch or ""))
        if k in prio:
            p.priority = prio[k]
            store.save_place(trip_id, p)
    return out
