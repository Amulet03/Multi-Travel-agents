"""衣物建议：结合天气、活动、复穿意愿和【已核实的】洗烘条件。

- “有洗衣服务”不等于有自助洗衣机/烘干机：只有 laundry == self_service_verified 才会据此减少携带量。
- 旅行开始后不能重新打包：只基于已带衣物给出叠穿、复穿、清洗或当地补购的建议。
- 天气是季节参考（非预报）时会明确说明。
"""
from __future__ import annotations

from typing import Optional

from travel_agent.memory.requirements import effective
from travel_agent.models import Itinerary, Requirement


def _layers(tmin: Optional[float], tmax: Optional[float]) -> list[str]:
    if tmin is None or tmax is None:
        return ["气温未知：按出发前的天气预报准备"]
    if tmin <= -5:
        return ["羽绒服或厚棉服", "保暖内衣+毛衣", "帽子、手套、围巾"]
    if tmin <= 5:
        return ["厚外套（羽绒或呢大衣）", "毛衣/抓绒内搭"]
    if tmin <= 12:
        return ["风衣或夹克", "长袖内搭，可叠穿"]
    if tmax >= 28:
        return ["短袖、透气长裤/短裤", "遮阳帽、防晒"]
    return ["长袖或薄外套，早晚加一件"]


def advise(itin: Itinerary, reqs: list[Requirement], today: Optional[str] = None, packed: Optional[list[str]] = None) -> Itinerary:
    started = today is not None and today >= itin.start_date
    n_days = len(itin.days)
    notes: list[str] = []
    wet_any, cold_any, seasonal = False, False, False
    for dp in itin.days:
        w = dp.weather or {}
        tips = _layers(w.get("temp_min"), w.get("temp_max"))
        if w.get("status") == "seasonal":
            seasonal = True
        if w.get("wet_parts") or (w.get("precip_prob") or 0) >= 50:
            wet_any = True
            tips.append("带伞或轻便雨衣，鞋子防滑防水")
        if (w.get("temp_min") if w.get("temp_min") is not None else 99) <= 0:
            cold_any = True
        outdoor_min = sum((int(it.end[:2]) * 60 + int(it.end[3:])) - (int(it.start[:2]) * 60 + int(it.start[3:]))
                          for it in dp.items if it.kind == "visit" and it.indoor is False)
        walk_m = sum(it.transit_from_prev.distance_m for it in dp.items if it.transit_from_prev.mode == "walk")
        if outdoor_min >= 180:
            tips.append(f"当天户外约 {outdoor_min // 60} 小时：" + ("注意防风保暖，可带暖贴" if cold_any else "注意补水防晒"))
        if walk_m >= 2500 or outdoor_min >= 180:
            tips.append("穿走路舒服的鞋")
        dp.clothing = tips

    rw = effective(reqs, "rewear_ok")
    rewear = bool(rw and rw.params.get("ok"))
    laundry = itin.hotel.laundry if itin.hotel else "unknown"
    nights = max(0, n_days - 1)
    packing: list[str] = []
    if started:
        notes.append("旅行已开始：以下只基于你已带的衣物调整，不再建议多带。")
        if packed:
            packing.append("已带衣物：" + "、".join(packed))
        else:
            notes.append("还没有登记已带衣物；登记后可以给出更具体的搭配建议。")
        if wet_any:
            packing.append("没带雨具的话，可在当地便利店买一次性雨衣/雨伞")
        if cold_any:
            packing.append("觉得冷：把已带的上衣叠穿；仍不够可就近补购帽子/手套/暖贴")
        if laundry == "self_service_verified":
            packing.append("酒店有已核实的自助洗烘：弄湿或弄脏的衣物可当晚清洗")
        elif laundry == "service_only":
            packing.append("酒店只有付费洗衣服务（非自助，出件时间需问前台），急用衣物不要指望当晚洗好")
    else:
        tops = n_days
        why = f"上衣/内搭按 {n_days} 天准备 {n_days} 件"
        if laundry == "self_service_verified" and nights >= 2 and rewear:
            tops = max(2, (n_days + 1) // 2)
            why = f"酒店有已核实的自助洗烘、你也愿意复穿，且住 {nights} 晚来得及洗：上衣/内搭带 {tops} 件即可"
        elif rewear and n_days >= 2:
            tops = max(1, n_days - 1)
            why = f"你愿意复穿：上衣/内搭带 {tops} 件"
            if laundry != "self_service_verified":
                why += "（洗烘条件未核实，不按可清洗来减量）"
        elif laundry == "service_only":
            why += "（酒店只有付费洗衣服务，不等于自助洗烘，不据此减量）"
        elif laundry == "unknown":
            why += "（酒店洗烘条件未知，不据此减量）"
        elif nights < 2 and laundry == "self_service_verified":
            why += f"（虽有自助洗烘，但只住 {nights} 晚，洗了也来不及干，不减量）"
        packing.append(why)
        packing.append("外套 1 件（可全程复穿）" + ("，另备帽子手套围巾" if cold_any else ""))
        packing.append(f"袜子和贴身衣物各 {n_days} 套")
        if wet_any:
            packing.append("雨具；多带一双袜子")
        packing.append("走路舒服的鞋 1 双")
    if seasonal:
        notes.append("出行日期超出预报范围：以上依据往年同期的季节参考，出发前请再看一次预报。")
    if any((dp.weather or {}).get("status") == "demo" for dp in itin.days):
        notes.append("当前天气为演示数据，非真实预报。")
    itin.packing, itin.clothing_notes = packing, notes
    return itin
