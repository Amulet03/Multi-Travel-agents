"""用坐标绘制独立的方位示意图（SVG）。不是地图导航：
- 有真实算路结果的路段画实线，并标注路程与耗时；
- 只有直线距离估算的路段画虚线，并明确写“直线”。
"""
from __future__ import annotations

import math
from html import escape
from typing import Optional

from travel_agent.models import DayPlan, HotelChoice

W, H, PAD = 720, 440, 70
COLORS = {"visit": "#2563eb", "meal": "#ea580c", "arrive": "#6b7280", "depart": "#6b7280", "hotel": "#059669"}
MODE_CN = {"walk": "步行", "taxi": "打车", "transit": "公交", "none": ""}


def render_day_svg(day: DayPlan, hotel: Optional[HotelChoice] = None) -> str:
    pts = [it for it in day.items if it.lat is not None and it.lng is not None]
    if not pts:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} 80"><text x="20" y="45" font-size="15">这一天没有带坐标的安排</text></svg>'
    lats, lngs = [p.lat for p in pts], [p.lng for p in pts]
    if hotel:
        lats.append(hotel.lat); lngs.append(hotel.lng)
    lat0 = sum(lats) / len(lats)
    kx = math.cos(math.radians(lat0))
    xs, ys = [l * kx for l in lngs], lats
    span = max(max(xs) - min(xs), max(ys) - min(ys), 0.004)
    scale = min((W - 2 * PAD) / span, (H - 2 * PAD) / span)
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

    def xy(lat: float, lng: float) -> tuple[float, float]:
        return W / 2 + (lng * kx - cx) * scale, H / 2 - (lat - cy) * scale

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="-apple-system,PingFang SC,Microsoft YaHei,sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#f8fafc" stroke="#e2e8f0"/>',
         '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
         '<path d="M0,0 L10,5 L0,10 z" fill="#64748b"/></marker></defs>']
    any_est = False
    for a, b in zip(pts, pts[1:]):
        tr = b.transit_from_prev
        (x1, y1), (x2, y2) = xy(a.lat, a.lng), xy(b.lat, b.lng)
        if abs(x1 - x2) + abs(y1 - y2) < 2:
            continue
        routed = tr.basis == "routed"
        any_est = any_est or not routed
        dash = "" if routed else ' stroke-dasharray="6 5"'
        o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#64748b" stroke-width="1.6"{dash} marker-end="url(#ar)"/>')
        if tr.distance_m:
            km = tr.distance_m / 1000
            label = (f"{MODE_CN[tr.mode]} {km:.1f}km · {tr.minutes}分" if routed else f"直线 {km:.1f}km · {MODE_CN[tr.mode]}约{tr.minutes}分(估)")
            o.append(f'<text x="{(x1 + x2) / 2:.1f}" y="{(y1 + y2) / 2 - 5:.1f}" font-size="10.5" fill="#475569" text-anchor="middle" '
                     f'paint-order="stroke" stroke="#f8fafc" stroke-width="3">{escape(label)}</text>')
    seen: dict[tuple[int, int], int] = {}
    n = 0
    for it in pts:
        x, y = xy(it.lat, it.lng)
        key = (round(x / 14), round(y / 14))
        k = seen.get(key, 0)
        seen[key] = k + 1
        if it.kind in ("visit", "meal"):
            n += 1
            tag = str(n)
        else:
            tag = {"arrive": "到", "depart": "返", "hotel": "住"}[it.kind]
        c = COLORS[it.kind]
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{c}" stroke="#fff" stroke-width="2"/>')
        o.append(f'<text x="{x:.1f}" y="{y + 4:.1f}" font-size="11" fill="#fff" text-anchor="middle" font-weight="600">{tag}</text>')
        name = it.name.replace("回酒店：", "").replace("返程：", "")
        anchor, dx = ("start", 15) if x < W - 190 else ("end", -15)
        o.append(f'<text x="{x + dx:.1f}" y="{y + 4 + 14 * k:.1f}" font-size="12" fill="#0f172a" text-anchor="{anchor}" paint-order="stroke" '
                 f'stroke="#f8fafc" stroke-width="3">{escape(name[:14])} {it.start}</text>')
    o.append(f'<g transform="translate({W - 38},34)"><path d="M0,-18 L7,6 L0,1 L-7,6 z" fill="#0f172a"/><text y="20" font-size="11" text-anchor="middle">北</text></g>')
    km_px = scale / 111.0
    bar_km = next((b for b in (0.5, 1, 2, 5, 10, 20, 50) if b * km_px >= 50), 50)
    o.append(f'<g transform="translate(24,{H - 26})"><line x1="0" y1="0" x2="{bar_km * km_px:.1f}" y2="0" stroke="#0f172a" stroke-width="2"/>'
             f'<text x="0" y="-6" font-size="10.5">{bar_km} km（直线比例）</text></g>')
    note = "方位示意图，非道路导航。" + ("虚线＝按直线距离估算（没有算路数据）；" if any_est else "") + "实线＝真实算路结果。"
    o.append(f'<text x="{W - 16}" y="{H - 12}" font-size="10.5" fill="#64748b" text-anchor="end">{escape(note)}</text>')
    o.append("</svg>")
    return "".join(o)
