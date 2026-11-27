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
    # 以当天活动点的中位位置为中心，做“方向不变、距离对数压缩”的投影：
    # 远处的车站/郊外景点不会把市区的点挤成一团。因此图上距离不成比例，实际距离以连线标注为准。
    core = [p for p in pts if p.kind in ("visit", "meal")] or pts
    lat0 = sorted(p.lat for p in core)[len(core) // 2]
    lng0 = sorted(p.lng for p in core)[len(core) // 2]
    kx = math.cos(math.radians(lat0))

    def local(lat: float, lng: float) -> tuple[float, float]:
        return (lng - lng0) * kx * 111000.0, (lat - lat0) * 111000.0      # 米

    dists = sorted(math.hypot(*local(p.lat, p.lng)) for p in pts)
    r0 = max(400.0, dists[len(dists) // 4])      # 以较近的那批点定尺度，远点才会被压缩
    compressed = dists[-1] > 3.5 * r0

    def warp(lat: float, lng: float) -> tuple[float, float]:
        x, y = local(lat, lng)
        r = math.hypot(x, y)
        if r < 1 or not compressed:
            return x, y
        k = r0 * math.log1p(r / r0) / r
        return x * k, y * k

    wp = [warp(p.lat, p.lng) for p in pts]
    rmax = max(max(abs(x), abs(y)) for x, y in wp) or 1.0
    scale = min((W / 2 - PAD - 40) / rmax, (H / 2 - PAD + 10) / rmax)

    def xy(lat: float, lng: float) -> tuple[float, float]:
        x, y = warp(lat, lng)
        return W / 2 + x * scale, H / 2 - y * scale

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="-apple-system,PingFang SC,Microsoft YaHei,sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#f8fafc" stroke="#e2e8f0"/>',
         '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
         '<path d="M0,0 L10,5 L0,10 z" fill="#64748b"/></marker></defs>']
    any_est = False
    leg_labels: list[tuple[float, float, str]] = []
    for a, b in zip(pts, pts[1:]):
        tr = b.transit_from_prev
        (x1, y1), (x2, y2) = xy(a.lat, a.lng), xy(b.lat, b.lng)
        if abs(x1 - x2) + abs(y1 - y2) < 2:
            continue
        routed = tr.basis == "routed"
        any_est = any_est or not routed
        dash = "" if routed else ' stroke-dasharray="6 5"'
        o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#64748b" stroke-width="1.6"{dash} marker-end="url(#ar)"/>')
        if tr.distance_m and math.hypot(x2 - x1, y2 - y1) > 70:
            km = tr.distance_m / 1000
            leg_labels.append(((x1 + x2) / 2, (y1 + y2) / 2 - 5,
                               f"{MODE_CN[tr.mode]} {km:.1f}km · {tr.minutes}分" if routed else f"直线 {km:.1f}km · {MODE_CN[tr.mode]}约{tr.minutes}分(估)"))
    boxes: list[tuple[float, float, float, float]] = []

    def free(x0: float, y0: float, x1: float, y1: float) -> bool:
        return x0 >= 4 and x1 <= W - 4 and y0 >= 4 and y1 <= H - 22 and not any(x0 < b[2] and x1 > b[0] and y0 < b[3] and y1 > b[1] for b in boxes)

    n = 0
    nodes = []
    for it in pts:
        x, y = xy(it.lat, it.lng)
        if it.kind in ("visit", "meal"):
            n += 1
            tag = str(n)
        else:
            tag = {"arrive": "到", "depart": "返", "hotel": "住"}[it.kind]
        k = sum(1 for _, px, py, _ in nodes if abs(px - x) < 16 and abs(py - y) < 16)
        if k:                      # 几乎重合的点（同一条街上的店）横向错开，避免互相遮住
            x += 20 * ((k + 1) // 2) * (1 if k % 2 else -1)
        nodes.append((it, x, y, tag))
        boxes.append((x - 12, y - 12, x + 12, y + 12))
    for it, x, y, tag in nodes:
        name = it.name.replace("回酒店：", "").replace("返程：", "").replace(" 出发", "")
        label = f"{tag}. {name[:12]} {it.start}" if tag.isdigit() else f"{name[:12]} {it.start}"
        w = 7.0 * sum(2 if ord(ch) > 255 else 1 for ch in label) + 4
        placed = None
        for dx, dy, anchor in [(16, 4, "start"), (-16, 4, "end"), (0, -17, "middle"), (0, 26, "middle"), (16, -12, "start"), (-16, -12, "end"),
                               (16, 20, "start"), (-16, 20, "end"), (0, -32, "middle"), (0, 41, "middle")]:
            x0 = x + dx - (w if anchor == "end" else w / 2 if anchor == "middle" else 0)
            if free(x0, y + dy - 12, x0 + w, y + dy + 3):
                placed = (x + dx, y + dy, anchor, (x0, y + dy - 12, x0 + w, y + dy + 3))
                break
        c = COLORS[it.kind]
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{c}" stroke="#fff" stroke-width="2"/>')
        o.append(f'<text x="{x:.1f}" y="{y + 4:.1f}" font-size="11" fill="#fff" text-anchor="middle" font-weight="600">{tag}</text>')
        if placed:
            boxes.append(placed[3])
            o.append(f'<text x="{placed[0]:.1f}" y="{placed[1]:.1f}" font-size="12" fill="#0f172a" text-anchor="{placed[2]}" paint-order="stroke" '
                     f'stroke="#f8fafc" stroke-width="3">{escape(label)}</text>')
    for lx, ly, text in leg_labels:      # 路段标注放在最后：与地点标签冲突时省略（左侧时间表里有同样的信息）
        w = 6.2 * sum(2 if ord(ch) > 255 else 1 for ch in text)
        if free(lx - w / 2, ly - 11, lx + w / 2, ly + 3):
            boxes.append((lx - w / 2, ly - 11, lx + w / 2, ly + 3))
            o.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="10.5" fill="#475569" text-anchor="middle" paint-order="stroke" '
                     f'stroke="#f8fafc" stroke-width="3">{escape(text)}</text>')
    o.append(f'<g transform="translate({W - 38},34)"><path d="M0,-18 L7,6 L0,1 L-7,6 z" fill="#0f172a"/><text y="20" font-size="11" text-anchor="middle">北</text></g>')
    note = ("方位示意图，非道路导航；方向准确" + ("，远处的点做了距离压缩（不成比例）" if compressed else "") + "。"
            + ("虚线＝按直线距离估算（没有算路数据）；" if any_est else "") + "实线＝真实算路结果。")
    o.append(f'<text x="14" y="{H - 8}" font-size="10.5" fill="#64748b">{escape(note)}</text>')
    o.append("</svg>")
    return "".join(o)
