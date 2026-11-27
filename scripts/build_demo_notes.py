"""生成离线演示用的【自编合成笔记】（文字由项目组编写，图片用 PIL 渲染）。

这些不是真实的小红书笔记，仅用于在没有网络/模型密钥时演示和测试流水线。
运行：python scripts/build_demo_notes.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401  把项目根目录加入 sys.path

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demo_data" / "notes"
FONTS = ["/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]


def font(size: int) -> ImageFont.FreeTypeFont:
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    raise SystemExit("找不到中文字体，请在 FONTS 中添加本机字体路径")


def card(path: Path, title: str, lines: list[str], w: int = 900, bg=(255, 250, 240)) -> None:
    f_t, f_b = font(46), font(32)
    h = 150 + 62 * len(lines) + 60
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([30, 30, w - 30, h - 30], outline=(200, 120, 80), width=4)
    d.text((60, 55), title, font=f_t, fill=(160, 60, 30))
    y = 150
    for ln in lines:
        d.text((70, y), ln, font=f_b, fill=(40, 40, 40))
        y += 62
    im.save(path)


def scenery(path: Path) -> None:
    im = Image.new("RGB", (900, 600))
    px = im.load()
    for y in range(600):
        for x in range(900):
            px[x, y] = (40 + y // 6, 90 + y // 5, 170 - y // 8) if y < 380 else (90 + (x * 7 + y) % 25, 80, 60)
    im.filter(ImageFilter.GaussianBlur(3)).save(path)


def blurry(path: Path) -> None:
    f = font(20)
    im = Image.new("RGB", (420, 260), (235, 235, 235))
    d = ImageDraw.Draw(im)
    for i, t in enumerate(["某某小馆 招牌面 十八元", "某某寺 上午去人少", "某某酒店 离车站近"]):
        d.text((20, 30 + i * 70), t, font=f, fill=(120, 120, 120))
    im.filter(ImageFilter.GaussianBlur(4.2)).save(path)


NOTES = [
    dict(note_key="demo_datong_route", title="大同两日游路线｜周末从北京出发刚刚好",
         body=("Day1：上午直奔云冈石窟，门票120，要提前在公众号实名预约，建议留3小时。下午回城逛华严寺，晚上去鼓楼东街夜市。\n"
               "Day2：善化寺人少值得去；傍晚上大同古城墙看日落；九龙壁就在路边，20分钟够了。\n"
               "住宿和备选看图～"),
         images=[("card", "住宿与雨天备选", ["住宿建议：住古城里，步行可到华严寺", "雨天备选：大同市博物馆", "大同市博物馆 免费 需提前预约", "大同市博物馆 周一闭馆 室内2小时"]),
                 ("scenery",)]),
    dict(note_key="demo_datong_food", title="大同美食合集｜碳水天堂",
         body=("凤临阁：百花烧麦必点，人均90左右，饭点要取号排队。\n"
               "东方削面：削面便宜量大，早上就开门。\n更多店看图里的清单！"),
         images=[("card", "大同吃什么", ["龙聚祥(古城店)：糖醋里脊 48元", "龙聚祥(古城店)：黑豆腐 22元", "老街麻辣兔头：麻辣兔头 15元一个 很辣", "凯鸽酒楼：烤羊排 莜面", "招牌必点：羊杂 28元"])]),
    dict(note_key="demo_datong_food2", title="大同吃面记",
         body="东方削面(迎泽街店)离云冈石窟回城的路上不远，一碗面30元吃到撑。晚上又去了凤临阁，烧麦确实好吃。", images=[]),
    dict(note_key="demo_tianjin", title="天津周末吃逛｜半小时高铁就到",
         body=("五大道骑车逛两小时很舒服；瓷房子门票50，里面不大；意式风情区适合晚上去。\n"
               "天津之眼周一停运，周末最好提前买票。\n狗不理(山东路总店)人均110，个人觉得不值，不推荐。耳朵眼炸糕15元必买。"), images=[]),
    dict(note_key="demo_luoyang", title="洛阳也太好逛了吧", body="信息都在图里，自取～",
         images=[("card", "洛阳两日清单", ["龙门石窟 门票90 需实名预约 建议半天", "洛阳博物馆 免费 周一闭馆", "洛邑古城 晚上去看夜景", "白马寺 门票35", "真不同(老城店) 水席 人均90"])]),
    dict(note_key="demo_blurry", title="", body="", images=[("blurry",)]),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for n in NOTES:
        refs = []
        for i, spec in enumerate(n["images"], start=1):
            p = OUT / f"{n['note_key']}_{i}.png"
            if spec[0] == "card":
                card(p, spec[1], spec[2])
            elif spec[0] == "scenery":
                scenery(p)
            else:
                blurry(p)
            refs.append(p.name)
        (OUT / f"{n['note_key']}.json").write_text(json.dumps(
            {"note_key": n["note_key"], "title": n["title"], "body": n["body"], "images": refs,
             "disclaimer": "自编合成笔记，非真实小红书内容"}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("生成", len(NOTES), "篇演示笔记 ->", OUT)


if __name__ == "__main__":
    main()
