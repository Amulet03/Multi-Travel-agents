"""真实 PaddleOCR（预训练模型）测试：较慢，带 ocr 标记。运行：pytest -m ocr"""
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from tests.conftest import FAKE_OCR
from travel_agent.config import PROJECT_ROOT
from travel_agent.ingest import ocr

pytestmark = pytest.mark.ocr
NOTES = PROJECT_ROOT / "demo_data" / "notes"
FONT = next((f for f in ["/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
                         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"] if Path(f).exists()), None)


def squash(s):
    return "".join(ch for ch in s if ch.isalnum())


def test_demo_cards_match_the_text_used_by_offline_tests():
    """离线测试里的伪 OCR 文本必须与真实识别结果一致，否则离线结论不可信。"""
    for name, lines in FAKE_OCR.items():
        r = ocr.image_to_text(NOTES / name, use_cache=False)
        assert r.status == "ok" and r.engine.startswith("PaddleOCR/")
        assert [squash(l.text) for l in r.lines] == [squash(t) for t in lines], name
        assert all(len(l.box) == 4 and l.box[2] > l.box[0] for l in r.lines) and all(0 < l.score <= 1 for l in r.lines)


def test_no_text_and_blurry_images_are_not_success():
    scenery = ocr.image_to_text(NOTES / "demo_datong_route_2.png", use_cache=False)
    blurry = ocr.image_to_text(NOTES / "demo_blurry_1.png", use_cache=False)
    assert scenery.status == "no_text" and not scenery.usable and scenery.text == ""
    assert blurry.status in ("no_text", "low_quality") and blurry.status != "ok"
    broken = ocr.image_to_text(b"not an image")
    assert broken.status == "failed" and broken.error and not broken.usable


def test_results_are_per_image_cached_and_engine_is_reused():
    paths = [NOTES / "demo_datong_food_1.png", NOTES / "demo_luoyang_1.png"]
    first = ocr.images_to_text(paths)
    assert [r.image_index for r in first] == [1, 2] and "龙聚祥" in first[0].text and "龙门石窟" in first[1].text
    assert "龙门石窟" not in first[0].text                         # 每张图各自保存，不混在一起
    again = ocr.images_to_text(paths)
    assert all(r.from_cache for r in again) and [r.text for r in again] == [r.text for r in first]
    assert ocr.engine_init_count() == 1                            # 模型只初始化一次


@pytest.mark.skipif(FONT is None, reason="本机没有可用的中文字体")
def test_long_image_is_sliced_in_order_without_duplicates(tmp_path):
    f = ImageFont.truetype(FONT, 34)
    n = 70
    im = Image.new("RGB", (900, 80 + n * 64), "white")
    d = ImageDraw.Draw(im)
    for i in range(1, n + 1):
        d.text((50, 40 + (i - 1) * 64), f"第{i:02d}站 景点编号{i:02d}", font=f, fill="black")
    p = tmp_path / "long.png"
    im.save(p)
    r = ocr.image_to_text(p, use_cache=False)
    assert r.slices > 1 and r.status == "ok"
    nums = [int(squash(l.text)[1:3]) for l in r.lines if squash(l.text).startswith("第") and squash(l.text)[1:3].isdigit()]
    assert nums == sorted(nums)                                    # 切片后顺序保持自上而下
    assert len(nums) == len(set(nums)) and len(nums) >= n - 2      # 重叠区没有重复行，且基本没有漏行
    assert r.lines[-1].box[1] > r.height * 0.9                     # 文字框坐标已还原到原图


@pytest.mark.skipif(FONT is None, reason="本机没有可用的中文字体")
def test_small_and_upside_down_text(tmp_path):
    f = ImageFont.truetype(FONT, 15)
    im = Image.new("RGB", (300, 120), "white")
    ImageDraw.Draw(im).text((10, 40), "凤临阁 人均90元 需排队", font=f, fill="black")
    small = tmp_path / "small.png"
    im.save(small)
    r = ocr.image_to_text(small, use_cache=False)
    assert r.upscaled > 1 and "凤临阁" in r.text and "90" in r.text  # 小图先放大再识别
    up = tmp_path / "rot.png"
    Image.open(NOTES / "demo_luoyang_1.png").rotate(180).save(up)
    r2 = ocr.image_to_text(up, use_cache=False)
    assert "龙门石窟" in r2.text and "白马寺" in r2.text             # 文本行方向分类处理倒置图片
