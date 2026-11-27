"""图片转文字：基于现成的 PaddleOCR 预训练模型（不训练）。

对外接口：
    image_to_text(image, image_index=0) -> OcrResult
    images_to_text([...]) -> list[OcrResult]   # 每张图分别保留结果

设计要点（对应需求 4-B）：
- 模型进程内单例复用；相同图片按内容哈希缓存。
- 超长图按重叠切片，保持自上而下的顺序，并对重叠区的重复行去重。
- 过小图片先放大；方向由文本行方向分类模型处理。
- 无文字 / 低质量 / 失败 是显式状态，不会被当作“提取成功”。
- 识别分数只表示模型对字符的把握，不是事实正确率；低分行单独标记供人工对照。
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional, Union

from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from travel_agent.config import get_settings

log = logging.getLogger(__name__)

# 检测模型单边上限为 4000px（官方文档 text_det_params.max_side_limit）；
# 留出余量，超过 SLICE_TRIGGER 的长图切片处理。
SLICE_HEIGHT = 1600
SLICE_OVERLAP = 200
SLICE_TRIGGER_RATIO = 2.6  # 高/宽 超过该比例且高度超过 SLICE_HEIGHT*1.5 时切片
MIN_SIDE = 640  # 短边小于该值时放大，改善小字识别
MAX_UPSCALE = 3.0
SMALL_TEXT_PX = 18  # 文字行高中位数低于该值视为“过小文字”，放大 2 倍重识别一次
MAX_SIDE_AFTER_UPSCALE = 3600

ImageInput = Union[str, os.PathLike, bytes, Image.Image]


class OcrLine(BaseModel):
    text: str
    score: float
    box: list[int] = Field(description="[x_min, y_min, x_max, y_max]，原图坐标")
    low_confidence: bool = False


class OcrResult(BaseModel):
    image_id: str = Field(description="图片内容 sha256 前 16 位")
    image_index: int = 0
    source: str = ""
    status: str = Field(description="ok | no_text | low_quality | failed")
    lines: list[OcrLine] = Field(default_factory=list)
    text: str = ""
    mean_score: Optional[float] = None
    low_confidence_lines: int = 0
    width: int = 0
    height: int = 0
    slices: int = 1
    upscaled: float = 1.0
    elapsed_s: float = 0.0
    from_cache: bool = False
    error: str = ""
    engine: str = ""

    @property
    def usable(self) -> bool:
        """只有 ok / low_quality 才有文字可用；low_quality 需要提示人工对照。"""
        return self.status in ("ok", "low_quality") and bool(self.text.strip())


_engine = None
_engine_lock = threading.Lock()
_engine_init_count = 0


def get_engine():
    """延迟加载并复用 PaddleOCR 预训练模型（整个进程只初始化一次）。"""
    global _engine, _engine_init_count
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
                from paddleocr import PaddleOCR  # 延迟导入：加载较慢

                s = get_settings()
                t0 = time.time()
                _engine = PaddleOCR(
                    text_detection_model_name=s.ocr_det_model,
                    text_recognition_model_name=s.ocr_rec_model,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=True,  # 处理倒置/竖排文本行
                )
                _engine_init_count += 1
                log.info("PaddleOCR 初始化完成，用时 %.1fs", time.time() - t0)
    return _engine


def engine_init_count() -> int:
    return _engine_init_count


def _load_image(image: ImageInput) -> tuple[Image.Image, bytes, str]:
    if isinstance(image, Image.Image):
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        raw, source = buf.getvalue(), "<PIL>"
    elif isinstance(image, (bytes, bytearray)):
        raw, source = bytes(image), "<bytes>"
    else:
        p = Path(image)
        raw, source = p.read_bytes(), str(p)
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img)  # 按 EXIF 纠正拍照方向
    return img.convert("RGB"), raw, source


def _cache_file(image_id: str) -> Path:
    s = get_settings()
    d = s.data_dir / "ocr_cache"
    d.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(f"{s.ocr_det_model}|{s.ocr_rec_model}|v4".encode()).hexdigest()[:8]
    return d / f"{image_id}_{tag}.json"


def _slice_boxes(width: int, height: int) -> list[tuple[int, int]]:
    """返回 [(y0, y1), ...]；普通图片只有一片。"""
    if height <= SLICE_HEIGHT * 1.5 or height / max(width, 1) <= SLICE_TRIGGER_RATIO:
        return [(0, height)]
    out, y = [], 0
    while y < height:
        y1 = min(y + SLICE_HEIGHT, height)
        out.append((y, y1))
        if y1 >= height:
            break
        y = y1 - SLICE_OVERLAP
    return out


def _run_engine(img: Image.Image) -> list[OcrLine]:
    import numpy as np

    arr = np.asarray(img)[:, :, ::-1].copy()  # RGB -> BGR
    results = get_engine().predict(arr)
    lines: list[OcrLine] = []
    for res in results:
        data = res.json.get("res", res.json) if hasattr(res, "json") else res
        texts = data.get("rec_texts") or []
        scores = data.get("rec_scores") or []
        boxes = data.get("rec_boxes")
        boxes = boxes.tolist() if hasattr(boxes, "tolist") else (boxes or [])
        for i, t in enumerate(texts):
            t = (t or "").strip()
            if not t:
                continue
            box = [int(v) for v in boxes[i]] if i < len(boxes) else [0, 0, 0, 0]
            lines.append(OcrLine(text=t, score=float(scores[i]) if i < len(scores) else 0.0, box=box))
    return lines


def _overlap_y(a: list[int], b: list[int]) -> float:
    """纵向重合度：交集 / 较矮的那个框（被切片边缘截断的半行也能对上）。"""
    inter = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    short = min(a[3] - a[1], b[3] - b[1])
    return inter / short if short > 0 else 0.0


def _dedupe_overlap(lines: list[OcrLine]) -> list[OcrLine]:
    """切片重叠区内，同一行可能被识别两次：位置重合且文字相同/互为包含/高度相似时保留分数高、更完整的。"""
    from difflib import SequenceMatcher

    kept: list[OcrLine] = []
    for ln in lines:
        dup = None
        for k in kept:
            same_place = _overlap_y(ln.box, k.box) > 0.6 and abs(ln.box[0] - k.box[0]) < 40
            same_text = (ln.text == k.text or ln.text in k.text or k.text in ln.text
                         or SequenceMatcher(None, ln.text, k.text).ratio() > 0.8)
            if same_place and same_text:
                dup = k
                break
        if dup is None:
            kept.append(ln)
        elif (len(ln.text), ln.score) > (len(dup.text), dup.score):
            kept[kept.index(dup)] = ln
    return kept


def _reading_order(lines: list[OcrLine]) -> list[OcrLine]:
    """按行聚类后自上而下、行内自左向右排序。复杂排版下这只是近似顺序，文字框位置一并保留。"""
    if not lines:
        return lines
    lines = sorted(lines, key=lambda l: (l.box[1], l.box[0]))
    rows: list[list[OcrLine]] = []
    for ln in lines:
        h = max(ln.box[3] - ln.box[1], 1)
        cy = (ln.box[1] + ln.box[3]) / 2
        if rows:
            last = rows[-1]
            lcy = sum((x.box[1] + x.box[3]) / 2 for x in last) / len(last)
            lh = max(max(x.box[3] - x.box[1] for x in last), 1)
            if abs(cy - lcy) < 0.5 * min(h, lh):
                last.append(ln)
                continue
        rows.append([ln])
    return [ln for row in rows for ln in sorted(row, key=lambda l: l.box[0])]


def image_to_text(image: ImageInput, image_index: int = 0, use_cache: bool = True) -> OcrResult:
    """识别一张图片中的文字。任何异常都会返回 status=failed 的结果而不是抛出。"""
    s = get_settings()
    engine_name = f"PaddleOCR/{s.ocr_det_model}+{s.ocr_rec_model}"
    t0 = time.time()
    try:
        img, raw, source = _load_image(image)
    except Exception as e:  # 图片损坏/不存在
        return OcrResult(image_id="", image_index=image_index, source=str(image)[:200] if not isinstance(image, (bytes, bytearray, Image.Image)) else "",
                         status="failed", error=f"无法读取图片：{type(e).__name__}: {e}", engine=engine_name)

    image_id = hashlib.sha256(raw).hexdigest()[:16]
    cache = _cache_file(image_id)
    if use_cache and cache.exists():
        try:
            cached = OcrResult.model_validate_json(cache.read_text(encoding="utf-8"))
            return cached.model_copy(update={"image_index": image_index, "source": source, "from_cache": True, "elapsed_s": 0.0})
        except Exception:
            cache.unlink(missing_ok=True)

    width, height = img.size
    scale = 1.0
    if min(width, height) < MIN_SIDE:
        scale = min(MAX_UPSCALE, MIN_SIDE / max(min(width, height), 1))
        img = img.resize((round(width * scale), round(height * scale)), Image.LANCZOS)

    def _recognize(im: Image.Image, sc: float) -> tuple[list[OcrLine], int]:
        out: list[OcrLine] = []
        boxes = _slice_boxes(*im.size)
        for (y0, y1) in boxes:
            part = im.crop((0, y0, im.size[0], y1)) if len(boxes) > 1 else im
            for ln in _run_engine(part):
                b = ln.box
                # 被切口截断的半行丢弃：重叠区比行高大，完整的那一行会出现在相邻切片里
                if len(boxes) > 1 and ((y0 > 0 and b[1] <= 3) or (y1 < im.size[1] and b[3] >= (y1 - y0) - 3)):
                    continue
                ln.box = [round(b[0] / sc), round((b[1] + y0) / sc), round(b[2] / sc), round((b[3] + y0) / sc)]
                out.append(ln)
        if len(boxes) > 1:
            out = _dedupe_overlap(out)
        return _reading_order(out), len(boxes)

    def _mean(ls: list[OcrLine]) -> float:
        return sum(l.score for l in ls) / len(ls) if ls else 0.0

    try:
        all_lines, n_slices = _recognize(img, scale)
        # 过小文字：行高中位数很小时放大重识别，择优保留（只多做一次，避免堆叠流程）
        if len(all_lines) >= 5:
            heights = sorted((l.box[3] - l.box[1]) * scale for l in all_lines)
            if heights[len(heights) // 2] < SMALL_TEXT_PX and _mean(all_lines) < 0.80 and max(img.size) * 2 <= MAX_SIDE_AFTER_UPSCALE:
                big = img.resize((img.size[0] * 2, img.size[1] * 2), Image.LANCZOS)
                lines2, n2 = _recognize(big, scale * 2)
                if _mean(lines2) > _mean(all_lines) and len(lines2) >= 0.8 * len(all_lines):
                    all_lines, n_slices, scale = lines2, n2, scale * 2
    except Exception as e:
        log.exception("OCR 失败")
        return OcrResult(image_id=image_id, image_index=image_index, source=source, status="failed", width=width, height=height,
                         error=f"{type(e).__name__}: {e}", elapsed_s=time.time() - t0, engine=engine_name)

    for ln in all_lines:
        ln.low_confidence = ln.score < s.ocr_low_score
    n_low = sum(ln.low_confidence for ln in all_lines)
    n_chars = sum(len(ln.text) for ln in all_lines)
    n_good_chars = sum(len(ln.text) for ln in all_lines if not ln.low_confidence)
    if not all_lines or n_chars < 2 or (n_good_chars == 0 and n_chars < 6):
        status = "no_text"  # 没有文字，或只有零星低分噪声（如风景照里的误检）
    elif n_low / len(all_lines) > 0.5:
        status = "low_quality"  # 多数行低分：模糊/过小，需人工对照
    else:
        status = "ok"
    result = OcrResult(
        image_id=image_id, image_index=image_index, source=source, status=status, lines=all_lines,
        text="\n".join(ln.text for ln in all_lines),
        mean_score=round(sum(ln.score for ln in all_lines) / len(all_lines), 4) if all_lines else None,
        low_confidence_lines=n_low, width=width, height=height, slices=n_slices, upscaled=round(scale, 2),
        elapsed_s=round(time.time() - t0, 2), engine=engine_name,
    )
    if use_cache:
        cache.write_text(result.model_dump_json(), encoding="utf-8")
    return result


def images_to_text(images: list[ImageInput], use_cache: bool = True) -> list[OcrResult]:
    """多张图片分别识别，按输入顺序返回，image_index 从 1 开始。"""
    return [image_to_text(im, image_index=i, use_cache=use_cache) for i, im in enumerate(images, start=1)]


def format_for_llm(results: list[OcrResult]) -> str:
    """按图片编号整理 OCR 文本；不可用的图片写明状态，避免模型把它当成“没有信息”。"""
    parts = []
    for r in results:
        head = f"[图片{r.image_index}]"
        if r.usable:
            flag = "（识别质量低，仅供参考）" if r.status == "low_quality" else ""
            body = "\n".join(f"{ln.text}{' ⟨低置信⟩' if ln.low_confidence else ''}" for ln in r.lines)
            parts.append(f"{head}{flag}\n{body}")
        else:
            reason = {"no_text": "未识别到文字", "failed": "识别失败"}.get(r.status, r.status)
            parts.append(f"{head}（{reason}，无可用文字）")
    return "\n\n".join(parts)


if __name__ == "__main__":  # python -m travel_agent.ingest.ocr a.png b.jpg
    import sys

    logging.basicConfig(level=logging.INFO)
    for r in images_to_text(sys.argv[1:]):
        print(json.dumps(r.model_dump(exclude={"lines"}), ensure_ascii=False))
        for ln in r.lines:
            print(f"   {ln.score:.3f} {ln.box} {ln.text}")
