"""真实图片上的 OCR 关键文字核对 + 真实笔记的“正文 vs 正文+OCR”信息可得性。

依赖 run_live_checks.py 先把真实样本下载到 eval/real_samples/（该目录不入库）。
    python eval/run_real_ocr_check.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SAMPLES = ROOT / "eval" / "real_samples"


def sq(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z一-鿿]", "", s).lower().replace("￥", "")


def main() -> None:
    gold = json.loads((ROOT / "eval" / "real_ocr_gold.json").read_text(encoding="utf-8"))
    f = SAMPLES / f"{gold['note']}.json"
    if not f.exists():
        raise SystemExit("没有真实样本：请先运行 python eval/run_live_checks.py（需要网络）")
    note = json.loads(f.read_text(encoding="utf-8"))
    img = next(i for i in note["images"] if i["index"] == gold["image_index"])
    ocr_text, body = sq(img["text"]), sq(note["title"] + note["body"])
    all_ocr = "".join(sq(i["text"]) for i in note["images"])
    out = {"labeler": gold["labeler"], "note_url": gold["note_url"], "image": gold["image_desc"], "matching": gold["matching"],
           "ocr_status": img["status"], "by_category": {}, "missed": {}}
    tot = hit = 0
    for cat, items in gold["items"].items():
        ok = [x for x in items if sq(x) in ocr_text]
        out["by_category"][cat] = f"{len(ok)}/{len(items)}"
        out["missed"][cat] = [x for x in items if x not in ok]
        tot, hit = tot + len(items), hit + len(ok)
    out["key_text_recall"] = f"{hit}/{tot}"
    names = gold["items"]["place_names"] + gold["items"]["prices"]
    out["info_availability"] = {"what": "这张图里的地点名与价格（共 %d 项）在笔记不同来源中能否逐字找到" % len(names),
                                "in_title_body_only": sum(sq(x) in body for x in names),
                                "in_title_body_plus_ocr": sum(sq(x) in body + all_ocr for x in names), "total": len(names),
                                "only_in_images": [x for x in names if sq(x) not in body and sq(x) in all_ocr]}
    (ROOT / "eval" / "results" / "real_ocr_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
