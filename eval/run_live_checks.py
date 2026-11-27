"""真实联网检查（需要网络）：小红书公开笔记获取、真实图片 OCR、Open-Meteo 天气。

    python eval/run_live_checks.py

- 只做普通 HTTP GET，间隔请求；不登录、不绕过验证。
- 结果里只保存状态、长度、数量等统计，不保存笔记正文（正文与图片留在已被 .gitignore 忽略的 eval/real_samples/）。
- 这些数字反映“运行当时、这台机器的网络环境”，小红书的访问策略随时可能变化。
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRAVEL_DATA_DIR", str(ROOT / "eval" / "real_samples" / "data"))

from travel_agent.ingest import ocr  # noqa: E402
from travel_agent.ingest.fetcher import fetch_note  # noqa: E402
from travel_agent.ingest.links import extract_links  # noqa: E402
from travel_agent.providers.hub import OpenMeteoWeather  # noqa: E402

# 通过公开搜索引擎找到的 10 条公开笔记链接（不含分享参数）+ 2 条用于验证失败分类的无效链接
REAL = ["6a539bf2000000001101ea3b", "695181970000000022022b55", "6923f4b3000000001e02cee4", "6a536863000000002103d2e7",
        "6a23f734000000002003b093", "6a30213900000000110196cd", "69801bd700000000280217dc", "6a224de30000000022029731",
        "6a539ec70000000006035c5a", "697ac933000000001a023560"]
INVALID = ["https://www.xiaohongshu.com/explore/000000000000000000000000", "https://xhslink.com/a/abcdefg"]
OCR_NOTES = 3   # 只对前 3 篇下载图片并识别


def main() -> None:
    out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "note": "真实联网结果；与固定样本测试分开统计", "links": [], "ocr": [], "weather": {}}
    text = "\n".join(f"https://www.xiaohongshu.com/explore/{i}" for i in REAL) + "\n" + "\n".join(INVALID)
    for n, link in enumerate(extract_links(text)):
        t0 = time.time()
        rec = fetch_note(link, download_images=n < OCR_NOTES)
        row = {"url": link.canonical, "expected": "valid" if n < len(REAL) else "invalid", "status": rec.status, "reason": rec.reason,
               "title": rec.title, "body_chars": len(rec.body), "images_listed": len(rec.images),
               "images_downloaded": sum(i.status == "downloaded" for i in rec.images), "has_published_at": bool(rec.published_at),
               "elapsed_s": round(time.time() - t0, 2)}
        out["links"].append(row)
        print(row["status"], row["images_downloaded"], "/", row["images_listed"], row["title"][:20], row["reason"][:40])
        if n < OCR_NOTES and rec.status in ("success", "partial"):
            dump = ROOT / "eval" / "real_samples" / f"{rec.note_key}.json"
            results = []
            for im in rec.images:
                if im.status != "downloaded":
                    continue
                r = ocr.image_to_text(im.local_path, image_index=im.index)
                results.append(r)
                out["ocr"].append({"note": rec.note_key, "image": im.index, "status": r.status, "lines": len(r.lines), "chars": len(r.text),
                                   "mean_score": r.mean_score, "low_conf_lines": r.low_confidence_lines, "size": [r.width, r.height],
                                   "slices": r.slices, "upscaled": r.upscaled, "elapsed_s": r.elapsed_s, "from_cache": r.from_cache})
            dump.write_text(json.dumps({"title": rec.title, "body": rec.body, "images": [{"index": r.image_index, "path": r.source, "status": r.status,
                                        "text": r.text} for r in results]}, ensure_ascii=False, indent=1), encoding="utf-8")
        time.sleep(2)
    valid = [r for r in out["links"] if r["expected"] == "valid"]
    out["link_summary"] = {"valid_links": len(valid), "success": sum(r["status"] == "success" for r in valid),
                           "partial": sum(r["status"] == "partial" for r in valid),
                           "other": {r["url"][-24:]: r["status"] for r in valid if r["status"] not in ("success", "partial")},
                           "invalid_links_classified": {r["url"]: r["status"] for r in out["links"] if r["expected"] == "invalid"}}
    by = {}
    for r in out["ocr"]:
        by[r["status"]] = by.get(r["status"], 0) + 1
    fresh = [r["elapsed_s"] for r in out["ocr"] if not r["from_cache"]]
    out["ocr_summary"] = {"images": len(out["ocr"]), "by_status": by, "mean_elapsed_s_uncached": round(sum(fresh) / len(fresh), 2) if fresh else None}
    try:
        w = OpenMeteoWeather()
        near, far = (date.today() + timedelta(days=2)).isoformat(), (date.today() + timedelta(days=120)).isoformat()
        a, b = w.daily("大同", 40.09, 113.30, near), w.daily("大同", 40.09, 113.30, far)
        out["weather"] = {"near": {"date": near, "status": a.status, "source": a.source, "value": a.value},
                          "far": {"date": far, "status": b.status, "source": b.source, "note": b.note, "value": b.value}}
    except Exception as e:
        out["weather"] = {"error": f"{type(e).__name__}: {e}"}
    (ROOT / "eval" / "results" / "live_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("link_summary", "ocr_summary", "weather")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
