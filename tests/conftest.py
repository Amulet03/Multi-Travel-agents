"""测试公共夹具。默认全部离线：固定演示数据 + 演示回放 + 伪 OCR（真实 PaddleOCR 测试带 ocr 标记）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from travel_agent import config
from travel_agent.ingest import ocr as ocr_mod
from travel_agent.ingest.ocr import OcrLine, OcrResult
from travel_agent.llm import client as llm_client
from travel_agent.storage import db

D0, D1, D2, PRE = "2026-12-04", "2026-12-05", "2026-12-06", "2026-11-27"

# 演示图片的文字（与真实 PaddleOCR 在这些图片上的输出一致，见 tests/test_ocr_real.py）
FAKE_OCR = {
    "demo_datong_route_1.png": ["住宿与雨天备选", "住宿建议：住古城里，步行可到华严寺", "雨天备选：大同市博物馆", "大同市博物馆免费需提前预约", "大同市博物馆周一闭馆室内2小时"],
    "demo_datong_food_1.png": ["大同吃什么", "龙聚祥(古城店)：糖醋里脊48元", "龙聚祥(古城店)：黑豆腐22元", "老街麻辣兔头：麻辣兔头15元一个很辣", "凯鸽酒楼：烤羊排莜面", "招牌必点：羊杂 28元"],
    "demo_luoyang_1.png": ["洛阳两日清单", "龙门石窟门票90 需实名预约建议半天", "洛阳博物馆免费周一闭馆", "洛邑古城 晚上去看夜景", "白马寺门票35", "真不同(老城店)水席人均90"],
}


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAVEL_DATA_DIR", str(tmp_path / "data"))
    for k, v in {"WEATHER_PROVIDER": "fixture", "MAP_PROVIDER": "fixture", "LLM_PROVIDER": "replay", "LLM_API_KEY": "", "AMAP_KEY": "",
                 "XHS_COOKIE": ""}.items():
        monkeypatch.setenv(k, v)
    config.reset_settings_cache()
    db._store = None
    llm_client.set_llm(None)
    yield tmp_path
    config.reset_settings_cache()
    db._store = None
    llm_client.set_llm(None)


def fake_image_to_text(image, image_index=0, use_cache=True):
    name = Path(str(image)).name
    if name in FAKE_OCR:
        lines = [OcrLine(text=t, score=0.99, box=[60, 150 + 60 * i, 600, 190 + 60 * i]) for i, t in enumerate(FAKE_OCR[name])]
        return OcrResult(image_id=name, image_index=image_index, source=str(image), status="ok", lines=lines,
                         text="\n".join(FAKE_OCR[name]), mean_score=0.99, engine="fake")
    if not Path(str(image)).exists() or Path(str(image)).stat().st_size < 50:
        return OcrResult(image_id="", image_index=image_index, source=str(image), status="failed", error="无法读取图片", engine="fake")
    return OcrResult(image_id=name, image_index=image_index, source=str(image), status="no_text", engine="fake")


@pytest.fixture
def fake_ocr(monkeypatch):
    monkeypatch.setattr(ocr_mod, "image_to_text", fake_image_to_text)


@pytest.fixture
def svc(fake_ocr):
    from travel_agent.service import TripService
    return TripService()


def make_trip(svc, user="u1", **kw):
    from travel_agent.models import TripParams
    p = dict(origin="北京", start_date=D1, end_date=D2, people=2, arrive_time="10:06", return_time="18:30")
    p.update(kw)
    return svc.create_trip(user, TripParams(**p))


def resolve_ambiguous(svc, trip, pick=0):
    for p in svc.places(trip):
        if p.match_status == "ambiguous":
            svc.select_branch(p.place_id, p.poi_candidates[pick].poi_id)


@pytest.fixture
def planned(svc):
    """已导入演示笔记、设置要求并确认了大同两日游 v1 的旅行。"""
    trip = make_trip(svc)
    svc.import_demo(trip, with_priorities=True)
    resolve_ambiguous(svc, trip)
    svc.feedback(trip, "我不吃辣，总预算3000元，酒店每晚不超过400元", today=PRE)
    res = svc.plan_city(trip, "大同", today=PRE)
    assert res["pending"]["kind"] == "confirm_plan", res
    assert svc.confirm(trip)["outcome"]["status"] == "saved"
    return trip


class FakeLLM:
    """按顺序返回预设输出的假模型，用于测试结构校验与重试。"""
    is_real = True
    name = "fake"

    def __init__(self, outputs):
        self.outputs, self.calls, self.prompts = list(outputs), 0, []

    def complete(self, task, system, user, replay_id=""):
        self.calls += 1
        self.prompts.append(user)
        out = self.outputs[min(self.calls - 1, len(self.outputs) - 1)]
        if isinstance(out, Exception):
            raise out
        return (out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)), llm_client.Usage(tokens_in=10, tokens_out=5)
