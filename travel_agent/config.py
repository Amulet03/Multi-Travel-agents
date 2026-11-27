"""集中配置：全部来自环境变量（.env），不在代码中写入任何密钥。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    # 大模型
    llm_provider: str  # openai_compat | anthropic | replay | none
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    llm_timeout_s: float
    llm_max_retries: int
    # 地图 / 天气
    map_provider: str  # amap | fixture
    amap_key: str
    weather_provider: str  # open_meteo | fixture
    # 小红书获取
    xhs_cookie: str  # 用户自行登录后手动提供；为空则只访问公开页面
    http_timeout_s: float
    # OCR
    ocr_det_model: str
    ocr_rec_model: str
    ocr_low_score: float
    # 调度
    nightly_hour: int

    @property
    def db_path(self) -> Path:
        return self.data_dir / "travel.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.db"

    @property
    def image_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def llm_is_real(self) -> bool:
        return self.llm_provider in ("openai_compat", "anthropic") and bool(self.llm_api_key)

    @property
    def map_is_real(self) -> bool:
        return self.map_provider == "amap" and bool(self.amap_key)

    def mode_report(self) -> dict[str, str]:
        """给界面和日志用：每个外部能力当前是真实调用还是演示数据。"""
        return {
            "大模型": f"真实调用（{self.llm_provider}:{self.llm_model}）" if self.llm_is_real
            else ("演示回放（固定样本的预存结果，非实时模型）" if self.llm_provider == "replay" else "未配置"),
            "地图/算路": "真实调用（高德 Web 服务）" if self.map_is_real else "演示数据（固定 POI，直线距离估算）",
            "天气": "真实调用（Open-Meteo）" if self.weather_provider == "open_meteo" else "演示数据（固定天气场景）",
            "小红书获取": "真实 HTTP 获取公开页面" + ("（携带用户提供的 Cookie）" if self.xhs_cookie else ""),
            "OCR": f"本地 PaddleOCR（{self.ocr_det_model} + {self.ocr_rec_model}）",
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    data_dir = Path(_env("TRAVEL_DATA_DIR") or (PROJECT_ROOT / "data")).expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)

    api_key = _env("LLM_API_KEY")
    provider = _env("LLM_PROVIDER").lower()
    if not provider:
        provider = "openai_compat" if api_key else "replay"
    if provider in ("openai_compat", "anthropic") and not api_key:
        provider = "none"  # 配了提供方却没有密钥：不伪装成可用

    amap_key = _env("AMAP_KEY")
    map_provider = _env("MAP_PROVIDER").lower() or ("amap" if amap_key else "fixture")
    if map_provider == "amap" and not amap_key:
        map_provider = "fixture"

    return Settings(
        data_dir=data_dir,
        llm_provider=provider,
        llm_api_key=api_key,
        llm_base_url=_env("LLM_BASE_URL"),
        llm_model=_env("LLM_MODEL"),
        llm_timeout_s=float(_env("LLM_TIMEOUT_S", "60")),
        llm_max_retries=int(_env("LLM_MAX_RETRIES", "2")),
        map_provider=map_provider,
        amap_key=amap_key,
        weather_provider=_env("WEATHER_PROVIDER").lower() or "open_meteo",
        xhs_cookie=_env("XHS_COOKIE"),
        http_timeout_s=float(_env("HTTP_TIMEOUT_S", "20")),
        ocr_det_model=_env("OCR_DET_MODEL", "PP-OCRv5_mobile_det"),
        ocr_rec_model=_env("OCR_REC_MODEL", "PP-OCRv5_server_rec"),
        ocr_low_score=float(_env("OCR_LOW_SCORE", "0.80")),
        nightly_hour=int(_env("NIGHTLY_CHECK_HOUR", "21")),
    )


def reset_settings_cache() -> None:
    get_settings.cache_clear()
