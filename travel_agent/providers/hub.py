"""外部数据接入（可替换接口）：地图 POI / 算路、天气、场馆规则、酒店、城际交通。

每条返回的信息都带 来源、查询时间、适用日期、确认状态（见 models.Fact / FactStatus）：
- confirmed       真实接口返回、适用于所查日期
- unverified      有线索但未核实（如 POI 存在但不知道指定日期房价）
- estimated       程序估算（如按直线距离估计的路程时间）
- seasonal        季节参考，不是该日期的预报
- demo            固定演示数据
- historical_hint 笔记里的历史线索

实现状态说明：
- FixtureMaps / FixtureWeather：固定演示数据，测试与答辩演示使用。
- OpenMeteoWeather：真实接口（无需密钥），已联网验证。
- AMapMaps：按高德 Web 服务文档实现，本仓库提交时没有 Key，未做真实调用验证（仅有模拟响应的单元测试）。
"""
from __future__ import annotations

import json
import logging
import math
import time
from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Any, Optional

import httpx

from travel_agent.config import PROJECT_ROOT, get_settings
from travel_agent.models import Fact, HotelChoice, POI, Transit, now_iso
from travel_agent.storage.db import Store, get_store

log = logging.getLogger(__name__)
FIXTURE_FILE = PROJECT_ROOT / "demo_data" / "fixtures" / "cities.json"

WALK_KMH, TAXI_KMH = 4.5, 25.0
DETOUR = 1.35          # 直线距离 → 路程的经验系数，仅用于估算并明确标注
WALK_MAX_M = 1500      # 估算路程超过该值默认不步行


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lng2 - lng1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


@lru_cache(maxsize=1)
def load_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_FILE.read_text(encoding="utf-8"))


def _norm(s: str) -> str:
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


# --------------------------------------------------------------------------- 地图
class FixtureMaps:
    name = "fixture(演示数据)"
    is_real = False

    def cities(self) -> list[str]:
        return list(load_fixture()["cities"])

    def _rows(self, city: Optional[str]) -> list[tuple[str, dict]]:
        cs = load_fixture()["cities"]
        return [(c, p) for c, v in cs.items() if not city or c == city.rstrip("市") for p in v["pois"]]

    def search_poi(self, city: Optional[str], keyword: str, category: Optional[str] = None) -> list[POI]:
        kw = _norm(keyword)
        if not kw:
            return []
        out = []
        for c, p in self._rows(city):
            names = [_norm(p["name"])] + [_norm(a) for a in p.get("aliases", [])]
            base = _norm(p["name"].split("(")[0])
            hit = any(kw == n for n in names) or kw == base or any(kw in n or (len(n) >= 2 and n in kw) for n in names)
            if hit:
                out.append(POI(poi_id=p["poi_id"], name=p["name"], city=c, district=p.get("district", ""), address=p.get("address", ""),
                               lat=p["lat"], lng=p["lng"], type=p["category"], provider=self.name))
        return out

    def poi_detail(self, poi_id: str) -> Optional[dict]:
        for _, p in self._rows(None):
            if p["poi_id"] == poi_id:
                return p
        return None

    def route(self, a: tuple[float, float], b: tuple[float, float], mode: Optional[str] = None) -> Transit:
        return estimate_route(a, b, mode)


def estimate_route(a: tuple[float, float], b: tuple[float, float], mode: Optional[str] = None) -> Transit:
    """没有算路数据时的估算：明确标记为直线距离估算，distance_m 填的是直线距离。"""
    straight = haversine_m(a[0], a[1], b[0], b[1])
    if straight < 30:
        return Transit(minutes=0, distance_m=0, mode="none", basis="none")
    path = straight * DETOUR
    mode = mode or ("walk" if path <= WALK_MAX_M else "taxi")
    minutes = path / 1000 / WALK_KMH * 60 if mode == "walk" else path / 1000 / TAXI_KMH * 60 + 6
    return Transit(minutes=max(1, math.ceil(minutes)), distance_m=round(straight), mode=mode,  # type: ignore[arg-type]
                   basis="straight_line_estimate", source="按直线距离估算（非真实算路）")


class AMapMaps:
    """高德 Web 服务。坐标均为 GCJ-02。未经真实 Key 验证，见模块说明。"""
    name = "amap"
    is_real = True
    BASE = "https://restapi.amap.com"

    def __init__(self, key: str, transport: Optional[httpx.BaseTransport] = None):
        self.key = key
        self._c = httpx.Client(timeout=get_settings().http_timeout_s, transport=transport)

    MIN_INTERVAL_S = 0.34   # 个人开发者 Key 的并发上限约 3 次/秒：主动限速，避免被限流后退回估算

    def _get(self, path: str, **params: Any) -> dict:
        last = ""
        for attempt in range(3):
            wait = self.MIN_INTERVAL_S - (time.time() - getattr(self, "_last_call", 0.0))
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
            try:
                r = self._c.get(self.BASE + path, params={"key": self.key, **params})
                d = r.json()
                if d.get("status") == "1":
                    return d
                last = f"{d.get('info')}({d.get('infocode')})"
                if d.get("infocode") not in ("10020", "10021", "10022"):  # 仅限流类错误重试
                    break
            except (httpx.HTTPError, ValueError) as e:
                last = type(e).__name__
            time.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"高德接口失败：{last}")

    def search_poi(self, city: Optional[str], keyword: str, category: Optional[str] = None) -> list[POI]:
        d = self._get("/v3/place/text", keywords=keyword, city=city or "", citylimit="true" if city else "false", offset=10, page=1)
        out = []
        for p in d.get("pois", []):
            try:
                lng, lat = (float(x) for x in p["location"].split(","))
            except Exception:
                continue
            out.append(POI(poi_id=p["id"], name=p["name"], city=p.get("cityname") or city or "", district=p.get("adname") or "",
                           address=p["address"] if isinstance(p.get("address"), str) else "", lat=lat, lng=lng,
                           type=p.get("type") or "", provider=self.name))
        return out

    def poi_detail(self, poi_id: str) -> Optional[dict]:
        return None  # 高德基础 POI 不提供可靠的营业时间/票价/预约规则：保持未知

    def route(self, a: tuple[float, float], b: tuple[float, float], mode: Optional[str] = None) -> Transit:
        est = estimate_route(a, b, mode)
        if est.mode == "none":
            return est
        o, dst = f"{a[1]:.6f},{a[0]:.6f}", f"{b[1]:.6f},{b[0]:.6f}"
        try:
            if est.mode == "walk":
                p = self._get("/v3/direction/walking", origin=o, destination=dst)["route"]["paths"][0]
            else:
                p = self._get("/v3/direction/driving", origin=o, destination=dst)["route"]["paths"][0]
            return Transit(minutes=math.ceil(int(p["duration"]) / 60) + (5 if est.mode == "taxi" else 0), distance_m=int(p["distance"]),
                           mode=est.mode, basis="routed", source="高德算路")
        except Exception as e:
            log.warning("算路失败，退回直线估算：%s", e)
            return est


# --------------------------------------------------------------------------- 天气
WMO = {0: "晴", 1: "晴间多云", 2: "多云", 3: "阴", 45: "雾", 48: "雾凇", 51: "小毛毛雨", 53: "毛毛雨", 55: "毛毛雨", 61: "小雨", 63: "中雨",
       65: "大雨", 66: "冻雨", 67: "冻雨", 71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒", 80: "阵雨", 81: "阵雨", 82: "强阵雨", 85: "阵雪",
       86: "阵雪", 95: "雷阵雨", 96: "雷阵雨伴冰雹", 99: "雷阵雨伴冰雹"}
PARTS = {"morning": (8, 12), "afternoon": (12, 18), "evening": (18, 22)}
WET_PROB = 60


class FixtureWeather:
    name = "fixture(演示天气)"
    is_real = False

    def __init__(self, store: Store):
        self.store = store

    def daily(self, city: str, lat: float, lng: float, day: str) -> Fact:
        sc = load_fixture()["weather_scenarios"]
        ov = self.store.get_fact(f"weather_override:{city}:{day}")
        name = ov.value if ov and ov.value in sc else "default"
        v = dict(sc[name], scenario=name, wet_parts=sc[name].get("wet_parts", []))
        return Fact(key=f"weather:{city}:{day}", value=v, source="固定演示天气场景（非真实预报）", applies_to=day, status="demo", ttl_hours=0)


class OpenMeteoWeather:
    name = "open-meteo"
    is_real = True
    FORECAST_DAYS = 15

    def __init__(self, transport: Optional[httpx.BaseTransport] = None):
        self._c = httpx.Client(timeout=get_settings().http_timeout_s, transport=transport)

    def _json(self, url: str, params: dict) -> dict:
        last: Exception | None = None
        for attempt in range(3):
            try:
                r = self._c.get(url, params=params)
                r.raise_for_status()
                return r.json()
            except (httpx.HTTPError, ValueError) as e:
                last = e
                time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"天气接口失败：{type(last).__name__}")

    def daily(self, city: str, lat: float, lng: float, day: str, today: Optional[date] = None) -> Fact:
        d, today = date.fromisoformat(day), today or date.today()
        key = f"weather:{city}:{day}"
        ahead = (d - today).days
        if 0 <= ahead <= self.FORECAST_DAYS:
            j = self._json("https://api.open-meteo.com/v1/forecast", {
                "latitude": lat, "longitude": lng, "timezone": "auto", "start_date": day, "end_date": day,
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "hourly": "precipitation_probability"})
            dd, hh = j["daily"], j.get("hourly", {})
            probs = hh.get("precipitation_probability") or []
            wet = [p for p, (a, b) in PARTS.items() if len(probs) >= b and max((x or 0) for x in probs[a:b]) >= WET_PROB]
            v = {"condition": WMO.get(dd["weather_code"][0], f"天气代码{dd['weather_code'][0]}"), "temp_min": dd["temperature_2m_min"][0],
                 "temp_max": dd["temperature_2m_max"][0], "precip_prob": dd["precipitation_probability_max"][0], "wet_parts": wet}
            return Fact(key=key, value=v, source="Open-Meteo 预报", applies_to=day, status="confirmed", ttl_hours=6)
        # 远期：不冒充预报。用去年同期前后一周的实况作为季节参考。
        try:
            ref = d.replace(year=d.year - 1)
        except ValueError:
            ref = d.replace(year=d.year - 1, day=28)
        while ref >= today - timedelta(days=7):
            ref = ref.replace(year=ref.year - 1)
        j = self._json("https://archive-api.open-meteo.com/v1/archive", {
            "latitude": lat, "longitude": lng, "timezone": "auto", "start_date": (ref - timedelta(days=3)).isoformat(),
            "end_date": (ref + timedelta(days=3)).isoformat(), "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum"})
        dd = j["daily"]
        tmax = [x for x in dd["temperature_2m_max"] if x is not None]
        tmin = [x for x in dd["temperature_2m_min"] if x is not None]
        rain_days = sum(1 for x in dd["precipitation_sum"] if (x or 0) >= 1)
        v = {"condition": f"季节参考：往年同期一周内 {rain_days}/7 天有降水", "temp_min": round(sum(tmin) / len(tmin), 1) if tmin else None,
             "temp_max": round(sum(tmax) / len(tmax), 1) if tmax else None, "precip_prob": None, "wet_parts": []}
        return Fact(key=key, value=v, source=f"Open-Meteo 历史实况（{ref.year} 年同期）", applies_to=day, status="seasonal", ttl_hours=72,
                    note="超出预报范围：这是季节参考，不是该日期的天气预报")


# --------------------------------------------------------------------------- 汇总入口
class DataHub:
    """业务代码只通过它访问外部数据；统一做缓存、调用计量和错误包装。"""

    def __init__(self, store: Optional[Store] = None, maps: Any = None, weather: Any = None, trace_id: str = ""):
        s = get_settings()
        self.store = store or get_store()
        self.maps = maps or (AMapMaps(s.amap_key) if s.map_is_real else FixtureMaps())
        self.weather_p = weather or (OpenMeteoWeather() if s.weather_provider == "open_meteo" else FixtureWeather(self.store))
        self.trace_id = trace_id
        self._fx = FixtureMaps()
        self._route_cache: dict[tuple, Transit] = {}

    def _timed(self, name: str, fn, *a, **kw):
        t0 = time.time()
        try:
            out = fn(*a, **kw)
            self.store.log_call(self.trace_id, "tool", name, True, time.time() - t0)
            return out
        except Exception as e:
            self.store.log_call(self.trace_id, "tool", name, False, time.time() - t0, detail=f"{type(e).__name__}: {e}")
            raise

    # 城市基础信息
    def known_cities(self) -> list[str]:
        return self._fx.cities()

    def city_timezone(self, city: str) -> str:
        c = load_fixture()["cities"].get(city)
        return c["timezone"] if c else "Asia/Shanghai"  # 首版只覆盖中国大陆城市

    def city_center(self, city: str) -> Optional[tuple[float, float]]:
        c = load_fixture()["cities"].get(city)
        if c:
            return tuple(c["center"])  # type: ignore[return-value]
        if self.maps.is_real:
            hits = self.search_poi(city, city + "人民政府")
            if hits:
                return (hits[0].lat, hits[0].lng)
        return None

    # POI
    def search_poi(self, city: Optional[str], keyword: str, category: Optional[str] = None) -> list[POI]:
        return self._timed("map.search_poi", self.maps.search_poi, city, keyword, category)

    def place_info(self, poi: Optional[POI]) -> dict[str, Any]:
        """场馆规则：营业时间、票价、预约、室内外、建议时长。查不到的字段为 None（未知），不补默认值。"""
        blank = {"indoor": None, "duration_min": None, "ticket": None, "open": None, "close": None, "closed_weekdays": [],
                 "booking": None, "avg_meal_cost": None, "spicy": None, "status": "unverified", "source": ""}
        if poi is None:
            return blank
        d = self._fx.poi_detail(poi.poi_id) if not self.maps.is_real else self.maps.poi_detail(poi.poi_id)
        if not d:
            # 地图 POI 不提供营业时间、票价、预约规则：这些保持未知。只按 POI 类型推断是否室内，并标明是推断。
            t = poi.type or ""
            indoor = True if any(k in t for k in ("餐饮", "博物馆", "美术馆", "展览馆", "科技馆", "图书馆", "购物", "住宿")) else (
                False if any(k in t for k in ("公园", "广场", "旅游景点", "风景名胜相关")) else None)
            if indoor is None:
                return blank
            return {**blank, "indoor": indoor, "source": f"室内/室外按地图类型（{t.split(';')[-1]}）推断，未经核实"}
        return {**blank, **{k: d.get(k) for k in blank if k in d}, "status": "demo", "source": "固定演示数据（未经官方核验）"}

    def route(self, a: tuple[float, float], b: tuple[float, float], mode: Optional[str] = None) -> Transit:
        if (a[0], a[1]) > (b[0], b[1]):      # 往返按同一段路处理，真实算路的请求量减半
            a, b = b, a
        k = (round(a[0], 5), round(a[1], 5), round(b[0], 5), round(b[1], 5), mode)
        if k in self._route_cache:
            return self._route_cache[k]
        if not self.maps.is_real:           # 直线估算是本地计算，不算工具调用
            tr = self.maps.route(a, b, mode)
        else:                               # 真实算路：结果落库缓存 7 天，避免重复请求
            key = "route:" + ",".join(str(x) for x in k)
            f = self.store.get_fact(key)
            if f and f.is_fresh():
                tr = Transit.model_validate(f.value)
            else:
                tr = self._timed("map.route", self.maps.route, a, b, mode)
                if tr.basis == "routed":
                    self.store.put_fact(Fact(key=key, value=tr.model_dump(), source="高德算路", status="confirmed", ttl_hours=168))
        self._route_cache[k] = tr
        return tr

    # 天气
    def weather(self, city: str, day: str, refresh: bool = False) -> Fact:
        key = f"weather:{city}:{day}"
        ov = self.store.get_fact(f"weather_override:{city}:{day}")
        sc = load_fixture()["weather_scenarios"]
        if ov and ov.value in sc:   # 模拟注入的天气事件（答辩演示/测试用），在任何模式下都明确标注
            v = dict(sc[ov.value], scenario=ov.value, wet_parts=sc[ov.value].get("wet_parts", []))
            f = Fact(key=key, value=v, source="模拟注入的天气事件（非真实预报）", applies_to=day, status="demo", ttl_hours=0)
            self.store.put_fact(f)
            return f
        cached = self.store.get_fact(key)
        if cached and not refresh and cached.ttl_hours != 0 and cached.is_fresh():
            return cached
        center = self.city_center(city)
        if center is None:
            return Fact(key=key, value=None, source="", applies_to=day, status="unverified", note="不知道该城市的坐标，无法查询天气")
        try:
            f = self._timed("weather.daily", self.weather_p.daily, city, center[0], center[1], day)
        except Exception as e:
            return Fact(key=key, value=None, source=self.weather_p.name, applies_to=day, status="unverified", note=f"天气查询失败：{e}")
        self.store.put_fact(f)
        return f

    # 酒店：POI ≠ 指定日期房价
    def hotels(self, city: str) -> list[HotelChoice]:
        out = []
        if not self.maps.is_real:
            for p in load_fixture()["cities"].get(city, {}).get("pois", []):
                if p["category"] == "hotel":
                    note = {"self_service_verified": "演示数据：有自助洗衣机和烘干机", "service_only": "仅有付费洗衣服务，不等于自助洗烘",
                            "unknown": "洗烘条件未知", "none": "无洗衣设施"}[p.get("laundry") or "unknown"]
                    out.append(HotelChoice(place_id=p["poi_id"], name=p["name"], lat=p["lat"], lng=p["lng"], nightly_price=p.get("nightly_price"),
                                           price_status="demo", laundry=p.get("laundry") or "unknown", laundry_note=note,
                                           source="固定演示数据（虚构酒店与演示价，非真实房价）"))
            return out
        center = self.city_center(city)
        for poi in [x for x in self.search_poi(city, "酒店", "hotel") if "住宿" in x.type][:3]:
            out.append(HotelChoice(place_id=poi.poi_id, name=poi.name, lat=poi.lat, lng=poi.lng, nightly_price=None, price_status="unverified",
                                   laundry="unknown", laundry_note="洗烘条件未知", source="高德 POI（只有位置，没有指定日期的房价）"))
        return out

    def indoor_alternatives(self, city: str, exclude_poi_ids: set[str]) -> list[tuple[POI, dict[str, Any]]]:
        """降雨等情况下由系统补充的室内备选（不是用户的收藏，会明确标注）。"""
        out = []
        if not self.maps.is_real:
            for p in load_fixture()["cities"].get(city, {}).get("pois", []):
                if p["category"] == "attraction" and p.get("indoor") is True and p["poi_id"] not in exclude_poi_ids:
                    poi = POI(poi_id=p["poi_id"], name=p["name"], city=city, address=p.get("address", ""), lat=p["lat"], lng=p["lng"],
                              type="attraction", provider=self._fx.name)
                    out.append((poi, self.place_info(poi)))
            return out
        for kw in ("博物馆", "美术馆"):
            for poi in self.search_poi(city, kw)[:2]:
                if poi.poi_id not in exclude_poi_ids:
                    info = self.place_info(poi)
                    info.update(indoor=True, source="按场馆类型推断为室内；营业时间与预约规则未知")
                    out.append((poi, info))
        return out

    # 城际交通
    def intercity(self, origin: str, city: str) -> Fact:
        key = f"intercity:{origin}->{city}"
        row = load_fixture()["cities"].get(city, {}).get("intercity", {}).get(origin.rstrip("市"))
        if row:
            return Fact(key=key, value=row, source="固定演示数据（非实时班次与票价）", status="demo")
        return Fact(key=key, value=None, source="", status="unverified", note="没有该出发地到此城市的交通数据，往返耗时与费用未知")

    def station(self, city: str) -> Optional[POI]:
        for p in load_fixture()["cities"].get(city, {}).get("pois", []):
            if p["category"] == "transport" and self.maps.is_real:   # 真实模式：用地图上的真实坐标
                try:
                    hit = next((x for x in self.search_poi(city, p["name"]) if "火车站" in x.type or x.name == p["name"]), None)
                    if hit:
                        return hit
                except Exception:
                    pass
            if p["category"] == "transport":
                return POI(poi_id=p["poi_id"], name=p["name"], city=city, lat=p["lat"], lng=p["lng"], type="transport", provider="fixture(演示数据)")
        return None
