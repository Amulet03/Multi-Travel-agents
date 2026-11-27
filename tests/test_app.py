"""界面冒烟测试：用 Streamlit 自带的 AppTest 无浏览器驱动 app.py，走完 导入→选城→确认→修改→模拟 21:00。"""
from datetime import date

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import D1, D2
from travel_agent.models import TripParams


def click(at, label_part):
    b = next(b for b in at.button if label_part in b.label)
    b.click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def texts(at):
    out = []
    for kind in ("markdown", "info", "success", "warning", "error", "caption", "subheader"):
        out += [str(e.value) for e in getattr(at, kind)]
    return "\n".join(out)


@pytest.fixture
def at(fake_ocr):
    import streamlit as st
    st.cache_resource.clear()
    from travel_agent.config import PROJECT_ROOT
    a = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    a.run()
    assert not a.exception, [e.value for e in a.exception]
    return a


def test_app_full_flow_without_browser(at):
    assert "先在左侧新建一个旅行" in texts(at)
    click(at, "新建旅行")
    assert {"大模型", "地图/算路", "天气", "OCR"} <= {k for k in ["大模型", "地图/算路", "天气", "OCR"] if k in texts(at)}
    assert "演示回放" in texts(at) and "演示数据" in texts(at)                  # 演示模式在界面上有明确标注
    click(at, "载入演示笔记")
    t = texts(at)
    assert "提取到 7 个地点" in t and "没有可用文字" in t and "已导入 6 篇" in t
    assert "需要你选择具体分店" in t and "东方削面" in t and "✔️ 正文：“凤临阁：百花烧麦必点，人均90左右”" in t

    # 用同一个数据目录的服务对象填写条件（等价于在表单里填写）
    from travel_agent.service import TripService
    svc = TripService()
    trip = svc.store.list_trips(user_id="demo_user")[-1]["trip_id"]
    svc.set_params(trip, TripParams(origin="北京", start_date=D1, end_date=D2, people=2, arrive_time="10:06", return_time="18:30"))
    at.run()
    from travel_agent.demo import DEMO_PRIORITIES
    for p in svc.places(trip):                                                  # 在界面上逐个标记 必去/可选/不去
        if p.name in DEMO_PRIORITIES:
            at.radio(key=f"pr_{p.place_id}").set_value(DEMO_PRIORITIES[p.name])
            at.run()
    assert {p.name: p.priority for p in svc.places(trip)}["云冈石窟"] == "must"
    click(at, "确定这家")                                                       # 选择分店
    assert "需要你选择具体分店" not in texts(at)

    req = next(x for x in at.text_input if x.label == "新的要求")
    req.set_value("我不吃辣，总预算3000元，酒店每晚不超过400元")
    click(at, "提交要求")
    t = texts(at)
    assert "饮食禁忌" in t and "总预算" in t and "保存为长期偏好" in t
    click(at, "仅本次")

    click(at, "比较候选城市")
    t = texts(at)
    assert "正在等你选择目的地" in t and "### 大同　✅ 推荐" in t and "### 天津" in t and "### 洛阳" in t
    assert [m.value for m in at.metric if m.label == "必去能安排"] == ["2/2", "2/2", "2/2"]
    click(at, "去大同")
    assert "行程草案（尚未生效）" in texts(at)
    click(at, "确认这份行程")
    t = texts(at)
    assert "正式行程 v1" in t and "没有发现时间、预算、预约、返程等硬性冲突" in t and "云冈石窟" in t
    assert "<svg" in t and "方位示意图，非道路导航" in t and "直线" in t and "衣物与行李" in t
    assert "需预约" in t and "系统不代订" in t and "未知不等于没问题" in "".join(e.label for e in at.expander)

    at.sidebar.date_input[0].set_value(date.fromisoformat(D1))                           # 把“今天”设为旅行第一天
    at.run()
    fb = next(x for x in at.text_input if "明天下午换室内" in x.label)
    fb.set_value("明天下午换室内")
    click(at, "提交修改")
    t = texts(at)
    assert "修订草案" in t and "华严寺" in t and "大同美术馆" in t and "我不吃辣" in t and "改了什么、为什么" in t
    click(at, "确认这份行程")
    assert "正式行程 v2" in texts(at) and "历史版本（共 2 个）" in "".join(e.label for e in at.expander)

    sel = next(x for x in at.selectbox if "模拟事件" in x.label)
    sel.set_value("rain_morning")
    click(at, "模拟 21:00 检查")
    t = texts(at)
    assert "结果：" in t and ("需要调整" in t or "无需修改" in t) and "模拟注入的天气事件（非真实预报）" in str([d.value for d in at.dataframe])
    assert svc.store.scheduled_events(trip)[0]["trigger"] == "simulated"
