"""写入演示回放库：演示笔记的【人工编写】提取结果。

注意：这些 JSON 不是任何大模型的真实输出，而是项目组按提取规范手工编写、
用来在没有模型密钥时驱动后续流程（匹配、选城、排程）的固定样本。
配置真实模型后不会使用它们。运行：python scripts/build_demo_replay.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401  把项目根目录加入 sys.path

from travel_agent.llm.client import save_replay
from travel_agent.models import NoteExtraction

SRC = "人工编写的演示提取结果（非模型输出）"


def P(name, cat, ev, city=None, branch=None, dishes=(), price=None, time=None, dur=None, cond=(), sent="recommended", unc=()):
    return dict(name=name, category=cat, city=city, branch=branch, dishes=[dict(name=n, price_hint=p) for n, p in dishes],
                price_hint=price, time_hint=time, duration_hint=dur, conditions=list(cond), sentiment=sent, uncertain=list(unc),
                evidence=[dict(source=s, image_index=i, quote=q) for s, i, q in ev])


B, T = "body", "title"
JOINT = {
 "demo_datong_route": dict(cities=["大同"], pending=[], places=[
    P("云冈石窟", "attraction", [(B, None, "上午直奔云冈石窟，门票120")], price="门票120", time="Day1 上午", dur="建议留3小时", cond=["要提前在公众号实名预约"]),
    P("华严寺", "attraction", [(B, None, "下午回城逛华严寺")], time="Day1 下午"),
    P("鼓楼东街夜市", "attraction", [(B, None, "晚上去鼓楼东街夜市")], time="晚上"),
    P("善化寺", "attraction", [(B, None, "善化寺人少值得去")]),
    P("大同古城墙", "attraction", [(B, None, "傍晚上大同古城墙看日落")], time="傍晚"),
    P("九龙壁", "attraction", [(B, None, "九龙壁就在路边，20分钟够了")], dur="20分钟", sent="neutral"),
    P("大同市博物馆", "attraction", [("image", 1, "雨天备选：大同市博物馆"), ("image", 1, "大同市博物馆周一闭馆室内2小时")],
      price="免费", dur="2小时", cond=["需提前预约", "周一闭馆", "室内，雨天备选"])]),
 "demo_datong_food": dict(cities=["大同"], pending=["图片1中“招牌必点：羊杂 28元”没有写明是哪家店"], places=[
    P("凤临阁", "restaurant", [(B, None, "凤临阁：百花烧麦必点，人均90左右")], dishes=[("百花烧麦", None)], price="人均90左右", cond=["饭点要取号排队"]),
    P("东方削面", "restaurant", [(B, None, "东方削面：削面便宜量大")], dishes=[("削面", None)], cond=["早上就开门"]),
    P("龙聚祥", "restaurant", [("image", 1, "龙聚祥(古城店)：糖醋里脊48元")], branch="古城店", dishes=[("糖醋里脊", "48元"), ("黑豆腐", "22元")]),
    P("老街麻辣兔头", "restaurant", [("image", 1, "老街麻辣兔头：麻辣兔头15元一个很辣")], dishes=[("麻辣兔头", "15元一个")], cond=["很辣"]),
    P("凯鸽酒楼", "restaurant", [("image", 1, "凯鸽酒楼：烤羊排莜面")], dishes=[("烤羊排", None), ("莜面", None)],
      unc=["“招牌必点：羊杂 28元”紧随其后，但未写明是否属于本店"])]),
 "demo_datong_food2": dict(cities=["大同"], pending=[], places=[
    P("东方削面", "restaurant", [(B, None, "东方削面(迎泽街店)离云冈石窟回城的路上不远")], branch="迎泽街店", dishes=[("面", "30元")], price="一碗面30元"),
    P("凤临阁", "restaurant", [(B, None, "晚上又去了凤临阁，烧麦确实好吃")], dishes=[("烧麦", None)], time="晚上")]),
 "demo_tianjin": dict(cities=["天津"], pending=[], places=[
    P("五大道", "attraction", [(B, None, "五大道骑车逛两小时很舒服")], dur="两小时"),
    P("瓷房子", "attraction", [(B, None, "瓷房子门票50，里面不大")], price="门票50", sent="neutral"),
    P("意式风情区", "attraction", [(B, None, "意式风情区适合晚上去")], time="晚上"),
    P("天津之眼", "attraction", [(B, None, "天津之眼周一停运，周末最好提前买票")], cond=["周一停运", "周末最好提前买票"], sent="neutral"),
    P("狗不理", "restaurant", [(B, None, "狗不理(山东路总店)人均110，个人觉得不值，不推荐")], branch="山东路总店", price="人均110", sent="not_recommended"),
    P("耳朵眼炸糕", "restaurant", [(B, None, "耳朵眼炸糕15元必买")], dishes=[("炸糕", "15元")])]),
 "demo_luoyang": dict(cities=["洛阳"], pending=[], places=[
    P("龙门石窟", "attraction", [("image", 1, "龙门石窟门票90 需实名预约建议半天")], price="门票90", dur="建议半天", cond=["需实名预约"]),
    P("洛阳博物馆", "attraction", [("image", 1, "洛阳博物馆免费周一闭馆")], price="免费", cond=["周一闭馆"]),
    P("洛邑古城", "attraction", [("image", 1, "洛邑古城 晚上去看夜景")], time="晚上"),
    P("白马寺", "attraction", [("image", 1, "白马寺门票35")], price="门票35", sent="neutral"),
    P("真不同", "restaurant", [("image", 1, "真不同(老城店)水席人均90")], branch="老城店", dishes=[("水席", None)], price="人均90")]),
}
# “只读正文”对照：同一规范下，仅根据标题和正文能写出的内容
TEXT_ONLY = {
 "demo_datong_route": dict(cities=["大同"], pending=["正文提到“住宿和备选看图”，图片内容未提供"], places=JOINT["demo_datong_route"]["places"][:6]),
 "demo_datong_food": dict(cities=["大同"], pending=["正文提到“更多店看图里的清单”，图片内容未提供"], places=JOINT["demo_datong_food"]["places"][:2]),
 "demo_datong_food2": JOINT["demo_datong_food2"],
 "demo_tianjin": JOINT["demo_tianjin"],
 "demo_luoyang": dict(cities=["洛阳"], pending=["正文只说“信息都在图里”，图片内容未提供"], places=[]),
}


def main() -> None:
    n = 0
    for variant, table in (("joint", JOINT), ("text_only", TEXT_ONLY)):
        for key, data in table.items():
            ext = NoteExtraction.model_validate(data)  # 写入前同样做结构校验
            f = save_replay("extract_note", "", ext.model_dump_json(), SRC)
            f.rename(f.with_name(f"{key}.{variant}.json"))
            n += 1
    print("写入", n, "条演示回放")


if __name__ == "__main__":
    main()
