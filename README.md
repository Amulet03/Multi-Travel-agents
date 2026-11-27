# 收藏变行程：面向小红书收藏与动态调整的个性化旅游 Agent

第 12 组课程项目（陈禹良、全欣怡、贺锦玮、谢逸鸣）。

把用户提供的**小红书城市/美食笔记链接**变成有依据的候选地点 → 结合日期、预算和要求**推荐城市** → 用户选定后生成
**可执行、经程序校验的分日行程** → 旅行中根据一句话反馈或每晚 21:00 的复核**局部调整**，并保留没有被撤销的要求。

```
笔记链接/分享文案 ─► 获取正文与图片 ─► PaddleOCR ─► 大模型联合提取(Pydantic) ─► 证据核对 ─► 地图匹配/消歧/去重
        ─► 候选城市评估(粗排) ─► 〔用户选城〕─► Python 排程 ─► 独立校验 ⇄ 有限修订 ─► 〔用户确认〕─► 正式行程 vN
        ─► 反馈 / 21:00 复核 ─► 更新要求或事实 ─► 定位受影响安排 ─► 局部重排 ─► 全局复检 ─► 差异与原因 ─► 〔用户确认〕─► vN+1
```

大模型负责理解与解释；时间、路程、费用、约束检查全部由 Python 完成。工作流是真实的 LangGraph `StateGraph`，
用 SQLite 检查点保存进度，选城和确认用 `interrupt` / `resume`。

## 1. 安装

需要 Python 3.11 或 3.12（PaddlePaddle 3.3.1 的要求）。macOS / Linux，CPU 即可。

```bash
git clone https://github.com/Amulet03/Multi-Travel-agents.git && cd Multi-Travel-agents
python3.11 -m venv .venv && source .venv/bin/activate      # 或 uv venv --python 3.11 .venv
pip install -r requirements.txt                              # 版本已锁定
cp .env.example .env                                         # 按需填写，见下
```

首次识别图片时 PaddleOCR 会自动下载预训练模型（约 100 MB，存放在 `~/.paddlex/`），不需要训练。

## 2. 配置（`.env`）

| 能力 | 变量 | 不配置时 |
|---|---|---|
| 大模型（提取、反馈解析、说明润色） | `LLM_PROVIDER` `LLM_API_KEY` `LLM_BASE_URL` `LLM_MODEL` | **演示回放**：只有自带的演示笔记能提取；反馈解析走规则；界面上标黄提示 |
| 地图 POI 与算路 | `AMAP_KEY`（高德 Web 服务） | **固定演示数据**（大同/天津/洛阳共 40 个 POI）；路程按直线距离估算并明确标注 |
| 天气 | `WEATHER_PROVIDER=open_meteo`（默认，无需密钥） | 设为 `fixture` 则用固定天气场景 |
| 小红书登录内容 | `XHS_COOKIE`（可选，自己浏览器里的 Cookie） | 只读取公开页面；需要登录的笔记会提示“需要登录” |

界面左侧始终显示每项能力当前是“真实调用”还是“演示数据”。没有凭证时不会伪装成真实调用。

## 3. 启动

```bash
streamlit run app.py                              # 界面：http://localhost:8501
python -m travel_agent.scheduler.nightly          # 可选：独立的 21:00 复核调度进程（旅行期间保持运行）
python scripts/demo_e2e.py                        # 不开界面，在命令行走完整条流程（离线可复现）
```

界面六步：① 导入笔记 → ② 确认地点（必去/可选/不去、选分店）→ ③ 出行条件与要求 → ④ 选城市 → ⑤ 行程（时间表、方位图、
酒店、预约提醒、衣物）→ ⑥ 修改与复核。完整演示步骤见 [`docs/demo_script.md`](docs/demo_script.md)。

## 4. 测试与评测

```bash
pytest                      # 70 个测试（含 5 个真实 PaddleOCR 测试，约 25 秒）
pytest -m "not ocr"         # 只跑离线部分（约 6 秒）
python eval/run_offline_eval.py      # 固定样本评测：约束违反数、修改后约束保留、局部 vs 全量重排
python eval/run_live_checks.py       # 真实联网：小红书链接获取、真实图片 OCR、Open-Meteo（需要网络）
python eval/run_real_ocr_check.py    # 真实图片 OCR 关键文字核对（依赖上一条下载的样本）
python eval/run_llm_eval.py          # 需要 LLM_API_KEY：提取准确性、与“直接让大模型生成行程”对照（尚未运行）
```

实际结果与样本说明见 [`eval/README.md`](eval/README.md)。摘要（2026-11-27 运行）：

| 项目 | 结果 | 样本与性质 |
|---|---|---|
| 小红书公开笔记链接获取 | 10/10 成功；2 条无效链接均正确归为“失效” | **真实联网**，未登录；10 条大同攻略链接 |
| 笔记图片下载 | 28/28 | 真实联网，3 篇笔记 |
| OCR 状态分布 | 28 张：18 可用 / 4 低质量 / 6 无文字 | 真实图片；本机 CPU 平均 1.5 秒/张，最慢 15 秒 |
| OCR 关键文字 | 38/40 | 1 张小字密集的真实行程图，人工逐项核对（标注人见文件） |
| 只读正文 vs 正文+OCR | 这张图涉及的 21 个地点/价格：7 → 21 | 同上（信息可得性，不是模型准确率） |
| 行程硬冲突数 | 本系统 0，无约束基线 101（8 个场景） | **固定演示数据**；场景也用于调试，不是留出集 |
| 多轮修改 | 10 轮：意外丢失要求 0，预约与返程保留 10/10；局部改动 1.67 项 vs 全量重排 8.33 项 | 固定演示数据，规则解析 |
| 大模型提取（DeepSeek）：只读正文 → 正文+OCR | 地点 16/25 → 25/25；菜品价格 1/5 → 5/5 | 5 篇自编合成笔记，人工标注 |
| 大模型直接生成行程 vs 本系统 | 硬冲突 28（其中 8 项系对照设计所致）vs 0 | 8 个固定场景 |
| 真实笔记端到端（DeepSeek + 高德 + Open-Meteo） | 能跑通、硬冲突 0，但行程质量有明显问题，见 eval/README 第五节 | 4 篇真实笔记，未人工核对 |
| 高德 POI 匹配与算路 | 已接通；42 个地点中 23 匹配 / 15 待选 / 4 未找到 | 真实接口；未人工逐条核对 |
| 真实用户试用（≥3 人） | **尚未进行** | 材料见 `docs/user_study/` |

## 5. 目录

```
app.py                     Streamlit 界面
travel_agent/
  ingest/                  links 链接解析｜fetcher 笔记获取｜ocr 图片转文字｜extract 联合提取与证据核对｜places 匹配去重｜pipeline 流水线
  llm/client.py            模型调用层（OpenAI 兼容 / Anthropic / 演示回放），Pydantic 校验与有限重试
  providers/hub.py         地图、算路、天气、场馆规则、酒店、城际交通（可替换接口，统一带来源与确认状态）
  memory/                  requirements 要求账本｜feedback 反馈解析（大模型 / 规则后备）
  planning/                scheduler 排程｜validator 独立校验｜replan 局部重排与差异｜city_eval 选城｜clothing 衣物
  graph/                   workflow LangGraph 工作流｜summarizer 结果说明
  scheduler/nightly.py     21:00 复核（调度进程与“模拟”按钮共用）
  storage/db.py            SQLite 业务库（笔记/OCR/提取/地点/事实/要求/行程版本/定时事件/调用日志）
  service.py               应用服务层（界面、命令行、调度器、测试共用）
demo_data/                 自编合成笔记、固定城市数据、演示回放（全部明确标注为演示）
tests/  eval/  docs/  report/
```

架构、状态与模块职责见 [`docs/architecture.md`](docs/architecture.md)；需求与验收对照见
[`docs/requirements_matrix.md`](docs/requirements_matrix.md)；完成情况见 [`docs/status.md`](docs/status.md)。

## 6. 已知限制（请在答辩时如实说明）

- **小红书获取**依赖公开网页当前的结构（页面内嵌的 `__INITIAL_STATE__`）。平台随时可能改版或要求登录；届时会显示
  “需要登录/获取失败”，可改为粘贴正文或上传截图。不读取收藏夹，不绕过登录与验证码。视频笔记只读标题、正文和封面。
- **没有模型密钥时**，只有自带演示笔记能完成“提取”这一步（读取人工编写的预存结果）；对真实笔记会停在
  “大模型不可用”，可以手动添加地点继续。反馈解析退回规则，只覆盖常见说法，解析不了的句子会原样记为“其他要求”。
- **演示数据**的坐标是近似值，营业时间、票价、房价、城际交通都是假设值，酒店是虚构的。界面与行程里均标为“演示数据/未核实”。
- 排程是贪心插入启发式，不保证最优；排不出来时说明“未找到”，不代表无解。
- 21:00 复核能刷新天气（真实）和已登记的闭馆/预约变化；**不能**自动查询预约平台和实时车次，这两项会如实写“未核实”。
- 没有可靠客流数据，所以不给拥挤程度；不做自动订票、付款。
- 首版只覆盖中国大陆城市（时区按 `Asia/Shanghai`，演示数据内可配置）。

## 7. 参考与致谢

- 工程思路参考 [zjrlalala/travel-agent](https://github.com/zjrlalala/travel-agent)（MIT，commit `9e9fbcc`）的角色分工；
  没有复制其代码，逐项说明见 [`docs/reference_project.md`](docs/reference_project.md)。
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 3.7.0（PP-OCRv5 预训练模型，Apache-2.0）、
  [LangGraph](https://github.com/langchain-ai/langgraph) 1.2.24、[Streamlit](https://streamlit.io) 1.67.0、
  [Open-Meteo](https://open-meteo.com) 天气接口、高德 Web 服务（已实现接入，待验证）。
- 评测中引用的真实笔记只保存链接与统计；正文和图片不入库。
