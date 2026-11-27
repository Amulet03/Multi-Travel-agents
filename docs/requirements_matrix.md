# 需求—材料出处—实现模块—验收方式

材料：
- **提示词** = 2026-11-27 的落地任务说明（优先级最高）
- **计划书** = `第12组_旅游Agent_三页LaTeX项目.pdf`（含图 1/2/3）
- **PPT** = `个性化旅游Agent_课程开题答辩(2).pptx`（含备注）
- **课程** = `期末任务要求：.yaml`
- **旧报告** = `旅游Agent项目开展报告.md`、`方案核查与图片说明.md`（工作目录中的早期材料，仅作背景）

材料目录中**没有** `references/` 论文文件夹、没有已有代码、没有 `AGENTS.md`；目标仓库 `Amulet03/Multi-Travel-agents` 在开工时为空仓库（无分支）。

| # | 需求 | 出处 | 实现模块 | 验收方式（均可复现） |
|---|---|---|---|---|
| 1 | 输入是小红书笔记链接；支持多链接、短链接、分享文案；重复导入 | 提示词 §4A；计划书 §4 | `ingest/links.py` `ingest/fetcher.py` `ingest/pipeline.py` | `tests/test_links_fetch.py`、`test_ingest.py::test_duplicate_import…`；真实链接 `eval/run_live_checks.py` |
| 2 | 获取状态区分 成功/部分成功/需登录/失效/失败，失败给原因、可补充正文或图片，不伪造正文 | 提示词 §4A | `fetcher.fetch_note`、`pipeline.supplement`、界面① | `test_login_required_and_gone_and_no_fabrication`、`test_failed_link_is_reported_then_supplemented` |
| 3 | PaddleOCR `image_to_text`：模型复用、缓存、切图去重、无文字/模糊/失败可识别、保留文字框、可对照修改 | 提示词 §4B | `ingest/ocr.py`、界面①的对照编辑 | `tests/test_ocr_real.py`（真实模型，`pytest -m ocr`） |
| 4 | 正文 + OCR 联合提取，固定结构，Pydantic 校验与有限重试，仅提取有证据的信息 | 提示词 §4C | `ingest/extract.py` `llm/client.py` `models.py` | `test_structured_call_retries…`、`test_evidence_check_strips_unsupported_details` |
| 5 | 一篇多店的菜品/价格归属；不确定保留歧义 | 提示词 §4C | 提取提示词 + `verify_evidence` | `test_multi_store_note_keeps_dish_ownership_and_ambiguity` |
| 6 | 地点匹配、同名分店不合并、候选不唯一由用户选、找不到保留未确认、同地点多来源合并 | 提示词 §4D | `ingest/places.py`、界面② | `test_same_name_different_branch…`、`test_selecting_same_branch_merges…`、`test_unmatched_place…` |
| 7 | 笔记推荐≠必去≠长期偏好；价格/营业时间只是历史线索 | 提示词 §4D | `CandidatePlace.priority` 默认 unset；线索字段单列 | `test_body_only_image_only_and_complementary` |
| 8 | 两阶段：先推荐城市，用户选定后详细规划；已定城市直达规划 | 提示词 §1/§5；计划书图 1、图 3 | `graph/workflow.py` 分支一/二 | `test_recommend_select_plan_confirm_full_loop`、`test_explicit_city_goes_straight_to_planning` |
| 9 | 选城按“可兑现的重点收藏”，考虑往返耗时、假期、预算、预约、天气，不按收藏数量 | 提示词 §5；计划书 §2-1；PPT 第 4 页 | `planning/city_eval.py` | `test_city_ranking_is_not_by_favorite_count`、`test_unknown_origin_is_reported_not_assumed` |
| 10 | 真实 LangGraph StateGraph；interrupt/resume 做选城与确认；等待期间保存状态 | 提示词 §5；计划书图 2 | `graph/workflow.py`（SqliteSaver） | `test_graph_is_real_langgraph…`、`test_restart_resumes_pending_choice_without_reimport` |
| 11 | 长期偏好 / 本次要求 / 单日例外；新增、替换、撤销、临时覆盖；记录范围、来源、时间、期限、强度、确认状态 | 提示词 §6；计划书 §3；PPT 第 4 页 | `memory/requirements.py` `memory/feedback.py` | `tests/test_memory.py`（“不吃辣”“今天累了”“400/600”“撤销恢复”逐条覆盖） |
| 12 | 用户资料按 user_id、旅行按 trip_id/thread_id 隔离；持久化检查点；不拿 session_state 当数据库 | 提示词 §6 | `storage/db.py`、`service.py`（thread_id = trip_id） | `test_trips_and_users_are_isolated`、重启恢复测试 |
| 13 | Python 排程：固定预约与必去优先、交通/营业/停留、用餐与缓冲、少量酒店比较、放不进说明原因 | 提示词 §7；计划书 §3 | `planning/scheduler.py` | `test_plan_respects_requirements_and_explains_unscheduled`、`test_closed_weekday_is_not_scheduled` |
| 14 | 独立可行性校验；未知不视为通过 | 提示词 §7 | `planning/validator.py` | `test_validator_detects_each_violation_type`、`test_planner_output_passes_independent_validator` |
| 15 | 局部调整 + 全局复检；保留已完成/有效预约；失效预约不因锁定保留；修订次数有限；扩大范围要说明 | 提示词 §7；计划书图 3 | `planning/replan.py`、工作流分支三 | `test_one_sentence_change_keeps_unrelated_constraints`、`test_closed_venue_and_cancelled_booking…`、`test_budget_cut_triggers_wider_replan…` |
| 16 | 展示改了什么、为什么改 | 提示词 §2、§5 | `replan.diff`、`graph/summarizer.py`、界面⑤⑥ | 同上 + `tests/test_app.py` |
| 17 | 外部数据可替换接口；事实带来源/查询时间/适用日期/确认状态；酒店 POI≠房价、洗衣服务≠自助洗烘、远期天气≠预报、直线距离≠步行路程 | 提示词 §8；计划书 §4 | `providers/hub.py`、`models.Fact` | `test_weather_far_date_is_seasonal…`、`test_route_estimate_is_labelled…`、`test_hotel_poi_without_dated_price…`、`test_clothing_uses_only_verified_laundry…` |
| 18 | 每日当地 21:00 复核次日：独立调度器、时区、去重、失败重试、版本并发检查；“模拟 21:00”按钮共用逻辑 | 提示词 §8；计划书 §3、图 2 | `scheduler/nightly.py`、`service.nightly_check`、界面⑥ | `test_nightly_*`、`test_due_check_uses_destination_local_time…`、`test_stale_draft_cannot_overwrite…`、`test_failed_check_is_recorded_and_retried_with_limit` |
| 19 | Streamlit 六步界面；不暴露内部节点；SVG 方位图（无算路时标直线） | 提示词 §9；计划书 §3；PPT 第 3 页 | `app.py`、`ui/svg_map.py` | `tests/test_app.py`（AppTest 无浏览器全流程） |
| 20 | 衣物建议结合天气、活动、复穿意愿、已核实洗烘；旅中不假定重新打包 | 提示词 §9；计划书 §2-2 | `planning/clothing.py` | `test_clothing_uses_only_verified_laundry_and_no_repacking` |
| 21 | 预约提醒展示入口与规则，不自动下单 | 提示词 §9 | `PlanItem.booking`、`service.mark_reserved`（仅登记） | 界面⑤；`booking_todo` 提醒 |
| 22 | 真实模式 / 演示模式明确区分，无凭证不伪装 | 提示词 §11 | `config.Settings.mode_report`、`llm.ReplayClient` | `test_feedback_path_is_labelled…`、界面侧栏、`test_app` |
| 23 | 测试方案、定量评估、≥3 名真实用户试用 | 课程 §1；提示词 §10 | `tests/`、`eval/`、`docs/user_study/` | 见 `eval/results/`；**用户试用需真人完成，尚未进行** |
| 24 | GitHub 仓库 + README + 环境配置 | 课程 §1 | 本仓库 | 本地已提交；**未推送**（需授权） |
| 25 | ACL 格式系统论文 | 课程 §2 | `report/` | 草稿与编译方式见 `report/README.md` |
| 26 | 答辩：≤10 页 PPT、5 分钟、预先录制，重点讲方法（NLP 相关）与结果 | 课程 §3 | `docs/defense_outline.md`、`docs/demo_script.md` | PPT 与录像需团队制作 |

## 论文与参考项目：计划参考 vs 实际实现

| 资料 | 性质 | 本项目中的实际使用 |
|---|---|---|
| zjrlalala/travel-agent（MIT，commit `9e9fbcc`，2026-03-24） | 工程参考 | **只借鉴了角色分工思路**（Main 路由 / Planner 查询 / Executor 工具 / Summarizer 解释 / Feedback 更新偏好）。没有复制其代码。详见 `docs/reference_project.md` |
| ChinaTravel | 计划书写作“离线数据与评测参考” | **未使用**。演示数据是项目自编的固定样本 |
| TravelPlanner / Flex-TravelPlanner / Trip+ / ITINERA / Personal Travel Solver / LLMCompiler 等（旧报告 §13） | 问题背景与方法参考 | **未实现其中任何方法**。本项目的排程是自写的贪心插入启发式；没有动态 DAG、没有求解器、没有偏好学习模型 |
| OR-Tools VRPTW | 旧报告提到的可选求解器 | **未使用**（首版启发式即可，见提示词 §7） |

## 材料间的矛盾与处理

| 矛盾 | 处理 |
|---|---|
| 计划书图 1、PPT 第 3 页保留“本地办事/本地顺路逛”入口；提示词要求删除独立模式 | 按提示词：**不实现**本地办事模式。顺路游览作为可选扩展，未做 |
| PPT 称“沿用参考工程的五个 Agent”；提示词要求不机械复制节点数量 | 按流程划分为 21 个节点，其中多数是普通 Python 函数；角色对应关系见架构文档 |
| 计划书数据来源写“粘贴文本、链接或截图”并列；提示词明确**链接为主**，正文/截图为补充 | 界面以链接导入为主入口，正文/截图放在“链接读不了？”折叠区 |
| PPT 第 5 页“Executor 并行检索”；提示词提醒多 Agent 不等于并行 | 只在确有独立性的地方并行：候选城市评估用线程池并发；其余顺序执行 |
| 旧报告建议 8–12 名用户交叉实验、完整可行率 90% 等目标 | 课程要求是至少 3 名真实用户；旧目标不作为验收标准，结果如实报告 |
| 旧报告的对照 B0–B3 需要同一大模型 | 当前没有模型密钥：已完成不依赖模型的对照（无约束基线、局部 vs 全量重排、正文 vs 正文+OCR 的信息可得性）；“直接让大模型生成行程”的对照脚本待密钥后运行 |
