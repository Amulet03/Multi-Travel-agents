# 架构、状态与模块职责

## 1. 总体结构

```mermaid
flowchart LR
  subgraph UI[界面与入口]
    A[Streamlit app.py]
    C[命令行 scripts/demo_e2e.py]
    N[调度进程 scheduler/nightly.py]
  end
  S[service.TripService<br/>thread_id = trip_id]
  subgraph G[LangGraph StateGraph（graph/workflow.py）]
    direction TB
    M[main_router] --> L[load_requirements]
    L -->|推荐城市| P1[parse_notes → evaluate_cities → select_city⏸]
    L -->|详细规划| P2[prepare_planning → schedule → validate ⇄ revise → present_draft]
    L -->|反馈| P3a[apply_feedback]
    L -->|21:00 事件| P3b[refresh_facts]
    P1 --> P2
    P3a --> P3[locate_affected → local_replan → global_check ⇄ widen → present_changes]
    P3b --> P3
    P2 --> CF[confirm_draft⏸] --> SV[save_itinerary]
    P3 --> CF
  end
  subgraph D[存储]
    DB[(travel.db 业务库)]
    CP[(checkpoints.db 工作流检查点)]
  end
  subgraph X[外部能力（可替换）]
    XHS[小红书公开页面]
    OCR[PaddleOCR 本地]
    LLM[大模型 API / 演示回放]
    MAP[高德 / 固定演示数据]
    WX[Open-Meteo / 固定天气]
  end
  A & C & N --> S --> G
  G <--> DB
  G <--> CP
  G --> X
```

⏸ = `interrupt`，等待用户选择或确认；状态存入检查点，进程重启后可以 `resume`。
由真实代码导出的完整节点图见 [`workflow_graph.mmd`](workflow_graph.mmd)（`graph.get_graph().draw_mermaid()` 的输出）。

## 2. 节点与角色

| 角色（参考项目的叫法） | 本项目节点 | 是否调用大模型 | 职责 |
|---|---|---|---|
| Main | `main_router` | 否 | 识别事件属于哪条分支（界面按钮直接给类型；自由文本按是否含链接/是否已有行程判断） |
| — | `load_requirements` | 否 | 每次都从账本读取**全部**有效要求，而不是依赖聊天历史 |
| Executor（工具） | `parse_notes` | 是（提取） | 获取笔记、OCR、联合提取、匹配去重；已处理过的笔记直接复用 |
| 目的地评估（新增） | `evaluate_cities` | 可选（润色） | 各城市并行查询交通/天气并粗排，按可兑现的重点收藏打分 |
| 用户决策 | `select_city` `confirm_draft` | 否 | `interrupt` 等待 |
| Planner / Executor | `prepare_planning` `refresh_facts` | 否 | 决定并执行查询：复用未过期的事实，只补查缺失或过期的 |
| — | `schedule` `revise` | 否 | Python 贪心插入排程；冲突时把卷入冲突的可选地点移出后重排，最多 2 次 |
| 验证（新增） | `validate` `global_check` | 否 | 独立校验器；未知单列 |
| Feedback | `apply_feedback` | 是（有密钥时）/ 规则 | 把一句话转成 新增/替换/撤销/单日覆盖，由程序合并进账本 |
| 更新（新增） | `locate_affected` `local_replan` `widen` | 否 | 定位受影响安排 → 局部重排 → 不行再扩大范围（最多 3 级） |
| Summarizer | `present_draft` `present_changes` | 可选（润色） | 解释程序算出的结果与差异；不新增事实 |
| — | `save_itinerary` `discard_draft` `no_change` | 否 | 版本号核对后保存 / 放弃 / 记录“无需修改” |

并行只用在一处：`evaluate_cities` 里各候选城市的查询与粗排互不依赖，用线程池并发。其余节点有前后依赖，顺序执行。
首版没有做任意任务的动态 DAG 生成。

## 3. 状态分层

| 层 | 存放位置 | 键 | 内容 |
|---|---|---|---|
| 用户长期资料 | `travel.db: users`、`requirements`（`trip_id IS NULL`） | `user_id` | 长期偏好、各旅行已带衣物 |
| 当前旅行 | `trips` | `trip_id` | 出发地、日期、人数、预算、城市、时区、状态 |
| 原始笔记 | `notes` `trip_notes` `import_log` | `user_id + note_key` | 原链接、最终链接、获取时间与状态、标题、正文、图片引用 |
| 识别结果 | `ocr_results`（含用户修改）+ `data/ocr_cache/` | 笔记 + 图片编号 / 图片哈希 | 每张图的文字、分数、文字框 |
| 提取实体 | `extractions` | 笔记 + 变体 | 结构化提取结果、所用模型、输入哈希 |
| 候选地点与匹配 | `places` | `place_id` | 名称、分店、来源与证据、POI、歧义候选、用户意愿 |
| 外部事实 | `facts` | 事实键 | 值、来源、查询时间、适用日期、确认状态、有效期 |
| 有效要求 | `requirements` `requirement_events` | `req_id` | 内容、范围、来源、强度、确认状态、有效期；每次变更有事件记录 |
| 行程 | `drafts`（草案）`itineraries`（已确认版本，含差异说明） | `trip_id + version` | 草案与正式行程分开；每个版本保留“改了什么、为什么” |
| 修改与检查 | `scheduled_events` `call_log` | 事件键 / trace_id | 21:00 复核记录（去重、重试、基于的版本）、模型与工具调用开销 |
| 工作流进度 | `checkpoints.db`（LangGraph SqliteSaver） | `thread_id = trip_id` | 控制状态：意图、候选城市、草案 ID、修订次数、调整级别、待处理中断 |

Streamlit 的 `session_state` 只保存“当前选中的旅行”和刚刚的操作结果，不保存业务数据。

## 4. 要求账本

每条要求：`kind`（类别）、`content`（原话）、`params`、`scope`（long_term / trip / day / segment）、`scope_date`、
`scope_part`、`source`（用户明确 / 系统推测 / 笔记线索）、`strength`（硬/软）、`confirm_status`、`status`、
`created_at`、`expires_at`、`replaced_by`。

生效值按范围从窄到宽取：时段 > 单日 > 本次旅行 > 长期。所以：

- “酒店每晚不超过400元，今晚可以600元” → 一条 trip 级 400 + 一条 day 级 600；今晚取 600，其他晚上取 400；
  撤销 day 级那条后今晚回到 400。总预算是另一个类别，不受影响。
- “今天累了，少走点” → day 级 `pace_relaxed`，没有公里数；不会出现在别的日期或别的旅行。
- “我不吃辣” → trip 级生效，同时生成一条 `pending` 的长期候选，用户确认后才成为长期偏好。

## 5. 排程与校验

- 排程（`planning/scheduler.py`）：固定项（已完成、已预约/锁定）→ 预留午/晚餐 → 必去 → 可选，逐个试插到每天每个位置，
  模拟整天时间线（交通、营业窗口、停留、用餐时段、返程或回酒店期限、室内时段）；必去优先于“预留的吃饭时间”；
  比较少量候选酒店；超预算时从最贵的可选项开始移除。放不进去的地点带原因列出。
- 校验（`planning/validator.py`）：只看行程本身和全部有效要求，路程重新查询。检查时间重叠、交通衔接、营业时间、
  预约时段、饮食、室内要求、步行上限、出发/结束时间、到达与返程、总预算、酒店每晚上限、必去/不去、
  已完成与锁定项是否被保留。结果分 `hard` / `soft` / `unknown`。
- 局部调整（`planning/replan.py`）：级别 1 只动受影响项（其余时间固定）；级别 2 重排受影响的日期；级别 3 重排剩余全部。
  已完成和有效预约始终固定；预约取消或场馆关闭的安排即使锁定也会移除。只有“扩大范围可能解决”的冲突才会升级；
  新要求与已预约安排之间的矛盾直接交给用户取舍。

## 6. 21:00 复核

`scheduler/nightly.py`：调度进程每 5 分钟唤醒一次，对每个 `active` 的旅行按**目的地时区**判断是否已到 21:00 且次日在行程内
→ `service.nightly_check` → 以 `trip_id|日期` 为键登记事件（去重；失败最多重试 3 次）→ 向同一个工作流提交
`scheduled_check` 事件（带触发时的行程版本）→ 刷新次日的天气、营业、预约、交通信息 → 无变化则记录结果；
有变化则生成草案和差异，等待确认。保存时核对版本号，旧任务不会覆盖用户的新修改；用户有待确认事项时复核顺延。

界面上的“模拟 21:00 检查”调用同一个 `nightly_check`，只是触发方式记为 `simulated`、时间由人指定，并可注入明确标注的模拟事件。

## 7. 安全与数据处理

- 笔记内容是数据不是指令：提取提示词把笔记包在 `<note>` 标签里并声明不执行其中的指示；提取结果还要经过程序的证据核对。
- 只请求小红书域名及其图片 CDN；跳转到其他域名的链接会被拒绝。
- 密钥只从环境变量读取；`.env`、`data/`、真实笔记样本都在 `.gitignore` 里。日志只记录 trace_id、状态和耗时。
- 不自动订票、付款、读取收藏夹。
