# 参考工程的使用说明

参考项目：<https://github.com/zjrlalala/travel-agent>（MIT License，Copyright (c) 2026 zjrlalala）
阅读版本：commit `9e9fbcc55db19e2c660f6564685d15388fe5eb58`（2026-03-24，“multi-agent架构”），阅读目录 `multi-agents/`。

## 读到的实际情况（以代码为准，不以 README 为准）

| 方面 | 参考项目代码中的实际实现 |
|---|---|
| 工作流 | `graph/workflow.py`：5 个节点 main / planner / executor / summarizer / feedback，`workflow.compile()` **没有传 checkpointer**，没有 interrupt |
| 状态 | `GlobalState`：消息列表 + 各 Agent 的上下文字典 + 控制字段；没有行程结构、没有约束、没有版本 |
| 记忆 | `user_profile_manager.py`：每个用户一个 JSON 文件，默认只有 `default_user`；列表字段只能追加，不能撤销或限定范围；对话历史另存 SQLite（`chat_history_manager.py`）用于界面回看 |
| 反馈 | `feedback_agent.py`：LLM 输出要更新的画像字段 + `needs_replan`；“预算改成2000”这类被归为 core_change 后**清空全部子上下文重新规划** |
| 工具 | 通过 ModelScope 托管的 MCP 服务（12306、高德、必应、八字），Executor 用 ReAct 或 Plan-then-Execute 调用 |
| 并行 | Executor 的 plan-then-execute 中有 `asyncio.gather`；节点之间是顺序的 |
| 行程生成 | Summarizer 让 LLM 根据工具结果直接写出文本攻略；没有程序排程，也没有可行性校验 |

所以：使用 LangGraph ≠ 自带长期记忆；有聊天历史 ≠ 约束被可靠保留；多 Agent ≠ 并行——这些在参考项目里都需要另外实现，本项目没有假设它们存在。

## 直接复用 / 改造 / 自行实现

| 部分 | 处理 | 说明 |
|---|---|---|
| 代码文件 | **没有复制任何文件或函数** | 依赖（MCP、Chroma、DashScope 专用配置）和状态结构都与本项目的需求不符 |
| Main / Planner / Executor / Summarizer / Feedback 的角色划分 | **借鉴思路并改造** | Main → `main_router`；Feedback → `apply_feedback`（输出明确的变更操作，由程序合并）；Planner+Executor → `prepare_planning` / `refresh_facts`（查询什么由流程固定，首版不做动态任务分解）；Summarizer → `graph/summarizer.py`（只解释程序算出的结果） |
| “反馈后回到 Main 决策是否重规划” | **改造** | 改为“更新账本 → 定位受影响安排 → 局部重排 → 全局复检”，不整体清空重来 |
| 用户画像 JSON | **自行实现** | 要求账本：逐条记录、带范围/来源/强度/确认状态，支持替换、撤销、单日覆盖 |
| 检查点、interrupt/resume、行程版本、并发保护 | **自行实现** | 参考项目没有 |
| OCR、笔记获取、证据核对、地点消歧 | **自行实现** | 参考项目没有 |
| 排程器、独立校验器、差异说明、21:00 调度 | **自行实现** | 参考项目没有 |

因为没有复制参考项目的代码，本仓库不需要附带它的许可证文本；这里保留出处与版本说明作为致谢。
如果以后直接复用其中的文件，需要在对应文件头部保留 MIT 版权声明并在仓库中附上许可证全文。
