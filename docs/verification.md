# MiniAgent 编程题验收对照

[运行说明](../README.md) · [分阶段实测报告](test-report.md) · [浏览器复验数据](p7-browser.json) · [AI 使用与排错](ai-development-log.md)

## 从哪里看自研 Runtime

1. 从 [chat](../app/chat.py) 到 [choose_actions](../app/planning.py)。模型先根据用户问题和工具目录输出受 JSON Schema 约束的动作计划，可选择直接回答。参数生成时只发送当前工具的原生 Schema 和相关上下文。后端可以否决一次不明确的写入。
2. 从 [run](../app/runtime.py) 到 [parse_reply](../app/llm.py)。先检查结束原因和整批调用编号。带调用的公开说明随 assistant 消息保留，调用按原编号配对回填。有调用的文字不能提前结束循环。模型没有提供说明时不补造思考过程。
3. 从 [TaskModel](../app/planning.py) 看继续和停止。搜索命中后才用结果生成计算参数，未命中则终止依赖链。达到上限、异常或不安全的步骤会提前停止。这里采用有限计划和逐步执行，没有实现任意重规划。
4. [上下文](../app/context.py) 和 [存储](../app/storage.py) 按会话恢复历史，预算紧张时把旧回合压缩成可追溯的原句摘要。最新待办取自 SQLite。

## 验收证据

下列 40 项按项目自己的测试计划编号。离线使用可控模型或传输替身，实际执行相应的校验、工具或数据库操作。模型指本机 Qwen2.5-1.5B-Instruct Q4_K_M。带注入的用例主动制造错误。浏览器记录单列，不计入自动化测试数。每行最后一列给出测试文件或运行证据。

### P12 遗漏动作与计算结果

| 编号 | 判据与观察 | 证据 |
|---|---|---|
| V04 | 明确的待办请求被规划成直接回答或只读步骤时，拒绝执行。注入无依据的创建回执，核对 HTTP、重放、历史与成功回合均无虚假编号。咨询、否定和书名另测 | [离线 · 漏写与回执](../tests/test_evidence.py) |
| V05 | 计算器返回 3500，注入错误总结 350，展示和持久化均为 3500。除零后即使同批另一项成功也返回失败。分步修正、并批计算分别核对 | [离线 · 计算结果](../tests/test_evidence.py) |

### P9 写入前后的核对

| 编号 | 判据与观察 | 证据 |
|---|---|---|
| V01 | 创建参数连续无效时，模型声称成功仍不能产生回执。HTTP、历史和同号重放均返回失败，成功回合召回为空。若第二次参数有效，正常创建一条 | [离线 · HTTP 及 SQLite](../tests/test_evidence.py) |
| V02 | 计算出 3500 元，待办却写 350 元时，登记检查点之前即拒绝。支持总额和日标准同时出现，核对错误单价、千分位、小数、日期、人数及独立提醒 | [离线 · 金额校验](../tests/test_evidence.py) |
| V03 | 两次计划计算可以分批执行或同时返回。第一道算完后直接结束、后一道失败均不能冒充全部完成。重复创建核对清单，来源不明的多次计算不写入 | [离线 · 重复动作](../tests/test_evidence.py) |

真实模型另测了[非法日期、六天预算和双算式](../tests/local_sessions.py#L186)，并回归[明确分行的两项待办](../tests/local_reliability.py#L173)。伪造成功总结、错误金额和提前结束等反例由脚本化模型构造。

### 决策和循环

| 编号 | 判据与观察 | 证据 |
|---|---|---|
| A01 | “你好”直接回答，工具调用数为 0 | [模型 · test_sanity](../tests/local_sessions.py) |
| A02 | 保持括号，计算 (125+75)×38 得 7600 | [模型 · test_sanity](../tests/local_sessions.py) |
| A03 | 同一问题只修改知识库，500 与 480 的七天结果分别为 3500、3360。检查下一次模型输入、算式、创建参数和最终入库行 | [模型 · test_variable_rate](../tests/local_sessions.py) |
| A04 | 未注册工具与两个有效调用混排，三条结果按 x、y、z 回填，后两条为 7600、5 | [离线 · test_mixed_batch_preserves_call_order](../tests/test_runtime.py) |
| A05 | 上限为 3 时连续请求工具只执行前两批 | [离线 · test_limit_checks_before_new_calls](../tests/test_runtime.py) |
| A06 | 空答、截断、空白或重复编号整批零执行，不回放损坏消息。格式修复至多一次 | [离线 · test_broken_batch、test_format_repair](../tests/test_runtime.py) |

### 工具和 Schema

| 编号 | 判据与观察 | 证据 |
|---|---|---|
| T01 | 注册测试工具 stock 后，规划目录及枚举含新工具，下一轮携带完整参数 Schema，结果 A/1 返回模型。无需修改循环 | [离线 · test_new_schema](../tests/test_review.py) |
| T02 | 非对象、缺参数、错类型、多余会话、操作号和策略字段均被拒绝，错误不回显原参数 | [离线 · 参数](../tests/test_tools.py) · [会话](../tests/test_sessions.py) |
| T03 | 未注册名称返回 unknown_tool，处理函数不执行 | [离线 · 混合调用](../tests/test_runtime.py) |
| T04 | 除零、函数调用、越界长度及不支持的运算被拦截。真实模型收到除零错误 | [离线](../tests/test_tools.py) · [模型](../tests/local_model.py) |
| T05 | 查无深圳标准时只执行检索，明确告知未命中。注入虚构价格后确认展示、历史和重发均未采用 | [模型](../tests/local_sessions.py) · [离线](../tests/test_review.py) |

### 会话和记忆

| 编号 | 判据与观察 | 证据 |
|---|---|---|
| S01 | 小陈和小李分别得到本会话姓名，检查模型请求中没有另一人的姓名 | [模型 · test_two_names](../tests/local_sessions.py) · [P6 双窗口](test-report.md) |
| S02 | 不同会话各建一条待办，重新打开数据库后只列本会话记录 | [模型 · test_two_todo_lists](../tests/local_sessions.py) |
| S03 | 切换会话再切回，原话题可继续，十天追问得到 5000 且原待办未改变 | [离线 · 命令行](../tests/test_sessions.py) · [模型](../tests/local_sessions.py) · [P6 双窗口](test-report.md) |
| S04 | 重开应用后历史与轨迹一致，重开 Store 可读取摘要和待办。实际服务重启另见 P6 | [模型 · HTTP](../tests/local_web.py) · [模型 · 摘要](../tests/local_memory.py) |
| S05 | 同一会话忙时返回 409 和 Retry-After，未知会话 404，无效输入 422 | [离线 · 并发](../tests/test_reliability.py) · [接口](../tests/test_web.py) |
| M01 | 先说准备面试后端开发，再问岗位，答复包含后端，未调用工具 | [模型 · test_direction](../tests/local_sessions.py) |
| M02 | 先查北京住宿标准，再只问七天总价，模型选择计算器，得到 3500 | [模型 · test_search_followup](../tests/local_sessions.py) |
| M03 | 输入预算 2800，连续触发至少两次压缩，每次估算用量减少且覆盖位置前移 | [模型 · 滚动压缩](../tests/local_memory.py) |
| M04 | 原始预算仅出现在摘要中，模型生成 8000−3500 并得到 4500。另以预置历史 9300 验证 5800 | [模型 · 两组预算](../tests/local_memory.py) |
| M05 | 本轮只出现一次，摘要至多一份，工具调用和结果逐一配对，压缩不会拆回合 | [离线](../tests/test_context.py) · [模型](../tests/local_memory.py) |
| M06 | 注入摘要服务失败，旧摘要及历史前缀不变，模型仍能召回姓名 | [模型与注入](../tests/local_memory.py) |

### 幂等和故障恢复

| 编号 | 判据与观察 | 证据 |
|---|---|---|
| I01 | 同一操作同参数重复执行，返回原行，标记已复用 | [离线 · I01/I05](../tests/test_reliability.py) |
| I02 | 6 个线程提交相同操作，仅新增 1 行，5 次复用同一编号 | [离线 · I02](../tests/test_reliability.py) |
| I03 | 提交后丢回执，2 次尝试、1 个操作、1 行待办、1 次复用。另让子进程提交后退出，恢复直接查原编号，禁止模型或新增写入 | [模型与注入](../tests/local_reliability.py) · [P5 原始事件](p5-trace.json) |
| I04 | 在事务中插入后、提交前注入超时，重试开始时仍有 0 行，最终仅 1 行 | [模型与注入](../tests/local_reliability.py) |
| I05 | 同一编号改变标题、描述或日期，返回冲突，原记录不变 | [离线 · I01/I05](../tests/test_reliability.py) |
| I06 | 分行两项分别成功，同请求重发不增行，明确再次创建同名事项得到第三个编号 | [模型 · 清单](../tests/local_reliability.py) |
| I07 | 两个模型调用号指向同一单项，相同参数复用，不同参数冲突。两种情况都只写一次 | [离线 · I07](../tests/test_reliability.py) |
| I08 | 无幂等能力的外部写替身超时，仅调用一次，返回 unknown。未连接订单服务 | [离线 · I08](../tests/test_reliability.py) |
| I09 | 相同会话与 turn_id 原文重发，两次 HTTP 200，改文 409。重放时禁用模型 | [模型与注入](../tests/local_reliability.py) · [离线](../tests/test_reliability.py) |

### 异常与执行轨迹

| 编号 | 判据与观察 | 证据 |
|---|---|---|
| E01 | HTTP 400、401 各请求一次，408、429、503 各至多两次。重试总结不会重跑工具 | [离线 · SDK 传输](../tests/test_llm.py) · [循环](../tests/test_runtime.py) |
| E02 | 只读工具允许有限重试，写入依据能力处理。退避耗尽预算时只查证，找不到回执则保持未知 | [离线 · 超时](../tests/test_reliability.py) · [受控时钟](../tests/test_review.py) · [模型与注入](../tests/local_reliability.py) |
| E03 | 待办已提交后强制模型总结报错，返回 #1，重发仍为原回执且只有一行 | [模型与注入](../tests/local_reliability.py) |
| E04 | 重开后可回看原始事件及工具摘要。检查协议参数、检查点和内部诊断没有随展示响应返回 | [离线 · HTTP](../tests/test_web.py) · [模型 · HTTP](../tests/local_web.py) · [恢复事件](p5-trace.json) |

## 怎么解读这些结果

- **区分运行层次。** A04 使用通用循环直接接收混合响应。聊天入口另有计划约束，仅允许独立计算在同一批返回多条调用，带依赖的操作逐步执行。T01 证明工具可以扩展，未验证模型对任意新增工具的选择准确率。
- **区分模型判断和程序保障。** 用户仅咨询创建方法时，小模型仍可能提出写入，后端可能直接拒绝并提示如何明确下达任务。未命中提示、待办列表和回执由实际工具输出或数据库确定。输入表达多样时仍可能误解意图或参数。
- **区分本机和外部保证。** I03 的自动化子进程测试主动令隔离库的租约到期，P5 另做过自然等待实验。本地约束只能保证同一会话内同一已登记操作的写入。外部服务不具备幂等能力时只能报告结果未知。
