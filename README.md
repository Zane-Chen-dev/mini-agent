# MiniAgent

一个用 Python 实现的单机 Agent。网页与命令行共用[执行循环](app/runtime.py)，模型负责选工具和生成参数，后端负责校验、执行、回填结果和恢复会话。OpenAI SDK 只处理模型通信。

[快速运行](#start) · [演示与接口](#demo) · [系统设计](#design) · [Memory](#memory) · [第 4 题 · 幂等与重试](docs/question-04.md) · [测试报告](docs/test-report.md) · [AI Prompt 与排错](docs/ai-development-log.md)

| 想验证什么 | 可以直接核对的结果 |
|---|---|
| 模型是否真的使用了工具结果 | [同题变价](tests/local_sessions.py#L57)只把北京每日标准从 500 改为 480 元，七天的算式、待办和答复从 3500 变为 3360 元 |
| 模型写错金额怎么办 | [错误注入](tests/test_evidence.py)让模型把 3500 元写成 350 元。后端在登记操作前拒绝，待办表没有新增记录 |
| 模型漏掉创建步骤怎么办 | [缺失动作测试](tests/test_evidence.py)让模型只规划检索和计算。识别到用户明确要求创建待办时，后端停止执行并说明本轮未创建，原编号重发仍返回该结果 |
| 数据库已提交，回执却丢了怎么办 | [故障轨迹](docs/p5-trace.json)显示同号尝试两次，只新增一行。另一次进程退出后，恢复时直接查回原记录 |

[最近完整回归](docs/test-report.md)通过 223 项离线测试和 36 项本机模型测试。[验收对照](docs/verification.md)列出 40 项检查与对应代码。

<a name="start"></a>

## 1. 快速运行

在仓库根目录执行。示例环境为 Windows、PowerShell 7、Python 3.12 和 uv。首次安装依赖通常需要联网。仓库不含模型权重和本机路径配置。

### 先验证代码

```powershell
uv sync --locked --python 3.12
uv run --frozen python -X utf8 -m pytest -q
```

默认套件无需模型或 API Key。它使用脚本化模型和临时 SQLite，实际执行工具、HTTP 接口与故障恢复。要体验对话，完成依赖安装后任选下面一种方式。

### 已有本机模型服务

按实际服务修改地址与模型名。服务须支持 Chat Completions、JSON Schema 输出、原生工具调用，以及 `tool_choice=auto`、`parallel_tool_calls=false`、`temperature=0` 和 `max_completion_tokens`。网页只连接本机回环地址。

```powershell
$env:LLM_BASE_URL = "http://127.0.0.1:18463/v1"
$env:LLM_MODEL = "qwen2.5-1.5b-instruct"
uv run --frozen python -X utf8 -m app.web
```

### 使用本地模型文件

准备 [llama.cpp CPU 运行包](https://github.com/ggml-org/llama.cpp/releases/tag/b13729)与 [Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) 的 Q4_K_M 权重。替换两个示例路径，下面的 `$server` 与 `$weights` 可在同一 PowerShell 窗口复用。

```powershell
$server = "D:\path\llama-server.exe"
$weights = "D:\path\qwen2.5-1.5b-instruct-q4_k_m.gguf"
pwsh -NoProfile -File .\run-local.ps1 -ServerPath $server -ModelPath $weights -Web
```

两种方式都在浏览器打开 [MiniAgent](http://127.0.0.1:8765/)，按 Ctrl+C 退出。脚本方式另启动本地推理服务，占用 18463 端口，使用 4 个 CPU 线程，退出时回收该服务。网页、交互命令行与 `-Check` 使用脚本时需依次运行。

默认数据库为 `var/mini-agent.sqlite3`。要隔离演示数据，可给脚本加 `-Database .\var\demo.sqlite3`，或给 Python 入口加 `--db .\var\demo.sqlite3`。本机数据库为明文，网页没有多用户鉴权，请勿对外开放或提交会话库。

<a name="demo"></a>

## 2. 演示与接口

新建会话“北京差旅”，逐条发送下面的消息。示例使用[虚构的公司制度](data/knowledge.json)。

```text
我叫小陈。
查询北京出差的住宿标准，用计算器算出七天的住宿预算，然后创建一条提交这笔预算申请的待办。
改成 10 天要多少钱？
我现在有哪些待办？
```

1. 展开差旅任务下方的「调用工具 3 次 · 查看轨迹」。应看到命中 `TRAVEL-BJ`、计算 `500 × 7 = 3500` 和待办编号。十天追问应答 5000 元，原待办仍为 3500 元。
2. 另开窗口，新建“周报安排”。发送“我叫小李。”和“帮我创建一个待办，明天提交周报。”分别在两边问“我叫什么？”和“我现在有哪些待办？”，核对姓名与清单是否隔离。
3. 请求中途刷新后，若出现「用原编号核对」，点击即可复用原文和编号。若会话仍忙，稍后再核对。已完成的请求只返回原结果。

![本机 Qwen 执行北京差旅任务，右侧显示搜索、计算和创建待办的真实轨迹](docs/screenshots/p6-desktop.png)

[首页](docs/screenshots/p6-start.png) · [窄屏首页](docs/screenshots/p6-start-small.png) · [窄屏轨迹](docs/screenshots/p6-mobile.png) · [浏览器复验记录](docs/p7-browser.json)

<details>
<summary>通过命令行切换会话</summary>

已有本机模型服务时，沿用第 1 节的环境变量。

```powershell
uv run --frozen python -X utf8 -m app --interactive --trace
```

使用本地模型文件时，在设置过路径的窗口执行。

```powershell
pwsh -NoProfile -File .\run-local.ps1 -ServerPath $server -ModelPath $weights -Interactive
```

记下提示符中的会话名。输入上面的差旅任务后，用 `/new` 新建会话，发送周报待办。`/sessions` 列出会话，`/use 会话名` 切回，`/history` 查看对话，`/memory` 检查摘要，`/quit` 退出。

命令行也可使用远程 HTTPS 服务，通过进程环境变量 `LLM_API_KEY` 提供密钥。应用不自动读取 `.env`，不会把云端密钥发给回环服务。远程推理会发送相关对话和待压缩的历史片段，可能产生费用。本项目只实测本机模型。

</details>

<details>
<summary>四个 HTTP 接口及返回状态</summary>

[网页入口](app/web.py)和 [JSON 接口](app/api.py)同源，无需构建前端。

| 方法 | 路径 | 输入与结果 |
|---|---|---|
| POST | `/sessions` | `{"name":"北京差旅"}` 或 `{}`。201 返回 id，重名 409，名称无效 422 |
| GET | `/sessions` | 返回模型名和会话列表，每项含 id 与展示标题 |
| GET | `/sessions/{sid}/messages` | 返回按回合整理的输入、答复、状态、事件和工具结果摘要。会话不存在返回 404 |
| POST | `/sessions/{sid}/chat` | `{"turn_id":"demo-1","prompt":"我现在有哪些待办？"}`。返回 turn_id、status、answer、trace、notes。HTTP 200 仍需核对 status |

未确认的请求号和原文暂存在当前窗口的 `sessionStorage`。网页在请求结束后展示真实轨迹。`notes` 只提取配对的模拟制度编号、算式和结果。事件耗时合计不含全部排队和网络等待。

</details>

<a name="design"></a>

## 3. 系统设计

![新请求经会话检查、动作规划和历史召回进入 Runtime。工具结果按调用号回填，待办与会话分别持久化，原请求可以重放或恢复。](docs/architecture.svg)

1. [会话与请求](app/chat.py)以会话和 `turn_id` 标识一次提交。相同会话一次只处理一个请求，模型推理期间不保持数据库写事务。已归档请求可直接重放，带待办检查点的中断请求先查原操作。
2. [动作规划](app/planning.py)只读当前问题和[工具目录](app/tools/registry.py)。模型先选直接回答或最多四项动作，再在需要时看到对应的完整参数 Schema。这样计算器能用刚查到的价格，待办也能用刚算出的总额。后端可以否决不明确的写入。
3. [执行循环](app/runtime.py)逐步调用模型，[解析器](app/llm.py)核对结束原因、公开文本、工具名称和编号。截断响应、重复调用号或计划外动作不会被直接执行。每个接收的调用都按原编号回填结果。未命中的检索会停止后续依赖动作。
4. [制度搜索](app/tools/search.py)匹配主题和城市，[计算器](app/tools/calculator.py)使用受限语法树和 Decimal，[待办工具](app/tools/todo.py)按会话创建或查询。日期以东八区为准，支持今天、明天、后天与 YYYY-MM-DD。未明确给出日期时留空。
5. [聊天入口](app/chat.py)按工具结果和数据库回执核对最终答复。单项计算取计算器的原始数值，多项计算按调用编号配对并展示算式。除零或最终参数仍无效时返回失败，已修正的输入可以继续。已提交待办遇到总结失败时仍返回原编号。成功回合保存实际展示的答复，执行日志不送入模型。

**遗漏与误报**　[规划检查](app/planning.py)发现明确的创建请求缺少写入步骤时会拒绝该计划，不会擅自补写。未登记操作时，聊天入口还会拦截常见的虚假创建回执。两处检查都依赖有限的语言规则，可能误判或漏判。核对实际记录可查询当前会话的待办列表。这些检查也不能证明模型选对了算式。

**写入检查**　对能识别的预算任务，后端在登记操作前核对本轮计算结果与待办总额，附带日标准时再核对单价。冲突时停止创建。常见中文金额表达可识别，城市、天数和算式仍可能选错。[专项测试](tests/test_evidence.py)覆盖错误总结、金额冲突和重复动作。

**执行边界**　一次规划后默认最多 8 步执行决策，任务预算 90 秒，已启动的函数可能继续运行。重复的只读步骤会保留，纯计算可一次返回多道独立算式。多次计算后写入同一待办需拆分请求。清单可逐行写 `- 标题`，各项标题需互异。系统按有限计划推进，无法识别所有在规划时就遗漏的需求。

<a name="memory"></a>

## 4. Context 与 Memory

**什么时候召回**　新请求完成规划后，[上下文模块](app/context.py)按会话读取[持久化摘要](app/storage.py)和摘要覆盖位置之后的完整成功回合。切换窗口或重启后沿用同一流程。失败回合保留在原始记录中，不参与召回。待办以 SQLite 最新查询为准。

**放在哪里**　推理输入按以下顺序组织。摘要用一条 `assistant` 消息承载，标明仅供参考，正文为带来源的 JSON 字符串数组。

```text
系统指令 → 已存摘要 → 未覆盖的完整回合 → 当前问题 → 本轮工具请求及其配对结果
```

独立算式和查询实时待办可以跳过旧历史。本轮已有最新工具结果时，后续步骤保留当前调用链，减少过去金额干扰。完整历史不会随推理副本一起裁剪。

**何时压缩**　默认模型窗口 8192，输出预留 384，应用输入上限 8000，取较小值得到有效上限 7808。估算量达到 80% 时尝试压缩，优先保留最近四轮。估算包括 UTF-8 字节、模板和工具 Schema 开销，与服务端实际 token 数分开记录。

**如何压缩**　每次提问最多追加一次无工具模型请求。模型从旧摘要和早期回合中选原句编号，后端核对编号并提取原文，优先保留常见金额、日期、业务编号和计算结果。摘要最多 800 个 UTF-8 字节。确认输入缩短后，摘要与完整回合的截止位置在同一事务中更新。

**压缩失败时**　保留旧摘要和原文，降级到近期完整回合。发送前再次检查预算，必要时在推理副本中按整轮裁剪或标记截短的工具结果。当前输入仍无法容纳时明确停止。摘要可能遗漏未受保护的事实。

<details>
<summary>复现预算压缩与重启后追问</summary>

沿用第 1 节本地模型文件的路径变量，选一个未使用的会话名。将预算调到 2800 以加快触发压缩。

```powershell
pwsh -NoProfile -File .\run-local.ps1 -ServerPath $server -ModelPath $weights -NewSession 旅费 -ContextBudget 2800 -Interactive
```

```text
我叫小陈。我的差旅总预算是 8000 元。请记住这个信息。
我准备面试后端开发岗位。
请搜索上海的住宿标准。
帮我创建一个待办，明天提交周报。
我现在有哪些待办？
/memory
/quit
```

退出后读取摘要，用原会话继续提问。

```powershell
uv run --frozen python -X utf8 -m app --session 旅费 --memory
pwsh -NoProfile -File .\run-local.ps1 -ServerPath $server -ModelPath $weights -Session 旅费 -ContextBudget 2800 -Question "请用计算器算一下，从我最初的差旅总预算中扣除 3500 元，还剩多少钱？"
```

预期计算器执行 `8000 - 3500` 得到 4500。`context` 事件的 `before_est` 和 `after_est` 是压缩前后的估算量，`through` 是覆盖的最后一条消息编号，`summary_input_tokens` 来自服务端用量报告。详见[真实模型记忆测试](tests/local_memory.py)。

</details>

<a name="recovery"></a>

## 5. 故障恢复与第 4 题

[第 4 题 · Agent 的幂等性与重试设计](docs/question-04.md)讨论下单和工具能力声明。项目实际验证的是本地待办，外部订单属于设计推演。

| 发生了什么 | 系统如何处理 |
|---|---|
| 同一提交再次送达 | 同会话、同 `turn_id`、同原文可恢复或重放，改文返回 409。会话忙时也返回 409，并附 `Retry-After` |
| 工具调用超时 | [执行器](app/tools/executor.py)对只读或已绑定的幂等写，在时间允许时等待 50 毫秒，最多再试一次。非幂等写超时返回 `unknown` |
| 插入已提交但回执丢失 | 重试复用 `operation_id` 和原参数，SQLite 唯一约束防止新增第二行。两次尝试对应 `timeout_retry → recovered` |
| 提交后进程退出 | 会话租约最长 180 秒。重发原请求时[优先回查](app/chat.py)，查到原待办直接返回 `restored`，后续重发返回 `replayed`。清单中未登记的事项需另行核对 |

<details>
<summary>复现原号重放和主动再建</summary>

在设好模型路径的窗口运行，使用未占用的会话名。第二次应返回原编号，第三次是独立创建。

```powershell
$q = "帮我创建一个待办，提交北京差旅预算。"
pwsh -NoProfile -File .\run-local.ps1 -ServerPath $server -ModelPath $weights -NewSession 恢复演示 -TurnId demo-1 -Question $q
pwsh -NoProfile -File .\run-local.ps1 -ServerPath $server -ModelPath $weights -Session 恢复演示 -TurnId demo-1 -Question $q
pwsh -NoProfile -File .\run-local.ps1 -ServerPath $server -ModelPath $weights -Session 恢复演示 -TurnId demo-2 -Question "请再创建一条同名待办，提交北京差旅预算。"
```

命令行在执行前打印请求号。重发请保留原会话、原文和编号。模型的 `tool_call_id` 只配对调用与结果。

</details>

<a name="tests"></a>

## 6. 复验

第 1 节默认测试包括[写入核验](tests/test_evidence.py)、[故障矩阵](tests/test_reliability.py)和 [HTTP 历史投影](tests/test_web.py)。静态检查可单独运行。

```powershell
uv run --frozen ruff check app tests
uv run --frozen ruff format --check app tests
```

**真实模型测试**使用隔离数据库和知识库副本，只接受本机服务。五组用例覆盖[协议](tests/local_model.py)、[会话与工具](tests/local_sessions.py)、[记忆](tests/local_memory.py)、[故障恢复](tests/local_reliability.py)和 [HTTP](tests/local_web.py)。如已停止网页，在设置过模型路径的窗口执行以下命令。

```powershell
pwsh -NoProfile -File .\run-local.ps1 -ServerPath $server -ModelPath $weights -Check
```

已有本机服务并设置了第 1 节的环境变量时，可直接运行下面的命令。只看故障注入时保留 `tests/local_reliability.py` 并加 `-s` 即可。

```powershell
uv run --frozen python -X utf8 -m pytest -q tests/local_model.py tests/local_sessions.py tests/local_memory.py tests/local_reliability.py tests/local_web.py
```

浏览器交互按第 2 节独立验证。不同模型及模板可能导致规划和参数变化。
