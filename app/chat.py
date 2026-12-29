"""Bind a single model task to its SQLite session and tool context."""

import re
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from .context import Budget, Context
from .llm import CompletionClient, ContextLimit, InvalidReply, ModelError, TransientModelError
from .planning import TaskModel, choose_actions
from .runtime import Event, Result, run
from .storage import Store, Submission, tool_notes
from .tools.calculator import CALCULATOR
from .tools.executor import execute
from .tools.registry import Invocation, Policy, Registry
from .tools.search import HANDBOOK, NO_MATCH, search_tool
from .tools.todo import TodoTools, receipt

INSTRUCTIONS = """You are a tool-using assistant. Respond in Chinese.
Execute one action now, never promise to do it later. Use only one tool per step.
Company rules and travel rates: always call search first. Use city and topic in Chinese.
Arithmetic: call calculator with exact numbers and parentheses. Never guess a rate.
Create a requested todo: call create_todo after you have all the facts. Include the amount.
Show todos: call list_todos. Never add an unrequested task or date.
After each result, finish the remaining steps. When finished, answer briefly using actual results.
For greetings and conversation, reply directly using only this conversation."""

CONVERSATION = (
    "你是用户的个人助理。仔细阅读对话记录，直接用一句中文回答最后一个问题。"
    "用户说的“我”指用户本人。复述已有事实，不要反问用户。"
)

# A model may volunteer a receipt even when the user never requested a write.
_RECEIPT_CLAIM = re.compile(
    r"已(?:经)?(?:为你|为您|帮你|帮您)?(?:成功)?(?:创建|新增|添加|保存|记录|加入)"
    r"[^。！？\n]*(?:待办|提醒|#\s*\d+)"
    r"|(?:待办|提醒)[^。！？\n]*(?:已(?:经)?(?:成功)?(?:创建|添加|保存)|(?:创建|添加)成功)"
    r"|\b(?:created|added|saved)\s+(?:a\s+)?(?:todo|task|reminder)\b",
    re.I,
)


DEFAULT_BUDGET = Budget()


def _run(
    todos: TodoTools, model: CompletionClient, handbook: Path, max_steps: int, budget: Budget
) -> Result:
    prompt = todos.request
    tools = Registry(CALCULATOR, search_tool(handbook), *todos.definitions())
    start = monotonic()
    trace: list[Event] = []
    context = Context(model, budget, trace)
    schemas = tools.schemas()
    attempt = 1
    try:
        try:
            steps = choose_actions(context, prompt, schemas)
        except TransientModelError:
            if monotonic() - start >= 89.75:
                raise
            trace.append(Event(0, "planner", "retry", round((monotonic() - start) * 1000)))
            sleep(0.25)
            attempt = 2
            steps = choose_actions(context, prompt, schemas, min(30, 90 - (monotonic() - start)))
        if "create_todo" in steps and "同名" in prompt and not todos.items:
            previous = todos.store.todos(todos.session_id, 20)
            matches = {r["title"] for r in previous if r["title"] in prompt}
            if not matches and len(previous) == 1:
                matches = {previous[0]["title"]}
            if len(matches) != 1:
                raise ModelError("无法确认同名待办，请明确要重复创建的标题。")
            todos.repeat_title = matches.pop()
        writes = steps.count("create_todo")
        if writes:
            i = steps.index("create_todo")
            items = todos.items
            if writes > 1 and (
                len(items) != writes or steps[i : i + writes] != ["create_todo"] * writes
            ):
                raise ModelError("无法区分重复创建，请把待办逐项分行列出。")
            if len(items) != len(set(items)) or len(items) + len(steps) - writes >= max_steps:
                raise ModelError("待办清单重复或超出步数，请分别确认后再创建。")
            if items:
                steps[i : i + writes] = ["create_todo"] * len(items)
    except (InvalidReply, ModelError) as exc:
        problem = str(exc) if isinstance(exc, ModelError) else "无法确认任务步骤，没有执行工具。"
        return Result(
            "context_limit" if isinstance(exc, ContextLimit) else "plan_error",
            problem,
            [
                *trace,
                Event(0, "planner", "error", round((monotonic() - start) * 1000), attempt=attempt),
            ],
            [{"role": "user", "content": prompt}],
        )
    trace.append(
        Event(
            0,
            "planner",
            ",".join(steps) or "answer",
            round((monotonic() - start) * 1000),
            attempt=attempt,
        )
    )
    instructions = INSTRUCTIONS if steps else CONVERSATION
    history = context.recall(
        todos.store,
        todos.session_id,
        todos.turn_id,
        prompt,
        instructions,
        [s for s in schemas if s["function"]["name"] in steps],
        90 - (monotonic() - start),
    )
    result = run(
        prompt,
        TaskModel(context, steps, (todos.repeat_title,) if todos.repeat_title else todos.items),
        tools,
        max_steps=max_steps,
        timeout=max(0.01, 90 - (monotonic() - start)),
        instructions=instructions,
        history=history,
        trace=trace,
    )
    if result.status == "completed":
        _verify_tools(result, writes > 0)
    return result


def _replace_final(result: Result, status: str, answer: str) -> None:
    result.status = status
    result.answer = answer
    result.messages[-1] = {"role": "assistant", "content": answer}


def _verify_tools(result: Result, planned_write: bool) -> None:
    """A later batch may repair bad arguments. A sibling call cannot repair them."""
    calls = [e for e in result.trace if e.call_id]
    outputs = {m["tool_call_id"]: m["content"] for m in result.messages if m["role"] == "tool"}
    numbers = []
    for event in calls:
        if event.source == "calculator" and event.status == "ok":
            numbers.append(event.call_id)
        if event.step != calls[-1].step or event.status not in {
            "input_error",
            "invalid_arguments",
            "unknown_tool",
        }:
            continue
        if event.source == "create_todo":
            answer = "待办参数无效，未创建该项。请核对标题和日期后重试。"
        elif event.source == "calculator":
            answer = (
                "除数不能为零，计算未完成。"
                if outputs[event.call_id].startswith("Error: Division by zero")
                else "计算未完成，请核对算式。"
            )
        else:
            answer = "工具调用失败，任务未完成。请核对执行轨迹。"
        if planned_write and event.source != "create_todo":
            answer += "未创建待办。"
        _replace_final(result, event.status, answer)
        return
    if numbers and not planned_write:
        # Keep exact decimals. Label independent results with their validated expressions.
        if len(numbers) == 1:
            answer = outputs[numbers[0]]
        else:
            notes = tool_notes(result.messages)
            answer = "\n".join(notes.get(key, outputs[key]) for key in numbers)
        _replace_final(result, "completed", answer)


def _resume(todos: TodoTools, request: Submission) -> Result:
    """Finish a checkpoint without asking a model to invent a replacement write."""
    assert request.pending is not None
    op = request.operations[request.pending]
    prepared = todos.bind(op)
    chain = request.chain.copy()
    call_id = chain[-1]["tool_calls"][0]["id"]
    trace = []
    outcome = prepared.lookup()
    if outcome:
        trace.append(
            Event(
                0,
                "create_todo",
                "restored",
                0,
                call_id,
                attempt=0,
                operation_id=op.operation_id,
                record_id=outcome.record_id,
                policy=Policy.IDEMPOTENT_WRITE,
            )
        )
    else:
        execution = execute(
            Invocation(Policy.IDEMPOTENT_WRITE, 5, prepared.commit, prepared), monotonic() + 90
        )
        outcome = execution.outcome
        for i, item in enumerate(execution.attempts, 1):
            trace.append(
                Event(
                    0,
                    "create_todo",
                    item.status,
                    item.duration_ms,
                    call_id,
                    i,
                    operation_id=op.operation_id,
                    record_id=item.record_id,
                    policy=execution.policy,
                )
            )
    chain.append({"role": "tool", "tool_call_id": call_id, "content": outcome.content})
    if outcome.status != "ok":
        return Result(outcome.status, outcome.content, trace, chain)
    answer = "已从中断请求恢复。" + outcome.content
    chain.append({"role": "assistant", "content": answer})
    return Result("completed", answer, trace, chain)


def _confirm(todos: TodoTools, request: Submission, result: Result) -> None:
    listing = ""
    if result.status == "completed":
        # A fluent final answer cannot override a failed lookup or a live todo snapshot.
        outputs = {m["tool_call_id"]: m["content"] for m in result.messages if m["role"] == "tool"}
        for event in result.trace:
            if not event.call_id or event.status not in {"ok", "recovered", "restored"}:
                continue
            if event.source == "search" and outputs[event.call_id] == NO_MATCH:
                result.answer = (
                    "模拟制度库未找到匹配条目。请补充查询条件，后续依赖该结果的操作已停止。"
                )
            elif event.source == "list_todos":
                listing = outputs[event.call_id]
                result.answer = listing
            elif event.source == "create_todo":
                listing = ""  # An earlier snapshot no longer describes this session.
    if not request.operations:
        if result.status == "completed" and not listing and _RECEIPT_CLAIM.search(result.answer):
            _replace_final(result, "plan_error", "本轮未创建待办。请核对待办列表后再试。")
        return
    rows = [todos.store.lookup(todos.session_id, op) for op in request.operations.values()]
    saved = "、".join(receipt(row) for row in rows if row)
    if result.status == "completed":
        if len(rows) != max(1, len(todos.items)) or not all(rows):
            result.status = "conflict"
            result.answer = "清单未全部完成，请核对后只提交尚未创建的项目。"
        else:
            # Never echo an invented date, amount or ID from the final synthesis.
            result.answer = "待办已创建：" + saved
            if listing:
                result.answer += "\n" + listing
    if saved and result.status != "completed":
        result.answer = f"已保存待办 {saved}。{result.answer}"


def chat(
    store: Store,
    session_id: str,
    prompt: str,
    model: CompletionClient,
    *,
    handbook: Path = HANDBOOK,
    max_steps: int = 8,
    budget: Budget = DEFAULT_BUDGET,
    turn_id: str | None = None,
) -> Result:
    key = turn_id if turn_id is not None else uuid4().hex
    with store.turn(session_id) as lease:
        today = datetime.now(UTC).astimezone(timezone(timedelta(hours=8))).date()
        request = store.accept(session_id, lease, key, prompt, today)
        if request.status != "running":
            result = Result(
                request.status, request.answer or "", [Event(0, "request", "replayed", 0)], []
            )
        else:
            todos = TodoTools(store, session_id, lease, request.today, prompt, request)
            if request.pending is not None:
                result = _resume(todos, request)
            else:
                result = _run(todos, model, handbook, max_steps, budget)
            _confirm(todos, request, result)
        result.turn_id = key
        sid_ref = sha256(session_id.encode()).hexdigest()[:12]
        key_ref = sha256(key.encode()).hexdigest()[:12]
        result.trace = [
            replace(event, session_ref=sid_ref, turn_ref=key_ref) for event in result.trace
        ]
        # Commit the receipt and its original events together. Replays cannot replace them.
        uncertain = result.status == "unknown" and request.pending
        if request.status == "running" and not uncertain:
            history = result.messages.copy()
            if result.status == "completed":
                history[-1] = {**history[-1], "content": result.answer}
            store.save(
                session_id,
                lease,
                history,
                result.status,
                submission=request,
                answer=result.answer,
                trace=[asdict(event) for event in result.trace],
            )
        return result
