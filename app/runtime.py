"""One user task. All model decisions and tool dispatch happen here."""

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic, sleep

from .llm import (
    ContextLimit,
    Decision,
    InvalidReply,
    Message,
    ModelError,
    TransientModelError,
    parse_reply,
)
from .tools.executor import dispatch
from .tools.registry import Outcome, Registry

SYSTEM_PROMPT = (
    "You are a Chinese assistant. For greetings and non-math questions, reply directly in Chinese. "
    "For ANY arithmetic request, always call the calculator tool first. Never do arithmetic "
    "yourself. Copy the full expression exactly with all parentheses, e.g. (8+3)×2 becomes "
    "(8+3)*2. After receiving a tool result, report its value in Chinese without calling again. "
    "When arguments are invalid, fix them once."
)

type Model = Callable[[list[Message], list[Message], float], Message]


@dataclass(frozen=True)
class Event:
    step: int
    source: str
    status: str
    duration_ms: int
    call_id: str | None = None
    attempt: int = 1
    metrics: dict[str, int] | None = None
    operation_id: str | None = None
    record_id: int | None = None
    policy: str | None = None
    session_ref: str | None = None
    turn_ref: str | None = None


@dataclass
class Result:
    status: str
    answer: str
    trace: list[Event]
    messages: list[Message]
    turn_id: str | None = None


def elapsed(start: float) -> int:
    return round((monotonic() - start) * 1000)


def _decide(
    model: Model,
    tools: Registry,
    messages: list[Message],
    seen: set[str],
    step: int,
    deadline: float,
    trace: list[Event],
) -> Decision:
    for attempt in (1, 2):
        start = monotonic()
        if start >= deadline:
            raise TimeoutError
        try:
            reply = model(messages.copy(), tools.schemas(), min(30.0, deadline - start))
            decision = parse_reply(reply)
            if any(c.id in seen for c in decision.calls):
                raise InvalidReply("reused_call_id")
        except ModelError as exc:
            retry = isinstance(exc, TransientModelError) and attempt == 1
            trace.append(
                Event(step, "model", "retry" if retry else "error", elapsed(start), attempt=attempt)
            )
            if not retry:
                raise
            sleep(min(0.25, max(0, deadline - monotonic())))
        except InvalidReply as exc:
            trace.append(Event(step, "model", str(exc), elapsed(start), attempt=attempt))
            raise
        else:
            status = "tool_calls" if decision.calls else "final"
            trace.append(Event(step, "model", status, elapsed(start), attempt=attempt))
            return decision
    raise AssertionError("unreachable")


def _execute_batch(
    decision: Decision,
    tools: Registry,
    messages: list[Message],
    step: int,
    deadline: float,
    trace: list[Event],
) -> Outcome | None:
    """Every accepted call receives exactly one result, even if this batch stops."""
    messages.append(
        {
            "role": "assistant",
            "content": decision.text or None,
            "tool_calls": [call.model_dump() for call in decision.calls],
        }
    )
    failure = None
    for call in decision.calls:
        started = monotonic()
        fn = call.function
        if started >= deadline or failure:
            status = "skipped_error" if failure else "skipped_timeout"
            trace.append(Event(step, fn.name, status, 0, call.id))
            content = "Not executed: batch stopped."
        else:
            execution = dispatch(tools, fn.name, fn.arguments, messages, deadline)
            outcome = execution.outcome
            for n, item in enumerate(execution.attempts, 1):
                trace.append(
                    Event(
                        step,
                        fn.name,
                        item.status,
                        item.duration_ms,
                        call.id,
                        n,
                        operation_id=execution.operation_id,
                        record_id=item.record_id,
                        policy=execution.policy,
                    )
                )
            if outcome.status not in {"ok", "unknown_tool", "invalid_arguments", "input_error"}:
                failure = outcome
            content = outcome.content if outcome.status == "ok" else f"Error: {outcome.content}"
        messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
    return failure


def run(
    prompt: str,
    model: Model,
    tools: Registry,
    *,
    max_steps: int = 8,
    timeout: float = 90,
    instructions: str = SYSTEM_PROMPT,
    history: list[Message] | None = None,
    trace: list[Event] | None = None,
) -> Result:
    if not prompt.strip() or max_steps < 1 or timeout <= 0:
        raise ValueError("需要非空输入和正数预算。")
    messages: list[Message] = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": prompt},
    ]
    if trace is None:
        trace = []
    deadline = monotonic() + timeout
    repaired = False
    seen: set[str] = set()

    for step in range(1, max_steps + 1):
        try:
            # Replay history for inference only. Return only this turn for persistence.
            inputs = [messages[0], *(history or []), *messages[1:]]
            decision = _decide(model, tools, inputs, seen, step, deadline, trace)
        except TimeoutError:
            return Result("timeout", "已达到任务时间上限。", trace, messages)
        except ContextLimit as exc:
            return Result("context_limit", str(exc), trace, messages)
        except ModelError as exc:
            return Result("model_error", str(exc), trace, messages)
        except InvalidReply:
            if repaired or step == max_steps:
                return Result("invalid_reply", "模型响应不完整，本批未执行。", trace, messages)
            repaired = True
            messages.append(
                {
                    "role": "system",
                    "content": "The last response was incomplete. No calls from it ran. "
                    "Return a complete answer or valid tool calls with unique IDs.",
                }
            )
            continue

        if not decision.calls:
            messages.append({"role": "assistant", "content": decision.text})
            return Result("completed", decision.text, trace, messages)

        if step == max_steps:
            return Result("step_limit", "已达到决策上限，最后一批工具未执行。", trace, messages)

        seen.update(c.id for c in decision.calls)
        failure = _execute_batch(decision, tools, messages, step, deadline, trace)
        if failure:
            status = "tool_error" if failure.status == "internal_error" else failure.status
            return Result(status, failure.content, trace, messages)

    raise AssertionError("unreachable")
