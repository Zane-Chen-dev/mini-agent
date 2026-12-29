"""Bound tool waits. Only replay the already prepared invocation, never a model turn."""

import sqlite3
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Thread
from time import monotonic, sleep

from ..storage import Conflict
from .registry import Invocation, Outcome, Policy, PreparedWrite, Registry


@dataclass(frozen=True)
class Attempt:
    status: str
    duration_ms: int
    record_id: int | None = None


@dataclass(frozen=True)
class Execution:
    outcome: Outcome
    attempts: list[Attempt]
    policy: Policy | None = None
    operation_id: str | None = None


def _wait(action: Invocation, seconds: float) -> Outcome:
    # A timeout bounds waiting only. A worker could still finish a side effect.
    result: Future[Outcome] = Future()

    def worker() -> None:
        try:
            result.set_result(action.invoke())
        except BaseException as exc:
            result.set_exception(exc)

    Thread(target=worker, daemon=True, name="mini-agent-tool").start()
    return result.result(timeout=seconds)


def _temporary(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return isinstance(exc, sqlite3.OperationalError) and (
        getattr(exc, "sqlite_errorcode", 0) & 255
    ) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}


def dispatch(
    tools: Registry, name: str, arguments: str, chain: list[dict], deadline: float
) -> Execution:
    try:
        action = tools.prepare(name, arguments, chain)
    except Conflict:
        action = Outcome("conflict", "写入意图或参数与已登记的操作不一致，请确认后另行提交。")
    except Exception:
        action = Outcome("internal_error", "工具准备失败，未执行本次调用。")
    if isinstance(action, Outcome):
        return Execution(action, [Attempt(action.status, 0)])
    return execute(action, deadline)


def _reconcile(write: PreparedWrite) -> Outcome:
    """Read back a receipt without making another business attempt."""
    try:
        confirmed = write.lookup()
    except Conflict:
        return Outcome("conflict", "操作编号与原参数冲突，已保留原记录。")
    except Exception:
        confirmed = None
    return confirmed or Outcome("unknown", "待办写入结果未知，请先用原请求编号核对。")


def execute(action: Invocation, deadline: float) -> Execution:
    attempts = []
    write = action.write
    for n in (1, 2):
        start = monotonic()
        remaining = min(action.timeout, deadline - start)
        if remaining <= 0:
            outcome = Outcome("tool_timeout", "没有剩余执行时间。")
            if attempts and write is not None:
                # Scheduling delays can exhaust the deadline during retry backoff.
                # The first write is still uncertain. Do not archive a definitive failure.
                outcome = _reconcile(write)
                status = "recovered" if outcome.reused else outcome.status
                attempts[-1] = Attempt(status, attempts[-1].duration_ms, outcome.record_id)
            elif not attempts:
                attempts.append(Attempt("skipped_timeout", 0))
            break
        try:
            outcome = _wait(action, remaining)
        except Conflict:
            outcome = Outcome("conflict", "操作编号与原参数冲突，已保留原记录。")
        except Exception as exc:
            transient = _temporary(exc)
            safe = action.policy == Policy.READ_ONLY or (
                action.policy == Policy.IDEMPOTENT_WRITE and write is not None
            )
            if transient and safe and n == 1 and monotonic() + 0.05 < deadline:
                status = "timeout_retry" if isinstance(exc, TimeoutError) else "transient_retry"
                attempts.append(Attempt(status, round((monotonic() - start) * 1000)))
                sleep(0.05)
                continue
            if write is not None:
                outcome = _reconcile(write)
            elif transient and not safe:
                outcome = Outcome("unknown", "外部写入结果未知，已停止重试，请查询或人工确认。")
            elif transient:
                outcome = Outcome("tool_timeout", "读取工具暂不可用，已停止重试。")
            else:
                outcome = Outcome("internal_error", "工具内部异常，已停止执行。")
        status = "recovered" if outcome.reused else outcome.status
        attempts.append(Attempt(status, round((monotonic() - start) * 1000), outcome.record_id))
        break
    return Execution(outcome, attempts, action.policy, write.operation_id if write else None)
