import json
from copy import deepcopy

import pytest

from app.llm import ModelError, TransientModelError
from app.runtime import run
from app.tools.calculator import CALCULATOR, CalculatorArgs
from app.tools.registry import Registry, Tool


def call(uid="c1", expr="(125+75)*38", name="calculator"):
    return {
        "id": uid,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps({"expression": expr})},
    }


def reply(text="", *calls, stop=None):
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = list(calls)
    return {
        "choices": [
            {"message": message, "finish_reason": stop or ("tool_calls" if calls else "stop")}
        ]
    }


class Script:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.inputs = []

    def __call__(self, messages, tools, timeout):
        assert tools and 0 < timeout <= 30
        self.inputs.append(deepcopy(messages))
        answer = next(self.responses)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def registry():
    return Registry(CALCULATOR)


def test_direct_answer_uses_no_tool_even_if_text_mentions_math(registry):
    model = Script(reply("它是一个计算器。"))
    result = run("计算器是什么？", model, registry)
    assert result.answer == "它是一个计算器。"
    assert [e.status for e in result.trace] == ["final"]
    assert len(model.inputs) == 1


def test_calls_override_provisional_text_and_feed_results_back(registry):
    model = Script(reply("我先计算。", call()), reply("总计 7600"))
    result = run("请计算", model, registry)
    assert result.answer == "总计 7600"
    assert len(model.inputs[0]) == 2
    assert [m["role"] for m in model.inputs[1]] == ["system", "user", "assistant", "tool"]
    assert model.inputs[1][-2]["content"] == "我先计算。"
    assert model.inputs[1][-1] == {"role": "tool", "tool_call_id": "c1", "content": "7600"}


def test_mixed_batch_preserves_call_order(registry):
    model = Script(reply("", call("x", name="absent"), call("y"), call("z", "2+3")), reply("完成"))
    result = run("测试", model, registry)
    outputs = model.inputs[1][-3:]
    assert [m["tool_call_id"] for m in outputs] == ["x", "y", "z"]
    assert outputs[0]["content"].startswith("Error:")
    assert [m["content"] for m in outputs[1:]] == ["7600", "5"]
    assert [e.status for e in result.trace][1:4] == ["unknown_tool", "ok", "ok"]


def test_model_can_correct_bad_arguments(registry):
    bad = call()
    bad["function"]["arguments"] = "{"
    model = Script(reply("", bad), reply("", call("b", "2+1")), reply("3"))
    result = run("测试", model, registry)
    assert model.inputs[1][-1]["content"].startswith("Error:")
    assert model.inputs[2][-1]["content"] == "3"
    assert [e.status for e in result.trace if e.call_id] == ["invalid_arguments", "ok"]


@pytest.mark.parametrize(
    "broken",
    [
        reply("", call(), stop="length"),
        reply("", call(), call("c1", "1+2")),
        reply("", call(), call(" ")),
        reply("", call(), stop="stop"),
        reply(""),
        {"choices": []},
    ],
)
def test_broken_batch_never_runs_or_enters_replayed_history(broken):
    writes = []
    spy = Tool("calculator", "spy", CalculatorArgs, lambda expression: writes.append(expression))
    model = Script(broken, reply("修复完成"))
    result = run("测试", model, Registry(spy))
    assert not writes
    assert result.status == "completed"
    assert all("tool_calls" not in m for m in model.inputs[1])
    assert sum(m["role"] == "user" for m in model.inputs[1]) == 1


def test_format_repair_is_bounded(registry):
    model = Script(reply(""), reply(""))
    assert run("测试", model, registry).status == "invalid_reply"
    assert len(model.inputs) == 2


def test_limit_checks_before_new_calls(registry):
    model = Script(*(reply("", call(str(i))) for i in range(3)))
    result = run("测试", model, registry, max_steps=3)
    assert result.status == "step_limit"
    assert len(model.inputs) == 3
    assert [e.call_id for e in result.trace if e.call_id] == ["0", "1"]


def test_reused_call_id_is_not_reexecuted(registry):
    model = Script(reply("", call()), reply("", call(expr="9*9")), reply("已停止"))
    result = run("测试", model, registry)
    assert [e.status for e in result.trace] == ["tool_calls", "ok", "reused_call_id", "final"]


def test_retry_after_tool_result_retries_model_only(registry, monkeypatch):
    monkeypatch.setattr("app.runtime.sleep", lambda _: None)
    model = Script(reply("", call()), TransientModelError("连接失败"), reply("7600"))
    result = run("测试", model, registry)
    assert model.inputs[1] == model.inputs[2]
    assert [e.status for e in result.trace] == ["tool_calls", "ok", "retry", "final"]
    assert (result.trace[-1].step, result.trace[-1].attempt) == (2, 2)


def test_auth_failure_stops_without_retry(registry):
    model = Script(ModelError("鉴权失败"))
    assert run("测试", model, registry).status == "model_error"
    assert len(model.inputs) == 1


def test_unexpected_tool_error_stops_batch_without_leaking():
    def broken(expression):
        raise RuntimeError("private diagnostic")

    tool = Tool("broken", "failure", CalculatorArgs, broken)
    model = Script(reply("", call(name="broken"), call("later")))
    result = run("测试", model, Registry(CALCULATOR, tool))
    assert result.status == "tool_error"
    assert [e.status for e in result.trace][-2:] == ["internal_error", "skipped_error"]
    assert [m["tool_call_id"] for m in result.messages[-2:]] == ["c1", "later"]
    assert "private diagnostic" not in repr(result)


def test_deadline_blocks_tools(registry, monkeypatch):
    now = [0]
    monkeypatch.setattr("app.runtime.monotonic", lambda: now[0])

    def slow(*_):
        now[0] = 2
        return reply("", call())

    result = run("测试", slow, registry, timeout=1)
    assert result.status == "timeout"
    assert result.trace[-1].status == "skipped_timeout"
