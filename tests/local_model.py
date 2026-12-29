"""Opt-in local inference checks. Excluded from pytest's default discovery."""

import json
import re

import pytest

from app.llm import ChatModel, Settings
from app.runtime import run
from app.tools.calculator import CALCULATOR
from app.tools.registry import Registry


@pytest.fixture(scope="module")
def local_model():
    settings = Settings.from_env()
    if not settings.local():
        pytest.fail("This suite is restricted to loopback servers.")
    model = ChatModel(settings)
    yield model
    model.close()


@pytest.mark.parametrize("prompt", ["你好", "早上好，能和我打个招呼吗？"])
def test_direct(local_model, prompt):
    result = run(prompt, local_model, Registry(CALCULATOR))
    assert result.status == "completed" and result.answer
    assert [e.status for e in result.trace] == ["final"]


@pytest.mark.parametrize(
    ("prompt", "expression", "expected"),
    [
        ("请用计算器计算 (125+75)×38。", "(125+75)*38", "7600"),
        ("帮我算一下 (73-29)*17", "(73-29)*17", "748"),
        ("387×629 等于多少？", "387*629", "243423"),
        ("计算 56421/3", "56421/3", "18807"),
        ("请用计算器算一下 0.1 + 0.2", "0.1+0.2", "0.3"),
        ("用计算器算 17 × (84 - 32)", "17*(84-32)", "884"),
        ("帮我计算 239*47", "239*47", "11233"),
    ],
)
def test_calculation(local_model, prompt, expression, expected):
    result = run(prompt, local_model, Registry(CALCULATOR))
    assert [e.status for e in result.trace] == ["tool_calls", "ok", "final"]
    call = result.messages[2]["tool_calls"][0]
    assert call["function"]["name"] == "calculator"
    original = json.loads(call["function"]["arguments"])["expression"]
    assert original.translate(str.maketrans("×÷（）", "*/()", " ")) == expression
    assert result.messages[3] == {"role": "tool", "tool_call_id": call["id"], "content": expected}
    assert re.search(r"(?<![\d.])" + re.escape(expected) + r"(?![\d.])", result.answer)


def test_zero_division(local_model):
    result = run("用计算器算一下 5 / 0", local_model, Registry(CALCULATOR))
    assert [e.status for e in result.trace] == ["tool_calls", "input_error", "final"]
    assert "Division by zero" in result.messages[3]["content"]
    assert any(
        word in result.answer for word in ("除数", "未定义", "无定义", "不能为零", "undefined")
    )
