"""P7 checks at the registry, model and storage boundaries."""

import json

import pytest
from pydantic import BaseModel

from app.chat import chat
from app.planning import TaskModel, choose_actions
from app.runtime import run
from app.storage import Store
from app.tools.executor import execute
from app.tools.registry import Invocation, Outcome, Policy, PreparedWrite, Registry, Tool
from tests.test_chat import Script, call, plan, text


@pytest.fixture
def db(tmp_path):
    store = Store(tmp_path / "review.db")
    store.create("review")
    return store


def test_new_schema_is_visible_during_planning_and_execution():
    class Lookup(BaseModel):
        branch: str
        days: int = 1

    extra = Tool(
        "stock",
        "Check the inventory for a branch",
        Lookup,
        lambda branch, days: f"{branch}/{days}",
        Policy.READ_ONLY,
    )
    registry = Registry(extra)
    script = Script(plan("stock"), call("stock", branch="A"), text("A/1"))
    steps = choose_actions(script, "查分店库存", registry.schemas())
    result = run("查分店库存", TaskModel(script, steps), registry)
    assert result.status == "completed"
    catalog = script.requests[0][0][0]["content"]
    assert f"- stock: {extra.description}" in catalog
    plan_schema = script.requests[0][1]["response_format"]["json_schema"]["schema"]
    assert plan_schema["properties"]["steps"]["items"]["enum"] == ["answer", "stock"]
    assert script.requests[1][1]["tools"] == [extra.schema()]
    assert extra.schema()["function"]["parameters"]["required"] == ["branch"]
    assert script.requests[2][0][-2]["content"] == "A/1"


@pytest.mark.parametrize(
    "question",
    [
        "怎样创建一个待办？",
        "如果我说“创建待办：交材料”，你会怎么操作？请只解释。",
        "请举例说明创建待办的参数。",
        "How do I create a todo?",
        "先不要创建任何待办，告诉我怎么添加待办。",
    ],
)
def test_describing_a_write_does_not_authorize_it(db, question):
    model = Script(plan("create_todo"))
    result = chat(db, "review", question, model)
    assert result.status == "plan_error" and not db.todos("review")
    assert len(model.requests) == 1 and not any(e.call_id for e in result.trace)


def test_empty_search_overrides_invented_price_in_answer_replay_and_history(db):
    prompt = "查南京住宿费用，算五天预算并创建待办"
    model = Script(
        plan("search", "calculator", "create_todo"),
        call("search", query="南京住宿"),
        text("每晚150元，已创建待办。"),
    )
    result = chat(db, "review", prompt, model, turn_id="missing")
    assert [e.source for e in result.trace if e.call_id] == ["search"]
    assert "未找到" in result.answer and "150" not in result.answer and not db.todos("review")
    assert "150" in result.messages[-1]["content"]  # raw completion kept for inspection
    assert result.answer == db.history("review")[-1]["content"]
    assert chat(db, "review", prompt, Script(), turn_id="missing").answer == result.answer


def test_list_returns_only_authoritative_data(db):
    model = Script(plan("list_todos"), call("list_todos"), text("#5 不存在的待办"))
    r = chat(db, "review", "待办有哪些？", model)
    assert r.answer == db.history("review")[-1]["content"] == "当前会话没有待办。"


@pytest.mark.parametrize("list_first", [False, True])
def test_only_post_write_snapshot_is_shown_with_receipt(db, list_first):
    steps = ["create_todo", "list_todos"]
    calls = [call("create_todo", title="写周报"), call("list_todos")]
    if list_first:
        steps.reverse()
        calls.reverse()
    model = Script(plan(*steps), *calls, text("错误的总结"))
    result = chat(db, "review", "查看待办和创建待办写周报", model)
    assert "没有待办" not in result.answer and "#1 写周报" in result.answer
    assert ("最新在前" in result.answer) == (not list_first)


def batch():
    response = call("calculator", expression="17*19")
    second = call("calculator", expression="24*13")["choices"][0]["message"]["tool_calls"][0]
    second["id"] = "second"
    response["choices"][0]["message"]["tool_calls"].append(second)
    return response


def test_independent_calculations_are_paired_before_summary(db):
    script = Script(plan("calculator"), batch(), text("323，312"))
    result = chat(db, "review", "算两道独立算式", script)
    answers = [
        (m["tool_call_id"], m["content"]) for m in script.requests[-1][0] if m["role"] == "tool"
    ]
    assert result.status == "completed" and answers == [("id-calculator", "323"), ("second", "312")]


def test_batch_does_not_bypass_a_dependent_step(db):
    script = Script(plan("calculator", "create_todo"), batch(), batch())
    result = chat(db, "review", "算完再创建待办", script)
    assert result.status == "invalid_reply" and not any(e.call_id for e in result.trace)
    assert not db.todos("review")


def test_malformed_plan_with_unexpected_fields_never_runs(db):
    model = Script(text(json.dumps({"steps": ["create_todo"], "unexpected": True})))
    result = chat(db, "review", "帮我创建待办", model)
    assert result.status == "plan_error" and not db.todos("review")


@pytest.mark.parametrize("committed", [False, True])
def test_deadline_expires_while_waiting_to_retry_a_write(monkeypatch, committed):
    clock = [0.0]
    attempts = []
    monkeypatch.setattr("app.tools.executor.monotonic", lambda: clock[0])

    def delayed_wakeup(_):
        clock[0] = 2.0

    monkeypatch.setattr("app.tools.executor.sleep", delayed_wakeup)

    def commit():
        attempts.append("write")
        raise TimeoutError

    receipt = Outcome("ok", "已确认", 1, True) if committed else None
    write = PreparedWrite("operation", commit, lambda: receipt)
    result = execute(Invocation(Policy.IDEMPOTENT_WRITE, 1, commit, write), deadline=1)
    assert attempts == ["write"] and len(result.attempts) == 1
    assert result.attempts[0].status == ("recovered" if committed else "unknown")
    assert result.outcome.status == ("ok" if committed else "unknown")
