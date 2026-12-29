"""Scripted model responses for the integration boundary. SQLite and tools are real."""

import json
from copy import deepcopy

import pytest

from app.chat import chat
from app.llm import ModelError
from app.storage import Store


def text(content):
    return {
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]
    }


def plan(*steps):
    return text(json.dumps({"steps": steps}))


def call(tool, **args):
    function = {"name": tool, "arguments": json.dumps(args, ensure_ascii=False)}
    obj = {"id": "id-" + tool, "type": "function", "function": function}
    msg = {"role": "assistant", "tool_calls": [obj]}
    return {"choices": [{"finish_reason": "tool_calls", "message": msg}]}


class Script:
    def __init__(self, *replies):
        self.requests = []
        self.replies = iter(replies)

    def complete(self, messages, timeout, **kwargs):
        assert 0 < timeout <= 30
        self.requests.append((deepcopy(messages), kwargs))
        value = next(self.replies)
        if isinstance(value, Exception):
            raise value
        return value


@pytest.fixture()
def db(tmp_path):
    store = Store(tmp_path / "chat.sqlite")
    store.create("a")
    store.create("b")
    return store


def test_new_turn_sees_previous_actions_only_in_its_session(db):
    first = Script(plan("search"), call("search", query="上海住宿"), text("每日550元"))
    chat(db, "a", "上海住宿?", first)
    chat(db, "b", "我叫李华", Script(plan("answer"), text("你好李华")))
    second = Script(plan("calculator"), call("calculator", expression="550*3"), text("1650"))
    result = chat(Store(db.path), "a", "三天总价?", second)
    assert result.answer == "1650"
    messages = second.requests[1][0]
    assert [m["role"] for m in messages[:-1]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert messages[3]["tool_call_id"] == messages[2]["tool_calls"][0]["id"]
    assert "550" in messages[3]["content"]
    assert sum(m.get("content") == "三天总价?" for m in messages) == 1
    assert "李华" not in str(second.requests)
    assert [m["role"] for m in db.history("a")] == ["user", "assistant", "tool", "assistant"] * 2


def test_miss_stops_dependent_actions(db):
    model = Script(
        plan("search", "calculator", "create_todo"),
        call("search", query="深圳住宿"),
        text("未找到"),
    )
    result = chat(db, "a", "查深圳住宿预算并创建待办", model)
    assert not db.todos("a")
    assert [e.source for e in result.trace if e.call_id] == ["search"]


@pytest.mark.parametrize("prompt", ["不要创建待办", "我有哪些待办？", "记住我叫小陈", "你好"])
def test_explicit_write_veto(db, prompt):
    result = chat(db, "a", prompt, Script(plan("create_todo")))
    assert result.status == "plan_error" and not db.todos("a")


@pytest.mark.parametrize("malformed", [text("oops"), plan("shell"), plan(), plan({"x": "y"})])
def test_bad_plan(db, malformed):
    result = chat(db, "a", "你好", Script(malformed))
    assert result.status == "plan_error" and not db.todos("a")


def test_final_cannot_inject_an_unplanned_write(db):
    bad = call("create_todo", title="不允许的待办")
    result = chat(db, "a", "查看待办", Script(plan("answer"), bad, bad))
    assert result.status == "invalid_reply" and not db.todos("a")


def test_summary_failure_returns_receipt_and_live_query(db):
    model = Script(
        plan("create_todo"), call("create_todo", title="提交周报"), ModelError("服务不可用")
    )
    result = chat(db, "a", "创建一条周报待办", model)
    assert result.status == "model_error" and "#1" in result.answer
    assert len(db.todos("a")) == 1
    assert not db.history("a", recent=4)
    query = Script(plan("list_todos"), call("list_todos"), text("提交周报"))
    chat(Store(db.path), "a", "待办有哪些？", query)
    assert "提交周报" in query.requests[-1][0][-2]["content"]
    assert len(db.todos("a")) == 1


def test_premature_write_is_rejected_and_excluded_from_replay(db):
    model = Script(plan("create_todo", "calculator"))
    result = chat(db, "a", "算完预算再创建待办", model)
    assert result.status == "plan_error" and not db.todos("a")
    assert db.history("a") == [{"role": "user", "content": "算完预算再创建待办"}]
    assert db.history("a", recent=4) == []


def test_error_stops_write(db):
    model = Script(
        plan("calculator", "create_todo"),
        call("calculator", expression="5/0"),
        text("除数不能为零。"),
    )
    result = chat(db, "a", "算完 5/0 再创建待办", model)
    assert [e.status for e in result.trace if e.call_id] == ["input_error"]
    assert "Division by zero" in model.requests[-1][0][-2]["content"]
    assert not db.todos("a")


def test_state_is_fresh_when_a_new_todo_appears(db):
    model = Script(plan("list_todos"), call("list_todos"), text("空"))
    chat(db, "a", "查看待办", model)
    with db.turn("a") as external:
        db.add_todo("a", external, "new", "新任务", None, None)
    model = Script(plan("list_todos"), call("list_todos"), text("新任务"))
    result = chat(db, "a", "查看待办", model)
    assert "新任务" in result.messages[3]["content"]
    assert "没有待办" not in str(model.requests)
