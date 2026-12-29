"""Opt-in P4 acceptance. Live loopback model, temporary SQLite, no external requests."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from app.chat import chat
from app.context import MEMORY_LABEL, Budget, estimate
from app.llm import ChatModel, ModelError, Settings
from app.storage import Memory, Store

LIMIT = 2800
FIRST = "我叫小陈。我的差旅总预算是 8000 元。请记住这个信息。"
DEDUCT = "请用计算器算一下，从我最初的差旅总预算中扣除 3500 元，还剩多少钱？"


class Observer(ChatModel):
    fail_selector = False

    def complete(self, messages, timeout, **options):
        name = options.get("response_format", {}).get("json_schema", {}).get("name", "execution")
        self.inputs.append((name, messages.copy(), options))
        if name == "memory" and self.fail_selector:
            raise ModelError("测试注入的摘要服务不可用")
        return super().complete(messages, timeout, **options)


@pytest.fixture
def model():
    settings = Settings.from_env()
    if not settings.local():
        pytest.fail("Loopback only")
    client = Observer(settings)
    yield client
    client.close()


@pytest.fixture
def db(tmp_path):
    db = Store(tmp_path / "p4.sqlite3")
    db.create("A")
    db.create("B")
    return db


def ask(db, model, question, tool=None, *, sid="A", **kwargs):
    model.inputs = []
    result = chat(db, sid, question, model, budget=Budget(limit=LIMIT, **kwargs))
    assert result.status == "completed", result.trace
    assert [(e.source, e.status) for e in result.trace if e.call_id] == (
        [(tool, "ok")] if tool else []
    )
    for name, messages, opts in model.inputs:
        assert estimate(messages, **opts) <= LIMIT
        if name == "memory":
            assert "tools" not in opts and question not in messages[1]["content"]
            continue
        assert sum(m["role"] == "user" and m["content"] == question for m in messages) == 1
        assert sum(str(m.get("content")).startswith(MEMORY_LABEL) for m in messages) <= 1
        calls = [c["id"] for m in messages for c in m.get("tool_calls", [])]
        assert calls == [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    print(question, result.answer)
    for e in result.trace:
        if e.source == "context":
            print(e.status, e.metrics, e.duration_ms)
    return result


def assert_debit(model, result, amount, balance):
    args = json.loads(result.messages[2]["tool_calls"][0]["function"]["arguments"])
    assert args["expression"].replace(" ", "").replace("−", "-") == f"{amount}-3500"
    assert result.messages[3]["content"] == str(balance) and str(balance) in result.answer
    messages = next(msg for _, msg, options in model.inputs if "tools" in options)
    assert messages[1]["role"] == "assistant" and messages[1]["content"].startswith(MEMORY_LABEL)
    assert str(amount) in messages[1]["content"]
    assert not any(str(amount) in str(m.get("content")) for m in messages[2:])


def test_rolling_memory_after_real_tool_calls(db, model):
    checkpoints = []
    tomorrow = (datetime.now(timezone(timedelta(hours=8))).date() + timedelta(days=1)).isoformat()
    for question, tool in [
        (FIRST, None),
        ("我准备面试后端开发岗位。", None),
        ("请搜索上海的住宿标准。", "search"),
        ("帮我创建一个待办，明天提交周报。", "create_todo"),
        ("我现在有哪些待办？", "list_todos"),
        (DEDUCT, "calculator"),
    ]:
        db = Store(db.path)
        old = db.memory("A")
        previous = db.history("A")
        result = ask(db, model, question, tool)
        assert db.history("A")[: len(previous)] == previous
        if tool == "create_todo":
            assert db.todos("A")[0]["due_date"] == tomorrow and tomorrow in result.answer
        for event in result.trace:
            if event.source == "context" and event.status == "compressed":
                stats = event.metrics
                assert stats["calls"] == 1 and stats["before_est"] > stats["after_est"]
                assert stats["previous"] == old.through < stats["through"] == db.memory("A").through
                assert stats["summary_input_tokens"] > 0
                checkpoints.append(stats["through"])
    assert len(checkpoints) >= 2 and len(db.todos("A")) == 1
    assert_debit(model, result, 8000, 4500)
    memory = db.memory("A")
    assert "8000" in memory.summary and tomorrow in memory.summary and "#1" in memory.summary
    assert len(db.history("A")) == len(previous) + 4
    assert "8000" in ask(Store(db.path), model, "我的差旅总预算是多少？").answer
    assert "小陈" in ask(db, model, "我叫什么？").answer
    ask(db, model, "你好", sid="B")
    assert db.memory("B") == Memory() and "小陈" not in str(model.inputs)


def seed(db, question, answer):
    with db.turn("A") as tid:
        db.save(
            "A",
            tid,
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
            "completed",
        )


def test_different_budget_after_long_history(db, model):
    # Synthetic history only. Selector, planner, expression and answer are all live.
    seed(db, "我的差旅总预算是 9300 元。请保留这笔经费记录。", "好的，已记下。")
    for city in ("苏州", "杭州", "合肥", "南京", "青岛", "天津", "西安", "武汉"):
        seed(db, f"我去过{city}，喜欢当地的建筑和博物馆。", "感谢分享这段经历。")
    result = ask(db, model, DEDUCT, "calculator", recent=1)
    assert any(e.status == "compressed" for e in result.trace)
    assert_debit(model, result, 9300, 5800)
    assert len(db.history("A")) == 22


def test_real_recall_after_injected_summary_failure(db, model):
    seed(db, "我叫小陈。", "你好，小陈。")
    with db.turn("A") as tid:
        db.advance("A", tid, 0, Memory("用户：我叫小陈。", 2))
    for topic in ("交通", "酒店", "报销", "项目", "会议"):
        seed(db, f"我要整理关于{topic}的资料。", "好的。")
    old = db.memory("A")
    raw = db.history("A")
    model.fail_selector = True
    result = ask(db, model, "我叫什么？", recent=0, trigger=0.3)
    assert [e.status for e in result.trace if e.source == "context"] == ["summary_error"]
    assert [name for name, _, _ in model.inputs] == ["plan", "memory", "execution"]
    assert "小陈" in result.answer and Store(db.path).memory("A") == old
    assert db.history("A")[: len(raw)] == raw
