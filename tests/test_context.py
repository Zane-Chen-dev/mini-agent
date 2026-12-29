"""P4: original protocol, bounded inference views and durable checkpoint invariants."""

import sqlite3
from copy import deepcopy
from dataclasses import asdict

import pytest

from app.__main__ import main
from app.chat import chat
from app.context import MEMORY_LABEL, TRUNCATED, Budget, Context, estimate, fit
from app.llm import MAX_OUTPUT, ContextLimit, ModelError
from app.storage import Memory, SessionError, Store


def text(value):
    message = {"role": "assistant", "content": value}
    return {"choices": [{"finish_reason": "stop", "message": message}]}


class Client:
    def __init__(self, selection=None):
        self.requests = []
        self.selection = selection

    def complete(self, messages, timeout, **kwargs):
        assert 0 < timeout <= 30
        name = kwargs.get("response_format", {}).get("json_schema", {}).get("name", "chat")
        self.requests.append((name, deepcopy(messages), kwargs))
        if name == "plan":
            return text('{"steps":["answer"]}')
        if name == "memory":
            assert "tools" not in kwargs
            if isinstance(self.selection, Exception):
                raise self.selection
            if self.selection is not None:
                return self.selection
            return text('{"keep":[1]}')
        return text("收到")


@pytest.fixture
def db(tmp_path):
    store = Store(tmp_path / "ctx.sqlite3")
    store.create("甲")
    store.create("乙")
    return store


def pair(user, reply="好的"):
    return [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]


def seed(db, messages, sid="甲", status="completed"):
    with db.turn(sid) as token:
        db.save(sid, token, messages, status)


def chain(tag):
    calls = [
        {"id": tag + n, "type": "function", "function": {"name": "calculator", "arguments": "{}"}}
        for n in ("one", "two")
    ]
    return [
        {"role": "user", "content": tag},
        {"role": "assistant", "content": None, "tool_calls": calls},
        *[{"role": "tool", "tool_call_id": c["id"], "content": "123"} for c in calls],
        {"role": "assistant", "content": "计算结束"},
    ]


def test_legacy_schema_migrates_once_without_touching_messages(tmp_path):
    path = tmp_path / "legacy.db"
    con = sqlite3.connect(path)
    with con:
        con.execute("""CREATE TABLE sessions (id TEXT PRIMARY KEY,created_at TEXT,
                     active_turn TEXT,busy_until INTEGER)""")
        con.execute("INSERT INTO sessions(id) VALUES ('old')")
    con.close()
    db = Store(path)
    assert db.memory("old") == Memory()
    seed(db, pair("保留"), sid="old")
    assert Store(path).history("old") == pair("保留")


def test_boundary_must_be_complete_owned_and_current(db):
    seed(db, chain("旧"))
    seed(db, pair("乙资料"), "乙")
    seed(db, pair("失败"), status="model_error")
    with db.turn("甲") as token:
        for n in [0, 1, 2, 3, 4, 7, 9, 10]:
            with pytest.raises(SessionError):
                db.advance("甲", token, 0, Memory("非法位置", n))
        db.advance("甲", token, 0, Memory("摘要", 5))
        with pytest.raises(SessionError):
            db.advance("甲", token, 0, Memory("重复", 5))
    assert db.memory("甲") == Memory("摘要", 5)
    assert db.memory("乙") == Memory()
    assert not db.uncovered("甲", 5)
    assert len(db.history("甲")) == 7


def test_rolling_two_cuts_only_new_complete_turns(db):
    seed(db, pair("我叫小李。预算为 7200 元。", "之前的原文" * 14))
    seed(db, pair("其他用户"), "乙")
    seed(db, chain("未覆盖"))
    client = Client()
    trace = []
    ctx = Context(client, Budget(limit=4000, trigger=0.30, recent=1), trace)
    with db.turn("甲") as token:
        first = ctx.recall(db, "甲", token, "当前问题", "系统", [], 30)
    assert first[1:] == chain("未覆盖")
    assert db.memory("甲").through == 2
    assert "7200" in first[0]["content"]
    seed(db, chain("最新"))
    with db.turn("甲") as token:
        second = ctx.recall(db, "甲", token, "当前问题", "系统", [], 30)
    assert db.memory("甲").through == 9
    assert second[1:] == chain("最新")
    assert second[0]["role"] == "assistant" and second[0]["content"].startswith(MEMORY_LABEL)
    assert str(second).count(MEMORY_LABEL.strip()) == 1
    assert "之前的原文" not in str(client.requests[1])
    assert "未覆盖" in str(client.requests[1]) and "最新" not in str(client.requests[1])
    assert "其他用户" not in str(client.requests)
    assert [e.status for e in trace] == ["compressed", "compressed"]
    assert all(
        e.metrics["calls"] == 1 and e.metrics["before_est"] > e.metrics["after_est"] for e in trace
    )
    assert len(db.history("甲")) == 12


def test_non_numeric_selection_and_pinned_facts_survive_restart(db, monkeypatch, capsys):
    seed(db, pair("我叫小吴。总金额 1250.50 元。#28 截止 2027-01-20。", "很长的回答" * 18))
    client = Client()
    result = chat(db, "甲", "还记得吗？", client, budget=Budget(trigger=0.01))
    assert result.status == "completed"
    assert [name for name, _, _ in client.requests] == ["plan", "memory", "chat"]
    summary = Store(db.path).memory("甲").summary
    assert all(s in summary for s in ["小吴", "1250.50", "#28", "2027-01-20"])
    assert "很长的回答" not in summary
    inputs = client.requests[-1][1]
    assert inputs[0]["role"] == "system" and inputs[1]["role"] == "assistant"
    assert [m["content"] for m in inputs if m["role"] == "user"] == ["还记得吗？"]
    assert len(db.history("甲")) == 4
    assert "小吴" not in str([asdict(e) for e in result.trace])
    monkeypatch.setattr("sys.argv", ["app", "--session", "甲", "--memory", "--db", str(db.path)])
    assert main() == 0
    assert "小吴" in capsys.readouterr().out


@pytest.mark.parametrize(
    "bad",
    [
        ModelError("内部敏感诊断"),
        text("no JSON"),
        text('{"keep":[0]}'),
        text('{"keep":[true]}'),
        text('{"keep":[1],"extra":"fake"}'),
        text('{"keep":[77]}'),
        text('{"keep":[]}'),
        {"choices": [{"finish_reason": "length", "message": {}}]},
    ],
)
def test_failed_summary_preserves_checkpoint_and_all_raw_rows(db, bad):
    seed(db, pair("最早的原文"))
    old = Memory("用户：预算 7000 元。", 2)
    with db.turn("甲") as token:
        db.advance("甲", token, 0, old)
    seed(db, chain("第一次"))
    seed(db, pair("最近发言"))
    raw = db.history("甲")
    model = Client(bad)
    result = chat(db, "甲", "现在的问题", model, budget=Budget(recent=1, trigger=0.1))
    assert result.status == "completed" and Store(db.path).memory("甲") == old
    assert db.history("甲") == raw + pair("现在的问题", "收到")
    assert [name for name, _, _ in model.requests] == ["plan", "memory", "chat"]
    latest = model.requests[-1][1]
    assert "7000" in str(latest) and "最近发言" in str(latest) and "第一次" not in str(latest)
    event = next(e for e in result.trace if e.source == "context")
    assert event.status in {"invalid_summary", "summary_error"}
    assert event.metrics["through"] == event.metrics["previous"] == 2
    assert "敏感" not in str(result.trace)


def test_budget_reserves_output_and_counts_tool_schema():
    b = Budget(window=3000)
    assert b.available == 3000 - MAX_OUTPUT
    assert Budget(limit=2200).available == 2200
    with pytest.raises(ValueError):
        Budget(window=MAX_OUTPUT)
    assert estimate([], tools=[{"name": "calculator"}]) > estimate([])


def test_hard_limit_no_transport_even_for_planner(db):
    client = Client()
    result = chat(db, "甲", "你" * 3000, client)
    assert result.status == "context_limit" and not client.requests
    assert len(db.history("甲")) == 1 and db.uncovered("甲", 0) == []


def test_oversize_tool_shortens_view_only_and_keeps_each_pair():
    chain_messages = chain("本轮")[:-1]
    chain_messages[2]["content"] = "非常长的工具返回" * 500
    original = deepcopy(chain_messages)
    trimmed = fit(chain_messages, 800)
    assert estimate(trimmed) <= 800 and trimmed[2]["content"].endswith(TRUNCATED)
    assert [m["tool_call_id"] for m in trimmed[2:]] == [c["id"] for c in trimmed[1]["tool_calls"]]
    assert chain_messages == original
    with pytest.raises(ContextLimit):
        fit(chain_messages, 200)


def test_current_execution_chain_protected_and_history_dropped_as_units():
    system = {"role": "system", "content": "系统指令"}
    messages = [system, *chain("历史"), *chain("当前")[:-1]]
    trimmed = fit(messages, estimate([system, *chain("当前")[:-1]]))
    assert trimmed == [system, *chain("当前")[:-1]]


def test_no_compression_until_threshold_and_no_foreign_or_failed_history(db):
    for i in range(6):
        seed(db, pair(f"第{i}轮"))
    seed(db, pair("秘密"), "乙")
    seed(db, pair("失败输入"), status="timeout")
    model = Client()
    chat(db, "甲", "最后一问", model)
    assert [name for name, _, _ in model.requests] == ["plan", "chat"]
    latest = str(model.requests[-1][1])
    assert "第0轮" in latest and "失败输入" not in latest and "秘密" not in latest


def test_unsummarizable_turn_does_not_skip_data_or_call_forever(db):
    seed(db, pair("特别长的用户消息" * 600))
    client = Client()
    result = chat(db, "甲", "简短问题", client, budget=Budget(limit=2400))
    assert result.status == "completed"
    assert [name for name, _, _ in client.requests] == ["plan", "chat"]
    assert [e.status for e in result.trace if e.source == "context"] == ["skipped_limit", "trimmed"]
    assert db.memory("甲") == Memory()
    assert len(db.history("甲")[0]["content"]) > 4000


def test_all_protected_facts_must_fit_or_checkpoint_stays_unchanged(db):
    seed(db, pair("费用为 2500 元。", "多余内容" * 50))
    result = chat(db, "甲", "继续", Client(), budget=Budget(trigger=0.01, summary=10))
    assert db.memory("甲") == Memory()
    assert any(e.status == "invalid_summary" for e in result.trace)
