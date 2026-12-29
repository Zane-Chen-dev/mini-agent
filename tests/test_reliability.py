"""P5 fault matrix with real SQLite and controlled model replies."""

import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from datetime import date
from threading import Barrier, Event
from time import monotonic

import httpx
import pytest

from app.api import create_app
from app.chat import chat
from app.llm import TransientModelError
from app.runtime import run
from app.storage import Conflict, Operation, SessionError, Store
from app.tools.calculator import CalculatorArgs
from app.tools.executor import dispatch
from app.tools.registry import Policy, Registry, Tool
from app.tools.todo import TodoTools
from tests.test_chat import Script, call, plan, text

PROMPT = "创建一条提交周报的待办"


@pytest.fixture
def db(tmp_path):
    db = Store(tmp_path / "test.db")
    db.create("甲")
    db.create("乙")
    return db


def create(cid="one", title="提交周报", **params):
    result = call("create_todo", title=title, **params)
    result["choices"][0]["message"]["tool_calls"][0]["id"] = cid
    return result


def write_model():
    return Script(plan("create_todo"), create(), text("已保存"))


def records(db, table):
    assert table in ("requests", "todos", "messages")
    with closing(sqlite3.connect(db.path)) as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(f"SELECT * FROM {table}")]


def test_i01_i05_exact_retry_and_conflict(db):
    with db.turn("甲") as lease:

        def insert():
            return db.add_todo("甲", lease, "op", "周报", None, "2027-01-02")

        first = insert()
        again = insert()
        assert not first.reused and again.reused and first.row == again.row
        for title, desc, due in [
            ("合同", None, "2027-01-02"),
            ("周报", "补充", "2027-01-02"),
            ("周报", None, "2027-01-03"),
        ]:
            with pytest.raises(Conflict):
                db.add_todo("甲", lease, "op", title, desc, due)
    assert db.todos("甲") == [first.row]
    with db.turn("乙") as lease:
        other = db.add_todo("乙", lease, "op", "独立", None, None)
    assert not other.reused and other.row["id"] != first.row["id"]


def test_i02_simultaneous_attempts(db):
    barrier = Barrier(6)
    with db.turn("甲") as token, ThreadPoolExecutor(max_workers=6) as workers:

        def contender(_):
            barrier.wait(timeout=10)
            return db.add_todo("甲", token, "same", "待办", None, None)

        results = list(workers.map(contender, range(6)))
    assert sum(r.reused for r in results) == 5
    assert {r.row["id"] for r in results} == {1}
    assert len(db.todos("甲")) == 1


def test_i03_after_commit(db, monkeypatch):
    real = db.add_todo
    calls = []

    def drop_reply(*args):
        checkpoint = json.loads(records(db, "requests")[0]["checkpoint"])
        assert checkpoint["operations"]["single"]["operation_id"] == args[2]
        row = real(*args)
        calls.append((row.row["id"], row.reused))
        if len(calls) == 1:
            raise TimeoutError("private diagnostic")
        return row

    monkeypatch.setattr(db, "add_todo", drop_reply)
    r = chat(db, "甲", PROMPT, write_model(), turn_id="stable")
    assert calls == [(1, False), (1, True)]
    events = [e for e in r.trace if e.call_id]
    assert [(e.attempt, e.status) for e in events] == [(1, "timeout_retry"), (2, "recovered")]
    assert (
        events[0].operation_id == events[1].operation_id == records(db, "todos")[0]["operation_id"]
    )
    assert events[1].record_id == 1
    assert len([m for m in r.messages if m["role"] == "tool"]) == 1
    log = json.dumps([asdict(e) for e in r.trace], ensure_ascii=False)
    assert all(k not in log for k in ["private diagnostic", "周报", "stable", "甲"])
    assert all(e.session_ref and e.turn_ref for e in r.trace)


def test_both_replies_lost_lookup_without_third_attempt(db, monkeypatch):
    add = db.add_todo
    calls = []

    def drop(*args):
        calls.append(add(*args).row["id"])
        raise TimeoutError

    monkeypatch.setattr(db, "add_todo", drop)
    result = chat(db, "甲", PROMPT, write_model())
    assert result.status == "completed" and calls == [1, 1]
    assert [e.status for e in result.trace if e.call_id] == ["timeout_retry", "recovered"]


def test_i04_no_uncommitted_write_and_safe_resume(db, monkeypatch):
    insert = db._insert
    tries = []

    def fail_before_commit(conn, sid, op):
        result = insert(conn, sid, op)
        assert not result.reused and conn.in_transaction
        tries.append(op.operation_id)
        raise TimeoutError

    monkeypatch.setattr(db, "_insert", fail_before_commit)
    failed = chat(db, "甲", PROMPT, write_model(), turn_id="t")
    assert failed.status == "unknown" and len(tries) == 2 and len(set(tries)) == 1
    assert db.todos("甲") == [] and not db.history("甲")
    assert records(db, "requests")[0]["status"] == "running"
    result = chat(Store(db.path), "甲", PROMPT, Script(), turn_id="t")
    assert result.status == "completed" and records(db, "todos")[0]["operation_id"] == tries[0]
    assert len(db.history("甲")) == 4


def test_i06_replay_and_new_explicit_request(db):
    first = chat(db, "甲", PROMPT, write_model(), turn_id="t1")
    repeat = chat(Store(db.path), "甲", PROMPT, Script(), turn_id="t1")
    assert repeat.answer == first.answer and repeat.trace[0].status == "replayed"
    assert len(db.history("甲")) == 4
    with pytest.raises(Conflict):
        chat(db, "甲", "输入不同", Script(), turn_id="t1")
    chat(db, "甲", "请再" + PROMPT, write_model(), turn_id="t2")
    chat(db, "乙", PROMPT, write_model(), turn_id="t1")
    assert len(db.todos("甲")) == 2 and len(db.todos("乙")) == 1
    assert len({row["operation_id"] for row in records(db, "todos")}) == 3


@pytest.mark.parametrize("title", ["提交周报", "申请报销"])
def test_i07_new_call_id_never_creates_a_second_single_item(db, title):
    model = Script(plan("create_todo"), create("call-a"), create("call-b", title), text("完成"))
    result = chat(db, "甲", PROMPT, model)
    events = [e for e in result.trace if e.call_id]
    assert [e.call_id for e in events] == ["call-a", "call-b"]
    assert len(db.todos("甲")) == 1
    if title == "提交周报":
        assert result.status == "completed" and events[1].status == "recovered"
        assert events[0].operation_id == events[1].operation_id
        assert [m["tool_call_id"] for m in result.messages if m["role"] == "tool"] == [
            "call-a",
            "call-b",
        ]
    else:
        assert result.status == "conflict" and "确认" in result.answer and "#1" in result.answer


def test_two_explicit_items_mapped_by_title_not_generation_order(db):
    prompt = "创建以下两个待办：\n- 提交合同\n- 核对发票"
    model = Script(
        plan("create_todo"), create("x", "核对发票"), create("y", "提交合同"), text("完成")
    )
    r = chat(db, "甲", prompt, model, turn_id="list")
    assert r.status == "completed" and len(db.todos("甲")) == 2
    ops = json.loads(records(db, "requests")[0]["checkpoint"])["operations"]
    assert set(ops) == {"提交合同", "核对发票"}
    assert all(
        ops[row["title"]]["operation_id"] == row["operation_id"] for row in records(db, "todos")
    )
    assert chat(db, "甲", prompt, Script(), turn_id="list").answer == r.answer


def test_duplicate_identical_bullets_need_confirmation(db):
    r = chat(db, "甲", "创建待办\n- 提交合同\n- 提交合同", Script(plan("create_todo")))
    assert r.status == "plan_error" and "确认" in r.answer and not db.todos("甲")


@pytest.mark.parametrize("interrupted", [1, 2])
def test_list_recovery_only_finishes_durable_items(db, monkeypatch, interrupted):
    prompt = "创建以下两个待办：\n- 提交合同\n- 核对发票"
    add = db.add_todo

    class WorkerStopped(BaseException):
        pass

    def stop_after_commit(*args):
        saved = add(*args)
        if saved.row["id"] == interrupted:
            raise WorkerStopped
        return saved

    monkeypatch.setattr(db, "add_todo", stop_after_commit)
    model = Script(plan("create_todo"), create("first", "核对发票"), create("next", "提交合同"))
    with pytest.raises(WorkerStopped):
        chat(db, "甲", prompt, model, turn_id="list")
    snapshot = db.todos("甲")
    assert len(snapshot) == interrupted and not db.history("甲")
    resumed = chat(Store(db.path), "甲", prompt, Script(), turn_id="list")
    assert resumed.trace[0].status == "restored" and db.todos("甲") == snapshot
    assert all(f"#{row['id']} {row['title']}" in resumed.answer for row in snapshot)
    if interrupted == 1:
        assert resumed.status == "conflict" and "未全部完成" in resumed.answer
    else:
        assert resumed.status == "completed"
    assert [m["tool_call_id"] for m in db.history("甲") if m["role"] == "tool"] == [
        "first",
        "next",
    ][:interrupted]
    assert chat(db, "甲", prompt, Script(), turn_id="list").answer == resumed.answer
    assert db.todos("甲") == snapshot


def test_i08_external_ambiguous_timeout_is_terminal():
    writes = []

    def send(expression):
        writes.append(expression)
        raise TimeoutError("secret")

    registry = Registry(Tool("external", "stub", CalculatorArgs, send, Policy.NON_IDEMPOTENT_WRITE))
    result = run("test", lambda *_: call("external", expression="42"), registry)
    assert writes == ["42"] and result.status == "unknown"
    assert "未知" in result.answer and "secret" not in repr(result)
    assert len([e for e in result.trace if e.call_id]) == 1


def test_real_wait_timeout_then_success_read_only():
    released = Event()
    attempts = []

    def read(expression):
        attempts.append(expression)
        if len(attempts) == 1:
            released.wait(3)
        return "done"

    tools = Registry(Tool("read", "read", CalculatorArgs, read, Policy.READ_ONLY, timeout=0.08))
    try:
        result = dispatch(tools, "read", '{"expression":"1"}', [], monotonic() + 2)
        assert len(attempts) == 2 and result.outcome.content == "done"
        assert [x.status for x in result.attempts] == ["timeout_retry", "ok"]
    finally:
        released.set()


def test_retry_respects_task_budget(monkeypatch):
    now = monotonic()
    monkeypatch.setattr("app.tools.executor.monotonic", lambda: now)
    attempts = []

    def fail(expression):
        attempts.append(expression)
        raise TimeoutError

    registry = Registry(Tool("read", "read", CalculatorArgs, fail, Policy.READ_ONLY))
    result = dispatch(registry, "read", '{"expression":"1"}', [], now + 0.04)
    assert result.outcome.status == "tool_timeout" and len(attempts) == 1


def test_expired_worker_cannot_write_after_request_finishes(db, monkeypatch):
    released, finished = Event(), Event()
    late = []
    original = db.add_todo
    definitions = TodoTools.definitions
    attempts = []

    def shorter(self):
        write, read = definitions(self)
        return replace(write, timeout=0.2), read

    def delay(*args):
        attempts.append(args[2])
        if len(attempts) == 1:
            released.wait(5)
            try:
                return original(*args)
            except SessionError as exc:
                late.append(str(exc))
                raise
            finally:
                finished.set()
        return original(*args)

    monkeypatch.setattr(TodoTools, "definitions", shorter)
    monkeypatch.setattr(db, "add_todo", delay)
    try:
        result = chat(db, "甲", PROMPT, write_model())
        assert result.status == "completed"
        assert [e.status for e in result.trace if e.call_id] == ["timeout_retry", "ok"]
    finally:
        released.set()
    assert finished.wait(3) and len(late) == 1 and "接管" in late[0]
    assert len(attempts) == 2 and len(set(attempts)) == 1
    assert len(db.todos("甲")) == 1


def test_planner_retries_once_and_receipt_uses_storage(db, monkeypatch):
    monkeypatch.setattr("app.chat.sleep", lambda _: None)
    script = Script(
        TransientModelError("暂时不可用"),
        plan("create_todo"),
        create(due_date="2023-01-01"),
        text("#999 截止 2023-01-01"),
    )
    result = chat(db, "甲", PROMPT, script)
    assert [(e.status, e.attempt) for e in result.trace if e.source == "planner"] == [
        ("retry", 1),
        ("create_todo", 2),
    ]
    assert len(script.requests) == 4 and len(db.todos("甲")) == 1
    assert result.answer == db.history("甲")[-1]["content"] == "待办已创建：#1 提交周报"
    assert "#999" in result.messages[-1]["content"]


def test_ambiguous_repeat_stops_without_write(db):
    chat(db, "甲", PROMPT, write_model())
    chat(
        db, "甲", "创建一条合同待办", Script(plan("create_todo"), create(title="合同"), text("ok"))
    )
    result = chat(db, "甲", "再创建一个同名待办", Script(plan("create_todo")))
    assert result.status == "plan_error" and "明确" in result.answer and len(db.todos("甲")) == 2


def test_policy_and_operation_are_backend_only(db):
    tools = Registry(*TodoTools(db, "甲", "lease", date.today(), PROMPT).definitions())
    for field in ["policy", "timeout", "operation_id", "attempt", "turn_id", "chain", "session_id"]:
        assert field not in str(tools.schemas())
        out = tools.execute("create_todo", json.dumps({"title": "周报", field: "x"}))
        assert out.status == "invalid_arguments"
    assert db.todos("甲") == []


def test_i09_http_busy_replay_conflict_and_validation(db):
    app = create_app(db, write_model())

    async def post():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as c:
            path = "/sessions/甲/chat"
            body = {"turn_id": "http1", "prompt": PROMPT}
            with db.turn("甲"):
                busy = await c.post(path, json=body)
                assert busy.status_code == 409 and "Retry-After" in busy.headers
                assert db.todos("甲") == []
            first = await c.post(path, json=body)
            replay = await c.post(path, json=body)
            assert first.status_code == replay.status_code == 200
            assert replay.json()["trace"][0]["status"] == "replayed"
            assert replay.json()["answer"] == first.json()["answer"]
            changed = await c.post(path, json={**body, "prompt": "changed"})
            assert changed.status_code == 409
            assert (await c.post(path, json={**body, "operation_id": "x"})).status_code == 422
            assert (await c.post("/sessions/missing/chat", json=body)).status_code == 404

    asyncio.run(post())
    assert len(db.todos("甲")) == 1 and len(db.history("甲")) == 4


def test_legacy_todos_migrate_without_rewriting_existing_rows(tmp_path):
    path = tmp_path / "old.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""CREATE TABLE todos(id INTEGER PRIMARY KEY,session_id TEXT,
            operation_id TEXT,title TEXT,description TEXT,due_date TEXT,
            UNIQUE(session_id,operation_id));
            INSERT INTO todos VALUES(1,'old','key','原记录',NULL,NULL);""")
    db = Store(path)
    assert db.lookup("old", Operation("key", "原记录", None, None))["id"] == 1
    with pytest.raises(Conflict):
        db.lookup("old", Operation("key", "不同", None, None))
