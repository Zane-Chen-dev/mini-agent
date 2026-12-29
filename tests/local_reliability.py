"""Live P5 tests. Injection is confined to a temporary DB and a loopback client."""

import asyncio
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest

from app.api import create_app
from app.chat import chat
from app.llm import ChatModel, ModelError, Settings
from app.storage import Store
from tests.crash_worker import EXIT_AFTER_COMMIT, PROMPT


@pytest.fixture
def model():
    config = Settings.from_env()
    if not config.local():
        pytest.fail("Loopback only")
    client = ChatModel(config)
    yield client
    client.close()


@pytest.fixture
def db(tmp_path):
    store = Store(tmp_path / "live.sqlite3")
    store.create("demo")
    return store


def forbidden(*args, **kwargs):
    raise AssertionError("Unexpected model call or extra write")


def verify(db, key, operation_id):
    with closing(sqlite3.connect(db.path)) as con:
        row = con.execute("SELECT id,operation_id,args_hash FROM todos").fetchall()
        assert len(row) == 1 and row[0][:2] == (1, operation_id) and len(row[0][2]) == 64
        status, raw = con.execute(
            "SELECT status,checkpoint FROM requests WHERE turn_id=?", (key,)
        ).fetchone()
        assert status == "completed"
        checkpoint = json.loads(raw)
        assert checkpoint["operations"]["single"]["operation_id"] == operation_id
        assert con.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not con.execute("PRAGMA foreign_key_check").fetchall()
    history = db.history("demo")
    assert [m["role"] for m in history] == ["user", "assistant", "tool", "assistant"]
    assert history[2]["tool_call_id"] == history[1]["tool_calls"][0]["id"]
    assert "#1" in history[2]["content"]
    assert "预算" in db.todos("demo")[0]["title"]
    assert operation_id not in str(history)


def test_live_dropped_receipt_and_http_replay(model, db, monkeypatch):
    committed = []
    add = db.add_todo

    def lose_first(*args, **kwargs):
        result = add(*args, **kwargs)
        committed.append((result.row["id"], result.reused))
        if len(committed) == 1:
            assert Store(db.path).todos("demo")[0]["id"] == 1
            raise TimeoutError("fault: receipt lost after commit")
        return result

    monkeypatch.setattr(db, "add_todo", lose_first)
    app = create_app(db, model)

    async def submit():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as c:

            async def send(prompt):
                return await c.post(
                    "/sessions/demo/chat", json={"turn_id": "live-1", "prompt": prompt}
                )

            first = await send(PROMPT)
            assert first.status_code == 200
            monkeypatch.setattr(model, "complete", forbidden)
            replay = await send(PROMPT)
            conflict = await send("改为提交其他材料")
            assert replay.status_code == 200 and conflict.status_code == 409
            assert replay.json()["answer"] == first.json()["answer"]
            assert [e["status"] for e in replay.json()["trace"]] == ["replayed"]
            return first.json()

    data = asyncio.run(submit())
    assert data["status"] == "completed" and "预算" in data["answer"]
    events = [e for e in data["trace"] if e["source"] == "create_todo"]
    assert [(e["attempt"], e["status"]) for e in events] == [(1, "timeout_retry"), (2, "recovered")]
    assert len({e["operation_id"] for e in events}) == len({e["call_id"] for e in events}) == 1
    assert events[1]["record_id"] == 1 and committed == [(1, False), (1, True)]
    verify(db, "live-1", events[0]["operation_id"])
    print("I03/I09", json.dumps(events), committed, "HTTP 200/200/409")


def test_live_timeout_inside_transaction(model, db, monkeypatch):
    insert = db._insert
    snapshots = []

    def abort_once(conn, sid, op):
        snapshots.append(
            (op.operation_id, conn.execute("SELECT count(*) FROM todos").fetchone()[0])
        )
        result = insert(conn, sid, op)
        if len(snapshots) == 1:
            assert conn.in_transaction and not result.reused
            raise TimeoutError("before commit")
        return result

    monkeypatch.setattr(db, "_insert", abort_once)
    result = chat(db, "demo", PROMPT, model, turn_id="rollback")
    events = [e for e in result.trace if e.source == "create_todo"]
    assert result.status == "completed" and [e.status for e in events] == ["timeout_retry", "ok"]
    op = events[0].operation_id
    assert snapshots == [(op, 0), (op, 0)]
    verify(db, "rollback", op)
    print("I04", snapshots, [e.status for e in events])


def test_live_final_model_failure(model, db, monkeypatch):
    complete = model.complete

    def fail_final(messages, timeout, **options):
        if any(m["role"] == "tool" for m in messages) and "tools" not in options:
            raise ModelError("测试注入的最终总结失败。")
        return complete(messages, timeout, **options)

    monkeypatch.setattr(model, "complete", fail_final)
    result = chat(db, "demo", PROMPT, model, turn_id="summary")
    assert result.status == "model_error" and "#1" in result.answer
    repeated = chat(Store(db.path), "demo", PROMPT, model, turn_id="summary")
    assert repeated.answer == result.answer and repeated.trace[0].status == "replayed"
    assert len(db.todos("demo")) == 1
    print("E03", result.answer)


def test_live_subprocess_exit_after_commit(tmp_path, model, monkeypatch):
    path = tmp_path / "worker.db"
    child = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "tests.crash_worker", str(path)],
        cwd=Path(__file__).resolve().parents[1],
        timeout=110,
        check=False,
    )
    assert child.returncode == EXIT_AFTER_COMMIT
    db = Store(path)
    assert not db.history("demo") and len(db.todos("demo")) == 1
    with closing(sqlite3.connect(path)) as conn, conn:
        assert conn.execute("SELECT status FROM requests").fetchone() == ("running",)
        # Speed up the lease wait in this isolated test only.
        conn.execute("UPDATE sessions SET busy_until=unixepoch()-1 WHERE id='demo'")
    monkeypatch.setattr(model, "complete", forbidden)
    monkeypatch.setattr(db, "add_todo", forbidden)
    result = chat(db, "demo", PROMPT, model, turn_id="crash-1")
    assert result.status == "completed" and "#1" in result.answer
    assert [(e.status, e.record_id) for e in result.trace] == [("restored", 1)]
    verify(db, "crash-1", result.trace[0].operation_id)
    print("I03 restart", asdict(result.trace[0]))


def test_live_multiple_items_and_new_same_title(model, db):
    prompt = "创建以下两个待办：\n- 提交合同\n- 核对发票"
    result = chat(db, "demo", prompt, model, turn_id="two")
    assert result.status == "completed", result.answer
    events = [e for e in result.trace if e.source == "create_todo"]
    assert len(events) == 2 and len({e.operation_id for e in events}) == 2
    assert {r["title"] for r in db.todos("demo")} == {"提交合同", "核对发票"}
    assert {r["due_date"] for r in db.todos("demo")} == {None}
    db = Store(db.path)
    again = chat(db, "demo", prompt, model, turn_id="two")
    assert again.answer == result.answer and again.trace[0].status == "replayed"
    third = chat(db, "demo", "请再创建一条同名待办，提交合同。", model, turn_id="extra")
    assert third.status == "completed" and "#3 提交合同" in third.answer
    assert "截止" not in third.answer
    assert [r["title"] for r in db.todos("demo")].count("提交合同") == 2
    assert len(db.todos("demo")) == 3
    print("I06", result.answer, third.answer)
