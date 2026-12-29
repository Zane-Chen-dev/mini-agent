"""HTTP contract and database projections, with scripted model decisions."""

import asyncio
import sqlite3
from contextlib import closing
from datetime import date

import httpx
import pytest

from app.api import create_app
from app.llm import ModelError
from app.storage import Store
from tests.test_chat import Script, call, plan, text


@pytest.fixture
def db(tmp_path):
    return Store(tmp_path / "ui.db")


def request(db, method, path, body=None, model=None):
    # Rebuild the ASGI application each time so memory cannot mask missing persistence.
    async def run():
        app = create_app(Store(db.path), model or Script())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as c:
            return await c.request(method, path, json=body)

    return asyncio.run(run())


def test_local_assets_and_privacy(db):
    page = request(db, "GET", "/")
    assert page.status_code == 200 and "执行轨迹" in page.text
    assert "no-store" in page.headers["cache-control"]
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for asset in ["/app.js", "/style.css", "/mark.svg"]:
        assert request(db, "GET", asset).status_code == 200
    assert request(db, "GET", "/app/storage.py").status_code == 404
    assert request(db, "GET", "/sessions").json() == {"sessions": [], "model": "离线测试"}


def test_new_list_select_and_duplicate(db):
    a = request(db, "POST", "/sessions", {"name": "差旅"})
    assert a.status_code == 201 and a.json() == {"id": "差旅"}
    b = request(db, "POST", "/sessions")
    assert b.status_code == 201 and len(b.json()["id"]) == 12
    assert request(db, "POST", "/sessions", {"name": "差旅"}).status_code == 409
    items = request(db, "GET", "/sessions").json()["sessions"]
    assert [i["id"] for i in items] == [b.json()["id"], "差旅"]
    assert request(db, "GET", "/sessions/差旅/messages").json() == {"id": "差旅", "turns": []}
    assert request(db, "GET", "/sessions/不存在/messages").status_code == 404


@pytest.mark.parametrize("name", ["", "..", ".", "有 空格", "a/b", "x" * 65])
def test_invalid_id_rejected(db, name):
    assert request(db, "POST", "/sessions", {"name": name}).status_code == 422
    assert db.sessions() == []


def test_validation_does_not_reflect_raw_fields(db):
    bad = {"name": "x", "unwanted": "private field"}
    result = request(db, "POST", "/sessions", bad)
    assert result.status_code == 422 and "private field" not in result.text
    assert not db.sessions()


def test_real_sqlite_history_does_not_mix_turns_or_expose_protocol(db):
    sid = db.create()
    db.create("B")
    prompt = "查北京住宿并算七天费用，然后创建一个待办"
    body = {"turn_id": "sample", "prompt": prompt}
    model = Script(
        plan("search", "calculator", "create_todo"),
        call("search", query="北京住宿"),
        call("calculator", expression="500*7"),
        call("create_todo", title="预算3500元"),
        text("原始总结有误 #999"),
    )
    url = f"/sessions/{sid}"
    result = request(db, "POST", url + "/chat", body, model).json()
    assert result["status"] == "completed" and result["answer"] == "待办已创建：#1 预算3500元"
    assert result["notes"] == {"id-search": "命中 TRAVEL-BJ", "id-calculator": "500×7 = 3500"}
    again = request(db, "POST", url + "/chat", body).json()
    assert again["trace"][0]["status"] == "replayed"
    seen = request(db, "GET", url + "/messages")
    assert seen.json()["turns"] == [{**result, "prompt": prompt}]
    for hidden in ["arguments", "checkpoint", "原始总结", "模拟公司制度", 'tool_calls":']:
        assert hidden not in seen.text
    assert request(db, "GET", "/sessions/B/messages").json()["turns"] == []
    assert db.session_list()[1]["title"] == prompt
    assert len(db.todos(sid)) == 1


def test_failed_final_uses_receipt_and_original_trace(db):
    db.create("A")
    model = Script(plan("create_todo"), call("create_todo", title="写周报"), ModelError("总结失败"))
    body = {"turn_id": "fail", "prompt": "创建一个写周报的待办"}
    data = request(db, "POST", "/sessions/A/chat", body, model).json()
    assert data["status"] == "model_error" and "#1 写周报" in data["answer"]
    turn = request(db, "GET", "/sessions/A/messages").json()["turns"][0]
    assert turn["answer"] == data["answer"] and turn["trace"] == data["trace"]
    assert turn["trace"][-1]["status"] == "error"


def test_running_request_recoverable_but_not_part_of_model_history(db):
    db.create("A")
    with db.turn("A") as lease:
        db.accept("A", lease, "t", "原文", date.today())
        pending = request(db, "GET", "/sessions/A/messages").json()["turns"]
        assert pending == [dict(turn_id="t", prompt="原文", status="running", answer="", trace=[])]
        assert not db.history("A")


def test_read_legacy_history_and_upgrade_requests(db):
    db.create("A")
    with db.turn("A") as lease:
        db.save(
            "A",
            lease,
            [{"role": "user", "content": "旧问题"}, {"role": "assistant", "content": "旧回答"}],
            "completed",
        )
    old = {"turn_id": "old", "prompt": "早期请求"}
    request(db, "POST", "/sessions/A/chat", old, Script(plan("answer"), text("仅有回执")))
    # Recreate a fresh P5 fixture with the old columns, keeping the original test DB intact.
    legacy = db.path.with_name("p5.db")
    with closing(sqlite3.connect(legacy)) as c, c:
        c.execute("ATTACH DATABASE ? AS original", (str(db.path),))
        for table in ["sessions", "messages", "requests"]:
            fields = (
                "session_id,turn_id,prompt,today,status,answer,checkpoint"
                if table == "requests"
                else "*"
            )
            c.execute(f"CREATE TABLE {table} AS SELECT {fields} FROM original.{table}")
    turns = Store(legacy).transcript("A")
    assert [t["answer"] for t in turns] == ["旧回答", "仅有回执"]
    assert all(t["trace"] == [] for t in turns)
