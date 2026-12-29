"""Exercise the SQLite boundary and tools with no model service."""

import json
import sqlite3
from argparse import Namespace
from datetime import date

import pytest

from app.__main__ import interactive, main
from app.storage import SessionError, Store
from app.tools.registry import Registry
from app.tools.search import search_tool
from app.tools.todo import TodoTools


@pytest.fixture()
def db(tmp_path):
    store = Store(tmp_path / "nested" / "test.sqlite")
    store.create("甲")
    store.create("乙")
    return store


def execute(registry, name, **arguments):
    return registry.execute(name, json.dumps(arguments, ensure_ascii=False))


@pytest.mark.parametrize(
    ("query", "source", "expected"),
    [
        ("去北京的酒店费用", "TRAVEL-BJ", "500"),
        ("Shanghai hotel", "TRAVEL-SH", "550"),
        ("怎么报销", "FIN-01", "10 个工作日"),
        ("办公采购", "BUY-01", "负责人"),
    ],
)
def test_search(query, source, expected):
    result = execute(Registry(search_tool()), "search", query=query)
    assert result.status == "ok"
    assert source in result.content and expected in result.content
    assert "虚构" in result.content and result.content.count("[") == 1


@pytest.mark.parametrize("query", ["深圳住宿标准", "宠物保险", "北京交通费", "住宿"])
def test_absent(query):
    result = execute(Registry(search_tool()), "search", query=query)
    assert result.status == "ok" and "未找到" in result.content
    assert "[" not in result.content and "500" not in result.content


def test_busy_then_release_even_on_failure(db):
    other = Store(db.path)
    with pytest.raises(RuntimeError), db.turn("甲") as turn:
        with pytest.raises(SessionError, match="正在处理"), other.turn("甲"):
            pytest.fail("Same session admitted twice")
        with other.turn("乙") as b:
            assert b != turn
        raise RuntimeError("simulated abort")
    with other.turn("甲") as new:
        assert new != turn
        with pytest.raises(SessionError):
            db.add_todo("甲", turn, "old", "stale", None, None)
    assert not db.todos("甲")


def test_unknown_and_invalid_session(db):
    with pytest.raises(SessionError, match="已存在"):
        db.create("甲")
    for sid in [" ", "x /", "x" * 65]:
        with pytest.raises(SessionError):
            db.create(sid)
    with pytest.raises(SessionError), db.turn("ghost"):
        pytest.fail("Unknown session admitted")
    with pytest.raises(SessionError):
        db.history("ghost")
    assert db.sessions() == ["甲", "乙"]


def test_history_has_only_one_user_message_per_turn(db):
    records = [{"role": "user", "content": "用户输入"}]
    with db.turn("甲") as tid:
        db.save("甲", tid, records, "completed")
        with pytest.raises(sqlite3.IntegrityError):
            db.save("甲", tid, records, "completed")
    assert db.history("甲") == records


def test_recent_preserves_whole_turns_and_skips_failed_turns(db):
    def turn(i):
        return [
            {"role": "user", "content": str(i)},
            {"role": "assistant", "tool_calls": [{"id": str(i)}]},
            {"role": "tool", "tool_call_id": str(i), "content": "结果"},
            {"role": "assistant", "content": "已完成"},
        ]

    for i in range(7):
        with db.turn("甲") as tid:
            db.save(
                "甲",
                tid,
                [{"role": "system", "content": "prompt"}, *turn(i)],
                "completed" if i < 6 else "timeout",
            )
    reopened = Store(db.path)
    assert len(reopened.history("甲")) == 28
    assert reopened.history("甲", recent=2) == turn(4) + turn(5)
    assert reopened.history("乙") == []


def bound(db, tid, request):
    return Registry(*TodoTools(db, "甲", tid, date(2028, 2, 28), request).definitions())


@pytest.mark.parametrize(
    ("request_text", "due"),
    [
        ("帮我创建一个明天提交周报的待办", "2028-02-29"),
        ("新建待办在2028-03-01提交周报", "2028-03-01"),
        ("创建待办，提交周报", None),
    ],
)
def test_due_dates_dedup_and_sqlite(db, request_text, due):
    with db.turn("甲") as tid:
        registry = bound(db, tid, request_text)
        for _ in range(2):
            assert (
                execute(registry, "create_todo", title=" 提交周报 ", due_date="2023-04-05").status
                == "ok"
            )
        assert "提交周报" in execute(registry, "list_todos").content
    assert Store(db.path).todos("甲") == [
        {"id": 1, "title": "提交周报", "description": None, "due_date": due}
    ]
    assert db.todos("乙") == []
    with db.turn("乙") as tid:
        tools = Registry(*TodoTools(db, "乙", tid, date.today(), "查看待办").definitions())
        assert "没有待办" in execute(tools, "list_todos").content


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("create_todo", {"title": "   "}),
        ("create_todo", {"title": "a", "session_id": "乙"}),
        ("create_todo", {"title": "a", "operation_id": "spoof"}),
        ("create_todo", {"title": "a", "turn_id": "spoof"}),
        ("list_todos", {"session_id": "乙"}),
        ("list_todos", {"limit": 0}),
        ("list_todos", {"limit": "1"}),
        ("list_todos", {"limit": 21}),
    ],
)
def test_invalid_and_injected_parameters(db, name, params):
    with db.turn("甲") as tid:
        result = execute(bound(db, tid, "创建待办"), name, **params)
        assert result.status == "invalid_arguments"
        assert "spoof" not in result.content
    assert not db.todos("甲") and not db.todos("乙")


def test_invalid_date_and_list_order(db):
    with db.turn("甲") as tid:
        registry = bound(db, tid, "创建 2027-02-29 周报待办")
        assert execute(registry, "create_todo", title="周报").status == "input_error"
        assert not db.todos("甲")
        tools = bound(db, tid, "创建待办")
        for title in ("第一", "第二"):
            execute(tools, "create_todo", title=title)
        text = execute(tools, "list_todos", limit=1).content
        assert "第二" in text and "第一" not in text


def test_interactive_switch_and_history(db, monkeypatch, capsys):
    with db.turn("甲") as tid:
        db.save("甲", tid, [{"role": "user", "content": "会话甲的内容"}], "completed")
    commands = iter(
        [
            "/new 新会话",
            "/sessions",
            "/history",
            "/use 甲",
            "/use 不存在",
            "/history",
            "/use 乙",
            "/history",
            "/quit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    assert interactive(db, "乙", None, Namespace()) == 0
    out, err = capsys.readouterr()
    assert "新会话" in out and out.count("会话甲的内容") == 1 and "不存在" in err
    assert Store(db.path).sessions() == ["甲", "乙", "新会话"]


def test_session_list_does_not_start_inference(db, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["app", "--db", str(db.path), "--list-sessions"])
    monkeypatch.setattr("app.__main__.ChatModel", lambda *_: pytest.fail("Unexpected model"))
    assert main() == 0
    assert capsys.readouterr().out.splitlines() == ["甲", "乙"]
