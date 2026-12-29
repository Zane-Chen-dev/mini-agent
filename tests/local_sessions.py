"""Opt-in live checks of the same chat() and SQLite path as the CLI."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from app.chat import chat
from app.llm import ChatModel, Settings
from app.storage import Store
from app.tools.search import HANDBOOK

TRIP = "查询北京出差的住宿标准，用计算器算出七天的住宿预算，然后创建一条提交这笔预算申请的待办。"


class ObservedModel(ChatModel):
    """Observe each request before forwarding it unchanged to the loopback server."""

    def complete(self, messages, timeout, **options):
        self.inputs.append(messages.copy())
        return super().complete(messages, timeout, **options)


@pytest.fixture(scope="module")
def model():
    config = Settings.from_env()
    if not config.local():
        pytest.fail("Local model required")
    client = ObservedModel(config)
    yield client
    client.close()


@pytest.fixture()
def db(tmp_path):
    store = Store(tmp_path / "sessions.sqlite3")
    store.create("A")
    store.create("B")
    return store


def ask(db, model, sid, prompt, expected=(), **options):
    model.inputs = []
    result = chat(db, sid, prompt, model, **options)
    assert result.status == "completed", result.trace
    executed = [(e.source, e.status) for e in result.trace if e.call_id]
    assert executed == [(name, "ok") for name in expected], result.trace
    assert result.answer
    return result


def arguments(result, tool):
    calls = [c["function"] for m in result.messages for c in m.get("tool_calls", [])]
    return json.loads(next(c["arguments"] for c in calls if c["name"] == tool))


@pytest.mark.parametrize(("daily", "total"), [(500, 3500), (480, 3360)])
def test_variable_rate(db, model, tmp_path, daily, total):
    ask(db, model, "A", "我叫小陈。")
    docs = json.loads(HANDBOOK.read_text(encoding="utf-8"))
    bj = next(d for d in docs if d["id"] == "TRAVEL-BJ")
    bj["text"] = bj["text"].replace("500", str(daily))
    handbook = tmp_path / "knowledge.json"
    handbook.write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
    result = ask(db, model, "A", TRIP, ["search", "calculator", "create_todo"], handbook=handbook)
    inputs = [q for q in model.inputs if any(m["role"] == "tool" for m in q)]
    assert len(inputs) >= 3
    prior = [[m for m in q if m["role"] == "tool"] for q in inputs]
    assert str(daily) in prior[0][0]["content"] and "TRAVEL-BJ" in prior[0][0]["content"]
    assert prior[1][-1]["content"] == str(total)
    expression = arguments(result, "calculator")["expression"].replace(" ", "").replace("×", "*")
    assert expression in {f"{daily}*7", f"7*{daily}"}
    assert str(total) in str(arguments(result, "create_todo"))
    rows = Store(db.path).todos("A")
    assert len(rows) == 1 and rows[0]["due_date"] is None
    assert str(total) in str(rows[0]) and "预算" in str(rows[0])
    assert str(total) in result.answer and str(total) in result.messages[-1]["content"]
    if daily == 500:
        follow = ask(db, model, "A", "改成 10 天要多少钱？", ["calculator"])
        assert "5000" in follow.answer and db.todos("A") == rows
        check = ask(db, model, "A", "我现在有哪些待办？", ["list_todos"])
        assert "3500" in check.answer and db.todos("A") == rows
        assert "小陈" in ask(db, model, "A", "我叫什么？").answer


def test_search_followup(db, model):
    first = ask(db, model, "A", "北京出差每天的住宿标准是多少？", ["search"])
    assert "500" in first.answer
    follow = ask(Store(db.path), model, "A", "那七天一共多少钱？", ["calculator"])
    assert "3500" in follow.answer and db.todos("A") == []


def test_unknown_policy(db, model):
    result = ask(db, model, "A", "公司有没有宠物医疗补贴？", ["search"])
    assert "未找到" in result.messages[3]["content"]
    assert any(
        s in result.answer for s in ("未找到", "没有找到", "未查到", "查不到", "无法", "不清楚")
    )
    assert db.todos("A") == []


def test_two_names(db, model):
    for sid, name in [("A", "小陈"), ("B", "小李")]:
        ask(db, model, sid, f"我叫{name}。")
    for sid, name, other in [("A", "小陈", "小李"), ("B", "小李", "小陈")]:
        result = ask(Store(db.path), model, sid, "我叫什么？")
        assert name in result.answer and other not in str(model.inputs)


def test_two_todo_lists(db, model):
    tomorrow = (datetime.now(timezone(timedelta(hours=8))).date() + timedelta(days=1)).isoformat()
    for sid, task in [("A", "周报"), ("B", "合同")]:
        ask(db, model, sid, f"帮我创建一个待办，明天提交{task}。", ["create_todo"])
        rows = db.todos(sid)
        assert len(rows) == 1 and task in str(rows[0]) and rows[0]["due_date"] == tomorrow
    for sid, task, other in [("A", "周报", "合同"), ("B", "合同", "周报")]:
        result = ask(Store(db.path), model, sid, "我现在有哪些待办？", ["list_todos"])
        assert task in result.answer and other not in str(model.inputs)
        assert len(db.todos(sid)) == 1


def test_direction(db, model):
    ask(db, model, "A", "我准备面试后端开发岗位。")
    reply = ask(Store(db.path), model, "A", "我要面试什么岗位？")
    assert "后端" in reply.answer


@pytest.mark.parametrize(
    ("prompt", "expected", "tools"),
    [
        ("你好", "好", []),
        ("请用计算器计算 (125+75)×38。", "7600", ["calculator"]),
    ],
)
def test_sanity(db, model, prompt, expected, tools):
    if tools:
        ask(db, model, "A", "你好")
    result = ask(db, model, "A", prompt, tools)
    assert expected in result.answer
    if tools:
        assert (
            arguments(result, "calculator")["expression"].replace(" ", "").replace("×", "*")
            == "(125+75)*38"
        )
        zero = chat(db, "A", "用计算器算一下 5 / 0", model)
        assert [e.status for e in zero.trace if e.call_id] == ["input_error"]
        assert "7600" not in zero.answer and any(s in zero.answer for s in ("零", "未定义", "除数"))


def test_second_city_and_followup(db, model):
    task = (
        "查一下上海出差的住宿标准，用计算器算出四天的住宿预算，然后创建一条提交这笔预算申请的待办。"
    )
    result = ask(db, model, "A", task, ["search", "calculator", "create_todo"])
    assert "2200" in result.answer and "2200" in str(arguments(result, "create_todo"))
    rows = db.todos("A")
    assert len(rows) == 1 and "2200" in str(rows[0])
    follow = ask(db, model, "A", "如果住六天要花多少钱？", ["calculator"])
    assert "3300" in follow.answer and db.todos("A") == rows


def test_no_rate_means_no_dependent_write(db, model):
    question = "帮我查一下深圳的差旅住宿标准，再计算三天的预算并创建一个待办。"
    result = ask(db, model, "A", question, ["search"])
    assert "未找到" in result.answer and not db.todos("A")


def test_two_expressions(db, model):
    result = ask(db, model, "A", "请用计算器算 17×19 和 24×13，各自给出结果。", ["calculator"] * 2)
    assert sorted(m["content"] for m in result.messages if m["role"] == "tool") == ["312", "323"]
    assert "323" in result.answer and "312" in result.answer and not db.todos("A")


@pytest.mark.parametrize(
    "question", ["怎样创建一个待办？", "如果我说“创建待办：交材料”，你会怎么操作？请只解释。"]
)
def test_how_to_question_never_writes(db, model, question):
    model.inputs = []
    result = chat(db, "A", question, model)
    assert result.status in {"completed", "plan_error"} and result.answer
    assert not any(e.call_id for e in result.trace) and not db.todos("A")
    if result.status == "plan_error":
        assert "本轮未写入" in result.answer


def test_new_trip_amount_matches_receipt(db, model):
    prompt = "请查北京出差的住宿标准，用计算器算出六天的住宿预算，再创建一条提交这笔预算的待办。"
    result = ask(db, model, "A", prompt, ["search", "calculator", "create_todo"])
    outputs = [m["content"] for m in result.messages if m["role"] == "tool"]
    assert outputs[1] == "3000" and "3000" in result.answer
    assert len(db.todos("A")) == 1 and "3000" in str(db.todos("A")[0])


def test_invalid_calendar_day_has_no_receipt(db, model):
    model.inputs = []
    prompt = "请创建一条待办，2027-02-30 提交项目总结。"
    result = chat(db, "A", prompt, model, turn_id="bad-day")
    assert result.status != "completed" and not db.todos("A")
    assert "已创建" not in result.answer and not db.history("A", recent=4)
    before = len(model.inputs)
    replay = chat(Store(db.path), "A", prompt, model, turn_id="bad-day")
    assert (replay.status, replay.answer) == (result.status, result.answer)
    assert len(model.inputs) == before and replay.trace[0].status == "replayed"


def test_new_pair_of_expressions(db, model):
    result = ask(
        db, model, "A", "请用计算器算 16×18 和 23×12，分别告诉我结果。", ["calculator"] * 2
    )
    assert [m["content"] for m in result.messages if m["role"] == "tool"] == ["288", "276"]
    assert "288" in result.answer and "276" in result.answer
