"""Regression cases for tool evidence, durable outcomes and repeated actions."""

import json
import sqlite3
from contextlib import closing

import pytest

from app.chat import chat
from app.storage import Store
from tests.test_chat import Script, call, plan, text
from tests.test_review import batch
from tests.test_web import request


@pytest.fixture
def db(tmp_path):
    store = Store(tmp_path / "evidence.db")
    store.create("A")
    return store


def again(tool, **args):
    reply = call(tool, **args)
    reply["choices"][0]["message"]["tool_calls"][0]["id"] = "next"
    return reply


@pytest.mark.parametrize("invalid_date", [True, False])
@pytest.mark.parametrize("answer", ["已创建待办 #9，提交周报。", "创建失败。"])
def test_no_receipt_cannot_become_success_in_http_history_or_replay(db, invalid_date, answer):
    day = "2026-02-30" if invalid_date else "明天"
    args = {"title": "提交周报"} if invalid_date else {}
    body = {"turn_id": "bad", "prompt": f"请创建一条待办，{day}提交周报。"}
    model = Script(
        plan("create_todo"), call("create_todo", **args), again("create_todo", **args), text(answer)
    )
    r = request(db, "POST", "/sessions/A/chat", body, model).json()
    assert r["status"] != "completed" and "未创建" in r["answer"] and "#9" not in r["answer"]
    assert not db.todos("A") and not db.history("A", recent=4)
    assert not db.uncovered("A", 0) and "#9" not in str(db.history("A"))
    replay = request(db, "POST", "/sessions/A/chat", body).json()
    assert replay["trace"][0]["status"] == "replayed"
    history = request(db, "GET", "/sessions/A/messages").json()["turns"]
    assert len(history) == 1
    for item in [replay, history[0]]:
        assert (item["status"], item["answer"]) == (r["status"], r["answer"])


def test_missing_action_for_explicit_create_cannot_claim_success(db):
    model = Script(plan("answer"), text("已创建 #9。"))
    r = chat(db, "A", "请创建一条待办，提交周报。", model)
    assert r.status != "completed" and "#9" not in r.answer and not db.todos("A")


def test_repaired_arguments_can_still_create_once(db):
    model = Script(
        plan("create_todo"), call("create_todo"), again("create_todo", title="提交周报"), text("#9")
    )
    r = chat(db, "A", "请创建一条待办，提交周报。", model)
    assert r.status == "completed" and "#1" in r.answer and "#9" not in r.answer
    assert len(db.todos("A")) == 1


def test_failed_calculation_cannot_be_summarized_as_a_write(db):
    model = Script(
        plan("calculator", "create_todo"), call("calculator", expression="1/0"), text("#9")
    )
    r = chat(db, "A", "计算 1/0 并创建一条待办", model)
    assert r.status != "completed" and "未创建" in r.answer and "#9" not in r.answer
    assert not db.todos("A")


TRIP = "查询北京住宿标准，计算七天预算，创建一条提交这笔预算的待办。"


def budget_model(title, description=None):
    return Script(
        plan("search", "calculator", "create_todo"),
        call("search", query="北京住宿"),
        call("calculator", expression="500*7"),
        call("create_todo", title=title, description=description),
        text("已保存 #99"),
    )


@pytest.mark.parametrize(
    ("title", "description"),
    [
        ("提交350元预算", None),
        ("提交13500元预算", None),
        ("申请住宿预算", "合计350元"),
        ("提交预算 3500 元", "总额 350 元"),
        ("提交七天预算", None),
        ("提交预算 3500.01 元", None),
        ("预算 3500 万元", None),
        ("提交预算 -3500 元", None),
    ],
)
def test_mismatched_or_missing_total_never_reaches_checkpoint(db, title, description):
    r = chat(db, "A", TRIP, budget_model(title, description), turn_id="trip")
    assert r.status == "conflict" and "金额" in r.answer and "3500" in r.answer
    assert not db.todos("A") and not db.history("A", recent=4)
    with closing(sqlite3.connect(db.path)) as conn:
        raw = conn.execute("SELECT checkpoint FROM requests").fetchone()[0]
        assert not json.loads(raw or "{}").get("operations")
    repeat = chat(Store(db.path), "A", TRIP, Script(), turn_id="trip")
    assert repeat.status == r.status and repeat.answer == r.answer


@pytest.mark.parametrize(
    ("title", "description"),
    [
        ("提交 7 天住宿预算 3,500.00 元", "2027-02-06 提交"),
        ("住宿预算申请", "1人7天，合计￥3500"),
        ("住宿预算 7 天，合计 3500 元", "预算 2027-02-06 提交"),
        ("住宿预算3500", None),
        ("七天住宿预算申请：3500元", "北京出差住宿标准：每人每天500元，七天总计3500元"),
        ("合计 0.35 万元", "每日 500 元"),
    ],
)
def test_numeric_equality_ignores_dates_and_duration(db, title, description):
    result = chat(db, "A", TRIP, budget_model(title, description))
    assert result.status == "completed" and len(db.todos("A")) == 1


def test_invented_daily_rate_is_rejected_even_if_total_matches(db):
    model = budget_model("合计 3500 元", "住宿标准每天 550 元")
    r = chat(db, "A", TRIP, model)
    assert r.status == "conflict" and "单价" in r.answer and not db.todos("A")


@pytest.mark.parametrize("task", ["算一下 500*7", "算一下住宿预算 500*7 元"])
def test_independent_task_does_not_inherit_calculation(db, task):
    model = Script(
        plan("calculator", "create_todo"),
        call("calculator", expression="500*7"),
        call("create_todo", title="通知 3 人开会"),
        text("完成"),
    )
    r = chat(db, "A", task + "，另外创建一个待办通知 3 人开会。", model)
    assert r.status == "completed" and len(db.todos("A")) == 1


def test_explicit_budget_calculation_cannot_be_skipped(db):
    model = Script(plan("create_todo"), call("create_todo", title="预算350元"), text("已保存"))
    r = chat(db, "A", TRIP, model)
    assert r.status != "completed" and "计算" in r.answer and not db.todos("A")


def test_direct_amount_does_not_require_a_calculator(db):
    model = Script(plan("create_todo"), call("create_todo", title="预算350元"), text("已保存"))
    r = chat(db, "A", "创建待办，提交预算 350 元。", model)
    assert r.status == "completed" and len(db.todos("A")) == 1


def test_scheduling_a_future_calculation_requires_no_total(db):
    model = Script(plan("create_todo"), call("create_todo", title="计算预算"), text("已保存"))
    r = chat(db, "A", "请创建待办，明天计算预算。", model)
    assert r.status == "completed" and len(db.todos("A")) == 1


def test_independent_clause_cannot_hide_a_reference_to_the_total(db):
    model = budget_model("提交 350 元预算")
    prompt = "查北京标准，计算七天住宿费用，另外帮我创建待办提交这笔预算。"
    r = chat(db, "A", prompt, model)
    assert r.status == "conflict" and not db.todos("A")


@pytest.mark.parametrize("one_batch", [False, True])
def test_repeated_calculator_steps_require_both_results(db, one_batch):
    replies = (
        [batch()]
        if one_batch
        else [call("calculator", expression="17*19"), again("calculator", expression="24*13")]
    )
    model = Script(plan("calculator", "calculator"), *replies, text("323 和 312"))
    r = chat(db, "A", "算 17×19 和 24×13", model)
    assert r.status == "completed"
    assert [m["content"] for m in r.messages if m["role"] == "tool"] == ["323", "312"]
    assert model.requests[-1][1].get("tools") is None
    if not one_batch:
        assert model.requests[2][1]["tools"][0]["function"]["name"] == "calculator"


def test_repeated_action_cannot_end_after_first_result(db):
    model = Script(
        plan("calculator", "calculator"),
        call("calculator", expression="17*19"),
        text("323"),
        text("323"),
    )
    r = chat(db, "A", "算 17×19 和 24×13", model)
    assert r.status != "completed" and not db.history("A", recent=4)


def test_ambiguous_repeated_write_does_not_silently_collapse(db):
    model = Script(
        plan("create_todo", "create_todo"), call("create_todo", title="周报"), text("好")
    )
    r = chat(db, "A", "创建两个待办，周报和月报", model)
    assert r.status == "plan_error" and not db.todos("A")


def test_explicit_list_already_covers_repeated_create_steps(db):
    model = Script(
        plan("create_todo", "create_todo"),
        call("create_todo", title="周报"),
        again("create_todo", title="月报"),
        text("完成"),
    )
    r = chat(db, "A", "创建两个待办：\n- 周报\n- 月报", model)
    assert r.status == "completed" and len(db.todos("A")) == 2


def test_repeated_calculations_do_not_report_partial_success_as_complete(db):
    model = Script(
        plan("calculator", "calculator"),
        call("calculator", expression="17*19"),
        again("calculator", expression="5/0"),
        text("结果是323和5，都成功了。"),
    )
    r = chat(db, "A", "计算17*19 和 5/0", model)
    assert r.status != "completed" and "都成功" not in r.answer
    assert not db.history("A", recent=4)


def test_ambiguous_budget_source_requires_confirmation(db):
    model = Script(plan("calculator", "calculator", "create_todo"))
    r = chat(db, "A", "计算两笔预算，创建一条待办", model)
    assert r.status == "plan_error" and not db.todos("A")
