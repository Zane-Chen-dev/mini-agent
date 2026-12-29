"""Todo tools bound to the current session by the backend."""

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..storage import Conflict, Operation, Store, Submission
from .registry import Outcome, Policy, PreparedWrite, Tool, ToolConflict, ToolInputError


class CreateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    due_date: str | None = Field(
        default=None, max_length=16, description="Optional, only if requested"
    )


class ListArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limit: int = Field(default=10, ge=1, le=20)


def resolve_date(value: str | None, today: date) -> str | None:
    if not value:
        return None
    offsets = {"今天": 0, "明天": 1, "后天": 2, "today": 0, "tomorrow": 1}
    if value.casefold() in offsets:
        return (today + timedelta(days=offsets[value.casefold()])).isoformat()
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            pass
    raise ToolInputError("Use a valid YYYY-MM-DD date, 今天, 明天 or 后天.")


def receipt(row: dict) -> str:
    line = f"#{row['id']} {row['title']}"
    if row["description"] and row["description"] != row["title"]:
        line += f"（{row['description']}）"
    if row["due_date"]:
        line += f" · 截止 {row['due_date']}"
    return line


_AMOUNT = re.compile(
    r"(?:(?P<rate>每天|每日|每晚|单价)|(?P<label>预算(?:申请)?|总额|合计|金额|费用|总计))?"
    r"[ \t:：为]*"
    r"(?P<currency>[¥￥])?[ \t]*(?<![\d.,])"
    r"(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\d.])"
    r"(?!\s*(?:[人天年月日号晚]|[-/]\d))[ \t]*(?P<unit>万元|元|块|万)?"
)


def _amounts(text: str) -> tuple[set[Decimal], set[Decimal]]:
    totals, rates = set(), set()
    for match in _AMOUNT.finditer(text):
        if not (match["rate"] or match["label"] or match["currency"] or match["unit"]):
            continue
        number = Decimal(match["number"].replace(",", ""))
        if match["unit"] in {"万", "万元"}:
            number *= 10000
        values = rates if match["rate"] else totals
        values.add(number)
    return totals, rates


def _check_budget(prompt: str, chain: list[dict], title: str, description: str | None) -> None:
    """Check the proposed budget against the current turn before checkpointing."""
    # A separate reminder can share this turn without consuming the calculation.
    clauses = re.split(r"另外|另请|顺便", prompt)
    subject = clauses[-1] if re.search(r"待办|提醒", clauses[-1]) else prompt
    if not re.search(r"预算|费用|金额|总价|总额|报销|花费|这笔钱|这个数", subject):
        return
    names = {c["id"]: c["function"]["name"] for m in chain for c in m.get("tool_calls", [])}
    expected = None
    sources = []
    for msg in chain:
        if msg["role"] != "tool" or msg["content"].startswith("Error:"):
            continue
        name = names.get(msg["tool_call_id"])
        if name == "calculator":
            expected = msg["content"]
        elif name == "search":
            sources.append(msg["content"])
    if expected is None:
        # "创建待办，明天计算预算" schedules a task rather than asking for a result now.
        before_write = re.split(r"创建|添加|新建|新增|提醒我|记下", prompt, maxsplit=1)[0]
        if re.search(r"计算|(?<!预)算(?:出|一下|下|一算|算)", before_write):
            raise ToolConflict("未取得本轮预算计算结果，未创建该项。请先确认金额。")
        return
    amounts, rates = _amounts(title + "\n" + (description or ""))
    if amounts != {Decimal(expected)}:
        raise ToolConflict(f"待办金额缺失或与计算结果 {expected} 元不一致，未创建该项，请确认。")
    if rates:
        _, known_rates = _amounts("\n".join(sources) if sources else prompt)
        if rates != known_rates or len(rates) != 1:
            raise ToolConflict("待办中的单价与本轮依据不一致，未创建该项，请核对日标准。")


@dataclass
class TodoTools:
    store: Store
    session_id: str
    turn_id: str
    today: date
    request: str
    submission: Submission | None = None
    direct: dict[str, Operation] = field(default_factory=dict)
    repeat_title: str | None = None

    @property
    def items(self) -> tuple[str, ...]:
        return tuple(
            s.strip() for s in re.findall(r"(?m)^\s*(?:[-*]|\d+[.、])\s+(.+)$", self.request)
        )

    def create(
        self, title: str, description: str | None, due_date: str | None, *, chain: list[dict]
    ) -> PreparedWrite:
        _check_budget(self.request, chain, title, description)
        items = self.items
        if self.repeat_title and title != self.repeat_title:
            raise Conflict("同名待办与已有标题不一致。")
        if len(items) > 1 and (title not in items or len(items) != len(set(items))):
            raise Conflict("待办与明确列出的项目不一致。")
        source = title if len(items) > 1 else self.request
        # A model may invent an ISO date. Resolve explicit relative dates on the server.
        relative = next(
            (d for d in ("明天", "后天", "今天", "tomorrow", "today") if d in source.casefold()),
            None,
        )
        stated = re.search(r"(?<!\d)[0-9]{4}-[0-9]{2}-[0-9]{2}(?!\d)", source)
        due = resolve_date(relative or (stated.group() if stated else None), self.today)
        if due_date and not due and due_date.casefold() in source.casefold():
            due = resolve_date(due_date, self.today)
        request = self.submission
        slots = request.operations if request else self.direct
        # Multiple items must match the user's explicit list, regardless of call order.
        slot = title if len(items) > 1 or request is None else "single"
        op = slots.get(slot)
        if op is None:
            op = Operation(uuid4().hex, title, description or None, due)
        elif (op.title, op.description, op.due_date) != (title, description or None, due):
            raise Conflict("模型提出了不同参数，不能自动判断是否为同一项。")
        slots[slot] = op
        if request:
            request.pending = slot
            request.chain = [m for m in chain if m["role"] != "system"]
            self.store.checkpoint(self.session_id, self.turn_id, request)
        return self.bind(op)

    def bind(self, op: Operation) -> PreparedWrite:
        def output(row: dict, reused: bool) -> Outcome:
            return Outcome("ok", "待办已创建：" + receipt(row), row["id"], reused)

        def commit() -> Outcome:
            result = self.store.add_todo(
                self.session_id,
                self.turn_id,
                op.operation_id,
                op.title,
                op.description,
                op.due_date,
            )
            return output(result.row, result.reused)

        def lookup() -> Outcome | None:
            row = self.store.lookup(self.session_id, op)
            return output(row, True) if row else None

        return PreparedWrite(op.operation_id, commit, lookup)

    def list_current(self, limit: int) -> str:
        rows = self.store.todos(self.session_id, limit)
        if not rows:
            return "当前会话没有待办。"
        return "当前会话待办（最新在前）\n" + "\n".join(receipt(row) for row in rows)

    def definitions(self) -> tuple[Tool, Tool]:
        return (
            Tool(
                "create_todo",
                "Create a requested todo once. Include any calculated budget "
                "in the title. Only specify due_date when requested.",
                CreateArgs,
                self.create,
                policy=Policy.IDEMPOTENT_WRITE,
                timeout=5.0,
            ),
            Tool(
                "list_todos",
                "Read current session todos. Use this every time the user asks "
                "for their todo list.",
                ListArgs,
                self.list_current,
                policy=Policy.READ_ONLY,
                timeout=3.0,
            ),
        )
