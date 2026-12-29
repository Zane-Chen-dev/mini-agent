"""Let a small model choose a sequence, then request arguments only when inputs exist."""

import json
import re
from dataclasses import dataclass

from .llm import CompletionClient, InvalidReply, Message, ModelError, parse_reply
from .runtime import SYSTEM_PROMPT
from .tools.search import NO_MATCH

# Planning needs the purpose of a tool. Parameter instructions belong to the
# native call, where the model already has the preceding tool's result.
PLAN_HINTS = {
    "search": "external company rules, daily allowance. Never use for personal history.",
    "calculator": "calculate any arithmetic or total cost.",
    "create_todo": "save a todo ONLY ON EXPLICIT REQUEST to record something.",
    "list_todos": "view existing todos.",
}

PLAN_PROMPT = """Choose the minimal actions needed for this user message. Only JSON.
- answer: greetings, remembering or recalling personal facts or simple conversation.
{catalog}
Examples:
请记住我有一笔经费 -> {"steps":["answer"]}
你好 -> {"steps":["answer"]}
我叫什么? -> {"steps":["answer"]}
查询公司报销流程 -> {"steps":["search"]}
你的出差制度中住宿标准是多少 -> {"steps":["search"]}
3+4 -> {"steps":["calculator"]}
那几天一共花多少钱 -> {"steps":["calculator"]}
创建一个提醒明天开会的待办 -> {"steps":["create_todo"]}
我要看待办 -> {"steps":["list_todos"]}
查出差标准并算总额，帮我记一条相关待办 -> {"steps":["search","calculator","create_todo"]}
我的差旅预算是多少 -> {"steps":["answer"]}
我之前说的总预算是多少 -> {"steps":["answer"]}
Output only necessary actions. No repetition."""

ACTION_PROMPT = (
    "请立即调用 {name} 工具，根据用户要求和已有结果填写参数，只输出工具调用。"
    "计算时只使用明确给出的数字，不增加任何倍数或人数。"
    "创建待办时把计算结果写入标题，不要设置未指定的日期。"
)


def _catalog(tools: list[Message]) -> str:
    functions = [tool["function"] for tool in tools]
    descriptions = {fn["name"]: fn["description"] for fn in functions}
    names = [name for name in PLAN_HINTS if name in descriptions]
    names.extend(name for name in descriptions if name not in PLAN_HINTS)
    return "\n".join(f"- {name}: {PLAN_HINTS.get(name, descriptions[name])}" for name in names)


def choose_actions(
    model: CompletionClient, prompt: str, tools: list[Message], timeout: float = 30
) -> list[str]:
    names = ["answer", *(t["function"]["name"] for t in tools)]
    schema = {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "items": {"type": "string", "enum": names},
                "maxItems": 4,
                "minItems": 1,
            }
        },
        "required": ["steps"],
        "additionalProperties": False,
    }
    reply = model.complete(
        [
            {"role": "system", "content": PLAN_PROMPT.replace("{catalog}", _catalog(tools))},
            {"role": "user", "content": prompt},
        ],
        timeout,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "plan", "strict": True, "schema": schema},
        },
    )
    decision = parse_reply(reply)
    try:
        data = json.loads(decision.text)
        if not isinstance(data, dict) or set(data) != {"steps"}:
            raise InvalidReply("invalid_plan")
        steps = data["steps"]
    except (ValueError, KeyError, TypeError):
        raise InvalidReply("invalid_plan") from None
    if (
        not isinstance(steps, list)
        or not (1 <= len(steps) <= 4)
        or any(s not in names for s in steps)
    ):
        raise InvalidReply("invalid_plan")
    # Titles are data. They cannot authorize a write or turn an instruction into a question.
    instruction = re.sub(r"《[^《》\n]+》", "…", prompt)
    explaining = re.search(
        r"怎么|如何|怎样|举例|示例|只解释|只说明|假设|假如|如果我|教程|"
        r"\bhow (?:to|can|do|would)\b|\b(?:example|explain)\b",
        instruction,
        re.I,
    )
    denied = re.search(
        r"不要|不想|无需|不用|暂不|禁止|别|取消|查[看询].*创建的|don't|do not",
        instruction,
        re.I,
    )
    # Reject a missing action without silently adding one to the model's plan.
    if "create_todo" not in steps:
        if not (explaining or denied) and re.search(
            r"(?:创建|新建|新增|添加|记下|加入|加到|记入)(?!的|了|过)[^，。！？\n]*待办"
            r"|提醒我|\b(?:create|add)\s+(?:a\s+)?todo\b",
            instruction,
            re.I,
        ):
            raise ModelError("规划中缺少创建步骤，本轮未创建待办，请重试。")
        return [s for s in steps if s != "answer"]
    if explaining:
        raise ModelError(
            "本轮未写入。要新增待办，请直接说明任务，例如“请创建一条待办，明天提交周报”。"
        )
    if (
        denied
        or not re.search(r"待办|提醒|todo|remind|任务", instruction, re.I)
        or not re.search(
            r"创建|新建|新增|添加|记下|记[一为个成入]|加[一个入到]|建[一个条]|保存|设置|"
            r"提醒我|create|add|remind me",
            instruction,
            re.I,
        )
    ):
        raise ModelError("未确认新增待办的意图，未写入。请明确要创建的任务。")
    if any(s in {"calculator", "search"} for s in steps[steps.index("create_todo") + 1 :]):
        raise InvalidReply("premature_write")
    # Keep repeated reads. A dependent write needs one unambiguous source.
    if steps.count("calculator") > 1:
        raise ModelError("无法确定待办应引用哪次计算，请分开提交。")
    return [s for s in steps if s != "answer"]


@dataclass
class TaskModel:
    model: CompletionClient
    steps: list[str]
    items: tuple[str, ...] = ()

    def __call__(self, messages: list[Message], tools: list[Message], timeout: float) -> Message:
        start = max(i for i, m in enumerate(messages) if m["role"] == "user")
        current = messages[start:]
        outputs = [m["content"] for m in current if m["role"] == "tool"]
        done = sum(not s.startswith("Error:") for s in outputs)
        missed = NO_MATCH in outputs
        failed = len(outputs) - done >= 2 or any("Error: Division by zero" in s for s in outputs)
        if done >= len(self.steps) or missed or failed:
            if outputs:
                hint = "请用中文直接回答本轮问题，根据工具的实际结果给出明确数字。"
                if missed:
                    hint = "模拟制度库中没有找到相关条目，请明确告知用户，勿推断。"
                elif failed:
                    hint = "请用中文说明最后一次工具返回的错误，不要给出计算结果或声称成功。"
                elif "create_todo" in self.steps or "list_todos" in self.steps:
                    hint += "列出待办的真实编号、标题、金额和已指定的日期。"
                    if "create_todo" in self.steps:
                        hint += "必须逐字复制工具返回的待办回执。以回执为准，忽略调用参数中的日期。"
                # Current tool outputs are authoritative. Never summarize a stale list or amount.
                messages = [messages[0], *current, {"role": "system", "content": hint}]
            elif start > 1:
                messages = [
                    *messages,
                    {"role": "system", "content": "请根据之前的用户发言提取答案，直接陈述事实。"},
                ]
            response = self.model.complete(messages, timeout)
            calls = parse_reply(response).calls
            if calls:
                # Only an already executed write may be checked against its frozen slot.
                if (
                    len(calls) != 1
                    or calls[0].function.name != "create_todo"
                    or "create_todo" not in self.steps[:done]
                    or failed
                    or missed
                ):
                    raise InvalidReply("unexpected_action")
            return response

        action = self.steps[done]
        selected = [t for t in tools if t["function"]["name"] == action]
        # Only the argument request can need an earlier turn. Once fresh data is available,
        # keep the current chain intact and exclude unrelated past numbers.
        context = current if done or action == "list_todos" else messages[1:]
        inputs = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Always respond with a tool call. "
                    "Never compute yourself."
                ),
            },
            *context,
            {"role": "system", "content": ACTION_PROMPT.format(name=action)},
        ]
        # Preserve literal expressions. This only adjusts context after model tool selection.
        literal = re.search(r"\d[\d.()（）\s]*[+\-*/×÷][\s(（]*\d", current[0]["content"])
        if action == "calculator" and not outputs and (start == 1 or literal):
            inputs = [{"role": "system", "content": SYSTEM_PROMPT}, *current]
        if action == "create_todo" and self.items:
            index = self.steps[:done].count("create_todo")
            # A small model may emit several calls for a list despite parallel_tool_calls=False.
            # Show one explicit title at a time, after the model selected the tool.
            inputs[1:-1] = [
                {
                    "role": "user",
                    "content": f"请创建一条待办，标题为“{self.items[index]}”。请逐字复制标题。",
                }
            ]
        response = self.model.complete(
            inputs, timeout, tools=selected, tool_choice="auto", parallel_tool_calls=False
        )
        decision = parse_reply(response)
        # A single arithmetic step may contain independent expressions. Keep dependent
        # steps and all writes strictly sequential, even if the provider ignores our flag.
        batch_allowed = all(s == "calculator" for s in self.steps)
        if (
            not decision.calls
            or (len(decision.calls) > 1 and not batch_allowed)
            or any(c.function.name != action for c in decision.calls)
        ):
            raise InvalidReply("unexpected_action")
        return response
