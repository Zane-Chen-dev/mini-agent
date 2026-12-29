"""Command-line client for a persistent, single-user workspace."""

import argparse
import json
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from .chat import DEFAULT_BUDGET, chat
from .context import Budget
from .llm import ChatModel, ModelError, Settings
from .storage import DEFAULT_DB, SessionError, Store


def show_history(store: Store, sid: str) -> None:
    for msg in store.history(sid):
        if msg["role"] in {"user", "assistant"} and msg.get("content"):
            print(f"{msg['role']}> {msg['content']}")


def show_memory(store: Store, sid: str) -> None:
    memory = store.memory(sid)
    if memory.through:
        print(f"已压缩至消息 #{memory.through}\n{memory.summary}")
    else:
        print("本会话尚无滚动摘要。")


def ask(store: Store, sid: str, text: str, model: ChatModel, opts: argparse.Namespace) -> int:
    key = opts.turn_id if opts.turn_id is not None else uuid4().hex
    print(f"Turn: {key}", file=sys.stderr)
    result = chat(
        store,
        sid,
        text,
        model,
        max_steps=opts.max_steps,
        budget=Budget(limit=opts.context_budget),
        turn_id=key,
    )
    if opts.trace:
        for event in result.trace:
            print(json.dumps(asdict(event), ensure_ascii=False), file=sys.stderr)
    if any(e.source == "context" and e.status != "compressed" for e in result.trace):
        print("本次上下文已降级，部分历史或工具内容可能不可见。", file=sys.stderr)
    ok = result.status == "completed"
    print(result.answer, file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


def interactive(store: Store, sid: str, model: ChatModel, opts: argparse.Namespace) -> int:
    print("命令 /new 名称  /use 名称  /sessions  /history  /memory  /quit")
    while True:
        try:
            text = input(f"[{sid}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not text:
            continue
        cmd, _, arg = text.partition(" ")
        try:
            if cmd == "/quit":
                return 0
            if cmd == "/new":
                sid = store.create(arg.strip() or None)
            elif cmd == "/use":
                store.require(arg.strip())
                sid = arg.strip()
            elif cmd == "/sessions":
                print(*store.sessions(), sep="\n")
            elif cmd == "/history":
                show_history(store, sid)
            elif cmd == "/memory":
                show_memory(store, sid)
            elif cmd.startswith("/"):
                print("未知命令。")
            else:
                ask(store, sid, text, model, opts)
        except SessionError as exc:
            print(exc, file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description="MiniAgent · 会话与工具")
    parser.add_argument("prompt", nargs="?", help="用户问题，默认创建独立新会话")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite 数据库路径")
    parser.add_argument("--trace", action="store_true", help="打印执行事件到标准错误")
    parser.add_argument("--turn-id", help="重发时复用原提交编号及相同输入")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument(
        "--context-budget",
        type=int,
        default=DEFAULT_BUDGET.limit,
        help="应用输入预算，使用保守估算",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--new", metavar="NAME", help="创建具名新会话")
    selection.add_argument("--session", metavar="NAME", help="继续已有会话")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--interactive", action="store_true")
    actions.add_argument("--list-sessions", action="store_true")
    actions.add_argument("--history", action="store_true")
    actions.add_argument("--memory", action="store_true", help="读取已保存的会话摘要")
    opts = parser.parse_args()
    if opts.turn_id is not None and (
        opts.interactive
        or opts.history
        or opts.list_sessions
        or opts.memory
        or not (opts.session or opts.new)
    ):
        parser.error("--turn-id 用于指定会话的单次问题")
    if (opts.history or opts.memory) and not opts.session:
        parser.error("--history 和 --memory 需要 --session")
    if opts.list_sessions and (opts.new or opts.session):
        parser.error("--list-sessions 无需指定会话。")
    if opts.interactive or opts.list_sessions or opts.history or opts.memory:
        if opts.prompt is not None:
            parser.error("当前模式无需附加问题。")
    elif not (opts.prompt or "").strip() or opts.max_steps < 1:
        parser.error("请提供非空问题和正整数轮次。")
    if opts.max_steps < 1:
        parser.error("轮次必须大于零。")
    if opts.context_budget < 1:
        parser.error("上下文预算必须大于零。")
    try:
        store = Store(opts.db)
        if opts.list_sessions:
            print(*store.sessions(), sep="\n")
            return 0
        if opts.history:
            show_history(store, opts.session)
            return 0
        if opts.memory:
            show_memory(store, opts.session)
            return 0
        if opts.session is not None:
            store.require(opts.session)
        client = ChatModel(Settings.from_env())
        try:
            sid = opts.session or store.create(opts.new)
            print(f"Session: {sid}", file=sys.stderr)
            if opts.interactive:
                return interactive(store, sid, client, opts)
            return ask(store, sid, opts.prompt, client, opts)
        finally:
            client.close()
    except (ModelError, SessionError) as exc:
        print(exc, file=sys.stderr)
        return 2
    except (sqlite3.Error, OSError):
        print("无法访问本地存储或制度库，请检查文件路径与权限。", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
