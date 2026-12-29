"""Isolated child only. Exit immediately after the SQLite commit, before tool return."""

import os
import sys
from pathlib import Path

from app.chat import chat
from app.llm import ChatModel, Settings
from app.storage import Store

PROMPT = "帮我创建一个待办，提交北京差旅预算。"
EXIT_AFTER_COMMIT = 73


class CrashAfterCommit(Store):
    def add_todo(self, *args, **kwargs):
        result = super().add_todo(*args, **kwargs)
        if not result.reused:
            os._exit(EXIT_AFTER_COMMIT)
        raise AssertionError("Expected a fresh insertion in an isolated file")


def main(path: Path):
    config = Settings.from_env()
    if path.exists() or not config.local():
        raise ValueError("Use a fresh temporary database and loopback server")
    store = CrashAfterCommit(path)
    store.create("demo")
    result = chat(store, "demo", PROMPT, ChatModel(config), turn_id="crash-1")
    raise AssertionError(f"Crash point not reached: {result.status}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
