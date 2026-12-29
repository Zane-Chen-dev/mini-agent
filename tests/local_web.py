"""Opt-in integration using the configured loopback model and a new database."""

import asyncio

import httpx
import pytest

from app.api import create_app
from app.llm import ChatModel, Settings
from app.storage import Store
from tests.local_sessions import TRIP


def test_live_http_history_and_trace_after_reopen(tmp_path):
    config = Settings.from_env()
    if not config.local():
        pytest.fail("Loopback only")
    path = tmp_path / "web.sqlite3"
    client = ChatModel(config)
    payload = {"turn_id": "travel", "prompt": TRIP}

    def api():
        app = create_app(Store(path), client, model_name=config.model)
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def check():
        async with api() as c:
            for sid in ("A", "B"):
                assert (await c.post("/sessions", json={"name": sid})).status_code == 201
            assert (await c.get("/sessions")).json()["model"] == config.model
            intro = await c.post(
                "/sessions/A/chat", json={"turn_id": "start", "prompt": "我叫小陈。"}
            )
            assert intro.json()["status"] == "completed"
            first = (await c.post("/sessions/A/chat", json=payload)).json()
            assert first["status"] == "completed" and "3500" in first["answer"]
            tools = [e for e in first["trace"] if e["call_id"]]
            assert [e["source"] for e in tools] == ["search", "calculator", "create_todo"]
            assert "TRAVEL-BJ" in first["notes"][tools[0]["call_id"]]
            assert first["notes"][tools[1]["call_id"]].endswith(" = 3500")
            assert tools[2]["record_id"] == 1
        async with api() as c:
            replay = (await c.post("/sessions/A/chat", json=payload)).json()
            assert replay["trace"][0]["status"] == "replayed"
            history = (await c.get("/sessions/A/messages")).json()["turns"]
            assert len(history) == 2 and history[-1] == {**first, "prompt": TRIP}
            assert (await c.get("/sessions/B/messages")).json()["turns"] == []
            assert len(Store(path).todos("A")) == 1

    try:
        asyncio.run(check())
    finally:
        client.close()
