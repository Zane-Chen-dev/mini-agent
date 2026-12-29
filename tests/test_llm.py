"""Exercise the actual SDK serialization without opening network connections."""

import json

import httpx
import pytest

from app.llm import ChatModel, ModelError, Settings
from app.runtime import run
from app.tools.calculator import CALCULATOR
from app.tools.registry import Registry

LOCAL = Settings("http://127.0.0.1:18463/v1", "local-test")


def test_sdk_boundary():
    bodies = []

    def responder(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 1:
            assert body["tool_choice"] == "auto"
            assert body["tools"][0]["function"]["name"] == "calculator"
            assert [m["role"] for m in body["messages"]] == ["system", "user"]
            call = {
                "id": "calc01",
                "type": "function",
                "function": {"name": "calculator", "arguments": '{"expression":"61*9"}'},
            }
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
            finish = "tool_calls"
        else:
            assert body["messages"][-2]["tool_calls"][0]["id"] == "calc01"
            assert body["messages"][-1] == {
                "role": "tool",
                "tool_call_id": "calc01",
                "content": "549",
            }
            message = {"role": "assistant", "content": "结果是 549"}
            finish = "stop"
        return httpx.Response(
            200,
            json={
                "id": "response",
                "object": "chat.completion",
                "model": "local-test",
                "created": 0,
                "choices": [{"message": message, "finish_reason": finish, "index": 0}],
            },
        )

    model = ChatModel(LOCAL, transport=httpx.MockTransport(responder))
    try:
        result = run("61*9", model, Registry(CALCULATOR))
    finally:
        model.close()
    assert result.answer == "结果是 549" and len(bodies) == 2


@pytest.mark.parametrize(("status", "count"), [(401, 1), (400, 1), (408, 2), (429, 2), (503, 2)])
def test_errors_are_sanitized_and_retries_bounded(monkeypatch, status, count):
    requests = []
    monkeypatch.setattr("app.runtime.sleep", lambda _: None)

    def responder(request):
        requests.append(request)
        return httpx.Response(status, json={"error": {"message": "private diagnostic"}})

    model = ChatModel(LOCAL, transport=httpx.MockTransport(responder))
    try:
        result = run("hi", model, Registry(CALCULATOR))
    finally:
        model.close()
    assert len(requests) == count
    assert result.status == "model_error" and str(status) in result.answer
    assert "private diagnostic" not in repr(result)


@pytest.mark.parametrize(
    "url",
    [
        "http://invalid.example/v1",
        "https://user@invalid.example/v1",
        "https://invalid.example/v1?foo=1",
        "http://127.0.0.1:bad/v1",
    ],
)
def test_rejects_unsafe_config(url):
    with pytest.raises(ModelError):
        Settings(url, "demo").local()


def test_remote_requires_explicit_configuration(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ModelError, match="LLM_API_KEY"):
        ChatModel(Settings("https://invalid.example/v1", "demo"))
