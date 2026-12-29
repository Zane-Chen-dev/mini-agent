"""Chat Completions transport and response parsing. No agent framework."""

import os
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx
from openai import APIConnectionError, APIError, APIStatusError, OpenAI
from pydantic import BaseModel, Field, ValidationError

type Message = dict[str, Any]
MAX_OUTPUT = 384


class CompletionClient(Protocol):
    def complete(self, messages: list[Message], timeout: float, **options: Any) -> Message: ...


class ModelError(RuntimeError):
    """A sanitized transport or configuration error."""


class ContextLimit(ModelError):
    """The request cannot fit even without optional history."""


class TransientModelError(ModelError):
    """Only the model request can be retried. No tool runs here."""


class InvalidReply(ValueError):
    """Do not replay a malformed assistant turn."""


@dataclass(frozen=True)
class Settings:
    base_url: str
    model: str

    @classmethod
    def from_env(cls) -> "Settings":
        url = os.getenv("LLM_BASE_URL", "http://127.0.0.1:18463/v1").strip()
        model = os.getenv("LLM_MODEL", "qwen2.5-1.5b-instruct").strip()
        return cls(url, model)

    def local(self) -> bool:
        try:
            parts = urlsplit(self.base_url)
            hostname = parts.hostname
            port = parts.port
        except ValueError:
            raise ModelError("LLM_BASE_URL 格式不正确。") from None
        if (
            not self.model
            or not hostname
            or parts.username is not None
            or parts.query
            or parts.fragment
            or port == 0
        ):
            raise ModelError("请检查 LLM_BASE_URL 和 LLM_MODEL，地址中不能包含凭据。")
        local = hostname in {"127.0.0.1", "localhost", "::1"}
        if parts.scheme != "https" and not (local and parts.scheme == "http"):
            raise ModelError("远程模型服务必须使用 HTTPS。")
        return local


class ChatModel:
    def __init__(self, settings: Settings, *, transport: httpx.BaseTransport | None = None):
        self.model = settings.model
        # Never send a cloud key to an unauthenticated local inference server.
        key = "local" if settings.local() else os.getenv("LLM_API_KEY")
        if not key:
            raise ModelError("远程模型需要通过环境变量提供 LLM_API_KEY。")
        self._client = OpenAI(
            api_key=key,
            base_url=settings.base_url,
            max_retries=0,
            http_client=httpx.Client(transport=transport, trust_env=False, follow_redirects=False),
        )

    def close(self) -> None:
        self._client.close()

    def __call__(self, messages: list[Message], tools: list[Message], timeout: float) -> Message:
        return self.complete(
            messages, timeout, tools=tools, tool_choice="auto", parallel_tool_calls=False
        )

    def complete(self, messages: list[Message], timeout: float, **options: Any) -> Message:
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                **options,
                temperature=0,
                max_completion_tokens=MAX_OUTPUT,
                timeout=timeout,
            )
        except APIConnectionError:
            raise TransientModelError("模型连接失败或超时，请检查服务是否已启动。") from None
        except APIStatusError as exc:
            if exc.status_code in (408, 429, 502, 503, 504):
                raise TransientModelError(f"模型暂不可用，HTTP {exc.status_code}。") from None
            raise ModelError(f"模型服务返回 HTTP {exc.status_code}。") from None
        except APIError:
            raise ModelError("无法读取模型响应。") from None
        if not hasattr(response, "model_dump"):
            raise InvalidReply("invalid_response")
        return response.model_dump(exclude_none=True)


class Function(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    arguments: str


class Call(BaseModel):
    id: str = Field(min_length=1, max_length=256)
    type: str
    function: Function


@dataclass(frozen=True)
class Decision:
    text: str
    calls: list[Call]


def parse_reply(reply: Message) -> Decision:
    """Check the whole envelope before dispatching even the first call."""
    choices = reply.get("choices") if isinstance(reply, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise InvalidReply("invalid_response")
    reason = choices[0].get("finish_reason")
    if reason == "length":
        raise InvalidReply("truncated")
    if reason == "content_filter":
        raise ModelError("模型服务未提供可用回答。")
    msg = choices[0].get("message")
    if not isinstance(msg, dict) or msg.get("role") != "assistant":
        raise InvalidReply("invalid_message")
    text = msg.get("content")
    if text is not None and not isinstance(text, str):
        raise InvalidReply("invalid_content")
    text = (text or "").strip()
    raw = msg.get("tool_calls")
    if reason == "stop" and (raw is None or raw == []) and text:
        return Decision(text, [])
    if reason != "tool_calls" or not isinstance(raw, list) or not 1 <= len(raw) <= 8:
        raise InvalidReply("invalid_finish")
    try:
        calls = [Call.model_validate(c, strict=True) for c in raw]
    except ValidationError:
        raise InvalidReply("invalid_call") from None
    if any(c.type != "function" or not c.id.strip() for c in calls):
        raise InvalidReply("invalid_call")
    if len({c.id for c in calls}) != len(calls):
        raise InvalidReply("duplicate_call_id")
    return Decision(text, calls)
