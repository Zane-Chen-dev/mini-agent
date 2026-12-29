"""Local chat UI and its session API. The caller owns the model lifecycle."""

import sqlite3
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .chat import DEFAULT_BUDGET, chat
from .context import Budget
from .llm import CompletionClient
from .storage import Busy, Conflict, SessionError, Store, tool_notes


class NewSession(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turn_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,96}$")
    prompt: str = Field(min_length=1)


def create_app(
    store: Store,
    model: CompletionClient,
    *,
    budget: Budget = DEFAULT_BUDGET,
    model_name: str = "离线测试",
) -> FastAPI:
    app = FastAPI(title="MiniAgent", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def local_page(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "请检查请求字段和请求编号。"}, 422)

    @app.exception_handler(sqlite3.Error)
    async def unavailable(request, exc):
        return JSONResponse({"detail": "暂时无法核对结果，请稍后重试。"}, 503)

    @app.post("/sessions", status_code=201)
    def new_session(body: NewSession | None = None):
        try:
            return {"id": store.create(body.name if body else None)}
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from None
        except SessionError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/sessions")
    def sessions():
        return {"sessions": store.session_list(), "model": model_name}

    @app.get("/sessions/{sid}/messages")
    def messages(sid: str):
        try:
            return {"id": sid, "turns": store.transcript(sid)}
        except SessionError as exc:
            raise HTTPException(404, str(exc)) from None

    @app.post("/sessions/{sid}/chat")
    def submit(sid: str, body: ChatRequest):
        if not body.prompt.strip():
            raise HTTPException(422, "请求内容不能为空。")
        try:
            result = chat(store, sid, body.prompt, model, turn_id=body.turn_id, budget=budget)
        except Busy:
            raise HTTPException(
                409, "会话正在处理请求，请稍后用原编号重发。", headers={"Retry-After": "1"}
            ) from None
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from None
        except SessionError as exc:
            raise HTTPException(404, str(exc)) from None
        return {
            "turn_id": result.turn_id,
            "status": result.status,
            "answer": result.answer,
            "trace": [asdict(e) for e in result.trace],
            "notes": tool_notes(result.messages),
        }

    app.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True), name="ui")
    return app
