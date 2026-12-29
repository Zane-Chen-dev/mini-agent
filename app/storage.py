"""SQLite persistence for a local, single-user installation."""

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import date
from itertools import groupby
from pathlib import Path
from uuid import uuid4

from .llm import Message

DEFAULT_DB = Path(__file__).resolve().parents[1] / "var" / "mini-agent.sqlite3"


def tool_notes(messages: list[Message]) -> dict[str, str]:
    """On-screen evidence only. Do not add prompts, search queries or todo bodies to logs."""
    calls = {c["id"]: c["function"] for m in messages for c in m.get("tool_calls", [])}
    notes = {}
    for msg in messages:
        if msg["role"] != "tool" or msg["tool_call_id"] not in calls:
            continue
        key, content = msg["tool_call_id"], msg["content"]
        tool = calls[key]
        if tool["name"] == "search":
            docs = re.findall(r"(?m)^\[([A-Z0-9-]{1,32})\]", content)
            if docs:
                notes[key] = "命中 " + "、".join(docs)
            elif content.startswith("模拟制度库未找到"):
                notes[key] = "未找到匹配制度"
        elif tool["name"] == "calculator" and re.fullmatch(r"-?[0-9.]+", content):
            # A numeric result can only be emitted by a validated calculator call.
            expression = json.loads(tool["arguments"])["expression"]
            if re.fullmatch(r"[0-9.()+*/×÷−（） \t-]{1,160}", expression):
                shown = expression.replace("*", "×").replace("/", "÷")
                notes[key] = f"{shown} = {content}"
    return notes


class SessionError(ValueError):
    """A user-facing session selection or concurrency error."""


class Busy(SessionError):
    """A second caller cannot take an active lease."""


class Conflict(SessionError):
    """The same business identity was reused with a different payload."""


@dataclass(frozen=True)
class Operation:
    operation_id: str
    title: str
    description: str | None
    due_date: str | None

    def digest(self) -> str:
        payload = json.dumps([self.title, self.description, self.due_date], ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class Submission:
    turn_id: str
    today: date
    status: str = "running"
    answer: str | None = None
    operations: dict[str, Operation] = field(default_factory=dict)
    chain: list[Message] = field(default_factory=list)
    pending: str | None = None


@dataclass(frozen=True)
class Write:
    row: dict
    reused: bool


@dataclass(frozen=True)
class Memory:
    summary: str = ""
    through: int = 0


@dataclass(frozen=True)
class Turn:
    end: int
    messages: list[Message]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    summary TEXT NOT NULL DEFAULT '',
    summary_through INTEGER NOT NULL DEFAULT 0,
    active_turn TEXT,
    busy_until INTEGER
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    turn_id TEXT NOT NULL,
    role TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS session_history ON messages(session_id, id);
CREATE UNIQUE INDEX IF NOT EXISTS one_user_input
    ON messages(session_id, turn_id) WHERE role = 'user';
CREATE TABLE IF NOT EXISTS requests (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    turn_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    today TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    answer TEXT,
    trace TEXT,
    checkpoint TEXT,
    PRIMARY KEY (session_id,turn_id)
);
CREATE TABLE IF NOT EXISTS todos (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    operation_id TEXT NOT NULL,
    args_hash TEXT,
    title TEXT NOT NULL,
    description TEXT,
    due_date TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(session_id, operation_id)
);
CREATE INDEX IF NOT EXISTS session_todos ON todos(session_id, id);
"""


class Store:
    def __init__(self, path: Path = DEFAULT_DB):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.executescript(_SCHEMA)
            # Upgrade existing P3 files in place. Serialize simultaneous first opens.
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(sessions)")}
            if "summary" not in columns:
                db.execute("ALTER TABLE sessions ADD COLUMN summary TEXT NOT NULL DEFAULT ''")
            if "summary_through" not in columns:
                db.execute(
                    "ALTER TABLE sessions ADD COLUMN summary_through INTEGER NOT NULL DEFAULT 0"
                )
            if "args_hash" not in {r["name"] for r in db.execute("PRAGMA table_info(todos)")}:
                db.execute("ALTER TABLE todos ADD COLUMN args_hash TEXT")
            if "trace" not in {r["name"] for r in db.execute("PRAGMA table_info(requests)")}:
                db.execute("ALTER TABLE requests ADD COLUMN trace TEXT")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    def create(self, name: str | None = None) -> str:
        sid = uuid4().hex[:12] if name is None else name.strip()
        if sid in {".", ".."} or not re.fullmatch(r"[\w.-]{1,64}", sid):
            raise SessionError("会话名需为 1–64 个字母、数字、中文或 . _ -。")
        with self._connection() as db:
            try:
                db.execute("INSERT INTO sessions(id) VALUES (?)", (sid,))
            except sqlite3.IntegrityError:
                raise Conflict("会话已存在，请切换到已有会话。") from None
        return sid

    def sessions(self) -> list[str]:
        with self._connection() as db:
            return [row["id"] for row in db.execute("SELECT id FROM sessions ORDER BY rowid")]

    def require(self, sid: str) -> None:
        with self._connection() as db:
            if not db.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone():
                raise SessionError("会话不存在，请先新建会话。")

    @contextmanager
    def turn(self, sid: str) -> Iterator[str]:
        """Claim a session across processes, without holding a DB lock during inference."""
        turn_id = uuid4().hex
        with self._connection() as db:
            updated = db.execute(
                """UPDATE sessions SET active_turn=?, busy_until=unixepoch()+180
                   WHERE id=? AND (active_turn IS NULL OR busy_until<=unixepoch())""",
                (turn_id, sid),
            )
            if not updated.rowcount:
                if not db.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone():
                    raise SessionError("会话不存在，请先新建会话。")
                raise Busy("此会话正在处理另一条消息，请稍后重试。")
        try:
            yield turn_id
        finally:
            with self._connection() as db:
                db.execute(
                    """UPDATE sessions SET active_turn=NULL, busy_until=NULL
                       WHERE id=? AND active_turn=?""",
                    (sid, turn_id),
                )

    @staticmethod
    def _check_turn(db: sqlite3.Connection, sid: str, turn_id: str) -> None:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute(
            "SELECT 1 FROM sessions WHERE id=? AND active_turn=?", (sid, turn_id)
        ).fetchone():
            raise SessionError("会话已由其他请求接管。")

    def accept(self, sid: str, lease: str, key: str, prompt: str, today: date) -> Submission:
        """Client identity is stable. Each owner has a separate, single-use lease."""
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", key):
            raise SessionError("turn_id 需为 1–96 个英文字母、数字或 . _ -。")
        if not prompt.strip():
            raise SessionError("请求内容不能为空。")
        with self._connection() as db:
            self._check_turn(db, sid, lease)
            row = db.execute(
                "SELECT * FROM requests WHERE session_id=? AND turn_id=?", (sid, key)
            ).fetchone()
            if row is None:
                if db.execute(
                    "SELECT 1 FROM messages WHERE session_id=? AND turn_id=?", (sid, key)
                ).fetchone():
                    raise Conflict("该编号已用于旧版会话，不能重放。")
                db.execute(
                    "INSERT INTO requests(session_id,turn_id,prompt,today) VALUES(?,?,?,?)",
                    (sid, key, prompt, today.isoformat()),
                )
                return Submission(key, today)
            if row["prompt"] != prompt:
                raise Conflict("同一 turn_id 的输入不同，已拒绝执行。")
            checkpoint = json.loads(row["checkpoint"] or "{}")
            return Submission(
                key,
                date.fromisoformat(row["today"]),
                row["status"],
                row["answer"],
                {k: Operation(**v) for k, v in checkpoint.get("operations", {}).items()},
                checkpoint.get("chain", []),
                checkpoint.get("pending"),
            )

    def checkpoint(self, sid: str, lease: str, request: Submission) -> None:
        data = {
            "chain": request.chain,
            "pending": request.pending,
            "operations": {k: asdict(v) for k, v in request.operations.items()},
        }
        with self._connection() as db:
            self._check_turn(db, sid, lease)
            updated = db.execute(
                """UPDATE requests SET checkpoint=?
                      WHERE session_id=? AND turn_id=? AND status='running'""",
                (json.dumps(data, ensure_ascii=False), sid, request.turn_id),
            )
            if updated.rowcount != 1:
                raise Conflict("该请求已经结束，不能修改操作信息。")

    def save(
        self,
        sid: str,
        turn_id: str,
        messages: list[Message],
        status: str,
        *,
        submission: Submission | None = None,
        answer: str | None = None,
        trace: list[dict] | None = None,
    ) -> None:
        with self._connection() as db:
            self._check_turn(db, sid, turn_id)
            key = turn_id if submission is None else submission.turn_id
            if submission is not None:
                updated = db.execute(
                    """UPDATE requests SET status=?,answer=?,trace=?
                              WHERE session_id=? AND turn_id=? AND status='running'""",
                    (status, answer, json.dumps(trace or [], ensure_ascii=False), sid, key),
                )
                if updated.rowcount != 1:
                    raise Conflict("该请求已经结束，不能重复保存。")
                # Fence any late worker in the same transaction as completion.
                db.execute(
                    "UPDATE sessions SET active_turn=NULL,busy_until=NULL WHERE id=?", (sid,)
                )
            db.executemany(
                "INSERT INTO messages(session_id,turn_id,role,payload,status) VALUES(?,?,?,?,?)",
                [
                    (sid, key, m["role"], json.dumps(m, ensure_ascii=False), status)
                    for m in messages
                    if m["role"] != "system"
                ],
            )

    def session_list(self) -> list[dict]:
        with self._connection() as db:
            rows = db.execute("""SELECT s.id,
                (SELECT prompt FROM requests WHERE session_id=s.id
                 ORDER BY rowid LIMIT 1) AS first_prompt
                FROM sessions AS s ORDER BY s.rowid DESC""")
            items = []
            for sid, first in rows:
                title = sid
                if re.fullmatch("[a-f0-9]{12}", sid):
                    title = " ".join(first.split())[:36] if first else "新对话"
                items.append({"id": sid, "title": title})
            return items

    def transcript(self, sid: str) -> list[dict]:
        """Return user-visible turns, omitting raw calls, tool messages and checkpoints."""
        self.require(sid)
        with self._connection() as db:
            db.execute("BEGIN")
            turns = []
            protocol: dict[str, list] = {}
            for key, payload in db.execute(
                """SELECT turn_id,payload FROM messages
                WHERE session_id=? AND role IN ('assistant','tool') ORDER BY id""",
                (sid,),
            ):
                protocol.setdefault(key, []).append(json.loads(payload))
            for row in db.execute(
                """SELECT m.turn_id,m.status,m.payload,r.answer,r.trace
                  FROM messages AS m LEFT JOIN requests AS r
                    ON r.session_id=m.session_id AND r.turn_id=m.turn_id
                  WHERE m.session_id=? AND m.role='user' ORDER BY m.id""",
                (sid,),
            ):
                messages = protocol.get(row["turn_id"], [])
                answer = row["answer"]
                if answer is None:
                    # Pre-P5 turns only have protocol messages.
                    last = messages[-1] if messages else {}
                    answer = last.get("content") if last.get("role") == "assistant" else ""
                turns.append(
                    dict(
                        turn_id=row["turn_id"],
                        prompt=json.loads(row["payload"])["content"],
                        status=row["status"],
                        answer=answer,
                        trace=json.loads(row["trace"] or "[]"),
                        notes=tool_notes(messages) if row["trace"] else {},
                    )
                )
            for row in db.execute(
                """SELECT turn_id,prompt,status FROM requests
                WHERE session_id=? AND status='running' ORDER BY rowid""",
                (sid,),
            ):
                turns.append(dict(row, answer="", trace=[]))
            return turns

    def history(self, sid: str, recent: int | None = None) -> list[Message]:
        self.require(sid)
        sql = "SELECT payload FROM messages WHERE session_id=?"
        params = [sid]
        if recent is not None:
            # Always select complete prior turns, never an arbitrary tail of tool messages.
            sql += """ AND turn_id IN (
                SELECT turn_id FROM messages
                WHERE session_id=? AND role='user' AND status='completed'
                ORDER BY id DESC LIMIT ?)"""
            params.extend([sid, recent])
        with self._connection() as db:
            rows = db.execute(sql + " ORDER BY id", params)
            return [json.loads(row["payload"]) for row in rows]

    def memory(self, sid: str) -> Memory:
        with self._connection() as db:
            row = db.execute(
                "SELECT summary,summary_through FROM sessions WHERE id=?", (sid,)
            ).fetchone()
            if row is None:
                raise SessionError("会话不存在，请先新建会话。")
            return Memory(*row)

    def uncovered(self, sid: str, after: int) -> list[Turn]:
        """Only called under a session lease. No lock is held during inference."""
        turns = []
        with self._connection() as db:
            rows = db.execute(
                """SELECT id,turn_id,payload FROM messages
                   WHERE session_id=? AND id>? AND status='completed' ORDER BY id""",
                (sid, after),
            )
            for _, group in groupby(rows, key=lambda r: r["turn_id"]):
                batch = list(group)
                turns.append(Turn(batch[-1]["id"], [json.loads(r["payload"]) for r in batch]))
        return turns

    def advance(self, sid: str, turn_id: str, previous: int, memory: Memory) -> None:
        if not memory.summary.strip() or memory.through <= previous:
            raise SessionError("摘要为空或覆盖位置未前移。")
        with self._connection() as db:
            self._check_turn(db, sid, turn_id)
            saved = db.execute(
                """UPDATE sessions SET summary=?, summary_through=?
                   WHERE id=? AND summary_through=? AND EXISTS (
                       SELECT 1 FROM messages WHERE session_id=? AND status='completed'
                       GROUP BY turn_id HAVING max(id)=?
                   )""",
                (memory.summary, memory.through, sid, previous, sid, memory.through),
            )
            if not saved.rowcount:
                raise SessionError("摘要覆盖位置已变化或不在完整回合末尾。")

    @staticmethod
    def _existing(db: sqlite3.Connection, sid: str, op: Operation) -> dict | None:
        row = db.execute(
            """SELECT id,title,description,due_date,args_hash FROM todos
                          WHERE session_id=? AND operation_id=?""",
            (sid, op.operation_id),
        ).fetchone()
        if not row:
            return None
        stored = dict(row)
        digest = stored.pop("args_hash")
        if (digest and digest != op.digest()) or (
            stored["title"],
            stored["description"],
            stored["due_date"],
        ) != (op.title, op.description, op.due_date):
            raise Conflict("同一操作的待办参数不同，原记录已保留。")
        return stored

    def lookup(self, sid: str, op: Operation) -> dict | None:
        with self._connection() as db:
            return self._existing(db, sid, op)

    def _insert(self, db: sqlite3.Connection, sid: str, op: Operation) -> Write:
        row = db.execute(
            """INSERT INTO todos(session_id,operation_id,args_hash,title,description,due_date)
               VALUES(?,?,?,?,?,?) ON CONFLICT(session_id,operation_id) DO NOTHING
               RETURNING id,title,description,due_date""",
            (sid, op.operation_id, op.digest(), op.title, op.description, op.due_date),
        ).fetchone()
        if row:
            return Write(dict(row), False)
        existing = self._existing(db, sid, op)
        if existing is None:
            raise SessionError("无法确认待办写入结果。")
        return Write(existing, True)

    def add_todo(
        self,
        sid: str,
        turn_id: str,
        op_id: str,
        title: str,
        description: str | None,
        due_date: str | None,
    ) -> Write:
        op = Operation(op_id, title, description, due_date)
        with self._connection() as db:
            self._check_turn(db, sid, turn_id)
            return self._insert(db, sid, op)

    def todos(self, sid: str, limit: int = 20) -> list[dict]:
        self.require(sid)
        with self._connection() as db:
            rows = db.execute(
                """SELECT id,title,description,due_date FROM todos
                   WHERE session_id=? ORDER BY id DESC LIMIT ?""",
                (sid, limit),
            )
            return [dict(row) for row in rows]
