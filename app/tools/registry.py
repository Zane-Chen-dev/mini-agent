"""Local tool contracts. The model sees a schema, never a Python callable."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ValidationError


class ToolInputError(ValueError):
    """A public, corrective message that is safe to return to the model."""


class Policy(StrEnum):
    READ_ONLY = "READ_ONLY"
    IDEMPOTENT_WRITE = "IDEMPOTENT_WRITE"
    NON_IDEMPOTENT_WRITE = "NON_IDEMPOTENT_WRITE"


@dataclass(frozen=True)
class Outcome:
    status: str
    content: str
    record_id: int | None = None
    reused: bool = False


@dataclass(frozen=True)
class PreparedWrite:
    operation_id: str
    commit: Callable[[], Outcome]
    lookup: Callable[[], Outcome | None]


@dataclass(frozen=True)
class Invocation:
    policy: Policy
    timeout: float
    invoke: Callable[[], Outcome]
    write: PreparedWrite | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: type[BaseModel]
    handler: Callable[..., str | PreparedWrite]
    policy: Policy = Policy.NON_IDEMPOTENT_WRITE
    timeout: float = 5.0

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters.model_json_schema(),
            },
        }


class ToolConflict(ValueError):
    """A public reason to stop before committing an inconsistent write."""


class Registry:
    def __init__(self, *tools: Tool):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool: {tool.name}")
            self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def prepare(self, name: str, arguments: str, chain: list[dict]) -> Invocation | Outcome:
        tool = self._tools.get(name)
        if tool is None:
            return Outcome("unknown_tool", "Unknown tool. Use a listed function.")
        try:
            params = tool.parameters.model_validate_json(arguments, strict=True, extra="forbid")
        except ValidationError:
            return Outcome("invalid_arguments", "Provide a JSON object matching the tool schema.")

        values = params.model_dump()
        if tool.policy == Policy.IDEMPOTENT_WRITE:
            # This handler binds a durable identity. Only commit may change business data.
            try:
                write = tool.handler(**values, chain=chain)
            except ToolConflict as exc:
                return Outcome("conflict", str(exc))
            except ToolInputError as exc:
                return Outcome("input_error", str(exc))
            if not isinstance(write, PreparedWrite) or not write.operation_id:
                raise RuntimeError("Idempotent tool requires a prepared operation")
            return Invocation(tool.policy, tool.timeout, write.commit, write)

        def invoke() -> Outcome:
            try:
                result = tool.handler(**values)
                if not isinstance(result, str):
                    raise TypeError("Text tool must return a string")
                return Outcome("ok", result)
            except ToolInputError as exc:
                return Outcome("input_error", str(exc))

        return Invocation(tool.policy, tool.timeout, invoke)

    def execute(self, name: str, arguments: str) -> Outcome:
        """Single immediate call, for tool-level tests. The runtime uses the executor."""
        prepared = self.prepare(name, arguments, [])
        return prepared if isinstance(prepared, Outcome) else prepared.invoke()
