"""Small offline, explicitly fictional company handbook."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .registry import Policy, Tool, ToolInputError

HANDBOOK = Path(__file__).resolve().parents[2] / "data" / "knowledge.json"
NO_MATCH = "模拟制度库未找到匹配条目。请补充关键词，勿假设标准。"


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=200, description="Topic with city if applicable")


def search_tool(path: Path = HANDBOOK) -> Tool:
    def search(query: str) -> str:
        text = query.strip().casefold()
        if not text:
            raise ToolInputError("Specify a search topic.")
        documents = json.loads(path.read_text(encoding="utf-8"))
        hits = []
        for doc in documents:
            # Require every facet (e.g. city AND lodging) to avoid wrong-city hits.
            if all(any(term.casefold() in text for term in group) for group in doc["terms"]):
                hits.append(f"[{doc['id']}] {doc['title']}：{doc['text']}")
        if not hits:
            return NO_MATCH
        return "模拟公司制度（虚构数据）\n" + "\n".join(hits[:3])

    return Tool(
        "search",
        "Look up mock company policies. Include city and topic in Chinese.",
        SearchArgs,
        search,
        policy=Policy.READ_ONLY,
        timeout=2.0,
    )
