"""Local keyword ranking for the deferred MCP catalog."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool


def _tokens(text: str) -> list[str]:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return re.findall(r"[^\W_]+", text.casefold())


def _document(tool: BaseTool, server: str) -> Counter[str]:
    schema = tool.args_schema
    properties = schema.get("properties") if isinstance(schema, dict) else tool.args
    parameters = " ".join(properties) if isinstance(properties, dict) else ""
    return Counter(_tokens(f"{tool.name} {server} {tool.description} {parameters}"))


class MCPKeywordIndex:
    """Rank eligible MCP tools without exposing or binding their schemas."""

    def __init__(self, tools: list[tuple[BaseTool, str]]) -> None:
        self.documents = [(_document(tool, server), tool) for tool, server in tools]
        self.average_length = (
            sum(counts.total() for counts, _ in self.documents) / len(self.documents)
            if self.documents
            else 1.0
        )
        self.frequencies = Counter(term for counts, _ in self.documents for term in counts)

    def _idf(self, term: str) -> float:
        count = self.frequencies[term]
        return math.log1p((len(self.documents) - count + 0.5) / (count + 0.5))

    def search(self, query: str, limit: int) -> list[dict[str, str]]:
        """Return at most the requested number of matches in relevance order."""
        required = {
            term for word in query.split() if word.startswith("+") for term in _tokens(word)
        }
        weights = {
            term: self._idf(term) for term in set(_tokens(query)) if term in self.frequencies
        }
        if not weights or limit <= 0 or not required <= weights.keys():
            return []
        matches = []
        for counts, tool in self.documents:
            if not required <= counts.keys() or not weights.keys() & counts.keys():
                continue
            norm = 1.2 * (0.25 + 0.75 * counts.total() / self.average_length)
            score = math.fsum(
                weight * (2.2 * counts[term]) / (counts[term] + norm)
                for term, weight in weights.items()
            )
            matches.append((score, tool.name, tool.description))
        matches.sort(key=lambda match: (-match[0], match[1]))
        return [
            {"name": name, "summary": (description.strip() or name).splitlines()[0].strip()}
            for _, name, description in matches[:limit]
        ]
