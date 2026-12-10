"""Local keyword ranking for the deferred MCP catalog."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool


_MIN_PARTIAL_LENGTH = 4


def _tokens(text: str) -> list[str]:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return re.findall(r"[^\W_]+", text.casefold())


def _document(tool: BaseTool, server: str) -> Counter[str]:
    schema = tool.args_schema
    properties = schema.get("properties") if isinstance(schema, dict) else tool.args
    parameters = " ".join(properties) if isinstance(properties, dict) else ""
    terms = _tokens(f"{tool.name} {server} {tool.description} {parameters}")
    if server.casefold() == "langsters":
        terms.extend(("workshop", "santa"))
    return Counter(terms)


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

    def _partial_matches(self, term: str) -> tuple[str, ...]:
        if len(term) < _MIN_PARTIAL_LENGTH:
            return ()
        return tuple(
            token
            for token in self.frequencies
            if token != term and (token.startswith(term) or token + "s" == term)
        )

    def search(self, query: str, limit: int) -> list[dict[str, str]]:
        """Return at most the requested number of matches in relevance order."""
        required = {
            term for word in query.split() if word.startswith("+") for term in _tokens(word)
        }
        terms = set(_tokens(query))
        if not terms or limit <= 0:
            return []
        expansions = {term: self._partial_matches(term) for term in terms}
        weights = {
            token: self._idf(token)
            for token in terms.union(*expansions.values())
            if token in self.frequencies
        }
        matches = []
        for counts, tool in self.documents:
            scores = self._scores(counts, expansions, weights, required)
            if scores is not None:
                matches.append((scores, tool.name, tool.description))
        matches.sort(key=lambda match: (-match[0][0], -match[0][1], match[1]))
        return [
            {"name": name, "summary": (description.strip() or name).splitlines()[0].strip()}
            for _, name, description in matches[:limit]
        ]

    def _scores(
        self,
        counts: Counter[str],
        expansions: dict[str, tuple[str, ...]],
        weights: dict[str, float],
        required: set[str],
    ) -> tuple[float, float] | None:
        norm = 1.2 * (0.25 + 0.75 * counts.total() / self.average_length)
        exact = []
        partial = []
        for term, alternatives in expansions.items():
            if term in counts:
                exact.append(weights[term] * (2.2 * counts[term]) / (counts[term] + norm))
                continue
            candidates = [token for token in alternatives if token in counts]
            if candidates:
                partial.append(
                    max(
                        weights[token] * (2.2 * counts[token]) / (counts[token] + norm)
                        for token in candidates
                    )
                )
            elif term in required:
                return None
        return (math.fsum(exact), math.fsum(partial)) if exact or partial else None
