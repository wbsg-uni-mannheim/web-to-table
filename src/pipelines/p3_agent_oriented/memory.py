"""pipelines/p3/memory.py

Per-entity working memory for the agent loop. 

One AttributeMemory per target attribute; one EntityMemory (holding a dict
of those) per entity being processed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

from core.models import CandidateValue

# OpenPageRank scores documentation: https://openpagerank.keywordseverywhere.com/methodology?utm_source=chatgpt.com
## 8-10: The most-linked sites on the web: major platforms, global brands, top institutions.
## 5-8: Well-established sites with a strong, genuine link profile.
## 2-5: Typical active sites, the broad middle of the web.
## 0-2: New, small, or lightly-linked domains.
GOOD_REPUTATION_THRESHOLD = 0.5
FRESH_YEARS = (2025, 2026)

MAX_ENTITY_QUERIES_PER_ATTR = 2
MAX_CELL_QUERIES_PER_ATTR = 1
MAX_QUERIES_PER_ENTITY = 5


def _looks_fresh(candidate: CandidateValue) -> bool:
    # parsed_timestamp exists specifically so this check never has to
    # re-parse the raw `timestamp` string itself (see core/models.py).
    if candidate.parsed_timestamp is None:
        return False
    return candidate.parsed_timestamp.year in FRESH_YEARS


@dataclass
class AttributeMemory:
    attr_key: str
    candidates: List[CandidateValue] = field(default_factory=list)
    entity_queries_issued: int = 0
    cell_queries_issued: int = 0
    cell_queries: List[str] = field(default_factory=list)  # free-form query text, for prompt + dedup

    def add_candidates(self, new_candidates: List[CandidateValue]) -> None:
        self.candidates.extend(new_candidates)

    def is_sufficient(self) -> bool:
        if len(self.candidates) >= 3:
            return True
        if any(
            (c.reputation_score or 0.0) >= GOOD_REPUTATION_THRESHOLD
            for c in self.candidates
        ):
            return True
        if any(_looks_fresh(c) for c in self.candidates):
            return True
        return False

    def can_query_entity_level(self) -> bool:
        return self.entity_queries_issued < MAX_ENTITY_QUERIES_PER_ATTR

    def can_query_cell_level(self) -> bool:
        return self.cell_queries_issued < MAX_CELL_QUERIES_PER_ATTR

    def snippet(self) -> str:
        """Short human-readable summary for the query-generation prompt."""
        if not self.candidates:
            return "No candidates found yet."
        parts = []
        for c in self.candidates[-3:]:  # most recent few, avoid bloating the prompt
            parts.append(f"value={c.value!r} (source={c.source_url or 'unknown'})")
        return "; ".join(parts)


@dataclass
class EntityMemory:
    entity_name: str
    attrs: Dict[str, AttributeMemory]
    seen_urls: Set[str] = field(default_factory=set)
    total_queries_issued: int = 0

    @classmethod
    def for_attrs(cls, entity_name: str, attr_keys: List[str]) -> "EntityMemory":
        return cls(
            entity_name=entity_name,
            attrs={k: AttributeMemory(attr_key=k) for k in attr_keys},
        )

    def budget_remaining(self) -> int:
        return MAX_QUERIES_PER_ENTITY - self.total_queries_issued

    def record_entity_turn(
        self, attr_keys: List[str], candidates_by_attr: Dict[str, List[CandidateValue]], urls: List[str]
    ) -> None:
        self.total_queries_issued += 1
        self.seen_urls.update(urls)
        for k in attr_keys:
            mem = self.attrs[k]
            mem.entity_queries_issued += 1
            mem.add_candidates(candidates_by_attr.get(k, []))

    def record_cell_turn(
        self, attr_key: str, query: str, candidates: List[CandidateValue], urls: List[str]
    ) -> None:
        self.total_queries_issued += 1
        self.seen_urls.update(urls)
        mem = self.attrs[attr_key]
        mem.cell_queries_issued += 1
        mem.cell_queries.append(query)
        mem.add_candidates(candidates)

    def all_candidates(self) -> Dict[str, List[CandidateValue]]:
        return {k: m.candidates for k, m in self.attrs.items()}