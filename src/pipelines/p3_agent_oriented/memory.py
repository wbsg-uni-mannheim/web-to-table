"""pipelines/p3/memory.py

Per-entity working memory for the agent loop. 

One AttributeMemory per target attribute; one EntityMemory (holding a dict
of those) per entity being processed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

from core.models import CandidateValue
from input_layer.models import AttributeSchema

# OpenPageRank scores documentation: https://openpagerank.keywordseverywhere.com/methodology?utm_source=chatgpt.com
## 8-10: The most-linked sites on the web: major platforms, global brands, top institutions.
## 5-8: Well-established sites with a strong, genuine link profile.
## 2-5: Typical active sites, the broad middle of the web.
## 0-2: New, small, or lightly-linked domains.
GOOD_REPUTATION_THRESHOLD = 0.5
FRESH_YEARS = (2025, 2026)

MAX_ENTITY_QUERIES_PER_ATTR = 2
MAX_CELL_QUERIES_PER_ATTR = 2
MAX_QUERIES_PER_ENTITY = 6


def _looks_fresh(candidate: CandidateValue) -> bool:
    # parsed_timestamp exists specifically so this check never has to
    # re-parse the raw `timestamp` string itself (see core/models.py).
    if candidate.parsed_timestamp is None:
        return False
    return candidate.parsed_timestamp.year in FRESH_YEARS


@dataclass
class AttributeMemory:
    attr_key: str
    time_sensitive: bool = False
    candidates: List[CandidateValue] = field(default_factory=list)
    entity_queries_issued: int = 0
    cell_queries_issued: int = 0
    cell_queries: List[str] = field(default_factory=list)  # free-form query text, for prompt + dedup
    seen_urls: Set[str] = field(default_factory=set)

    def add_candidates(self, new_candidates: List[CandidateValue]) -> None:
        real = [
            c for c in new_candidates
            if c.value is not None and not (isinstance(c.value, str) and not c.value.strip())
        ]
        self.candidates.extend(real)
        self.seen_urls.update(c.source_url for c in real if c.source_url)

    def queries_tried_block(self) -> str:
        """Cell-level queries already tried for this attribute, for the query-gen prompt."""
        return "\n".join(self.cell_queries) if self.cell_queries else "(none)"

    def is_sufficient(self) -> bool:
        if len(self.candidates) >= 3:
            return True
        if any((c.reputation_score or 0.0) >= GOOD_REPUTATION_THRESHOLD for c in self.candidates):
            return True
        if self.time_sensitive and any(_looks_fresh(c) for c in self.candidates):
            return True
        return False

    def search_status_block(self) -> str:
        parts = [
            f"Broad multi-attribute queries tried {self.entity_queries_issued} times, insufficient."
        ]
        if self.cell_queries:
            parts.append("Targeted query tried: " + "; ".join(self.cell_queries))
        else:
            parts.append("No targeted query tried.")
        reason = self.insufficiency_reason()
        parts.append(f"Still insufficient: {reason}")
        return "\n".join(parts)

    def insufficiency_reason(self) -> str:
        if self.is_sufficient():
            return ""
        if not self.candidates:
            return "no candidates found yet"
        reasons = ["not enough candidates"] if len(self.candidates) < 3 else []
        if not any((c.reputation_score or 0) >= GOOD_REPUTATION_THRESHOLD for c in self.candidates):
            reasons.append("none from a reputable source")
        if self.time_sensitive and not any(_looks_fresh(c) for c in self.candidates):
            reasons.append("none with a fresh 2025-2026 timestamp")
        return "; ".join(reasons)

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
    def for_attrs(cls, entity_name: str, attrs: List[AttributeSchema]) -> "EntityMemory":
        return cls(
            entity_name=entity_name,
            attrs={a.key: AttributeMemory(attr_key=a.key, time_sensitive=a.fusion_resolver == "most_recent")
                for a in attrs},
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

    def excluded_urls_for(self, attr_keys: List[str]) -> Set[str]:
        """Union of seen_urls across only the given attributes -- entity-level
        turns pass the batched attr_keys, cell-level turns pass [attr_key].
        Deliberately NOT self.seen_urls: that's entity-wide and would wrongly
        exclude a domain for an attribute it was never actually used on."""
        urls: Set[str] = set()
        for k in attr_keys:
            urls.update(self.attrs[k].seen_urls)
        return urls