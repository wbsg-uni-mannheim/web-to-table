"""
Working memory of P3: one EntityMemory per entity, holding one
AttributeMemory per open attribute.

An attribute memory keeps the attribute's non-null candidates, the numbers
of entity-level and cell-level queries that covered it, its free-form
queries, the URLs that already supplied it and a time-sensitivity flag
(set if its resolver is most_recent). It keeps candidates, not pages.
Domains are excluded per attribute, so a site that supplied one attribute
is not barred from the search for another.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

from core.models import CandidateValue
from input_layer.models import AttributeSchema

# Sufficiency constants. On OpenPageRank's 0-10 scale, 5-8 describes
# well-established sites, so 0.5 (= 5/10) counts as reputable
# (https://openpagerank.keywordseverywhere.com/methodology).
GOOD_REPUTATION_THRESHOLD = 0.5
FRESH_YEARS = (2025, 2026)

# Budgets: entity-level and cell-level queries per attribute, and searches
# per entity.
MAX_ENTITY_QUERIES_PER_ATTR = 2
MAX_CELL_QUERIES_PER_ATTR = 2
MAX_QUERIES_PER_ENTITY = 6


def _looks_fresh(candidate: CandidateValue) -> bool:
    """True if the candidate's timestamp falls in FRESH_YEARS. False if it
    has no parseable timestamp."""
    if candidate.parsed_timestamp is None:
        return False
    return candidate.parsed_timestamp.year in FRESH_YEARS


@dataclass
class AttributeMemory:
    """Search state of one open attribute of one entity."""
    attr_key: str
    time_sensitive: bool = False
    candidates: List[CandidateValue] = field(default_factory=list)
    entity_queries_issued: int = 0
    cell_queries_issued: int = 0
    cell_queries: List[str] = field(default_factory=list)  # free-form query text, for prompt + dedup
    seen_urls: Set[str] = field(default_factory=set)

    def add_candidates(self, new_candidates: List[CandidateValue]) -> None:
        """Keep the candidates with a non-null, non-blank value and record
        their source URLs."""
        real = [
            c for c in new_candidates
            if c.value is not None and not (isinstance(c.value, str) and not c.value.strip())
        ]
        self.candidates.extend(real)
        self.seen_urls.update(c.source_url for c in real if c.source_url)

    def queries_tried_block(self) -> str:
        """The free-form queries already tried, one per line, for the
        query-generation prompt. "(none)" if there are none."""
        return "\n".join(self.cell_queries) if self.cell_queries else "(none)"

    def is_sufficient(self) -> bool:
        """True if any of these holds:

        - at least 3 candidates,
        - a candidate from a source with reputation >= 0.5 (unscored
          counts as 0),
        - the attribute is time-sensitive and a candidate is dated in
          FRESH_YEARS.

        The check measures support, not correctness.
        """
        if len(self.candidates) >= 3:
            return True
        if any((c.reputation_score or 0.0) >= GOOD_REPUTATION_THRESHOLD for c in self.candidates):
            return True
        if self.time_sensitive and any(_looks_fresh(c) for c in self.candidates):
            return True
        return False

    def search_status_block(self) -> str:
        """Summary of the search so far. Not used by the current prompt."""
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
        """Why the attribute is not yet sufficient, recorded in the turn
        tags. "" if it is sufficient."""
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
        """True if entity-level queries are left for this attribute."""
        return self.entity_queries_issued < MAX_ENTITY_QUERIES_PER_ATTR

    def can_query_cell_level(self) -> bool:
        """True if cell-level queries are left for this attribute."""
        return self.cell_queries_issued < MAX_CELL_QUERIES_PER_ATTR

    def snippet(self) -> str:
        """Summary of the latest three candidates. Not used by the current
        prompt."""
        if not self.candidates:
            return "No candidates found yet."
        parts = []
        for c in self.candidates[-3:]:  # most recent few, avoid bloating the prompt
            parts.append(f"value={c.value!r} (source={c.source_url or 'unknown'})")
        return "; ".join(parts)


@dataclass
class EntityMemory:
    """Search state of one entity: its attribute memories and the number of
    searches issued. seen_urls collects all URLs of the entity and is not
    used for exclusion."""
    entity_name: str
    attrs: Dict[str, AttributeMemory]
    seen_urls: Set[str] = field(default_factory=set)
    total_queries_issued: int = 0

    @classmethod
    def for_attrs(cls, entity_name: str, attrs: List[AttributeSchema]) -> "EntityMemory":
        """Create the memory for the given open attributes. An attribute is
        time-sensitive if its resolver is most_recent."""
        return cls(
            entity_name=entity_name,
            attrs={a.key: AttributeMemory(attr_key=a.key, time_sensitive=a.fusion_resolver == "most_recent")
                for a in attrs},
        )

    def budget_remaining(self) -> int:
        """Searches left for this entity."""
        return MAX_QUERIES_PER_ENTITY - self.total_queries_issued

    def record_entity_turn(
        self, attr_keys: List[str], candidates_by_attr: Dict[str, List[CandidateValue]], urls: List[str]
    ) -> None:
        """Record an entity turn: one search from the budget, and one
        entity-level query plus the new candidates for each attribute."""
        self.total_queries_issued += 1
        self.seen_urls.update(urls)
        for k in attr_keys:
            mem = self.attrs[k]
            mem.entity_queries_issued += 1
            mem.add_candidates(candidates_by_attr.get(k, []))

    def record_cell_turn(
        self, attr_key: str, query: str, candidates: List[CandidateValue], urls: List[str]
    ) -> None:
        """Record a cell turn: one search from the budget, and one
        cell-level query, its text and the new candidates for the
        attribute."""
        self.total_queries_issued += 1
        self.seen_urls.update(urls)
        mem = self.attrs[attr_key]
        mem.cell_queries_issued += 1
        mem.cell_queries.append(query)
        mem.add_candidates(candidates)

    def all_candidates(self) -> Dict[str, List[CandidateValue]]:
        """Return {attr_key: candidates}."""
        return {k: m.candidates for k, m in self.attrs.items()}

    def excluded_urls_for(self, attr_keys: List[str]) -> Set[str]:
        """URLs that already supplied any of the given attributes, whose
        domains the next search excludes. An entity turn passes its batched
        attributes, a cell turn its one attribute. The entity-wide
        seen_urls is not used, so that a domain is not excluded for an
        attribute it never supplied."""
        urls: Set[str] = set()
        for k in attr_keys:
            urls.update(self.attrs[k].seen_urls)
        return urls