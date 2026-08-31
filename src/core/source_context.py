"""
core/source_context.py

Shared parsing/indexing over Web Retrieval Module output. Any pipeline
that consumes format_context_for_prompt()'s formatted string, or needs to
stamp source_url/reputation_score/published_date onto its own candidates,
should use this rather than reimplementing context-splitting or
regex-parsing URLs back out of formatted text.

Two entry points:
  build_source_index(retrieval_result, top_k=...) -> canonical per-source
      metadata, read directly off RetrievalResult (not re-derived from
      text). Takes the same top_k as format_context_for_prompt() and
      checks the result count against it, since [Source N] numbering in
      the prompt text is only guaranteed to align with this index when
      both were built from the same slice of results.
  split_sources / filter_context -> block-level operations on the
      formatted context string itself, needed by any entity-matching
      stage (P2 today, potentially P1/P3) to drop "conflict" sources
      before the next LLM call while preserving [Source N] numbering.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set

from .models import SourceMeta, source_meta_from_result

logger = logging.getLogger(__name__)


def build_source_index(retrieval_result, *, top_k: Optional[int] = None) -> Dict[int, SourceMeta]:
    """
    1-indexed to match [Source N] numbering produced by
    format_context_for_prompt(). Reads directly off
    retrieval_result.results via source_meta_from_result() — the single
    shared constructor (also used by web_retrieval adapters), so
    SourceMeta field coverage never drifts between call sites.

    top_k must match whatever top_k was passed to
    format_context_for_prompt() for this same retrieval_result — if
    format_context_for_prompt truncated the text to fewer sources than
    retrieval_result.results contains, an unmatched top_k here silently
    produces index entries with no corresponding [Source N] block in the
    text. Pass top_k explicitly to keep the two in sync; a mismatch logs
    a warning.
    """
    results = retrieval_result.results
    if top_k is not None and len(results) > top_k:
        logger.warning("build_source_index: truncating %d results to top_k=%d", len(results), top_k)
        results = results[:top_k]

    return {i + 1: source_meta_from_result(r) for i, r in enumerate(results)}


def split_sources(context: str) -> Dict[int, str]:
    """
    Parse a flat, [Source N]-delimited context string into
    {source_index: full_block_text}. Shared by any stage that needs to
    filter or re-slice sources while preserving original numbering.
    """
    blocks: Dict[int, List[str]] = {}
    current_lines: List[str] = []
    current_index: Optional[int] = None

    def _flush():
        if current_lines and current_index is not None:
            blocks[current_index] = current_lines[:]

    for line in context.splitlines():
        stripped = line.strip()
        if stripped.startswith("[Source "):
            _flush()
            try:
                current_index = int(stripped.split("]")[0].replace("[Source ", ""))
            except ValueError:
                current_index = None
            current_lines = [line]
        else:
            current_lines.append(line)
    _flush()

    return {idx: "\n".join(lines) for idx, lines in blocks.items()}


def filter_context(context: str, matching_indices: Set[int]) -> str:
    """
    Return only the sources whose index is in matching_indices, preserving
    numbering so downstream prompts stay consistent with entity-matching
    provenance (e.g. P2's extraction stage reading P2's own entity_match
    output).
    """
    if not matching_indices:
        return ""
    blocks = split_sources(context)
    return "\n\n".join(blocks[idx] for idx in sorted(blocks) if idx in matching_indices)