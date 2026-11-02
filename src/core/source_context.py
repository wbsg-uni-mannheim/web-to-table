"""
Per-source metadata and [Source N] block handling for retrieved context.

The language-model stages see the sources only as numbered blocks produced
by web_retrieval.format_context_for_prompt(). They return source numbers,
and URL, date and reputation are looked up here afterwards, so provenance
is stamped rather than generated.

- build_source_index() maps each [Source N] to its SourceMeta, read
  directly from the RetrievalResult.
- split_sources() and filter_context() work on the formatted context
  string, to drop sources that entity matching labelled "conflict" while
  keeping the original numbering.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set

from .models import SourceMeta, source_meta_from_result

logger = logging.getLogger(__name__)


def build_source_index(retrieval_result, *, top_k: Optional[int] = None) -> Dict[int, SourceMeta]:
    """Map each source number to its SourceMeta, 1-indexed like [Source N].

    top_k must equal the top_k passed to format_context_for_prompt() for
    the same result, so that every index entry has a [Source N] block in
    the context. Results beyond top_k are dropped with a warning.
    """
    results = retrieval_result.results
    if top_k is not None and len(results) > top_k:
        logger.warning("build_source_index: truncating %d results to top_k=%d", len(results), top_k)
        results = results[:top_k]

    return {i + 1: source_meta_from_result(r) for i, r in enumerate(results)}


def split_sources(context: str) -> Dict[int, str]:
    """Split a formatted context into {source_number: block_text}.

    A block starts at a line beginning with "[Source N]" and runs until
    the next one. A block whose header number cannot be parsed is dropped.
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
    """Keep only the blocks whose number is in matching_indices, in number
    order and with their original numbers. Returns "" for an empty set.

    The result is not byte-identical to the input even when every source
    is kept, so callers pass the original string on in that case to keep
    the prompt-cache prefix intact.
    """
    if not matching_indices:
        return ""
    blocks = split_sources(context)
    return "\n\n".join(blocks[idx] for idx in sorted(blocks) if idx in matching_indices)