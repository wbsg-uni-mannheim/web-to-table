"""
retriever.py

Exa API client for the current unified `/search` endpoint.

`search_and_contents()` is Exa's legacy call shape — the SDK now exposes a
single `search(query, contents={...})` method that does retrieval and
content extraction in one request. This module only ever calls `search()`.

  - type="auto" (Exa's recommended general-purpose default)
  - contents={"highlights": True} — LLM-selected relevant excerpts per
    result, a good fit for our single-attribute / entity-attribute lookups
    and more token-efficient than pulling full page text for every source
  - Published-date metadata on every result (the reason we moved off Tavily)
  - Two-tier source exclusion (global + dataset-specific)
  - Disk-backed result cache (keyed on query + config hash)
  - Configurable top-k results
  - Pydantic-validated result models consumed by all three pipelines

All Exa calls go through ExaRetriever.search(). Pipelines never
import the exa_py SDK directly.

Data models
-----------
SearchResult and RetrievalResult are Pydantic BaseModels. This gives:
  - model_dump() / model_validate() for free, replacing manual to_dict()
    and fragile **kwargs reconstruction in the cache.
  - Safe round-tripping: adding a field with a default won't silently break
    cache deserialization.
  - Field-level validation.

RetrievalCache and ExaRetriever remain plain classes — they are stateful
objects with side effects (file I/O, network calls) that don't benefit from
Pydantic's data-validation model.

Note on the /search response shape (current API version, mid-2026)
--------------------------------------------------------------------
- Relevance `score` and `highlightScores` were removed from the response
  entirely — Exa's ranking is already reflected in result order, so
  SearchResult does not carry a score field. Don't rely on one existing.

Note on language
----------------
Exa turned on default language filtering in Nov 2025: it detects the
language of the query and returns only same-language results, with no
documented per-request override as of this writing. In practice this
filter is query-language detection, not query-content detection — a
concatenated-keyword query (no natural sentence structure) can fail to
classify confidently, so it's a soft signal rather than a hard guarantee:
authoritative same-language-as-query pages usually get filtered as
expected, but a highly authoritative page in a different language can
still surface through ranking. SearchResult carries a best-effort
`detected_language` field to log any language variation that does slip
through; see `_detect_language()` below. This is informational only — it
is NOT used to filter or drop results.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Source exclusion lists
# ---------------------------------------------------------------------------

# Always excluded — used as ground truth in multiple benchmark datasets.
GLOBAL_EXCLUSION_LIST: List[str] = [
    "wikipedia.org",
    "wikidata.org",
    "wikimedia.org",
]

# Dataset-specific exclusion lists (domain-level) keyed by entity_type label.
DATASET_EXCLUSION_MAP: Dict[str, List[str]] = {
    "product": [
        "gsmarena.com",                    # ground truth: official specs
    ],
    "city": [
        "worldpopulationreview.com",       # ground truth: city populations
        "imf.org",                         # ground truth: GDP per capita
    ],
    "athlete": [
        "olympics.com",                    # ground truth: official results, athlete bios
    ],
}


def build_exclusion_list(entity_type: str = "") -> List[str]:
    """
    Merge global + dataset-specific exclusion lists.

    Returns a deduplicated list ready to pass to Exa's
    `exclude_domains` parameter, preserving insertion order
    (global list first, then dataset-specific). Exa accepts up to
    1,200 entries here, so there is no practical size concern.
    """
    combined = list(GLOBAL_EXCLUSION_LIST)
    key = entity_type.strip().lower()
    if key in DATASET_EXCLUSION_MAP:
        combined.extend(DATASET_EXCLUSION_MAP[key])
    seen: set[str] = set()
    result: List[str] = []
    for d in combined:
        if d not in seen:
            seen.add(d)
            result.append(d)
    return result


# ---------------------------------------------------------------------------
# Best-effort language detection (informational, never filters results)
# ---------------------------------------------------------------------------

def _detect_language(text: str) -> Optional[str]:
    """
    Best-effort ISO 639-1 language code for logging/analysis only.

    Uses langdetect if installed; returns None (not "unknown") if the
    library is missing or detection fails, so callers can distinguish
    "not attempted" from a genuine detection failure if they care to.
    Never raises, never used to filter or exclude a result.
    """
    if not text or not text.strip():
        return None
    try:
        from langdetect import detect  # type: ignore
    except ImportError:
        return None
    try:
        return detect(text[:1000])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Result models (Pydantic)
# ---------------------------------------------------------------------------

class SearchResult(BaseModel):
    """
    A single document returned by Exa for one query.

    Fields map to the current Exa `/search` response shape. published_date
    and author have safe defaults so older cache entries without those
    fields still deserialize correctly via model_validate(). There is no
    `score` field — Exa removed relevance scores from the response; results
    already arrive in relevance order.
    """
    url: str
    title: str
    content: str                                   # joined highlight excerpts
    published_date: Optional[str] = None           # e.g. "2025-03-14T00:00:00.000Z"
    author: Optional[str] = None
    detected_language: Optional[str] = None        # best-effort, informational only


class RetrievalResult(BaseModel):
    """
    All documents retrieved for a single query, with provenance.

    Consumed by all three pipelines and by web_retrieval.format_context_for_prompt().
    Serialised to disk by RetrievalCache using model_dump() / model_validate()
    for safe round-tripping when fields are added or reordered.
    """
    query: str
    results: List[SearchResult] = Field(default_factory=list)
    cached: bool = False
    retrieval_time_ms: float = 0.0
    error: Optional[str] = None

    @property
    def is_empty(self) -> bool:
        return len(self.results) == 0

    def top_k(self, k: int) -> List[SearchResult]:
        """Return the top-k results, in the relevance order Exa returned them."""
        return self.results[:k]


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class RetrievalCache:
    """
    Simple disk-backed JSON cache for RetrievalResult objects.

    Cache key = SHA-256 of (cache_version, provider, query, top_k,
    exclude_domains, date filters). Bump cache_version in _key() whenever
    the exclusion lists or retrieval config change materially, to avoid
    stale cache hits.

    Files stored as <cache_dir>/<hex_key>.json.
    """

    def __init__(self, cache_dir: str | Path = ".retrieval_cache") -> None:
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _key(
        self,
        query: str,
        top_k: int,
        exclude_domains: List[str],
        start_published_date: Optional[str],
        end_published_date: Optional[str],
    ) -> str:
        payload = json.dumps(
            {
                "cache_version": "v5-exa-highlights-auto",  # bump on config/API-shape changes
                "provider": "exa",
                "query": query,
                "top_k": top_k,
                "exclude_domains": sorted(exclude_domains),
                "start_published_date": start_published_date,
                "end_published_date": end_published_date,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(
        self,
        query: str,
        top_k: int,
        exclude_domains: List[str],
        start_published_date: Optional[str] = None,
        end_published_date: Optional[str] = None,
    ) -> Optional[RetrievalResult]:
        key = self._key(
            query, top_k, exclude_domains,
            start_published_date, end_published_date,
        )
        path = self._dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            result = RetrievalResult.model_validate(data)
            result = result.model_copy(update={"cached": True})
            return result
        except Exception as e:
            logger.warning("Cache read failed for key %s: %s", key, e)
            return None

    def set(
        self,
        query: str,
        top_k: int,
        exclude_domains: List[str],
        result: RetrievalResult,
        start_published_date: Optional[str] = None,
        end_published_date: Optional[str] = None,
    ) -> None:
        key = self._key(
            query, top_k, exclude_domains,
            start_published_date, end_published_date,
        )
        path = self._dir / f"{key}.json"
        try:
            path.write_text(
                json.dumps(result.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning("Cache write failed for key %s: %s", key, e)

    def clear(self) -> None:
        for p in self._dir.glob("*.json"):
            p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Exa retriever
# ---------------------------------------------------------------------------

class ExaRetriever:
    """
    Thin wrapper around the Exa Python SDK's unified `search()` method.

    Fixed to type="auto" + contents={"highlights": True} — Exa's
    general-purpose default search mode paired with LLM-selected relevant
    excerpts per result, which fits our per-cell / per-entity attribute
    lookups well without pulling full page text for every source.

    Parameters
    ----------
    api_key:
        Exa API key. Falls back to the EXA_API_KEY env variable.
    top_k:
        Maximum number of results to return per query (Exa's `num_results`).
        Project spec recommends 5 for cost efficiency.
    cache_dir:
        Directory for the disk-backed cache. Pass None to disable caching.
    entity_type:
        Used by build_exclusion_list() to merge dataset-specific exclusions
        at construction time. The exclusion list is fixed per instance —
        construct a new retriever if entity_type changes mid-run.
    detect_language:
        If True, run best-effort language detection on each result's
        content and store it in SearchResult.detected_language.
        Informational only; never filters results. Requires the optional
        `langdetect` package — silently no-ops (leaves the field None) if
        it isn't installed.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        top_k: int = 5,
        cache_dir: Optional[str | Path] = ".retrieval_cache",
        entity_type: str = "",
        detect_language: bool = True,
    ) -> None:
        self._api_key = api_key or os.environ.get("EXA_API_KEY", "")
        if not self._api_key:
            raise ValueError(
                "Exa API key not provided. "
                "Pass api_key= or set the EXA_API_KEY environment variable."
            )

        self.top_k = top_k
        self.entity_type = entity_type
        self.detect_language = detect_language
        self._exclude_domains = build_exclusion_list(entity_type)
        self._cache: Optional[RetrievalCache] = (
            RetrievalCache(cache_dir) if cache_dir is not None else None
        )

        # Lazy import — keeps the module importable without exa_py installed.
        try:
            from exa_py import Exa  # type: ignore
            self._client = Exa(api_key=self._api_key)
        except ImportError as e:
            raise ImportError(
                "exa-py is required for ExaRetriever. "
                "Install it with: pip install exa-py"
            ) from e

        logger.info(
            "ExaRetriever ready | top_k=%d | type=auto | contents=highlights | excluded=%s",
            self.top_k,
            self._exclude_domains,
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        extra_exclude_domains: Optional[List[str]] = None,
        start_published_date: Optional[str] = None,
        end_published_date: Optional[str] = None,
    ) -> RetrievalResult:
        """
        Execute a single Exa search via the unified `search()` method
        (search_and_contents() is legacy), with type="auto" and
        contents={"highlights": True}.

        Parameters
        ----------
        query:
            The search string built by query_builder.py.
        top_k:
            Override the instance-level top_k for this call only.
        extra_exclude_domains:
            Additional domains to exclude for this call only, merged with
            the instance exclusion list at call time.
        start_published_date / end_published_date:
            Optional ISO 8601 date bounds on Exa's published_date filter
            (e.g. "2023-01-01" or the full "2023-01-01T00:00:00.000Z").
            Useful for recency-preference attributes (e.g. only accept
            sources published in the last N years) without relying on
            downstream fusion alone to discount stale sources.

        Returns
        -------
        RetrievalResult
            Up to top_k SearchResult objects, in the relevance order Exa
            returned them. On API error, returns a RetrievalResult with
            error set and an empty results list — never raises.
        """
        k = top_k if top_k is not None else self.top_k
        exclude = list(self._exclude_domains)
        if extra_exclude_domains:
            for d in extra_exclude_domains:
                if d not in exclude:
                    exclude.append(d)

        # --- Cache lookup ---
        if self._cache:
            cached = self._cache.get(
                query, k, exclude, start_published_date, end_published_date,
            )
            if cached is not None:
                logger.debug("Cache hit: %r", query)
                return cached

        # --- Live call ---
        start = time.perf_counter()
        try:
            response = self._client.search(
                query,
                type="auto",
                num_results=k,
                exclude_domains=exclude,
                start_published_date=start_published_date,
                end_published_date=end_published_date,
                contents={"highlights": True},
            )
            elapsed_ms = (time.perf_counter() - start) * 1000

            results: List[SearchResult] = []
            for r in response.results:
                highlights = getattr(r, "highlights", None) or []
                content = "\n\n".join(highlights)
                lang = _detect_language(content) if self.detect_language else None
                results.append(
                    SearchResult(
                        url=r.url,
                        title=r.title or "",
                        content=content,
                        published_date=getattr(r, "published_date", None),
                        author=getattr(r, "author", None),
                        detected_language=lang,
                    )
                )

            retrieval = RetrievalResult(
                query=query,
                results=results,
                cached=False,
                retrieval_time_ms=elapsed_ms,
            )

            if self._cache:
                self._cache.set(
                    query, k, exclude, retrieval,
                    start_published_date, end_published_date,
                )

            logger.info(
                "Exa search | query=%r | results=%d | %.0f ms",
                query, len(results), elapsed_ms,
            )
            return retrieval

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error("Exa search failed for query %r: %s", query, e)
            return RetrievalResult(
                query=query,
                cached=False,
                retrieval_time_ms=elapsed_ms,
                error=str(e),
            )

    def search_batch(
        self,
        queries: List[str],
        *,
        top_k: Optional[int] = None,
        extra_exclude_domains: Optional[List[str]] = None,
        start_published_date: Optional[str] = None,
        end_published_date: Optional[str] = None,
    ) -> Dict[str, RetrievalResult]:
        """
        Execute multiple searches sequentially.

        Exa's /search endpoint has no batch mode, so calls are issued one
        at a time. Each call goes through the cache independently — cached
        queries cost nothing regardless of batch size.

        Returns a dict mapping query string → RetrievalResult.
        """
        return {
            q: self.search(
                q,
                top_k=top_k,
                extra_exclude_domains=extra_exclude_domains,
                start_published_date=start_published_date,
                end_published_date=end_published_date,
            )
            for q in queries
        }