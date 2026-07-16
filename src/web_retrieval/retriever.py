"""
retriever.py

Tavily API client with:
  - Extended-mode retrieval (longer chunks for better disambiguation)
  - Two-tier source exclusion (global + dataset-specific)
  - Disk-backed result cache (keyed on query + config hash)
  - Configurable top-k results
  - Pydantic-validated result models consumed by all three pipelines

All Tavily calls go through TavilyRetriever.search(). Pipelines never
import the Tavily SDK directly.

Data models
-----------
SearchResult and RetrievalResult are Pydantic BaseModels. This gives:
  - model_dump() / model_validate() for free, replacing manual to_dict()
    and fragile **kwargs reconstruction in the cache.
  - Safe round-tripping: adding a field with a default won't silently break
    cache deserialization.
  - Field-level validation (e.g. score clamped to float, optional fields
    typed correctly).

RetrievalCache and TavilyRetriever remain plain classes — they are stateful
objects with side effects (file I/O, network calls) that don't benefit from
Pydantic's data-validation model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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
        "olympics.com",                    # ground truth: official results, athtlete bios
    ],
}


def build_exclusion_list(entity_type: str = "") -> List[str]:
    """
    Merge global + dataset-specific exclusion lists.

    Returns a deduplicated list ready to pass to Tavily's
    `exclude_domains` parameter, preserving insertion order
    (global list first, then dataset-specific).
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
# Result models (Pydantic)
# ---------------------------------------------------------------------------

class SearchResult(BaseModel):
    """
    A single document returned by Tavily for one query.

    Fields map directly to Tavily response keys. score and published_date
    have safe defaults so older cache entries without those fields still
    deserialize correctly via model_validate().
    """
    url: str
    title: str
    content: str                            # text chunk (advanced mode = longer)
    score: float = 0.0                      # Tavily relevance score
    # published_date: Optional[str] = None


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
        """Return the top-k results by Tavily relevance score (already sorted)."""
        return self.results[:k]


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class RetrievalCache:
    """
    Simple disk-backed JSON cache for RetrievalResult objects.

    Cache key = SHA-256 of (cache_version, query, top_k, exclude_domains,
    search_depth). Bump cache_version in _key() whenever the exclusion lists
    or retrieval config change materially, to avoid stale cache hits.

    Files stored as <cache_dir>/<hex_key>.json.
    Serialisation uses RetrievalResult.model_dump() / model_validate() so
    adding new fields with defaults never breaks existing cache entries.
    """

    def __init__(self, cache_dir: str | Path = ".retrieval_cache") -> None:
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _key(
        self,
        query: str,
        top_k: int,
        exclude_domains: List[str],
        search_depth: str,
    ) -> str:
        payload = json.dumps(
            {
                "cache_version": "v1",   # bump when exclusion lists or config changes
                "query": query,
                "top_k": top_k,
                "exclude_domains": sorted(exclude_domains),
                "search_depth": search_depth,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(
        self,
        query: str,
        top_k: int,
        exclude_domains: List[str],
        search_depth: str,
    ) -> Optional[RetrievalResult]:
        key = self._key(query, top_k, exclude_domains, search_depth)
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
        search_depth: str,
        result: RetrievalResult,
    ) -> None:
        key = self._key(query, top_k, exclude_domains, search_depth)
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
# Tavily retriever
# ---------------------------------------------------------------------------

class TavilyRetriever:
    """
    Thin wrapper around the Tavily Python SDK.

    Parameters
    ----------
    api_key:
        Tavily API key. Falls back to the TAVILY_API_KEY env variable.
    top_k:
        Maximum number of results to return per query.
        Project spec recommends 5 for cost efficiency.
    search_depth:
        "basic" or "advanced". Use "advanced" (extended mode) for longer
        chunks that aid disambiguation. Raw content is not requested —
        advanced depth already returns longer chunks; raw adds cost without
        benefit.
    cache_dir:
        Directory for the disk-backed cache. Pass None to disable caching.
    entity_type:
        Used by build_exclusion_list() to merge dataset-specific exclusions
        at construction time. The exclusion list is fixed per instance —
        construct a new retriever if entity_type changes mid-run.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        top_k: int = 5,
        search_depth: str = "advanced",
        chunks_per_source: int = 3,
        cache_dir: Optional[str | Path] = ".retrieval_cache",
        entity_type: str = "",
    ) -> None:
        self._api_key = api_key or os.environ.get("TAVILY_API_KEY", "")
        if not self._api_key:
            raise ValueError(
                "Tavily API key not provided. "
                "Pass api_key= or set the TAVILY_API_KEY environment variable."
            )

        self.top_k = top_k
        self.search_depth = search_depth
        self.chunks_per_source = chunks_per_source
        self.entity_type = entity_type
        self._exclude_domains = build_exclusion_list(entity_type)
        self._cache: Optional[RetrievalCache] = (
            RetrievalCache(cache_dir) if cache_dir is not None else None
        )

        # Lazy import — keeps the module importable without tavily installed.
        try:
            from tavily import TavilyClient  # type: ignore
            self._client = TavilyClient(api_key=self._api_key)
        except ImportError as e:
            raise ImportError(
                "tavily-python is required for TavilyRetriever. "
                "Install it with: pip install tavily-python"
            ) from e

        logger.info(
            "TavilyRetriever ready | top_k=%d | depth=%s | excluded=%s",
            self.top_k,
            self.search_depth,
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
    ) -> RetrievalResult:
        """
        Execute a single Tavily search.

        Parameters
        ----------
        query:
            The search string built by query_builder.py.
        top_k:
            Override the instance-level top_k for this call only.
        extra_exclude_domains:
            Additional domains to exclude for this call only, merged with
            the instance exclusion list at call time.

        Returns
        -------
        RetrievalResult
            Up to top_k SearchResult objects sorted by Tavily relevance
            score descending. On API error, returns a RetrievalResult with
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
            cached = self._cache.get(query, k, exclude, self.search_depth)
            if cached is not None:
                logger.debug("Cache hit: %r", query)
                return cached

        # --- Live call ---
        start = time.perf_counter()
        try:
            raw = self._client.search(
                query=query,
                search_depth=self.search_depth,
                max_results=k,
                exclude_domains=exclude,
                include_raw_content=False,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000

            results = [
                SearchResult(
                    url=r.get("url", ""),
                    title=r.get("title", ""),
                    content=r.get("content", ""),
                    score=float(r.get("score", 0.0)),
                    # published_date=r.get("published_date"),
                )
                for r in raw.get("results", [])
            ]

            retrieval = RetrievalResult(
                query=query,
                results=results,
                cached=False,
                retrieval_time_ms=elapsed_ms,
            )

            if self._cache:
                self._cache.set(query, k, exclude, self.search_depth, retrieval)

            logger.info(
                "Tavily search | query=%r | results=%d | %.0f ms",
                query, len(results), elapsed_ms,
            )
            return retrieval

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error("Tavily search failed for query %r: %s", query, e)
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
    ) -> Dict[str, RetrievalResult]:
        """
        Execute multiple searches sequentially.

        Tavily has no batch endpoint, so calls are issued one at a time.
        Each call goes through the cache independently — cached queries
        cost nothing regardless of batch size.

        Returns a dict mapping query string → RetrievalResult.
        """
        return {
            q: self.search(
                q,
                top_k=top_k,
                extra_exclude_domains=extra_exclude_domains,
            )
            for q in queries
        }