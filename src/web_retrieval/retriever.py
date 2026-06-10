"""
retriever.py

Tavily API client with:
  - Extended-mode retrieval (longer chunks for better disambiguation)
  - Two-tier source exclusion (global + dataset-specific)
  - Disk-backed result cache (keyed on query + config hash)
  - Configurable top-k results
  - Clean RetrievalResult dataclass consumed by all three pipelines

All Tavily calls go through TavilyRetriever.search().  Pipelines never
import the Tavily SDK directly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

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

# Dataset-specific exclusion lists keyed by entity_type label.
# Extend this dict as new datasets are added.
DATASET_EXCLUSION_MAP: Dict[str, List[str]] = {
    "city": [
        "worldpopulationreview.com",  # often mirrors Wikipedia
    ],
    "product": [
        "gsmarena.com",               # used as ground truth for electronics
    ],
    "athlete": [
        "milan-cortina2026.olympic.org",  # official results = ground truth
        "olympics.com",
    ],
}


def build_exclusion_list(entity_type: str = "") -> List[str]:
    """
    Merge global + dataset-specific exclusion lists.
    Returned as a deduplicated list ready to pass to Tavily's
    `exclude_domains` parameter.
    """
    combined = list(GLOBAL_EXCLUSION_LIST)
    key = entity_type.strip().lower()
    if key in DATASET_EXCLUSION_MAP:
        combined.extend(DATASET_EXCLUSION_MAP[key])
    # Deduplicate while preserving order
    seen: set[str] = set()
    result: List[str] = []
    for d in combined:
        if d not in seen:
            seen.add(d)
            result.append(d)
    return result


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    """
    A single document returned by Tavily for one query.
    """
    url: str
    title: str
    content: str                        # text chunk (extended mode = longer)
    score: float = 0.0                  # Tavily relevance score
    published_date: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "url": self.url,
            "title": self.title,
            "content": self.content,
            "score": self.score,
            "published_date": self.published_date,
        }


@dataclass
class RetrievalResult:
    """
    All documents retrieved for a single query, with provenance.
    """
    query: str
    results: List[SearchResult] = field(default_factory=list)
    cached: bool = False
    retrieval_time_ms: float = 0.0
    error: Optional[str] = None

    @property
    def is_empty(self) -> bool:
        return len(self.results) == 0

    def top_k(self, k: int) -> List[SearchResult]:
        return self.results[:k]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "cached": self.cached,
            "retrieval_time_ms": self.retrieval_time_ms,
            "error": self.error,
            "results": [r.to_dict() for r in self.results],
        }


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class RetrievalCache:
    """
    Simple disk-backed JSON cache.

    Cache key = SHA-256 of (query, top_k, exclude_domains, search_depth).
    Files stored as <cache_dir>/<hex_key>.json.
    """

    def __init__(self, cache_dir: str | Path = ".retrieval_cache") -> None:
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _key(self, query: str, top_k: int, exclude_domains: List[str], search_depth: str) -> str:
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
        self, query: str, top_k: int, exclude_domains: List[str], search_depth: str
    ) -> Optional[RetrievalResult]:
        key = self._key(query, top_k, exclude_domains, search_depth)
        path = self._dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            results = [SearchResult(**r) for r in data["results"]]
            return RetrievalResult(
                query=data["query"],
                results=results,
                cached=True,
                retrieval_time_ms=data.get("retrieval_time_ms", 0.0),
                error=data.get("error"),
            )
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
            with open(path, "w", encoding="utf-8") as f:
                json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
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
        Tavily API key.  Falls back to the TAVILY_API_KEY env variable.
    top_k:
        Maximum number of results to return per query.
        Project spec recommends 5 for cost efficiency.
    search_depth:
        "basic" or "advanced".  Use "advanced" (extended mode) for
        longer chunks that aid disambiguation.
    cache_dir:
        Directory for the disk-backed cache.  Pass None to disable.
    entity_type:
        Passed to build_exclusion_list() to merge dataset-specific
        exclusions at construction time.  Can also be overridden per call.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        top_k: int = 5,
        search_depth: str = "advanced",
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
        self.entity_type = entity_type
        self._exclude_domains = build_exclusion_list(entity_type)
        self._cache: Optional[RetrievalCache] = (
            RetrievalCache(cache_dir) if cache_dir is not None else None
        )

        # Lazy import — keeps the module importable without tavily installed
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
            The search string.
        top_k:
            Override the instance-level top_k for this call.
        extra_exclude_domains:
            Additional domains to exclude for this call only (merged with
            the instance exclusion list at call time).

        Returns
        -------
        RetrievalResult
            Contains up to top_k SearchResult objects, sorted by Tavily
            relevance score descending.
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
                include_raw_content=False,   # advanced depth already returns longer chunks; raw adds cost without benefit
            )
            elapsed_ms = (time.perf_counter() - start) * 1000

            results = [
                SearchResult(
                    url=r.get("url", ""),
                    title=r.get("title", ""),
                    content=r.get("content", ""),
                    score=float(r.get("score", 0.0)),
                    published_date=r.get("published_date"),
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
                query,
                len(results),
                elapsed_ms,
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
        Execute multiple searches sequentially (Tavily has no batch endpoint).

        Returns a dict mapping query → RetrievalResult.
        """
        return {
            q: self.search(q, top_k=top_k, extra_exclude_domains=extra_exclude_domains)
            for q in queries
        }
