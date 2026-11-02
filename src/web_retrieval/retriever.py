"""
Exa client, result cache, source exclusion lists and result models.

Every search goes through ExaRetriever.search(), so no pipeline imports
the Exa SDK. Each call uses Exa's /search endpoint with type="auto",
contents={"highlights": True} (the most relevant passages instead of whole
pages) and top-k = 5 in the benchmark runs. Each result carries its
publication date, which fusion relies on to prefer recent claims.

- Source exclusion: every search excludes a global and a dataset-specific
  list of domains, from which the ground truth was compiled.
- Cache: results are cached on disk, keyed on the query and the search
  settings, so reruns reuse the same evidence.
- Language: a best-effort detected_language is logged per result. It is
  informational only and never filters a result.
- Reputation: SearchResult.reputation_score is not set by search(). It is
  attached afterwards by attach_reputation(), which the facade calls once
  per batch of queries so that domains can be scored in bulk. Since it is
  not cached with the result, cached results get scores as well.
- The /search response has no relevance score. Exa's ranking is
  reflected in the result order only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Source exclusion lists
# ---------------------------------------------------------------------------

# Excluded for every dataset.
GLOBAL_EXCLUSION_LIST: List[str] = [
    "wikipedia.org",
    "wikidata.org",
    "wikimedia.org",
]

# Excluded per dataset, keyed by entity_type: the sources the ground truth
# was compiled from in bulk.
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
    """Return the global list followed by the dataset list for entity_type
    (case-insensitive), deduplicated, as passed to Exa's exclude_domains."""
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

def url_to_exclude_entry(url: str) -> str:
    """Reduce a URL to the domain to exclude, e.g.
    "https://www.x.com/a/b" -> "x.com".

    Exclusion is domain-level, since the same content often appears on
    other pages of the same site. The host is lowercased with "www."
    stripped. A URL without a host is returned unchanged.
    """
    try:
        host = urlparse(url).hostname  # lowercased, no port/user info
    except Exception:
        return url
    if not host:
        return url
    return host[4:] if host.startswith("www.") else host


# ---------------------------------------------------------------------------
# Best-effort language detection (informational, never filters results)
# ---------------------------------------------------------------------------

def _detect_language(text: str) -> Optional[str]:
    """Return an ISO 639-1 code for the first 1,000 characters of text.

    Uses the optional langdetect package. Returns None if text is empty,
    the package is missing or detection fails. Never raises.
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
    """One page returned by Exa for a query.

    content holds the page's highlights joined by blank lines.
    reputation_score is None until attach_reputation() runs, and stays None
    for unscored domains.
    """
    url: str
    title: str
    content: str                                   # joined highlight excerpts
    published_date: Optional[str] = None           # e.g. "2025-03-14T00:00:00.000Z"
    author: Optional[str] = None
    detected_language: Optional[str] = None        # best-effort, informational only
    reputation_score: Optional[float] = None       # OpenPageRank-derived, in [0, 1];
                                                    # None until attach_reputation() is
                                                    # called, or if unscored/unavailable


class RetrievalResult(BaseModel):
    """All pages retrieved for one query.

    cached is True for a cache hit, which keeps the original
    retrieval_time_ms. error is set, with no results, if the search failed.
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
        """Return the first k results, in Exa's ranking order."""
        return self.results[:k]


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class RetrievalCache:
    """Disk cache of RetrievalResults, one JSON file per key.

    The key is the SHA-256 of the cache version, provider, query, top_k,
    sorted exclusion list and date bounds. The Exa system prompt, search
    type and contents setting are not part of the key, so cache_version in
    _key() must be bumped when they change. reputation_score is attached
    after reading and does not affect the cache.

    Files are stored as <cache_dir>/<hex_key>.json.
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
        """Return the hex SHA-256 cache key."""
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
        """Return the cached result with cached=True, or None on a miss or
        an unreadable file."""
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
        """Write a result to the cache. A failed write is logged, not raised."""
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
        """Delete all cached results."""
        for p in self._dir.glob("*.json"):
            p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Exa retriever
# ---------------------------------------------------------------------------

class ExaRetriever:
    """Client for Exa's /search endpoint, shared by all pipelines.

    Args:
        api_key: Exa API key. Falls back to the EXA_API_KEY environment
            variable.
        top_k: Results per query (Exa's num_results). 5 in the benchmark
            runs.
        cache_dir: Directory of the retrieval cache. None disables caching.
        entity_type: Selects the dataset exclusion list. The list is fixed
            per instance.
        detect_language: If True, set SearchResult.detected_language with
            langdetect. Stays None if langdetect is not installed.
        score_reputation: If True, prepare a ReputationScorer for
            attach_reputation(). If it cannot be created (e.g. no
            OpenPageRank key), scoring is disabled with a warning.
        reputation_api_key: OpenPageRank API key. Falls back to the
            OPR_API_KEY environment variable.
        reputation_cache_dir: Path of the domain reputation cache file.

    Raises:
        ValueError: If no Exa API key is given or set.
        ImportError: If exa-py is not installed.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        top_k: int = 5,
        cache_dir: Optional[str | Path] = ".retrieval_cache",
        entity_type: str = "",
        detect_language: bool = True,
        score_reputation: bool = True,
        reputation_api_key: Optional[str] = None,
        reputation_cache_dir: Optional[str | Path] = ".reputation_cache/domains.json",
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

        # Reputation scoring is optional: if the scorer cannot be created,
        # it is disabled for this instance and retrieval continues. The
        # scorer is only used by attach_reputation(), never by search().
        self.score_reputation = score_reputation
        self._reputation = None
        if self.score_reputation:
            try:
                from .source_reputation import ReputationScorer
                self._reputation = ReputationScorer(
                    api_key=reputation_api_key,
                    cache_path=reputation_cache_dir,
                )
            except Exception as e:
                logger.warning("Reputation scoring disabled: %s", e)
                self.score_reputation = False

        # Lazy import, so the module can be imported without exa_py installed.
        try:
            from exa_py import Exa  # type: ignore
            self._client = Exa(api_key=self._api_key)
        except ImportError as e:
            raise ImportError(
                "exa-py is required for ExaRetriever. "
                "Install it with: pip install exa-py"
            ) from e

        logger.info(
            "ExaRetriever ready | top_k=%d | type=auto | contents=highlights | "
            "reputation=%s | excluded=%s",
            self.top_k,
            self.score_reputation,
            self._exclude_domains,
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def attach_reputation(self, results: List[SearchResult]) -> None:
        """Set reputation_score on each result, in place.

        Meant to be called once on all results of a batch of queries, so
        that domains are deduplicated and scored in bulk. No-op if scoring
        is disabled or results is empty.
        """
        if not (self.score_reputation and self._reputation and results):
            return
        scores = self._reputation.score_urls([r.url for r in results])
        for r in results:
            r.reputation_score = scores.get(r.url)

    def search(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        extra_exclude_domains: Optional[List[str]] = None,
        start_published_date: Optional[str] = None,
        end_published_date: Optional[str] = None,
    ) -> RetrievalResult:
        """Run one Exa search, or return it from the cache.

        Uses type="auto", contents={"highlights": True} and a fixed system
        prompt that asks for official sources, no duplicates and short
        relevant passages.

        Args:
            query: The query string.
            top_k: Overrides the instance top_k for this call.
            extra_exclude_domains: Domains excluded for this call only, in
                addition to the instance list, e.g. domains P3 has already
                used for an attribute (see url_to_exclude_entry()).
            start_published_date: Optional ISO 8601 lower bound on the
                publication date.
            end_published_date: Optional ISO 8601 upper bound on the
                publication date.

        Returns:
            Up to top_k results in Exa's ranking order, with
            reputation_score unset. Only successful searches are cached,
            including empty ones. On an API error, returns a result with
            error set and no results. Never raises.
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
                system_prompt="Prefer official sources, avoid duplicate results, and return only shortest relevant chunks.",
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
        """Run search() for each query in turn and return {query: result}.

        Exa has no batch endpoint, so calls are sequential and each goes
        through the cache. Reputation is not attached. Not used by the
        pipelines.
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