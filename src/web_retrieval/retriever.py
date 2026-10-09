"""
retriever.py

Exa API client for the current unified `/search` endpoint.

  - type="auto" (Exa's recommended general-purpose default)
  - contents={"highlights": True} — LLM-selected relevant excerpts per
    result, a good fit for our single-attribute / entity-attribute lookups
    and more token-efficient than pulling full page text for every source
  - Published-date metadata on every result (the reason we moved off Tavily)
  - Domain-level reputation score, attached via attach_reputation() (see
    "Note on source reputation" below) — NOT done automatically inside
    search(), so callers can batch it across many queries at once
  - Two-tier source exclusion (global + dataset-specific), plus a
    helper for excluding previously-seen domain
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

Note on source reputation
--------------------------
Every SearchResult carries a `reputation_score` field, sourced from
OpenPageRank's link-graph-derived domain score (see source_reputation.py),
but ExaRetriever.search() does NOT populate it automatically. Reputation
scoring is a *separate* concern from retrieval — a domain's reputation
doesn't depend on the query that surfaced it — and OpenPageRank's bulk
endpoint scores up to 100 domains per request. Attaching it per-query
(≤top_k domains at a time) would waste that batching: across a run with
many first-seen domains, that's the difference between a handful of bulk
calls and dozens of tiny ones.

So attachment is left to the caller via the public attach_reputation()
method below. The expected workflow lives in web_retrieval.py: collect
every SearchResult across a whole retrieve_for_cells()/retrieve_for_entities()
batch, then call attach_reputation() once on the combined list. score_urls()
dedupes domains and chunks into 100-domain bulk requests internally, so a
single batched call is both correct and efficient regardless of how many
queries fed into it.

Like detected_language, a missing or failed lookup is informational
(None), never used to filter or drop a result, and never blocks retrieval
— see ReputationScorer's docstring for why "unscored" is deliberately not
conflated with "low quality". Because reputation isn't part of the cached
RetrievalResult's meaning (it's attached after the fact, on demand), a
query cached long before reputation scoring existed works identically to
one cached yesterday — no Exa re-query, no RetrievalCache version bump.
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

# Global Exclusion List: domains that are never useful for any dataset.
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

def url_to_exclude_entry(url: str) -> str:
    """
    Convert a result URL into a bare domain for Exa's exclude_domains,
    e.g. "https://www.x.com/a/b" -> "x.com". Domain-level (not path-level):
    a page's info is often repeated site-wide, so excluding just the one
    URL risks the same content resurfacing on another page of that site.
    Lowercased and "www."-stripped to match source_reputation._hostname().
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

    Note: reputation_score is NOT part of the cache key or a reason to
    bump cache_version — it's never populated by this cache in the first
    place. attach_reputation() is applied by the caller after a read (see
    ExaRetriever), so it can evolve independently of what's persisted here.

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
    score_reputation:
        If True, this instance is able to score reputation via
        attach_reputation() using source_reputation.ReputationScorer.
        search() itself never calls this — see module docstring "Note on
        source reputation" for why attachment is left to the caller to
        batch. If no OpenPageRank key is available (see
        reputation_api_key), scoring is silently disabled for this
        instance rather than raising.
    reputation_api_key:
        OpenPageRank API key. Falls back to the OPR_API_KEY environment
        variable.
    reputation_cache_dir:
        Directory for the domain-level reputation cache. Pass None to
        disable reputation caching (not recommended). Separate from
        cache_dir since it has a different key space (domain, not
        query+config) and — per source_reputation.py — is cached
        permanently by default rather than on a query-cache-like TTL.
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

        # Reputation scoring is best-effort and independent of Exa: a
        # missing key or import problem disables it for this instance
        # rather than blocking retrieval, matching the detect_language
        # graceful-degradation pattern above. Note this only prepares the
        # scorer — nothing here calls it; see attach_reputation() below.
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
        """
        Attach a best-effort reputation_score to each result, in place.

        Not called automatically by search() — callers should collect
        SearchResults across a whole batch of queries (e.g. everything
        from one retrieve_for_cells()/retrieve_for_entities() call) and
        call this once on the combined list. ReputationScorer.score_urls()
        dedupes domains and batches lookups up to OpenPageRank's 100-domain
        bulk limit internally, so one call over many queries' worth of
        results is both correct and far more efficient than attaching
        per-query. No-op if reputation scoring is disabled or there are no
        results.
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
            Additional entries to exclude for this call only, merged with
            the instance exclusion list at call time. Accepts bare domains
            by url_to_exclude_entry() to exclude specific previously-seen
            pages (e.g. P3 re-searching the same attribute). Excluding a 
            previous source means next query will hit a different website 
            and not different webpage on the same site, as the same erroneous 
            information might appear on multiple pages of the same site. 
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
            returned them. reputation_score is left as None on every
            result — call attach_reputation() (ideally batched, see
            module docstring) to populate it. On API error, returns a
            RetrievalResult with error set and an empty results list —
            never raises.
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
        """
        Execute multiple searches sequentially.

        Exa's /search endpoint has no batch mode, so calls are issued one
        at a time. Each call goes through the cache independently — cached
        queries cost nothing regardless of batch size. Reputation is still
        NOT attached here — call attach_reputation() once on the combined
        results across all returned RetrievalResults.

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