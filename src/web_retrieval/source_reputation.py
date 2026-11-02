"""
Domain reputation scores from the OpenPageRank API.

The score is a proxy for reputation, not a claim of correctness. It is a
property of a domain, so this module knows nothing about queries, entities
or attributes. OpenPageRank's 0-10 score is divided by ten to give a value
in [0, 1].

- A domain OpenPageRank does not know gets None, not 0.0, since many
  legitimate sources of rare entities are poorly linked or not crawled.
  Unknown does not mean unreliable.
- Scores are cached per domain in their own store, separate from the
  retrieval cache, and kept forever by default for reproducibility.
- Lookups never raise and never block retrieval. A failed or rate-limited
  lookup returns None and is not cached, so a later run retries it. A
  domain reported as unindexed (found=false) is a real answer and is cached.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

_OPR_BASE_URL = "https://openpagerank.keywordseverywhere.com"
_OPR_BATCH_LIMIT = 100                  # domains per bulk request (OpenPageRank's limit)


def _hostname(url: str) -> Optional[str]:
    """Return the lowercased host of a URL with a leading "www." stripped,
    e.g. "https://www.nytimes.com/..." -> "nytimes.com". None if the URL
    has no host.

    Stripping "www." only keeps the cache from storing both forms.
    OpenPageRank reduces hosts to the registered domain itself.
    """
    try:
        host = urlparse(url).hostname
    except Exception:
        return None
    if not host:
        return None
    host = host.lower()
    return host[4:] if host.startswith("www.") else host


# ---------------------------------------------------------------------------
# Disk-backed domain store
# ---------------------------------------------------------------------------

class ReputationStore:
    """Domain cache in one JSON file:
    {domain: {"score": float | None, "fetched_at": float}}.

    The whole store is held in memory and rewritten atomically after every
    update, since a run sees at most a few thousand domains.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data: Dict[str, dict] = self._load()

    def _load(self) -> Dict[str, dict]:
        """Load the store, or start empty if the file is missing or unreadable."""
        if not self._path.exists():
            return {}
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Reputation cache read failed, starting fresh: %s", e)
            return {}

    def _save(self) -> None:
        """Write the store through a temporary file and an atomic replace."""
        tmp = self._path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
            tmp.replace(self._path)  # atomic on POSIX
        except Exception as e:
            logger.warning("Reputation cache write failed: %s", e)

    def get(self, domain: str, ttl_seconds: Optional[int]) -> Optional[dict]:
        """Return the cached entry, or None if absent or older than
        ttl_seconds (None = never stale)."""
        entry = self._data.get(domain)
        if entry is None:
            return None
        if ttl_seconds is not None and time.time() - entry.get("fetched_at", 0) > ttl_seconds:
            return None  # stale -> treat as a miss, caller will refetch
        return entry

    def set(self, domain: str, score: Optional[float]) -> None:
        """Store a score (None for an unindexed domain) and save."""
        self._data[domain] = {"score": score, "fetched_at": time.time()}
        self._save()


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

class ReputationScorer:
    """Client for OpenPageRank's bulk domain endpoint.

    Args:
        api_key: OpenPageRank API key. Falls back to the OPR_API_KEY
            environment variable.
        cache_path: Path of the domain cache. None disables caching, so
            every call spends API quota again.
        ttl_seconds: How long a cached score is trusted. None (default)
            keeps it forever, for reproducibility.
        timeout_s: HTTP timeout per bulk request.

    Raises:
        ValueError: If no API key is given or set.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        cache_path: Optional[str | Path] = ".reputation_cache/domains.json",
        ttl_seconds: Optional[int] = None,   # None = cache forever (default, for reproducibility)
        timeout_s: float = 10.0,
    ) -> None:
        self._api_key = api_key or os.environ.get("OPR_API_KEY", "")
        if not self._api_key:
            raise ValueError(
                "OpenPageRank API key not provided. "
                "Pass api_key= or set the OPR_API_KEY environment variable."
            )
        self._ttl = ttl_seconds
        self._timeout = timeout_s
        self._store = ReputationStore(cache_path) if cache_path is not None else None

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def score_urls(self, urls: List[str]) -> Dict[str, Optional[float]]:
        """Score a list of result URLs.

        Returns {url: score or None} with one entry per input URL. URLs on
        the same domain share that domain's score. Domains are deduplicated
        and looked up in bulk requests of up to 100.
        """
        url_to_domain: Dict[str, Optional[str]] = {u: _hostname(u) for u in urls}
        domains = sorted({d for d in url_to_domain.values() if d})
        domain_scores = self._score_domains(domains)
        return {u: (domain_scores.get(d) if d else None) for u, d in url_to_domain.items()}

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _score_domains(self, domains: List[str]) -> Dict[str, Optional[float]]:
        """Score domains from the cache first, then in bulk requests for the
        rest. Only answered lookups are cached."""
        result: Dict[str, Optional[float]] = {}
        to_fetch: List[str] = []

        for d in domains:
            cached = self._store.get(d, self._ttl) if self._store else None
            if cached is not None:
                result[d] = cached["score"]
            else:
                to_fetch.append(d)

        for i in range(0, len(to_fetch), _OPR_BATCH_LIMIT):
            batch = to_fetch[i : i + _OPR_BATCH_LIMIT]
            fetched = self._fetch_batch(batch)
            for d in batch:
                if d not in fetched:
                    result[d] = None   # transient miss, not cached
                    continue
                score = fetched[d]
                result[d] = score
                if self._store:
                    self._store.set(d, score)

        return result

    def _fetch_batch(self, domains: List[str]) -> Dict[str, Optional[float]]:
        """Request one bulk lookup.

        Returns {domain: score or None} for the domains OpenPageRank
        answered. A domain present with None is unindexed (a real answer).
        A domain missing from the dict was not answered (a transient
        failure). Subdomains listed under "hosts" get the registered
        domain's score. Returns {} if the request fails.
        """
        if not domains:
            return {}
        try:
            resp = requests.post(
                f"{_OPR_BASE_URL}/v1/domains/bulk",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json={"domains": domains, "include_history": False},
                timeout=self._timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as e:
            logger.warning("OpenPageRank batch lookup failed for %d domains: %s", len(domains), e)
            return {}

        out: Dict[str, Optional[float]] = {}
        for r in payload.get("results", []):
            domain = (r.get("domain") or "").lower()
            if not domain:
                continue
            found = bool(r.get("found", False))
            try:
                score = float(r.get("open_page_rank") or 0) / 10.0 if found else None
            except (TypeError, ValueError):
                continue  # transient miss, not cached
            out[domain] = score
            # The API reduces subdomains to the registered domain and lists
            # the original hosts under "hosts". Each host gets the domain
            # score, since reputation is domain-level by design.
            for h in r.get("hosts") or []:
                host = (h.get("host") or "").lower()
                if host.startswith("www."):
                    host = host[4:]
                if host:
                    out[host] = score
        return out