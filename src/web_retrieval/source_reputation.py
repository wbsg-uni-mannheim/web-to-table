"""
source_reputation.py

Domain-level source reputation scoring via the OpenPageRank API.

This module answers a single question -- "how reputable is this domain?"
-- as a value in [0, 1], or None when no signal is available. It knows
nothing about queries, entities, or attributes: reputation is a property
of a domain, not of a retrieval.

Design notes
------------
- Cached at domain granularity, in its own store, separate from
  RetrievalCache (which is keyed on query + retrieval config). A domain's
  reputation doesn't change per query, so it is fetched once and reused
  across every entity, attribute, and pipeline that ever surfaces that
  domain. Default TTL is 30 days, matching OpenPageRank's monthly
  refresh cadence.
- Missing data is never treated as evidence of low quality. A domain
  OpenPageRank has no record for gets score=None, not 0.0 -- the same
  null-over-forced-value principle used elsewhere in this project (e.g.
  extraction: "if no source provides the relevant information, output
  null instead of forcing a value"). Forcing unscored domains to 0 would
  systematically penalise small/authoritative tail sources (e.g. a city's
  own municipal site) purely for being under-indexed, which is exactly
  the wrong bias for a benchmark that deliberately includes tail entities.
- Never raises and never blocks retrieval. A failed or rate-limited API
  call degrades to None for the affected domains and is NOT cached, so a
  later run will retry it. A domain OpenPageRank explicitly reports as
  unindexed (found=false) IS cached, since that's a real answer, not a
  transient failure.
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
# _DEFAULT_TTL_SECONDS = 30 * 24 * 3600   # 30 days ~ OpenPageRank's monthly refresh cadence


def _hostname(url: str) -> Optional[str]:
    """
    Extract a cache-friendly hostname from a URL, e.g.
    "https://www.nytimes.com/2026/..." -> "nytimes.com".

    Strips a leading "www." purely for our own cache-hit consistency;
    OpenPageRank reduces to the registered domain server-side regardless,
    so this only avoids caching "nytimes.com" and "www.nytimes.com" as
    two separate entries on our side.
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
    """
    Flat JSON disk cache: {domain: {"score": float|None, "fetched_at": float}}.

    Domain counts for this project are small (a few hundred to low
    thousands across all three datasets), so the whole store is kept in
    memory and rewritten atomically after every update, rather than one
    file per domain the way RetrievalCache works.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data: Dict[str, dict] = self._load()

    def _load(self) -> Dict[str, dict]:
        if not self._path.exists():
            return {}
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Reputation cache read failed, starting fresh: %s", e)
            return {}

    def _save(self) -> None:
        tmp = self._path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
            tmp.replace(self._path)  # atomic on POSIX
        except Exception as e:
            logger.warning("Reputation cache write failed: %s", e)

    def get(self, domain: str, ttl_seconds: Optional[int]) -> Optional[dict]:
        entry = self._data.get(domain)
        if entry is None:
            return None
        if ttl_seconds is not None and time.time() - entry.get("fetched_at", 0) > ttl_seconds:
            return None  # stale -> treat as a miss, caller will refetch
        return entry

    def set(self, domain: str, score: Optional[float]) -> None:
        self._data[domain] = {"score": score, "fetched_at": time.time()}
        self._save()


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

class ReputationScorer:
    """
    Thin client for OpenPageRank's bulk domain-score endpoint.

    Parameters
    ----------
    api_key:
        OpenPageRank API key. Falls back to the OPR_API_KEY environment
        variable.
    cache_path:
        Path to the domain-level disk cache. Pass None to disable caching
        (not recommended -- every call would re-spend API quota).
    ttl_seconds:
        How long a cached score is trusted before being refetched.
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
        """
        Score a list of result URLs.

        Returns {url: score_or_None}, one entry per input URL (URLs on
        the same domain all get that domain's score), so callers can zip
        this straight back onto the SearchResults they came from.
        """
        url_to_domain: Dict[str, Optional[str]] = {u: _hostname(u) for u in urls}
        domains = sorted({d for d in url_to_domain.values() if d})
        domain_scores = self._score_domains(domains)
        return {u: (domain_scores.get(d) if d else None) for u, d in url_to_domain.items()}

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _score_domains(self, domains: List[str]) -> Dict[str, Optional[float]]:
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
        """
        Returns {domain: score_or_None} for domains OpenPageRank actually
        answered about. A domain absent from this dict (vs. present with
        score=None) is what distinguishes a transient failure from a real
        "unindexed" answer -- callers check dict membership, not a flag.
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
            # API reduces subdomains to the registered domain and lists the
            # original hosts under "hosts" -- key each host by the DOMAIN score
            # (domain-level reputation by design; host scores penalize small
            # subdomains).
            for h in r.get("hosts") or []:
                host = (h.get("host") or "").lower()
                if host.startswith("www."):
                    host = host[4:]
                if host:
                    out[host] = score
        return out