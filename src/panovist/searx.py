"""Small client for the JSON search API of a SearXNG instance."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Any

import httpx


class SearxError(RuntimeError):
    """Raised when a SearXNG search cannot be completed."""


@dataclass(frozen=True)
class SearchResult:
    url: str
    title: str
    snippet: str
    engines: tuple[str, ...]
    published: str | None


@dataclass(frozen=True)
class SearchOutcome:
    results: tuple[SearchResult, ...]
    unresponsive: tuple[str, ...]


def _collapse_whitespace(value: Any) -> str:
    """Convert a value to text and collapse whitespace runs."""
    if value is None:
        return ""
    return " ".join(str(value).split())


def _parse_engines(item: dict[str, Any]) -> tuple[str, ...]:
    """Extract engine names from a SearXNG result item."""
    engines = item.get("engines")
    if isinstance(engines, list):
        return tuple(engine for engine in engines if isinstance(engine, str))

    engine = item.get("engine")
    if isinstance(engine, str):
        return (engine,)

    return ()


def _parse_results(data: dict[str, Any]) -> tuple[SearchResult, ...]:
    """Parse and deduplicate valid result items."""
    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        return ()

    seen: set[str] = set()
    results: list[SearchResult] = []

    for item in raw_results:
        if not isinstance(item, dict):
            continue

        url = item.get("url")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            continue

        if url in seen:
            continue
        seen.add(url)

        title = _collapse_whitespace(item.get("title") or "")
        snippet = _collapse_whitespace(item.get("content") or "")[:500]
        engines = _parse_engines(item)

        published_raw = item.get("publishedDate")
        published = (
            published_raw
            if isinstance(published_raw, str) and published_raw != ""
            else None
        )

        results.append(
            SearchResult(
                url=url,
                title=title,
                snippet=snippet,
                engines=engines,
                published=published,
            )
        )

    return tuple(results)


def _parse_unresponsive(data: dict[str, Any]) -> tuple[str, ...]:
    """Parse unresponsive engine entries into readable strings."""
    raw = data.get("unresponsive_engines")
    if not isinstance(raw, list):
        return ()

    values: list[str] = []
    for entry in raw:
        if isinstance(entry, list) and len(entry) == 2:
            values.append(f"{entry[0]}: {entry[1]}")

    return tuple(values)


def _parse_outcome(data: dict[str, Any]) -> SearchOutcome:
    """Parse a complete SearXNG JSON object."""
    return SearchOutcome(
        results=_parse_results(data),
        unresponsive=_parse_unresponsive(data),
    )


def _truncate(outcome: SearchOutcome, max_results: int) -> SearchOutcome:
    """Apply the requested result limit to a cached outcome."""
    if max_results <= 0:
        return SearchOutcome(results=(), unresponsive=outcome.unresponsive)

    if max_results >= len(outcome.results):
        return outcome

    return SearchOutcome(
        results=outcome.results[:max_results],
        unresponsive=outcome.unresponsive,
    )


class Searx:
    """Small client for the SearXNG JSON search endpoint."""

    def __init__(
        self,
        base_url: str,
        client: httpx.Client | None = None,
        min_interval: float = 3.0,
        cache_ttl: float = 3600.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialise the client, cache, and throttle state."""
        self._base_url = base_url.rstrip("/")
        self._client = client if client is not None else httpx.Client(timeout=20.0)
        self._min_interval = min_interval
        self._cache_ttl = cache_ttl
        self._sleep = sleep
        self._clock = clock
        self._cache: dict[
            tuple[str, str, str, str | None], tuple[float, SearchOutcome]
        ] = {}
        self._last_request_started: float | None = None
        self._lock = Lock()

    def search(
        self,
        query: str,
        *,
        language: str = "fr",
        categories: str = "general",
        time_range: str | None = None,
        max_results: int = 10,
    ) -> SearchOutcome:
        """Search the SearXNG instance and return a truncated outcome."""
        with self._lock:
            key = (query, language, categories, time_range)
            now = self._clock()

            cached = self._cache.get(key)
            if cached is not None:
                cached_at, outcome = cached
                if now - cached_at < self._cache_ttl:
                    return _truncate(outcome, max_results)

            if self._last_request_started is not None:
                remaining = self._min_interval - (now - self._last_request_started)
                if remaining > 0:
                    self._sleep(remaining)

            self._last_request_started = self._clock()

            params = {
                "q": query,
                "format": "json",
                "language": language,
                "categories": categories,
            }
            if time_range is not None:
                params["time_range"] = time_range

            try:
                response = self._client.get(
                    f"{self._base_url}/search",
                    params=params,
                )
            except httpx.HTTPError as exc:
                raise SearxError(f"SearXNG request failed: {exc}") from exc

            if response.status_code != 200:
                message = f"SearXNG returned HTTP status {response.status_code}"
                if response.status_code == 403:
                    message += "; enable the JSON format in SearXNG"
                raise SearxError(message)

            try:
                data = response.json()
            except (TypeError, ValueError) as exc:
                raise SearxError("SearXNG returned invalid JSON") from exc

            if not isinstance(data, dict):
                raise SearxError("SearXNG JSON response is not an object")

            outcome = _parse_outcome(data)
            self._cache[key] = (self._clock(), outcome)

            return _truncate(outcome, max_results)
