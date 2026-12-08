"""On-demand coverage of one story: which outlets report on it, according to a web search.

The result only says what a search found. Outlets may carry a label kept by hand by the user; with no labels
the grouping still works.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .config import Settings
from .db import Database
from .evidence import site_of
from .llm import LLM, LLMError
from .searx import Searx, SearxError

log = logging.getLogger("panovist")

SEARCH_CATEGORIES = "general,news"
MAX_ARTICLES = 3  # article links kept per outlet
ERROR_CHARS = 300


def parse_outlets(text: str) -> dict[str, str]:
    """Parse the user's table, one ``domain = label`` per line; a later line for a domain wins."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        domain, label = line.split("=", 1)
        domain = domain.strip().lower()
        for prefix in ("https://", "http://"):
            if domain.startswith(prefix):
                domain = domain[len(prefix):]
                break
        domain = domain.split("/", 1)[0].removeprefix("www.")
        label = label.strip()
        if domain and label:
            out[domain] = label
    return out


def _host(site: str) -> str:
    return site.strip().lower().removeprefix("www.")


def label_of(site: str, outlets: dict[str, str]) -> str:
    """Label of a site: exact match, else the longest table domain it is a subdomain of, else ""."""
    site = _host(site)
    if site in outlets:
        return outlets[site]
    best = ""
    for domain in outlets:
        if site.endswith("." + domain) and len(domain) > len(best):
            best = domain
    return outlets[best] if best else ""


@dataclass(frozen=True)
class Hit:
    url: str
    title: str
    site: str
    snippet: str = ""


def summarize(hits: list[Hit], outlets: dict[str, str]) -> dict:
    """Group hits by outlet and compare them with the user's table."""
    grouped: dict[str, dict] = {}
    for h in hits:
        entry = grouped.setdefault(h.site, {"site": h.site, "label": label_of(h.site, outlets), "articles": []})
        articles = entry["articles"]
        if len(articles) < MAX_ARTICLES and all(a["url"] != h.url for a in articles):
            articles.append({"url": h.url, "title": h.title})
    found = list(grouped.values())

    counts: dict[str, int] = {}
    for o in found:
        counts[o["label"]] = counts.get(o["label"], 0) + 1
    named = sorted((k for k in counts if k), key=lambda k: (-counts[k], k.casefold(), k))
    labels = [{"label": k, "count": counts[k]} for k in named]
    if counts.get(""):
        labels.append({"label": "", "count": counts[""]})

    sites = [_host(o["site"]) for o in found]
    missing = [
        {"site": d, "label": label}
        for d, label in sorted(outlets.items())
        if not any(s == d or s.endswith("." + d) for s in sites)
    ]
    return {"outlets": found, "labels": labels, "missing": missing}


def relevant(story: np.ndarray, candidates: np.ndarray, threshold: float) -> list[int]:
    """Indices of the candidate rows whose cosine similarity with the story vector is at least ``threshold``."""
    candidates = np.asarray(candidates, dtype=np.float64)
    story = np.asarray(story, dtype=np.float64).ravel()
    if candidates.size == 0 or candidates.ndim != 2:
        return []
    norm = float(np.linalg.norm(story))
    norms = np.linalg.norm(candidates, axis=1)
    if norm == 0:
        return []
    ok = norms > 0
    sims = np.zeros(len(candidates))
    sims[ok] = candidates[ok] @ story / (norms[ok] * norm)
    return [int(i) for i in np.flatnonzero(ok & (sims >= threshold))]


class Coverer:
    def __init__(self, settings: Settings, db: Database, searx: Searx, llm: LLM):
        self.s = settings
        self.db = db
        self.searx = searx
        self.llm = llm

    def run(self, cid: int) -> None:
        """Run coverage ``cid`` (created by ``db.start_coverage``); it always ends as done or failed."""
        try:
            results = self._run(cid)
        except (SearxError, LLMError) as exc:
            log.warning("coverage %s failed: %s", cid, exc)
            self.db.finish_coverage(cid, "failed", str(exc)[:ERROR_CHARS])
            return
        except Exception as exc:  # the page must end in a visible state
            log.exception("coverage %s failed", cid)
            self.db.finish_coverage(cid, "failed", f"{type(exc).__name__}: {exc}"[:ERROR_CHARS])
            return
        self.db.finish_coverage(cid, "done", results=results)

    def _run(self, cid: int) -> dict:
        row = self.db.coverage(cid)
        if row is None:
            raise LookupError("coverage not found")
        outcome = self.searx.search(
            row["query"], language=self.s.language, categories=SEARCH_CATEGORIES, max_results=self.s.coverage_results
        )
        hits: list[Hit] = []
        for r in outcome.results:
            site = site_of(r.url) if r.url.startswith(("http://", "https://")) else ""
            if site:
                hits.append(Hit(r.url, r.title, site, r.snippet))
        kept = hits
        if hits:
            vectors = self.llm.embed([row["context"]] + [f"{h.title}. {h.snippet}" for h in hits])
            kept = [hits[i] for i in relevant(vectors[0], vectors[1:], self.s.coverage_min_similarity)]
        summary = summarize(kept, parse_outlets(self.db.get_setting("outlets")))
        summary["found"] = len(outcome.results)
        summary["kept"] = len(kept)
        return summary


def build_coverer(settings: Settings, db: Database, searx: Searx) -> Coverer:
    llm = LLM(
        settings.llm_api,
        settings.llm_url,
        settings.llm_model,
        settings.embed_model,
        api_key=settings.llm_key,
        timeout=settings.llm_timeout,
    )
    return Coverer(settings, db, searx, llm)
