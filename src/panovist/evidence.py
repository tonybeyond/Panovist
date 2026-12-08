"""Utilities for checking quotations against source documents."""

import ipaddress
import re
import unicodedata
from urllib.parse import urlsplit

_SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu"}

_TRANSLATION = str.maketrans({
    "«": '"', "»": '"', "“": '"', "”": '"', "„": '"',
    "‘": "'", "’": "'", "‚": "'", "`": "'",
    "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-",
    "…": "...",
})


def site_of(url: str) -> str:
    """Return the publisher site for a URL."""
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return ""

    if not host:
        return ""

    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return host

    labels = host.split(".")
    if len(labels) <= 2:
        return host

    if len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVEL:
        return ".".join(labels[-3:])

    return ".".join(labels[-2:])


def normalize(text: str) -> str:
    """Normalize text for quotation comparison."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_TRANSLATION)
    text = text.casefold()
    text = re.sub(r"\s+", " ", text).strip()

    # Remove spaces adjacent to double quotes, then spaces before French punctuation.
    text = re.sub(r' *" *', '"', text)
    text = re.sub(r" (?=[:;!?%])", "", text)
    return text


def quote_supported(quote: str, text: str, min_chars: int = 20) -> bool:
    """Return whether quote occurs in text with at least min_chars characters."""
    q = normalize(quote)
    return len(q) >= min_chars and q in normalize(text)


def similarity(a: str, b: str, k: int = 5) -> float:
    """Return Jaccard similarity of the k-word shingles of two texts."""
    if k <= 0:
        return 0.0

    def shingles(text: str) -> set[tuple[str, ...]]:
        words = normalize(text).split()
        if len(words) < k:
            return set()
        return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}

    sa = shingles(a)
    sb = shingles(b)
    if not sa or not sb:
        return 0.0

    return len(sa & sb) / len(sa | sb)


def independent_origins(docs: list[tuple[str, str]], threshold: float = 0.5) -> list[list[int]]:
    """Group document indices that share a site or very similar text."""
    n = len(docs)
    if n == 0:
        return []

    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1

    sites = [site_of(url) for url, _ in docs]

    for i in range(n):
        for j in range(i + 1, n):
            if sites[i] and sites[i] == sites[j]:
                union(i, j)
            elif similarity(docs[i][1], docs[j][1]) >= threshold:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    return sorted(groups.values(), key=lambda group: group[0])
