"""Group articles about the same event, and drop exact duplicates."""

from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np

_TRACKING = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "xtor", "at_medium", "at_campaign")


def canonical_url(url: str) -> str:
    """URL without fragment, tracking parameters or trailing slash, for duplicate detection."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url.strip()
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not k.lower().startswith(_TRACKING)]
    host = parts.netloc.lower().removeprefix("www.")
    return urlunsplit((parts.scheme.lower(), host, parts.path.rstrip("/"), urlencode(query), ""))


def greedy_clusters(vectors: np.ndarray, threshold: float) -> list[list[int]]:
    """Single pass: each row joins the closest cluster centroid above ``threshold``, else starts one.

    Rows are taken in order, so pass them oldest first.
    """
    if len(vectors) == 0:
        return []
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.where(norms == 0, 1.0, norms)
    clusters: list[list[int]] = []
    sums: list[np.ndarray] = []
    for i, v in enumerate(unit):
        best, best_sim = -1, threshold
        if sums:
            centroids = np.stack(sums)
            centroids = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
            sims = centroids @ v
            j = int(np.argmax(sims))
            if sims[j] >= best_sim:
                best, best_sim = j, float(sims[j])
        if best == -1:
            clusters.append([i])
            sums.append(v.copy())
        else:
            clusters[best].append(i)
            sums[best] += v
    return clusters
