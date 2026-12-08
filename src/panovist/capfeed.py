def cap_by_feed(feed_sets: list[frozenset[str]], limit: int, per_feed: int) -> list[int]:
    """Return story indices selected by order while limiting single-feed dominance.

    Non-single-feed stories (0 or 2+ feeds) are always eligible and never count
    against a feed cap. Single-feed stories are capped per feed during the main
    walk; any skipped stories are appended afterward if needed to reach ``limit``.
    """
    if limit <= 0:
        return []

    if per_feed <= 0:
        return list(range(min(limit, len(feed_sets))))

    kept: list[int] = []
    skipped: list[int] = []
    single_feed_counts: dict[str, int] = {}

    for index, feeds in enumerate(feed_sets):
        if len(kept) >= limit:
            break

        if len(feeds) == 1:
            feed = next(iter(feeds))
            count = single_feed_counts.get(feed, 0)

            if count >= per_feed:
                skipped.append(index)
                continue

            single_feed_counts[feed] = count + 1

        kept.append(index)

    # The cap must not make the briefing shorter than needed; restore skipped
    # stories in their original order until the limit is reached.
    if len(kept) < limit:
        kept.extend(skipped[: limit - len(kept)])

    return kept
