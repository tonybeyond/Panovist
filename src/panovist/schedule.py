"""When the daily runs are due, and how they are doing. Pure functions."""

from __future__ import annotations

from datetime import date, datetime, timedelta, tzinfo

LATE_AFTER = 20 * 60  # seconds after a slot before a run that has not started counts as late


def run_due(now: datetime, hours: list[int], last_started: int | None) -> bool:
    """Whether the scheduler must write the day's briefings now.

    ``hours`` are the daily slots, ``last_started`` when the day's briefings were last started (a manual refresh
    counts), None if there are none. A slot is served once: the run is due when the latest slot already reached
    today began after the last start.
    """
    reached = [h for h in hours if h <= now.hour]
    if not reached:
        return False
    if last_started is None:
        return True
    slot = now.replace(hour=max(reached), minute=0, second=0, microsecond=0)
    return last_started < slot.timestamp()


def edition_kept(started: int, now: int, hours: list[int], tz: tzinfo) -> str:
    """The name under which a briefing started at ``started`` is kept when it is written again at ``now``.

    That is the hour of its slot, "06", or "00" before the first of the day. "" when it is replaced: a refresh within
    the same slot corrects the edition, and a past day written again has no new edition.
    """
    a, b = (datetime.fromtimestamp(t, tz) for t in (started, now))
    before, after = (max((h for h in hours if h <= t.hour), default=0) for t in (a, b))
    return f"{before:02d}" if a.date() == b.date() and before < after else ""


def last_slot(now: datetime, hours: list[int]) -> datetime:
    """The latest scheduled slot already reached: today's, or the last one of yesterday before the first of today."""
    reached = [h for h in hours if h <= now.hour]
    day = now if reached else now - timedelta(days=1)
    return day.replace(hour=max(reached or hours), minute=0, second=0, microsecond=0)


def schedule_state(now: datetime, slot: datetime, last_started: int | None, failed: int) -> str:
    """How the scheduled runs are doing, for a probe: ``ok``, ``late`` or ``failed``.

    ``slot`` is the latest slot reached, ``last_started`` when the briefings of that slot's day were last started
    (None if never), ``failed`` how many of them failed. ``late``: the slot is more than LATE_AFTER old and nothing
    has started since. Until then the run is simply awaited, and what the previous run left still counts.
    """
    if last_started is None or last_started < slot.timestamp():
        if (now - slot).total_seconds() > LATE_AFTER:
            return "late"
        return "ok"
    return "failed" if failed else "ok"


def tally(statuses: list[str]) -> str:
    """``["done", "empty", "done"]`` → ``"2 done, 1 empty"``, most frequent first; ``"nothing"`` when empty."""
    counts: dict[str, int] = {}
    for status in statuses:
        counts[status] = counts.get(status, 0) + 1
    return ", ".join(f"{n} {status}" for status, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))) or "nothing"


def purge_before(today: date, days: int) -> str:
    """The day before which the texts of unused articles are dropped, or "" when everything is kept."""
    return (today - timedelta(days=days)).isoformat() if days else ""
