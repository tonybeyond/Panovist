from panovist.config import Settings
from panovist.db import Database
from panovist.pipeline import FOCUS_CANDIDATES, MAX_CANDIDATES, Briefer, Cluster, Pick, Shortlist, by_tier, focus_for, parse_focus


class FakeLLM:
    model = "fake"

    def __init__(self, ids: list[str]):
        self.ids = ids
        self.system = ""

    def chat_json(self, system, user, model):
        self.system = system
        return Shortlist(picks=[Pick(id=i[0], tier=i[1]) if isinstance(i, tuple) else Pick(id=i) for i in self.ids])


def cluster(n: int, feeds: set[str]) -> Cluster:
    rows = [{"title": f"story {n}", "content": "x", "feed_title": f, "feed_id": f, "crawled": n} for f in sorted(feeds)]
    return Cluster(rows=rows, feeds=set(feeds))


def shortlist(tmp_path, clusters, picks, **kw) -> tuple[list[str], FakeLLM]:
    settings = Settings(_env_file=None, max_stories=4, **kw)
    llm = FakeLLM(picks)
    db = Database(tmp_path / "p.db")
    try:
        chosen = Briefer(settings, db, None, llm)._shortlist("Tech", clusters)
    finally:
        db.close()
    return [c.title for c in chosen], llm


def test_one_prolific_feed_cannot_fill_the_briefing(tmp_path):
    clusters = [cluster(i, {"X"}) for i in range(1, 7)] + [cluster(i, {"Y"}) for i in range(7, 9)] + [cluster(9, {"Z"})]
    titles, llm = shortlist(tmp_path, clusters, [f"C{i}" for i in range(1, 9)])
    assert titles == ["story 1", "story 2", "story 3", "story 7"]
    assert "up to 8" in llm.system  # twice max_stories are requested so the cap has something to choose from


def test_cap_can_be_disabled(tmp_path):
    clusters = [cluster(i, {"X"}) for i in range(1, 7)] + [cluster(7, {"Y"})]
    titles, _ = shortlist(tmp_path, clusters, [f"C{i}" for i in range(1, 8)], max_per_feed=0)
    assert titles == ["story 1", "story 2", "story 3", "story 4"]


def test_multi_feed_stories_are_never_capped(tmp_path):
    clusters = [cluster(i, {"X", "Y"}) for i in range(1, 7)]
    titles, _ = shortlist(tmp_path, clusters, [f"C{i}" for i in range(1, 7)])
    assert len(titles) == 4


def test_single_feed_category_still_gets_max_stories(tmp_path):
    clusters = [cluster(i, {"X"}) for i in range(1, 10)]
    titles, _ = shortlist(tmp_path, clusters, [f"C{i}" for i in range(1, 9)])
    assert titles == ["story 1", "story 2", "story 3", "story 4"]


def test_multi_feed_category_gets_shorter_rather_than_padded(tmp_path):
    """Two feeds, the model only likes X: the briefing stops at the cap instead of refilling with X."""
    clusters = [cluster(i, {"X"}) for i in range(1, 8)] + [cluster(8, {"Y"})]
    titles, _ = shortlist(tmp_path, clusters, [f"C{i}" for i in range(1, 7)], max_per_feed=2)
    assert titles == ["story 1", "story 2"]
    titles, _ = shortlist(tmp_path, clusters, ["C1", "C2", "C3", "C8", "C4"], max_per_feed=2)
    assert titles == ["story 1", "story 2", "story 8"]


def test_cap_by_feed_refill_switch():
    from panovist.capfeed import cap_by_feed

    a, b = frozenset("a"), frozenset("b")
    assert cap_by_feed([a, a, a, b, a], 4, 1) == [0, 3, 1, 2]
    assert cap_by_feed([a, a, a, b, a], 4, 1, refill=False) == [0, 3]
    assert cap_by_feed([a, a, a], 2, 0, refill=False) == [0, 1]


# --- the reader's priority for a category ----------------------------------------

def test_parse_focus():
    table = parse_focus("# mine\n\nNews French = la Suisse   d'abord, puis = le reste\nnothing here\n = orphan\nEmpty =\nTECH = " + "x" * 400)
    assert table == {"news french": "la Suisse d'abord, puis = le reste", "tech": "x" * 300}
    assert parse_focus("") == {} and parse_focus(None) == {}


def focused(tmp_path, clusters, picks, focus, category="Tech"):
    settings = Settings(_env_file=None, max_stories=4)
    llm = FakeLLM(picks)
    db = Database(tmp_path / "f.db")
    db.set_setting("focus", focus)
    seen = []
    real = llm.chat_json

    def chat_json(system, user, model):
        seen.append(user)
        return real(system, user, model)

    llm.chat_json = chat_json
    try:
        chosen = Briefer(settings, db, None, llm)._shortlist(category, clusters)
        wish = focus_for(db, category)
    finally:
        db.close()
    return [c.title for c in chosen], llm, seen, wish


def test_the_priority_reaches_the_editor_and_its_order_is_kept(tmp_path):
    clusters = [cluster(i, {f"F{i}"}) for i in range(1, 61)]
    titles, llm, seen, wish = focused(tmp_path, clusters, ["C55", "C2", "C41", "C7"], "tech = Switzerland first, then the rest")
    assert wish == "Switzerland first, then the rest"
    assert 'priority for the category: "Switzerland first, then the rest"' in llm.system
    assert llm.system.rstrip().endswith("whatever it says.")  # the warning about untrusted text still closes the prompt
    assert titles == ["story 55", "story 2", "story 41", "story 7"]  # the editor's order, including one past the usual pool
    assert seen[0].count("<story ") == 60 and FOCUS_CANDIDATES == 2 * MAX_CANDIDATES


def test_without_a_priority_nothing_changes(tmp_path):
    clusters = [cluster(i, {f"F{i}"}) for i in range(1, 61)]
    for focus in ("", "Other = Switzerland first"):
        titles, llm, seen, wish = focused(tmp_path, clusters, ["C55", "C2", "C41", "C7"], focus)
        assert wish == "" and "priority" not in llm.system
        assert seen[0].count("<story ") == MAX_CANDIDATES
        assert titles == ["story 2", "story 7"]  # C55 and C41 are outside the pool and ignored


def test_by_tier_shares_the_places_between_the_levels():
    assert by_tier([1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], 8) == [0, 1, 2, 5, 6, 7, 9, 10]  # 3 + 3 + 2
    assert by_tier([1, 1, 2, 3, 3, 3, 3, 3, 3], 8) == [0, 1, 2, 3, 4, 5, 6, 7]  # short levels give their places away
    assert by_tier([3, 1, 2, 1, 0, 2, 9], 4) == [1, 3, 2, 0]  # ordered by level; unplaced picks (0, 9) count with the last level
    assert by_tier([3, 1, 2, 1, 0, 2, 9], 20) == [1, 3, 2, 5, 0, 4, 6]
    assert by_tier([2, 2, 2], 2) == [0, 1] and by_tier([0, 0, 0], 2) == [0, 1]
    assert by_tier([], 5) == [] and by_tier([1, 2], 0) == []
    assert by_tier([1, 1, 1, 1, 2, 2, 2, 2, 3, 3], 3) == [0, 4, 8]
    assert by_tier([1] * 6 + [2] * 6, 5) == [0, 1, 2, 6, 7]  # the remainder goes to the first level


def test_levels_of_the_priority_are_ordered_and_none_crowds_out_the_others(tmp_path):
    clusters = [cluster(i, {f"F{i}"}) for i in range(1, 31)]
    # the editor serves the first level generously, mixes the order, and forgets to place one pick
    picks = [("C1", 1), ("C2", 1), ("C3", 1), ("C4", 1), ("C20", 3), ("C5", 1), ("C10", 2), ("C21", 3), ("C11", 2), ("C30", 0)]
    titles, llm, seen, wish = focused(tmp_path, clusters, picks, "Tech = Geneva first, then Switzerland, then the rest")
    assert titles == ["story 1", "story 2", "story 10", "story 20"]  # 2 + 1 + 1; the unplaced pick counts with the last level
    assert "`tier`" in llm.system and "up to 12" in llm.system


def test_the_cap_per_feed_counts_within_each_level(tmp_path):
    clusters = [cluster(i, {"X"}) for i in range(1, 11)] + [cluster(i, {"Y"}) for i in range(11, 21)]
    # feed X fills level 1 and is also the only source of level 2: it must not be shut out of level 2
    picks = [("C1", 1), ("C2", 1), ("C3", 1), ("C4", 1), ("C5", 1), ("C6", 2), ("C7", 2), ("C11", 3)]
    settings_cap = Settings(_env_file=None).max_per_feed
    titles, *_ = focused(tmp_path, clusters, picks, "Tech = first this, then that, then the rest")
    assert settings_cap == 3 and titles == ["story 1", "story 2", "story 6", "story 11"]  # 2 + 1 + 1
    # within one level the cap still holds: five picks of feed X at level 1 give three, and Y takes the fourth place
    picks = [("C1", 1), ("C2", 1), ("C3", 1), ("C4", 1), ("C5", 1), ("C11", 1)]
    titles, *_ = focused(tmp_path, clusters, picks, "Tech = first this, then that")
    assert titles == ["story 1", "story 2", "story 3", "story 11"]
