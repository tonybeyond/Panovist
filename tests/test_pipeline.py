from panovist.config import Settings
from panovist.db import Database
from panovist.pipeline import Briefer, Cluster, Pick, Shortlist


class FakeLLM:
    model = "fake"

    def __init__(self, ids: list[str]):
        self.ids = ids
        self.system = ""

    def chat_json(self, system, user, model):
        self.system = system
        return Shortlist(picks=[Pick(id=i) for i in self.ids])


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
