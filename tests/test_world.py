"""The "World" page: titles read in addresses, ranking, filters, map."""

import dataclasses
import re
import time
from html import unescape

import pytest
from fastapi.testclient import TestClient

from panovist.db import Database
from panovist.gdelt import FIPS_TO_ISO, parse_export
from panovist.texts import TEXT
from panovist.web import create_app
from panovist.world import (
    PERIODS,
    READ,
    SHOWN,
    Atlas,
    Filters,
    World,
    bounds,
    judged,
    site,
    step,
    stories,
    title,
    where,
)
from test_gdelt import row
from test_web import make_settings

NOW = int(time.time())
SLOT = NOW - NOW % 900
ATLAS = Atlas.load()
(EVENT,) = parse_export(row(1))


def event(n, **kw):
    return dataclasses.replace(EVENT, id=n, **{"url": f"https://news.test/some-title-for-article-number-x{n}y", **kw})


def fill(db, *events, slot=SLOT):
    db.add_gdelt(slot, list(events))


@pytest.fixture
def env(tmp_path):
    settings = make_settings(tmp_path, gdelt=True, auth="none", language="en")
    db = Database(settings.db_path)
    with TestClient(create_app(settings), follow_redirects=False) as c:
        yield c, db


# --- addresses ---------------------------------------------------------------------

@pytest.mark.parametrize(("url", "expected"), [
    ("https://a.test/2026/12/30/russia-fires-missiles-on-kyiv.html", "Russia fires missiles on kyiv"),
    ("https://a.test/news/26853214.rival-protesters-come-blows/", "Rival protesters come blows"),
    ("https://a.test/2026-12-30-two-people-hurt-in-fire", "Two people hurt in fire"),
    ("https://a.test/storm-kills-6-in-texas-279530239", "Storm kills 6 in texas"),
    ("https://a.test/x/gr%C3%A8ve-g%C3%A9n%C3%A9rale-%C3%A0-paris-demain", "Grève générale à paris demain"),
    ("https://a.test/%3Cscript%3E-one-two-three-four%E2%80%AE", "Script one two three four"),
    ("https://a.test/articles/a1850295.html", ""),
    ("https://a.test/", ""),
    ("https://[bad/one-two-three-four", ""),
    ("", ""),
])
def test_title(url, expected):
    assert title(url) == expected


def test_site():
    assert [site(u) for u in ("https://www.a.test:8/x", "https://[bad", "")] == ["a.test", "", ""]


# --- ranking -------------------------------------------------------------------------

def rows(*urls, **kw):
    base = {"slot": 1, "code": "190", "place": "P", "country": "UA", "goldstein": -10.0, "events": 1}
    return [base | {"url": u} | kw for u in urls]


def test_the_most_reprinted_comes_first_and_a_chain_counts_once():
    chain = rows(*[f"https://nbc{i}.test/news/big-sale-at-the-store/1" for i in range(5)])
    wire = rows("https://a.test/1/war-comes-to-the-town", "https://b.test/z/War-comes-to-the-town.html")
    listed, total, articles = stories(chain + wire)
    assert (total, articles) == (2, 7)
    assert [(len(s["pages"]), len(s["sites"]), s["title"]) for s in listed] == [
        (2, 2, "War comes to the town"), (1, 5, "Big sale at the store")]


def test_what_happens_nowhere_comes_last():
    lost = rows(*[f"https://a{i}.test/{i}/prices-drop-at-the-store" for i in range(5)], country="")
    listed, *_ = stories(lost + rows("https://b.test/one-two-three-four"))
    assert [s["country"] for s in listed] == ["UA", ""]


def test_the_gravest_event_speaks_for_a_story_and_untitled_ones_stay_apart():
    a = rows("https://a.test/one-two-three-four", goldstein=-4.0, code="120") + rows("https://b.test/one-two-three-four", code="194")
    assert stories(a)[0][0]["code"] == "194"
    assert stories(rows("https://a.test/1", "https://a.test/2"))[1] == 2


def test_a_story_is_listed_under_the_type_read_in_its_title():
    listed, *_ = stories(rows(*[f"https://a.test/{t}" for t in ("war-in-the-town", "storm-hits-the-town", "nobody-read-this-title", "talks-on-the-town")]))
    kinds = {"War in the town": "19", "Storm hits the town": "none", "Nobody read this title": "", "Talks on the town": "11"}

    def shown(**filters):
        return {s["title"]: (s["root"], s["grave"]) for s in judged(listed, kinds, Filters(**filters))}

    unread = {"Nobody read this title": ("19", True)}
    assert shown() == {"War in the town": ("19", True), "Talks on the town": ("11", False)} | unread
    assert shown(kind="material") == shown(level="extreme") == shown(level="high") == {"War in the town": ("19", True)} | unread
    assert shown(kind="verbal") == {"Talks on the town": ("11", False)} | unread


def test_the_place_of_what_is_left_out_goes_to_the_next():
    listed, *_ = stories(rows(*[f"https://a.test/story-of-the-town-{i}x" for i in range(READ + 5)]))
    assert len(listed) == READ and len(judged(listed, {}, Filters())) == SHOWN
    out = {s["title"]: "none" for s in listed[: READ - SHOWN]}
    assert judged(listed, out, Filters())[0]["title"] == listed[READ - SHOWN]["title"]


def test_colours_cover_every_count():
    for highest in (1, 2, 3, 5, 7, 40, 2904, 10**6):
        lows = bounds(highest)
        assert lows[0] == 1 and lows == sorted(set(lows)) and lows[-1] <= highest and len(lows) <= 5
        assert (step(0, lows), step(1, lows), step(highest, lows)) == (0, 1, len(lows))
    assert bounds(0) == [] and step(0, []) == 0


# --- filters ---------------------------------------------------------------------------

def test_unknown_filters_fall_back_and_links_keep_the_others():
    f = Filters.read({"period": "9y", "country": "ZZ", "kind": "x", "level": "'", "region": "moon", "q": "  a\x00\n b "}, ATLAS)
    assert f == Filters(q="a b") and f.link() == "/world?q=a+b"
    f = Filters.read({"period": "7d", "country": "UA", "region": "europe"}, ATLAS)
    assert f.link(country="") == "/world?period=7d&region=europe" and Filters().link() == "/world"
    assert len(Filters.read({"q": "x" * 999}, ATLAS).q) == 80 and len(Filters(q="a " * 40).words) == 6


def test_filters_select_the_events(tmp_path):
    db = Database(tmp_path / "p.db")
    fill(db, event(1, country="UA", quad=4, goldstein=-10.0, url="https://a.test/100%_sure-it-is-war"),
         event(2, country="UA", quad=3, goldstein=-4.0), event(3, country="FR", quad=4, goldstein=-7.0, actor1="NURSE"))
    fill(db, event(4, country="RU"), slot=SLOT - 3 * 86400)
    w = World(db, lambda: NOW)

    def seen(**kw):
        v = w.view(Filters(**kw))
        return {c: n["articles"] for c, n in v["counts"].items()}, v["articles"]

    assert seen() == ({"UA": 2, "FR": 1}, 3)
    assert seen(period="7d") == ({"UA": 2, "FR": 1, "RU": 1}, 4)
    assert seen(kind="verbal") == ({"UA": 1}, 1) and seen(level="high") == ({"UA": 1, "FR": 1}, 2)
    assert seen(level="extreme")[1] == 1
    assert seen(country="FR") == ({"UA": 2, "FR": 1}, 1)  # the map keeps the other countries
    assert seen(q="nurse")[0] == {"FR": 1} and seen(q="war sure")[1] == 1
    assert seen(q="100%_")[1] == 1 and seen(q="1%s")[1] == 0 and seen(q="' OR 1=1 --")[1] == 0  # wildcards are plain characters


def test_one_article_with_several_events_counts_once(tmp_path):
    db = Database(tmp_path / "p.db")
    fill(db, *[event(n, url="https://a.test/same-article-of-the-day", country="CH") for n in range(1, 5)], event(9, country=""))
    v = World(db, lambda: NOW).view(Filters())
    assert v["counts"]["CH"] == {"articles": 1, "events": 4} and v["nowhere"] == 1 and v["articles"] == 2


def test_answers_are_kept_until_a_new_file(tmp_path, monkeypatch):
    db = Database(tmp_path / "p.db")
    fill(db, event(1), slot=SLOT - 900)
    w, calls, real = World(db, lambda: NOW), [], db.gdelt_view
    monkeypatch.setattr(db, "gdelt_view", lambda *a: calls.append(1) or real(*a))
    w.view(Filters())
    w.view(Filters(region="asia"))  # same figures, other view
    assert len(calls) == 1
    fill(db, event(2))
    assert w.view(Filters())["articles"] == 2 and len(calls) == 2
    w.view(Filters(period="30d"))
    fill(db, event(3), slot=SLOT - 1800)
    w.view(Filters(period="30d"))  # an hour more or less changes little to a month
    assert len(calls) == 3
    for i in range(50):
        w.view(Filters(q=str(i)))
    assert len(w._cache) == 32


def test_the_page_does_not_wait_for_the_writers_nor_they_for_it(tmp_path):
    db = Database(tmp_path / "p.db")
    fill(db, event(1))
    condition, args = where(Filters(), NOW)

    def read(articles):
        db.set_setting("k", "v")  # another task writes meanwhile
        return len(list(articles))

    assert db.gdelt_view(condition, args, "", read)[1] == 1 and db.get_setting("k") == "v"


# --- map ----------------------------------------------------------------------------------

def test_every_country_of_the_events_has_a_name_and_a_place():
    assert set(FIPS_TO_ISO.values()) <= set(ATLAS.countries)
    for code, c in ATLAS.countries.items():
        assert c["fr"] and c["en"] and re.fullmatch(r"(M\d+ -?\d+l[-\d ]+z)*", c["d"]), code
        assert c["d"] or c["dot"] or code in ("AQ", "BV")
    assert {k for k in ("GF", "RE", "XK", "TW", "PS", "EH") if ATLAS.countries[k]["d"] or ATLAS.countries[k]["dot"]} == {
        "GF", "RE", "XK", "TW", "PS", "EH"}
    assert all(f"region_{r}" in TEXT["fr"] for r in ATLAS.views) and all(f"world_period_{p}" in TEXT["en"] for p in PERIODS)


# --- page -----------------------------------------------------------------------------------

def test_page(env):
    c, db = env
    fill(db, event(1, country="UA", url="https://www.a.test/russia-fires-missiles-on-kyiv", place="Kyiv, Ukraine", code="194", goldstein=-10.0),
         event(2, country="UA", url="https://b.test/n/russia-fires-missiles-on-kyiv"), event(3, country="CH"), event(4, country=""))
    r = c.get("/world?region=europe")
    body = unescape(r.text)
    assert r.status_code == 200 and "4 articles" in body and "1 article without a known country" in body
    assert re.search(r'<a href="/world\?country=UA&region=europe" tabindex="-1" class="s2"><title>Ukraine : 2 articles</title><path', body)
    assert "<h3>Russia fires missiles on kyiv</h3>" in body and "2 sites" in body and ">Fight</span>" in body
    assert 'href="https://www.a.test/russia-fires-missiles-on-kyiv" rel="noopener noreferrer"' in body
    assert "<script" not in body and "style=" not in body  # the content security policy would block them
    assert "default-src 'self'" in r.headers["content-security-policy"]
    chosen = unescape(c.get("/world?country=UA").text)
    assert "<h1>Ukraine</h1>" in chosen and '<option value="UA" selected>' in chosen and 'class="s2 on"' in chosen


def test_hostile_input_is_shown_as_text(env):
    c, db = env
    fill(db, event(1, url='https://a.test/"><img-src=x-onerror=alert(1)-one-two', place="<b>x</b>"))
    body = c.get("/world", params={"q": '"><script>alert(1)</script>'}).text
    assert "<script" not in body and "<b>x" not in body and "<img" not in c.get("/world").text


@pytest.mark.parametrize(("slot", "said"), [(None, "No data yet"), (SLOT - 6 * 3600, "out of date"), (SLOT, "only goes back to")])
def test_the_state_of_the_collection_is_said(env, slot, said):
    c, db = env
    if slot:
        fill(db, event(1), slot=slot)
    assert said in c.get("/world").text


def test_off_means_no_page_and_no_link(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, gdelt=False, auth="none"))) as c:
        assert c.get("/world").status_code == 404 and "/world" not in c.get("/settings").text


def test_the_page_needs_a_login_and_speaks_french(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, gdelt=True, language="fr")), follow_redirects=False) as c:
        assert c.get("/world").headers["location"] == "/login" and "/world" not in c.get("/login").text
        c.post("/login", data={"password": "test-password"})
        body = c.get("/world").text
        assert "<h1>Monde</h1>" in body and "Ukraine" in body and "Allemagne" in body
        assert 'href="/world"' in c.get("/settings").text


def test_both_languages_have_the_same_texts():
    assert set(TEXT["fr"]) == set(TEXT["en"])
