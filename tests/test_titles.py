"""Titles of the World page in the language of the interface."""

import time

import pytest
from fastapi.testclient import TestClient

from panovist import db as db_module
from panovist import web
from panovist.db import Database
from panovist.gdelt import Collector
from panovist.llm import LLMError
from panovist.texts import TEXT
from panovist.titles import BATCH, KINDS, RETRY_AFTER, SYSTEM, Titles, Translated, Translations, translate
from panovist.world import Atlas
from test_web import make_settings
from test_world import NOW, SLOT, event, fill

URL = "https://news.test/russia-fires-missiles-on-kyiv"
TITLE = "Russia fires missiles on kyiv"
ATLAS = Atlas.load().countries


class Model:
    """Answers "FR <title>" for each title, or what ``answer`` makes of the ids and titles."""

    def __init__(self, answer=None):
        self.answer, self.asked, self.closed = answer, [], 0

    def chat_json(self, system, user, kind):
        assert "French" in system
        found = [line.removeprefix('<title id="').removesuffix("</title>").split('">') for line in user.split("\n")]
        self.asked += [title for _, title in found]
        if self.answer:
            return Translations(titles=self.answer(found))
        return Translations(titles=[Translated(id=i, text=f"FR {title}") for i, title in found])

    def close(self):
        self.closed += 1


def fail(found):
    raise LLMError("down")


def until(check):
    for _ in range(200):
        if check():
            return
        time.sleep(0.01)
    raise AssertionError("still waiting")


@pytest.fixture
def make(tmp_path):
    db, made = Database(tmp_path / "p.db"), []

    def titles(model, now=lambda: NOW):
        made.append(Titles(db, "fr", "French", ATLAS, lambda: model, now))
        return made[-1]

    yield titles
    for t in made:
        t.close()


def test_answers_are_matched_by_id_and_cleaned():
    def answer(found):
        return [Translated(id=" t2 ", text="Deux\n\u202e fois"), Translated(id="T1", text="Un"), Translated(id="T1", text="Autre"),
                Translated(id="T9", text="Inconnu"), Translated(id="T3", text="x" * 999)]
    assert translate(Model(answer), ["a", "b", "c"], "French", ATLAS) == {"a": ("Un", "", ()), "b": ("Deux fois", "", ())}


def test_only_a_known_kind_is_believed():
    kinds = [" Fight ", "none", "war", ""]
    model = Model(lambda found: [Translated(id=i, text="x", kind=k) for (i, _), k in zip(found, kinds, strict=True)])
    assert [kind for _, kind, _ in translate(model, ["a", "b", "c", "d"], "French", ATLAS).values()] == ["19", "none", "", ""]


def test_countries_are_read_by_name():
    names = [["Gaza", "Israel"], ["the United Kingdom", "Atlantis", "UK"], [], ["Iran", "Cuba", "Chad", "Peru"]]
    model = Model(lambda found: [Translated(id=i, text="x", countries=n) for (i, _), n in zip(found, names, strict=True)])
    found = translate(model, ["a", "b", "c", "d"], "French", ATLAS).values()
    assert [about for *_, about in found] == [("PS", "IL"), ("GB",), (), ("IR", "CU", "TD")]


def test_every_kind_is_explained_to_the_model_and_has_a_label():
    for word, code in KINDS.items():
        assert f"{word} (" in SYSTEM
        assert word == "none" or f"cameo_{code}" in TEXT["fr"]


def test_too_few_answers_are_a_failure():
    with pytest.raises(LLMError):
        translate(Model(lambda found: []), ["a"], "French", ATLAS)


def test_titles_are_translated_once(make):
    model = Model()
    t, wanted = make(model), [f"title {i}" for i in range(BATCH + 2)]
    assert t.read([*wanted, "", wanted[0]]) == ({}, True)
    until(lambda: not t.read(wanted)[1])
    assert t.read(wanted)[0] == {w: (f"FR {w}", "", ()) for w in wanted}
    assert sorted(model.asked) == sorted(wanted) and model.closed == 2
    assert t.read([]) == ({}, False)


def test_a_title_left_out_keeps_its_own_words(make):
    model = Model(lambda found: [Translated(id=i, text="ok") for i, _ in found[1:]])
    t = make(model)
    t.read(["a", "b", "c"])
    until(lambda: not t.read(["a", "b", "c"])[1])
    assert t.read(["a", "b"])[0] == {"a": ("a", "", ()), "b": ("ok", "", ())} and len(model.asked) == 3


def test_after_a_failure_the_model_is_left_alone_for_a_while(make, caplog):
    clock, model = [NOW], Model(fail)
    t = make(model, lambda: clock[0])
    t.read(["a"])
    until(lambda: "titles not translated" in caplog.text and not t._running)
    assert t.read(["a"]) == ({}, False) and model.asked == ["a"]
    clock[0] += RETRY_AFTER
    model.answer = None
    assert t.read(["a"])[1]
    until(lambda: t.read(["a"])[0])


def test_translations_go_with_the_events(tmp_path):
    db = Database(tmp_path / "p.db")
    fill(db, event(1), slot=SLOT - 40 * 86400)
    db.add_titles("fr", {"old": ("vieux", "19", ())}, NOW - 40 * 86400)
    db.add_titles("fr", {"new": ("neuf", "none", ("UA", "RU"))}, NOW)
    db.purge_gdelt(SLOT - 30 * 86400)
    assert db.titles("fr", ["old", "new"]) == {"new": ("neuf", "none", ("UA", "RU"))} and db.titles("de", ["new"]) == {}


@pytest.mark.parametrize("version", [4, 5])
def test_titles_read_before_kinds_or_countries_existed_are_asked_again(tmp_path, monkeypatch, version):
    with monkeypatch.context() as m:
        m.setattr(db_module, "MIGRATIONS", db_module.MIGRATIONS[:version])
        old = Database(tmp_path / "p.db")
        old._x("INSERT INTO titles (language, title, text, at) VALUES ('fr', 'a', 'A', 1)")
        if version == 5:
            old._x("UPDATE titles SET kind='19'")
    db = Database(tmp_path / "p.db")
    assert db.titles("fr", ["a"]) == {}
    db.add_titles("fr", {"a": ("A", "", ())}, NOW)
    assert db.titles("fr", ["a"]) == {"a": ("A", "", ())}


# --- page -------------------------------------------------------------------------------

@pytest.fixture
def site(tmp_path, monkeypatch):
    model = Model()
    monkeypatch.setattr(web, "connect", lambda settings, db: model)

    def start(**kw):
        settings = make_settings(tmp_path, **({"gdelt": True, "auth": "none", "language": "fr"} | kw))
        db = Database(settings.db_path)
        fill(db, event(1, url=URL, country="UA"), event(2, url=URL.replace("news", "other"), country="UA"))
        return TestClient(web.create_app(settings)), model

    return start


def test_the_page_shows_the_translation_above_the_source(site):
    client, model = site()
    with client as c:
        first = c.get("/world").text
        assert TITLE in first and 'http-equiv="refresh"' in first and "classement des titres en cours" in first
        until(lambda: "http-equiv" not in c.get("/world").text)
        body = c.get("/world").text
    assert f"<h3>FR {TITLE}</h3>" in body and "en cours" not in body
    link = body.index(f'<p class="source"><a href="{URL}"')
    assert body.index(f"<h3>FR {TITLE}") < link < body.index(f'<span lang="en">{TITLE}</span>')
    assert model.asked == [TITLE]


def test_what_the_model_writes_is_escaped(site):
    client, model = site()
    model.answer = lambda found: [Translated(id=i, text="<script>x</script>") for i, _ in found]
    with client as c:
        c.get("/world")
        until(lambda: "&lt;script&gt;x" in c.get("/world").text)
        assert "<script" not in c.get("/world").text


def test_a_failing_model_leaves_the_titles_and_stops_reloading(site):
    client, model = site()
    model.answer = fail
    with client as c:
        c.get("/world")
        until(lambda: "http-equiv" not in c.get("/world").text)
        body = c.get("/world").text
    assert f"<h3>{TITLE}</h3>" in body and "<span lang" not in body and model.asked == [TITLE]


def test_nothing_is_translated_in_english(site):
    client, model = site(language="en")
    with client as c:
        body = c.get("/world").text
    assert f"<h3>{TITLE}</h3>" in body and "http-equiv" not in body and model.asked == []


def test_titles_are_ready_before_the_page_is_opened(tmp_path, monkeypatch):
    model = Model()
    monkeypatch.setattr(web, "connect", lambda settings, db: model)
    settings = make_settings(tmp_path, gdelt=True, auth="none", language="fr")
    db = Database(settings.db_path)
    fill(db, event(1, url=URL, country="UA"))
    collector = Collector(settings, db)
    monkeypatch.setattr(collector, "check", lambda: None)
    with TestClient(web.create_app(settings, collector=collector)) as c:
        until(lambda: db.titles("fr", [TITLE]))
        assert "http-equiv" not in c.get("/world").text


def test_the_page_believes_the_title_rather_than_the_code(tmp_path, monkeypatch):
    """GDELT codes "take aim" as a fight: the storm goes, and the arrest is no longer one."""
    kinds = {"Monster storms take aim at california": "none", "Police arrest three after the raid": "coercion"}
    model = Model(lambda found: [Translated(id=i, text=f"FR {t}", kind=kinds[t]) for i, t in found])
    monkeypatch.setattr(web, "connect", lambda settings, db: model)
    settings = make_settings(tmp_path, gdelt=True, auth="none", language="fr")
    fill(Database(settings.db_path), *(
        event(n, url="https://news.test/" + t.lower().replace(" ", "-"), code="190", goldstein=-10.0, country="US")
        for n, t in enumerate(kinds)))
    with TestClient(web.create_app(settings)) as c:
        assert c.get("/world").text.count('<span class="pill bad">Combat</span>') == 2  # until the titles are read
        until(lambda: "http-equiv" not in c.get("/world").text)
        body = c.get("/world").text
        assert "storms" not in body and '<span class="pill">Contrainte</span>' in body
        assert "Police arrest" not in c.get("/world?level=extreme").text


def test_the_page_believes_the_country_of_the_title(tmp_path, monkeypatch):
    """A strike on Gaza reported from London is no news of the United Kingdom."""
    countries = {"Israeli strikes kill nine in gaza": ["Palestine", "Israel"], "Police arrest three after the raid": []}
    model = Model(lambda found: [Translated(id=i, text=f"FR {t}", countries=countries[t]) for i, t in found])
    monkeypatch.setattr(web, "connect", lambda settings, db: model)
    settings = make_settings(tmp_path, gdelt=True, auth="none", language="fr")
    strikes, arrests = ("https://news.test/" + t.lower().replace(" ", "-") for t in countries)
    fill(Database(settings.db_path), event(1, url=strikes, country="GB", place="London", goldstein=-10.0),
         event(2, url=strikes, country="IL", place="Haifa", goldstein=-9.0), event(3, url=arrests, country="GB", place="Leeds"))
    with TestClient(web.create_app(settings)) as c:
        assert "<span>London</span>" in c.get("/world").text
        until(lambda: "http-equiv" not in c.get("/world").text)
        body = c.get("/world").text
        assert '<a href="/world?country=PS">Palestine</a>' in body and "<span>London</span>" not in body
        assert "<span>Leeds</span>" in body  # nothing in the title: GDELT is believed
        british, israeli = c.get("/world?country=GB").text, c.get("/world?country=IL").text
        assert "FR Police" in british and "FR Israeli" not in british and "FR Israeli" in israeli
