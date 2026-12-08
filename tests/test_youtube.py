import pytest

from panovist.config import Settings
from panovist.db import Database
from panovist.pipeline import SOURCE_CHARS, Briefer
from panovist.youtube import MARK, Transcripts, clean, pick, proxy_url, transcript_for, video_id

VID = "bALWYJ15OVM"


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.youtube.com/watch?v={VID}",
        f"https://youtube.com/watch?feature=share&v={VID}&t=42s",
        f"http://m.youtube.com/watch?v={VID}",
        f"https://youtu.be/{VID}?si=abc",
        f"https://www.youtube.com/shorts/{VID}",
        f"https://www.youtube.com/live/{VID}?feature=share",
        f"https://www.youtube-nocookie.com/embed/{VID}",
        f"  https://WWW.YOUTUBE.COM/watch?v={VID}  ",
    ],
)
def test_video_id_of_youtube_addresses(url):
    assert video_id(url) == VID


@pytest.mark.parametrize(
    "url",
    [
        "",
        "https://example.org/watch?v=" + VID,
        "https://www.youtube.com/",
        "https://www.youtube.com/@channel/videos",
        "https://www.youtube.com/playlist?list=PL123",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/watch?v=" + VID + "x",
        "https://youtube.com.evil.example/watch?v=" + VID,
        "https://notyoutu.be/" + VID,
        "ftp://youtu.be/" + VID,
        "https://youtu.be/",
        "http://[bad",
    ],
)
def test_video_id_refuses_everything_else(url):
    assert video_id(url) is None


class Track:
    def __init__(self, code, generated, lines=("hello",), error=None):
        self.language_code, self.is_generated, self.lines, self.error = code, generated, lines, error

    def fetch(self):
        if self.error:
            raise self.error
        return [type("S", (), {"text": x})() for x in self.lines]


def test_pick_prefers_human_subtitles_then_wanted_languages():
    fr_auto, en_auto, en_human, de_human = Track("fr", True), Track("en", True), Track("en-GB", False), Track("de", False)
    assert pick([fr_auto, en_auto, en_human, de_human], ["fr", "en"]) is en_human
    assert pick([en_auto, fr_auto], ["fr", "en"]) is fr_auto
    assert pick([en_auto, de_human], ["fr"]) is de_human
    assert pick([Track("ar", True), Track("nl", True)], ["fr", "en"]).language_code == "ar"
    assert pick([], ["fr"]) is None


def test_clean_joins_lines_and_drops_sound_cues():
    assert clean(["Hello [music] world", "it&#39;s\nfine", "[Applaudissements]", " "]) == "Hello world it's fine"


def test_text_outcomes():
    said = Transcripts(["fr", "en"], lister=lambda v: [Track("en", True, ["one", "[music]", "two"])])
    assert said.text(f"https://youtu.be/{VID}") == MARK + "\none two"
    assert Transcripts(["fr"], lister=lambda v: []).text(f"https://youtu.be/{VID}") == MARK
    assert Transcripts(["fr"], lister=lambda v: [Track("en", True, ["[music]"])]).text(f"https://youtu.be/{VID}") == MARK
    assert said.text("https://example.org/a") is None

    def boom(v):
        raise RuntimeError("blocked")

    assert Transcripts(["fr"], lister=boom).text(f"https://youtu.be/{VID}") is None
    assert Transcripts(["fr"], lister=lambda v: [Track("en", True, error=OSError("net"))]).text(f"https://youtu.be/{VID}") is None


def test_a_video_without_subtitles_is_recorded_as_such():
    from youtube_transcript_api import TranscriptsDisabled

    def disabled(v):
        raise TranscriptsDisabled(v)

    assert Transcripts(["fr"], lister=disabled).text(f"https://youtu.be/{VID}") == MARK


class Counting(Transcripts):
    def __init__(self, answer):
        super().__init__(["fr", "en"])
        self.answer, self.asked = answer, 0

    def text(self, url):
        self.asked += 1
        return self.answer


class Page:
    def __init__(self):
        self.asked = 0

    def article_text(self, url):
        self.asked += 1
        return "Before you continue to YouTube " * 100


def article(db, url, content="short blurb", fulltext=None):
    db._x(
        """INSERT INTO articles (id, category, feed_id, feed_title, title, url, published, crawled, content, fulltext, first_day)
           VALUES ('a', 'Videos', 'f', 'Feed', 'T', ?, 1, 1, ?, ?, '2026-12-08')""",
        (url, content, fulltext),
    )
    return db.articles_by_id(["a"])["a"]


def briefer(db, transcripts, page, **kw):
    return Briefer(Settings(_env_file=None, **kw), db, None, None, page, transcripts)


def test_a_video_is_read_from_its_transcript_and_never_from_its_page(tmp_path):
    db = Database(tmp_path / "y.db")
    said, page = Counting(MARK + "\n" + "word " * 5000), Page()
    row = article(db, f"https://www.youtube.com/watch?v={VID}")
    text = briefer(db, said, page, transcript_chars=900)._source_text(row)
    assert text.startswith(MARK + "\nword word") and len(text) == 900 and page.asked == 0
    # stored: the next run does not ask again
    again = briefer(db, said, page)._source_text(db.articles_by_id(["a"])["a"])
    assert again.startswith(MARK) and said.asked == 1


def test_page_text_stored_earlier_for_a_video_is_replaced(tmp_path):
    db = Database(tmp_path / "y.db")
    row = article(db, f"https://youtu.be/{VID}", fulltext="Before you continue to YouTube, accept cookies")
    assert transcript_for(row, db, Counting(MARK + "\nreal words")) == MARK + "\nreal words"
    assert db.articles_by_id(["a"])["a"]["fulltext"] == MARK + "\nreal words"


def test_no_subtitles_falls_back_to_the_description_once(tmp_path):
    db = Database(tmp_path / "y.db")
    said, page = Counting(MARK), Page()
    row = article(db, f"https://youtu.be/{VID}", content="the description")
    assert briefer(db, said, page)._source_text(row) == "the description" and page.asked == 0
    assert briefer(db, said, page)._source_text(db.articles_by_id(["a"])["a"]) == "the description" and said.asked == 1


def test_a_blocked_request_is_retried_next_time(tmp_path):
    db = Database(tmp_path / "y.db")
    said = Counting(None)
    row = article(db, f"https://youtu.be/{VID}", content="the description")
    assert briefer(db, said, Page())._source_text(row) == "the description"
    assert db.articles_by_id(["a"])["a"]["fulltext"] is None
    briefer(db, said, Page())._source_text(db.articles_by_id(["a"])["a"])
    assert said.asked == 2


def test_other_articles_and_disabled_transcripts_keep_the_old_path(tmp_path):
    db = Database(tmp_path / "y.db")
    said, page = Counting(MARK + "\nwords"), Page()
    row = article(db, "https://example.org/story")
    assert briefer(db, said, page)._source_text(row).startswith("Before you continue") and said.asked == 0
    db._x("UPDATE articles SET fulltext=NULL, url=?", (f"https://youtu.be/{VID}",))
    text = briefer(db, None, page)._source_text(db.articles_by_id(["a"])["a"])
    assert len(text) <= SOURCE_CHARS and said.asked == 0 and page.asked == 2


def test_verification_reads_the_transcript(tmp_path):
    from panovist.verify import Verifier

    db = Database(tmp_path / "y.db")
    said, page = Counting(MARK + "\n" + "claim " * 300), Page()
    row = article(db, f"https://youtu.be/{VID}")
    v = Verifier(Settings(_env_file=None), db, None, None, page, said)
    assert v.article_text(row).startswith(MARK + "\nclaim") and page.asked == 0


@pytest.mark.parametrize("value", ["http://proxy.lan:3128", "https://u:p%40ss@10.0.0.5:8443", "  http://proxy.lan  "])
def test_proxy_addresses_accepted(value):
    assert proxy_url(value) == value.strip()
    assert proxy_url("") == "" and proxy_url("   ") == ""


@pytest.mark.parametrize("value", ["proxy.lan:3128", "socks5://proxy.lan:1080", "https://", "http://:3128", "http://h:port", "ftp://h:21"])
def test_proxy_addresses_refused_without_echoing_them(value):
    with pytest.raises(ValueError) as caught:
        proxy_url(value)
    assert value not in str(caught.value)


def test_the_proxy_is_given_to_the_library(monkeypatch):
    import youtube_transcript_api

    seen = []

    class Api:
        def __init__(self, proxy_config=None):
            seen.append(proxy_config)

        def list(self, vid):
            return []

    monkeypatch.setattr(youtube_transcript_api, "YouTubeTranscriptApi", Api)
    assert Transcripts(["fr"]).text(f"https://youtu.be/{VID}") == MARK
    assert Transcripts(["fr"], proxy="http://u:secret@proxy.lan:3128").text(f"https://youtu.be/{VID}") == MARK
    assert seen[0] is None
    assert seen[1].to_requests_dict() == {"http": "http://u:secret@proxy.lan:3128", "https": "http://u:secret@proxy.lan:3128"}


def test_proxy_setting_from_env_or_file_and_checked_at_start(tmp_path, monkeypatch):
    for name in ("PANOVIST_YOUTUBE_PROXY", "PANOVIST_YOUTUBE_PROXY_FILE"):
        monkeypatch.delenv(name, raising=False)
    assert Settings(_env_file=None).transcript_proxy == ""
    held = tmp_path / "proxy"
    held.write_text("http://u:secret@proxy.lan:3128\n")
    assert Settings(_env_file=None, youtube_proxy_file=held).transcript_proxy == "http://u:secret@proxy.lan:3128"
    assert Settings(_env_file=None, youtube_proxy_file=tmp_path / "absent").transcript_proxy == ""
    with pytest.raises(ValueError) as caught:
        Settings(_env_file=None, youtube_proxy="socks5://u:secret@proxy.lan:1080")
    assert "secret" not in str(caught.value)
