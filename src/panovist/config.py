"""Configuration, read only from environment variables (prefix PANOVIST_).

Every secret also accepts a ``*_FILE`` variant pointing to a file that holds
the value, so Docker secrets and plain env vars work the same way.
"""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PANOVIST_", env_file=".env", extra="ignore", hide_input_in_errors=True)

    data_dir: Path = Path("./data")

    # FreshRSS (Google Reader compatible API)
    freshrss_url: str = ""
    freshrss_user: str = ""
    freshrss_api_password: str = ""
    freshrss_api_password_file: Path | None = None

    # LLM: "ollama" uses the native API, "openai" any OpenAI-compatible /v1 endpoint
    llm_api: Literal["ollama", "openai"] = "ollama"
    llm_url: str = "http://localhost:11434"
    llm_api_key: str = ""
    llm_api_key_file: Path | None = None
    llm_model: str = ""
    embed_model: str = "nomic-embed-text-v2-moe"
    embed_prefix: str = "search_document: "
    llm_timeout: float = 180.0

    # Briefing
    language: str = "fr"
    exclude_categories: str = ""
    schedule_hour: str = "6"  # hour of the daily run, or several: "6,18"
    timezone: str = "Europe/Zurich"
    window_hours: int = 24
    max_stories: int = 8
    max_per_feed: int = 3  # single-feed stories one feed may give a multi-feed category; 0 = no cap
    cluster_threshold: float = 0.82
    sources_per_story: int = 4
    # Days the text and vectors of articles used by no story are kept; 0 keeps everything
    retention_days: int = Field(default=90, ge=0)

    # World events: conflicts reported by GDELT, collected every 15 minutes, apart from the briefings
    gdelt: bool = True
    gdelt_days: int = Field(default=30, ge=2)  # days the events are kept; the daily totals by country stay

    # Full-text fetching of the articles that make it into a briefing
    fetch_fulltext: bool = True
    fulltext_min_chars: int = 600
    youtube_transcripts: bool = True  # summarise a YouTube video from its subtitles instead of its description
    transcript_chars: int = 12000  # how much of a transcript the model reads (from the start of the video)
    youtube_proxy: str = ""  # http(s) proxy for the subtitle requests only, when YouTube refuses this address
    youtube_proxy_file: Path | None = None
    user_agent: str = "Panovist/0.1 (personal news briefing; self-hosted)"

    # Verification of an article against other sources (needs a SearXNG instance with the JSON format enabled)
    searxng_url: str = ""
    searx_min_interval: float = 3.0
    verify_max_claims: int = 5
    verify_results: int = 4
    coverage_min_similarity: float = 0.45  # cosine similarity above which a search result counts as the same story
    coverage_results: int = 30  # search results considered when looking for the outlets covering a story

    # Deep research hand-off (a self-hosted local-deep-research service; empty hides the feature)
    ldr_url: str = ""
    ldr_user: str = ""
    ldr_password: str = ""
    ldr_password_file: Path | None = None
    ldr_public_url: str = ""  # the service's own UI as reachable from the reader's browser

    # Web UI
    auth: Literal["password", "none"] = "password"
    password: str = ""
    password_file: Path | None = None
    secret_key: str = ""
    scheduler: bool = True
    commit: str = ""  # short git commit of the build, set by the image; shown next to the version

    def _secret(self, value: str, file: Path | None) -> str:
        if value:
            return value
        if file and file.exists():
            return file.read_text(encoding="utf-8").strip()
        return ""

    @field_validator("schedule_hour", mode="before")
    @classmethod
    def _hours_as_text(cls, value):
        return str(value)

    @property
    def schedule_hours(self) -> list[int]:
        """The hours of the day at which the briefings are written, sorted."""
        try:
            hours = sorted({int(x) for x in self.schedule_hour.replace(";", ",").split(",") if x.strip()})
        except ValueError:
            hours = [-1]
        if not hours or hours[0] < 0 or hours[-1] > 23:
            raise ValueError("PANOVIST_SCHEDULE_HOUR must be an hour from 0 to 23, or several separated by commas (6,18)")
        return hours

    @model_validator(mode="after")
    def _check_youtube_proxy(self) -> Settings:
        from .youtube import proxy_url

        _ = self.schedule_hours  # a mistyped hour stops the start
        proxy_url(self.transcript_proxy)  # a mistyped address stops the start instead of failing video by video
        return self

    @property
    def transcript_proxy(self) -> str:
        return self._secret(self.youtube_proxy, self.youtube_proxy_file)

    @property
    def freshrss_password(self) -> str:
        return self._secret(self.freshrss_api_password, self.freshrss_api_password_file)

    @property
    def llm_key(self) -> str:
        return self._secret(self.llm_api_key, self.llm_api_key_file)

    @property
    def research_password(self) -> str:
        return self._secret(self.ldr_password, self.ldr_password_file)

    @property
    def ui_password(self) -> str:
        return self._secret(self.password, self.password_file)

    @property
    def verify_enabled(self) -> bool:
        return bool(self.searxng_url.strip())

    @property
    def research_enabled(self) -> bool:
        return bool(self.ldr_url.strip() and self.ldr_user and self.research_password)

    @property
    def excluded(self) -> set[str]:
        return {c.strip().lower() for c in self.exclude_categories.split(",") if c.strip()}

    @property
    def db_path(self) -> Path:
        return self.data_dir / "panovist.db"

    def session_secret(self) -> str:
        """Signing key for the session cookie; generated once and kept in the data dir."""
        if self.secret_key:
            return self.secret_key
        path = self.data_dir / "secret_key"
        if not path.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(secrets.token_urlsafe(48), encoding="utf-8")
            path.chmod(0o600)
        return path.read_text(encoding="utf-8").strip()

    def problems(self) -> list[str]:
        """Human-readable list of missing settings; empty when the app can run."""
        out = []
        if not self.freshrss_url:
            out.append("PANOVIST_FRESHRSS_URL is not set")
        if not self.freshrss_user:
            out.append("PANOVIST_FRESHRSS_USER is not set")
        if not self.freshrss_password:
            out.append("PANOVIST_FRESHRSS_API_PASSWORD (or _FILE) is not set")
        if not self.llm_model:
            out.append("PANOVIST_LLM_MODEL is not set")
        if self.auth == "password" and not self.ui_password:
            out.append("PANOVIST_PASSWORD (or _FILE) is not set; set PANOVIST_AUTH=none to run without login")
        return out
