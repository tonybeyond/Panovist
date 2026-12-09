"""Web UI: server-rendered pages, single-user login, daily scheduler."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import secrets
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup
from starlette.middleware.sessions import SessionMiddleware

from . import __version__
from .config import Settings
from .coverage import Coverer, build_coverer
from .db import Database
from .deepresearch import DeepResearch, DeepResearchError
from .llm import LLM, LLMError
from .mdlite import render
from .pipeline import build
from .searx import Searx
from .verify import Verifier, build_verifier

log = logging.getLogger("panovist")
HERE = Path(__file__).parent
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
RETRY_AFTER = 30 * 60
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
SESSION_DAYS = 7
POLL_EVERY = 4  # seconds between two polls of the research service for one research
RESEARCH_TIMEOUT = 45 * 60
QUERY_MAX = 500
BACK_MAX = 200
OUTLETS_MAX = 20000
FOCUS_MAX = 5000
MODELS_TTL = 60  # seconds a list of models is reused
MODELS_RETRY = 10  # seconds a failed listing is remembered
MODELS_TIMEOUT = 4.0

TEXT = {
    "fr": {
        "title": "Briefing",
        "login": "Connexion",
        "password": "Mot de passe",
        "enter": "Entrer",
        "bad_password": "Mot de passe incorrect.",
        "too_many": "Trop d'essais. Réessayez dans une minute.",
        "logout": "Déconnexion",
        "run": "Actualiser",
        "run_title": "Actualiser les briefings du jour ?",
        "run_help": "Panovist relit les articles reçus par FreshRSS depuis 24 h et réécrit le briefing de chaque catégorie. Comptez environ 3 minutes ; les briefings actuels du jour sont remplacés.",
        "run_auto": "Sans rien faire, les briefings sont refaits chaque jour à {hours}.",
        "run_confirm": "Lancer l'actualisation",
        "rerun": "Actualiser",
        "rerun_title": "Actualiser cette catégorie ?",
        "rerun_help": "Réécrit uniquement ce briefing à partir des articles des dernières 24 h. Comptez environ 30 secondes ; le briefing actuel est remplacé.",
        "running_help": "Actualisation en cours. La page se recharge toute seule.",
        "updated": "mis à jour à",
        "quiet": "Rien de nouveau dans",
        "read": "Lire le briefing",
        "newer": "Jour suivant",
        "older": "Jour précédent",
        "latest": "Aujourd'hui",
        "categories": "catégories",
        "categories_one": "catégorie",
        "read_articles": "articles lus",
        "read_articles_one": "article lu",
        "tech": "Détails techniques",
        "open_article": "Lire l'article",
        "verify_tip": "Cherche ce que d'autres sources disent des principales affirmations de cet article (environ 1 minute).",
        "verify_running": "Vérification en cours : extraction des affirmations, recherche d'autres sources, puis comparaison. Comptez environ une minute ; la page se recharge toute seule.",
        "verify_back": "Retour au briefing",
        "verify_legend": "Comment lire cette page ?",
        "verify_partial": "Recherche partielle.",
        "verify_partial_engines": "Certains moteurs de recherche n'ont pas répondu ({engines}) : des sources ont pu être manquées.",
        "verify_partial_other": "Une recherche a échoué ou n'a rien renvoyé pour au moins une affirmation : des sources ont pu être manquées.",
        "verify_claims": "affirmations vérifiées",
        "sup_one": "source indépendante confirme",
        "sup_many": "sources indépendantes confirment",
        "con_one": "contredit",
        "con_many": "contredisent",
        "help_corroborated": "au moins deux sources indépendantes disent la même chose.",
        "help_single_source": "une seule autre source le confirme.",
        "help_contested": "au moins une source dit autre chose. Lisez les citations pour juger.",
        "help_unverified": "aucune autre source trouvée. Cela ne veut pas dire que c'est faux.",
        "help_origin": "Deux sites qui reprennent la même dépêche comptent pour une seule source.",
        "running": "En cours",
        "failed": "Échec",
        "empty": "Rien de nouveau",
        "no_briefing": "Aucun briefing pour ce jour.",
        "articles": "articles",
        "groups": "groupes",
        "stories": "sujets",
        "articles_one": "article",
        "groups_one": "groupe",
        "stories_one": "sujet",
        "why": "À retenir",
        "sources": "Sources",
        "more": "Autres articles du même sujet",
        "flagged": "chiffre non retrouvé dans la source citée",
        "days": "Jours précédents",
        "all": "Toutes les catégories",
        "footer": "Résumés générés automatiquement à partir des articles cités. Vérifiez à la source.",
        "cost": "appels au modèle",
        "tokens": "jetons",
        "last_error": "Dernière erreur",
        "verify": "Vérifier les faits",
        "verify_view": "Voir la vérification",
        "verify_title": "Vérification des faits",
        "verify_article": "Article vérifié",
        "verify_disclaimer": "Cette page montre ce que disent d'autres sources. Elle n'établit pas ce qui est vrai.",
        "verify_busy": "Une vérification est déjà en cours. Réessayez dans un instant.",
        "verify_degraded": "La couverture de la recherche était incomplète",
        "verify_engines": "moteurs sans réponse",
        "verify_failed_search": "recherche en échec ou sans résultat pour au moins une affirmation",
        "verify_in_article": "Dans l'article",
        "verify_supports": "Confirment",
        "verify_contradicts": "Contredisent",
        "verify_none": "Aucune source pertinente trouvée.",
        "verify_same_origin": "même origine que d'autres résultats",
        "verify_snippet": "extrait de recherche seulement",
        "verify_irrelevant": "résultats sans rapport avec l'affirmation",
        "verify_origins": "origines indépendantes",
        "st_corroborated": "Corroborée",
        "st_single_source": "Source unique",
        "st_contested": "Contestée",
        "st_unverified": "Non vérifiée",
        "research": "Approfondir",
        "research_tip": "Lance une recherche web plus longue, en plusieurs étapes, sur ce sujet (plusieurs minutes).",
        "research_view": "Voir la recherche",
        "research_kicker": "Recherche approfondie",
        "research_back": "Retour",
        "research_running": "Recherche en cours. Elle prend en général plusieurs minutes. La page se recharge toute seule et vous pouvez la quitter : la recherche continue, vous la retrouverez ici.",
        "research_progress": "Avancement",
        "research_soft": "Le service de recherche ne répond pas pour le moment ; nouvel essai automatique.",
        "research_busy": "Le service de recherche limite les connexions pour l'instant. Réessayez dans un quart d'heure.",
        "research_timeout": "Délai dépassé : la recherche ne s'est pas terminée en 45 minutes.",
        "research_disclaimer": "Ce rapport est rédigé automatiquement à partir de sources web et peut contenir des erreurs. Vérifiez les sources.",
        "research_service": "Ouvrir dans le service de recherche",
        "coverage": "Couverture",
        "coverage_tip": "Cherche sur le web quels médias parlent de ce sujet (environ 1 minute).",
        "coverage_view": "Voir la couverture",
        "coverage_kicker": "Couverture",
        "coverage_back": "Retour au briefing",
        "coverage_running": "Recherche en cours : recherche web, puis tri des résultats qui parlent du même sujet. Comptez environ une minute ; la page se recharge toute seule.",
        "coverage_busy": "Une recherche de couverture est déjà en cours. Réessayez dans un instant.",
        "coverage_one": "média trouvé",
        "coverage_many": "médias trouvés",
        "coverage_none": "Aucun média trouvé qui parle de ce sujet.",
        "coverage_stats": "{kept} résultats pertinents sur {found} examinés.",
        "coverage_labels": "Répartition par étiquette",
        "coverage_unlabelled": "sans étiquette",
        "coverage_outlets": "Médias trouvés",
        "coverage_missing": "Non trouvés chez",
        "coverage_missing_note": "Une recherche qui ne trouve pas un média ne prouve pas qu'il n'a pas traité le sujet.",
        "focus_title": "Priorités par catégorie",
        "focus_intro": "Une catégorie par ligne, au format « Catégorie = ce qui passe en premier ». La consigne guide le choix et surtout l'ordre des sujets des prochains briefings ; elle s'applique quand la catégorie a plus de sujets que le briefing n'en garde.",
        "focus_example": "Exemple : News French = la Suisse d'abord, puis les autres pays",
        "focus_label": "Priorités par catégorie",
        "focus_save": "Enregistrer les priorités",
        "focus_bad": "Texte trop long (5 000 caractères au maximum).",
        "outlets_title": "Médias suivis",
        "outlets_intro": "Un média par ligne, au format « domaine = étiquette » (par exemple « gauche », « public », « centre »). Les étiquettes sont les vôtres : Panovist ne les juge pas. Les lignes vides et celles qui commencent par # sont ignorées. Sans étiquette, la page de couverture fonctionne quand même.",
        "outlets_example": "Exemple : lemonde.fr = centre gauche",
        "outlets_label": "Table des médias",
        "outlets_save": "Enregistrer la table",
        "outlets_bad": "Table trop longue (20 000 caractères au maximum).",
        "research_bad": "Question vide ou trop longue (500 caractères au maximum).",
        "model": "Modèle",
        "settings": "Réglages",
        "settings_intro": "Le modèle choisi ici écrira les prochains briefings, programmés ou actualisés ; les briefings déjà écrits ne sont pas réécrits.",
        "settings_current": "Modèle actuel",
        "settings_from_chosen": "choisi ici",
        "settings_from_default": "modèle par défaut du serveur",
        "settings_gone": "Le modèle choisi, {model}, n'est plus proposé par le serveur. Les briefings sont écrits avec le modèle par défaut tant qu'il n'est pas revenu ou qu'un autre n'est pas choisi.",
        "settings_default": "Modèle par défaut ({model})",
        "settings_save": "Enregistrer",
        "settings_unavailable": "La liste des modèles n'a pas pu être lue, le choix est impossible pour le moment. Réessayez dans une minute.\u00a0:",
        "settings_bad": "Ce modèle n'est pas proposé par le serveur.",
        "compare": "Comparer avec un autre modèle",
        "compare_title": "Comparer avec quel modèle\u00a0?",
        "compare_help": "Écrit une seconde version de ce briefing avec le modèle choisi, sans toucher à l'actuel. Comptez quelques minutes.",
        "compare_confirm": "Lancer la comparaison",
        "compare_view": "Voir la comparaison",
        "compare_page": "Comparaison de modèles",
        "compare_current": "Briefing actuel",
        "compare_other": "Comparaison",
        "compare_running": "Comparaison en cours\u00a0: la seconde version s'écrit, comptez quelques minutes. La page se recharge toute seule.",
        "compare_note": "Les deux versions partent des mêmes articles et des mêmes groupes, mais chaque modèle choisit ses propres sujets\u00a0: les listes peuvent donc différer.",
        "compare_flagged": "phrases signalées",
        "compare_use": "Utiliser ce modèle pour les prochains briefings",
        "compare_back": "Retour au briefing",
        "compare_busy": "Une actualisation ou une comparaison est déjà en cours. Réessayez dans un instant.",
        "compare_bad": "Ce modèle n'est pas proposé, ou c'est celui qui a écrit ce briefing.",
        "compare_not_done": "Le briefing doit être terminé pour être comparé.",
    },
    "en": {
        "title": "Briefing",
        "login": "Sign in",
        "password": "Password",
        "enter": "Enter",
        "bad_password": "Wrong password.",
        "too_many": "Too many attempts. Try again in a minute.",
        "logout": "Sign out",
        "run": "Refresh",
        "run_title": "Refresh today's briefings?",
        "run_help": "Panovist re-reads the articles FreshRSS received in the last 24 hours and rewrites the briefing of every category. It takes about 3 minutes and replaces today's briefings.",
        "run_auto": "If you do nothing, the briefings are rewritten every day at {hours}.",
        "run_confirm": "Start the refresh",
        "rerun": "Refresh",
        "rerun_title": "Refresh this category?",
        "rerun_help": "Rewrites this briefing only, from the articles of the last 24 hours. It takes about 30 seconds and replaces the current briefing.",
        "running_help": "Refresh in progress. This page reloads by itself.",
        "updated": "updated at",
        "quiet": "Nothing new in",
        "read": "Read the briefing",
        "newer": "Next day",
        "older": "Previous day",
        "latest": "Today",
        "categories": "categories",
        "categories_one": "category",
        "read_articles": "articles read",
        "read_articles_one": "article read",
        "tech": "Technical details",
        "open_article": "Read the article",
        "verify_tip": "Looks up what other sources say about the main claims of this article (about 1 minute).",
        "verify_running": "Verification in progress: extracting the claims, searching for other sources, then comparing. It takes about a minute; this page reloads by itself.",
        "verify_back": "Back to the briefing",
        "verify_legend": "How to read this page",
        "verify_partial": "Partial search.",
        "verify_partial_engines": "Some search engines did not respond ({engines}): sources may have been missed.",
        "verify_partial_other": "A search failed or returned nothing for at least one claim: sources may have been missed.",
        "verify_claims": "claims checked",
        "sup_one": "independent source supports",
        "sup_many": "independent sources support",
        "con_one": "contradicts",
        "con_many": "contradict",
        "help_corroborated": "at least two independent sources say the same thing.",
        "help_single_source": "only one other source confirms it.",
        "help_contested": "at least one source says otherwise. Read the quotes to judge.",
        "help_unverified": "no other source found. That does not mean it is false.",
        "help_origin": "Two sites running the same wire copy count as one source.",
        "running": "Running",
        "failed": "Failed",
        "empty": "Nothing new",
        "no_briefing": "No briefing for this day.",
        "articles": "articles",
        "groups": "groups",
        "stories": "stories",
        "articles_one": "article",
        "groups_one": "group",
        "stories_one": "story",
        "why": "Why it matters",
        "sources": "Sources",
        "more": "Other articles on this story",
        "flagged": "figure not found in the cited source",
        "days": "Earlier days",
        "all": "All categories",
        "footer": "Summaries are generated automatically from the cited articles. Check the source.",
        "cost": "model calls",
        "tokens": "tokens",
        "last_error": "Last error",
        "verify": "Check the facts",
        "verify_view": "See the verification",
        "verify_title": "Fact check",
        "verify_article": "Verified article",
        "verify_disclaimer": "This page shows what other sources say. It does not establish what is true.",
        "verify_busy": "A verification is already running. Try again in a moment.",
        "verify_degraded": "Search coverage was incomplete",
        "verify_engines": "engines not responding",
        "verify_failed_search": "search failed or returned nothing for at least one claim",
        "verify_in_article": "In the article",
        "verify_supports": "Supports",
        "verify_contradicts": "Contradicts",
        "verify_none": "No relevant source found.",
        "verify_same_origin": "same origin as other results",
        "verify_snippet": "search snippet only",
        "verify_irrelevant": "results unrelated to the claim",
        "verify_origins": "independent origins",
        "st_corroborated": "Corroborated",
        "st_single_source": "Single source",
        "st_contested": "Contested",
        "st_unverified": "Unverified",
        "research": "Dig deeper",
        "research_tip": "Starts a longer, multi-step web research on this topic (several minutes).",
        "research_view": "See the research",
        "research_kicker": "Deep research",
        "research_back": "Back",
        "research_running": "Research in progress. It usually takes several minutes. This page reloads by itself and you can leave it: the research goes on and you will find it here.",
        "research_progress": "Progress",
        "research_soft": "The research service is not answering right now; retrying automatically.",
        "research_busy": "The research service is limiting sign-ins for now. Try again in a quarter of an hour.",
        "research_timeout": "Timed out: the research did not finish within 45 minutes.",
        "research_disclaimer": "This report is machine-written from web sources and can be wrong. Check the sources.",
        "research_service": "Open in the research service",
        "coverage": "Coverage",
        "coverage_tip": "Searches the web for the outlets that cover this story (about 1 minute).",
        "coverage_view": "View coverage",
        "coverage_kicker": "Coverage",
        "coverage_back": "Back to the briefing",
        "coverage_running": "Search in progress: searching the web, then keeping the results about the same story. It takes about a minute; this page reloads by itself.",
        "coverage_busy": "A coverage search is already running. Try again in a moment.",
        "coverage_one": "outlet found",
        "coverage_many": "outlets found",
        "coverage_none": "No outlet found covering this story.",
        "coverage_stats": "{kept} relevant results out of {found} examined.",
        "coverage_labels": "Breakdown by label",
        "coverage_unlabelled": "no label",
        "coverage_outlets": "Outlets found",
        "coverage_missing": "Not found at",
        "coverage_missing_note": "A search that does not find an outlet does not prove it did not cover the story.",
        "focus_title": "Priorities by category",
        "focus_intro": "One category per line, as \"Category = what comes first\". The instruction guides the choice and above all the order of the stories in the next briefings; it applies when the category has more stories than the briefing keeps.",
        "focus_example": "Example: World = Switzerland first, then the other countries",
        "focus_label": "Priorities by category",
        "focus_save": "Save the priorities",
        "focus_bad": "Text too long (5,000 characters at most).",
        "outlets_title": "Tracked outlets",
        "outlets_intro": "One outlet per line, as \"domain = label\" (for example \"left\", \"public\", \"centre\"). The labels are yours: Panovist does not judge them. Blank lines and lines starting with # are ignored. With no labels, the coverage page still works.",
        "outlets_example": "Example: lemonde.fr = centre left",
        "outlets_label": "Outlets table",
        "outlets_save": "Save the table",
        "outlets_bad": "Table too long (20,000 characters at most).",
        "research_bad": "Empty or too long a question (500 characters at most).",
        "model": "Model",
        "settings": "Settings",
        "settings_intro": "The model chosen here writes the next briefings, scheduled or refreshed; the briefings already written are not rewritten.",
        "settings_current": "Current model",
        "settings_from_chosen": "chosen here",
        "settings_from_default": "the server's default model",
        "settings_gone": "The chosen model, {model}, is no longer offered by the server. Briefings are written with the default model until it comes back or another one is chosen.",
        "settings_default": "Default model ({model})",
        "settings_save": "Save",
        "settings_unavailable": "The list of models could not be read, so no choice is possible right now. Try again in a minute:",
        "settings_bad": "That model is not offered by the server.",
        "compare": "Compare with another model",
        "compare_title": "Compare with which model?",
        "compare_help": "Writes a second version of this briefing with the chosen model, without touching the current one. It takes a few minutes.",
        "compare_confirm": "Start the comparison",
        "compare_view": "See the comparison",
        "compare_page": "Model comparison",
        "compare_current": "Current briefing",
        "compare_other": "Comparison",
        "compare_running": "Comparison in progress: the second version is being written, it takes a few minutes. This page reloads by itself.",
        "compare_note": "Both versions start from the same articles and groups, but each model chooses its own stories, so the lists can differ.",
        "compare_flagged": "flagged sentences",
        "compare_use": "Use this model for the next briefings",
        "compare_back": "Back to the briefing",
        "compare_busy": "A refresh or a comparison is already running. Try again in a moment.",
        "compare_bad": "That model is not offered, or it is the one that wrote this briefing.",
        "compare_not_done": "The briefing must be finished before it can be compared.",
    },
}


MONTHS = {
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
    "en": "January February March April May June July August September October November December".split(),
}
WEEKDAYS = {
    "fr": "lundi mardi mercredi jeudi vendredi samedi dimanche".split(),
    "en": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
}
HUES = 6
STATUSES = ("corroborated", "single_source", "contested", "unverified")


def long_date(day: str, language: str) -> str:
    """'2026-12-08' -> 'Mardi 8 décembre 2026' / 'Tuesday, December 8, 2026'."""
    try:
        d = date.fromisoformat(day)
    except ValueError:
        return day
    lang = language if language in MONTHS else "en"
    weekday, month = WEEKDAYS[lang][d.weekday()], MONTHS[lang][d.month - 1]
    if lang == "fr":
        return f"{weekday.capitalize()} {d.day}{'er' if d.day == 1 else ''} {month} {d.year}"
    return f"{weekday}, {month} {d.day}, {d.year}"


def hue(category: str) -> int:
    """Stable colour index of a category."""
    return sum(category.encode()) % HUES


def _safe_url(url: str) -> str:
    return url if url.startswith(("http://", "https://")) else ""


def squash(query: str) -> str:
    """Strip and collapse whitespace: the form a research query is stored and looked up in."""
    return " ".join(query.split())


def local_path(back: str) -> str:
    """The path to return to after a research, or "" when it is not a plain local path."""
    ok = back.startswith("/") and not back.startswith("//") and "\\" not in back and len(back) <= BACK_MAX
    return back if ok and back.isprintable() else ""


def now() -> float:
    return time.time()


def human_duration(seconds: int) -> str:
    """90 -> '1 min 30 s', 45 -> '45 s', 3720 -> '1 h 02 min' (non-breaking spaces)."""
    seconds = max(int(seconds), 0)
    if seconds < 60:
        return f"{seconds}\u00a0s"
    if seconds < 3600:
        return f"{seconds // 60}\u00a0min {seconds % 60:02d}\u00a0s"
    return f"{seconds // 3600}\u00a0h {seconds % 3600 // 60:02d}\u00a0min"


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


def counted(n: int, key: str, text: dict, language: str) -> str:
    """A number with its noun, singular or plural: French counts 0 and 1 as singular, English only 1."""
    single = n == 1 or (language == "fr" and n == 0)
    return f"{n} {text.get(key + '_one', text[key]) if single else text[key]}"


def story_view(story, articles: dict, latest: dict[str, int] | None = None, covered: dict[str, int] | None = None) -> dict:
    """Number the cited sources of a story and attach them to its sentences."""
    numbers: dict[str, int] = {}
    sentences = []
    for s in json.loads(story["sentences"]):
        refs = []
        for aid in s["sources"]:
            if aid in articles:
                numbers.setdefault(aid, len(numbers) + 1)
                refs.append(numbers[aid])
        sentences.append({"text": s["text"], "refs": refs, "flagged": s.get("flagged", False)})

    def source(aid: str, n: int | None = None) -> dict:
        a = articles[aid]
        return {
            "n": n,
            "id": aid,
            "title": a["title"],
            "feed": a["feed_title"],
            "url": _safe_url(a["url"]),
            "verification": (latest or {}).get(aid),
        }

    cited = [source(aid, n) for aid, n in numbers.items()]
    others = [source(aid) for aid in json.loads(story["article_ids"]) if aid in articles and aid not in numbers]
    return {
        "id": story["id"],
        "coverage": (covered or {}).get(story["headline"]),
        "rank": story["rank"],
        "headline": story["headline"],
        "why": story["why"],
        "sentences": sentences,
        "cited": cited,
        "others": others,
    }


def evidence_view(db: Database, vid: int) -> list[dict]:
    """Claims of a verification with their evidence split by stance."""
    out = []
    for c in db.claims(vid):
        rows = [dict(e) for e in db.evidence(c["id"])]
        per_group: dict[int, int] = {}
        for e in rows:
            per_group[e["origin_group"]] = per_group.get(e["origin_group"], 0) + 1
        for e in rows:
            e["url"] = _safe_url(e["url"])
            e["shared"] = e["stance"] != "unrelated" and per_group[e["origin_group"]] > 1
        out.append(
            {
                "c": c,
                "supports": [e for e in rows if e["stance"] == "supports"],
                "contradicts": [e for e in rows if e["stance"] == "contradicts"],
                "unrelated": sum(e["stance"] == "unrelated" for e in rows),
            }
        )
    return out


def create_app(
    settings: Settings,
    verifier_factory: Callable[[Database], Verifier] | None = None,
    research_client: DeepResearch | None = None,
    coverer_factory: Callable[[Database], Coverer] | None = None,
    models_provider: Callable[[], list[str]] | None = None,
) -> FastAPI:
    commit = settings.commit.strip()[:12] if re.fullmatch(r"[0-9a-f]{7,40}", settings.commit.strip()) else ""
    release = f"{__version__} ({commit})" if commit else __version__
    db = Database(settings.db_path)
    templates = Jinja2Templates(directory=HERE / "templates")
    text = TEXT.get(settings.language, TEXT["en"])
    tz = ZoneInfo(settings.timezone)
    templates.env.filters["longdate"] = lambda day: long_date(day, settings.language)
    templates.env.filters["clock"] = lambda ts: datetime.fromtimestamp(ts, tz).strftime("%H:%M") if ts else ""
    templates.env.filters["hue"] = hue
    templates.env.filters["squash"] = squash
    templates.env.filters["count"] = lambda n, key: counted(n, key, text, settings.language)
    run_lock = threading.Lock()
    verify_lock = threading.Lock()
    coverage_lock = threading.Lock()
    searx = Searx(settings.searxng_url, min_interval=settings.searx_min_interval) if settings.verify_enabled else None
    research = research_client
    if research is None and settings.research_enabled:
        research = DeepResearch(settings.ldr_url, settings.ldr_user, settings.research_password)
    polls: dict[int, tuple[float, str]] = {}  # research id -> (last poll time, soft notice)
    polls_lock = threading.Lock()
    state = {"last_error": "", "last_attempt": 0.0}
    failures: dict[str, list[float]] = {}
    failures_lock = threading.Lock()
    # Sessions carry this value; changing it (logout) invalidates every cookie issued before.
    epoch_path = settings.data_dir / "session_epoch"

    def new_epoch() -> str:
        value = secrets.token_urlsafe(16)
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        epoch_path.write_text(value, encoding="utf-8")
        epoch_path.chmod(0o600)
        return value

    state["epoch"] = epoch_path.read_text(encoding="utf-8").strip() if epoch_path.exists() else new_epoch()

    def signed_in(request: Request) -> bool:
        mine = request.session.get("epoch", "")
        return bool(request.session.get("user")) and bool(mine) and hmac.compare_digest(mine, state["epoch"])

    _and = " et " if settings.language == "fr" else " and "
    _slots = [f"{h} h" if settings.language == "fr" else f"{h}:00" for h in settings.schedule_hours]
    hours_text = _slots[0] if len(_slots) == 1 else ", ".join(_slots[:-1]) + _and + _slots[-1]

    def today() -> str:
        return datetime.now(tz).date().isoformat()

    models_cache: dict = {"at": 0.0, "models": None, "error": ""}
    models_lock = threading.Lock()

    def fetch_models() -> list[str]:
        llm = LLM(
            settings.llm_api, settings.llm_url, settings.llm_model, settings.embed_model,
            api_key=settings.llm_key, timeout=MODELS_TIMEOUT,
        )
        try:
            return llm.models()
        finally:
            llm.close()

    def list_models(fresh: bool = False) -> tuple[list[str] | None, str]:
        """Models the server offers (None and a reason when it cannot be asked), cached for MODELS_TTL seconds."""
        with models_lock:
            t = now()
            ttl = MODELS_TTL if models_cache["models"] is not None else MODELS_RETRY
            if fresh or models_cache["at"] == 0.0 or t - models_cache["at"] >= ttl:
                try:
                    models_cache.update(models=(models_provider or fetch_models)(), error="")
                except LLMError as exc:
                    models_cache.update(models=None, error=str(exc))
                models_cache["at"] = t
            return models_cache["models"], models_cache["error"]

    def chosen_model() -> str:
        return db.get_setting("llm_model")

    def run_day(day: str, categories: list[str] | None = None) -> None:
        if not run_lock.acquire(blocking=False):
            return
        try:
            state["last_attempt"] = time.time()
            began = time.monotonic()
            briefer = build(settings, db)
            todo = categories or briefer.categories()
            log.info("run for %s started: %s", day, ", ".join(todo) or "no category")
            statuses = [briefer.run(day, category) for category in todo]
            log.info("run for %s finished in %.0f s: %s", day, time.monotonic() - began, tally(statuses))
            state["last_error"] = ""
        except Exception as exc:
            log.exception("run for %s failed", day)
            state["last_error"] = f"{type(exc).__name__}: {exc}"[:500]
        finally:
            run_lock.release()

    async def scheduler() -> None:
        while True:
            try:
                now = datetime.now(tz)
                started = [b["started_at"] for b in db.briefings_for(now.date().isoformat())]
                due = run_due(now, settings.schedule_hours, max(started) if started else None)
                if due and not run_lock.locked() and time.time() - state["last_attempt"] > RETRY_AFTER:
                    log.info("scheduled run due at %s", now.strftime("%H:%M"))
                    await asyncio.to_thread(run_day, now.date().isoformat())
            except Exception:
                log.exception("scheduler tick failed")
            await asyncio.sleep(60)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(scheduler()) if settings.scheduler else None
        if task:
            log.info("scheduler on: runs at %s h (%s)", ", ".join(map(str, settings.schedule_hours)), settings.timezone)
        else:
            log.info("scheduler off")
        yield
        if task:
            task.cancel()
        db.close()

    app = FastAPI(title="Panovist", version=__version__, docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(SessionMiddleware, secret_key=settings.session_secret(), same_site="lax", max_age=SESSION_DAYS * 86400)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def guard(request: Request) -> None:
        if settings.auth == "password" and not signed_in(request):
            raise HTTPException(status_code=303, headers={"Location": "/login"})

    def csrf(request: Request) -> str:
        if "csrf" not in request.session:
            request.session["csrf"] = secrets.token_urlsafe(24)
        return request.session["csrf"]

    def check_csrf(request: Request, token: str) -> None:
        expected = request.session.get("csrf", "")
        if not expected or not hmac.compare_digest(token, expected):
            raise HTTPException(status_code=403, detail="bad CSRF token")

    def page(request: Request, name: str, **context) -> HTMLResponse:
        base = {
            "t": text,
            "lang": settings.language,
            "csrf": csrf(request),
            "auth": settings.auth == "password",
            "version": release,
            "busy": run_lock.locked(),
            "last_error": state["last_error"],
            "verify_on": settings.verify_enabled,
            "coverage_on": settings.verify_enabled,
            "research_on": settings.research_enabled,
            "hours": hours_text,
            "show_settings": name != "login.html",
        }
        return templates.TemplateResponse(request, name, base | context)

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "commit": commit}

    @app.get("/health/briefings")
    def health_briefings():
        """For a probe: 503 when the latest scheduled run did not start or left a failed briefing. No login."""
        if not settings.scheduler:
            return {"status": "off"}
        now = datetime.now(tz)
        slot = last_slot(now, settings.schedule_hours)
        rows = db.briefings_for(slot.date().isoformat())
        started = max((b["started_at"] for b in rows), default=None)
        failed = sum(b["status"] == "failed" for b in rows)
        status = schedule_state(now, slot, started, failed)
        body = {
            "status": status,
            "slot": slot.isoformat(timespec="minutes"),
            "last_started": datetime.fromtimestamp(started, tz).isoformat(timespec="minutes") if started else None,
            "briefings": len(rows),
            "failed": int(failed),
        }
        return JSONResponse(body, status_code=200 if status == "ok" else 503)

    @app.get("/login", response_class=HTMLResponse)
    def login_form(request: Request):
        if settings.auth != "password" or signed_in(request):
            return RedirectResponse("/", status_code=303)
        return page(request, "login.html", error="")

    @app.post("/login", response_class=HTMLResponse)
    def login(request: Request, password: str = Form("")):
        if settings.auth != "password":
            return RedirectResponse("/", status_code=303)
        ip = request.client.host if request.client else "?"
        ok = hmac.compare_digest(password.encode(), settings.ui_password.encode())
        with failures_lock:
            recent = [t for t in failures.get(ip, []) if time.time() - t < 60]
            blocked = len(recent) >= 5
            if blocked:
                failures[ip] = recent
            elif ok:
                failures.pop(ip, None)
            else:
                failures[ip] = recent + [time.time()]
        if blocked:
            return page(request, "login.html", error=text["too_many"])
        if ok:
            request.session.clear()
            request.session["user"] = "owner"
            request.session["epoch"] = state["epoch"]
            return RedirectResponse("/", status_code=303)
        return page(request, "login.html", error=text["bad_password"])

    @app.post("/logout")
    def logout(request: Request, token: str = Form("")):
        check_csrf(request, token)
        request.session.clear()
        state["epoch"] = new_epoch()  # a copied cookie stops working too
        return RedirectResponse("/login", status_code=303)

    @app.get("/")
    def home(request: Request):
        guard(request)
        days = db.days(1)
        return RedirectResponse(f"/d/{days[0] if days else today()}", status_code=303)

    @app.get("/d/{day}", response_class=HTMLResponse)
    def day_page(request: Request, day: str):
        guard(request)
        if not DAY.fullmatch(day):
            raise HTTPException(status_code=404)
        cards = []
        for b in db.briefings_for(day):
            stories = db.stories(b["id"])
            cards.append({"b": b, "headlines": [s["headline"] for s in stories], "n": len(stories)})
        cards.sort(key=lambda c: c["b"]["category"].lower())
        refresh = any(c["b"]["status"] == "running" for c in cards) or run_lock.locked()
        days = db.days()
        at = days.index(day) if day in days else -1
        return page(
            request,
            "day.html",
            day=day,
            cards=[c for c in cards if c["b"]["status"] != "empty"],
            quiet=[c["b"]["category"] for c in cards if c["b"]["status"] == "empty"],
            totals={
                "stories": sum(c["n"] for c in cards),
                "articles": sum(c["b"]["n_articles"] for c in cards),
                "updated": max((c["b"]["finished_at"] or 0 for c in cards), default=0),
            },
            newer=days[at - 1] if at > 0 else "",
            older=days[at + 1] if 0 <= at < len(days) - 1 else "",
            today=today(),
            refresh=refresh,
        )

    def researched(queries: list[str]) -> dict[str, int]:
        return db.latest_researches(queries) if settings.research_enabled else {}

    @app.get("/d/{day}/{category}", response_class=HTMLResponse)
    def briefing_page(request: Request, day: str, category: str):
        guard(request)
        b = db.briefing(day, category) if DAY.fullmatch(day) else None
        if b is None:
            raise HTTPException(status_code=404)
        stories = db.stories(b["id"])
        ids = {aid for s in stories for aid in json.loads(s["article_ids"])}
        articles = db.articles_by_id(sorted(ids))
        latest = {}
        if settings.verify_enabled:
            latest = {aid: v["id"] for aid in articles if (v := db.latest_verification(aid))}
        covered = db.latest_coverages([s["headline"] for s in stories]) if settings.verify_enabled else {}
        views = [story_view(s, articles, latest, covered) for s in stories]
        others: list[str] = []
        if b["status"] == "done":
            models, _ = list_models()
            others = [m for m in models or [] if m != b["model"]]
        return page(
            request,
            "briefing.html",
            day=day,
            b=b,
            stories=views,
            compare_models=others,
            has_compare=db.briefing(day, category, "compare") is not None,
            refresh=b["status"] == "running",
            today=today(),
            researched=researched([squash(s["headline"]) for s in views]),
        )

    @app.post("/run")
    def run(request: Request, token: str = Form(""), day: str = Form(""), category: str = Form("")):
        guard(request)
        check_csrf(request, token)
        day = day if DAY.fullmatch(day) else today()
        threading.Thread(target=run_day, args=(day, [category] if category else None), daemon=True).start()
        time.sleep(0.3)  # let the first briefing row appear before the redirect
        return RedirectResponse(f"/d/{day}/{category}" if category and db.briefing(day, category) else f"/d/{day}", status_code=303)

    def run_compare(bid: int, day: str, category: str, model: str) -> None:
        try:
            build(settings, db, model).run(day, category, variant="compare")
        except Exception as exc:  # e.g. the model client cannot be built: the page must still end in a state
            log.exception("comparison %s / %s failed", day, category)
            db.finish_briefing(bid, "failed", f"{type(exc).__name__}: {exc}")
        finally:
            run_lock.release()

    @app.post("/compare")
    def compare(
        request: Request,
        token: str = Form(""),
        day: str = Form(""),
        category: str = Form(""),
        model: str = Form(""),
    ):
        guard(request)
        check_csrf(request, token)
        b = db.briefing(day, category) if DAY.fullmatch(day) else None
        if b is None:
            raise HTTPException(status_code=404)
        if b["status"] != "done":
            raise HTTPException(status_code=409, detail=text["compare_not_done"])
        models, error = list_models(fresh=True)
        if models is None:
            raise HTTPException(status_code=503, detail=f"{text['settings_unavailable']} {error}")
        if model not in models or model == b["model"]:
            raise HTTPException(status_code=400, detail=text["compare_bad"])
        if not run_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail=text["compare_busy"])
        try:
            bid = db.start_briefing(day, category, model, "compare")  # the page exists before the run is under way
            threading.Thread(target=run_compare, args=(bid, day, category, model), daemon=True).start()
        except Exception:
            run_lock.release()
            raise
        return RedirectResponse(f"/d/{day}/{quote(category)}/compare", status_code=303)

    @app.get("/d/{day}/{category}/compare", response_class=HTMLResponse)
    def compare_page(request: Request, day: str, category: str):
        guard(request)
        b = db.briefing(day, category) if DAY.fullmatch(day) else None
        c = db.briefing(day, category, "compare") if b else None
        if b is None or c is None:
            raise HTTPException(status_code=404)
        rows = [(b, "l", text["compare_current"]), (c, "r", text["compare_other"])]
        stories = {r["id"]: db.stories(r["id"]) for r, _, _ in rows}
        ids = {aid for ss in stories.values() for s in ss for aid in json.loads(s["article_ids"])}
        articles = db.articles_by_id(sorted(ids))
        chosen = chosen_model() or settings.llm_model
        cols = []
        for r, p, label in rows:
            views = [story_view(s, articles) for s in stories[r["id"]]]
            cols.append(
                {
                    "b": r, "p": p, "label": label, "stories": views,
                    "flagged": sum(x["flagged"] for v in views for x in v["sentences"]),
                    "tokens": r["tokens_in"] + r["tokens_out"],
                    "duration": human_duration(r["finished_at"] - r["started_at"]) if r["finished_at"] else "",
                    "use": p == "r" and r["status"] == "done" and r["model"] != chosen,
                }
            )
        return page(request, "compare.html", day=day, category=category, cols=cols, refresh=c["status"] == "running")

    @app.get("/settings", response_class=HTMLResponse)
    def settings_page(request: Request):
        guard(request)
        models, error = list_models()
        chosen = chosen_model()
        gone = bool(chosen) and chosen != settings.llm_model and models is not None and chosen not in models
        return page(
            request,
            "settings.html",
            models=models,
            error=error,
            chosen=chosen,
            current=settings.llm_model if gone else chosen or settings.llm_model,
            default=settings.llm_model,
            gone=gone,
            outlets=db.get_setting("outlets"),
            focus=db.get_setting("focus"),
        )

    @app.post("/settings/focus")
    def save_focus(request: Request, token: str = Form(""), focus: str = Form("")):
        guard(request)
        check_csrf(request, token)
        if len(focus) > FOCUS_MAX:
            raise HTTPException(status_code=400, detail=text["focus_bad"])
        db.set_setting("focus", focus)
        return RedirectResponse("/settings", status_code=303)

    @app.post("/settings/outlets")
    def save_outlets(request: Request, token: str = Form(""), outlets: str = Form("")):
        guard(request)
        check_csrf(request, token)
        if len(outlets) > OUTLETS_MAX:
            raise HTTPException(status_code=400, detail=text["outlets_bad"])
        db.set_setting("outlets", outlets)
        return RedirectResponse("/settings", status_code=303)

    @app.post("/settings")
    def save_settings(request: Request, token: str = Form(""), model: str = Form(""), back: str = Form("")):
        guard(request)
        check_csrf(request, token)
        model = model.strip()
        if model:  # the empty value means "back to the configured default"
            models, error = list_models(fresh=True)
            if models is None:
                raise HTTPException(status_code=503, detail=f"{text['settings_unavailable']} {error}")
            if model not in models:
                raise HTTPException(status_code=400, detail=text["settings_bad"])
        db.set_setting("llm_model", model)
        return RedirectResponse(local_path(back) or "/settings", status_code=303)

    def run_verification(vid: int) -> None:
        try:
            (verifier_factory or (lambda d: build_verifier(settings, d, searx)))(db).run(vid)
        except Exception as exc:  # e.g. the model client cannot be built: the page must still end in a state
            log.exception("verification %s failed", vid)
            db.finish_verification(vid, "failed", f"{type(exc).__name__}: {exc}")
        finally:
            verify_lock.release()

    @app.post("/verify")
    def verify(request: Request, token: str = Form(""), article: str = Form("")):
        guard(request)
        if not settings.verify_enabled:
            raise HTTPException(status_code=404)
        check_csrf(request, token)
        if not db.articles_by_id([article]):
            raise HTTPException(status_code=404)
        if not verify_lock.acquire(blocking=False):
            running = db.running_verification()
            if running:
                return RedirectResponse(f"/v/{running['id']}", status_code=303)
            raise HTTPException(status_code=503, detail=text["verify_busy"])
        try:
            vid = db.start_verification(article)
            threading.Thread(target=run_verification, args=(vid,), daemon=True).start()
        except Exception:
            verify_lock.release()
            raise
        return RedirectResponse(f"/v/{vid}", status_code=303)

    @app.get("/v/{vid}", response_class=HTMLResponse)
    def verification_page(request: Request, vid: int):
        guard(request)
        v = db.verification(vid) if settings.verify_enabled else None
        if v is None:
            raise HTTPException(status_code=404)
        article = db.articles_by_id([v["article_id"]]).get(v["article_id"])
        claims = evidence_view(db, vid) if v["status"] == "done" else []
        back = ""
        if article and db.briefing(article["first_day"], article["category"]):
            back = f"/d/{article['first_day']}/{quote(article['category'])}"
        return page(
            request,
            "verification.html",
            v=v,
            article=article,
            article_url=_safe_url(article["url"]) if article else "",
            claims=claims,
            counts={k: sum(c["c"]["status"] == k for c in claims) for k in STATUSES},
            back=back,
            engines=json.loads(v["engines_down"] or "[]"),
            refresh=v["status"] == "running",
            vid=vid,
            researched=researched([squash(c["c"]["text"]) for c in claims]),
        )

    def run_coverage(cid: int) -> None:
        try:
            (coverer_factory or (lambda d: build_coverer(settings, d, searx)))(db).run(cid)
        except Exception as exc:  # e.g. the model client cannot be built: the page must still end in a state
            log.exception("coverage %s failed", cid)
            db.finish_coverage(cid, "failed", f"{type(exc).__name__}: {exc}")
        finally:
            coverage_lock.release()

    @app.post("/coverage")
    def start_coverage(request: Request, token: str = Form(""), story: str = Form(""), back: str = Form("")):
        guard(request)
        if not settings.verify_enabled:
            raise HTTPException(status_code=404)
        check_csrf(request, token)
        rows = db.story(int(story)) if story.isdigit() else None
        if rows is None:
            raise HTTPException(status_code=404)
        if not coverage_lock.acquire(blocking=False):
            running = db.running_coverage()
            if running:
                return RedirectResponse(f"/c/{running['id']}", status_code=303)
            raise HTTPException(status_code=503, detail=text["coverage_busy"])
        try:
            sentences = " ".join(x["text"] for x in json.loads(rows["sentences"]))
            context = f"{rows['headline']}. {sentences}".strip()
            cid = db.start_coverage(rows["headline"], context, local_path(back) or "/")
            threading.Thread(target=run_coverage, args=(cid,), daemon=True).start()
        except Exception:
            coverage_lock.release()
            raise
        return RedirectResponse(f"/c/{cid}", status_code=303)

    @app.get("/c/{cid}", response_class=HTMLResponse)
    def coverage_page(request: Request, cid: int):
        guard(request)
        c = db.coverage(cid) if settings.verify_enabled else None
        if c is None:
            raise HTTPException(status_code=404)
        results = json.loads(c["results"] or "{}") if c["status"] == "done" else {}
        for o in results.get("outlets", []):
            for a in o["articles"]:
                a["url"] = _safe_url(a["url"])
        return page(request, "coverage.html", c=c, results=results, refresh=c["status"] == "running")

    @app.post("/research")
    def start_research(request: Request, token: str = Form(""), query: str = Form(""), back: str = Form("")):
        guard(request)
        if not settings.research_enabled:
            raise HTTPException(status_code=404)
        check_csrf(request, token)
        query = squash(query)
        if not query or len(query) > QUERY_MAX:
            raise HTTPException(status_code=400, detail=text["research_bad"])
        back = local_path(back)
        try:
            rid = db.start_research(query, back, research.start(query))
        except DeepResearchError as exc:
            rid = db.start_research(query, back, "", "failed", text["research_busy"] if exc.busy else str(exc))
        return RedirectResponse(f"/r/{rid}", status_code=303)

    def poll_research(r) -> str:
        """Advance a running research (at most one poll per POLL_EVERY seconds); returns a soft notice."""
        rid, t = r["id"], now()
        with polls_lock:
            last, notice = polls.get(rid, (0.0, ""))
            if t - last < POLL_EVERY:
                return notice
            polls[rid] = (t, notice)
        try:
            progress = research.progress(r["remote_id"])
            if progress.state == "failed":
                db.finish_research(rid, "failed", progress.error or text["failed"])
            elif progress.state == "done":
                report = research.report(r["remote_id"])
                db.finish_research(rid, "done", report=report.markdown, sources=[list(x) for x in report.sources])
                db.update_research(rid, percent=100)
            else:
                db.update_research(rid, percent=progress.percent)
            notice = ""
        except DeepResearchError as exc:
            if t - r["created"] > RESEARCH_TIMEOUT:
                db.finish_research(rid, "failed", text["research_timeout"])
                notice = ""
            else:
                notice = f"{text['research_soft']} ({exc})"
        with polls_lock:
            if db.research(rid)["status"] == "running":
                polls[rid] = (t, notice)
            else:
                polls.pop(rid, None)
        return notice

    @app.get("/r/{rid}", response_class=HTMLResponse)
    def research_page(request: Request, rid: int):
        guard(request)
        r = db.research(rid) if settings.research_enabled else None
        if r is None:
            raise HTTPException(status_code=404)
        notice = poll_research(r) if r["status"] == "running" else ""
        r = db.research(rid)
        done = r["status"] == "done"
        sources = [{"url": _safe_url(u), "title": ti} for u, ti in json.loads(r["sources"])] if done else []
        public = settings.ldr_public_url.strip().rstrip("/")
        return page(
            request,
            "research.html",
            r=r,
            report_html=Markup(render(r["report"])) if done else "",  # mdlite output is the only trusted markup
            sources=sources,
            service_url=f"{public}/results/{quote(r['remote_id'], safe='')}" if _safe_url(public) and r["remote_id"] else "",
            notice=notice,
            refresh=r["status"] == "running",
        )

    return app
