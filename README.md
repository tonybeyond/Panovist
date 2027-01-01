# Panovist

A self-hosted daily briefing for your [FreshRSS](https://freshrss.org) feeds.

Every morning Panovist reads the articles FreshRSS received in the last 24 hours, groups the ones about
the same event, and writes one short briefing per FreshRSS category with the model of your choice. Every
sentence links to the articles it came from. FreshRSS stays your reader; Panovist only reads from it.

Status: early (0.1). Single user. The daily briefing, the on-demand verification of one article and the
hand-off of a question to a self-hosted deep-research service work; coverage analysis is planned, not built.

## What it does

1. Fetches the day's articles per category through the FreshRSS Google Reader API.
2. Drops duplicates and groups articles about the same event with embeddings.
3. Asks the model to shortlist the stories that matter and to merge the ones it recognises as the same event,
   then caps how many stories one feed can contribute so a prolific feed cannot fill the briefing.
4. Fetches the full text of the shortlisted articles when the feed only carries an excerpt.
5. Writes each story from the supplied articles only, then checks the result in code:
   a sentence that cites no supplied article is dropped, and a sentence containing a figure that is
   absent from the article it cites is highlighted.
6. Optionally, on demand: **Verify** an article to see what other, independent sources say about its main
   claims (see [Verification](#verification)).
7. Optionally, on demand: **Dig deeper** on a story or a claim by handing it to a self-hosted deep-research
   service (see [Deep research](#deep-research)).

## What it does not do

- It does not tell you whether a story is true. The summaries are machine-written and can be wrong;
  the links are there so you can check.
- It does not bypass paywalls. Excerpt-only articles are summarised from the excerpt.
- It does not publish anything. It is a personal tool: do not republish the briefings.

## Requirements

- FreshRSS with **Allow API access** enabled (Administration → Authentication) and an **API password**
  set in your profile.
- A chat model and an embedding model behind either the Ollama API or any OpenAI-compatible endpoint.
  With Ollama cloud models or a hosted provider, the article text leaves your network.
- Docker, or Python 3.12+.

## Run with Docker Compose

```bash
cp .env.example .env    # then fill it in
docker compose up -d --build
```

Open `http://<host>:8080`, sign in with `PANOVIST_PASSWORD`, and press **Generate now** for a first
briefing. After that it runs every day at `PANOVIST_SCHEDULE_HOUR`.

The same `compose.yaml` works as a Komodo stack pointed at this repository.

### Updating a deployment

When the stack directory is a git clone of this repository, one script does the update:

```sh
scripts/deploy.sh
```

It asks GitHub whether the tests passed for the commit it is about to deploy and stops if they did not
(`--skip-ci` skips the question). Then it pulls, rebuilds, restarts, waits for the container to be healthy and runs
`panovist check` inside it. It needs git, docker compose, curl and python3 on the host. If the container does not
come back healthy or a page fails, it prints the command that goes back.

Each deployed image is also tagged with its short commit (`panovist:37904b1`), and the footer of every page shows
the commit that is running. The last three images are kept:

```sh
scripts/deploy.sh --list             # images kept, and the one that runs
scripts/deploy.sh --rollback         # restart on the previous image, without rebuilding
scripts/deploy.sh --rollback <sha>   # restart on the image of that commit
```

A rollback changes the running image only; the next plain `scripts/deploy.sh` returns to the tip of the branch.

`panovist check` renders the home page and the briefings it links to, in-process: no password, no network, nothing
written. It exits 1 when a page does not render.

### Logs

`docker compose logs panovist` shows one line per briefing and two per run:

```
panovist: scheduler on: runs at 6, 18 h (Europe/Zurich)
panovist: scheduled run due at 06:00
panovist: run for 2026-12-09 started: News, Tech
panovist: briefing 2026-12-09 / News: done in 103 s, 9 LLM calls, model example:cloud
panovist: run for 2026-12-09 finished in 248 s: 1 done, 1 empty
```

### Watching the scheduled runs

`GET /health/briefings` needs no login and is meant for a monitoring probe. It answers 200 with
`{"status": "ok"}` when the latest scheduled run started and left no failed briefing, and 503 with `late` (the run
did not start within 20 minutes of its slot) or `failed`. It gives counts and times only, never category names or
error texts. `/health` stays a plain liveness check, used by the container's own health check.

## Run without Docker

```bash
uv sync
set -a; . ./.env; set +a
uv run panovist serve --port 8080
```

`uv run panovist run` builds today's briefings from the command line (`--model NAME` uses another chat model
for that run only), and `uv run panovist categories` lists the categories that would get one.

## Configuration

Everything is set with environment variables; see [.env.example](.env.example). Every secret also
accepts a `*_FILE` variant holding the path of a file that contains the value.

| Variable | Default | Meaning |
|---|---|---|
| `PANOVIST_FRESHRSS_URL`, `_USER`, `_API_PASSWORD` | | FreshRSS address and API credentials |
| `PANOVIST_LLM_API` | `ollama` | `ollama` or `openai` |
| `PANOVIST_LLM_URL` | `http://localhost:11434` | Base URL (include `/v1` for OpenAI-compatible servers) |
| `PANOVIST_LLM_MODEL` | | Chat model |
| `PANOVIST_EMBED_MODEL` | `nomic-embed-text-v2-moe` | Embedding model |
| `PANOVIST_PASSWORD` | | Login password for the web UI |
| `PANOVIST_AUTH` | `password` | `none` disables the login; only behind your own access control |
| `PANOVIST_LANGUAGE` | `fr` | Language of the briefings and of the UI (`fr`, `en`) |
| `PANOVIST_SCHEDULE_HOUR`, `PANOVIST_TIMEZONE` | `6`, `Europe/Zurich` | When the daily run starts. Several hours give the day several editions: `6,18` |
| `PANOVIST_EXCLUDE_CATEGORIES` | | Comma-separated categories to skip |
| `PANOVIST_MAX_STORIES` | `8` | Stories per briefing |
| `PANOVIST_MAX_PER_FEED` | `3` | In a category with several feeds, most stories a single feed may contribute (the briefing gets shorter rather than padded); `0` = no cap |
| `PANOVIST_CLUSTER_THRESHOLD` | `0.82` | Cosine similarity above which two articles are the same story |
| `PANOVIST_FETCH_FULLTEXT` | `true` | Fetch the page of shortlisted excerpt-only articles |
| `PANOVIST_YOUTUBE_TRANSCRIPTS` | `true` | Summarise and verify a YouTube video from its subtitles (fetched from YouTube) instead of its description. Videos without subtitles keep their description; auto-generated subtitles can misspell names and figures |
| `PANOVIST_TRANSCRIPT_CHARS` | `12000` | How much of a transcript the model reads, from the start of the video |
| `PANOVIST_YOUTUBE_PROXY` (or `_FILE`) | empty | HTTP(S) proxy for the subtitle requests only (`http://host:port`, optionally `user:password@`). YouTube refuses most VPN and datacentre addresses; a proxy that leaves from a home connection gets through. Nothing else goes through it |
| `PANOVIST_SEARXNG_URL` | | Base URL of a [SearXNG](https://docs.searxng.org) instance with the JSON format enabled; empty hides verification |
| `PANOVIST_SEARX_MIN_INTERVAL` | `3.0` | Minimum seconds between two searches |
| `PANOVIST_VERIFY_MAX_CLAIMS` | `5` | Claims checked per article |
| `PANOVIST_VERIFY_RESULTS` | `4` | Search results examined per claim |
| `PANOVIST_LDR_URL`, `_USER`, `_PASSWORD` | | Address and account of a self-hosted [local-deep-research](https://github.com/LearningCircuit/local-deep-research) service; all three must be set, otherwise deep research is hidden. The password also accepts `PANOVIST_LDR_PASSWORD_FILE` |
| `PANOVIST_LDR_PUBLIC_URL` | | Optional address of that service's own UI as your browser reaches it; when set, a finished research links to its page there |
| `PANOVIST_RETENTION_DAYS` | `90` | Days the text and vectors of articles used by no story are kept (see [Storage](#storage)); `0` keeps everything |
| `PANOVIST_GDELT` | `true` | Collect world events from GDELT (see [World events](#world-events)); `false` makes no request |
| `PANOVIST_GDELT_DAYS` | `30` | Days the events are kept, at least 2; the daily totals by country stay |
| `PANOVIST_DATA_DIR` | `./data` | SQLite database and session key |

The clustering threshold depends on the embedding model and on your feeds. Lower it if the same event
shows up as several stories, raise it if unrelated articles are grouped.

## Choosing and comparing models

The **Settings** page lists the chat models your server offers (Ollama `/api/tags`, or `/models` on an
OpenAI-compatible endpoint; embedding models are left out) and lets you pick the one that writes the briefings.
The choice is stored in the database and applies to the next briefings, whether scheduled, refreshed or started
with `panovist run`; briefings already written are not rewritten. `PANOVIST_LLM_MODEL` stays the default until you
choose one, and choosing "default" goes back to it. Verification keeps using `PANOVIST_LLM_MODEL`. If the model you
chose is later removed from the server, briefings are written with `PANOVIST_LLM_MODEL` and the Settings page says so;
your choice is kept and used again if the model comes back.

With several hours in `PANOVIST_SCHEDULE_HOUR`, the briefings of the earlier hours are kept: the pages of a day and of a
category then link to each edition. The latest one is shown first and is the one linked from the World page. A refresh
between two hours replaces the current edition, and a failed or empty briefing is not kept.

On a finished briefing, **Compare with another model** writes a second version of it with a model you pick, from
the same stored articles and groups, and shows the two side by side with their figures (stories, flagged
sentences, model calls, tokens, duration). The current briefing is not touched, there is at most one comparison per
day and category (a new one replaces it), and from the comparison page you can adopt the new model for the next
briefings. Each model chooses its own stories, so the two lists can differ.

## Priorities by category

In **Settings** you can give a category an editorial priority, one `Category = what comes first` per line, for
example `World = Switzerland first, then the other countries`. The instruction is given to the model that chooses
and orders the stories of the next briefings. It only has an effect when the category has more stories than the
briefing keeps (`PANOVIST_MAX_STORIES`); with a priority, twice as many candidate stories are considered.

A priority may name several levels ("Geneva first, then national news, then the other countries"). The model places
each story it picks in a level; Panovist then orders the briefing by level and shares the places between the levels
(three levels and eight stories give 3 + 3 + 2), so the first level cannot crowd out the others. The cap per feed
(`PANOVIST_MAX_PER_FEED`) counts within each level.

## Verification

With `PANOVIST_SEARXNG_URL` set, every source link of a briefing gets a **Verify** button. Panovist then
extracts the article's main checkable claims (each tied to a passage that is checked to exist in the article),
searches for them through SearXNG, reads what it finds, and shows for each claim what other sources say, with
verbatim quotes and links. A claim is *corroborated* when at least two independent origins support it and none
contradicts it, *single source* when one does, *contested* when at least one source contradicts it, and
*unverified* when nothing relevant was found. Sources on the article's own site are ignored, and copies of the
same text (agency wire copy) count as one origin. Quotes the model returns are checked against the text they
are attributed to; a stance with an invented quote is discarded.

Limits:

- The search engines decide what is found. A different query or engine can give a different picture.
- No corroboration is not a refutation: a claim may be true and simply absent from the sources that were found.
- The result is never a verdict on the article, and there is no global score. It shows provenance and evidence.
- When an engine did not answer or a claim returned nothing, the page says that the search coverage was incomplete.
- Passages of the article are sent to SearXNG as search queries (and on to the engines it uses) and
  to the model, together with the text of the pages found. One verification runs at a time.

## Coverage

With `PANOVIST_SEARXNG_URL` set, every story also gets a **Coverage** button: who else is reporting it. Panovist
searches the web for the headline, keeps the results that are about the same story (compared with the embedding
model, `PANOVIST_COVERAGE_MIN_SIMILARITY`, default `0.45`), and lists the outlets found with their articles.

In **Settings** you can keep a table of outlets, one `domain = label` per line (`lemonde.fr = centre gauche`). The
labels are yours — orientation, ownership, country, anything — and Panovist does not rate outlets itself. With a
table, the coverage page counts the outlets per label and lists the outlets of your table that the search did not
find. That list is a hint, not a proof: a search engine missing an outlet does not mean it stayed silent. One
search returns a limited number of results (`PANOVIST_COVERAGE_RESULTS`, default `30`, usually fewer in practice).

## Deep research

With `PANOVIST_LDR_URL`, `PANOVIST_LDR_USER` and `PANOVIST_LDR_PASSWORD` set, every claim of a verification and
every story of a briefing gets a **Dig deeper** button. It hands the text to your deep-research service, which
runs a longer, multi-step web research (several minutes). Panovist shows the progress on its own page, which
reloads by itself and can be left and reopened later, then renders the finished report and its sources.
Researches are stored in the database; one left running when Panovist restarts is picked up again.

Limits:

- It needs an account on the research service, and that service does the searching and the writing with its own
  model: the question (a story headline or a claim, at most 500 characters) is sent to it, and from there to the
  search engines and model it uses. Nothing else is sent.
- The report is machine-written from web sources and can be wrong; check the sources it lists.
- If the service stops answering, the page says so and keeps trying; after 45 minutes of errors the research is
  marked failed. Panovist cannot cancel a research once started.

## World events

Panovist collects the conflicts reported by [GDELT 2.0](https://www.gdeltproject.org), a public project that turns the
world's news into coded events and publishes a file every 15 minutes. The **World** page (`/world`) shows them:

- a map of the number of articles by country, drawn by the server, with a zoom by region;
- the most reprinted articles. GDELT gives no title, so the page reads one in the address of the article; articles under
  the same title count as one, ranked by the number of sites that ran it. Unless the interface is in English, the model
  translates the titles, corrects the type of conflict and the country, and leaves out what is no conflict, such as a
  storm that "takes aim" at a coast; the original title stays below, next to the link to the source;
- filters by period (24 hours, 7 or 30 days), country, type, gravity and words, all in the address of the page.

Briefings and events are linked both ways. A story about a conflict or relations between states shows the countries it
concerns, with the number of articles on each; the page of a country lists the stories of your briefings about it. The
model names the countries in one more call per briefing, made once the briefing is finished: if it fails, only the links
are missing. Briefings written before this version have none.

Titles are translated five at a time and kept as long as the events. Those of the page as it opens are prepared after
each collection, about 200 a day; those of another country, period or search the first time you ask for them: the page
shows the original titles, then reloads. When the model fails, the original titles stay and it is asked again five
minutes later. In the same answer the model says which type of conflict each title reports and which
countries it is about: it reads 60 of them to show 40. GDELT locates the event, not the newspaper, but often gives
several countries to one article; its own choice stays when the title does not tell, or when the interface is in
English. Filtered by country, the list keeps the stories that both GDELT and the model link to it.
The map and the totals by country still count every article GDELT coded as a conflict.

About the data:

- Kept: verbal and material conflicts with a Goldstein score of -3 or less. An event has a place, two actors, a code
  and the address of an article, but no title and no text, and it is coded by a machine: expect errors.
- GDELT Events reads mostly English-language sites, so a country's count reflects press attention as much as facts.
- The collection has its own task. When GDELT is slow, down or unreadable, the briefings are written as usual.
- After a stop, the files of the last 24 hours are fetched, 12 at a time. Nothing is collected when less than 300 MB of
  disk is free. Thirty days take about 140 MB.
- `GET /health/gdelt` (no login) answers 200 `ok`, `starting` or `off`, and 503 `late` when nothing came in for 2 hours.
- `PANOVIST_GDELT=false` stops the collection, removes the page and the links, and leaves what was collected in the database.

The outlines come from [Natural Earth](https://www.naturalearthdata.com) (public domain), cut by
[scripts/build_world_map.py](scripts/build_world_map.py), which says how disputed areas are drawn.

## Storage

Everything is in one SQLite file. Once a day, the scheduler empties the articles older than `PANOVIST_RETENTION_DAYS`
that no briefing uses: their text and vector go, their title and link stay so that an old article FreshRSS sends
again is still recognised. Briefings, the articles they cite, verifications and researches are never deleted. A
briefing older than that can no longer be compared with another model. When a purge leaves a lot of free space, the
file is compacted, provided the disk has room for the copy.

The schema is versioned (`PRAGMA user_version`) and updated on start. Migrations only add to it, so the previous
image still runs on the file after a rollback.

## Security notes

- The web UI has a login by default and is meant for a private network. Put it behind TLS if it is
  reachable from anywhere else.
- Panovist fetches URLs found in feeds. It refuses non-public addresses on every redirect hop, honours
  `robots.txt`, and limits itself to one request per second per site. It connects to the address it
  checked, so a DNS answer that changes afterwards cannot redirect the request, and it ignores proxy
  settings from the environment. Egress rules are still worth having if the host can reach sensitive services.
- Signing out invalidates every session cookie issued before; sessions last 7 days.
- Feed content is untrusted text given to a model. The model has no tools, its output is validated
  against a schema, and pages render it as escaped text with no remote resources.

## Development

```bash
uv sync
uv run pytest
uvx ruff check src tests
```

The image installs the exact versions of `uv.lock`, those the tests run with: two builds of a commit get the same
packages. Nothing is updated by a rebuild alone, security fixes included. Dependabot proposes the new versions every
week; merge them and deploy, or run `uv lock --upgrade` yourself.

On every push, GitHub Actions runs the lint, `shellcheck` on `scripts/`, the tests, then builds the Docker image
and renders the pages inside it.
Dependabot opens one grouped pull request a week for the Python packages, the actions and the base image.

## License

MIT. Panovist talks to FreshRSS over its HTTP API and contains no FreshRSS code.
