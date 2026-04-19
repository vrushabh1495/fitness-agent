# fitness-agent

A personal LangGraph-based fitness assistant backed by Cloudflare Workers AI.

Built in small stages. The current stage is printed below; everything else lives in the
project plan.

## Current stage: **Stage 7 — More tools: ingest, web search, plans**

Three new tools extend Stage 6's agent loop:

- `ingest_content(source)` — add a YouTube URL, web article, or local
  wiki file to the Vectorize index on demand.
- `web_search(query)` — Tavily-backed web search fallback for things
  your wiki doesn't cover.
- `generate_plan(goal, days_per_week, ...)` — structured workout plan
  with Pydantic validation and a single retry on invalid output.

Plus the Stage 6 tools (`log_workout`, `get_workout_history`). Graph
shape is unchanged — we just added more leaves to the `tools` node.

- Conversation history (per-thread) → `data/checkpoints.db`
- Long-term profile (global)        → `data/memory.db`
- Workout log                       → `data/workouts.db`
- Wiki embeddings                   → Cloudflare Vectorize (`fitness-wiki`)

Graph:

```
START → load_profile → retrieve → call_model ─┬─► tools ─► call_model
                                              └─► memorize → END
```

A regex-based heuristic only binds tools when the user's message
matches a tool family (workouts/history, ingest URLs/save, search/look
up, plan/program). General Q&A ("what is progressive overload?") still
routes through plain text generation with wiki-grounded retrieval.

## Setup

```bash
# 1. Create / reuse a virtualenv.
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies.
pip install -e .

# 3. Configure credentials.
touch .env
# then edit .env:
#   CF_ACCOUNT_ID=...
#   CF_API_TOKEN=...     (needs Workers AI: Read + Vectorize: Edit)
```

Get a token at <https://dash.cloudflare.com/profile/api-tokens>.

### One-time: create the Vectorize index

```bash
set -a; source .env; set +a
CLOUDFLARE_API_TOKEN="$CF_API_TOKEN" \
CLOUDFLARE_ACCOUNT_ID="$CF_ACCOUNT_ID" \
  wrangler vectorize create fitness-wiki --dimensions=768 --metric=cosine
```

Passing `CLOUDFLARE_*` explicitly ensures wrangler uses the account from
this project's `.env`, not some other token it might find in your shell.

## Add wiki content

```
data/wiki/
├── articles/       # .md or .txt — blog posts, essays, notes
├── papers/         #              — research papers, study summaries
└── transcripts/    #              — YouTube transcripts, podcast notes
```

Both `.md` and `.txt` work. Markdown files get their title from the first
`# heading`; `.txt` files fall back to the filename.

## Index the wiki

Every time you add or edit files under `data/wiki/`, run:

```bash
python -m scripts.index_wiki
```

This reads every supported file, chunks it (~350 words with 40-word
overlap), embeds each chunk via Workers AI (`@cf/baai/bge-base-en-v1.5`),
and upserts the vectors to Vectorize. Chunk ids are deterministic, so
re-running the script updates in place without duplicating.

Vectorize upserts are asynchronous — new / updated vectors are usually
queryable within 10–30 seconds.

Dry run (no network calls, just chunk counts):

```bash
python -m scripts.index_wiki --dry-run
```

## Run the agent

```bash
python -m fitness_agent.main
```

```
You: What volume should I aim for to build muscle?
Agent: For building muscle, aim for 10 to 20 hard sets per muscle group
per week [articles/hypertrophy-basics.md]. ...
  [retrieved from: articles/hypertrophy-basics.md, transcripts/...]
```

Short queries (`hi`, `thanks`) skip retrieval. If nothing in your wiki is
relevant, the model says so and answers from general knowledge.

## Memory & thread commands

Two separate memories are running:

- **Conversation memory** — per-thread history in `data/checkpoints.db`.
  Reset with `/reset` (keeps old threads) or by deleting the file.
- **Profile memory** — global facts about you in `data/memory.db`.
  Built automatically after each turn by a small extractor node; survives
  `/reset` and thread switches.

Slash commands while chatting:

```
/help              show available commands
/thread            show the current thread id
/thread <name>     switch to (or create) a named thread
/reset             start a fresh timestamped thread (old one stays in the DB)
/history [n]       show the last n (default 10) messages in this thread
/stats             sizes + fact count + warnings
/profile           show the profile (facts about you, grouped by category)
/profile clear     wipe the entire profile (asks for confirmation)
/workouts [ex]     show the last 20 workouts (optional exercise filter),
                   bypassing the LLM
/ingest <source>   ingest a URL or data/wiki file directly (bypasses LLM)
/search <query>    run a Tavily web search directly (bypasses LLM)
```

Disable profile extraction entirely by setting `PROFILE_ENABLED=0` in
`.env` (useful while debugging retrieval).

To wipe memory:

- Delete `data/checkpoints.db` → forgets conversations, keeps profile and workouts.
- Delete `data/memory.db`      → forgets profile, keeps conversations and workouts.
- Delete `data/workouts.db`    → forgets logged workouts.
- Delete all three → full reset.

## Logging workouts (Stage 6)

Talk naturally; the agent detects workout-ish language and invokes the
logger tool:

```
You: I just did 5x5 back squat at 140kg
  [tool call] log_workout(exercise='back squat', sets='5', reps='5', weight_kg='140')
  [tool result] log_workout: logged: 5x5 back squat @ 140.0kg on 2026-04-19
Agent: Logged. ...
```

Ask about past workouts:

```
You: what did I squat recently?
  [tool call] get_workout_history(exercise='squat', days='30')
  [tool result] get_workout_history: workouts in the last 30 day(s) ...
Agent: You squatted 5x5 @ 140kg on 2026-04-19.
```

Or inspect the DB directly without spending tokens:

```
You: /workouts
--- recent workouts ---
date        exercise                sets x reps  weight   notes
2026-04-19  back squat                5 x 5        140kg
```

Known limitations (to be improved in later stages):
- Exercise names are exact-matched after lowercase/whitespace normalisation.
  `"squat"` ≠ `"back squat"`; the agent's history lookups may miss rows.
- Within a 60-second window, identical log requests are deduplicated
  (prevents accidental double-writes from model retries).

## Ingest / search / plans (Stage 7)

### Ingesting new content

```
You: Add this to my wiki: https://examine.com/supplements/creatine/
  [tool call] ingest_content(source='https://examine.com/supplements/creatine/')
  [tool result] ingest_content: ingested 14 chunk(s) from 'Creatine - Examine' ...
Agent: Added. Vectorize is eventually consistent; it'll be searchable in
       about 10-30 seconds.
```

Supported sources:
- YouTube URLs (`youtube.com/watch?v=...`, `youtu.be/...`) → transcript.
- Any other `http(s)://` URL → main article text via trafilatura.
- A path under `data/wiki/` (absolute or relative) → read as UTF-8.

Re-ingesting the same source is safe: deterministic chunk IDs mean it
updates in place instead of duplicating.

### Web search (Tavily)

Tavily's free tier gives 1000 searches/month. Sign up at
<https://tavily.com> and add `TAVILY_API_KEY` to `.env`. Without a key
the `web_search` tool returns a clear error and the agent falls back to
wiki/general knowledge.

```
You: Look up the latest research on creatine loading protocols
  [tool call] web_search(query='latest research on creatine loading protocols')
  [tool result] web_search: Search results for "latest research on creatine...
Agent: Recent reviews show that a loading phase isn't required ... [1] ...
```

Direct invocation, bypassing the LLM:

```
You: /search magnesium glycinate sleep study 2024
```

### Workout plans

```
You: Design me a 4-day upper/lower split for cutting, full gym,
     intermediate, bad left knee
  [tool call] generate_plan(goal='cut', days_per_week='4', equipment='full gym', ...)
  [tool result] generate_plan: # Upper/Lower Split for Cutting ...
Agent: Here's a 4-day plan respecting your left knee ...
```

The tool uses a Pydantic schema (`WorkoutPlan`) with one retry if the
LLM's first JSON is invalid. Unrecoverable failures return a clear
error string rather than crashing the turn.

Example session showing cross-thread recall:

```
You: I'm cutting to 75kg by July, and I have a bad left knee
Agent: Got it. ...

You: /reset
started fresh thread: 'session-20260419-103000' ...

You: based on what you know about me, design a knee-friendly leg day
Agent: Given you're cutting to 75kg and have a bad left knee ...
  [retrieved from: ...]
```

## What's here so far

```
src/fitness_agent/
├── config.py             # loads fitness-agent/.env, paths, flags
├── llm.py                # Workers AI chat + embed + chat_with_tools
├── vectorize.py          # Vectorize REST client (upsert/query/delete)
├── graph.py              # load_profile → retrieve → call_model ⇄ tools → memorize
├── main.py               # CLI chat loop
├── ingestion/
│   ├── loaders.py        # walks data/wiki/, reads .md/.txt
│   ├── chunker.py        # word-based splitter with overlap
│   └── indexer.py        # shared embed+upsert helpers (Stage 7)
├── memory/
│   ├── schemas.py        # Fact / FactCategory / FactExtraction
│   ├── store.py          # SqliteStore wrapper (list/add/clear/format)
│   └── extractor.py      # LLM-based per-turn fact extractor
└── tools/
    ├── workouts.py       # log_workout / get_workout_history (Stage 6)
    ├── ingest.py         # ingest_content (Stage 7: YouTube / web / local)
    ├── web.py            # web_search (Stage 7: Tavily)
    └── plans.py          # generate_plan + WorkoutPlan schema (Stage 7)

scripts/
└── index_wiki.py         # one-shot indexer (run after editing wiki)
```

Future stages: a web UI, message-history trimming / summarisation,
better exercise-name matching for the workout log, and more sources for
ingestion (PDFs, Notion).
