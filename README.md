# Coffee Assistant

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-tool_calling-412991)
![MCP](https://img.shields.io/badge/MCP-server-555555)
![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?logo=duckdb&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)
[![Tests](https://github.com/sfragkiadakhs/coffee-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/sfragkiadakhs/coffee-assistant/actions/workflows/tests.yml)

A RAG chatbot that answers coffee questions from Wikipedia articles, with measured retrieval and answer quality.
Capstone project of LLM Zoomcamp 2026 ([certificate](#certificate)).

**Results:** hybrid search finds the right chunk in 79% of test questions (Hit Rate 0.79 vs. 0.55 keyword-only) ·
98 of 100 test answers rated relevant by an LLM judge.

**Live demo:** [coffee-assist.streamlit.app](https://coffee-assist.streamlit.app/). The first load after a restart takes about 10 seconds.
Some company networks block the live app, so here it is in action: an answer from the
coffee database, a current price from web search with its link, a German question answered
in German, and an off-topic question it declines.

![Coffee Assistant answering four questions](images/demo.gif)

## Problem

Learning about coffee (origins, roasting, brewing methods, regional differences) usually
means digging through long, disconnected Wikipedia articles to find one specific answer.
Coffee Assistant is a RAG chatbot that lets you just ask ("What's the difference between
Arabica and Robusta?", "How is coffee roasted?") and get a direct, sourced answer pulled from
that same set of articles, instead of reading through them yourself.

## Quickstart

```bash
cp .env.example .env    # add your OPENAI_API_KEY and TAVILY_API_KEY
docker compose up -d --build
docker compose run --rm app uv run python -c "from coffee_assistant.db import init_db; init_db()"   # creates missing tables only, safe to run again
```

The app runs at http://localhost:8501, Grafana at http://localhost:3000. The image
bakes in the prebuilt DuckDB index and ONNX embedder model, so it needs no outbound
network calls to start.

## Data

Coffee-related Wikipedia articles (Coffee, Espresso, Coffee roasting, Arabica coffee,
coffee-producing regions, etc.), ingested and chunked via a [dlt](https://dlthub.com/)
pipeline into a local DuckDB database.

The original plan was to use [Coffee Review](https://www.coffeereview.com/) tasting
reviews as the primary source, pending permission from the site (email sent to the
lead reviewer). Permission hadn't come through by the project deadline, so Wikipedia,
always the fallback path, is what's in production. Nothing about the pipeline is
Wikipedia-specific. Adding Coffee Review later means a second `dlt` source feeding the
same DuckDB table, without rebuilding anything.

## Full setup

```bash
uv sync
```

Copy `.env.example` to `.env` and add your `OPENAI_API_KEY` and `TAVILY_API_KEY` (web
search, free tier at [tavily.com](https://tavily.com/)). The `POSTGRES_*`/`GRAFANA_*`
vars are only needed for monitoring, and the defaults work fine for local use.

### Running locally

```bash
uv run streamlit run streamlit_app.py
```

Opens the chat UI in your browser. On startup it loads the chunks from
`data/coffee.duckdb` and their precomputed vectors from `data/embeddings.npz`. If the
vectors file is missing or doesn't match the chunks, it embeds all chunks instead
(slower). Every question after that hits the cached index directly. If you're not
running Postgres/Grafana in Docker too, start just those two:
`docker compose up -d postgres grafana`.

After changing the articles, rebuild both data files:

```bash
rm data/coffee.duckdb data/embeddings.npz
uv run python -m scripts.build_embeddings
```

### From Python

```python
from coffee_assistant.rag import rag

rag("What regions produce Arabica coffee?")
```

### As an MCP server (Claude Desktop)

`mcp_server.py` offers `rag()` as one tool, `ask_coffee_assistant(question)`, over the
Model Context Protocol (stdio). Any MCP app can start it and ask coffee questions. For
Claude Desktop, add this to `claude_desktop_config.json` (Settings, Developer, Edit
Config) with your own paths, then fully quit and restart the app:

```json
{
  "mcpServers": {
    "coffee-assistant": {
      "command": "C:\\path\\to\\uv.exe",
      "args": ["--directory", "C:\\path\\to\\coffee-assistant", "run", "mcp_server.py"]
    }
  }
}
```

Then ask in a new chat: *"Ask the Coffee Assistant: how much caffeine is in an espresso
compared to a filter coffee?"*

![Claude Desktop calling ask_coffee_assistant](images/mcp-claude-desktop.png)

**What testing it showed:** Claude Desktop defers tools, so at first it sees only the
tool's name and not its docstring. A better docstring alone changed nothing. Server
`instructions` describe the server when the app connects, but for well-known facts and
current prices Claude still preferred its own knowledge and its built-in web search.
Naming the tool in the question makes the call reliable.

### Running the tests

```bash
uv run ruff check .
uv run pytest
```

Unit tests live in `tests/` and run without a database, a model download or an API key.
The tests replace the LLM with a fake, so no API call is made. GitHub Actions
(`.github/workflows/tests.yml`) runs ruff and then the tests on every push, on a fresh
Ubuntu runner, with the exact package versions from `uv.lock`.

## Ground truth

`notebooks/ground-truth-generation.ipynb` generates 5 synthetic user questions per chunk with
`gpt-4o-mini`, keyed by `chunk_id`, saved to `data/ground-truth-retrieval.csv`
(504 chunks, 2520 questions), used for the retrieval and LLM evaluation steps.

## Retrieval evaluation

`notebooks/retrieval-eval.ipynb` evaluates three retrieval strategies against the
ground-truth question set, using Hit Rate and MRR (top 10 results). Both metrics live in
`coffee_assistant/evaluation.py` with unit tests, and the notebook imports them:

| Method | Hit Rate | MRR |
|---|---|---|
| Keyword (TF-IDF) | 0.551 | 0.335 |
| Vector (ONNX MiniLM embeddings) | 0.740 | 0.460 |
| Hybrid (RRF, k=60 default) | 0.786 | 0.416 |
| **Hybrid (RRF, k=1)** | **0.786** | **0.430** |

Hybrid search merges keyword and vector rankings via Reciprocal Rank Fusion (RRF). It
wins on Hit Rate. Vector search wins on MRR, so it ranks the right chunk higher when both
find it. `rag.py` puts all 10 results into the prompt, so finding the right chunk matters
more than its position.
The RRF literature default of `k=60` is tuned for rankings in the thousands and barely
separates the candidates in a top-10 list (see the notebook for the full explanation). **Hybrid search with `k=1` is used in production**, in
`coffee_assistant/retrieval.py`'s `hybrid_search()`, called from `rag.py`'s `search()`.

Vector embeddings come from a local ONNX MiniLM model (`coffee_assistant/embedder.py`,
adapted from the LLM Zoomcamp `02-vector-search` module). It needs no API calls and no
PyTorch, which keeps the Docker image small.

**Embedder reads 256 tokens, not 128:** the model's `tokenizer.json` cuts every input at
128 tokens, but a chunk has about 430. So each embedding covered only the first ~600 of
2000 characters. I measured it, set `MAX_TOKENS = 256` (the model card's limit) in
`embedder.py` and rebuilt `embeddings.npz`. Vector search went from 0.615 to 0.740 Hit
Rate, hybrid from 0.732 to 0.786.

### Query rewriting

A real user typed "coffeine" instead of "caffeine", and search found nothing useful. So
before searching, the app now asks gpt-4o-mini to fix the question's spelling and wording
(`rag.rewrite_query()`). Only the search uses the rewritten question. The answer still uses
the user's own words.

Tested on 500 ground-truth questions, as written and with typos added (hybrid search):

| Questions | Rewriting | Hit Rate | MRR |
|---|---|---|---|
| As written | no | 0.808 | 0.456 |
| As written | yes | 0.786 | 0.432 |
| With typos | no | 0.718 | 0.386 |
| With typos | **yes** | **0.788** | **0.441** |

On clean questions rewriting lowers the Hit Rate a little (0.808 to 0.786). With typos it
raises it from 0.718 to 0.788. Real users make typos, so **rewriting is used in production**.

**Best practices:** hybrid search (combining keyword and vector search, evaluated above)
and query rewriting are both used in production.

## LLM evaluation

`notebooks/llm-eval.ipynb` compares two RAG prompts on 100 sampled ground-truth
questions, judged by gpt-4o-mini as an LLM judge (NON_RELEVANT / PARTLY_RELEVANT / RELEVANT):

| Prompt | Relevant | Partly relevant | Non relevant |
|---|---|---|---|
| **Default** | **0.97** | 0.02 | 0.01 |
| "I don't know" variant | 0.91 | 0.03 | 0.06 |

The default prompt wins over an alternative that explicitly allows the model to say
"I don't know" when context is insufficient.

### Round 2: query rewriting + safer prompt

After the "coffeine" question, the bot answered with the *fatal* dose of caffeine
(75–100 cups) instead of the safe daily amount. Two changes followed: query rewriting
(see [above](#query-rewriting)) and one extra prompt rule, *don't swap in a different
number, like a fatal dose when asked about daily intake*. Tested on the same 100 questions:

| Setup | Relevant | Partly relevant | Non relevant |
|---|---|---|---|
| Old (default prompt, no rewriting) | 0.96 | 0.02 | 0.02 |
| First try (also "say so if the context doesn't answer") | 0.87 | 0.06 | 0.07 |
| **New (rewriting + narrow rule)** | **0.98** | 0.01 | 0.01 |

The first try made the bot give up too often, so only the narrow rule was kept. The new
setup is used in production (`rag.py`), and the caffeine question now gets the right answer
(under 400 mg a day for adults).

### Round 3: borderline cases (refusals and answers from memory)

In a live demo, "Was ist die Geschichte von Publik Coffee Roasters?" was refused, and
"Kennst du Publik Coffee Roasters?" got an invented answer with a false
"(source: coffee database)". The prompt listed coffee topics but not roasters, cafés or
brands, and it had no rule for a name the database doesn't know.

`eval/borderline_cases.csv` holds 9 cases with the expected answer type (`web`, `db` or
`refuse`). `eval/run_borderline.py` asks each one 3 times, because the same question can
get a different answer type from run to run, and counts the right ones. The counting code
is in `coffee_assistant/evaluation.py`, with tests in `tests/test_evaluation.py`.

| Prompt | Right answer type |
|---|---|
| Old | 10/27 |
| **New (roasters, cafés and brands in scope, unknown names go to web search)** | **24/27** |

The off-topic cases and "What is arabica?" stayed at 3/3. Open: "What is Bulletproof
coffee?" is right only 1 of 3 times.

Run it with `uv run python -m eval.run_borderline` (27 real API calls, about $0.03).

## Architecture

**What talks to what**, grouped by where it runs:

```mermaid
flowchart TB
    User["User"]
    AIApp["AI app, e.g. Claude Desktop"]

    subgraph App["Coffee Assistant (Docker, or Streamlit Cloud for the demo)"]
        UI["Streamlit UI"]
        MCP["MCP server"]
        RAG["rag()"]
        Hybrid["Hybrid search"]
    end

    subgraph Data["Knowledge base (built once, shipped with the app)"]
        Chunks[("Chunks")]
        Vectors[("Vectors")]
    end

    subgraph APIs["External APIs"]
        OpenAI["OpenAI"]
        Tavily["Tavily"]
    end

    subgraph Monitoring["Logging and monitoring"]
        Postgres[("PostgreSQL")]
        Grafana["Grafana"]
    end

    User -->|asks| UI
    AIApp -->|calls| MCP
    UI -->|calls| RAG
    MCP -->|calls| RAG
    RAG -->|searches| Hybrid
    Hybrid -->|reads| Chunks
    Hybrid -->|reads| Vectors
    RAG -->|prompts| OpenAI
    RAG -->|searches the web| Tavily
    UI -->|logs| Postgres
    Grafana -->|queries| Postgres
```

| Component | Details |
|---|---|
| Streamlit UI | `streamlit_app.py`, chat kept in `st.session_state`, port 8501 |
| MCP server | `mcp_server.py`, one tool `ask_coffee_assistant`, stdio |
| `rag()` | `coffee_assistant/rag.py`: query rewrite, prompt, tool loop, token cost |
| Hybrid search | `retrieval.py`: keyword (minsearch, TF-IDF) and vector search (local ONNX MiniLM, no API), merged with RRF (k=1), top 10 |
| Chunks, Vectors | `data/coffee.duckdb` (Wikipedia chunks), `data/embeddings.npz` (their vectors) |
| OpenAI | gpt-4o-mini, for the rewrite and the answer |
| Tavily | web search API, 3 results with their URLs |
| PostgreSQL | `conversations` + `feedback` tables (local in Docker, Neon for the live demo) |
| Grafana | 5-panel dashboard, port 3000 |

**One question, step by step:**

```mermaid
sequenceDiagram
    participant UI as Streamlit UI
    participant RAG as rag()
    participant Search as Hybrid search
    participant LLM as OpenAI
    participant Web as Tavily

    UI->>RAG: question + last 6 chat messages
    RAG->>LLM: rewrite into a standalone search query
    LLM-->>RAG: search query
    RAG->>Search: search query
    Search-->>RAG: top 10 chunks
    RAG->>LLM: prompt with the original question, chunks and today's date
    loop only if the model asks for web search (max 5 rounds)
        LLM-->>RAG: tool call web_search(query)
        RAG->>Web: query
        Web-->>RAG: 3 results with URLs
        RAG->>LLM: tool result
    end
    LLM-->>RAG: answer with its source
    RAG-->>UI: answer, tokens, cost, response time
```

The model never calls Tavily itself. It only asks for the tool, and `rag.py` runs it and
sends the result back.

## Monitoring

Every question asked in the Streamlit app is logged to Postgres (question, answer, model,
prompt, token counts, response time and estimated cost), and each answer has 👍/👎 feedback
buttons that log to a separate `feedback` table (`coffee_assistant/db.py`). See
[Quickstart](#quickstart) to bring up Postgres + Grafana alongside the app.

Grafana (`localhost:3000`, default login `admin`/`admin`) has a 5-panel dashboard built on
top of those two tables:

![Grafana dashboard](images/dashboard.png)

- **Questions over time:** question volume, bucketed hourly.
- **Feedback breakdown:** thumbs up vs. down.
- **Average response time:** RAG pipeline latency.
- **Cost per hour ($):** estimated OpenAI spend, bucketed hourly.
- **Recent conversations:** a live table of the latest Q&A pairs with cost/latency.

The dashboard isn't provisioned automatically. `grafana/dashboard.json` is the exported
dashboard definition. Import it via Grafana's UI (Dashboards → New → Import) to reproduce it.

## Decisions and trade-offs

- **Wikipedia over Coffee Review**: the primary source was pending third-party
  permission that didn't arrive in time (see [Data](#data)). Wikipedia was the
  planned fallback from the start, so the pipeline and eval work didn't need to
  change when the deadline hit.
- **Hybrid search + gpt-4o-mini**: hybrid search (RRF) beat keyword-only and
  vector-only on Hit Rate (see [Retrieval evaluation](#retrieval-evaluation)),
  and with query rewriting gpt-4o-mini scored 0.98 RELEVANT
  (see [LLM evaluation](#llm-evaluation)). That is good enough that a larger, pricier
  model wasn't worth it.
- **Safety over a perfect score**: the extra prompt rule exists because of a real
  wrong answer (a fatal dose given as a daily amount). A broader "say so if you don't
  know" rule was tried and dropped because the bot gave up too often.
- **Build once, load at start**: the demo used to fetch 31 Wikipedia articles and
  embed 515 chunks on every cold start, always with the same result. Now the chunks
  and their vectors are built once and committed to git, so text and vectors come
  from the same snapshot. Measured on Streamlit Cloud: ~20 s → ~10 s to the first
  page (locally, the embedding step went from 4.8 s to 0.2 s). The Docker image
  copies the same snapshot, so it depends only on git and serves the data the eval
  measured.

## Troubleshooting

**Tests passed on my laptop and failed in CI**

- **Symptom:** the first CI run failed at import with `openai.OpenAIError: Missing
  credentials`. All tests passed locally.
- **Root cause:** `rag.py` created the OpenAI client at import time. My laptop has the key
  in `.env`, the CI runner has no `.env`, so importing `rag` failed before any test ran.
- **Fix:** the client is created lazily in `get_client()` on the first real call and
  reused after that. A test checks that two calls return the same client. A manual
  `llm()` call checked the real path, because the tests fake it.
- **Lesson:** a clean machine finds what my laptop hides. Green tests only prove what
  they test.

**The model called `web_search` with an argument it doesn't have**

- **Symptom:** in a real run, "What did a kilo of green arabica cost last month?"
  crashed the app with `web_search() got an unexpected keyword argument 'query2'`.
- **Root cause:** the model invented a second argument, probably to run two searches
  at once. `run_tool()` passed the model's arguments straight to the function.
- **Fix:** two layers. The tool schema is now strict (`"strict": True`,
  `"additionalProperties": False`), so the API only sends the arguments in the schema.
  If bad arguments still arrive, `run_tool()` sends the error back to the model as the
  tool result, so it can call the tool again instead of crashing the app. A test
  covers the `query2` case.
- **Lesson:** the model's output is untrusted input. Unit tests with fakes passed, and
  only the real run found it.

**MCP tool failed once in Claude Desktop, the retry worked**

- **Symptom:** on the first test in Claude Desktop, `ask_coffee_assistant` returned a
  tool error. The same question a few seconds later worked.
- **Diagnosis:** Claude Desktop writes each server's stderr to its own log
  (`mcp-server-coffee-assistant.log`). Searching it with `Select-String` found
  `ConnectionResetError: [WinError 10054] An existing connection was forcibly closed by
  the remote host`. The traceback ran from `mcp_server.py` through `run_tool()` into
  `web_search()`, where `requests.post` to Tavily failed during the HTTPS handshake.
- **Root cause:** the network drop came from Tavily, but the crash was ours.
  `run_tool()` only catches `TypeError`, so the `requests.ConnectionError` went up and
  ended the whole answer.
- **Fix:** `web_search()` catches `requests.RequestException` (network and HTTP errors)
  and returns "Web search failed: …" to the model, so it can still answer from the
  database. Other errors still crash, so real bugs stay visible. Two tests fake a
  dropped connection and an HTTP 500.
- **Lesson:** when a failure is gone, the log is the only witness. Catch the errors
  you expect from an outside service where you call it, and let the rest crash.

**"Last month" answered for 2023**

- **Symptom:** after the crash fix, the same question was answered with a price from
  September 2023.
- **Root cause:** the model has no clock. It only knows its training data (up to 2023)
  and the text in the prompt.
- **Fix:** the answer prompt now includes today's date. Checked in a real run: the
  answer now names October 2026. On the first try the app still showed the old answer, because Streamlit had not
  reloaded the changed `rag.py`. A restart of the app fixed that.
- **Lesson:** an assistant that answers time questions needs the current date in its
  prompt. After changing an imported module, restart Streamlit before testing.

**Local Postgres: `password authentication failed`**

- **Symptom:** the app answered, but saving the conversation failed. The Postgres log
  showed `password authentication failed for user "coffee_assistant_owner"`.
- **Diagnosis:** a login from inside the container returned
  `role "coffee_assistant_owner" does not exist`. With the old default user `user`
  from `.env.example`, `psql -l` listed the databases, but they held no tables.
- **Root cause:** the Postgres image creates `POSTGRES_USER` only on the first start
  with an empty data volume. The `postgres_data` volume was created in September
  with `user`, so the later change in `.env` had no effect.
- **Fix:** checked that the volume held no data, removed only that volume
  (`docker compose rm -sf postgres`, `docker volume rm coffee-assistant_postgres_data`)
  and started Postgres again. Then created the tables with `init_db()` inside the app
  container, where `POSTGRES_HOST` always points to the local Postgres. One test
  question then saved one row.
- **Lesson:** the `POSTGRES_*` variables are read once. After changing them, recreate
  the volume (or change the user with SQL if the data matters).

## Project structure

- `coffee_assistant/ingest.py`: fetches Wikipedia articles, chunks them, loads them
  into DuckDB via a dlt pipeline, and builds the keyword search index.
- `coffee_assistant/embedder.py`: local ONNX MiniLM embedder used for vector search
  (no API calls). It downloads the model into `models/` (gitignored) on first use via
  `download_embedder.py` if it isn't already there.
- `coffee_assistant/retrieval.py`: keyword, vector, and hybrid (RRF) search. This is
  the production search used by `rag.py`.
- `coffee_assistant/rag.py`: query rewriting, prompt building and the LLM call.
  `search()` delegates to `retrieval.hybrid_search()`. It also tracks response time and
  estimated cost (rewrite + answer).
- `coffee_assistant/evaluation.py`: `classify()` sorts an answer into `db`, `web` or
  `refuse` by its source line, and `score_case()` counts the right ones over several runs.
- `eval/`: borderline cases (`borderline_cases.csv`) and the script that runs them
  against the real bot (`run_borderline.py`).
- `coffee_assistant/db.py`: Postgres logging. `init_db()` creates the `conversations`/
  `feedback` tables, `save_conversation()`/`save_feedback()` write to them.
- `mcp_server.py`: MCP server (stdio) that offers `rag()` as the tool
  `ask_coffee_assistant`. Server instructions and the docstring tell the AI app when to
  use it. `tests/test_mcp_server.py` calls it in-process with a fake `rag()`.
- `streamlit_app.py`: Streamlit chat UI. The conversation stays on screen as chat
  bubbles (kept in `st.session_state` for the browser session), and the earlier turns
  go to `rag()` as history. Dollar signs in answers are escaped, so prices don't turn
  into math formulas. It shows time and cost per answer, logs the conversation,
  and shows +1/-1 feedback buttons.
- **Multi-turn:** the rewrite step gets the last 6 messages (`format_history()`), so a
  follow-up like "How long does it take?" becomes a standalone search question about
  the topic from the history. The answer prompt also gets today's date, so questions
  like "last month" are searched for the right month.
- `tests/`: pytest unit tests for the RRF fusion and vector search in `retrieval.py`,
  and for `rag()` with a fake LLM, fake search and a fake tool loop (the rewritten
  question goes to search, the original to the prompt, the prompt goes to the tool loop
  and asks the model to name its source, tokens from all calls are summed), and for the
  tool-calling loop `answer_with_tools()` with a fake model and a fake `web_search`
  (the tool runs with the model's arguments, its result goes back with the same
  `tool_call_id`, and a hallucinated tool name goes back to the model as an error
  instead of crashing the loop). Tools are looked up by name in `TOOLS`. `web_search()`
  calls the Tavily Search API and returns one line per result with its source URL. Its
  tests replace the HTTP call with a fake, so they run without a network or an API key.
  `rag()` answers through this loop: the database context comes first, the model calls
  the web only when the context can't answer or the question needs current data, and
  the prompt asks it to end each answer with its source (coffee database or the web
  link). Config in
  `pyproject.toml` under `[tool.pytest.ini_options]`.
- `Dockerfile` / `docker-compose.yml`: containerize the app (Streamlit), Postgres, and
  Grafana into one stack (see [Quickstart](#quickstart) above).
- `grafana/dashboard.json`: exported Grafana dashboard definition (see
  [Monitoring](#monitoring) above).
- `notebooks/ground-truth-generation.ipynb`: generates the ground-truth question set
  used for retrieval/LLM evaluation.
- `notebooks/retrieval-eval.ipynb`: evaluates keyword vs. vector vs. hybrid search,
  and query rewriting (results in [Retrieval evaluation](#retrieval-evaluation) above).
- `notebooks/llm-eval.ipynb`: compares RAG prompts with an LLM judge, both rounds
  (results in [LLM evaluation](#llm-evaluation) above).
- `data/`: source titles list, ground-truth CSV, and LLM-eval results, round 1
  (`rag-eval-default.csv`, `rag-eval-v2.csv`) and round 2 (`rag-eval-round2-old.csv`,
  `rag-eval-round2-first-try.csv`, `rag-eval-round2-new.csv`). Also the built knowledge
  base: `coffee.duckdb` (chunks) and `embeddings.npz` (their vectors + chunk IDs).
- `scripts/build_embeddings.py`: embeds all chunks once and saves `data/embeddings.npz`.
- `scripts/time_startup.py`: measures how long each startup step takes.
- `scripts/record_demo.py`: records `images/demo.gif` from the live app with Playwright and
  ffmpeg (`uv run --with playwright python -m scripts.record_demo`).
- `requirements.txt`: pip-format dependency list generated from `pyproject.toml`/`uv.lock`
  via `uv export --no-dev --no-hashes --no-emit-project --format requirements-txt -o requirements.txt`,
  for hosts (e.g. Streamlit Community Cloud) that don't install from `uv.lock` directly.
  Regenerate it after changing dependencies.

## Certificate

Built as the capstone project of [LLM Zoomcamp 2026](https://github.com/DataTalksClub/llm-zoomcamp) by DataTalks.Club.

<img src="images/llm-zoomcamp-certificate.png" alt="LLM Zoomcamp 2026 certificate" width="500">
