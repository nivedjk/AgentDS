<p align="center">
  <img src="docs/assets/agentds-logo.svg" width="96" alt="AgentDS logo" />
</p>

<h1 align="center">AgentDS</h1>

<p align="center">
  A solo-built multi-agent AI data scientist — upload a CSV, get a full modeling report.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-backend-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=nextdotjs&logoColor=white" alt="Next.js 16" />
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black" alt="React 19" />
  <img src="https://img.shields.io/badge/license-MIT-388BFD?style=flat-square" alt="MIT License" />
  <img src="https://img.shields.io/badge/status-early%20%2F%20solo%20build-8B949E?style=flat-square" alt="Status: early / solo build" />
</p>

---

## What is this

AgentDS takes a raw CSV and walks it through the work a data scientist would do:
understand the data, clean it, chart it, pick candidate models, train and rank
them, explain the winner, and write up the whole thing as a downloadable report.

Each stage is its own agent. The split is deliberate: **every fact, table and
metric is computed in plain pandas / scikit-learn**, and the LLM is only ever
asked to *reason* (which tools to call, which models to shortlist) or to *write
prose* (narratives, section intros). Numbers are never parsed out of model text.

It runs **fully local by default** on Ollama (`qwen3:8b`) — no API key, no data
leaving the machine — or against Claude by flipping a single environment
variable.

## The pipeline

```mermaid
flowchart LR
    U[Upload CSV] --> M1[1 · Data Understanding]
    M1 --> M2[2 · Cleaning]
    M2 --> M3[3 · Visualization]
    M3 --> M4[4 · Model Recommendation]
    M4 --> M5[5 · Training & Evaluation]
    M5 --> M6[6 · Explainability]
    M6 --> M7[7 · Final Report]
    M7 --> M8[8 · What-If]
```

Module 8, the What-If agent, sits outside the linear pipeline: once a dataset
has a training report, it takes a plain-language hypothesis ("what if I
dropped tenure_months?") and either actually executes it — one cleaning
transform, or a retrain — and reports a real before/after metric, or honestly
declines when the hypothesis doesn't map to anything it can actually run.

## Modules at a glance

| # | Module | What it produces | LLM role | Endpoint(s) |
|---|--------|------------------|----------|-------------|
| 1 | **Data Understanding** | Column overview, duplicates, correlations, target / problem-type guess, plain-English narrative | Agentic tool-use loop (investigates, then `submit_report`) | `POST /datasets/{id}/analyze` · `POST /datasets/{id}/quick-stats` (LLM-free) |
| 2 | **Cleaning** | New cleaned dataset + ordered step log (impute, drop, dedupe, outliers, encode, scale), each with the agent's reason | Agentic tool-use loop of mutating actions | `POST /datasets/{id}/clean` |
| 3 | **Visualization** | Plotly-ready chart specs (histogram, box, bar, correlation heatmap, time series, target relationships) + per-chart insight | 1 narration call (selects & orders charts, writes prose) | `POST /datasets/{id}/visualize` |
| 4 | **Model Recommendation** | 3–4 models from a fixed catalog, per-model rationale, preprocessing plan, primary metric | 1 reasoning call (picks catalog names + prose only) | `POST /datasets/{id}/recommend` |
| 5 | **Training & Evaluation** | Every shortlisted model fitted, 5-fold CV + held-out scores, ranked leaderboard, persisted pipelines | Optional best-effort narration (training never depends on it) | `POST /datasets/{id}/train` |
| 6 | **Explainability** | SHAP global feature importance + per-prediction top reasons for the best model | 1 narration call | `POST /datasets/{id}/explain` |
| 7 | **Report** | One assembled `FinalReport` (10 sections) copied verbatim from every upstream sidecar | 1 narration call (exec summary + section intros + conclusion) | `POST` / `GET /datasets/{id}/report` · `GET .../report/pdf` · `GET .../report/docx` (export = no LLM) |
| 8 | **What-If** | Interprets one plain-language hypothesis; either really executes it (one cleaning transform and/or a retrain) and reports `baseline_metric`/`new_metric`/`delta`, or honestly declines with a plain reason — never a fabricated result | Agentic tool-use loop (`get_pipeline_state` → `rerun_cleaning_step`/`retrain` → terminal `submit_whatif_result`, capped at 6 successful mutating calls) | `POST` / `GET /datasets/{id}/whatif` |

LLM-gated endpoints return `503` when the configured provider isn't reachable;
`/quick-stats`, the report `GET`s, and the PDF/Word exports work fully offline.

## Design decisions

- **Plain FastAPI** with direct function calls between plain Python classes — no
  LangGraph or graph-orchestration framework.
- **Datasets live on local disk** — no database. Each module writes a JSON
  sidecar next to the dataset; the report agent assembles from those.
- **Facts come from tool results, not model text** — factual report fields are
  always taken from the actual pandas/sklearn output the agent retrieved.
- **Reproducible training** — `random_state=42` throughout, fixed CV splits,
  hyperparameters copied verbatim from the model catalog (never LLM-chosen).
  Every fitted pipeline (preprocessing + estimator) is persisted with `joblib`.
- The original dataset is never mutated — cleaning writes a fresh `dataset_id`.

Both the "no framework" and "no database" calls are deliberate scope choices for
a solo build, not oversights.

## Quickstart

You need **Python 3.11+** and **Node 20+**.

### One command — both services

From the repo root, after the one-time setup below (a backend venv with
`requirements.txt` installed, and `npm install` in `frontend/`):

```bash
python run.py          # Windows / WSL / macOS / Linux — same command
# or:  ./dev            (macOS / Linux / WSL)
#     dev.cmd           (Windows)
```

It starts the backend (`:8000`) and frontend (`:3000`), waits for the UI to come
up, prints **<http://localhost:3000>**, and opens it. `Ctrl+C` stops both.
Flags: `--backend-only`, `--frontend-only`, `--no-open`. It picks up
`backend/venv` (or `.venv`) automatically and creates `backend/.env` from the
example on first run.

### Or run the two services yourself, in separate terminals

### Backend — API on `:8000`

```bash
cd agentds/backend

python -m venv venv
source venv/bin/activate           # Windows: venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env               # edit if needed

uvicorn app.main:app --reload
```

Interactive API tester (Swagger UI): <http://localhost:8000/docs> — you can
upload a CSV to `POST /datasets/upload` straight from the browser.

### Frontend — UI on `:3000`

```bash
cd agentds/frontend

npm install
npm run dev
```

Open <http://localhost:3000>. Start the backend first — its CORS is pinned to
`http://localhost:3000`.

### LLM provider

| Provider | Setup |
|----------|-------|
| **`ollama`** (default) | `ollama pull qwen3:8b` (~5.2 GB, one-time), then `ollama serve` |
| **`anthropic`** | set `AGENTDS_LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY=<key>` in `backend/.env` |

`POST /datasets/{id}/quick-stats` needs no provider at all — a fast, fully
deterministic path for offline use or demos.

## Configuration

Set in `agentds/backend/.env` (see `.env.example`):

| Env var | Default | Purpose |
|---------|---------|---------|
| `AGENTDS_DATA_DIR` | `./data/uploads` | Where uploaded datasets are written |
| `AGENTDS_LLM_PROVIDER` | `ollama` | `ollama` or `anthropic` — one global setting for every module |
| `ANTHROPIC_API_KEY` | _(unset)_ | Only read when the provider is `anthropic` |
| `OLLAMA_HOST` | `http://localhost:11434` | Only read when the provider is `ollama` |
| `OLLAMA_MODEL` | `qwen3:8b` | Only read when the provider is `ollama` |
| `OLLAMA_KEEP_ALIVE` | `30m` | How long Ollama keeps the model loaded between calls (the server also warms it at startup) |
| `OLLAMA_NUM_CTX` | `8192` | Context window. `4096` is ~26% faster on a 6 GB GPU but can truncate long prompts |
| `AGENTDS_CLEAN_THINK` | `false` | `true` re-enables qwen3's hidden reasoning in the Cleaning loop (slower) |
| `AGENTDS_ANALYZE_THINK` | `false` | Same, for Module 1 `/analyze` |

Frontend: `agentds/frontend/.env.local` → `NEXT_PUBLIC_API_BASE_URL`
(default `http://localhost:8000`).

Full per-module details and error semantics live in
[`backend/README.md`](backend/README.md).

### Performance (local `qwen3:8b`, 6 GB laptop GPU)

qwen3 spends most of its time on hidden reasoning tokens; the pipeline turns that
off for single-shot narration and for the agentic loops (measured, same outputs).
500-row churn demo, all 7 stages end to end:

| Stage | Before | After |
|-------|-------:|------:|
| 1 Understanding | 313 s | 61 s |
| 2 Cleaning | 208 s | 38 s |
| 3 Visualization | 145 s | 18 s |
| 4-7 Recommend / Train / Explain / Report | 103 s¹ | 98 s |
| **Total** | **~24 min** | **~3.6 min** |

¹ Measured after the narrate fix; the pre-fix per-stage figures weren't recorded. The ~24 min total is from the
original end-to-end run.

Finished stages are cached as sidecars and reopen in <200 ms.

## Project structure

```
agentds/
├── backend/                  FastAPI service
│   ├── app/
│   │   ├── main.py           App entrypoint — CORS + router wiring
│   │   ├── agents/           One module per file (data_understanding, cleaning,
│   │   │                       visualization, recommendation, training,
│   │   │                       explainability, report) + the LLM client
│   │   ├── routers/          HTTP endpoints, one file per stage
│   │   ├── models/           Pydantic report schemas
│   │   └── storage/          On-disk dataset + sidecar store
│   ├── data/                 Sample CSVs + uploaded datasets (gitignored)
│   └── tests/                pytest suite, one module per stage
└── frontend/                 Next.js dashboard
    ├── app/
    │   ├── page.tsx          Upload + dataset list
    │   └── datasets/[id]/    Pipeline overview + one page per stage
    ├── components/           Shared UI (StatusBadge, stage shell)
    └── lib/                  Typed API client, pipeline definition, context
```

## Tech stack

| Area | Tools |
|------|-------|
| **Backend** | FastAPI, Uvicorn, pandas, Pydantic |
| **ML** | scikit-learn, XGBoost, LightGBM, SHAP, joblib |
| **Report export** | reportlab (PDF), python-docx (Word) |
| **LLM** | Anthropic SDK, Ollama (`qwen3:8b`) via one provider-agnostic client |
| **Frontend** | Next.js 16 (App Router), React 19, Tailwind CSS v4, Plotly (`react-plotly.js`), `react-markdown` + `remark-gfm` |
| **Tooling** | pytest, ESLint |

## Tests

```bash
cd agentds/backend
pip install -r requirements-dev.txt
pytest
```

18 test modules under `backend/tests/`, one (or more) per pipeline stage.

## Roadmap

<details>
<summary>Planned, not yet built</summary>

- Authentication.
- Database-backed persistence to replace the on-disk sidecar store.

</details>

## License

[MIT](LICENSE).

---

<p align="center">
  Deep API reference &amp; per-module error semantics →
  <a href="backend/README.md"><code>backend/README.md</code></a>
</p>
