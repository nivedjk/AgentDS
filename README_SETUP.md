# AgentDS: Setup and Run Guide

AgentDS is a multi-agent AI data scientist. You upload a CSV and it runs the
dataset through eight stages:

1. Data Understanding
2. Cleaning
3. Visualization
4. Model Recommendation
5. Training & Evaluation
6. Explainability
7. Final Report (downloadable as PDF / Word)
8. What-If analysis ("what if I dropped this column?")

All metrics are computed with pandas and scikit-learn. The LLM only chooses
which tools to call and writes the explanations. It runs fully locally on
**Ollama** with the **`qwen3:8b`** model, so it needs no API key and your data
never leaves the machine.

- **Backend:** FastAPI (Python), runs on port `8000`
- **Frontend:** Next.js 16 / React 19, runs on port `3000`
- **LLM:** Ollama, runs on port `11434`

---

## 1. Prerequisites

Install these first:

| Tool | Version | Check with |
|------|---------|------------|
| Python | 3.11 or newer | `python --version` |
| Node.js (includes npm) | 20 or newer | `node --version` |
| Git | any recent | `git --version` |
| Ollama | latest | `ollama --version` |

- Python: <https://www.python.org/downloads/>. On Windows, tick **"Add
  python.exe to PATH"** in the installer.
- Node.js: <https://nodejs.org/> (LTS)
- Ollama: <https://ollama.com/download>

Disk space: the `qwen3:8b` model is about **5.2 GB**. The Python ML libraries
need roughly another 1–2 GB.

---

## 2. Get the code

```bash
git clone https://github.com/nivedjk/AgentDS.git
cd AgentDS
```

If you got the project as a zip, extract it and open a terminal in the
extracted `AgentDS` folder (the one that contains `backend/`, `frontend/` and
`run.py`).

---

## 3. Set up Ollama (the local LLM)

This is a one-time step.

```bash
ollama pull qwen3:8b
```

Make sure the Ollama server is running:

- **Windows / macOS:** the Ollama desktop app starts it automatically. Check
  for the Ollama icon in the system tray / menu bar.
- **Linux:** run `ollama serve` in a separate terminal.

To check that it's up, open <http://localhost:11434> in a browser. It should
say **"Ollama is running"**.

---

## 4. Set up the backend

Run these from the `AgentDS` folder.

**Windows (PowerShell)**

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
cd ..
```

> If PowerShell blocks `Activate.ps1` with a "running scripts is disabled"
> error, run this once and try again:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**macOS / Linux**

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
cd ..
```

The default `.env` already works with Ollama. You don't need to edit it.

---

## 5. Set up the frontend

```bash
cd frontend
npm install
cd ..
```

---

## 6. Run the project

### Option A: one command (recommended)

From the `AgentDS` folder:

```bash
python run.py
```

On macOS/Linux you can also use `./dev`, and on Windows `dev.cmd`.

This starts the backend and the frontend together and opens
**<http://localhost:3000>** in your browser. Press **Ctrl+C** to stop both.
It finds `backend/venv` automatically, so you don't need to activate the venv
first.

Useful flags: `--backend-only`, `--frontend-only`, `--no-open`.

### Option B: two terminals

**Terminal 1: backend**

```bash
cd backend
# activate the venv first (see step 4)
uvicorn app.main:app --reload
```

**Terminal 2: frontend**

```bash
cd frontend
npm run dev
```

Then open **<http://localhost:3000>**.

| What | URL |
|------|-----|
| Web app | <http://localhost:3000> |
| API docs (Swagger UI) | <http://localhost:8000/docs> |

> The first page load can take 15–20 seconds while Next.js compiles. After
> that it's fast.

---

## 7. Using the app (quick demo)

1. Open <http://localhost:3000>.
2. **Upload a CSV.** A ready-made sample is included:
   `backend/data/demo_customer_churn.csv` (500 customers; the target column is
   `churned`).
3. Open the uploaded dataset and click **Run full pipeline**. Stages 1–7 run
   in order, and each stage's page fills in as it finishes.
4. Browse the stage pages in the sidebar: Understanding, Cleaning,
   Visualization, Recommendation, Training, Explainability, Report. On the
   **Report** page you can download the report as **PDF** or **Word**.
5. Open **What-If** and type a hypothesis, for example:
   - `What if I dropped tenure_months?`: really drops the column, retrains,
     and shows the before/after score
   - `What if I tried Random Forest instead of the current best model?`:
     really retrains with that model
   - `What if I used SMOTE to handle the class imbalance?`: declined
     honestly, because resampling isn't one of the supported actions

   What-If needs the Training stage to have finished first.

**Expect it to be slow.** The model runs locally, so each LLM-driven stage
takes minutes, not seconds. For example, a single What-If hypothesis took
about 1–7 minutes on the development laptop. The pipeline progress bar shows
which stage is running.

---

## 8. Run the tests

```bash
cd backend
# activate the venv first (see step 4)
pip install -r requirements-dev.txt
pytest
```

Expected result: **366 passed, 1 skipped**. The skipped test is an optional
live check that only runs when a cloud API key is set.

---

## 9. Configuration (optional)

Everything is set in `backend/.env`, and the defaults work as they are.

| Setting | Default | Purpose |
|---------|---------|---------|
| `AGENTDS_DATA_DIR` | `./data/uploads` | Where uploaded datasets and results are saved |
| `AGENTDS_LLM_PROVIDER` | `ollama` | Which LLM backend to use |
| `OLLAMA_HOST` | `http://localhost:11434` | Address of the Ollama server |
| `OLLAMA_MODEL` | `qwen3:8b` | Model used for every LLM stage |

Frontend: `frontend/.env.local` can set `NEXT_PUBLIC_API_BASE_URL`. It
defaults to `http://localhost:8000`, so you normally don't need it.

---

## 10. Troubleshooting

| Problem | Fix |
|---------|-----|
| A stage fails with **"Ollama not reachable"** / HTTP **503** | Ollama isn't running, or the model isn't pulled. Start Ollama (step 3), run `ollama pull qwen3:8b`, and check <http://localhost:11434>. |
| **Windows + WSL:** backend runs in WSL, Ollama runs on Windows, and you get "Connection refused" | By default Ollama only listens on Windows' own `localhost`, which WSL can't reach. Run the backend on Windows (Windows venv, PowerShell) so it shares the same `localhost` as Ollama. The frontend can run in either. |
| Frontend loads but shows network / CORS errors | The backend must be running on port `8000`, and you must open the app at **`http://localhost:3000`** exactly. The backend only accepts requests from that address, so `127.0.0.1:3000` won't work. |
| `Address already in use` on port 8000 or 3000 | Another copy is still running. Close it, or find it with `netstat -ano \| findstr :8000` (Windows) or `lsof -i :8000` (macOS/Linux) and stop that process. |
| `pip install` fails building `xgboost` / `lightgbm` / `shap` | Make sure you're on Python 3.11+ (64-bit), then upgrade pip: `python -m pip install --upgrade pip`. |
| `npm` not found | Install Node.js 20+ and open a **new** terminal. |
| An LLM stage seems stuck | It's probably just slow. Local models take minutes per stage. Check that the backend terminal isn't showing an error. |

---

## Project layout

```
AgentDS/
├── run.py              One-command launcher (backend + frontend)
├── backend/            FastAPI service
│   ├── app/agents/     One agent per pipeline stage + the LLM client
│   ├── app/routers/    HTTP endpoints, one file per stage
│   ├── app/storage/    On-disk dataset + results store (no database)
│   ├── data/           Sample CSVs; uploads are saved in data/uploads/
│   └── tests/          pytest suite
└── frontend/           Next.js web app
    ├── app/            Pages: upload + one page per stage
    ├── components/     Shared UI components
    └── lib/            Typed API client
```

For the full per-module API reference, see [`backend/README.md`](backend/README.md).
