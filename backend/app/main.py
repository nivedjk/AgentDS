"""AgentDS backend entrypoint.

A plain FastAPI app: no graph-orchestration framework, no database. Agents will
be added later as plain Python classes called directly from routers.
"""

from dotenv import load_dotenv
import threading
import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Load agentds/backend/.env into the process environment before anything reads it.
# Without this, `uvicorn app.main:app` would not see ANTHROPIC_API_KEY / AGENTDS_DATA_DIR
# from the .env file. Existing real environment variables always win (override=False).
load_dotenv()

from app.routers import (  # noqa: E402  (must follow load_dotenv above)
    analyze,
    clean,
    datasets,
    explain,
    pipeline,
    recommend,
    report,
    status,
    timings,
    train,
    visualize,
    whatif,
)

app = FastAPI(title="AgentDS", version="0.1.0")


@app.on_event("startup")
def _warm_llm() -> None:
    # Background thread: never delays or fails server startup.
    from app.agents._llm_client import warm_up

    threading.Thread(target=warm_up, daemon=True).start()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(datasets.router)
app.include_router(pipeline.router)
app.include_router(analyze.router)
app.include_router(clean.router)
app.include_router(recommend.router)
app.include_router(visualize.router)
app.include_router(train.router)
app.include_router(explain.router)
app.include_router(report.router)
app.include_router(status.router)
app.include_router(whatif.router)
app.include_router(timings.router)


@app.middleware("http")
async def _time_stage_runs(request, call_next):
    """Record how long each stage POST took (for the UI's "ran in N s" badge)."""
    if request.method != "POST":
        return await call_next(request)
    m = timings.STAGE_POST_RE.match(request.url.path)
    if not m:
        return await call_next(request)
    start = time.perf_counter()
    response = await call_next(request)
    if response.status_code < 400:
        timings.record_timing(
            m["id"], timings.STAGE_BY_PATH[m["stage"]], time.perf_counter() - start
        )
    return response


@app.get("/")
def health_check() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}
