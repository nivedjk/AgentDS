"""Per-stage run durations, shown as "ran in 38 s" badges in the UI.

Durations are measured by an HTTP middleware around the stage POST endpoints
(see ``main.py``) and stored in ``{dataset_id}.timings.json`` next to the
dataset. When a stage was run through the full-pipeline runner instead, its
duration comes from that runner's own recorded status.
"""

from __future__ import annotations

import json
import re

from fastapi import APIRouter

from app.storage.dataset_store import get_data_dir

router = APIRouter(prefix="/datasets", tags=["timings"])

# POST path segment -> pipeline stage key (same keys the frontend uses).
STAGE_BY_PATH = {
    "analyze": "understanding",
    "clean": "cleaning",
    "visualize": "visualization",
    "recommend": "recommendation",
    "train": "training",
    "explain": "explainability",
    "report": "report",
    "whatif": "whatif",
}
STAGE_POST_RE = re.compile(
    r"^/datasets/(?P<id>[^/]+)/(?P<stage>" + "|".join(STAGE_BY_PATH) + r")/?$"
)

_ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def _path(dataset_id: str):
    return get_data_dir() / f"{dataset_id}.timings.json"


def read_timings(dataset_id: str) -> dict[str, float]:
    if not _ID_RE.match(dataset_id):
        return {}
    p = _path(dataset_id)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return {k: float(v) for k, v in data.items()}
    except Exception:  # noqa: BLE001 - a corrupt timings file is just "no timings"
        return {}


def record_timing(dataset_id: str, stage_key: str, seconds: float) -> None:
    """Best-effort: never raises (timings are a UI nicety)."""
    try:
        if not _ID_RE.match(dataset_id):
            return
        data = read_timings(dataset_id)
        data[stage_key] = round(seconds, 1)
        p = _path(dataset_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


@router.get("/{dataset_id}/timings")
def get_timings(dataset_id: str) -> dict[str, float]:
    """``{stage_key: seconds}`` for the last run of each stage."""
    timings = read_timings(dataset_id)
    # Fall back to the pipeline runner's own durations for stages it ran.
    try:
        from app.routers.pipeline import _PIPELINE_STATUS

        stages = (_PIPELINE_STATUS.get(dataset_id) or {}).get("stages", {})
        for key, st in stages.items():
            dur = st.get("duration_seconds")
            if key not in timings and isinstance(dur, (int, float)):
                timings[key] = round(float(dur), 1)
    except Exception:  # noqa: BLE001
        pass
    return timings
