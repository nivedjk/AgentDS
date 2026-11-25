"""Per-stage timing record/read and the middleware that feeds it."""

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.routers import timings


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTDS_DATA_DIR", str(tmp_path / "uploads"))


def test_stage_post_regex_matches_only_stage_posts():
    m = timings.STAGE_POST_RE.match("/datasets/abc-123/clean")
    assert m and m["id"] == "abc-123" and timings.STAGE_BY_PATH[m["stage"]] == "cleaning"
    assert timings.STAGE_POST_RE.match("/datasets/abc/clean/progress") is None
    assert timings.STAGE_POST_RE.match("/datasets/upload") is None
    assert timings.STAGE_POST_RE.match("/datasets/abc/quick-stats") is None


def test_record_and_read_roundtrip_and_overwrite():
    timings.record_timing("ds1", "cleaning", 38.26)
    timings.record_timing("ds1", "training", 16.0)
    timings.record_timing("ds1", "cleaning", 41.0)
    assert timings.read_timings("ds1") == {"cleaning": 41.0, "training": 16.0}


def test_read_missing_or_corrupt_is_empty(tmp_path):
    assert timings.read_timings("nope") == {}
    p = timings._path("bad")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{not json", encoding="utf-8")
    assert timings.read_timings("bad") == {}


def test_unsafe_dataset_id_is_ignored():
    timings.record_timing("../evil", "cleaning", 1.0)
    assert timings.read_timings("../evil") == {}


def _app_with_middleware():
    import app.main as main

    app = FastAPI()
    app.middleware("http")(main._time_stage_runs)
    app.include_router(timings.router)

    @app.post("/datasets/abc/report")
    def ok():
        return {"ok": True}

    @app.post("/datasets/abc/train")
    def fail():
        raise HTTPException(status_code=503, detail="llm down")

    return TestClient(app)


def test_middleware_records_successful_stage_post_only():
    c = _app_with_middleware()
    assert c.post("/datasets/abc/report").status_code == 200
    assert c.post("/datasets/abc/train").status_code == 503
    got = c.get("/datasets/abc/timings").json()
    assert set(got) == {"report"}
    assert got["report"] >= 0
