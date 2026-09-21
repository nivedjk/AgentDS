from __future__ import annotations

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.storage.dataset_store import save_artifact, save_dataset


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTDS_DATA_DIR", str(tmp_path / "u"))


def _seed_trained_dataset() -> str:
    df = pd.DataFrame({"age": [20, 30, 40, 50] * 10, "tenure": list(range(40)), "churned": [0, 1] * 20})
    dataset_id = save_dataset("d.csv", df.to_csv(index=False).encode())
    save_artifact(dataset_id, "understanding", {"problem_type": "classification", "target_candidate": "churned"})
    save_artifact(dataset_id, "training", {
        "best_model": "logistic_regression", "best_score": 0.6, "primary_metric": "f1_macro",
        "target": "churned", "problem_type": "classification",
        "feature_columns": ["age", "tenure"], "stratified": True, "candidates": [],
    })
    return dataset_id


def test_post_whatif_404_unknown_dataset():
    tc = TestClient(app)
    resp = tc.post("/datasets/does-not-exist/whatif", json={"hypothesis": "x"})
    assert resp.status_code == 404


def test_post_whatif_422_no_training_report():
    tc = TestClient(app)
    df = pd.DataFrame({"a": [1, 2, 3]})
    dataset_id = save_dataset("d.csv", df.to_csv(index=False).encode())
    resp = tc.post(f"/datasets/{dataset_id}/whatif", json={"hypothesis": "x"})
    assert resp.status_code == 422


def test_post_whatif_503_when_provider_unreachable(monkeypatch):
    monkeypatch.setenv("AGENTDS_LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    tc = TestClient(app)
    dataset_id = _seed_trained_dataset()
    resp = tc.post(f"/datasets/{dataset_id}/whatif", json={"hypothesis": "x"})
    assert resp.status_code == 503


def test_get_whatif_404_when_never_run():
    tc = TestClient(app)
    dataset_id = _seed_trained_dataset()
    resp = tc.get(f"/datasets/{dataset_id}/whatif")
    assert resp.status_code == 404


def test_post_then_get_whatif_roundtrips(monkeypatch):
    # Stub WhatIfAgent.run so this test doesn't call a real LLM.
    from app.agents.whatif import WhatIfResult
    import app.routers.whatif as whatif_router

    def fake_run(self, df, dataset_id, hypothesis, understanding, cleaning, training, recommendation):
        return WhatIfResult(
            dataset_id=dataset_id, problem_type="classification", target="churned",
            hypothesis=hypothesis, executed=False, action_taken="not executable",
            narrative="",
        )

    monkeypatch.setattr("app.agents.whatif.WhatIfAgent.run", fake_run)
    monkeypatch.setattr("app.agents._llm_client.check_llm_available", lambda: None)

    tc = TestClient(app)
    dataset_id = _seed_trained_dataset()
    post_resp = tc.post(f"/datasets/{dataset_id}/whatif", json={"hypothesis": "try SMOTE"})
    assert post_resp.status_code == 200
    assert post_resp.json()["executed"] is False

    get_resp = tc.get(f"/datasets/{dataset_id}/whatif")
    assert get_resp.status_code == 200
    assert get_resp.json()["hypothesis"] == "try SMOTE"


def test_post_whatif_422_when_agent_run_raises_unexpectedly(monkeypatch):
    """WhatIfResult.problem_type has no default; if WhatIfAgent.run() ever
    raises something other than the documented 404/422/503 cases (e.g. a
    ValidationError from an unexpected problem_type, or any other bug), the
    router must not let it surface as an unhandled 500 with a raw
    traceback — it should fail cleanly as a 422."""
    def fake_run(self, df, dataset_id, hypothesis, understanding, cleaning, training, recommendation):
        raise ValueError("boom")

    monkeypatch.setattr("app.agents.whatif.WhatIfAgent.run", fake_run)
    monkeypatch.setattr("app.agents._llm_client.check_llm_available", lambda: None)

    tc = TestClient(app)
    dataset_id = _seed_trained_dataset()
    resp = tc.post(f"/datasets/{dataset_id}/whatif", json={"hypothesis": "x"})
    assert resp.status_code == 422
    assert "boom" in resp.json()["detail"]
