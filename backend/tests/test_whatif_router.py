from __future__ import annotations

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


def test_post_whatif_200_when_executed_true_and_delta_none(monkeypatch):
    # Regression test for review finding I1: a schema-valid
    # SubmitWhatIfInput with executed=True but no delta supplied (delta is
    # float | None = None, and nothing previously normalized it) made the
    # router's f"{result.delta:+g}" formatter raise TypeError -> an
    # unhandled 500 AFTER the (possibly expensive) agent run completed and
    # BEFORE save_artifact persisted anything. The router must be None-safe
    # regardless of what WhatIfAgent.run returns.
    from app.agents.whatif import WhatIfResult

    def fake_run(self, df, dataset_id, hypothesis, understanding, cleaning, training, recommendation):
        return WhatIfResult(
            dataset_id=dataset_id, problem_type="classification", target="churned",
            hypothesis=hypothesis, executed=True, action_taken="dropped tenure and retrained",
            baseline_metric=0.6, new_metric=0.65, delta=None,
            narrative="dropping tenure changed the score slightly",
        )

    monkeypatch.setattr("app.agents.whatif.WhatIfAgent.run", fake_run)
    monkeypatch.setattr("app.agents._llm_client.check_llm_available", lambda: None)

    tc = TestClient(app)
    dataset_id = _seed_trained_dataset()
    resp = tc.post(f"/datasets/{dataset_id}/whatif", json={"hypothesis": "drop tenure"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["executed"] is True
    assert body["baseline_metric"] == 0.6
    assert body["new_metric"] == 0.65

    # The run must also have actually been persisted (save_artifact ran) -
    # the original bug discarded a completed run entirely on the 500.
    get_resp = tc.get(f"/datasets/{dataset_id}/whatif")
    assert get_resp.status_code == 200


def test_post_whatif_200_when_executed_true_and_all_metrics_none(monkeypatch):
    # Companion edge case: executed=True with no metrics at all (mirror
    # case from the review) must still not crash the router's formatter.
    from app.agents.whatif import WhatIfResult

    def fake_run(self, df, dataset_id, hypothesis, understanding, cleaning, training, recommendation):
        return WhatIfResult(
            dataset_id=dataset_id, problem_type="classification", target="churned",
            hypothesis=hypothesis, executed=True, action_taken="ran but metrics unavailable",
            baseline_metric=None, new_metric=None, delta=None, narrative="",
        )

    monkeypatch.setattr("app.agents.whatif.WhatIfAgent.run", fake_run)
    monkeypatch.setattr("app.agents._llm_client.check_llm_available", lambda: None)

    tc = TestClient(app)
    dataset_id = _seed_trained_dataset()
    resp = tc.post(f"/datasets/{dataset_id}/whatif", json={"hypothesis": "drop tenure"})
    assert resp.status_code == 200


def test_post_whatif_422_when_agent_run_raises_validation_error(monkeypatch):
    """WhatIfResult.problem_type is a required Literal["classification",
    "regression"] field with no default, populated from the understanding
    sidecar rather than anything WhatIfAgent validates itself. If a training
    report's problem_type is ever something else, constructing WhatIfResult
    deep inside WhatIfAgent.run() raises a pydantic ValidationError -- this
    is the one real, documented (non-hypothetical) way .run() can fail for a
    legitimate, non-bug reason. The router must turn that into a clean 422,
    not let it surface as an unhandled 500."""
    from app.agents.whatif import WhatIfResult

    def fake_run(self, df, dataset_id, hypothesis, understanding, cleaning, training, recommendation):
        # Mirrors the real failure mode: problem_type isn't literally
        # "classification" or "regression".
        return WhatIfResult(
            dataset_id=dataset_id, problem_type="unclear", target="churned",
            hypothesis=hypothesis, executed=False, action_taken="n/a", narrative="",
        )

    monkeypatch.setattr("app.agents.whatif.WhatIfAgent.run", fake_run)
    monkeypatch.setattr("app.agents._llm_client.check_llm_available", lambda: None)

    tc = TestClient(app)
    dataset_id = _seed_trained_dataset()
    resp = tc.post(f"/datasets/{dataset_id}/whatif", json={"hypothesis": "x"})
    assert resp.status_code == 422
    assert "problem_type" in resp.json()["detail"]


def test_post_whatif_runs_on_cleaned_frame_when_one_exists(monkeypatch):
    # Spec section 3: the working frame is the cleaned dataset when one exists,
    # else the original. Module 5 trained on the cleaned frame, so handing the
    # agent the raw upload breaks baseline scoring (string categories reach a
    # numeric imputer) - this was a live 500 on the demo dataset.
    from app.agents.whatif import WhatIfResult

    raw = pd.DataFrame({"plan": ["Basic", "Pro"] * 20, "tenure": list(range(40)), "churned": [0, 1] * 20})
    dataset_id = save_dataset("d.csv", raw.to_csv(index=False).encode())
    cleaned = raw.assign(plan=(raw["plan"] == "Pro").astype(int))
    cleaned_id = save_dataset("d.cleaned.csv", cleaned.to_csv(index=False).encode())
    save_artifact(dataset_id, "cleaning", {"cleaned_dataset_id": cleaned_id, "steps": []})
    save_artifact(dataset_id, "training", {
        "best_model": "logistic_regression", "best_score": 0.6, "primary_metric": "f1_macro",
        "target": "churned", "problem_type": "classification",
        "feature_columns": ["plan", "tenure"], "stratified": True, "candidates": [],
    })

    seen = {}

    def fake_run(self, df, dataset_id, hypothesis, understanding, cleaning, training, recommendation):
        seen["plan_numeric"] = pd.api.types.is_numeric_dtype(df["plan"])
        return WhatIfResult(
            dataset_id=dataset_id, problem_type="classification", target="churned",
            hypothesis=hypothesis, executed=False, action_taken="not executable", narrative="",
        )

    monkeypatch.setattr("app.agents.whatif.WhatIfAgent.run", fake_run)
    monkeypatch.setattr("app.agents._llm_client.check_llm_available", lambda: None)

    resp = TestClient(app).post(f"/datasets/{dataset_id}/whatif", json={"hypothesis": "x"})
    assert resp.status_code == 200
    assert seen["plan_numeric"], "agent was handed the raw upload, not the cleaned frame"
