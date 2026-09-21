from __future__ import annotations

from app.agents.whatif import (
    MAX_TOOL_CALLS,
    SYSTEM_PROMPT,
    TOOL_DEFINITIONS,
    SubmitWhatIfInput,
    WhatIfResult,
)


def test_tool_definitions_cover_all_four_tools():
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert names == {
        "get_pipeline_state", "rerun_cleaning_step", "retrain", "submit_whatif_result",
    }


def test_rerun_cleaning_step_schema_requires_column_and_action():
    schema = next(t for t in TOOL_DEFINITIONS if t["name"] == "rerun_cleaning_step")["input_schema"]
    assert schema["required"] == ["column", "action"]
    assert set(schema["properties"]["action"]["enum"]) == {
        "impute", "drop_column", "remove_duplicates", "flag_outliers", "encode", "scale",
    }


def test_submit_schema_matches_pydantic_model():
    schema = next(t for t in TOOL_DEFINITIONS if t["name"] == "submit_whatif_result")["input_schema"]
    assert schema == SubmitWhatIfInput.model_json_schema()


def test_max_tool_calls_is_six():
    assert MAX_TOOL_CALLS == 6


def test_submit_whatif_input_rejects_missing_narrative():
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        SubmitWhatIfInput(
            hypothesis="x", executed=False, action_taken="not possible",
        )


# ---------------------------------------------------------------------------
# Task 2.2 - real tool execution
# ---------------------------------------------------------------------------

import pandas as pd
import pytest
from app.agents.whatif import ToolExecutionError, exec_rerun_cleaning_step, exec_retrain
from app.agents.training import RANDOM_STATE, TEST_SIZE


class _FakeState:
    def __init__(self, df, understanding, recommendation=None):
        self.df = df
        self.dataset_id = "ds-test"
        self.understanding = understanding
        self.recommendation = recommendation


def _churn_df():
    import numpy as np
    rng = np.random.RandomState(42)
    n = 120
    return pd.DataFrame({
        "age": rng.randint(20, 70, n),
        "tenure": rng.randint(1, 60, n),
        "charges": rng.uniform(20, 100, n),
        "churned": rng.randint(0, 2, n),
    })


def test_exec_rerun_cleaning_step_drop_column_real_execution():
    state = _FakeState(_churn_df(), {"problem_type": "classification", "target_candidate": "churned"})
    result = exec_rerun_cleaning_step(state, {"column": "tenure", "action": "drop_column"})
    assert "tenure" not in state.df.columns
    assert result["dropped"] is True


def test_exec_rerun_cleaning_step_unknown_action_raises_recoverable_error():
    state = _FakeState(_churn_df(), {"problem_type": "classification", "target_candidate": "churned"})
    with pytest.raises(ToolExecutionError, match="Unknown action"):
        exec_rerun_cleaning_step(state, {"column": "tenure", "action": "smote"})


def test_exec_rerun_cleaning_step_missing_column_raises_recoverable_error():
    state = _FakeState(_churn_df(), {"problem_type": "classification", "target_candidate": "churned"})
    with pytest.raises(ToolExecutionError, match="not in current dataset"):
        exec_rerun_cleaning_step(state, {"column": "does_not_exist", "action": "drop_column"})


def test_exec_retrain_named_unknown_candidate_raises_recoverable_error(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTDS_DATA_DIR", str(tmp_path / "u"))
    state = _FakeState(_churn_df(), {"problem_type": "classification", "target_candidate": "churned"})
    with pytest.raises(ToolExecutionError, match="not in the classification catalog"):
        exec_retrain(state, {"candidate_model": "not_a_real_model"})


def test_exec_retrain_real_training_produces_real_score(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTDS_DATA_DIR", str(tmp_path / "u"))
    state = _FakeState(_churn_df(), {"problem_type": "classification", "target_candidate": "churned"})
    result = exec_retrain(state, {})
    assert result["best_model"] is not None
    assert 0.0 <= result["best_score"] <= 1.0
    assert state.last_retrain is not None


# exec_get_pipeline_state: not covered by the brief's given test list, but
# it's one of this checkpoint's three real-execution tools (per the task
# heading) and consumes score_best_pipeline (flagged as an expensive,
# real CV re-fit) - covered here with a real persisted model so that
# "freshen the score" path is exercised for real, not just left untested.
from app.agents.whatif import exec_get_pipeline_state
from app.storage.dataset_store import model_dir
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class _FakeStateWithSidecars(_FakeState):
    def __init__(self, df, understanding, training, cleaning=None, recommendation=None):
        super().__init__(df, understanding, recommendation)
        self.training = training
        self.cleaning = cleaning


def test_exec_get_pipeline_state_freshens_best_score_from_persisted_model(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTDS_DATA_DIR", str(tmp_path / "u"))
    df = _churn_df()
    feature_columns = ["age", "tenure", "charges"]
    pipe = Pipeline([("pre", StandardScaler()), ("model", LogisticRegression(random_state=RANDOM_STATE))])
    pipe.fit(df[feature_columns], df["churned"])
    path = model_dir("ds-test") / "logistic_regression.joblib"
    joblib.dump(pipe, path)
    training = {
        "target": "churned",
        "feature_columns": feature_columns,
        "problem_type": "classification",
        "stratified": True,
        "primary_metric": "f1_macro",
        "best_model": "logistic_regression",
        "best_score": -1.0,  # deliberately stale; a fresh score must replace it
        "candidates": [{"name": "logistic_regression", "model_path": str(path)}],
    }
    state = _FakeStateWithSidecars(
        df, {"problem_type": "classification", "target_candidate": "churned"}, training,
    )
    result = exec_get_pipeline_state(state)
    assert result["best_model"] == "logistic_regression"
    assert result["primary_metric"] == "f1_macro"
    assert 0.0 <= result["best_score"] <= 1.0
    assert result["best_score"] != -1.0


def test_exec_get_pipeline_state_falls_back_when_no_persisted_model(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTDS_DATA_DIR", str(tmp_path / "u"))
    state = _FakeStateWithSidecars(
        _churn_df(),
        {"problem_type": "classification", "target_candidate": "churned"},
        {"best_model": "logistic_regression", "primary_metric": "f1_macro", "best_score": 0.5, "candidates": []},
    )
    result = exec_get_pipeline_state(state)
    assert result["best_score"] == 0.5
    assert result["has_cleaned_dataset"] is False
    assert result["cleaning_steps_so_far"] == []
