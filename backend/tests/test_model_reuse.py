from __future__ import annotations

import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.agents._model_reuse import (
    ModelReuseError,
    load_best_pipeline_and_split,
    score_best_pipeline,
)
from app.agents.training import RANDOM_STATE, TEST_SIZE
from app.storage.dataset_store import model_dir
import joblib


def _make_df():
    X, y = make_classification(
        n_samples=120, n_features=4, n_informative=3, n_redundant=0, random_state=42
    )
    df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    df["target"] = y
    return df


def _fit_and_persist(df, dataset_id, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTDS_DATA_DIR", str(tmp_path / "u"))
    pipe = Pipeline([("pre", StandardScaler()), ("model", LogisticRegression(random_state=42))])
    pipe.fit(df[["a", "b", "c", "d"]], df["target"])
    path = model_dir(dataset_id) / "logistic_regression.joblib"
    joblib.dump(pipe, path)
    return {
        "target": "target",
        "feature_columns": ["a", "b", "c", "d"],
        "problem_type": "classification",
        "stratified": True,
        "primary_metric": "f1_macro",
        "best_model": "logistic_regression",
        "candidates": [{"name": "logistic_regression", "model_path": str(path)}],
    }


def test_load_best_pipeline_and_split_reproduces_deterministically(tmp_path, monkeypatch):
    df = _make_df()
    report = _fit_and_persist(df, "ds-1", tmp_path, monkeypatch)

    pipe, X_train, X_test, y_train, y_test, target, features, problem_type, stratified = (
        load_best_pipeline_and_split(report, df)
    )
    pipe2, X_train2, X_test2, *_ = load_best_pipeline_and_split(report, df)

    assert target == "target"
    assert features == ["a", "b", "c", "d"]
    assert problem_type == "classification"
    assert stratified is True
    assert len(X_test) == round(len(df) * TEST_SIZE)
    # Deterministic: same split both times (same random_state)
    assert list(X_test.index) == list(X_test2.index)


def test_load_best_pipeline_and_split_no_training_report_raises():
    with pytest.raises(ModelReuseError, match="no training report"):
        load_best_pipeline_and_split(None, pd.DataFrame({"a": [1, 2], "target": [0, 1]}))


def test_load_best_pipeline_and_split_no_best_model_raises():
    with pytest.raises(ModelReuseError, match="no best_model"):
        load_best_pipeline_and_split({"best_model": None}, pd.DataFrame())


def test_score_best_pipeline_returns_real_metric(tmp_path, monkeypatch):
    df = _make_df()
    report = _fit_and_persist(df, "ds-2", tmp_path, monkeypatch)
    score, metric = score_best_pipeline(report, df)
    assert metric == "f1_macro"
    assert 0.0 <= score <= 1.0
