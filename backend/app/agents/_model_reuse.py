"""Shared model-reuse helper (used by Explainability Module 6, and by the
What-If agent Module 8).

No raw train/test arrays are persisted by Module 5's training run - only the
recorded split parameters (target, feature_columns, problem_type, stratified)
alongside each candidate's fitted pipeline on disk. This module re-derives
that exact split deterministically (same ``RANDOM_STATE``/``TEST_SIZE`` as
``run_training`` used) and loads the best candidate's persisted pipeline, so
callers never have to re-implement that reconstruction themselves.

No agent loop, no LLM client - this is pure/deterministic like the rest of
Module 5.
"""

from __future__ import annotations

from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from app.agents.training import (
    CV_SPLITS,
    RANDOM_STATE,
    TEST_SIZE,
    _DEFAULT_PRIMARY_METRIC,
    _evaluate_classification,
    _evaluate_regression,
)


class ModelReuseError(Exception):
    """Could not load the best persisted pipeline or reproduce its split.

    Raised for a missing training report, a null ``best_model``, a missing
    ``model_path``, a missing model file on disk, a bad ``problem_type``, a
    missing target/feature columns, or an empty reproduced test split. Never
    an ``HTTPException`` - callers map it to their own error type.
    """


def load_best_pipeline_and_split(
    training_report: dict | None, df: pd.DataFrame
) -> tuple[Any, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str, list[str], str, bool]:
    """Load the best trained pipeline and reproduce its exact train/test split.

    ``df`` is the already-resolved working dataframe (cleaned dataset if one
    exists, else the original) - callers replicate the same cleaned-vs-
    original fallback ``app/routers/train.py`` uses before calling this.

    Returns ``(pipeline, X_train, X_test, y_train, y_test, target,
    feature_columns, problem_type, stratified)``. Raises ``ModelReuseError``.
    """
    if training_report is None:
        raise ModelReuseError("no training report for this dataset; run /train first")

    best_name = training_report.get("best_model")
    if not best_name:
        raise ModelReuseError("no best_model in training report; all candidates failed")

    candidate = next(
        (c for c in training_report.get("candidates", []) if c.get("name") == best_name),
        None,
    )
    if candidate is None or not candidate.get("model_path"):
        raise ModelReuseError(
            f"no model_path recorded for best_model {best_name!r} in the training report"
        )

    try:
        pipeline = joblib.load(candidate["model_path"])
    except (FileNotFoundError, OSError) as exc:
        raise ModelReuseError(f"could not load persisted model for {best_name!r}: {exc}") from exc

    target = training_report.get("target")
    feature_columns = training_report.get("feature_columns") or []
    problem_type = training_report.get("problem_type")
    stratified = training_report.get("stratified", True)

    if problem_type not in ("classification", "regression"):
        raise ModelReuseError(
            f"training report problem_type is {problem_type!r}; cannot explain"
        )
    if not target or target not in df.columns:
        raise ModelReuseError(
            f"target {target!r} from the training report is not a column in the dataset"
        )
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ModelReuseError(
            f"feature columns from the training report are missing from the dataset: {missing}"
        )

    df = df.dropna(subset=[target])
    X, y = df[feature_columns], df[target]

    if problem_type == "classification" and stratified:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )

    if len(X_test) == 0:
        raise ModelReuseError("reproduced test split has zero rows; cannot explain")

    return (
        pipeline,
        X_train,
        X_test,
        y_train,
        y_test,
        target,
        feature_columns,
        problem_type,
        stratified,
    )


def score_best_pipeline(training_report: dict | None, df: pd.DataFrame) -> tuple[float, str]:
    """Convenience wrapper: load + reproduce split + score the best pipeline.

    Scores on the reproduced ``(X_test, y_test)`` using
    ``training_report``'s ``primary_metric`` (falling back to Module 5's
    per-problem-type default when absent). Returns ``(score, primary_metric)``.
    Raises ``ModelReuseError``.
    """
    pipeline, X_train, X_test, y_train, y_test, _target, _features, problem_type, _stratified = (
        load_best_pipeline_and_split(training_report, df)
    )
    primary_metric = training_report.get("primary_metric") or _DEFAULT_PRIMARY_METRIC[problem_type]

    if problem_type == "classification":
        _cv, test_scores = _evaluate_classification(
            pipeline, X_train, y_train, X_test, y_test, CV_SPLITS, RANDOM_STATE
        )
    else:
        _cv, test_scores = _evaluate_regression(
            pipeline, X_train, y_train, X_test, y_test, CV_SPLITS, RANDOM_STATE
        )

    return test_scores[primary_metric], primary_metric
