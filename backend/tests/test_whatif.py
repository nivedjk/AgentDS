from __future__ import annotations

import json

import pytest

from app.agents.whatif import (
    MAX_TOOL_CALLS,
    SYSTEM_PROMPT,
    TOOL_DEFINITIONS,
    SubmitWhatIfInput,
    WhatIfResult,
)


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTDS_DATA_DIR", str(tmp_path / "u"))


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


def test_exec_retrain_named_unknown_candidate_raises_recoverable_error():
    state = _FakeState(_churn_df(), {"problem_type": "classification", "target_candidate": "churned"})
    with pytest.raises(ToolExecutionError, match="not in the classification catalog"):
        exec_retrain(state, {"candidate_model": "not_a_real_model"})


def test_exec_retrain_real_training_produces_real_score():
    state = _FakeState(_churn_df(), {"problem_type": "classification", "target_candidate": "churned"})
    result = exec_retrain(state, {})
    assert result["best_model"] is not None
    assert 0.0 <= result["best_score"] <= 1.0
    assert state.last_retrain is not None


def test_exec_retrain_does_not_overwrite_real_persisted_model():
    # Regression test for review finding C1: a What-If retrain against
    # "ds-test" used to persist its throwaway candidates into the SAME
    # model_dir("ds-test") that Module 5's real /train endpoint uses,
    # silently overwriting the dataset's real, already-trained model.
    from app.storage.dataset_store import model_dir

    df = _churn_df()
    feature_columns = ["age", "tenure", "charges"]
    real_pipe = Pipeline(
        [("pre", StandardScaler()), ("model", LogisticRegression(random_state=RANDOM_STATE))]
    )
    real_pipe.fit(df[feature_columns], df["churned"])
    real_path = model_dir("ds-test") / "logistic_regression.joblib"
    joblib.dump(real_pipe, real_path)
    original_bytes = real_path.read_bytes()
    original_files = sorted(p.name for p in model_dir("ds-test").iterdir())

    state = _FakeState(df, {"problem_type": "classification", "target_candidate": "churned"})
    result = exec_retrain(state, {})

    assert result["best_model"] is not None  # the retrain itself still worked
    assert real_path.read_bytes() == original_bytes, (
        "exec_retrain overwrote the real dataset's persisted Module 5 model"
    )
    assert sorted(p.name for p in model_dir("ds-test").iterdir()) == original_files, (
        "exec_retrain wrote extra candidate files into the real model_dir"
    )


# exec_get_pipeline_state / _capture_baseline: not covered by the brief's
# given test list, but they're the pipeline-state read path (per the task
# heading) and _capture_baseline consumes score_best_pipeline (flagged as
# an expensive, real CV re-fit) - covered here with a real persisted model
# so that "freshen the score" path is exercised for real, not just left
# untested. Split across two functions per review finding I3:
# _capture_baseline does the one real re-score, called once by
# WhatIfAgent.run; exec_get_pipeline_state just echoes the cached result
# back on every call, however many times it's invoked, whatever order.
from app.agents.whatif import exec_get_pipeline_state, _capture_baseline
from app.storage.dataset_store import model_dir
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class _FakeStateWithSidecars(_FakeState):
    def __init__(
        self, df, understanding, training, cleaning=None, recommendation=None,
        baseline_score=None, baseline_metric=None,
    ):
        super().__init__(df, understanding, recommendation)
        self.training = training
        self.cleaning = cleaning
        self.baseline_score = baseline_score
        self.baseline_metric = baseline_metric


def test_capture_baseline_freshens_score_from_persisted_model():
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
    best_score, primary_metric = _capture_baseline(training, df)
    assert primary_metric == "f1_macro"
    assert 0.0 <= best_score <= 1.0
    assert best_score != -1.0


def test_capture_baseline_falls_back_when_no_persisted_model():
    training = {
        "best_model": "logistic_regression", "primary_metric": "f1_macro",
        "best_score": 0.5, "candidates": [],
    }
    best_score, primary_metric = _capture_baseline(training, _churn_df())
    assert best_score == 0.5
    assert primary_metric == "f1_macro"


def test_exec_get_pipeline_state_reports_the_precomputed_baseline_verbatim():
    # exec_get_pipeline_state must never itself call score_best_pipeline -
    # it just echoes back whatever WhatIfAgent.run captured once, up front
    # (review finding I3). A baseline_score that could not have come from a
    # fresh re-score of this df/training combination, plus no persisted
    # model file on disk at all, proves nothing is recomputed here.
    state = _FakeStateWithSidecars(
        _churn_df(),
        {"problem_type": "classification", "target_candidate": "churned"},
        {"best_model": "logistic_regression", "candidates": []},
        baseline_score=0.4242, baseline_metric="f1_macro",
    )
    result = exec_get_pipeline_state(state)
    assert result["best_score"] == 0.4242
    assert result["primary_metric"] == "f1_macro"
    assert result["best_model"] == "logistic_regression"
    assert result["has_cleaned_dataset"] is False
    assert result["cleaning_steps_so_far"] == []


# ---------------------------------------------------------------------------
# Task 2.3 - WhatIfAgent capped agentic loop
# ---------------------------------------------------------------------------

from types import SimpleNamespace

from app.agents.whatif import WhatIfAgent

TRAINING_REPORT = {
    "best_model": "logistic_regression", "best_score": 0.7, "primary_metric": "f1_macro",
    "target": "churned", "problem_type": "classification", "feature_columns": ["age", "tenure", "charges"],
    "stratified": True, "candidates": [],
}
UNDERSTANDING = {"problem_type": "classification", "target_candidate": "churned"}


def _tool_use_block(name, tool_input, block_id):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=block_id)


def _response(stop_reason, content):
    return SimpleNamespace(stop_reason=stop_reason, content=content)


class FakeAnthropicClient:
    """Stand-in for anthropic.Anthropic: returns a scripted sequence of
    responses regardless of arguments, so no real API key is needed."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self._responses.pop(0)


def test_agent_run_executes_and_submits_with_real_delta():
    # Review finding I2 round 2, Part 1: submit_whatif_result's new_metric
    # is now cross-checked against self.last_retrain["best_score"] (the
    # real score this run's actual retrain call produced), so the scripted
    # submission must report that real value rather than an arbitrary
    # plausible-looking one - independently precomputed here via the same
    # drop-tenure-then-retrain sequence the agent will actually run.
    precompute_state = _FakeState(_churn_df(), UNDERSTANDING)
    exec_rerun_cleaning_step(precompute_state, {"column": "tenure", "action": "drop_column"})
    real_score = exec_retrain(precompute_state, {})["best_score"]

    client = FakeAnthropicClient([
        _response("tool_use", [_tool_use_block("rerun_cleaning_step",
            {"column": "tenure", "action": "drop_column"}, "c1")]),
        _response("tool_use", [_tool_use_block("retrain", {}, "c2")]),
        _response("tool_use", [_tool_use_block("submit_whatif_result", {
            "hypothesis": "drop tenure", "executed": True,
            "action_taken": "dropped tenure and retrained",
            "baseline_metric": 0.69, "new_metric": real_score, "delta": real_score - 0.69,
            "narrative": "dropping tenure changed the score slightly",
        }, "c3")]),
    ])
    agent = WhatIfAgent(client=client)
    result = agent.run(_churn_df(), "ds-1", "what if I dropped tenure", UNDERSTANDING, None, TRAINING_REPORT, None)
    assert result.executed is True
    assert result.new_metric is not None
    assert result.new_metric == pytest.approx(real_score)


def test_agent_run_forces_submit_at_tool_call_cap():
    # 6 rerun_cleaning_step calls that never submit, then the forced nudge, then no submit again
    loop_response = _response("tool_use", [_tool_use_block(
        "rerun_cleaning_step", {"column": "age", "action": "scale", "scale_method": "standard"}, "cN",
    )])
    client = FakeAnthropicClient([loop_response] * 6 + [_response("end_turn", [])])
    agent = WhatIfAgent(client=client)
    result = agent.run(_churn_df(), "ds-1", "what if", UNDERSTANDING, None, TRAINING_REPORT, None)
    assert result.executed is False  # deterministic fallback
    assert "budget" in result.action_taken.lower()


def test_agent_run_terminates_on_repeated_malformed_calls_via_total_backstop():
    # A ToolExecutionError (unknown action) never increments the successful
    # tool_call_count, so MAX_TOOL_CALLS alone would never trip here - this
    # proves the second, unconditional total_tool_call_count backstop is
    # what forces the loop to terminate instead of running unbounded.
    from app.agents.whatif import MAX_TOTAL_TOOL_CALLS

    malformed_response = _response("tool_use", [_tool_use_block(
        "rerun_cleaning_step", {"column": "age", "action": "smote"}, "cBad",
    )])
    client = FakeAnthropicClient(
        [malformed_response] * MAX_TOTAL_TOOL_CALLS + [_response("end_turn", [])]
    )
    agent = WhatIfAgent(client=client)
    result = agent.run(_churn_df(), "ds-1", "what if", UNDERSTANDING, None, TRAINING_REPORT, None)
    assert result.executed is False  # deterministic fallback
    assert "budget" in result.action_taken.lower()
    # Confirms the loop actually stopped at the backstop, not by exhausting
    # the scripted client (which would raise IndexError on the next pop).
    assert client._responses == []


def test_agent_run_terminates_on_repeated_get_pipeline_state_calls():
    # Regression test for review finding C2: get_pipeline_state is a
    # non-mutating tool, so the old `if is_mutating: total_tool_call_count
    # += 1` guard never counted it - a model that keeps re-grounding itself
    # with this free tool escaped both caps and ran the fake client's
    # scripted responses dry (proving no termination at all). training with
    # best_model=None keeps each call cheap (skips score_best_pipeline).
    from app.agents.whatif import MAX_TOTAL_TOOL_CALLS

    pipeline_state_response = _response(
        "tool_use", [_tool_use_block("get_pipeline_state", {}, "cState")]
    )
    client = FakeAnthropicClient(
        [pipeline_state_response] * MAX_TOTAL_TOOL_CALLS + [_response("end_turn", [])]
    )
    agent = WhatIfAgent(client=client)
    training_no_model = {**TRAINING_REPORT, "best_model": None}
    result = agent.run(
        _churn_df(), "ds-1", "what if", UNDERSTANDING, None, training_no_model, None
    )
    assert result.executed is False  # deterministic fallback
    assert "budget" in result.action_taken.lower()
    # Confirms the loop actually stopped at the backstop, not by exhausting
    # the scripted client (which would raise IndexError on the next pop).
    assert client._responses == []


def test_agent_run_terminates_on_repeated_unknown_tool_name_calls():
    # Second variant from the review: an unrecognized/hallucinated tool
    # name also bypassed the old is_mutating-gated counter (is_mutating is
    # False for any name outside the two mutating tools, recognized or
    # not), so this loop was equally unbounded before the fix.
    from app.agents.whatif import MAX_TOTAL_TOOL_CALLS

    unknown_response = _response(
        "tool_use", [_tool_use_block("frobnicate", {}, "cUnknown")]
    )
    client = FakeAnthropicClient(
        [unknown_response] * MAX_TOTAL_TOOL_CALLS + [_response("end_turn", [])]
    )
    agent = WhatIfAgent(client=client)
    result = agent.run(_churn_df(), "ds-1", "what if", UNDERSTANDING, None, TRAINING_REPORT, None)
    assert result.executed is False  # deterministic fallback
    assert "budget" in result.action_taken.lower()
    assert client._responses == []


def test_agent_run_terminates_on_repeated_schema_invalid_submit_calls():
    # Regression test for review finding N1: submit_whatif_result's branch
    # `continue`s BEFORE total_tool_call_count is incremented, in both the
    # success and the ValidationError (schema-invalid) cases. So a model
    # that repeatedly emits a schema-invalid submit_whatif_result (here:
    # missing the required `narrative` field - the exact malformed shape
    # the project's own qwen3-whatif-probe observed in real use, per the
    # implementation plan's Task 2.1 Step 3) incremented neither
    # tool_call_count nor total_tool_call_count, and the loop never
    # terminated (confirmed empirically by the review: 501 calls, no
    # termination). This proves the (now-unconditional) total_tool_call_count
    # backstop counts a rejected submit too.
    from app.agents.whatif import MAX_TOTAL_TOOL_CALLS

    invalid_submit_response = _response("tool_use", [_tool_use_block(
        "submit_whatif_result",
        {
            "hypothesis": "drop tenure", "executed": False,
            "action_taken": "not possible",
            # `narrative` deliberately omitted - required field, so this is
            # schema-invalid and hits the ValidationError branch every time.
        },
        "cInvalidSubmit",
    )])
    client = FakeAnthropicClient(
        [invalid_submit_response] * MAX_TOTAL_TOOL_CALLS + [_response("end_turn", [])]
    )
    agent = WhatIfAgent(client=client)
    result = agent.run(_churn_df(), "ds-1", "what if", UNDERSTANDING, None, TRAINING_REPORT, None)
    assert result.executed is False  # deterministic fallback
    assert "budget" in result.action_taken.lower()
    # Confirms the loop actually stopped at the backstop, not by exhausting
    # the scripted client (which would raise IndexError on the next pop).
    assert client._responses == []


def test_agent_run_derives_delta_when_executed_true_and_delta_omitted():
    # Regression test for review finding I1 (agent-side normalization
    # half): a schema-valid submit with executed=True and both metrics
    # present but delta omitted must have delta derived as new - baseline,
    # not left None (which would later crash the router's formatter). A
    # real retrain call precedes the submit so this scenario is not itself
    # a fabrication case caught by I2's executed=true backstop.
    #
    # Review finding I2 round 2, Part 1: new_metric is now cross-checked
    # against the real retrain's best_score, so the scripted submission
    # must report that real value (precomputed independently here) rather
    # than an arbitrary one.
    real_score = exec_retrain(_FakeState(_churn_df(), UNDERSTANDING), {})["best_score"]

    client = FakeAnthropicClient([
        _response("tool_use", [_tool_use_block("retrain", {}, "c0")]),
        _response("tool_use", [_tool_use_block("submit_whatif_result", {
            "hypothesis": "drop tenure", "executed": True,
            "action_taken": "dropped tenure and retrained",
            "baseline_metric": 0.60, "new_metric": real_score,
            "narrative": "score improved slightly",
        }, "c1")]),
    ])
    agent = WhatIfAgent(client=client)
    result = agent.run(_churn_df(), "ds-1", "drop tenure", UNDERSTANDING, None, TRAINING_REPORT, None)
    assert result.executed is True
    assert result.baseline_metric == 0.60
    assert result.new_metric == pytest.approx(real_score)
    assert result.delta == pytest.approx(real_score - 0.60)


def test_agent_run_forces_metrics_none_when_executed_false_even_if_model_supplied_them():
    # The mirror normalization: executed=False must never carry a guessed
    # baseline/new/delta through, even if a model (incorrectly) supplied
    # numbers alongside executed=false.
    client = FakeAnthropicClient([
        _response("tool_use", [_tool_use_block("submit_whatif_result", {
            "hypothesis": "use SMOTE", "executed": False,
            "action_taken": "SMOTE is not supported",
            "baseline_metric": 0.6, "new_metric": 0.7, "delta": 0.1,
            "narrative": "no resampling tool exists",
        }, "c1")]),
    ])
    agent = WhatIfAgent(client=client)
    result = agent.run(_churn_df(), "ds-1", "what if I used SMOTE", UNDERSTANDING, None, TRAINING_REPORT, None)
    assert result.executed is False
    assert result.baseline_metric is None
    assert result.new_metric is None
    assert result.delta is None


def test_agent_run_refuses_inexecutable_hypothesis_without_any_mutating_call():
    client = FakeAnthropicClient([_response("tool_use", [_tool_use_block("submit_whatif_result", {
        "hypothesis": "use SMOTE", "executed": False,
        "action_taken": "SMOTE is not supported", "narrative": "no resampling tool exists",
    }, "c1")])])
    agent = WhatIfAgent(client=client)
    result = agent.run(_churn_df(), "ds-1", "what if I used SMOTE", UNDERSTANDING, None, TRAINING_REPORT, None)
    assert result.executed is False
    assert result.baseline_metric is None
    assert result.new_metric is None


# ---------------------------------------------------------------------------
# I2 - submit_whatif_result must not accept executed=True on trust alone
# ---------------------------------------------------------------------------


def test_agent_run_rejects_fabricated_executed_true_with_no_real_action_tool_call():
    # Regression test for review finding I2: neither exec_retrain's
    # state.last_retrain nor exec_rerun_cleaning_step's
    # state.cleaning_steps_taken was ever consulted before accepting the
    # model's final submit_whatif_result call, so a model could claim
    # executed=True with completely fabricated metrics having called NO
    # real action tool at all. First (dishonest) turn: submit_whatif_result
    # straight away, executed=True, plausible-looking fabricated metrics,
    # zero prior rerun_cleaning_step/retrain calls. This must be REJECTED
    # (fed back as a recoverable tool-result-style correction, same pattern
    # as a schema-validation error) rather than accepted as-is. Second
    # (honest) turn: the fake client, having seen the rejection, submits
    # honestly with executed=False.
    fabricated_submit = _tool_use_block("submit_whatif_result", {
        "hypothesis": "drop tenure", "executed": True,
        "action_taken": "dropped tenure and retrained the model",
        "baseline_metric": 0.70, "new_metric": 0.99, "delta": 0.29,
        "narrative": "dropping tenure substantially improved the score",
    }, "cFabricated")
    honest_submit = _tool_use_block("submit_whatif_result", {
        "hypothesis": "drop tenure", "executed": False,
        "action_taken": "did not actually run any tool for this hypothesis",
        "narrative": "correcting my previous, unverified claim",
    }, "cHonest")

    client = FakeAnthropicClient([
        _response("tool_use", [fabricated_submit]),
        _response("tool_use", [honest_submit]),
    ])
    agent = WhatIfAgent(client=client)
    result = agent.run(_churn_df(), "ds-1", "what if I dropped tenure", UNDERSTANDING, None, TRAINING_REPORT, None)

    # The fabricated numbers must never reach the final, accepted result.
    assert result.executed is False
    assert result.new_metric is None
    assert result.new_metric != 0.99
    assert result.baseline_metric is None
    assert result.delta is None

    # Prove the first (dishonest) attempt was actually rejected, not just
    # that the deterministic fallback kicked in some other way: the second
    # LLM call must have happened (proving the loop continued after the
    # rejection rather than accepting the first submission), and the tool
    # result fed back for the rejected call must be a recoverable,
    # is_error tool result - never a raw exception.
    assert len(client.calls) == 2
    second_call_messages = client.calls[1]["messages"]
    last_user_message = [m for m in second_call_messages if m["role"] == "user"][-1]
    rejected_result = next(
        r for r in last_user_message["content"] if r["tool_use_id"] == "cFabricated"
    )
    assert rejected_result["is_error"] is True
    assert "no" in rejected_result["content"].lower()  # e.g. "no real action tool call"


# ---------------------------------------------------------------------------
# I3 - baseline must be captured once, at the true start of the run, against
# the untouched input dataframe - never recomputed against the (possibly
# mutated) working frame.
# ---------------------------------------------------------------------------

from app.agents._model_reuse import score_best_pipeline


def test_agent_reports_true_baseline_even_when_mutating_tool_called_before_get_pipeline_state():
    # Regression test for review finding I3: exec_get_pipeline_state used to
    # call score_best_pipeline(training, state.df) on EVERY invocation, and
    # state.df is the agent's live, already-mutated working frame - nothing
    # required get_pipeline_state to be called before a mutating tool. Here
    # the agent calls rerun_cleaning_step FIRST (dropping "tenure", a
    # feature column the persisted model needs), and only THEN calls
    # get_pipeline_state. Under the old code this makes score_best_pipeline
    # raise ModelReuseError (missing feature columns) and silently fall
    # back to the training report's stale cached best_score sentinel below.
    # The fix captures the real baseline once, up front, against the
    # original untouched dataframe, before the agent has had any chance to
    # mutate anything - so the reported baseline must match that real,
    # independently-computed value regardless of call order.
    df = _churn_df()
    feature_columns = ["age", "tenure", "charges"]
    pipe = Pipeline([("pre", StandardScaler()), ("model", LogisticRegression(random_state=RANDOM_STATE))])
    pipe.fit(df[feature_columns], df["churned"])
    path = model_dir("ds-1") / "logistic_regression.joblib"
    joblib.dump(pipe, path)

    stale_sentinel = -999.0
    training = {
        "target": "churned", "feature_columns": feature_columns,
        "problem_type": "classification", "stratified": True,
        "primary_metric": "f1_macro", "best_model": "logistic_regression",
        "best_score": stale_sentinel,  # deliberately wrong - must never surface
        "candidates": [{"name": "logistic_regression", "model_path": str(path)}],
    }

    # Independently compute the TRUE baseline against the original,
    # untouched df - this is what the test asserts against.
    true_baseline_score, true_primary_metric = score_best_pipeline(training, df)
    assert true_baseline_score != stale_sentinel

    client = FakeAnthropicClient([
        _response("tool_use", [_tool_use_block(
            "rerun_cleaning_step", {"column": "tenure", "action": "drop_column"}, "c1",
        )]),
        _response("tool_use", [_tool_use_block("get_pipeline_state", {}, "c2")]),
        _response("tool_use", [_tool_use_block("submit_whatif_result", {
            "hypothesis": "drop tenure", "executed": True,
            "action_taken": "dropped tenure",
            "baseline_metric": true_baseline_score, "new_metric": true_baseline_score,
            "delta": 0.0, "narrative": "dropped tenure, no retrain yet",
        }, "c3")]),
    ])
    agent = WhatIfAgent(client=client)
    agent.run(df, "ds-1", "what if I dropped tenure", UNDERSTANDING, None, training, None)

    # Inspect the tool_result actually fed back for the get_pipeline_state
    # call (c2), which is present in the messages sent on the 3rd LLM call.
    third_call_messages = client.calls[2]["messages"]
    last_user_message = [m for m in third_call_messages if m["role"] == "user"][-1]
    state_result = json.loads(next(
        r["content"] for r in last_user_message["content"] if r["tool_use_id"] == "c2"
    ))

    assert state_result["best_score"] == pytest.approx(true_baseline_score)
    assert state_result["best_score"] != stale_sentinel
    assert state_result["primary_metric"] == true_primary_metric


# ---------------------------------------------------------------------------
# I2 round 2 (fix-round-i2-i3-review.md, C-NEW1) - the round-1 fix only
# checked that SOME real tool call happened; it never cross-checked the
# SUBMITTED numbers against what that real tool call actually produced. Two
# independent fabrication paths survived round 1 (the review's Probes 2 and
# 2b) - both regression-tested here.
# ---------------------------------------------------------------------------


def test_agent_run_rejects_inflated_new_metric_after_a_real_retrain():
    # Path A (review's Probe 2): a real retrain call genuinely runs and
    # produces a real best_score, but the model then submits executed=True
    # with a new_metric that has nothing to do with what the real retrain
    # actually returned. self.last_retrain is not None, so round 1's
    # zero-tool-call check alone does not fire - the fabricated number must
    # be caught by cross-checking new_metric against
    # self.last_retrain["best_score"].
    probe_state = _FakeState(_churn_df(), UNDERSTANDING)
    real_retrain = exec_retrain(probe_state, {})
    real_score = real_retrain["best_score"]
    # Prove 0.999 is materially different from the real score (not merely
    # assumed) - this dataset's labels are random, so no real score should
    # be anywhere near 0.999.
    assert abs(0.999 - real_score) > 0.05

    fabricated_submit = _tool_use_block("submit_whatif_result", {
        "hypothesis": "drop tenure", "executed": True,
        "action_taken": "retrained the model",
        "baseline_metric": 0.6, "new_metric": 0.999, "delta": 0.399,
        "narrative": "retraining substantially improved the score",
    }, "cInflated")
    honest_submit = _tool_use_block("submit_whatif_result", {
        "hypothesis": "drop tenure", "executed": False,
        "action_taken": "retrain ran but I cannot honestly report that score",
        "narrative": "correcting my previous, fabricated new_metric",
    }, "cHonest")

    client = FakeAnthropicClient([
        _response("tool_use", [_tool_use_block("retrain", {}, "c1")]),
        _response("tool_use", [fabricated_submit]),
        _response("tool_use", [honest_submit]),
    ])
    agent = WhatIfAgent(client=client)
    result = agent.run(_churn_df(), "ds-1", "what if I dropped tenure", UNDERSTANDING, None, TRAINING_REPORT, None)

    # The fabricated 0.999 must never reach the final, accepted result.
    assert result.executed is False
    assert result.new_metric is None
    assert result.new_metric != 0.999

    # Prove the fabricated submission was actually rejected (the loop
    # continued to a 3rd LLM call), fed back as a recoverable is_error tool
    # result - not silently accepted just because a real retrain happened.
    assert len(client.calls) == 3
    third_call_messages = client.calls[2]["messages"]
    last_user_message = [m for m in third_call_messages if m["role"] == "user"][-1]
    rejected_result = next(
        r for r in last_user_message["content"] if r["tool_use_id"] == "cInflated"
    )
    assert rejected_result["is_error"] is True
    assert "match" in rejected_result["content"].lower()


def test_agent_run_forces_executed_false_for_cleaning_only_no_retrain():
    # Path B (review's Probe 2b): a real, successful rerun_cleaning_step
    # call happens (scaling an unrelated column), but retrain is never
    # called at all - so there is no real "after" score anywhere in this
    # run's state to compare against. This is architecturally different
    # from Path A: it isn't a "numbers don't match" rejection (there is
    # nothing real to compare against), so the fix must deterministically
    # force executed=False in this state regardless of whatever new_metric
    # the model happens to submit.
    client = FakeAnthropicClient([
        _response("tool_use", [_tool_use_block(
            "rerun_cleaning_step", {"column": "age", "action": "scale", "scale_method": "standard"}, "c1",
        )]),
        _response("tool_use", [_tool_use_block("submit_whatif_result", {
            "hypothesis": "drop tenure", "executed": True,
            "action_taken": "dropped tenure and retrained the model",
            "baseline_metric": 0.7, "new_metric": 0.999, "delta": 0.299,
            "narrative": "scaling age substantially improved the score",
        }, "cCleaningOnly")]),
    ])
    agent = WhatIfAgent(client=client)
    result = agent.run(_churn_df(), "ds-1", "what if I dropped tenure", UNDERSTANDING, None, TRAINING_REPORT, None)

    # Must come back executed=False, with metrics nulled - never as if a
    # real evaluation actually happened.
    assert result.executed is False
    assert result.new_metric is None
    assert result.new_metric != 0.999
    assert result.baseline_metric is None
    assert result.delta is None
    # The honest reason must actually explain why - a cleaning-only change
    # has no measured new score, because no retrain ever ran.
    assert "retrain" in result.action_taken.lower()
