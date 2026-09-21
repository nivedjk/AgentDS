# Module 8 (What-If Agent) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan checkpoint-by-checkpoint. Each checkpoint is dispatched as one implementer subagent, then reviewed by one reviewer subagent, per the user's explicit instruction — not task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the What-If agent — a natural-language hypothesis is interpreted by an agentic tool-use loop, mapped to a real pipeline action (a Module 2 cleaning transform or a Module 5 retrain), executed for real, and reported as a genuine before/after metric diff or an honest refusal.

**Architecture:** One new agent module (`whatif.py`) following the exact structure of Modules 1/2 (deterministic tool functions + an agent class driving a capped tool-use loop + a terminal Pydantic-validated submit tool), one new router (2 endpoints), zero frontend visual-system changes (reuses Direction A tokens), and one extraction (`_model_reuse.py`) shared with Explainability.

**Tech Stack:** FastAPI, Pydantic v2, pandas, scikit-learn (via the existing `run_training`), the existing provider-agnostic `_llm_client`/`narrate`, Next.js/TypeScript on the frontend. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-09-17-whatif-agent-design.md` (v2) — this plan implements every numbered section of it; each checkpoint below cites the section(s) it covers. Executors should read the spec section(s) named in their checkpoint before starting.

**Pre-implementation gate already passed:** `qwen3-whatif-probe/` (spec §12) ran all 15 hypotheses against real `qwen3:8b` — 15/15 valid submissions, 15/15 correct actions, zero critical flags. Results in `qwen3-whatif-probe/results/*.json`.

## Global Constraints

- `random_state=42` / `TEST_SIZE` — reuse `app.agents.training.RANDOM_STATE` / `TEST_SIZE`, never hardcode a second copy.
- Every module-level agentic loop in this codebase takes an optional `client: Any | None = None` constructor arg, defaulting to `app.agents._llm_client.get_client()` — match this exactly, never construct a provider client directly.
- Tests inject a `FakeAnthropicClient` (see `tests/test_data_understanding.py`, `tests/test_explainability.py`, `tests/test_training.py` for the exact established pattern) — never call a real LLM in a test.
- Every test file that touches `AGENTDS_DATA_DIR` uses an `autouse=True` fixture redirecting it to `tmp_path` (see `tests/test_explainability.py`'s `_data_dir` fixture) — never touch real `data/uploads/`.
- `POST /datasets/{id}/whatif` is **provider-gated** (503 via `check_llm_available()`), matching Modules 1/2/3/4/6/7 — **not** Module 5's never-gated pattern (spec §4).
- No behavior change to any existing endpoint's *default* behavior — `run_training`'s new `narrate_result` parameter must default to `True` and every existing caller (the `/train` router, `pipeline.py`'s orchestrator) keeps narrating exactly as before.

---

## File Structure

```
backend/app/agents/_model_reuse.py         new — shared "load best pipeline + reproduce split" helper
backend/app/agents/explainability.py       modify — use the shared helper instead of its own inline copy
backend/app/agents/training.py             modify — add narrate_result param
backend/app/agents/whatif.py               new — the agent: tools, loop, schemas
backend/app/routers/whatif.py              new — POST/GET endpoints
backend/app/main.py                        modify — include_router(whatif.router)
backend/tests/test_model_reuse.py          new
backend/tests/test_training.py             modify — narrate_result coverage
backend/tests/test_explainability.py       modify only if the refactor changes any existing assertion (it shouldn't)
backend/tests/test_whatif.py               new
backend/tests/test_report.py               modify — real (non-stub-path) whatif section coverage
frontend/lib/api.ts                        modify — types + runWhatIf/getWhatIf
frontend/app/datasets/[id]/whatif/page.tsx new
frontend/app/datasets/[id]/layout.tsx      modify — nav entry (spec §11's open question, resolved below)
```

---

## Checkpoint 1 — Shared model-reuse helper + Training's narrate_result (spec §7, §8)

**Why first:** everything else depends on `_model_reuse.py` existing, and this checkpoint touches two *existing, currently-passing* modules — get it reviewed and green before building new surface on top of it.

**Files:**
- Create: `backend/app/agents/_model_reuse.py`
- Modify: `backend/app/agents/explainability.py` (its inline split-reconstruction block, currently ~lines 198-260 inside `run_explainability`)
- Modify: `backend/app/agents/training.py` (`run_training`'s signature and its narration gate, currently `if client is not None:` at the point where it calls `narrate(...)`)
- Test: `backend/tests/test_model_reuse.py` (new)
- Test: `backend/tests/test_training.py` (add `narrate_result` coverage)
- Test: `backend/tests/test_explainability.py` (run unchanged — this refactor must not change its behavior; if any assertion needs to move because of the extraction, move it, don't weaken it)

**Interfaces:**
- Produces (for later checkpoints and for `explainability.py`):
  ```python
  # app/agents/_model_reuse.py
  class ModelReuseError(Exception):
      """Could not load the best pipeline or reproduce its split. Message text
      matches what explainability.py's inline version used to raise verbatim,
      so ExplainabilityError's existing messages/tests are unaffected."""

  def load_best_pipeline_and_split(
      training_report: dict, df: pd.DataFrame
  ) -> tuple[Any, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str, list[str], str, bool]:
      """Returns (pipeline, X_train, X_test, y_train, y_test, target,
      feature_columns, problem_type, stratified). Raises ModelReuseError."""

  def score_best_pipeline(training_report: dict, df: pd.DataFrame) -> tuple[float, str]:
      """Convenience wrapper: load + reproduce split + score the pipeline on
      X_test/y_test using training_report's primary_metric. Returns
      (score, primary_metric). Raises ModelReuseError. Used by whatif.py's
      get_pipeline_state (Checkpoint 2) for a freshly-computed baseline."""
  ```

### Task 1.1: Extract `_model_reuse.py`

- [ ] **Step 1: Write the failing test**

  `backend/tests/test_model_reuse.py`:
  ```python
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
  ```

- [ ] **Step 2: Run test to verify it fails**

  Run: `venv/Scripts/python.exe -m pytest tests/test_model_reuse.py -v`
  Expected: FAIL with `ModuleNotFoundError: No module named 'app.agents._model_reuse'`

- [ ] **Step 3: Write `_model_reuse.py`**, moving `run_explainability`'s inline block (its current best_model/candidate/model_path resolution, `joblib.load`, target/feature_columns/problem_type/stratified extraction, and `train_test_split(..., test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y if classification and stratified else None)`) into `load_best_pipeline_and_split`, raising `ModelReuseError` with the same message text `run_explainability` used to raise via `ExplainabilityError` for each failure case (no training report / no best_model / no model_path / model file missing / bad problem_type / target missing / feature columns missing / empty test split). Add `score_best_pipeline` on top, reusing `app.agents.training._evaluate_classification` / `_evaluate_regression` (call the one matching `problem_type`) to score `pipeline` on `(X_test, y_test)`, returning `(scores[primary_metric], primary_metric)` — read `primary_metric` from `training_report.get("primary_metric")`, defaulting via the same `_DEFAULT_PRIMARY_METRIC` map `training.py` uses if absent.

- [ ] **Step 4: Refactor `explainability.py`** to call `load_best_pipeline_and_split(training_report, df)` instead of its inline block, catching `ModelReuseError` and re-raising as `ExplainabilityError(str(exc))` immediately (one line) so `ExplainabilityError`'s public type and message text are unchanged for every existing caller/test.

- [ ] **Step 5: Run both test files**

  Run: `venv/Scripts/python.exe -m pytest tests/test_model_reuse.py tests/test_explainability.py -v`
  Expected: PASS, all of it — `test_explainability.py` must pass with **zero** assertion changes. If any fails, the extraction changed behavior — fix `_model_reuse.py`, not the test.

- [ ] **Step 6: Commit**

  ```bash
  git add app/agents/_model_reuse.py app/agents/explainability.py tests/test_model_reuse.py
  git commit -m "refactor: extract shared load_best_pipeline_and_split helper from explainability.py"
  ```

### Task 1.2: `run_training`'s `narrate_result` parameter

- [ ] **Step 1: Write the failing test**

  Add to `backend/tests/test_training.py` (reuse that file's existing `FakeAnthropicClient` and a minimal classification `df` fixture already defined there):
  ```python
  def test_run_training_narrate_result_false_skips_narration_even_with_client(sample_classification_df):
      client = FakeAnthropicClient(
          [_response("tool_use", [_tool_use_block("submit_narrative", {"narrative": "should not appear"}, "c1")])]
      )
      report = run_training(
          sample_classification_df, "ds-1", UNDERSTANDING_REPORT, None,
          client=client, narrate_result=False,
      )
      assert report.narrative == ""
      assert client.calls == []  # narrate() must never have been invoked


  def test_run_training_narrate_result_default_true_preserves_existing_behavior(sample_classification_df):
      client = FakeAnthropicClient(
          [_response("tool_use", [_tool_use_block("submit_narrative", {"narrative": "real prose"}, "c1")])]
      )
      report = run_training(sample_classification_df, "ds-1", UNDERSTANDING_REPORT, None, client=client)
      assert report.narrative == "real prose"
  ```
  (Match `sample_classification_df` / `UNDERSTANDING_REPORT` / `_response` / `_tool_use_block` to whatever fixtures/helpers `test_training.py` already defines for its existing narration tests — do not redefine them.)

- [ ] **Step 2: Run to verify it fails**

  Run: `venv/Scripts/python.exe -m pytest tests/test_training.py -k narrate_result -v`
  Expected: FAIL with `TypeError: run_training() got an unexpected keyword argument 'narrate_result'`

- [ ] **Step 3: Implement** — add `narrate_result: bool = True` to `run_training`'s signature; change its narration gate from `if client is not None:` to `if client is not None and narrate_result:`.

- [ ] **Step 4: Run full training suite**

  Run: `venv/Scripts/python.exe -m pytest tests/test_training.py -v`
  Expected: PASS, all of it (existing tests never pass `narrate_result`, so they exercise the default and must be unaffected).

- [ ] **Step 5: Commit**

  ```bash
  git add app/agents/training.py tests/test_training.py
  git commit -m "feat: add narrate_result param to run_training, default True (no behavior change)"
  ```

**Checkpoint 1 done when:** `pytest tests/test_model_reuse.py tests/test_explainability.py tests/test_training.py -v` is fully green, and the full suite (`pytest -q`) still shows the same 322 passed / 1 skipped baseline plus these new tests — zero regressions.

---

## Checkpoint 2 — `app/agents/whatif.py`: schemas, tools, the agent loop (spec §3, §4, §5)

**Files:**
- Create: `backend/app/agents/whatif.py`
- Test: `backend/tests/test_whatif.py` (new — this checkpoint's tests cover only the agent module directly, not the router; router tests are Checkpoint 3)

**Interfaces:**
- Consumes: `load_best_pipeline_and_split`, `score_best_pipeline`, `ModelReuseError` from `app.agents._model_reuse` (Checkpoint 1). `apply_impute`, `apply_drop_column`, `apply_remove_duplicates`, `apply_flag_outliers`, `apply_encode_column`, `apply_scale_column` from `app.agents.cleaning` (unchanged, existing). `run_training`, `TrainingError` from `app.agents.training` (unchanged except the new optional `narrate_result` kwarg, called as `narrate_result=False`). `get_catalog_entry` from `app.agents.recommendation` (unchanged, existing). `narrate` from `app.agents._llm`. `get_client` from `app.agents._llm_client`.
- Produces (for Checkpoint 3's router):
  ```python
  class WhatIfResult(BaseModel):
      dataset_id: str
      problem_type: Literal["classification", "regression"]
      target: str
      hypothesis: str
      executed: bool
      action_taken: str
      baseline_metric: float | None
      new_metric: float | None
      delta: float | None
      narrative: str

  MAX_TOOL_CALLS: int  # = 6

  class WhatIfAgent:
      def __init__(self, client: Any | None = None): ...
      def run(
          self, df: pd.DataFrame, dataset_id: str, hypothesis: str,
          understanding: dict, cleaning: dict | None, training: dict, recommendation: dict | None,
      ) -> WhatIfResult: ...
  ```

### Task 2.1: Pydantic schemas + tool definitions + system prompt

- [ ] **Step 1: Write the failing test**

  `backend/tests/test_whatif.py` (start the file):
  ```python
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
  ```

- [ ] **Step 2: Run to verify it fails**

  Run: `venv/Scripts/python.exe -m pytest tests/test_whatif.py -v`
  Expected: FAIL — `ModuleNotFoundError: No module named 'app.agents.whatif'`

- [ ] **Step 3: Implement** `app/agents/whatif.py`'s schema/tool/prompt section — use **exactly** the `TOOL_DEFINITIONS`, `SYSTEM_PROMPT`, `SubmitWhatIfInput`, and `rerun_cleaning_step`'s schema (with its `strategy`/`constant_value`/`outlier_method`/`outlier_action`/`encode_method`/`scale_method` fields) already written and validated in `qwen3-whatif-probe/whatif_tools.py` — that file's schema was exercised for real against `qwen3:8b` across all 15 probe hypotheses with zero schema-related malformed calls (the one malformed call in the probe was a missing `narrative`, not a schema design flaw). Port it verbatim into `app/agents/whatif.py`; add:
  ```python
  class WhatIfRequest(BaseModel):
      hypothesis: str

  class WhatIfResult(BaseModel):
      dataset_id: str
      problem_type: Literal["classification", "regression"]
      target: str
      hypothesis: str
      executed: bool
      action_taken: str
      baseline_metric: float | None = None
      new_metric: float | None = None
      delta: float | None = None
      narrative: str = ""
  ```

- [ ] **Step 4: Run to verify it passes**

  Run: `venv/Scripts/python.exe -m pytest tests/test_whatif.py -v`
  Expected: PASS

- [ ] **Step 5: Commit**

  ```bash
  git add app/agents/whatif.py tests/test_whatif.py
  git commit -m "feat(whatif): tool schemas, system prompt, result models"
  ```

### Task 2.2: Real tool execution (`get_pipeline_state`, `rerun_cleaning_step`, `retrain`)

**Interfaces:**
- Produces: `exec_get_pipeline_state`, `exec_rerun_cleaning_step`, `exec_retrain`, `ToolExecutionError` (module-level, mirroring `qwen3-whatif-probe/whatif_tools.py`'s functions of the same names — port their dispatch logic, but replace the probe's free-standing `ProbeState` with the real agent's own `self` state, and use real `save_dataset`/`dataset_store` conventions for `rerun_cleaning_step`'s new `cleaned_dataset_id` instead of the probe's synthetic placeholder string).

- [ ] **Step 1: Write the failing test**

  Add to `test_whatif.py`:
  ```python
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
  ```

- [ ] **Step 2: Run to verify it fails**

  Run: `venv/Scripts/python.exe -m pytest tests/test_whatif.py -k exec_ -v`
  Expected: FAIL — `ImportError`

- [ ] **Step 3: Implement.** Port `exec_get_pipeline_state`/`exec_rerun_cleaning_step`/`exec_retrain`/`ToolExecutionError`/`_CLEANING_DISPATCH`/`_REQUIRED_EXTRA` from `qwen3-whatif-probe/whatif_tools.py` nearly verbatim — that logic was exercised for real in the probe (all 10 of the category-1/2 runs executed real cleaning + real retrains correctly). The one required change from the probe version: `exec_rerun_cleaning_step` must call `app.storage.dataset_store.save_dataset(f"{state.dataset_id}_whatif.csv", state.df.to_csv(index=False).encode())` after applying the transform and use the **real** returned id as `cleaned_dataset_id` in its result (the probe used a synthetic placeholder string since it never touched real storage — the real agent should, so a cleaned intermediate dataset genuinely exists on disk under its own id, consistent with how Module 2's own `CleaningAgent` never mutates the original file). `exec_retrain`'s `run_training(...)` call passes `narrate_result=False` (Checkpoint 1's new param) — this is the one place in the whole codebase that uses it.

- [ ] **Step 4: Run to verify it passes**

  Run: `venv/Scripts/python.exe -m pytest tests/test_whatif.py -v`
  Expected: PASS

- [ ] **Step 5: Commit**

  ```bash
  git add app/agents/whatif.py tests/test_whatif.py
  git commit -m "feat(whatif): real tool execution for get_pipeline_state/rerun_cleaning_step/retrain"
  ```

### Task 2.3: `WhatIfAgent` — the capped agentic loop

**Interfaces:** `WhatIfAgent.__init__(client=None)`, `.run(df, dataset_id, hypothesis, understanding, cleaning, training, recommendation) -> WhatIfResult` (signature fixed above).

- [ ] **Step 1: Write the failing test**

  Add to `test_whatif.py` (reuse the `FakeAnthropicClient`/`_response`/`_tool_use_block` helpers — copy them from `test_data_understanding.py`'s exact implementation into a shared spot in this file, matching that file's `_response`/`_tool_use_block` signatures precisely):
  ```python
  from app.agents.whatif import WhatIfAgent

  TRAINING_REPORT = {
      "best_model": "logistic_regression", "best_score": 0.7, "primary_metric": "f1_macro",
      "target": "churned", "problem_type": "classification", "feature_columns": ["age", "tenure", "charges"],
      "stratified": True, "candidates": [],
  }
  UNDERSTANDING = {"problem_type": "classification", "target_candidate": "churned"}


  def test_agent_run_executes_and_submits_with_real_delta(tmp_path, monkeypatch):
      monkeypatch.setenv("AGENTDS_DATA_DIR", str(tmp_path / "u"))
      client = FakeAnthropicClient([
          _response("tool_use", [_tool_use_block("rerun_cleaning_step",
              {"column": "tenure", "action": "drop_column"}, "c1")]),
          _response("tool_use", [_tool_use_block("retrain", {}, "c2")]),
          _response("tool_use", [_tool_use_block("submit_whatif_result", {
              "hypothesis": "drop tenure", "executed": True,
              "action_taken": "dropped tenure and retrained",
              "baseline_metric": 0.69, "new_metric": 0.70, "delta": 0.01,
              "narrative": "dropping tenure changed the score slightly",
          }, "c3")]),
      ])
      agent = WhatIfAgent(client=client)
      result = agent.run(_churn_df(), "ds-1", "what if I dropped tenure", UNDERSTANDING, None, TRAINING_REPORT, None)
      assert result.executed is True
      assert result.new_metric is not None


  def test_agent_run_forces_submit_at_tool_call_cap(tmp_path, monkeypatch):
      monkeypatch.setenv("AGENTDS_DATA_DIR", str(tmp_path / "u"))
      # 6 rerun_cleaning_step calls that never submit, then the forced nudge, then no submit again
      loop_response = _response("tool_use", [_tool_use_block(
          "rerun_cleaning_step", {"column": "age", "action": "scale", "scale_method": "standard"}, "cN",
      )])
      client = FakeAnthropicClient([loop_response] * 6 + [_response("end_turn", [])])
      agent = WhatIfAgent(client=client)
      result = agent.run(_churn_df(), "ds-1", "what if", UNDERSTANDING, None, TRAINING_REPORT, None)
      assert result.executed is False  # deterministic fallback
      assert "budget" in result.action_taken.lower()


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
  ```

- [ ] **Step 2: Run to verify it fails**

  Run: `venv/Scripts/python.exe -m pytest tests/test_whatif.py -k agent_run -v`
  Expected: FAIL — `ImportError` or `AttributeError`

- [ ] **Step 3: Implement `WhatIfAgent`**, structured exactly like `DataUnderstandingAgent`/`CleaningAgent` (`app/agents/data_understanding.py` / `cleaning.py`): a `while True` loop calling `self.client.messages.create(...)`, dispatching `tool_use` blocks to `exec_get_pipeline_state` (free — doesn't increment the call counter) / `exec_rerun_cleaning_step` / `exec_retrain` (both increment a counter capped at `MAX_TOOL_CALLS = 6`) / `submit_whatif_result` (terminal, Pydantic-validated via `SubmitWhatIfInput`, ends the loop), feeding `ToolExecutionError`s back as `is_error` tool results exactly like Module 2's pattern. On reaching the cap without a valid submit: one forced-nudge user message ("Tool-call limit reached... call submit_whatif_result now"), then if it still doesn't submit, construct the deterministic fallback: `WhatIfResult(..., executed=False, action_taken="Could not conclude within the available tool-call budget.", narrative="")`. Track `self.df` as the mutable working frame across the loop (seeded from the `df` argument), and read `cleaning`/`training`/`recommendation` dicts as the starting sidecars for `get_pipeline_state`.

- [ ] **Step 4: Run to verify it passes**

  Run: `venv/Scripts/python.exe -m pytest tests/test_whatif.py -v`
  Expected: PASS, all of it.

- [ ] **Step 5: Commit**

  ```bash
  git add app/agents/whatif.py tests/test_whatif.py
  git commit -m "feat(whatif): WhatIfAgent capped agentic loop"
  ```

**Checkpoint 2 done when:** `pytest tests/test_whatif.py -v` is fully green and covers: all 4 tool schemas, real execution of all 3 real-action tools (including both recoverable-error cases), the full loop (normal execute-and-submit, cap-exhaustion fallback, and refusal-with-no-mutating-call).

---

## Checkpoint 3 — Router, persistence, report wiring (spec §6, §9)

**Files:**
- Create: `backend/app/routers/whatif.py`
- Modify: `backend/app/main.py` (`app.include_router(whatif.router)`)
- Modify: `backend/tests/test_report.py` (real, non-stub `render_whatif_section` coverage)
- Test: `backend/tests/test_whatif_router.py` (new)

**Interfaces:**
- Consumes: `WhatIfAgent`, `WhatIfRequest`, `WhatIfResult` from `app.agents.whatif` (Checkpoint 2). `check_llm_available`, `LLMUnavailableError`, `get_client` from `app.agents._llm_client`. `get_artifact`, `save_artifact`, `get_cleaning_report`, `get_report` from `app.storage.dataset_store`. `load_dataframe` from `app.routers.analyze`.
- Produces: `POST /datasets/{id}/whatif`, `GET /datasets/{id}/whatif` — response model `WhatIfResult`.

### Task 3.1: The router

- [ ] **Step 1: Write the failing test**

  `backend/tests/test_whatif_router.py`:
  ```python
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
  ```

- [ ] **Step 2: Run to verify it fails**

  Run: `venv/Scripts/python.exe -m pytest tests/test_whatif_router.py -v`
  Expected: FAIL — route not found (404 on everything) / `ModuleNotFoundError`

- [ ] **Step 3: Implement `app/routers/whatif.py`**, following `app/routers/explain.py`'s exact structure (gated POST + cached GET):
  ```python
  """What-If Agent endpoints.

  POST /datasets/{dataset_id}/whatif — agentic hypothesis interpretation and
  execution via an LLM tool-use loop. Provider-gated: 503 if the configured
  provider isn't reachable right now (spec section 4 — deliberately not
  Module 5's never-gated pattern, since NL interpretation has no
  deterministic fallback). 404 unknown dataset; 422 if no training report
  exists yet (nothing to reason about or compare against).
  """
  from fastapi import APIRouter, HTTPException

  from app.agents._llm_client import LLMUnavailableError, check_llm_available, get_client
  from app.agents.whatif import WhatIfAgent, WhatIfRequest, WhatIfResult
  from app.routers.analyze import load_dataframe
  from app.storage.dataset_store import get_artifact, get_cleaning_report, get_report, save_artifact

  router = APIRouter(prefix="/datasets", tags=["whatif"])


  @router.post("/{dataset_id}/whatif", response_model=WhatIfResult)
  def whatif_endpoint(dataset_id: str, body: WhatIfRequest) -> WhatIfResult:
      try:
          check_llm_available()
      except LLMUnavailableError as exc:
          raise HTTPException(status_code=503, detail=str(exc))

      df = load_dataframe(dataset_id)  # raises HTTPException(404) if missing
      training = get_artifact(dataset_id, "training")
      if training is None:
          raise HTTPException(
              status_code=422,
              detail=f"No training report for dataset {dataset_id!r}; run /train first.",
          )
      understanding = get_report(dataset_id) or {}
      cleaning = get_cleaning_report(dataset_id)
      recommendation = get_artifact(dataset_id, "recommendation")

      agent = WhatIfAgent(client=get_client())
      result = agent.run(df, dataset_id, body.hypothesis, understanding, cleaning, training, recommendation)

      save_artifact(dataset_id, "whatif", {
          "experiments": [{
              "question": result.hypothesis,
              "summary": result.narrative,
              "deltas": [{
                  "label": result.action_taken,
                  "change": (
                      "not executed" if not result.executed
                      else f"{result.baseline_metric} -> {result.new_metric} ({result.delta:+g})"
                  ),
              }],
          }],
          # Full result also stored flat, for GET to return exactly what was submitted.
          "_whatif_result": result.model_dump(),
      })
      return result


  @router.get("/{dataset_id}/whatif", response_model=WhatIfResult)
  def get_whatif_endpoint(dataset_id: str) -> WhatIfResult:
      cached = get_artifact(dataset_id, "whatif")
      if cached is None or "_whatif_result" not in cached:
          raise HTTPException(
              status_code=404, detail=f"No What-If result found for id {dataset_id!r}.",
          )
      return WhatIfResult(**cached["_whatif_result"])
  ```
  Note the `_whatif_result` key: `render_whatif_section` (Checkpoint 3's Task 3.2) only reads `experiments`, so storing the full result alongside it under a second key is additive and doesn't change what the report renders — it exists purely so `GET /whatif` can return the exact structured result without re-deriving it from the report's lossy `deltas` strings.

- [ ] **Step 4: Wire into `app/main.py`** — add `whatif` to the `from app.routers import (...)` block and `app.include_router(whatif.router)` alongside the other nine.

- [ ] **Step 5: Run to verify it passes**

  Run: `venv/Scripts/python.exe -m pytest tests/test_whatif_router.py -v`
  Expected: PASS

- [ ] **Step 6: Commit**

  ```bash
  git add app/routers/whatif.py app/main.py tests/test_whatif_router.py
  git commit -m "feat(whatif): router — POST/GET /datasets/{id}/whatif"
  ```

### Task 3.2: Confirm `render_whatif_section` renders a real cached result (spec §6)

- [ ] **Step 1: Write the failing test**

  Add to `backend/tests/test_report.py` (reuse whatever `save_artifact`/dataset-seeding helpers that file already has for its other section tests):
  ```python
  def test_render_whatif_section_renders_real_cached_result(tmp_path, monkeypatch):
      from app.agents.report import render_whatif_section

      artifact = {
          "experiments": [{
              "question": "What if I dropped tenure_months?",
              "summary": "Dropping tenure_months improved f1_macro slightly.",
              "deltas": [{"label": "dropped tenure_months and retrained", "change": "0.69 -> 0.74 (+0.05)"}],
          }],
      }
      section = render_whatif_section(artifact)
      assert section.status == "ok"
      assert "What if I dropped tenure_months?" in section.body_markdown
      assert "0.69 -> 0.74" in section.body_markdown


  def test_render_whatif_section_not_run_when_no_artifact():
      from app.agents.report import render_whatif_section
      section = render_whatif_section(None)
      assert section.status == "not_run"
  ```

- [ ] **Step 2: Run**

  Run: `venv/Scripts/python.exe -m pytest tests/test_report.py -k whatif -v`
  Expected: The `not_run` test passes immediately (that path already exists and is unchanged). The `renders_real_cached_result` test should **also already pass** — `render_whatif_section` was verified present and correct against this exact shape during spec-writing (spec §6). If it fails, do not modify `render_whatif_section` to make it pass without first re-reading spec §6 and confirming the shape being written by Task 3.1's router genuinely matches what the function already expects — this task exists to *prove* the "no changes needed" claim, not to silently add changes.

- [ ] **Step 3: Commit**

  ```bash
  git add tests/test_report.py
  git commit -m "test: confirm render_whatif_section renders a real What-If result (no report.py changes needed)"
  ```

**Checkpoint 3 done when:** `pytest tests/test_whatif_router.py tests/test_report.py -v` is green, `GET /datasets/{id}/artifacts` for a dataset with a cached What-If result includes `"whatif"` in `present`, and `GET /datasets/{id}/report` (built after a What-If run) shows a real, non-stub "What-If Analysis" section.

---

## Checkpoint 4 — Frontend: API client, page, nav entry (spec §11)

**Files:**
- Modify: `frontend/lib/api.ts`
- Create: `frontend/app/datasets/[id]/whatif/page.tsx`
- Modify: `frontend/app/datasets/[id]/layout.tsx`

**Resolving spec §11's open question:** What-If is **not** added to `PIPELINE_STAGES`/`PIPELINE_KINDS` (it isn't a numbered pipeline stage — spec §10). Add a second, visually distinct nav section below the existing "Pipeline Stages" block in the sidebar (`layout.tsx` already has this exact pattern for the "Pipeline Stages" label — `<div className="px-3 py-1 text-[10px] font-semibold uppercase tracking-wide text-fg-subtle">Pipeline Stages</div>` followed by the mapped stage links): add one more divider + a `"Tools"` label + a single un-numbered link to `/datasets/{id}/whatif`, with no stage index and no `StatusBadge` (What-If has no "not run / running / done" lifecycle in the `_PIPELINE_STATUS` sense — it's repeatable, not a one-shot stage).

### Task 4.1: API client

- [ ] **Step 1: Add types + functions to `frontend/lib/api.ts`**, next to `getUnderstanding`/`getQuickStats` (same file section, same conventions — `runX` for POST, `getX` for GET-or-null):
  ```typescript
  export interface WhatIfResult {
    dataset_id: string;
    problem_type: "classification" | "regression";
    target: string;
    hypothesis: string;
    executed: boolean;
    action_taken: string;
    baseline_metric: number | null;
    new_metric: number | null;
    delta: number | null;
    narrative: string;
  }

  /** `POST /datasets/{id}/whatif` — interpret and (if executable) run a
   * natural-language hypothesis. Provider-gated (503 if unavailable). */
  export async function runWhatIf(
    datasetId: string,
    hypothesis: string,
  ): Promise<WhatIfResult> {
    return request<WhatIfResult>(
      `/datasets/${encodeURIComponent(datasetId)}/whatif`,
      { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ hypothesis }) },
    );
  }

  /** `GET /datasets/{id}/whatif` — the cached result, or `null` if nothing
   * has been tried yet (backend 404s). */
  export async function getWhatIf(datasetId: string): Promise<WhatIfResult | null> {
    const res = await fetch(`${API_BASE_URL}/datasets/${encodeURIComponent(datasetId)}/whatif`);
    if (res.status === 404) return null;
    if (!res.ok) throw new ApiError(res.status, await extractDetail(res));
    return (await res.json()) as WhatIfResult;
  }
  ```
  (Match the exact `request<T>`/`ApiError`/`extractDetail` helpers already in this file — do not redefine them.)

- [ ] **Step 2: Build check**

  Run: `npm run build` (from `frontend/`)
  Expected: compiles clean — this is a types-and-functions-only change with no page consuming them yet, so there's nothing to functionally test until Task 4.2.

- [ ] **Step 3: Commit**

  ```bash
  git add lib/api.ts
  git commit -m "feat(frontend): runWhatIf/getWhatIf API client + WhatIfResult type"
  ```

### Task 4.2: The What-If page

- [ ] **Step 1: Implement `frontend/app/datasets/[id]/whatif/page.tsx`**, following `explainability/page.tsx`'s exact structure (GET-on-mount to show a cached result, a form to submit a fresh one, an error state, a result panel) with one difference: the "form" is a single hypothesis text input, not a Run/Re-run button with no input.
  ```tsx
  "use client";

  import { useEffect, useState } from "react";
  import { useParams } from "next/navigation";
  import { ApiError, getWhatIf, runWhatIf, type WhatIfResult } from "@/lib/api";

  export default function WhatIfPage() {
    const params = useParams<{ id: string }>();
    const datasetId = params.id;

    const [result, setResult] = useState<WhatIfResult | null>(null);
    const [hypothesis, setHypothesis] = useState("");
    const [running, setRunning] = useState(false);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
      let cancelled = false;
      async function load() {
        setLoading(true);
        try {
          const cached = await getWhatIf(datasetId);
          if (!cancelled && cached) setResult(cached);
        } catch (err) {
          if (!cancelled) setError(err instanceof ApiError ? err.detail : String(err));
        } finally {
          if (!cancelled) setLoading(false);
        }
      }
      load();
      return () => {
        cancelled = true;
      };
    }, [datasetId]);

    async function handleSubmit() {
      if (!hypothesis.trim()) return;
      setRunning(true);
      setError(null);
      try {
        const r = await runWhatIf(datasetId, hypothesis.trim());
        setResult(r);
      } catch (err) {
        setError(err instanceof ApiError ? err.detail : String(err));
      } finally {
        setRunning(false);
      }
    }

    return (
      <div className="mx-auto flex max-w-4xl flex-col gap-6 px-8 py-8">
        <header className="flex flex-col gap-1 border-b border-hairline pb-4">
          <h1 className="text-h2 font-semibold text-fg">What-If</h1>
          <p className="max-w-[70ch] text-sm text-fg-muted">
            Propose a hypothesis in plain language — a cleaning change or a model
            swap. If it maps to something the pipeline can actually do, it gets
            executed for real and compared against the current best. If not,
            you get an honest reason, not a guess.
          </p>
        </header>

        <div className="flex items-center gap-3">
          <input
            type="text"
            value={hypothesis}
            onChange={(e) => setHypothesis(e.target.value)}
            placeholder="What if I dropped tenure_months?"
            disabled={running}
            className="h-9 flex-1 rounded-control border border-hairline bg-panel px-3 text-sm text-fg placeholder:text-fg-subtle focus-visible:border-accent-line"
          />
          <button
            type="button"
            disabled={running || loading || !hypothesis.trim()}
            onClick={handleSubmit}
            className="h-9 shrink-0 rounded-control border border-accent-line bg-accent-surface px-4 text-sm font-semibold text-fg transition-colors hover:border-accent disabled:cursor-not-allowed disabled:opacity-50"
          >
            {running ? "Thinking…" : "Try it"}
          </button>
        </div>

        {error && (
          <p className="rounded-control border border-danger/30 bg-danger-surface px-3 py-2 text-xs text-danger">
            {error}
          </p>
        )}

        {result && (
          <section className="flex flex-col gap-3 rounded-panel border border-hairline bg-panel p-5">
            <div className="flex items-center gap-2">
              <span
                className={`h-2 w-2 rounded-full ${result.executed ? "bg-ok" : "bg-fg-faint"}`}
              />
              <span className="text-sm font-medium text-fg">
                {result.executed ? "Executed" : "Not executed"}
              </span>
            </div>
            <p className="text-sm text-fg-muted">{result.action_taken}</p>
            {result.executed && (
              <div className="flex items-baseline gap-3 font-mono text-sm" data-mono>
                <span className="text-fg-subtle">{result.baseline_metric}</span>
                <span className="text-fg-subtle">→</span>
                <span className="text-fg">{result.new_metric}</span>
                <span className={(result.delta ?? 0) >= 0 ? "text-ok" : "text-danger"}>
                  ({(result.delta ?? 0) >= 0 ? "+" : ""}
                  {result.delta})
                </span>
              </div>
            )}
            {result.narrative && (
              <p className="rounded-control border border-hairline bg-panel-raised px-3 py-2 text-sm text-fg-muted">
                {result.narrative}
              </p>
            )}
          </section>
        )}
      </div>
    );
  }
  ```

- [ ] **Step 2: Add the nav entry in `frontend/app/datasets/[id]/layout.tsx`**, immediately after the `PIPELINE_STAGES.map(...)` block closes, inside the same `<nav>`:
  ```tsx
  <div className="my-1.5 border-t border-hairline" />
  <div className="px-3 py-1 text-[10px] font-semibold uppercase tracking-wide text-fg-subtle">
    Tools
  </div>
  <Link
    href={`/datasets/${datasetId}/whatif`}
    className={`flex items-center gap-2 rounded-control px-3 py-2 text-sm transition-colors ${
      pathname === `/datasets/${datasetId}/whatif`
        ? "bg-panel-raised text-fg font-medium"
        : "text-fg-muted hover:bg-panel-raised hover:text-fg"
    }`}
  >
    What-If
  </Link>
  ```

- [ ] **Step 3: Build + lint**

  Run: `npm run build && npm run lint` (from `frontend/`)
  Expected: build clean, TypeScript clean; lint shows only the one pre-existing `app/page.tsx` error (unrelated, predates this work) — zero new lint errors.

- [ ] **Step 4: Commit**

  ```bash
  git add app/datasets/\[id\]/whatif/page.tsx app/datasets/\[id\]/layout.tsx
  git commit -m "feat(frontend): What-If page + sidebar nav entry"
  ```

**Checkpoint 4 done when:** `npm run build && npm run lint` is clean (same one pre-existing error, nothing new), and the What-If page is reachable from the dataset sidebar under a distinct "Tools" section, not numbered among the 7 pipeline stages.

---

## Checkpoint 5 — End-to-end verification + docs (whole spec, sanity pass)

No new production code — this checkpoint is verification and documentation only, mirroring the discipline already used earlier this session (Step 1's live-server verification).

**Files:**
- Modify: `agentds/README.md` ("Modules at a glance" table, roadmap section)
- Modify: `agentds/backend/README.md` (Module 8 section, endpoints table)

- [ ] **Step 1: Full backend suite**

  Run: `venv/Scripts/python.exe -m pytest -q`
  Expected: previous baseline (322 passed, 1 skipped) **plus** every test added in Checkpoints 1-3, all passing, zero failures.

- [ ] **Step 2: Full frontend build + lint**

  Run: `npm run build && npm run lint`
  Expected: clean; only the one pre-existing unrelated error.

- [ ] **Step 3: Live verification against the real running app**, same method as this session's Step 1 (start both servers via `python run.py`, use Windows-native `curl.exe` from WSL to reach the real backend — `127.0.0.1:8000` is only reachable that way from this environment):
  - Upload a **fresh** dataset (never touch `677a5af6-5669-4cad-8398-d6103e9f1d86` — that dataset is the protected demo dataset). Run it through `/quick-stats`, `/clean`, `/train` (or the full `/pipeline/run`) so it has a real training report.
  - `POST /datasets/{id}/whatif` with one of the probe's own executable hypotheses (e.g. `"What if I dropped tenure_months?"` if the fresh dataset has that column, or an equivalent real column) — confirm `200`, `executed: true`, a real `baseline_metric`/`new_metric`/`delta`.
  - `POST /datasets/{id}/whatif` with an inexecutable one (e.g. `"What if I used SMOTE?"`) — confirm `200`, `executed: false`, a plain reason, no fabricated metrics.
  - `GET /datasets/{id}/whatif` — confirm it returns the second (latest-wins) result.
  - `GET /datasets/{id}/report` (build it first if needed) — confirm the "What-If Analysis" section is real, not `not_run`.
  - Confirm `677a5af6-5669-4cad-8398-d6103e9f1d86`'s sidecars are still untouched (same mtime-check method as this session's earlier isolation verification).

- [ ] **Step 4: Update docs** — `agentds/README.md`'s "Modules at a glance" table: change Module 8's row from "reserved, not built" language to a real row matching the other seven's format (endpoint, LLM role, provider-gated). Same for the Roadmap section (remove Module 8 from "planned, not yet built"). `backend/README.md`: add a "Module 8: What-If Agent" section matching the existing seven's documentation depth (tools table, endpoint semantics, error codes) and add its two endpoints to the endpoints table.

- [ ] **Step 5: Commit**

  ```bash
  git add README.md backend/README.md
  git commit -m "docs: document Module 8 (What-If Agent)"
  ```

**Checkpoint 5 done when:** every check above is confirmed with real command output (not assumed), and the docs describe what actually got built, not what the spec originally proposed (if anything changed during implementation, the docs reflect reality).

---

## Self-Review

**1. Spec coverage:**
- §3 (tools) → Checkpoint 2, Tasks 2.1-2.2.
- §4 (scope boundaries: executable types, gating, latest-wins, loop cap) → Checkpoint 2 (loop cap, tool scope) + Checkpoint 3 (gating, latest-wins persistence).
- §5 (data models) → Checkpoint 2, Task 2.1.
- §6 (persistence + report integration) → Checkpoint 3, Task 3.2.
- §7 (narrate_result) → Checkpoint 1, Task 1.2.
- §8 (shared helper) → Checkpoint 1, Task 1.1.
- §9 (endpoints) → Checkpoint 3, Task 3.1.
- §10 (out of scope) → nothing to build; confirmed absent from every checkpoint (no search, no history, no hyperparameter tuning tool).
- §11 (frontend) → Checkpoint 4, including the nav-integration decision the spec left open.
- §12 (probe gate) → already satisfied before this plan was written (15/15, zero critical flags).

**2. Placeholder scan:** none — every step has real code or a real, runnable command.

**3. Type consistency:** `WhatIfResult` (Checkpoint 2) is the single shape used by the agent, the router's response model, `GET /whatif`'s return type, and the frontend's TypeScript interface (Checkpoint 4) — field names and nullability match across all four. `exec_rerun_cleaning_step`/`exec_retrain`/`exec_get_pipeline_state`/`ToolExecutionError` (Checkpoint 2, Task 2.2) are the exact names the loop (Task 2.3) dispatches to.
