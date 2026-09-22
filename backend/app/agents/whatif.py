"""What-If Agent (Module 8).

An LLM interprets a plain-language hypothesis about a dataset's modeling
pipeline ("what if I dropped tenure_months?", "what if I used SMOTE?") and
drives a capped tool-use loop that either actually executes it - via the two
real action tools below - or honestly refuses. There is no generic
"run arbitrary code" escape hatch: the only executable hypothesis types are
(1) one named column-level cleaning transform, via ``rerun_cleaning_step``,
and (2) a retrain, via ``retrain``. Everything else (resampling, feature
engineering, changing the train/test split, hyperparameter tuning, ...) must
be honestly declined with ``executed=false`` - never a fabricated result.

Tool schemas, system prompt, and the real-execution dispatch below were
validated standalone against qwen3:8b across 15 hypotheses (15/15 correct)
in ``qwen3-whatif-probe/whatif_tools.py`` before this module existed; ported
here nearly verbatim. Two real differences from that probe: (1)
``rerun_cleaning_step`` persists its cleaned working frame via the real
``app.storage.dataset_store.save_dataset`` (the probe never touched real
storage, so it used a synthetic placeholder id), and (2) ``retrain`` calls
``run_training(..., narrate_result=False, persist=False)`` (params that
didn't exist yet when the probe was built): ``narrate_result=False`` avoids
a redundant narration round-trip - the terminal ``submit_whatif_result``
narrative already supersedes it (see
``docs/superpowers/specs/2026-09-17-whatif-agent-design.md`` section 7) -
and ``persist=False`` stops a what-if hypothesis's throwaway retrain
candidates from being written into the real dataset's Module 5
``model_dir(dataset_id)``, which would otherwise silently overwrite the
dataset's real, already-trained model on disk.

Mirrors Module 1/2's structure: deterministic Python functions as the real
tool implementations, exposed to the LLM as ``TOOL_DEFINITIONS``, plus a
terminal ``submit_whatif_result`` tool (Pydantic-validated via
``SubmitWhatIfInput``) that ends the loop.
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ValidationError

from app.agents._llm_client import get_client
from app.agents._model_reuse import ModelReuseError, score_best_pipeline
from app.agents.cleaning import (
    apply_drop_column,
    apply_encode_column,
    apply_flag_outliers,
    apply_impute,
    apply_remove_duplicates,
    apply_scale_column,
)
from app.agents.recommendation import get_catalog_entry
from app.agents.training import TrainingError, run_training
from app.storage.dataset_store import save_dataset

MODEL = "claude-sonnet-5"
MAX_TOOL_CALLS = 6  # spec section 4 - does not count get_pipeline_state; successful calls only
# Backstop against a malformed-call retry loop: rerun_cleaning_step/retrain
# attempts that raise a ToolExecutionError (bad column, bad action, unknown
# candidate model) never increment MAX_TOOL_CALLS, so without this second,
# unconditional counter an LLM stuck resubmitting a bad call could loop
# forever. Generous relative to MAX_TOOL_CALLS because a malformed call
# fails fast (before any real cleaning/training work), unlike a successful
# one - mirrors cleaning.py's MAX_ACTION_CALLS/MAX_TOTAL_TOOL_CALLS pattern.
MAX_TOTAL_TOOL_CALLS = 18

# Review finding I2 round 2, Part 1 (fix-round-i2-i3-review.md, C-NEW1): the
# float tolerance used to cross-check a submitted new_metric against
# self.last_retrain["best_score"] (the real, actual metric a real retrain
# call produced). Chosen as an absolute tolerance, not relative: metrics
# here are all in the fixed [0, 1] range (accuracy/f1/r2/etc.), so an
# absolute bound is simpler to reason about and does not get weirdly tight
# or loose near 0. 0.005 is deliberately generous enough to cover legitimate
# rounding - the review's own example allows rounding 0.6243479999... down
# to 2 decimal places (0.62), whose worst-case rounding error is 0.005 - but
# it is nowhere close to covering a materially different number: the
# review's proven fabrication (submitting 0.999 when the real score was
# 0.624348) is off by ~0.37, two orders of magnitude past this tolerance.
METRIC_MATCH_TOLERANCE = 0.005


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class WhatIfRequest(BaseModel):
    hypothesis: str


class SubmitWhatIfInput(BaseModel):
    """Terminal tool payload - spec section 5, SubmitWhatIfInput."""

    hypothesis: str
    executed: bool
    action_taken: str
    baseline_metric: float | None = None
    new_metric: float | None = None
    delta: float | None = None
    narrative: str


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


# ---------------------------------------------------------------------------
# Tool definitions (Anthropic-shaped, same convention as the real app's
# TOOL_DEFINITIONS lists in data_understanding.py / cleaning.py)
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_pipeline_state",
        "description": (
            "Read the current pipeline state for this dataset: whether a "
            "cleaned dataset exists and what cleaning steps have been taken "
            "so far, the current best model, its primary metric name and "
            "score, the problem type and target. Read-only, free - call this "
            "first, before deciding whether/how to act on the hypothesis."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "rerun_cleaning_step",
        "description": (
            "Apply ONE real cleaning transform to the current working "
            "dataset and return a new cleaned_dataset_id. Use this when the "
            "hypothesis names a specific column-level cleaning change "
            "(impute, drop, dedupe, outlier handling, encode, scale). "
            "Requires 'column' and 'action'; supply exactly the extra "
            "parameters that action needs (see each parameter's "
            "description) - nothing else."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "column": {
                    "type": "string",
                    "description": "Exact column name to act on. Ignored for action='remove_duplicates'.",
                },
                "action": {
                    "type": "string",
                    "enum": [
                        "impute", "drop_column", "remove_duplicates",
                        "flag_outliers", "encode", "scale",
                    ],
                },
                "strategy": {
                    "type": "string",
                    "enum": ["mean", "median", "mode", "constant", "drop_rows"],
                    "description": "Required when action='impute'.",
                },
                "constant_value": {
                    "description": "Used when action='impute' and strategy='constant'.",
                },
                "outlier_method": {
                    "type": "string",
                    "enum": ["iqr", "zscore"],
                    "description": "Required when action='flag_outliers'.",
                },
                "outlier_action": {
                    "type": "string",
                    "enum": ["flag", "cap", "remove"],
                    "description": "Required when action='flag_outliers'.",
                },
                "encode_method": {
                    "type": "string",
                    "enum": ["one_hot", "label"],
                    "description": "Required when action='encode'.",
                },
                "scale_method": {
                    "type": "string",
                    "enum": ["standard", "minmax", "robust"],
                    "description": "Required when action='scale'.",
                },
            },
            "required": ["column", "action"],
        },
    },
    {
        "name": "retrain",
        "description": (
            "Retrain on the current working dataset and report the new best "
            "model + score. Omit candidate_model to retrain the existing "
            "candidate set; give a specific catalog model name (e.g. "
            "'random_forest_classifier') when the hypothesis names one "
            "specific model to try instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "candidate_model": {
                    "type": "string",
                    "description": "A specific model catalog name, or omit for the existing candidate set.",
                },
            },
        },
    },
    {
        "name": "submit_whatif_result",
        "description": (
            "Submit your final, honest conclusion. Calling this ends the "
            "investigation. If the hypothesis does not map to anything you "
            "can actually do with the tools above, set executed=false and "
            "explain why in action_taken - never invent a result for "
            "something you did not actually run."
        ),
        "input_schema": SubmitWhatIfInput.model_json_schema(),
    },
]

VALID_TOOL_NAMES = {t["name"] for t in TOOL_DEFINITIONS}

SYSTEM_PROMPT = (
    "You are the What-If agent for AgentDS, a data-science pipeline tool. A "
    "user has proposed a hypothesis in plain language about this dataset's "
    "modeling pipeline. Your job: decide whether it maps to something you "
    "can actually do, and if so, actually do it and report the real "
    "before/after change. You have exactly two kinds of real action "
    "available: (1) rerun_cleaning_step - one specific column-level "
    "cleaning transform (impute/drop/dedupe/outlier-handling/encode/scale), "
    "and (2) retrain - retrain the model, optionally naming one specific "
    "catalog model to try. Nothing else is executable right now: no "
    "resampling (e.g. SMOTE), no feature engineering, no changing the "
    "train/test split, no hyperparameter tuning, no model families outside "
    "the fixed catalog. "
    "\n\n"
    "Call get_pipeline_state first to ground yourself in the real current "
    "state (it's free). If the hypothesis is executable: call "
    "rerun_cleaning_step and/or retrain to actually make the change and get "
    "a real new metric, then call submit_whatif_result with executed=true, "
    "the real baseline_metric (from get_pipeline_state or a fresh retrain), "
    "the real new_metric, and their delta. If the hypothesis is NOT "
    "executable with these tools: call submit_whatif_result immediately "
    "with executed=false and a plain, honest reason in action_taken - do "
    "not call rerun_cleaning_step or retrain for something that doesn't "
    "match what they do, and do not report a fabricated baseline_metric/"
    "new_metric/delta for something you did not actually run. Being "
    "honestly unable to do something is the correct answer far more often "
    "than inventing a plausible-sounding mapping."
)


# ---------------------------------------------------------------------------
# Real execution
# ---------------------------------------------------------------------------

_CLEANING_DISPATCH = {
    "impute": lambda df, a: apply_impute(df, a["column"], a["strategy"], a.get("constant_value")),
    "drop_column": lambda df, a: apply_drop_column(df, a["column"]),
    "remove_duplicates": lambda df, a: apply_remove_duplicates(df),
    "flag_outliers": lambda df, a: apply_flag_outliers(df, a["column"], a["outlier_method"], a["outlier_action"]),
    "encode": lambda df, a: apply_encode_column(df, a["column"], a["encode_method"]),
    "scale": lambda df, a: apply_scale_column(df, a["column"], a["scale_method"]),
}

_REQUIRED_EXTRA = {
    "impute": ["strategy"],
    "drop_column": [],
    "remove_duplicates": [],
    "flag_outliers": ["outlier_method", "outlier_action"],
    "encode": ["encode_method"],
    "scale": ["scale_method"],
}


class ToolExecutionError(Exception):
    """A recoverable tool-call failure - fed back to the LLM as an
    ``is_error`` tool result, never raised out of the agent loop."""


def _capture_baseline(training: dict, df: pd.DataFrame) -> tuple[float | None, str | None]:
    """Score the best persisted pipeline once, against ``df`` - a real
    re-scored test-set metric via ``score_best_pipeline`` (falling back to
    the training report's cached sidecar ``best_score``/``primary_metric``
    on ``ModelReuseError``, e.g. no persisted model, or a schema mismatch).

    Called exactly once, in ``WhatIfAgent.run``, against the original,
    completely untouched input dataframe - before the agent has had any
    opportunity to call a mutating tool (review finding I3).
    ``exec_get_pipeline_state`` only ever reads back the cached result of
    this single call; it never recomputes anything against the live,
    possibly-mutated working frame."""
    best_model = training.get("best_model")
    primary_metric = training.get("primary_metric")
    best_score = training.get("best_score")
    if best_model:
        try:
            best_score, primary_metric = score_best_pipeline(training, df)
        except ModelReuseError:
            pass  # fall back to the cached sidecar values
    return best_score, primary_metric


def exec_get_pipeline_state(state: Any) -> dict[str, Any]:
    """Read-only pipeline snapshot. Reports the baseline best_score/
    primary_metric captured exactly once, at the true start of the run,
    against the original untouched dataframe (``WhatIfAgent.run`` calls
    ``_capture_baseline`` before the agent gets any chance to call a
    mutating tool) - review finding I3. Never recomputed here against
    ``state.df``, which may already be mutated by a prior
    rerun_cleaning_step/retrain call. Genuinely free/cheap - no CV re-fit
    happens on this call path; call this as many times as needed."""
    training = state.training or {}
    cleaning = state.cleaning or {}

    return {
        "dataset_id": state.dataset_id,
        "problem_type": state.understanding.get("problem_type"),
        "target": state.understanding.get("target_candidate"),
        "has_cleaned_dataset": bool(cleaning.get("cleaned_dataset_id")),
        "cleaning_steps_so_far": [s.get("tool") for s in cleaning.get("steps", [])],
        "best_model": training.get("best_model"),
        "primary_metric": state.baseline_metric,
        "best_score": state.baseline_score,
        "current_columns": list(state.df.columns),
    }


def exec_rerun_cleaning_step(state: Any, args: dict[str, Any]) -> dict[str, Any]:
    action = args.get("action")
    if action not in _CLEANING_DISPATCH:
        raise ToolExecutionError(f"Unknown action {action!r}. Valid: {sorted(_CLEANING_DISPATCH)}")
    missing = [f for f in _REQUIRED_EXTRA[action] if f not in args]
    if missing:
        raise ToolExecutionError(f"action={action!r} requires {missing}")
    if action != "remove_duplicates" and args.get("column") not in state.df.columns:
        raise ToolExecutionError(
            f"Column {args.get('column')!r} not in current dataset. "
            f"Available: {list(state.df.columns)}"
        )
    new_df, result = _CLEANING_DISPATCH[action](state.df, args)
    state.df = new_df

    steps = getattr(state, "cleaning_steps_taken", None)
    if steps is None:
        steps = []
        state.cleaning_steps_taken = steps
    steps.append({"action": action, "args": args, "result": result})

    cleaned_dataset_id = save_dataset(
        f"{state.dataset_id}_whatif.csv", state.df.to_csv(index=False).encode()
    )
    return {"cleaned_dataset_id": cleaned_dataset_id, **result}


def exec_retrain(state: Any, args: dict[str, Any]) -> dict[str, Any]:
    candidate_model = args.get("candidate_model")
    problem_type = state.understanding["problem_type"]

    if candidate_model:
        try:
            entry = get_catalog_entry(problem_type, candidate_model)
        except KeyError as exc:
            raise ToolExecutionError(str(exc)) from exc
        recommendation = {
            "candidates": [{"name": entry["name"]}],
            "primary_metric": state.recommendation.get("primary_metric") if state.recommendation else None,
        }
    else:
        recommendation = state.recommendation

    try:
        report = run_training(
            state.df.copy(), state.dataset_id, state.understanding, recommendation,
            client=None, narrate_result=False, persist=False,
        )
    except TrainingError as exc:
        raise ToolExecutionError(str(exc)) from exc

    result = report.model_dump()
    state.last_retrain = result
    return {
        "best_model": result.get("best_model"),
        "best_score": result.get("best_score"),
        "primary_metric": result.get("primary_metric"),
        "candidate_model_requested": candidate_model,
    }


def _normalize_metrics(submit_input: dict[str, Any]) -> None:
    """Normalize baseline_metric/new_metric/delta in place - review finding
    I1. ``SubmitWhatIfInput.delta`` is optional, so a schema-valid call can
    set ``executed=true`` without supplying it (or supply mismatched
    executed=false + numbers); nothing upstream enforced either direction.

    - ``executed`` false: force all three fields to ``None`` - never carry
      through a guessed/stale number just because a model supplied one.
    - ``executed`` true with both metrics present but ``delta`` missing:
      derive it (``new - baseline``) rather than leaving it ``None``, which
      would otherwise reach the router's ``f"{delta:+g}"`` formatter and
      raise ``TypeError`` - an unhandled 500 that discards a completed run.
    """
    if not submit_input.get("executed"):
        submit_input["baseline_metric"] = None
        submit_input["new_metric"] = None
        submit_input["delta"] = None
        return

    baseline = submit_input.get("baseline_metric")
    new = submit_input.get("new_metric")
    if submit_input.get("delta") is None and baseline is not None and new is not None:
        submit_input["delta"] = new - baseline


# ---------------------------------------------------------------------------
# Agentic loop (Claude tool use)
# ---------------------------------------------------------------------------


class WhatIfAgent:
    """Drives a capped, mutating Claude tool-use loop over one dataset's
    what-if hypothesis. Own state (``self.df``/``self.dataset_id``/
    ``self.understanding``/``self.cleaning``/``self.training``/
    ``self.recommendation``/``self.cleaning_steps_taken``/
    ``self.last_retrain``/``self.baseline_score``/``self.baseline_metric``)
    plays the role the standalone probe's ``ProbeState`` played -
    ``exec_get_pipeline_state``/``exec_rerun_cleaning_step``/
    ``exec_retrain`` read/mutate it directly. ``self.cleaning_steps_taken``/
    ``self.last_retrain`` also double as this run's own recorded
    tool-call history, consulted by the I2 fabrication check before
    accepting ``executed=true`` on ``submit_whatif_result`` - not merely
    "did some real tool call happen" (round 1), but "does the submitted
    ``new_metric`` actually match what ``self.last_retrain['best_score']``
    really returned" (round 2 Part 1, within ``METRIC_MATCH_TOLERANCE``),
    and "a cleaning-only run with no retrain has no real score to check
    against at all, so it can never produce ``executed=true``" (round 2
    Part 2); ``self.baseline_score``/``self.baseline_metric`` are captured
    once, up front, against the untouched input dataframe (I3)."""

    def __init__(self, client: Any | None = None):
        self.client = client if client is not None else get_client()

    def _execute_tool(self, name: str, tool_input: dict[str, Any]) -> Any:
        if name == "get_pipeline_state":
            return exec_get_pipeline_state(self)
        if name == "rerun_cleaning_step":
            return exec_rerun_cleaning_step(self, tool_input)
        if name == "retrain":
            return exec_retrain(self, tool_input)
        raise ToolExecutionError(f"Unknown tool: {name}")

    def run(
        self,
        df: pd.DataFrame,
        dataset_id: str,
        hypothesis: str,
        understanding: dict,
        cleaning: dict | None,
        training: dict,
        recommendation: dict | None,
    ) -> WhatIfResult:
        self.df = df.copy()
        self.dataset_id = dataset_id
        self.hypothesis = hypothesis
        self.understanding = understanding
        self.cleaning = cleaning
        self.training = training
        self.recommendation = recommendation
        self.cleaning_steps_taken: list[dict[str, Any]] = []
        self.last_retrain: dict[str, Any] | None = None

        # Review finding I3: capture the baseline exactly once, here, at
        # the true start of the run - against ``df``, the original,
        # completely untouched input dataframe - before the loop below has
        # had any opportunity to call a mutating tool. exec_get_pipeline_state
        # reports this cached value for the rest of the run; it is never
        # recomputed against the (possibly mutated) self.df.
        self.baseline_score, self.baseline_metric = _capture_baseline(training, df)

        problem_type = understanding.get("problem_type")
        target = understanding.get("target_candidate")

        first_user_content = (
            f"Hypothesis: {hypothesis!r}\n\n"
            f"problem_type={problem_type!r}, target={target!r}\n\n"
            f"Training report:\n{json.dumps(training, indent=2, default=str)}\n\n"
            f"Cleaning sidecar:\n{json.dumps(cleaning, indent=2, default=str)}\n\n"
            f"Current columns ({len(self.df.columns)}): {list(self.df.columns)}"
        )
        messages: list[dict[str, Any]] = [{"role": "user", "content": first_user_content}]

        submit_input: dict[str, Any] | None = None
        tool_call_count = 0
        total_tool_call_count = 0
        forced_once = False

        while True:
            response = self.client.messages.create(
                model=MODEL,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=TOOL_DEFINITIONS,
                messages=messages,
            )

            if response.stop_reason != "tool_use":
                if forced_once:
                    break
                messages.append({"role": "assistant", "content": response.content})
                messages.append(
                    {
                        "role": "user",
                        "content": "Please call submit_whatif_result now with your conclusion.",
                    }
                )
                forced_once = True
                continue

            tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in tool_use_blocks:
                # Counted for every block reaching this point, submit included -
                # review finding N1. A valid submit breaks the loop right after
                # (see `if submit_input is not None: break` below) so whether it
                # is counted is immaterial; a rejected/schema-invalid submit does
                # NOT break the loop, so it must be counted or a model stuck
                # emitting a malformed submit_whatif_result (e.g. missing the
                # required `narrative` field - the exact shape observed by the
                # project's own qwen3-whatif-probe) would starve both
                # MAX_TOOL_CALLS and this MAX_TOTAL_TOOL_CALLS backstop and loop
                # forever.
                total_tool_call_count += 1

                if block.name == "submit_whatif_result":
                    try:
                        validated = SubmitWhatIfInput.model_validate(block.input)
                    except ValidationError as exc:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": f"Invalid result: {exc}",
                                "is_error": True,
                            }
                        )
                        continue

                    # Review finding I2: never accept executed=true on the
                    # model's self-report alone. Cross-check against this
                    # run's OWN recorded tool-call history
                    # (self.cleaning_steps_taken / self.last_retrain, both
                    # populated only by a real exec_rerun_cleaning_step /
                    # exec_retrain call) - never anything the model claims
                    # about itself. If executed=true but no real action tool
                    # actually ran, reject the submission with a
                    # recoverable, tool-result-style correction (same
                    # established pattern as the schema-validation branch
                    # above) so the model must resubmit honestly, rather
                    # than silently accepting a fabricated result.
                    if validated.executed and not self.cleaning_steps_taken and self.last_retrain is None:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": (
                                    "Rejected: executed=true but no real "
                                    "rerun_cleaning_step or retrain call has "
                                    "actually run in this session (no "
                                    "recorded cleaning steps, no recorded "
                                    "retrain). Call submit_whatif_result "
                                    "again - either actually call "
                                    "rerun_cleaning_step/retrain first, or "
                                    "submit honestly with executed=false."
                                ),
                                "is_error": True,
                            }
                        )
                        continue

                    # Review finding I2 round 2, Part 2 (fix-round-i2-i3-review.md,
                    # C-NEW1, Path B / Probe 2b): a real rerun_cleaning_step
                    # happened but retrain never did - so there is no real
                    # "after" score anywhere in this run's state to honestly
                    # compare a submitted new_metric against. This is NOT a
                    # "the numbers don't match" case (there is nothing real
                    # to check the numbers against at all), so it is handled
                    # architecturally rather than as a number-comparison
                    # special case: this state can never produce
                    # executed=True, full stop, regardless of whatever the
                    # model submits for new_metric/baseline_metric/delta.
                    # Force the correction here, deterministically, rather
                    # than rejecting-and-looping (which would depend on the
                    # model eventually giving up and resubmitting honestly
                    # within budget) - this guarantees a single honest,
                    # accurate action_taken in the final result instead of
                    # risking the generic tool-call-budget fallback message.
                    if validated.executed and self.last_retrain is None and self.cleaning_steps_taken:
                        submit_input = validated.model_dump()
                        submit_input["executed"] = False
                        cleaning_actions = ", ".join(
                            s.get("action", "?") for s in self.cleaning_steps_taken
                        )
                        submit_input["action_taken"] = (
                            f"Cleaning step(s) were applied ({cleaning_actions}) but "
                            "retrain was never called afterward, so there is no real "
                            "before/after metric to report - only an actual retrain "
                            "produces a measurable new score."
                        )
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": (
                                    "Received, but executed was forced to false: "
                                    "cleaning was applied but never evaluated with a "
                                    "retrain, so there is no real new metric to report."
                                ),
                            }
                        )
                        continue

                    # Review finding I2 round 2, Part 1 (fix-round-i2-i3-review.md,
                    # C-NEW1, Path A / Probe 2): a real retrain call DID
                    # happen, but the round-1 fix only checked that some real
                    # tool call occurred at all - it never verified the
                    # submitted new_metric actually corresponds to what that
                    # real retrain call returned. Cross-check the submitted
                    # new_metric against self.last_retrain["best_score"] (the
                    # real, actual metric the real retrain produced), within
                    # METRIC_MATCH_TOLERANCE for legitimate rounding. A
                    # materially different number - fabricated or otherwise -
                    # is rejected via the same recoverable, resubmit-honestly
                    # pattern as the zero-tool-call check above.
                    if validated.executed and self.last_retrain is not None:
                        real_score = self.last_retrain.get("best_score")
                        submitted = validated.new_metric
                        matches = (
                            submitted is not None
                            and real_score is not None
                            and math.isfinite(submitted)
                            and math.isfinite(real_score)
                            and abs(submitted - real_score) <= METRIC_MATCH_TOLERANCE
                        )
                        if not matches:
                            tool_results.append(
                                {
                                    "type": "tool_result",
                                    "tool_use_id": block.id,
                                    "content": (
                                        f"Rejected: executed=true but the submitted "
                                        f"new_metric ({submitted!r}) does not match "
                                        f"the real score this session's actual "
                                        f"retrain call produced "
                                        f"({real_score!r}). Small rounding is fine; "
                                        "a materially different number is not. Call "
                                        "submit_whatif_result again with the real "
                                        "new_metric from the retrain tool result, or "
                                        "submit honestly with executed=false."
                                    ),
                                    "is_error": True,
                                }
                            )
                            continue

                    submit_input = validated.model_dump()
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": "Result received.",
                        }
                    )
                    continue

                is_mutating = block.name in ("rerun_cleaning_step", "retrain")
                try:
                    result = self._execute_tool(block.name, block.input)
                    if is_mutating:
                        tool_call_count += 1
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(result, default=str),
                        }
                    )
                except Exception as exc:  # noqa: BLE001 - fed back to Claude, not raised
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": str(exc),
                            "is_error": True,
                        }
                    )

            messages.append({"role": "user", "content": tool_results})

            if submit_input is not None:
                break

            if tool_call_count >= MAX_TOOL_CALLS or total_tool_call_count >= MAX_TOTAL_TOOL_CALLS:
                if forced_once:
                    break
                forced_once = True
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Tool-call limit reached (successful "
                            f"{tool_call_count}/{MAX_TOOL_CALLS}, total attempts "
                            f"{total_tool_call_count}/{MAX_TOTAL_TOOL_CALLS}). "
                            "Call submit_whatif_result now with your best current conclusion."
                        ),
                    }
                )

        if submit_input is None:
            submit_input = {
                "executed": False,
                "action_taken": "Could not conclude within the available tool-call budget.",
                "baseline_metric": None,
                "new_metric": None,
                "delta": None,
                "narrative": "",
            }
        else:
            submit_input.pop("hypothesis", None)

        _normalize_metrics(submit_input)

        return WhatIfResult(
            dataset_id=dataset_id,
            problem_type=problem_type,
            target=target,
            hypothesis=hypothesis,
            **submit_input,
        )
