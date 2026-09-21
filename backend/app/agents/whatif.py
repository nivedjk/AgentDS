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
``run_training(..., narrate_result=False)`` (a param that didn't exist yet
when the probe was built) to avoid a redundant narration round-trip - the
terminal ``submit_whatif_result`` narrative already supersedes it (see
``docs/superpowers/specs/2026-09-17-whatif-agent-design.md`` section 7).

Mirrors Module 1/2's structure: deterministic Python functions as the real
tool implementations, exposed to the LLM as ``TOOL_DEFINITIONS``, plus a
terminal ``submit_whatif_result`` tool (Pydantic-validated via
``SubmitWhatIfInput``) that ends the loop.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

MODEL = "claude-sonnet-5"
MAX_TOOL_CALLS = 6  # spec section 4 - does not count get_pipeline_state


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
