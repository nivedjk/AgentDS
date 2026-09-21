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
