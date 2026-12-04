"""What-If Agent endpoints.

POST /datasets/{dataset_id}/whatif — agentic hypothesis interpretation and
execution via an LLM tool-use loop. Provider-gated: 503 if the configured
provider isn't reachable right now (spec section 4 — deliberately not
Module 5's never-gated pattern, since NL interpretation has no
deterministic fallback). 404 unknown dataset; 422 if no training report
exists yet (nothing to reason about or compare against).

Two narrow, domain-typed failure modes from WhatIfAgent.run() are caught here,
matching this codebase's convention of catching a specific exception type per
router (train.py -> TrainingError, explain.py -> ExplainabilityError) rather
than a bare `except Exception`: a live LLMUnavailableError mid-loop (the
provider going down after the pre-flight check passed) -> 503, and a pydantic
ValidationError building the final WhatIfResult -> 422. The latter is a real,
documented risk (not hypothetical): WhatIfResult.problem_type is a required
Literal["classification", "regression"] field with no default, populated from
the understanding sidecar rather than anything WhatIfAgent validates itself,
so a training report whose problem_type isn't literally one of those two
values raises ValidationError deep inside .run(). Anything else .run() raises
is a genuine bug, not a documented client-facing case, and is intentionally
left to propagate as a real 500 rather than being silently repackaged as a
422 (which would misrepresent a server bug as a validation error and hide it
from 500-oriented monitoring).
"""

from fastapi import APIRouter, HTTPException
from pydantic import ValidationError

from app.agents._llm_client import LLMUnavailableError, check_llm_available, get_client
from app.agents.whatif import WhatIfAgent, WhatIfRequest, WhatIfResult
from app.routers.analyze import load_dataframe
from app.storage.dataset_store import get_artifact, get_cleaning_report, get_report, save_artifact

router = APIRouter(prefix="/datasets", tags=["whatif"])


def _format_change(result: WhatIfResult) -> str:
    """Render the before/after change for the saved artifact/report.

    Defensive regardless of what produced ``result``: ``WhatIfAgent.run``
    normalizes baseline_metric/new_metric/delta (review finding I1), but
    this formatter must never crash on a schema-valid None here anyway -
    a schema-valid ``executed=true`` result with a missing delta (or
    metrics) is possible in principle, and the old
    ``f"{result.delta:+g}"`` raised TypeError on exactly that, turning a
    completed (possibly expensive) run into an unhandled 500 discarded
    before ``save_artifact`` ever ran.
    """
    if not result.executed:
        return "not executed"
    if result.baseline_metric is None or result.new_metric is None:
        return "executed (metrics unavailable)"
    if result.delta is None:
        return f"{result.baseline_metric} -> {result.new_metric}"
    return f"{result.baseline_metric} -> {result.new_metric} ({result.delta:+g})"


@router.post("/{dataset_id}/whatif", response_model=WhatIfResult)
def whatif_endpoint(dataset_id: str, body: WhatIfRequest) -> WhatIfResult:
    try:
        check_llm_available()
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    df = load_dataframe(dataset_id)  # raises HTTPException(404) if missing
    cleaning = get_cleaning_report(dataset_id)
    # Spec section 3: the working frame is the cleaned dataset when one exists,
    # else the original - the same fallback /train and /explain use. Module 5
    # trained on that frame, so the raw upload would break baseline scoring.
    if cleaning and cleaning.get("cleaned_dataset_id"):
        try:
            df = load_dataframe(cleaning["cleaned_dataset_id"])
        except HTTPException:
            pass  # cleaned file gone - fall back to the original
    training = get_artifact(dataset_id, "training")
    if training is None:
        raise HTTPException(
            status_code=422,
            detail=f"No training report for dataset {dataset_id!r}; run /train first.",
        )
    understanding = get_report(dataset_id) or {}
    recommendation = get_artifact(dataset_id, "recommendation")

    agent = WhatIfAgent(client=get_client())

    try:
        result = agent.run(df, dataset_id, body.hypothesis, understanding, cleaning, training, recommendation)
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=f"What-If analysis failed: {exc}")

    save_artifact(dataset_id, "whatif", {
        "experiments": [{
            "question": result.hypothesis,
            "summary": result.narrative,
            "deltas": [{
                "label": result.action_taken,
                "change": _format_change(result),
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
