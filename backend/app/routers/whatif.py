"""What-If Agent endpoints.

POST /datasets/{dataset_id}/whatif — agentic hypothesis interpretation and
execution via an LLM tool-use loop. Provider-gated: 503 if the configured
provider isn't reachable right now (spec section 4 — deliberately not
Module 5's never-gated pattern, since NL interpretation has no
deterministic fallback). 404 unknown dataset; 422 if no training report
exists yet (nothing to reason about or compare against).

If WhatIfAgent.run() raises anything unexpected after the preflight checks
above have passed (e.g. a live LLMUnavailableError mid-loop, or a
ValidationError building the result), it is caught here rather than left
to surface as an unhandled 500 with a raw traceback — mid-loop provider
failures become 503, everything else becomes 422.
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

    try:
        result = agent.run(df, dataset_id, body.hypothesis, understanding, cleaning, training, recommendation)
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:  # noqa: BLE001 - never let an unexpected agent failure leak a raw traceback
        raise HTTPException(status_code=422, detail=f"What-If analysis failed: {exc}")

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
