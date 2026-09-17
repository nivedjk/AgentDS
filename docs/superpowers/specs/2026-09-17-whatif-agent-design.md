# Module 8 — What-If Agent — Design Spec (v2)

Status: draft, awaiting review.
Supersedes: an earlier draft of the same name (a "manual scenario / slider"
design — edit feature values on one row, get an instant prediction). That
design was proposed and explicitly rejected twice. This spec is not a
revision of it; it is a different capability, built from the design worked
through directly in chat.

## 1. Summary

The What-If agent takes a **natural-language hypothesis** ("what if I
dropped tenure_months", "what if I tried Random Forest instead"),
**interprets** it, decides what real pipeline change it maps to, **actually
executes that change** against the real dataset and real training
pipeline, and reports a **genuine before/after metric diff**. It is not a
form, not a slider, not a single-row prediction sandbox — it re-runs real
Module 2 / Module 5 logic and compares real numbers. When a hypothesis
doesn't map to anything the pipeline can actually do, the agent says so
plainly (`executed=false` + a reason) rather than fabricating a result.

Like Modules 1 and 2, this is an **agentic tool-use loop** — the LLM
decides which tool to call, in what order, and when to conclude — not a
single narration call over already-computed facts (unlike Modules 3/4/6/7),
and not a deterministic pipeline with optional narration (unlike Module 5).

## 2. Core capability, restated precisely

1. User submits a hypothesis as free text.
2. The agent reads current pipeline state (read-only).
3. It decides: is this executable with the tools available?
   - If yes: executes the real change (a cleaning transform, or a retrain -
     possibly with a specific candidate model), reads the real resulting
     metric, and reports baseline vs. new, with a delta.
   - If no: reports `executed=false` and a plain-language reason. It never
     invents a plausible-sounding result for something it didn't do.
4. The result is cached (latest-wins - see §6) and appears in the Final
   Report's existing "What-If Analysis" section.

## 3. Tools

Defined in the new `app/agents/whatif.py`, following Modules 1/2's pattern:
deterministic Python functions as the real implementations, exposed to the
LLM as tool definitions, plus one terminal tool that ends the loop.

### `get_pipeline_state()` — read-only, does not count against the loop cap

Mirrors Module 1/2's "inspect is free, mutation is capped" convention
(`inspect_column` doesn't count against Module 2's action budget either).
Reads existing sidecars only - no computation, no LLM, no pipeline run.
Returns:

- Current cleaning state: whether a `cleaned_dataset_id` exists, and (from
  the `cleaning` sidecar) the ordered step log so far.
- Current best model, its `primary_metric` name, and its score - from the
  `training` sidecar.
- `problem_type` and `target` - from the `understanding`/`training`
  sidecars.

This is the agent's grounding step before deciding whether/how to act -
the system prompt requires calling it first, the same way Module 1's
prompt expects duplicate/correlation checks before concluding.

### `rerun_cleaning_step(column, action, **params)` — mutating, counts against the cap

Calls Module 2's real transform functions **directly** -
`apply_impute`, `apply_drop_column`, `apply_remove_duplicates`,
`apply_flag_outliers`, `apply_encode_column`, `apply_scale_column`
(`app/agents/cleaning.py`, verified present under those exact names) - on
the dataset's *current* working frame (the existing `cleaned_dataset_id`'s
data if one exists, else the original). It does **not** re-invoke
`CleaningAgent.run()`'s own investigate-everything agentic loop.

This is a deliberate speed decision, not a shortcut taken for its own
sake: Cleaning's full agentic loop averaged **~624s** in testing (open-
ended investigation across up to 25 mutating actions). Applying one
already-named, specific transform directly is fast and fully
deterministic - appropriate here because the *hypothesis itself* already
specifies the action (e.g. "drop tenure_months"); there is nothing left to
investigate.

Returns a new `cleaned_dataset_id` (the original dataset is still never
mutated - consistent with the rest of the app) plus a before/after summary
for that one column (shape or missing-count change, matching what each
`apply_*` function already returns).

Column-name and action validation follow Module 2's existing pattern:
an invalid column or action name comes back as a tool error fed to the
agent, not a 500 - it can recover by asking again or concluding
`executed=false`.

### `retrain(dataset_id, candidate_model=None)` — mutating, counts against the cap

Calls Module 5's real `run_training(...)` directly.

- If `candidate_model` is `None`: retrains on the dataset's existing
  candidate set (from the cached `recommendation` sidecar if present, else
  `run_training`'s own default set per problem type - unchanged existing
  behavior).
- If `candidate_model` is given (the hypothesis named a specific model,
  e.g. "try Random Forest"): the tool builds a single-candidate
  recommendation-shaped dict via `recommendation.get_catalog_entry(problem_type,
  candidate_model)` (verified present, raises `KeyError` for an unknown
  name) and passes that as `run_training`'s `recommendation_dict` - so
  `run_training` itself needs **no changes** to support a single named
  candidate; the KeyError on an unrecognized model name becomes the same
  kind of recoverable tool error as an unrecognized cleaning column.

Calls `run_training(..., client=client, narrate_result=False)` - see §7 for
why.

### `submit_whatif_result(hypothesis, executed, action_taken, baseline_metric, new_metric, delta, narrative)` — terminal

Ends the loop. Payload is Pydantic-validated (`SubmitWhatIfResult`, §5)
before being accepted, same as Modules 1/2's `submit_report`/
`submit_cleaning_report`.

`executed=false` with a plain `action_taken` reason is the **correct,
honest** response when a hypothesis doesn't map to anything the pipeline
can do right now (e.g. "try SMOTE" - no module has resampling capability).
The agent must never invent a fake baseline/new/delta for an unexecuted
hypothesis; `baseline_metric`/`new_metric`/`delta` are `None` in that case.

## 4. Explicit scope boundaries

**Executable hypothesis types - exactly two, nothing else:**

1. Column-level cleaning changes, via `rerun_cleaning_step` (impute, drop,
   dedupe, outlier handling, encode, scale - whatever `apply_*` already
   supports in Module 2).
2. Model swaps / retrains, via `retrain` (existing candidate set, or one
   named model from the fixed catalog).

Anything else - resampling (SMOTE), feature engineering, changing the
train/test split ratio, swapping a scaler globally, hyperparameter tuning,
ensembling - **is not executable in this version**. This is stated here
deliberately so it does not creep back in during implementation: the
tools above are the complete action surface; there is no generic
"run arbitrary code" escape hatch.

**Provider-gated - a deliberate divergence from Module 5's pattern:**

`POST /datasets/{id}/whatif` requires a working LLM provider and returns
`503` via `check_llm_available()` if none is reachable, the same tier as
Modules 1/2/3/4/6/7. This is **not** Module 5's "never gated, narration
is optional" pattern, and that's intentional: Module 5 has a fully
deterministic path with narration as pure garnish, but here the *entire
first step* - interpreting open-ended natural language into an action -
has no deterministic fallback. There is nothing meaningful to do without
an LLM.

**Latest-wins caching, not a full experiment history:**

One cached `whatif` result per dataset, overwritten by each new
hypothesis - consistent with how every other module's sidecar already
behaves (re-running Training or Cleaning also overwrites their sidecar).
This is a real scope decision, not an oversight: a full experiment
history (every hypothesis ever tried, kept and comparable) is a
reasonable future direction, listed explicitly in §10 rather than silently
dropped.

**Loop cap: 6 total tool calls** (not counting `get_pipeline_state`, which
is free). Deliberately short, and for a different reason than Module 1's
cap: Module 1's 8-call cap is bounding *LLM round-trips*. Here, each
mutating call (`rerun_cleaning_step`, `retrain`) also triggers **real
pipeline compute** - a retrain can take on the order of a couple of
minutes depending on the dataset and candidate set - so the cap is
bounding real wall-clock work, not just conversation length. On budget
exhaustion: one forced-submit nudge (mirroring Module 1's "call
submit_report now" pattern), then a deterministic fallback
(`executed=false`, "could not conclude within the available budget") if it
still doesn't submit - the same fallback tier every other agentic loop in
this codebase already uses.

## 5. Data models (`app/agents/whatif.py`)

```python
class PipelineState(BaseModel):
    dataset_id: str
    problem_type: Literal["classification", "regression"] | None
    target: str | None
    has_cleaned_dataset: bool
    cleaning_steps_so_far: list[str]        # tool names, from the cleaning sidecar
    best_model: str | None
    primary_metric: str | None
    best_score: float | None

class CleaningStepResult(BaseModel):
    cleaned_dataset_id: str
    column: str
    action: str
    before: dict[str, Any]
    after: dict[str, Any]

class RetrainResult(BaseModel):
    dataset_id: str
    candidate_model: str | None
    best_model: str | None
    best_score: float | None
    primary_metric: str

class SubmitWhatIfInput(BaseModel):
    """Terminal tool payload schema."""
    hypothesis: str
    executed: bool
    action_taken: str
    baseline_metric: float | None = None
    new_metric: float | None = None
    delta: float | None = None
    narrative: str

class WhatIfResult(BaseModel):
    """What gets returned to the caller and persisted."""
    dataset_id: str
    hypothesis: str
    executed: bool
    action_taken: str
    baseline_metric: float | None
    new_metric: float | None
    delta: float | None
    narrative: str
```

`WhatIfRequest(BaseModel)`: `{hypothesis: str}` - the router's request body.

## 6. Persistence and report integration

**Correction from the earlier (rejected) spec:** that draft described
`render_whatif_section` as a permanent stub needing new implementation.
Re-checked directly against the current code - it is **not** a stub. It
already expects `artifact["experiments"]`, a **list** of
`{question, summary|narrative, deltas: [{label|feature, change|delta}]}`,
and already renders each as a `### {question}` block with a deltas table
(`app/agents/report.py`, `render_whatif_section`, verified present and
working today).

That shape maps directly onto `WhatIfResult` with no renderer changes
needed at all:

```python
save_artifact(dataset_id, "whatif", {
    "experiments": [{
        "question": result.hypothesis,
        "summary": result.narrative,
        "deltas": [{
            "label": result.action_taken if not result.executed
                     else f"{primary_metric} ({'executed' if result.executed else 'not executed'})",
            "change": "not executed" if not result.executed
                      else f"{result.baseline_metric} -> {result.new_metric} ({result.delta:+})",
        }],
    }],
})
```

Latest-wins (§4) means this list is always written as exactly one element,
overwriting the previous one - `render_whatif_section`'s loop already
tolerates any list length, so this satisfies it as-is. A full history
(§10) would only need to *stop truncating* this list to one element - the
renderer needs nothing further even then.

`UPSTREAM_KINDS` and `SECTION_ORDER` in `report.py` already list
`"whatif"` (reserved in advance, confirmed present) - no change needed
there either.

## 7. Technical requirement: suppressing double narration in `retrain()`

Verified against the current code: `run_training`'s narration is gated
purely by `if client is not None:` (`app/agents/training.py`, ~line 679) -
there is no way today to pass a real client (for whatever `run_training`
might otherwise use it for) while suppressing its own `narrate()` call.

Passing `client=None` to fake "no provider" would be exactly the kind of
hack this spec should not leave implicit. Instead:

- Add an explicit `narrate_result: bool = True` parameter to
  `run_training(...)`. Default `True` preserves current behavior for
  every existing caller (the direct `/train` endpoint, the pipeline
  orchestrator) with zero change to them.
- Change the gate to `if client is not None and narrate_result:`.
- What-If's `retrain` tool calls
  `run_training(..., client=client, narrate_result=False)`.

Why it matters: `submit_whatif_result`'s own `narrative` is the
user-facing summary for this action - it already has strictly more
context (the hypothesis, the specific comparison) than Training's generic
leaderboard narration would. Calling `narrate()` twice for one retrain -
once inside `run_training`, once via the terminal tool - would be two full
LLM round-trips for a single user action, for a narration the second call
immediately supersedes. Pure wasted latency, avoided with one boolean.

## 8. Refactor to note for the implementation plan - not performed now

`app/agents/explainability.py`'s `run_explainability` has ~50 lines of
inline "load the best persisted pipeline, then reproduce the exact
train/test split `run_training` used" logic (verified present, lines
~198-260: loads `training_report`, resolves `best_model`/`candidates`/
`model_path`, `joblib.load`s the pipeline, re-derives `target`/
`feature_columns`/`problem_type`/`stratified`, then reruns
`train_test_split(..., test_size=TEST_SIZE, random_state=RANDOM_STATE,
stratify=y if classification and stratified)`).

`get_pipeline_state()` needs the identical capability: to report a
*freshly recomputed* baseline score for the current best model (loading
its persisted pipeline and reproducing its exact split), rather than
trusting whatever `best_score` happens to already be sitting in the
`training` sidecar. That keeps a "before vs. after" comparison honest even
if the cached number is stale for any reason - the same "facts come from
tool results, never from a stored assumption" principle the rest of this
codebase already follows.

The implementation plan should extract this into a shared helper (e.g.
`app/agents/_model_reuse.py`), used by both `explainability.py` and the
new `whatif.py`. **Not performed as part of this spec** - noting it here
so the plan doesn't rediscover it from scratch, and so `explainability.py`
isn't touched by a spec-writing pass.

## 9. Endpoints (`app/routers/whatif.py`)

| Method | Path | Gated? | Notes |
|---|---|---|---|
| POST | `/datasets/{id}/whatif` | Yes - `503` if provider unreachable | Body `{"hypothesis": "..."}`. Runs the agentic loop, returns `WhatIfResult`, caches it (§6). `404` unknown dataset; `422` if no training report exists yet (nothing to reason about or compare against). |
| GET | `/datasets/{id}/whatif` | No | Cached `WhatIfResult` (unwrapped from the `experiments[0]` sidecar shape), `404` if none yet. |

No `/schema` endpoint - unlike the rejected slider design, there is no
form to build from a schema. The only input is free text.

## 10. Explicitly out of scope (deferred, not forgotten)

- **Full experiment history** (§4, §6) - every hypothesis tried, kept and
  browsable/comparable, instead of latest-wins. The renderer already
  tolerates this if/when it's built (§6).
- **Automated counterfactual search** ("find the smallest change that
  flips this prediction") - a different capability from hypothesis
  execution; not part of this design at all.
- **Any executable hypothesis type beyond cleaning changes and model
  swaps** - resampling, feature engineering, split-ratio changes,
  hyperparameter tuning, scaler swaps. Each would need its own real tool
  wired to real code, same as `rerun_cleaning_step`/`retrain` are here -
  none of that exists yet and none should be implied by this spec.
- **Auto-running as part of the 7-stage pipeline.** Unlike the rejected
  design, there is no "default example" here - a hypothesis has to come
  from a person. This also matches the app's current direction: upload no
  longer auto-triggers anything (fixed this session), and every stage is
  now reached by an explicit action. What-If fits that same pattern
  naturally: purely on-demand, never auto-triggered, not one of the
  numbered `STAGE_KEYS`.

## 11. Frontend

- New `app/datasets/[id]/whatif/page.tsx`: a hypothesis text input, a
  submit action, and a result panel (executed vs. not, action taken,
  baseline -> new -> delta when executed, the narrative, or the plain
  refusal reason when not). Existing Direction A tokens/patterns - no new
  visual system.
- `lib/api.ts`: `runWhatIf(datasetId, hypothesis)` (POST) and
  `getWhatIf(datasetId)` (GET, cached-or-null) plus the TypeScript types
  mirroring §5.
- **Open integration question for the plan, not resolved here:** the
  dataset sidebar nav is currently built entirely from
  `PIPELINE_STAGES`, which conflates "is one of the 7 numbered pipeline
  stages" with "has a nav entry." Since What-If is deliberately *not* a
  numbered stage (§10), it needs a way to be reachable from the sidebar
  without being listed as "stage 8 of 7" or implying it's part of the
  linear pipeline. The plan should decide the concrete UI treatment (a
  separate nav section, a distinct entry point, etc.) - flagging the
  conflict here rather than silently picking one.

## 12. Testing requirement - a pre-implementation gate, not optional

**Before an implementation plan is written**, a scoped probe is needed -
same pattern as the existing `qwen3-module1-probe/` and
`qwen3-module2-probe/` (real tool schemas, real `qwen3:8b`, measuring
success/failure rates before any integration code is written) - testing
specifically:

1. **NL-hypothesis interpretation reliability.** Do varied real phrasings
   of the *same* executable hypothesis ("what if I dropped
   tenure_months" / "try removing the tenure column" / "what happens
   without tenure_months") reliably resolve to the correct tool call with
   the correct parameters?
2. **Correct refusal behavior.** Given genuinely unexecutable hypotheses
   (SMOTE, feature engineering, "make it more accurate somehow"), does the
   model correctly call `submit_whatif_result(executed=false, ...)` with
   an honest reason, rather than hallucinating a plausible-sounding
   executed result?

This is explicitly a **different, untested capability** from what the
existing two probes validated. Those probes tested structured tool
selection during *investigation* (Module 1: which stats to check next;
Module 2: which cleaning action to take next) - a model choosing among a
handful of well-scoped tools it's actively being walked through. This is
free-form natural-language understanding mapped onto a small, fixed
action space, *plus* a refusal case that has to be right - a genuinely
different failure mode (confident hallucination of an unexecuted result)
that neither prior probe exercised.

**Do not skip straight to `writing-plans` without this probe existing and
its results reviewed.** If the refusal behavior in particular isn't
reliable, the tool design in §3 (or the model choice) needs to change
before implementation, not after.

## 13. Files touched (draft, for the plan to confirm)

```
backend/app/agents/whatif.py                    (new)
backend/app/agents/_model_reuse.py               (new - extracted from explainability.py, per §8)
backend/app/agents/explainability.py             (refactor to use the shared helper, per §8 - not done now)
backend/app/agents/training.py                   (add narrate_result: bool = True, per §7)
backend/app/agents/cleaning.py                   (no change - apply_* functions already exist and are reused as-is)
backend/app/agents/recommendation.py             (no change - get_catalog_entry already exists and is reused as-is)
backend/app/agents/report.py                     (no change - render_whatif_section already expects this shape, per §6)
backend/app/routers/whatif.py                    (new)
backend/app/main.py                              (include_router(whatif.router))
backend/tests/test_whatif.py                     (new)
qwen3-whatif-probe/                              (new - the REQUIRED pre-implementation probe, per §12)
frontend/lib/api.ts                              (runWhatIf/getWhatIf + types)
frontend/app/datasets/[id]/whatif/page.tsx        (new)
frontend/(nav integration)                        (open question, per §11 - resolved in the plan)
```

## 14. Self-review

- **Placeholder scan:** no TBD/TODO; every open question (§11's nav
  integration) is stated as an explicit open question for the plan, not
  left implicit or silently assumed.
- **Internal consistency:** the report-integration finding in §6
  (renderer already built, expects a list) is verified against the
  current file, not assumed from the earlier draft - and it changes §13's
  files-touched list (`report.py`: no change, where the earlier draft
  said otherwise).
- **Scope check:** single cohesive spec, appropriately sized for one
  implementation plan - gated on §12's probe first, which is itself
  small and separate from the plan.
- **Ambiguity check:** every divergence from existing patterns (provider
  gating vs. Module 5, latest-wins vs. history, the loop-cap rationale)
  is stated with its reason, not left for the reader to infer.
- **Everything in the brief this was written from is present:** core
  capability (NL hypothesis -> real execution -> real diff, not sliders),
  all four tools with their real function names, all four scope
  boundaries, the `narrate_result` parameter, the `_model_reuse.py`
  refactor noted-not-performed, and the pre-implementation probe gate.
