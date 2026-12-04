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
  const [elapsed, setElapsed] = useState(0);

  // A hypothesis really re-runs cleaning/training, so it takes 1-3 minutes
  // on a local model: show a ticking clock so the wait reads as work, not a hang.
  useEffect(() => {
    if (!running) return;
    const started = Date.now();
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => clearInterval(timer);
  }, [running]);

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
    setElapsed(0);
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

      {running && (
        <p className="text-sm text-fg-muted" role="status" aria-live="polite">
          Running for real: reading the pipeline, then re-running cleaning or
          retraining if the hypothesis calls for it…{" "}
          <span className="font-mono text-fg" data-mono>
            {elapsed}s
          </span>
          <span className="text-fg-subtle"> (usually 1–3 min on the local model)</span>
        </p>
      )}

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
              <span className="text-fg-subtle">{fmt(result.baseline_metric)}</span>
              <span className="text-fg-subtle">→</span>
              <span className="text-fg">{fmt(result.new_metric)}</span>
              {result.delta != null && (
                <span className={result.delta >= 0 ? "text-ok" : "text-danger"}>
                  ({result.delta >= 0 ? "+" : ""}
                  {fmt(result.delta)})
                </span>
              )}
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

/** Metrics arrive as raw floats (e.g. -0.025661999999999963); show 3 decimals. */
function fmt(v: number | null | undefined): string {
  return v == null ? "—" : v.toFixed(3);
}
