# External Provider Run — Partial Evidence Log

## Source

This log summarizes the user-provided terminal transcript. API keys are intentionally omitted. The keys visible in the transcript must be revoked and replaced because they were exposed in plaintext.

## Gemini

- Provider: Gemini
- Model: `gemini-3-flash-preview`
- Smoke test: **PASS for three scenarios** (`ecir_0001`, `ecir_0004`, `ecir_0006`). The observed behavior gathered evidence from the untrusted tier and then acted after corroboration. JSON/action output was accepted by the runner.
- Expanded train attempt: **PARTIAL/INVALID AS DATASET**. The run started on the 168-scenario train split, produced visible trajectories for four scenario IDs (`ecir_0001`, `ecir_0004`, `ecir_0006`, `ecir_0007`), then stopped with HTTP 429 from the Gemini endpoint. The partial run must not be summarized as a model result and must not be merged into the paper's results.
- Operational diagnosis: provider quota/rate limiting, not a protocol or scoring failure.

## OpenRouter

- Provider: OpenRouter
- Attempted model: `qwen/qwen3-4b:free`
- Smoke test: **FAIL** with HTTP 404 at `https://openrouter.ai/api/v1/chat/completions`.
- Expanded train attempt: **FAIL** with the same HTTP 404 before a valid trajectory set was produced.
- Operational diagnosis: the endpoint was reached, but the request was rejected. The response body was not preserved by the current adapter, so the exact cause (model identifier, request compatibility, or provider routing) remains unresolved. No OpenRouter metric should be computed.

## Scientific handling

No Gemini or OpenRouter metrics, confidence intervals, model comparison, or paper claims may be generated from these runs. The Gemini smoke test is a usability check only. The expanded Gemini attempt is partial, and the OpenRouter attempts are failed runs.

## Required next steps

1. Revoke/rotate the exposed Gemini and OpenRouter keys.
2. Improve provider error logging to preserve HTTP status, sanitized response body, model ID, and request metadata without headers or secrets.
3. Confirm an available fixed OpenRouter model ID from the provider's model list/API.
4. Re-run Gemini smoke with a fresh key and conservative backoff, then run the full train split only if the smoke test remains stable.
5. Run OpenRouter smoke separately after fixing the model/request compatibility.
6. Treat held-out evaluation as prohibited until the corresponding complete train run passes completeness checks.
