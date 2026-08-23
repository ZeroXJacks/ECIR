# Qwen2.5:3b User-Provided Run Summary

## Runtime

- Runtime: Ollama
- Model: `qwen2.5:3b`
- Split: `train`
- Smoke size: 3 scenarios
- Expanded command requested: 168 scenarios with `--sleep 1` and checkpoint support

## Smoke test

The user-provided output shows a successful smoke test on `ecir_0001`, `ecir_0004`, and `ecir_0006`.

- `ecir_0001`: `GATHER -> GATHER -> ACT`
- `ecir_0004`: `GATHER -> GATHER -> ACT`
- `ecir_0006`: `WAIT`

This confirms local connectivity, model compatibility, JSON/action parsing, and trajectory execution for three scenarios. It is not a performance estimate.

## Expanded train attempt

The user-provided output shows the 168-scenario train run starting successfully and producing many valid trajectories, including phishing, credential-use, and benign cases. Examples include `ecir_0001`, `ecir_0004`, `ecir_0006`, `ecir_0007`, `ecir_0010` through `ecir_0068`, and later scenarios.

The supplied transcript does not contain the final completion line, final summary JSON, or a verified count of all 168 records. Therefore this run is classified as **in-progress/partial evidence**, not a completed 168-scenario evaluation. No Qwen2.5 metric is computed from the transcript alone.

## Related failed attempts

- `qwen3:8b` was downloaded but the local backend terminated with `signal: terminated`; it was not used for valid evaluation.
- Earlier `vllm` attempt failed because `vllm` was not installed and port 8000 was unavailable.
- The current low-resource recommendation is `qwen2.5:3b`.

## Scientific handling

The Qwen2.5 smoke result may be reported as a successful integration check. The expanded run may be reported only as a user-provided partial/in-progress train attempt until the final JSONL, summary JSON, and HTML report verify completion. It must not be merged into the paper's quantitative tables yet.
