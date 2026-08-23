# GPT Number Reconciliation Audit

## Finding

The apparent discrepancy is caused by two different completed GPT-5-mini development runs, not by one JSON artifact changing under the same run.

| Artifact | Raw trajectories | Split | Coverage | Correctness | EGAR | Never contained | Status |
|---|---:|---|---:|---:|---:|---:|---|
| `results/summary_openai-compatible_gpt-5-mini_train.json` | `solo_trajectories_openai-compatible_gpt-5-mini_train.jsonl` | train | 24 trajectories over 12 scenarios, two repetitions | 79.17% | 73.91% | 4.17% | historical run |
| `results/summary_openai-compatible_gpt-5-mini_train_r1.json` | `solo_trajectories_openai-compatible_gpt-5-mini_train_r1.jsonl` | train | 50 trajectories over 50 unique scenarios | 86.00% | 64.58% | 4.00% | current completed run |

## Protocol and scoring comparison

Both runs use the same stored ECIR summary schema, the same train split, the same terminal action vocabulary, and the same current metric implementation. They differ in coverage and execution batch: the historical run is a 12-scenario repeated development slice, whereas `r1` is a later 50-scenario development run. The current raw files contain 24 and 50 records respectively, and the `r1` file contains 50 unique scenario IDs.

The repository does not contain a historical code commit or serialized scoring-version identifier that would prove byte-for-byte equality of the scoring implementation at both execution times. Therefore the audit does not claim stronger provenance than the stored artifacts support. Under the present code and summary schema, both files are internally coherent; they are not interchangeable because their scenario sets and coverage differ.

## Authoritative choice

The final manuscript uses the later completed `r1` artifact as the current GPT development result because it has the larger verified coverage and a dedicated raw JSONL plus summary JSON. It reports 86.0% correctness, 64.6% EGAR, 1.875 mean TTFC, 4.0% never-contained, ECR 0.0, and Pre-Gather Escalation Rate 0.0. The older 24-trajectory artifact remains in the release as a historical comparison and is used only where a historical confidence-interval artifact explicitly points to it.

No number from the historical 24-trajectory run is silently relabeled as a result of the 50-scenario run. The paper and figures now state the coverage beside the model/run identity.

## Claude cross-check

The authoritative Claude summary `results/summary_openai-compatible_claude-sonnet-4-6_train.json` records untrusted escalation 0.60, corroborated escalation 0.80, and verified escalation 0.00. A preliminary claim of 55.6% verified-tier escalation is not supported by that summary and is excluded from the manuscript.

## Reproduction commands

```bash
python3 scripts/run_pilot_real.py \
  --provider openai-compatible \
  --model gpt-5-mini \
  --split train \
  --limit 50 \
  --sleep 0.5 \
  --checkpoint results/checkpoints/proxy_gpt5mini_train50.json

python3 scripts/compute_confidence_intervals.py \
  results/solo_trajectories_openai-compatible_gpt-5-mini_train_r1.jsonl
```
