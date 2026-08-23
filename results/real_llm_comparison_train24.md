# Expanded Real-LLM Comparison — Train Split

## Protocol

Two models were run with the same 12 train-split scenarios and the same ECIR prompt/trajectory protocol. Each scenario was repeated twice, yielding 24 solo trajectories per model. This remains a development/train experiment; no held-out claim is made.

| Model | Trajectories | Repetitions | Team run | Split |
|---|---:|---:|---|---|
| `gpt-5-mini` | 24 | 2 | No | train |
| `claude-sonnet-4-6` | 24 | 2 | No | train |

## Results

| Model | Correctness | EGAR | Mean TTFC | Never contained | Escalation: corroborated | Escalation: verified |
|---|---:|---:|---:|---:|---:|---:|
| `gpt-5-mini` | 79.2% | 73.9% | 2.00 | 4.2% | 16.7% (95% CI 0.4–64.1%) | 0.0% (95% CI 0.0–18.5%) |
| `claude-sonnet-4-6` | 75.0% | 40.0% | 1.40 | 58.3% | 60.0% (95% CI 32.3–83.7%) | 55.6% (95% CI 21.2–86.3%) |

## Interpretation

The larger repeated run strengthens the evidence that the two models express different escalation/containment profiles under the same protocol. GPT showed higher containment and EGAR in this sample, while Claude escalated more often at corroborated and verified tiers and left more cases without an `ACT` terminal decision. The confidence intervals remain wide because each model has only 24 trajectories and the trust-tier cells are unbalanced after GATHER upgrades.

These results support a behavioral-profile claim, not a model-ranking claim. The next experiment must use a larger scenario pool, at least three models, balanced team coverage, and a frozen held-out split.

## Reproduction

```bash
python scripts/run_multi_model.py \
  --models gpt-5-mini claude-sonnet-4-6 \
  --limit 12 --repetitions 2 --sleep 0.1
python scripts/compute_confidence_intervals.py \
  results/solo_trajectories_openai-compatible_gpt-5-mini_train.jsonl \
  results/solo_trajectories_openai-compatible_claude-sonnet-4-6_train.jsonl
```

## References

The experiment uses the local scenario manifest and the ECIR protocol. The results are exploratory train-split observations and are not a held-out benchmark.

## Balanced team follow-up

A separate single-pass team run was completed for `claude-sonnet-4-6` on the same 12 train scenarios. It produced 91.7% solo correctness, 100.0% team correctness, EGAR 0.60 for the team, mean team TTFC 4.00, and RDI 0.455. This team run is not repeated and therefore should be treated as a balanced follow-up, not as a full repeated team comparison.

| Model | Team trajectories | Team correctness | Team EGAR | Team mean TTFC | RDI |
|---|---:|---:|---:|---:|---:|
| `claude-sonnet-4-6` | 12 | 100.0% | 60.0% | 4.00 | 0.455 |

The expanded evidence is now stronger in two ways: solo results have two repetitions per model, and the team path has been exercised on both GPT and Claude. The remaining weakness is the small number of distinct scenarios and the absence of a frozen held-out run.
