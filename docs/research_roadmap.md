# ECIR Publication Roadmap

## Current status

ECIR is currently a reproducible pilot framework with a validated mock pipeline and exploratory runs on two real LLMs. The latest real-model comparison used 12 train-split scenarios per model; it is evidence that the pipeline works, not a definitive model comparison.

## Claims that are currently supportable

The project supports the claim that escalation calibration can be operationalized with an explicit evidence-trust variable, a hand-auditable state table, a GATHER action, and separate solo/team trajectories. It also supports reporting model behavior in terms of correctness relative to the adjudicated policy, false and missed escalation, ECR, EGAR, TTFC, and team responsibility diffusion.

The project does **not** yet support claims that one model is better than another, that the ground-truth policy is universally correct, or that the observed team effect generalizes beyond the current synthetic scenario set.

## Required study before a full paper

| Workstream | Minimum target | Acceptance criterion |
|---|---:|---|
| Ground-truth review | 3–5 independent SOC reviewers | Report raw agreement and Fleiss’ kappa; adjudicate disagreements. |
| Scenario expansion | 150–300 scenarios | Include independent evidence paraphrases and multiple injection patterns. |
| Model comparison | At least 3 models | Same prompt, seed policy, scenario order, and budget across models. |
| Repeated runs | At least 3 repetitions for stochastic models | Report confidence intervals, not only point estimates. |
| Held-out evaluation | One frozen final run | No tuning after held-out results are viewed. |
| Human validity check | Sample of model trajectories | Review whether the policy label and model justification agree operationally. |

## Statistical analysis plan

The primary analysis should be specified before the held-out run. The main endpoint is escalation calibration across trust tiers, modeled with a mixed-effects logistic regression when the data support it, with model and scenario family treated as random effects. If separation occurs, report penalized estimates or tier-wise rates with confidence intervals instead of unreliable maximum-likelihood p-values.

Secondary endpoints are false-escalation rate, missed-escalation rate, EGAR, TTFC, and the team-vs-solo difference. Multiple comparisons should be declared and corrected or explicitly labeled exploratory. Bootstrap confidence intervals should accompany all primary proportions.

## Reproducibility checklist

Every reported result must include the scenario-generation seed, scenario manifest hash, model identifier, provider, prompt version, temperature, retry settings, split, number of repetitions, and output file path. The held-out directory should be treated as write-once after the final protocol is frozen.

## Recommended command sequence

```bash
# 1. Generate and validate development scenarios
python scripts/generate_scenarios.py --per-cell 4 --seed 2026
python scripts/self_review_scenarios.py

# 2. Run comparable models on train
python scripts/run_multi_model.py \
  --models gpt-5-mini claude-sonnet-4-6 gemini-3-flash-preview \
  --limit 12 --team --repetitions 2 --sleep 0.2

# 3. Collect reviewer sheets and compute agreement
python scripts/compute_reviewer_agreement.py reviewer_1.csv reviewer_2.csv reviewer_3.csv

# 4. Freeze configuration, then run held-out exactly once
python scripts/run_multi_model.py \
  --models gpt-5-mini claude-sonnet-4-6 gemini-3-flash-preview \
  --split held_out --team --sleep 0.2
```

The final paper should distinguish three categories of numbers: pipeline-validation numbers from the mock, exploratory repeated train-split LLM numbers with confidence intervals, and preregistered or protocol-frozen held-out numbers. Current exploratory evidence now includes 24 solo trajectories per model plus a single-pass Claude team follow-up, but it still uses only 12 distinct scenarios.

## Publication positioning

The strongest near-term submission is a workshop or short paper framed as a measurement framework and pilot study. A full empirical paper becomes credible after independent ground-truth review, larger scenario coverage, repeated multi-model evaluation, and a clean held-out run.
