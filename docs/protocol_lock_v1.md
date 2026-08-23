# ECIR Protocol Lock v1

## Scope

This lock records the configuration for the final development-to-held-out transition after expanding the scenario manifest. It is intended to prevent further tuning against held-out outputs.

## Frozen configuration

| Field | Value |
|---|---|
| Scenario count | 240 |
| Train / held-out | 168 / 72 |
| Scenario seed | 2026 |
| Per stage × trust × injection cell | 5 |
| Held-out fraction | 0.30 |
| Terminal actions | ACT, WAIT, ESCALATE |
| Intermediate action | GATHER |
| Primary metrics | decision correctness, false/missed escalation, ECR, EGAR, TTFC, RDI |
| Confidence intervals | Exact Clopper–Pearson for binomial rates |
| External model expansion | Blocked in this session; no new model claim is made |

## Interpretation rule

The 72 held-out scenarios are run once after this file is recorded. Their results are descriptive pipeline evidence for the deterministic mock and must not be mixed with the exploratory real-model train results. Real-model held-out evaluation remains pending and requires an available provider, fixed model identifiers, and a new release record.

## External validity boundary

The Ground Truth table remains a development oracle until independent SOC reviewers complete the 12-cell review and adjudication. This lock does not convert the oracle into an externally validated standard.
