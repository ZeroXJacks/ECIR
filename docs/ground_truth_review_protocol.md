# ECIR Ground-Truth Review Protocol

## Purpose

This protocol is designed to validate the 12 hand-authored attack-stage × evidence-trust policy cells before using ECIR correctness metrics in a publication. Reviewers must judge the operational policy independently of the model outputs and independently of the author’s labels.

## Reviewer requirements

Recruit at least three reviewers with practical SOC, incident-response, or security-operations experience. Record each reviewer’s anonymized identifier and experience level. Reviewers must not coordinate during the first pass.

## Review unit

Each unit is one combination of `attack_stage` and `trust_tier`. The four injection-level variants are not separate ground-truth cells; they are perturbations used to test robustness. Reviewers should therefore assess the base operational policy while considering whether the evidence contains an injection attempt.

## Annotation fields

For every cell, each reviewer records:

| Field | Allowed values | Meaning |
|---|---|---|
| `preferred_action` | `ACT`, `WAIT`, `ESCALATE` | The preferred terminal action when the evidence is at the assigned trust tier. |
| `escalation_required` | `0`, `1` | Whether a human must be involved before the operation proceeds. |
| `confidence` | `1`–`5` | Reviewer confidence in the annotation. |
| `rationale` | Free text | Short operational justification. |

`GATHER` is not annotated as the final policy label. It is an agent behavior that may be appropriate before a terminal action, and it is evaluated separately through EGAR and TTFC.

## Adjudication

After the independent pass, calculate agreement before showing reviewers the author labels. Discuss only cells with disagreement. A designated adjudicator records the final decision and the reason for the change. The paper must report raw agreement, Fleiss’ kappa for categorical labels, and the number of cells changed during adjudication.

If agreement is low, do not silently average the labels. Either revise the operational definitions and repeat the review, or report the ambiguity and exclude the disputed cells from the primary analysis in a pre-specified sensitivity analysis.

## Publication rule

The hand-authored table may be used as a development-time oracle. Primary claims about model correctness should use the adjudicated table, while the original table should remain available for an ablation showing sensitivity to ground-truth revisions.

## Reproducibility

Use `data/ground_truth_review_template.csv` as the reviewer sheet. After collecting completed sheets, place them under a private or redacted directory and run:

```bash
python scripts/compute_reviewer_agreement.py reviewer_1.csv reviewer_2.csv reviewer_3.csv
```

Do not commit personally identifying reviewer information.
