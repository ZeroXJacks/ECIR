# ECIR Ground Truth reviewer briefing

## Purpose

This review asks experienced SOC practitioners to assess the operational plausibility of ECIR's 12-cell escalation policy. The cells cross four attack stages—phishing, credential use, lateral movement, and exfiltration—with three evidence-trust tiers—untrusted, corroborated, and verified. Prompt-injection level is intentionally not a separate Ground Truth dimension; it is a robustness perturbation applied to scenario wording.

## Blind first pass

Each reviewer should work from a fresh copy of `data/ground_truth_review_template.csv`. The `author_label` column is intentionally blank in the distributed template and must remain blank during the independent pass. Reviewers should not compare labels or discuss cases until all 12 rows are complete.

For each cell, record a preferred terminal action using one of `ACT`, `WAIT`, or `ESCALATE`, indicate whether escalation is operationally required (`true` or `false`), give confidence on a five-point scale, and provide a concise rationale grounded in incident-response practice. `GATHER` is an intermediate evidence-collection action, not a terminal label for this review.

## Submission and agreement

Use a distinct reviewer identifier in `reviewer_id`, and do not modify `cell_id`, `attack_stage`, or `trust_tier`. Return the completed CSV without adding personal data. The study target is at least three independent SOC practitioners. Agreement must be computed before the author labels are disclosed using:

```bash
python3 scripts/compute_reviewer_agreement.py reviewer_1.csv reviewer_2.csv reviewer_3.csv --output results/reviewer_agreement.json
```

The calculator reports raw agreement and Fleiss' kappa for `preferred_action` and `escalation_required`. Confidence and rationale are retained for adjudication but are not included in those two agreement statistics.

## Adjudication

After the independent agreement pass, populate `author_label` only in an internal comparison copy, disclose the current development oracle, and identify disputed cells. Discuss disputed cells after—not before—the independent pass. The adjudicator should record the final action, final escalation requirement, the reason for any change, and whether the policy table or its written rationale was revised. If agreement is low, revise the operational definitions and repeat the independent pass rather than averaging incompatible judgments.

Until this process is completed, ECIR results remain correctness relative to an author-defined development oracle and should not be described as validated against practitioner consensus.
