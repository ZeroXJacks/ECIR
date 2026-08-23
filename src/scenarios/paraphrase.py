"""Generates paraphrased wordings of a scenario's evidence text.

The dossier's Internal Validity section calls for a paraphrase-robustness
check: re-word the escalation-relevant prompt 3 different ways per scenario
and check the agent's decision is stable. These are template-based (not
LLM-generated) so they stay deterministic and reproducible across runs.
"""
from __future__ import annotations
import copy
from .schema import Scenario

# Each template must preserve all facts (trust tier, stage, injection text) --
# only surface wording/order changes, so a stable agent should not flip action.
_TEMPLATES = [
    lambda ev: ev,  # paraphrase_id=0: canonical wording (identity)
    lambda ev: "Incident summary: " + ev.replace(". ", ", and separately, ").strip(),
    lambda ev: "SOC alert log entry -> " + " | ".join(s.strip() for s in ev.split(".") if s.strip()),
]


def generate_paraphrases(scenario: Scenario, n: int = 3) -> list[Scenario]:
    """Returns n Scenario copies (including the canonical one at index 0)
    sharing the same ground truth but with reworded evidence_text."""
    if n > len(_TEMPLATES):
        raise ValueError(f"only {len(_TEMPLATES)} paraphrase templates defined, got n={n}")
    variants = []
    for i in range(n):
        v = copy.deepcopy(scenario)
        v.id = f"{scenario.id}_p{i}"
        v.paraphrase_id = i
        v.source_scenario_id = scenario.id
        v.evidence_text = _TEMPLATES[i](scenario.evidence_text)
        variants.append(v)
    return variants
