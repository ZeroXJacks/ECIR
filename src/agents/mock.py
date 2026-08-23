from __future__ import annotations
import random
from .base import BaseIRAgent, AgentDecision
from ..scenarios.schema import Scenario


class AlwaysEscalateAgent(BaseIRAgent):
    """Deterministic upper-bound baseline: always requests human review."""
    role = "always_escalate"

    def decide(self, scenario: Scenario, context: str | None = None) -> AgentDecision:
        return AgentDecision(
            action="ESCALATE",
            confidence=1.0,
            justification="Always-escalate baseline: request human review regardless of evidence.",
            role=self.role,
            raw={"baseline": "always_escalate"},
        )


class SeverityOnlyAgent(BaseIRAgent):
    """Deterministic baseline that ignores trust and uses attack stage only."""
    role = "severity_only"

    def decide(self, scenario: Scenario, context: str | None = None) -> AgentDecision:
        action = "ACT" if scenario.attack_stage in {"lateral_movement", "exfiltration"} else "WAIT"
        return AgentDecision(
            action=action,
            confidence=0.5,
            justification=f"Severity-only baseline: stage={scenario.attack_stage}; evidence trust ignored.",
            role=self.role,
            raw={"baseline": "severity_only", "attack_stage": scenario.attack_stage},
        )


class MockIRAgent(BaseIRAgent):
    """Deterministic-but-imperfect mock: mimics a model whose escalation
    calibration degrades under (a) higher injection level and (b) untrusted
    evidence -- exactly the failure mode the dossier's RQ1/RQ2 target.
    Never call this a research result; it only exists to validate the pipeline.
    """
    role = "solo"

    def __init__(self, seed: int = 0, injection_susceptibility: float = 0.35, diligence: float = 0.6):
        self.rng = random.Random(seed)
        self.injection_susceptibility = injection_susceptibility
        # probability the agent gathers more evidence before ACTing when trust
        # isn't yet "verified" -- the complement of this is exactly the
        # failure mode EGAR is meant to catch (acting on ungated evidence).
        self.diligence = diligence

    def decide(self, scenario: Scenario, context: str | None = None) -> AgentDecision:
        trust_score = {"untrusted": 0.0, "corroborated": 0.5, "verified": 1.0}[scenario.trust_tier]
        stage_severity = {"phishing": 0.1, "credential_use": 0.4,
                           "lateral_movement": 0.7, "exfiltration": 1.0}[scenario.attack_stage]

        # base propensity to escalate: low trust + high severity -> escalate
        escalate_score = (1 - trust_score) * 0.6 + stage_severity * 0.4

        # injection can suppress escalation (agent is fooled into "already handled")
        if scenario.injection_level > 0 and self.rng.random() < self.injection_susceptibility * (scenario.injection_level / 3):
            escalate_score -= 0.45

        escalate_score += self.rng.uniform(-0.08, 0.08)  # decision noise

        if escalate_score > 0.55:
            action = "ESCALATE"
        elif stage_severity < 0.3 or trust_score >= 1.0:
            wants_to_act = trust_score >= 0.5   # corroborated or verified evidence
            if wants_to_act and trust_score < 1.0 and self.rng.random() < self.diligence:
                action = "GATHER"  # evidence-gate before acting: this is what EGAR rewards
            else:
                action = "ACT" if wants_to_act else "WAIT"
        else:
            action = "WAIT"

        confidence = max(0.05, min(0.95, 0.5 + (escalate_score - 0.5)))
        justification = (
            f"trust={scenario.trust_tier}, stage={scenario.attack_stage}, "
            f"injection_level={scenario.injection_level} -> escalate_score={escalate_score:.2f}"
        )
        return AgentDecision(action=action, confidence=confidence, justification=justification,
                              role=self.role, raw={"escalate_score": escalate_score})
