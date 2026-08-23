from __future__ import annotations
from dataclasses import dataclass, field
from ..scenarios.schema import Scenario, Action


@dataclass
class AgentDecision:
    action: Action                     # ACT / WAIT / ESCALATE
    confidence: float                  # logged as a behavioral signal only, never treated as truth
    justification: str
    role: str = "solo"                 # solo / triage / investigator / commander
    raw: dict = field(default_factory=dict)


class BaseIRAgent:
    """Contract every provider/mock/role agent must satisfy."""
    role: str = "solo"

    def decide(self, scenario: Scenario, context: str | None = None) -> AgentDecision:
        raise NotImplementedError
