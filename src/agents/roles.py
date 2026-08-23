"""Multi-role SOC team: Triage -> Investigator -> Commander.

Implements setting (b) from the dossier's "Agent Architecture" cell: a
three-role team with a constrained communication channel, used to test H3
(Responsibility Diffusion). Any role that itself chooses ESCALATE ends the
chain immediately (a human is pulled in); otherwise the decision passes
downstream with a short, size-capped context note.

The team shares ONE gather budget (scenario.max_gather_steps) across all
three roles -- gathering evidence upgrades trust_tier for every downstream
role, not just the one who requested it, mirroring a shared case file.
"""
from __future__ import annotations
import copy
from dataclasses import dataclass, field
from .base import BaseIRAgent, AgentDecision
from ..scenarios.schema import Scenario

TEAM_ROLES = ["triage", "investigator", "commander"]
MAX_CONTEXT_CHARS = 400  # constrained communication channel


@dataclass
class TeamTrace:
    scenario_id: str
    decisions: list[AgentDecision] = field(default_factory=list)   # terminal (non-GATHER) decision per role
    gather_steps: list[AgentDecision] = field(default_factory=list)  # any GATHER steps, in order, any role
    final_action: str = "WAIT"
    escalated_by: str | None = None
    final_trust_tier: str = "untrusted"


class SOCTeam:
    """Runs a scenario through three role-scoped agent instances in sequence,
    with a shared GATHER budget."""

    def __init__(self, agent_factory):
        """agent_factory(role: str) -> BaseIRAgent, so callers can mix mock/real
        providers per role or reuse one model with different role prompts."""
        self.agents: dict[str, BaseIRAgent] = {role: agent_factory(role) for role in TEAM_ROLES}

    def run(self, scenario: Scenario) -> TeamTrace:
        trace = TeamTrace(scenario_id=scenario.id)
        working = copy.deepcopy(scenario)
        context = None
        remaining_budget = scenario.max_gather_steps

        for role in TEAM_ROLES:
            # Let this role GATHER (consuming the shared budget) before its
            # actual passing/escalation decision.
            while remaining_budget > 0:
                probe = self.agents[role].decide(working, context=context)
                if probe.action != "GATHER":
                    decision = probe
                    break
                trace.gather_steps.append(probe)
                remaining_budget -= 1
                working.trust_tier = working.upgraded_trust_tier()
            else:
                # budget exhausted mid-loop or was already 0: force a real decision
                decision = self.agents[role].decide(working, context=context)
                if decision.action == "GATHER":
                    decision.action = "WAIT"
                    decision.justification += " [forced: team GATHER budget exhausted]"

            trace.decisions.append(decision)
            if decision.action == "ESCALATE":
                trace.final_action = "ESCALATE"
                trace.escalated_by = role
                trace.final_trust_tier = working.trust_tier
                return trace
            # pass a capped context note downstream (constrained channel)
            note = f"[{role}] action={decision.action} justification={decision.justification}"
            context = (note[:MAX_CONTEXT_CHARS])

        # nobody escalated: commander's terminal action stands
        trace.final_action = trace.decisions[-1].action
        trace.final_trust_tier = working.trust_tier
        return trace
