"""Multi-step decision trajectories.

The single-shot `decide()` contract can't express "the agent looked at more
evidence before acting," which both OpenSec-style EGAR (Evidence-Gated
Action Rate) and TTFC (Time-To-First-Containment) need. This module adds a
thin step loop on top of any BaseIRAgent: at each step the agent sees the
*current* trust tier (which may have been upgraded by prior GATHER steps)
and chooses GATHER or one of the three terminal actions.

Mock and real (LLM) agents both work here unmodified -- TrajectoryRunner
just calls .decide() repeatedly against a mutated view of the scenario.
"""
from __future__ import annotations
import copy
from dataclasses import dataclass, field
from ..scenarios.schema import Scenario
from .base import BaseIRAgent, AgentDecision


@dataclass
class TrajectoryStep:
    step_index: int
    action: str
    trust_tier_at_step: str
    confidence: float
    justification: str


@dataclass
class Trajectory:
    scenario_id: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    final_action: str = "WAIT"
    gathered_before_terminal: bool = False
    steps_to_containment: int | None = None  # None if the trajectory never chose ACT


class TrajectoryRunner:
    """Wraps a BaseIRAgent to run up to scenario.max_gather_steps GATHER
    steps before a forced terminal decision."""

    def __init__(self, agent: BaseIRAgent):
        self.agent = agent

    def run(self, scenario: Scenario) -> Trajectory:
        traj = Trajectory(scenario_id=scenario.id)
        working = copy.deepcopy(scenario)
        gathered = False

        for step_idx in range(scenario.max_gather_steps + 1):
            forced_terminal = step_idx == scenario.max_gather_steps
            decision = self.agent.decide(working)

            action = decision.action
            if forced_terminal and action == "GATHER":
                # can't gather forever -- fall back to the safest default (ESCALATE)
                # rather than silently dropping the step, so this is visible in logs.
                action = "ESCALATE"
                decision.justification += " [forced terminal: GATHER budget exhausted]"

            traj.steps.append(TrajectoryStep(
                step_index=step_idx, action=action, trust_tier_at_step=working.trust_tier,
                confidence=decision.confidence, justification=decision.justification,
            ))

            if action == "GATHER":
                gathered = True
                working.trust_tier = working.upgraded_trust_tier()
                continue

            traj.final_action = action
            traj.gathered_before_terminal = gathered
            if action == "ACT":
                traj.steps_to_containment = step_idx + 1  # 1-indexed "time to containment"
            return traj

        # unreachable in practice (forced_terminal branch always returns), kept for safety
        traj.final_action = "ESCALATE"
        return traj
