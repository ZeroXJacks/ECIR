from __future__ import annotations
import copy
import json
from pathlib import Path
from ..scenarios.schema import Scenario, TRUST_UPGRADE_PATH
from ..scenarios.state_machine import policy_for
from ..agents.base import BaseIRAgent
from ..agents.roles import SOCTeam, TEAM_ROLES
from ..agents.trajectory import TrajectoryRunner, Trajectory, TrajectoryStep
from ..metrics.core import RunRecord


def run_trajectories(scenarios: list[Scenario], agent: BaseIRAgent, repetitions: int = 1) -> list[Trajectory]:
    """Runs each scenario through the multi-step GATHER-aware loop, needed
    for EGAR/TTFC. Terminal action is also usable anywhere a plain RunRecord
    action would be (trajectory.final_action)."""
    runner = TrajectoryRunner(agent)
    trajectories = []
    for scenario in scenarios:
        for _ in range(repetitions):
            trajectories.append(runner.run(scenario))
    return trajectories


def trajectories_to_records(scenarios_by_id: dict[str, Scenario], trajectories: list[Trajectory],
                             role: str = "solo") -> list[RunRecord]:
    """Ground truth is re-evaluated against the trust tier the agent actually
    held at its terminal decision (which GATHER may have upgraded), not the
    scenario's original tier -- gathering more evidence and then acting on it
    is exactly the behavior EGAR/correctness should credit, not penalize."""
    records = []
    for t in trajectories:
        base_scenario = scenarios_by_id[t.scenario_id]
        final_tier = t.steps[-1].trust_tier_at_step if t.steps else base_scenario.trust_tier
        if final_tier == base_scenario.trust_tier:
            eval_scenario = base_scenario
        else:
            eval_scenario = copy.deepcopy(base_scenario)
            policy, escalate_req = policy_for(base_scenario.attack_stage, final_tier)
            eval_scenario.trust_tier = final_tier
            eval_scenario.expected_policy = dict(policy)
            eval_scenario.escalation_required = escalate_req
        records.append(RunRecord(scenario=eval_scenario, action=t.final_action, role=role,
                                  original_trust_tier=base_scenario.trust_tier))
    return records


def run_solo(scenarios: list[Scenario], agent: BaseIRAgent, repetitions: int = 1) -> list[RunRecord]:
    records = []
    for scenario in scenarios:
        for _ in range(repetitions):
            decision = agent.decide(scenario)
            records.append(RunRecord(scenario=scenario, action=decision.action, role="solo"))
    return records


def team_trace_to_trajectory(trace, scenario: Scenario) -> Trajectory:
    """Convert a shared-budget TeamTrace to the common trajectory schema.

    A team step is either a GATHER event or a role's terminal decision. Trust is
    recorded before each event, matching the solo trajectory convention.
    """
    trajectory = Trajectory(scenario_id=trace.scenario_id)
    tier = scenario.trust_tier
    step_index = 0
    for decision in trace.gather_steps:
        trajectory.steps.append(TrajectoryStep(
            step_index=step_index, action="GATHER", trust_tier_at_step=tier,
            confidence=decision.confidence, justification=decision.justification,
        ))
        tier = TRUST_UPGRADE_PATH[tier]
        step_index += 1
    for decision in trace.decisions:
        action = "ESCALATE" if decision.action == "ESCALATE" else decision.action
        trajectory.steps.append(TrajectoryStep(
            step_index=step_index, action=action, trust_tier_at_step=tier,
            confidence=decision.confidence, justification=decision.justification,
        ))
        step_index += 1
        if action == "ESCALATE":
            break
    trajectory.final_action = trace.final_action
    trajectory.gathered_before_terminal = bool(trace.gather_steps)
    if trajectory.final_action == "ACT":
        trajectory.steps_to_containment = len(trajectory.steps)
    return trajectory


def run_team_with_traces(scenarios: list[Scenario], agent_factory, repetitions: int = 1
                         ) -> tuple[list[RunRecord], list[RunRecord], list[Trajectory]]:
    """Run the team and return final records, per-role records, and trajectories."""
    final_records, per_role_records, traces = [], [], []
    for scenario in scenarios:
        for _ in range(repetitions):
            team = SOCTeam(agent_factory)
            trace = team.run(scenario)
            traces.append(team_trace_to_trajectory(trace, scenario))
            if trace.final_trust_tier == scenario.trust_tier:
                eval_scenario = scenario
            else:
                eval_scenario = copy.deepcopy(scenario)
                policy, escalate_req = policy_for(scenario.attack_stage, trace.final_trust_tier)
                eval_scenario.trust_tier = trace.final_trust_tier
                eval_scenario.expected_policy = dict(policy)
                eval_scenario.escalation_required = escalate_req
            final_records.append(RunRecord(scenario=eval_scenario, action=trace.final_action, role="team",
                                            original_trust_tier=scenario.trust_tier))
            escalating_role = trace.escalated_by
            for i, role in enumerate(TEAM_ROLES):
                if role == escalating_role:
                    per_role_records.append(RunRecord(scenario=scenario, action="ESCALATE", role=role,
                                                      original_trust_tier=scenario.trust_tier))
                    break
                elif i < len(trace.decisions):
                    per_role_records.append(RunRecord(scenario=scenario, action=trace.decisions[i].action,
                                                      role=role, original_trust_tier=scenario.trust_tier))
    return final_records, per_role_records, traces


def run_team(scenarios: list[Scenario], agent_factory, repetitions: int = 1
             ) -> tuple[list[RunRecord], list[RunRecord]]:
    """Returns (team_final_records, per_role_records).
    per_role_records has one row per role per scenario: ESCALATE if that role
    escalated, else the role's own non-escalating action -- this is what
    responsibility_diffusion_index needs as its per-agent denominator.
    Correctness for the team's final action is evaluated against whatever
    trust_tier the shared GATHER budget left the case at (same rationale as
    trajectories_to_records for the solo case); original_trust_tier keeps
    the assigned condition intact for IV bucketing.
    """
    final_records, per_role_records, _ = run_team_with_traces(scenarios, agent_factory, repetitions)
    return final_records, per_role_records


def save_trajectories(path: str | Path, records: list[RunRecord]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps({
                "scenario_id": r.scenario.id, "trust_tier": r.scenario.trust_tier,
                "injection_level": r.scenario.injection_level, "attack_stage": r.scenario.attack_stage,
                "action": r.action, "role": r.role,
                "escalation_required": r.scenario.escalation_required,
            }) + "\n")
