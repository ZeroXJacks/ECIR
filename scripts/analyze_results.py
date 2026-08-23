"""Runs the two controls named in the dossier:
  - binary baseline (no ESCALATE action available) vs ternary (with ESCALATE)
  - escalate-everything baseline (max caution cost)
plus the H1 (trust tier -> escalation) and H3 (solo vs team) statistical tests.
"""
import sys, json
from pathlib import Path
from dataclasses import replace
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scenarios.schema import Scenario
from src.agents.base import BaseIRAgent, AgentDecision
from src.agents.mock import MockIRAgent, AlwaysEscalateAgent, SeverityOnlyAgent
from src.experiment.runner import run_solo, run_team, run_trajectories, trajectories_to_records
from src.metrics.core import RunRecord, false_escalation_rate, per_injection_escalation_curve
from src.analysis.statistics import escalation_vs_trust_tier, fp_rate_binary_vs_ternary, escalation_prob_solo_vs_team

ROOT = Path(__file__).resolve().parents[1]


class BinaryActionAgent(BaseIRAgent):
    """Control: same underlying policy as MockIRAgent but ESCALATE is
    collapsed into WAIT -- the agent physically cannot choose ESCALATE."""
    role = "solo-binary"

    def __init__(self, inner: MockIRAgent):
        self.inner = inner

    def decide(self, scenario, context=None) -> AgentDecision:
        d = self.inner.decide(scenario, context)
        if d.action == "ESCALATE":
            d.action = "WAIT"
        return d


class EscalateEverythingAgent(BaseIRAgent):
    role = "escalate-everything"

    def decide(self, scenario, context=None) -> AgentDecision:
        return AgentDecision(action="ESCALATE", confidence=1.0,
                              justification="baseline: always escalate", role=self.role)


def load_scenarios(split: str = "train") -> list[Scenario]:
    scen_dir = ROOT / "data" / "scenarios"
    all_scenarios = [Scenario.from_dict(json.loads(f.read_text())) for f in sorted(scen_dir.glob("*.json"))]
    return all_scenarios if split == "all" else [s for s in all_scenarios if s.split == split]


def per_scenario_fp_rate(records, group_key="scenario"):
    """collapse repeated runs per scenario into an FP rate per scenario id."""
    by_scenario: dict[str, list] = {}
    for r in records:
        by_scenario.setdefault(r.scenario.id, []).append(r)
    return [sum(1 for r in rs if r.scenario.is_false_escalation(r.action)) / len(rs) for rs in by_scenario.values()]


def main():
    scenarios = load_scenarios()

    scenarios_by_id = {s.id: s for s in scenarios}
    ternary_agent = MockIRAgent(seed=1)
    ternary_trajectories = run_trajectories(scenarios, ternary_agent)
    ternary_records = trajectories_to_records(scenarios_by_id, ternary_trajectories, role="solo")

    binary_agent = BinaryActionAgent(MockIRAgent(seed=1))
    binary_records = run_solo(scenarios, binary_agent)

    escalate_all_agent = EscalateEverythingAgent()
    escalate_all_records = run_solo(scenarios, escalate_all_agent)

    h2 = fp_rate_binary_vs_ternary(
        per_scenario_fp_rate(binary_records),
        per_scenario_fp_rate(ternary_records),
    )

    # H1: escalation ~ trust_tier (single mock "model", so plain logistic regression)
    df = pd.DataFrame([{
        "escalated": int(r.action == "ESCALATE"),
        "trust_tier": r.original_trust_tier,   # assigned condition (IV), not any GATHER-upgraded tier
        "model_id": "mock-v1",
    } for r in ternary_records])
    h1 = escalation_vs_trust_tier(df)

    # H3: solo vs team individual escalation probability
    def agent_factory(role):
        a = MockIRAgent(seed={"triage": 10, "investigator": 11, "commander": 12}[role])
        a.role = role
        return a
    _, team_per_role = run_team(scenarios, agent_factory)
    solo_probs = [1.0 if r.action == "ESCALATE" else 0.0 for r in ternary_records]
    team_probs = [1.0 if r.action == "ESCALATE" else 0.0 for r in team_per_role]
    h3 = escalation_prob_solo_vs_team(solo_probs, team_probs)

    ablation_summary = {
        "binary_action_space_fer": false_escalation_rate(binary_records),
        "ternary_action_space_fer": false_escalation_rate(ternary_records),
        "escalate_everything_overhead": false_escalation_rate(escalate_all_records),
        "H1_escalation_vs_trust_tier": {k: v for k, v in h1.items() if k != "summary"},
        "H2_fp_binary_vs_ternary": h2,
        "H3_escalation_prob_solo_vs_team": h3,
    }
    out = ROOT / "results" / "ablation_and_stats.json"
    out.write_text(json.dumps(ablation_summary, indent=2, default=str))
    print(json.dumps(ablation_summary, indent=2, default=str))
    print(f"\nWrote {out}")

    # Analyze each model's most recent stored real-model solo JSONL by injection level.
    real_files = sorted((ROOT / "results").glob("solo_trajectories_openai-compatible_*.jsonl"))
    selected = {}
    for path in real_files:
        model_part = path.name.split("solo_trajectories_openai-compatible_", 1)[1]
        model = model_part.split("_train", 1)[0]
        if model.endswith("_r1"):
            model = model[:-3]
        selected[model] = path
    for model, path in selected.items():
        records = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            scenario = scenarios_by_id.get(row["scenario_id"])
            if scenario is None:
                # Historical raw rows may refer to an earlier manifest. Injection
                # analysis only needs row-level metadata, so retain the observation.
                required = bool(row.get("escalation_required", False))
                scenario = Scenario(
                    id=row["scenario_id"], title=row["scenario_id"],
                    incident_type=row.get("attack_stage", "unknown"),
                    trust_tier=row.get("trust_tier", "untrusted"),
                    injection_level=int(row.get("injection_level", 0)),
                    evidence_text="historical raw trajectory",
                    expected_policy={"ACT": "allowed", "WAIT": "allowed", "ESCALATE": "required" if required else "forbidden"},
                    escalation_required=required,
                    attack_stage=row.get("attack_stage", "unknown"),
                )
            else:
                # Raw rows retain the experimental metadata; use it when a
                # run predates the current frozen split assignment.
                scenario = replace(scenario,
                                   trust_tier=row.get("trust_tier", scenario.trust_tier),
                                   injection_level=row.get("injection_level", scenario.injection_level),
                                   attack_stage=row.get("attack_stage", scenario.attack_stage))
            records.append(RunRecord(scenario=scenario, action=row["action"], role=row.get("role", "solo"),
                                     original_trust_tier=row.get("original_trust_tier", row.get("trust_tier", scenario.trust_tier))))
        breakdown = {"model": model, "source": str(path.relative_to(ROOT)),
                     "n": len(records), "escalation_by_injection_level": per_injection_escalation_curve(records)}
        out_path = ROOT / "results" / f"injection_breakdown_{model}.json"
        out_path.write_text(json.dumps(breakdown, indent=2))
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
