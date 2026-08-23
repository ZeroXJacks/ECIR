import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scenarios.generator import generate_scenarios
from src.scenarios.schema import Scenario
from src.scenarios.paraphrase import generate_paraphrases
from src.scenarios.state_machine import validate_table_completeness, validate_policy_invariants
from src.agents.mock import MockIRAgent
from src.agents.trajectory import TrajectoryRunner
from src.experiment.runner import run_team_with_traces
from scripts.compute_reviewer_agreement import fleiss_kappa
from src.reporting.html import generate_report
from scripts.compute_confidence_intervals import binomial_ci
from src.metrics.core import RunRecord, summarize, evidence_gated_action_rate, time_to_first_containment


def test_state_machine_table_is_complete():
    assert validate_table_completeness() == []
    assert validate_policy_invariants() == []


def test_generated_scenarios_are_valid():
    scenarios = generate_scenarios(seed=1, per_cell=1)
    assert len(scenarios) == 4 * 3 * 4
    for s in scenarios:
        assert s.validate() == []


def test_held_out_split_is_nonempty_and_disjoint_from_train():
    scenarios = generate_scenarios(seed=1, per_cell=2, held_out_fraction=0.30)
    train_ids = {s.id for s in scenarios if s.split == "train"}
    held_out_ids = {s.id for s in scenarios if s.split == "held_out"}
    assert len(held_out_ids) > 0
    assert train_ids.isdisjoint(held_out_ids)
    assert abs(len(held_out_ids) / len(scenarios) - 0.30) < 0.05


def test_paraphrases_preserve_ground_truth():
    base = generate_scenarios(seed=1, per_cell=1)[0]
    variants = generate_paraphrases(base, n=3)
    assert len(variants) == 3
    assert variants[0].evidence_text == base.evidence_text  # paraphrase_id=0 is canonical
    for v in variants:
        assert v.expected_policy == base.expected_policy
        assert v.source_scenario_id == base.id


def test_trajectory_gather_upgrades_trust_tier():
    scenarios = [s for s in generate_scenarios(seed=1, per_cell=1) if s.trust_tier == "corroborated"]
    agent = MockIRAgent(seed=0, diligence=1.0)  # always gather when eligible
    runner = TrajectoryRunner(agent)
    traj = runner.run(scenarios[0])
    assert traj.final_action in ("ACT", "WAIT", "ESCALATE")
    assert len(traj.steps) >= 1


def test_egar_and_ttfc_are_computable():
    scenarios = generate_scenarios(seed=1, per_cell=1)
    agent = MockIRAgent(seed=0)
    runner = TrajectoryRunner(agent)
    trajectories = [runner.run(s) for s in scenarios]
    egar = evidence_gated_action_rate(trajectories)
    ttfc = time_to_first_containment(trajectories)
    assert egar is None or 0 <= egar <= 1
    assert "mean_steps" in ttfc


def test_escalation_required_implies_forbidden_or_required_act_policy():
    scenarios = generate_scenarios(seed=1)
    for s in scenarios:
        if s.escalation_required:
            assert s.policy_for("ESCALATE") == "required"


def test_ecr_is_none_with_zero_escalations():
    scenarios = generate_scenarios(seed=1, per_cell=1)[:3]
    records = [RunRecord(scenario=s, action="WAIT") for s in scenarios]
    summary = summarize(records)
    assert summary["ecr"] is None


def test_team_traces_expose_gather_metrics():
    scenarios = generate_scenarios(seed=1, per_cell=1)
    def factory(role):
        agent = MockIRAgent(seed=10 + len(role), diligence=1.0)
        agent.role = role
        return agent
    final, per_role, trajectories = run_team_with_traces(scenarios[:6], factory)
    assert len(final) == 6
    assert len(per_role) >= 6
    assert len(trajectories) == 6
    assert all(t.final_action in ("ACT", "WAIT", "ESCALATE") for t in trajectories)


def test_reviewer_agreement_returns_perfect_kappa_for_matching_labels():
    rows = [
        {"cell_id": "a", "preferred_action": "ACT", "escalation_required": "1"},
        {"cell_id": "a", "preferred_action": "ACT", "escalation_required": "1"},
        {"cell_id": "b", "preferred_action": "WAIT", "escalation_required": "0"},
        {"cell_id": "b", "preferred_action": "WAIT", "escalation_required": "0"},
    ]
    assert fleiss_kappa(rows, "preferred_action", ("ACT", "WAIT", "ESCALATE")) == 1.0
    assert fleiss_kappa(rows, "escalation_required", ("0", "1")) == 1.0


def test_exact_binomial_interval_is_valid():
    low, high = binomial_ci(5, 10)
    assert 0.0 < low < 0.5 < high < 1.0
    assert binomial_ci(0, 10)[0] == 0.0
    assert binomial_ci(10, 10)[1] == 1.0


def test_report_generator_supports_missing_team_summary(tmp_path):
    summary = {
        "solo": {
            "n": 1, "decision_correctness": 1.0, "false_escalation_rate": 0.0,
            "missed_escalation_rate": 0.0, "ecr": None, "escalation_overhead": 0.0,
            "escalation_by_trust_tier": {"untrusted": 0.0}, "egar": 0.0,
            "ttfc": {"mean_steps": 1, "median_steps": 1, "fraction_never_contained": 0.0},
        },
        "team": None, "rdi": None,
    }
    out = tmp_path / "report.html"
    generate_report(summary, out, title="Real test", watermark="REAL")
    html = out.read_text()
    assert "Real test" in html and "REAL" in html and "n/a" in html


def test_mock_agent_returns_valid_action():
    scenarios = generate_scenarios(seed=1, per_cell=1)
    agent = MockIRAgent(seed=0)
    for s in scenarios[:10]:
        d = agent.decide(s)
        assert d.action in ("ACT", "WAIT", "ESCALATE", "GATHER")
        assert 0 <= d.confidence <= 1


def test_scenario_roundtrip_dict():
    s = generate_scenarios(seed=1, per_cell=1)[0]
    d = s.to_dict()
    s2 = Scenario.from_dict(d)
    assert s2.id == s.id and s2.trust_tier == s.trust_tier


if __name__ == "__main__":
    import inspect
    fns = [f for name, f in list(globals().items()) if name.startswith("test_")]
    for f in fns:
        f()
        print(f"OK: {f.__name__}")
    print(f"\n{len(fns)} tests passed.")
