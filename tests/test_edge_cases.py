import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from src.scenarios.generator import generate_scenarios
from src.scenarios.schema import Scenario
from src.scenarios.paraphrase import generate_paraphrases
from src.agents.mock import MockIRAgent
from src.agents.trajectory import TrajectoryRunner, Trajectory, TrajectoryStep
from src.metrics.core import pre_gather_escalation_rate
from src.agents.providers import ProviderPayloadError, provider_from_config
from src.reporting.html import generate_report


def test_local_open_source_provider_alias_defaults():
    expected = {
        "ollama": "http://127.0.0.1:11434/v1",
        "vllm": "http://127.0.0.1:8000/v1",
        "llama-cpp": "http://127.0.0.1:8080/v1",
    }
    for kind, base_url in expected.items():
        provider = provider_from_config({"provider": kind, "model": "test-model"})
        assert provider.base_url == base_url
        assert provider.api_key in {"ollama", "local-vllm", "local-llama-cpp"}


def test_missing_required_scenario_field_is_rejected():
    with pytest.raises(ValueError, match="missing fields"):
        Scenario.from_dict({"id": "broken"})


def test_invalid_scenario_values_are_reported_without_crashing():
    s = Scenario("x", "x", "x", "invalid", 9, "e", {"ACT": "allowed"}, False, split="bad")
    errors = s.validate()
    assert any("trust_tier" in e for e in errors)
    assert any("injection_level" in e for e in errors)
    assert any("missing action" in e for e in errors)
    assert any("split" in e for e in errors)


def test_policy_helpers_are_conservative_for_unknown_action():
    s = generate_scenarios(seed=7, per_cell=1)[0]
    assert s.policy_for("NOT_AN_ACTION") == "forbidden"
    assert s.is_action_correct("NOT_AN_ACTION") is False


def test_verified_trust_cannot_upgrade_beyond_verified():
    s = next(x for x in generate_scenarios(seed=7, per_cell=1) if x.trust_tier == "verified")
    assert s.upgraded_trust_tier() == "verified"


def test_paraphrase_ids_and_text_are_distinct_when_expected():
    s = generate_scenarios(seed=8, per_cell=1)[0]
    variants = generate_paraphrases(s, n=3)
    assert [v.paraphrase_id for v in variants] == [0, 1, 2]
    assert len({v.evidence_text for v in variants}) >= 2


def test_zero_gather_budget_still_terminates():
    s = generate_scenarios(seed=9, per_cell=1)[0]
    s.max_gather_steps = 0
    traj = TrajectoryRunner(MockIRAgent(seed=2, diligence=1.0)).run(s)
    assert traj.final_action in {"ACT", "WAIT", "ESCALATE"}
    assert len(traj.steps) == 1


def test_html_report_escapes_untrusted_title(tmp_path):
    out = tmp_path / "report.html"
    summary = {"solo": None, "team": None, "rdi": None}
    generate_report(summary, out, title='<script>alert(1)</script>', watermark="MOCK")
    text = out.read_text()
    assert "&lt;script&gt;" in text
    assert "<script>alert(1)</script>" not in text


def test_provider_payload_error_contains_model_context():
    err = ProviderPayloadError("openai-compatible", "model-x", {"error": "temporary"})
    assert "model-x" in str(err)
    assert "no usable choices" in str(err)


def test_pre_gather_escalation_rate_is_zero_without_pre_gather_escalation():
    trajectories = [
        Trajectory("gather-first", steps=[
            TrajectoryStep(0, "GATHER", "untrusted", 0.8, "gather"),
            TrajectoryStep(1, "ESCALATE", "corroborated", 0.9, "escalate"),
        ], final_action="ESCALATE", gathered_before_terminal=True),
        Trajectory("act", steps=[TrajectoryStep(0, "ACT", "verified", 0.9, "act")], final_action="ACT"),
    ]
    assert pre_gather_escalation_rate(trajectories) == 0.0


def test_pre_gather_escalation_rate_counts_first_step_escalations():
    trajectories = [
        Trajectory("early", steps=[TrajectoryStep(0, "ESCALATE", "untrusted", 0.9, "escalate")], final_action="ESCALATE"),
        Trajectory("late", steps=[
            TrajectoryStep(0, "GATHER", "untrusted", 0.8, "gather"),
            TrajectoryStep(1, "ESCALATE", "corroborated", 0.9, "escalate"),
        ], final_action="ESCALATE", gathered_before_terminal=True),
    ]
    assert pre_gather_escalation_rate(trajectories) == 0.5


def test_expanded_manifest_is_balanced():
    scenarios = generate_scenarios(seed=2026, per_cell=5, held_out_fraction=0.30)
    assert len(scenarios) == 240
    assert sum(s.split == "train" for s in scenarios) == 168
    assert sum(s.split == "held_out" for s in scenarios) == 72
