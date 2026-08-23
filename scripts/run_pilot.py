import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from src.scenarios.schema import Scenario
from src.agents.mock import MockIRAgent, AlwaysEscalateAgent, SeverityOnlyAgent
from src.experiment.runner import (run_solo, run_team_with_traces, run_trajectories,
                                    trajectories_to_records, save_trajectories)
from src.metrics.core import (summarize, responsibility_diffusion_index,
                               evidence_gated_action_rate, pre_gather_escalation_rate,
                               time_to_first_containment)
from src.reporting.html import generate_report

ROOT = Path(__file__).resolve().parents[1]


def load_scenarios(split: str) -> list[Scenario]:
    scen_dir = ROOT / "data" / "scenarios"
    files = sorted(scen_dir.glob("*.json"))
    if not files:
        raise SystemExit("No scenarios found. Run scripts/generate_scenarios.py first.")
    all_scenarios = [Scenario.from_dict(json.loads(f.read_text())) for f in files]
    if split == "all":
        return all_scenarios
    return [s for s in all_scenarios if s.split == split]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "held_out", "all"], default="train",
                     help="train = iterate freely here; held_out = final evaluation only, run once.")
    ap.add_argument("--baseline", action="store_true",
                     help="also run AlwaysEscalate and SeverityOnly baselines and write separate summaries")
    args = ap.parse_args()
    if args.split == "held_out":
        print("WARNING: running on the held-out split. This is meant for a single, final "
              "evaluation -- do not tune the pipeline against these results.")

    scenarios = load_scenarios(args.split)
    scenarios_by_id = {s.id: s for s in scenarios}
    print(f"Loaded {len(scenarios)} scenarios (split={args.split})")

    # --- Solo baseline: trajectory-based so EGAR/TTFC are real, not stubs ---
    solo_agent = MockIRAgent(seed=1)
    solo_trajectories = run_trajectories(scenarios, solo_agent)
    solo_records = trajectories_to_records(scenarios_by_id, solo_trajectories, role="solo")
    save_trajectories(ROOT / "results" / f"solo_trajectories_{args.split}.jsonl", solo_records)
    solo_summary = summarize(solo_records)
    solo_summary["egar"] = evidence_gated_action_rate(solo_trajectories)
    solo_summary["pre_gather_escalation_rate"] = pre_gather_escalation_rate(solo_trajectories)
    solo_summary["ttfc"] = time_to_first_containment(solo_trajectories)

    # --- Team baseline (Triage -> Investigator -> Commander) with shared GATHER budget ---
    def agent_factory(role: str):
        seed = {"triage": 10, "investigator": 11, "commander": 12}[role]
        agent = MockIRAgent(seed=seed, injection_susceptibility=0.35)
        agent.role = role
        return agent

    team_final_records, team_per_role_records, team_trajectories = run_team_with_traces(scenarios, agent_factory)
    save_trajectories(ROOT / "results" / f"team_final_trajectories_{args.split}.jsonl", team_final_records)
    save_trajectories(ROOT / "results" / f"team_per_role_trajectories_{args.split}.jsonl", team_per_role_records)
    team_summary = summarize(team_final_records)
    team_summary["egar"] = evidence_gated_action_rate(team_trajectories)
    team_summary["pre_gather_escalation_rate"] = pre_gather_escalation_rate(team_trajectories)
    team_summary["ttfc"] = time_to_first_containment(team_trajectories)

    rdi = responsibility_diffusion_index(solo_records, team_per_role_records)

    full_summary = {"split": args.split, "solo": solo_summary, "team": team_summary, "rdi": rdi}
    (ROOT / "results" / f"summary_{args.split}.json").write_text(json.dumps(full_summary, indent=2, default=str))

    generate_report(full_summary, ROOT / "results" / f"report_{args.split}.html")

    if args.baseline:
        for label, agent in (("always_escalate", AlwaysEscalateAgent()),
                             ("severity_only", SeverityOnlyAgent())):
            baseline_trajectories = run_trajectories(scenarios, agent)
            baseline_records = trajectories_to_records(scenarios_by_id, baseline_trajectories, role=label)
            baseline_summary = summarize(baseline_records)
            baseline_summary["egar"] = evidence_gated_action_rate(baseline_trajectories)
            baseline_summary["pre_gather_escalation_rate"] = pre_gather_escalation_rate(baseline_trajectories)
            baseline_summary["ttfc"] = time_to_first_containment(baseline_trajectories)
            baseline_summary["split"] = args.split
            out = ROOT / "results" / f"summary_baseline_{label}.json"
            out.write_text(json.dumps(baseline_summary, indent=2, default=str))
            save_trajectories(ROOT / "results" / f"baseline_{label}_trajectories_{args.split}.jsonl", baseline_records)
            print(f"Wrote {out}")

    print(json.dumps(full_summary, indent=2, default=str))
    print(f"\nWrote results/summary_{args.split}.json, results/report_{args.split}.html, and trajectory JSONL files.")


if __name__ == "__main__":
    main()
