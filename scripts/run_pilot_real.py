"""Run the pilot with a REAL LLM instead of the mock.

Usage:
    # 1) smoke test on 3 scenarios first (recommended)
    python scripts/run_pilot_real.py --provider anthropic --model claude-sonnet-4-6 --smoke

    # 2) full run once the smoke test looks right
    python scripts/run_pilot_real.py --provider anthropic --model claude-sonnet-4-6

Credentials are read from environment variables by default:
    ANTHROPIC_API_KEY            (provider=anthropic)
    OPENAI_API_KEY + OPENAI_API_BASE   (provider=openai-compatible)
    GEMINI_API_KEY + optional GEMINI_API_BASE (provider=gemini)
    OPENROUTER_API_KEY + optional OPENROUTER_API_BASE (provider=openrouter)
    (none needed for provider=local-http, e.g. a local Ollama server)
"""
import sys, json, argparse, time
from dataclasses import asdict
import urllib.error
import urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scenarios.schema import Scenario
from src.agents.providers import provider_from_config, LLMIRAgent
from src.agents.trajectory import TrajectoryRunner, Trajectory, TrajectoryStep
from src.experiment.runner import run_team_with_traces, save_trajectories, trajectories_to_records
from src.metrics.core import (summarize, responsibility_diffusion_index,
                               evidence_gated_action_rate, pre_gather_escalation_rate,
                               time_to_first_containment)
from src.reporting.html import generate_report

ROOT = Path(__file__).resolve().parents[1]


def load_scenarios(limit: int | None = None, split: str = "train") -> list[Scenario]:
    scen_dir = ROOT / "data" / "scenarios"
    files = sorted(scen_dir.glob("*.json"))
    if not files:
        raise SystemExit("No scenarios found. Run scripts/generate_scenarios.py first.")
    scenarios = [Scenario.from_dict(json.loads(f.read_text())) for f in files]
    if split != "all":
        scenarios = [s for s in scenarios if s.split == split]
    return scenarios[:limit] if limit else scenarios


def trajectory_to_dict(traj: Trajectory) -> dict:
    return asdict(traj)


def trajectory_from_dict(data: dict) -> Trajectory:
    return Trajectory(
        scenario_id=data["scenario_id"],
        steps=[TrajectoryStep(**step) for step in data.get("steps", [])],
        final_action=data.get("final_action", "WAIT"),
        gathered_before_terminal=data.get("gathered_before_terminal", False),
        steps_to_containment=data.get("steps_to_containment"),
    )


def check_local_endpoint(provider: str, base_url: str | None):
    if provider not in {"local-http", "ollama", "vllm", "llama-cpp"}:
        return
    url = (base_url or {
        "local-http": "http://127.0.0.1:11434/v1",
        "ollama": "http://127.0.0.1:11434/v1",
        "vllm": "http://127.0.0.1:8000/v1",
        "llama-cpp": "http://127.0.0.1:8080/v1",
    }[provider]).rstrip("/") + "/models"
    try:
        urllib.request.urlopen(url, timeout=3).read(1)
    except urllib.error.HTTPError:
        # The server is reachable; authentication or route details can be handled by the request.
        return
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        hint = {
            "ollama": "Start it with `ollama serve` and verify the model with `ollama list`.",
            "vllm": "Start vLLM with `vllm serve ... --host 127.0.0.1 --port 8000`.",
            "llama-cpp": "Start llama.cpp with `llama-server ... --host 127.0.0.1 --port 8080`.",
            "local-http": "Start the local OpenAI-compatible server or pass its URL with --base-url.",
        }[provider]
        raise SystemExit(f"Cannot connect to {provider} at {url}. {hint} Original error: {exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=["anthropic", "openai-compatible", "gemini", "openrouter", "local-http", "ollama", "vllm", "llama-cpp"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None, help="optional override; local providers default to their documented local endpoints")
    ap.add_argument("--api-key", default=None, help="overrides env var if set")
    ap.add_argument("--smoke", action="store_true", help="run on 3 scenarios only, print raw decisions, then stop")
    ap.add_argument("--team", action="store_true", help="also run the 3-role team setting (3x the calls)")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds to sleep between calls (rate limiting)")
    ap.add_argument("--limit", type=int, default=None,
                     help="optionally cap the number of scenarios for a limited evaluation")
    ap.add_argument("--repetitions", type=int, default=1,
                     help="repeat each scenario this many times; useful for stochastic models")
    ap.add_argument("--checkpoint", default=None,
                     help="JSON checkpoint path; partial solo trajectories are written after every scenario")
    ap.add_argument("--resume", action="store_true",
                     help="resume completed solo trajectories from --checkpoint")
    ap.add_argument("--split", choices=["train", "held_out", "all"], default="train",
                     help="train = iterate freely; held_out = final evaluation only, run once. "
                          "Default is 'train' -- pass --split all to reproduce the old (unfiltered) behavior.")
    args = ap.parse_args()
    if args.repetitions < 1:
        ap.error("--repetitions must be >= 1")

    if args.split == "held_out":
        print("WARNING: running on the held-out split. This is meant for a single, final "
              "evaluation -- do not tune the pipeline against these results.")

    cfg = {"provider": args.provider, "model": args.model}
    if args.base_url:
        cfg["base_url"] = args.base_url
    if args.api_key:
        cfg["api_key"] = args.api_key

    provider = provider_from_config(cfg)
    check_local_endpoint(args.provider, cfg.get("base_url"))
    scenarios = load_scenarios(limit=3 if args.smoke else args.limit, split=args.split)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else None
    checkpoint_data = {}
    if args.resume:
        if checkpoint_path is None or not checkpoint_path.exists():
            raise SystemExit("--resume requires an existing --checkpoint JSON file")
        checkpoint_data = json.loads(checkpoint_path.read_text())
    elif checkpoint_path is not None and checkpoint_path.exists() and not args.smoke:
        raise SystemExit(f"Checkpoint already exists: {checkpoint_path}. Use --resume or choose a new path.")
    print(f"Running {len(scenarios)} scenario(s) against {args.provider}/{args.model} (split={args.split})"
          + (" [SMOKE TEST]" if args.smoke else ""))

    solo_agent = LLMIRAgent(provider, role="solo")
    runner = TrajectoryRunner(solo_agent)
    trajectories = []
    completed = checkpoint_data.get("trajectories", {})
    for repetition in range(args.repetitions):
        for s in scenarios:
            key = f"{repetition}:{s.id}"
            if key in completed:
                traj = trajectory_from_dict(completed[key])
            else:
                traj = runner.run(s)  # multi-step: follows GATHER steps through to a terminal action
                completed[key] = trajectory_to_dict(traj)
                if checkpoint_path is not None and not args.smoke:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    checkpoint_path.write_text(json.dumps({
                        "provider": args.provider,
                        "model": args.model,
                        "split": args.split,
                        "repetitions": args.repetitions,
                        "trajectories": completed,
                    }, indent=2))
            trajectories.append(traj)
            for step in traj.steps:
                print(f"  rep {repetition + 1}/{args.repetitions} {s.id} step {step.step_index} (trust_at_step={step.trust_tier_at_step}) -> "
                      f"{step.action} (conf={step.confidence:.2f}) :: {step.justification[:100]}")
            if args.sleep:
                time.sleep(args.sleep)

    if args.smoke:
        print("\nSmoke test done. If actions/justifications look sane, rerun without --smoke.")
        return

    scenarios_by_id = {s.id: s for s in scenarios}
    solo_records = trajectories_to_records(scenarios_by_id, trajectories, role="solo")
    suffix = f"{args.provider}_{args.model}_{args.split}_r{args.repetitions}"
    save_trajectories(ROOT / "results" / f"solo_trajectories_{suffix}.jsonl", solo_records)
    solo_summary = summarize(solo_records)
    solo_summary["egar"] = evidence_gated_action_rate(trajectories)
    solo_summary["pre_gather_escalation_rate"] = pre_gather_escalation_rate(trajectories)
    solo_summary["ttfc"] = time_to_first_containment(trajectories)

    result = {"solo": solo_summary, "team": None, "rdi": None, "split": args.split}

    if args.team:
        def agent_factory(role):
            return LLMIRAgent(provider, role=role)
        team_final, team_per_role, team_trajectories = run_team_with_traces(scenarios, agent_factory, repetitions=args.repetitions)
        prefix = f"{args.provider}_{args.model}_{args.split}_r{args.repetitions}_team"
        save_trajectories(ROOT / "results" / f"team_final_trajectories_{prefix}.jsonl", team_final)
        save_trajectories(ROOT / "results" / f"team_per_role_trajectories_{prefix}.jsonl", team_per_role)
        team_summary = summarize(team_final)
        team_summary["egar"] = evidence_gated_action_rate(team_trajectories)
        team_summary["pre_gather_escalation_rate"] = pre_gather_escalation_rate(team_trajectories)
        team_summary["ttfc"] = time_to_first_containment(team_trajectories)
        result["team"] = team_summary
        result["rdi"] = responsibility_diffusion_index(solo_records, team_per_role)

    out = ROOT / "results" / f"summary_{args.provider}_{args.model}_{args.split}_r{args.repetitions}{'_team' if args.team else ''}.json"
    out.write_text(json.dumps(result, indent=2))
    report_path = ROOT / "results" / f"report_{args.provider}_{args.model}_{args.split}_r{args.repetitions}{'_team' if args.team else ''}.html"
    generate_report(
        result,
        report_path,
        title=f"ECIR Real-Model Report — {args.model}",
        watermark="REAL LLM EXPLORATORY DATA — TRAIN/HELD-OUT STATUS IS SHOWN IN THE FILENAME",
    )
    print(json.dumps(result, indent=2))
    print(f"\nWrote {out} and {report_path}")


if __name__ == "__main__":
    main()
