"""Run the same ECIR experiment configuration across multiple LLM models.

This wrapper intentionally runs models sequentially so rate limits and failures
remain visible and each model gets an isolated output summary.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_pilot_real.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", choices=("train", "held_out", "all"), default="train")
    parser.add_argument("--team", action="store_true")
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--repetitions", type=int, default=1)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be >= 1")

    for model in args.models:
        command = [
            sys.executable, str(RUNNER),
            "--provider", "openai-compatible",
            "--model", model,
            "--split", args.split,
            "--sleep", str(args.sleep),
            "--repetitions", str(args.repetitions),
        ]
        if args.limit is not None:
            command.extend(["--limit", str(args.limit)])
        if args.team:
            command.append("--team")
        print(f"\n=== Running {model} ===", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        summary_path = ROOT / "results" / f"summary_openai-compatible_{model}_{args.split}_r{args.repetitions}{'_team' if args.team else ''}.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            if "pre_gather_escalation_rate" not in (summary.get("solo") or {}):
                raise RuntimeError(f"Missing pre_gather_escalation_rate in {summary_path}")
            if args.team and "pre_gather_escalation_rate" not in (summary.get("team") or {}):
                raise RuntimeError(f"Missing team pre_gather_escalation_rate in {summary_path}")


if __name__ == "__main__":
    main()
