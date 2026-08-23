"""Create a reproducibility manifest for an ECIR release."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

DEFAULT_PATHS = [
    "README.md", "requirements.txt", "src", "scripts", "tests", "docs",
    "data/scenarios", "data/ground_truth_review_template.csv",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def files_under(root: Path, rel: str):
    path = root / rel
    if path.is_file():
        yield path
    elif path.is_dir():
        yield from sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "results" / "artifact_manifest.json"
    records = []
    for rel in DEFAULT_PATHS:
        for path in files_under(root, rel):
            records.append({"path": str(path.relative_to(root)), "sha256": sha256(path), "bytes": path.stat().st_size})
    try:
        pytest_version = subprocess.check_output([sys.executable, "-m", "pytest", "--version"], text=True).strip()
    except Exception:
        pytest_version = "unavailable"
    manifest = {
        "artifact": "ECIR",
        "manifest_version": 1,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pytest": pytest_version,
        "files": records,
        "providers": {
            "supported": ["anthropic", "openai-compatible", "gemini", "openrouter", "local-http"],
            "environment_variables": ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENAI_API_BASE", "GEMINI_API_KEY", "GEMINI_API_BASE", "OPENROUTER_API_KEY", "OPENROUTER_API_BASE"],
            "secrets_included": False,
        },
        "evaluated_models": [
            {"provider": "openai-compatible", "model": "gpt-5-mini", "scope": "12-scenario train development slice, 2 repetitions, solo"},
            {"provider": "openai-compatible", "model": "claude-sonnet-4-6", "scope": "12-scenario train development slice, 2 repetitions, solo plus one team follow-up"},
        ],
        "reproduction": {
            "mock": "python scripts/generate_scenarios.py && python scripts/run_pilot.py --split train && python scripts/analyze_results.py",
            "real_models": "python scripts/run_multi_model.py --models MODEL_A MODEL_B --limit 12 --repetitions 2",
            "confidence_intervals": "python scripts/compute_confidence_intervals.py results/solo_trajectories_*.jsonl",
        },
        "caveat": "Real-model outputs depend on provider versions and model snapshots; the frozen held-out run is intentionally not included in the development manifest.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {output} ({len(records)} files)")


if __name__ == "__main__":
    main()
