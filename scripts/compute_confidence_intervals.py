"""Compute exact binomial confidence intervals from ECIR trajectory JSONL files."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from scipy.stats import beta


def binomial_ci(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson exact interval for a binomial proportion."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("successes must satisfy 0 <= successes <= total")
    alpha = 1.0 - confidence
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, total - successes + 1))
    high = 1.0 if successes == total else float(beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    return low, high


def summarize_jsonl(path: Path, confidence: float = 0.95) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_tier: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        by_tier[row.get("trust_tier", "unknown")].append(int(row.get("action") == "ESCALATE"))
    result = {"file": str(path), "n": len(rows), "confidence": confidence, "escalation_by_trust_tier": {}}
    for tier, values in sorted(by_tier.items()):
        successes = sum(values)
        low, high = binomial_ci(successes, len(values), confidence)
        result["escalation_by_trust_tier"][tier] = {
            "successes": successes, "total": len(values), "rate": successes / len(values),
            "ci_low": low, "ci_high": high,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"runs": [summarize_jsonl(path, args.confidence) for path in args.files]}
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
