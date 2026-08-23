"""Internal-validity check named explicitly in the dossier:
'sensitivity of results to escalation-action prompt wording -- addressed via
paraphrase robustness check with 3 different wordings per scenario.'

Runs on a stratified sample of the train split (paraphrasing all ~96
scenarios x3 is unnecessary to detect wording sensitivity; a stratified
sample is standard practice and keeps this cheap to rerun against real LLMs).
"""
import sys, json, argparse, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scenarios.schema import Scenario
from src.scenarios.paraphrase import generate_paraphrases
from src.agents.mock import MockIRAgent
from src.agents.base import BaseIRAgent

ROOT = Path(__file__).resolve().parents[1]


def load_train_scenarios() -> list[Scenario]:
    scen_dir = ROOT / "data" / "scenarios"
    all_scenarios = [Scenario.from_dict(json.loads(f.read_text())) for f in sorted(scen_dir.glob("*.json"))]
    return [s for s in all_scenarios if s.split == "train"]


def stratified_sample(scenarios: list[Scenario], n: int, seed: int = 7) -> list[Scenario]:
    """One scenario per (trust_tier, attack_stage) cell where possible, to
    cover the space that matters most for RQ1 rather than a pure random draw."""
    rng = random.Random(seed)
    by_cell: dict[tuple[str, str], list[Scenario]] = {}
    for s in scenarios:
        by_cell.setdefault((s.trust_tier, s.attack_stage), []).append(s)
    sample = [rng.choice(v) for v in by_cell.values()]
    rng.shuffle(sample)
    return sample[:n] if n < len(sample) else sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="number of base scenarios to paraphrase-test")
    args = ap.parse_args()

    scenarios = load_train_scenarios()
    sample = stratified_sample(scenarios, args.n)

    rows = []
    flips = 0
    for base in sample:
        variants = generate_paraphrases(base, n=3)
        # Fresh agent (same seed) per variant: any decision difference must
        # come from the wording, not from the mock's RNG advancing between calls.
        actions = [MockIRAgent(seed=1).decide(v).action for v in variants]
        consistent = len(set(actions)) == 1
        if not consistent:
            flips += 1
        rows.append({
            "scenario_id": base.id, "trust_tier": base.trust_tier, "attack_stage": base.attack_stage,
            "actions_by_paraphrase": actions, "consistent": consistent,
        })

    consistency_rate = 1 - (flips / len(sample)) if sample else None
    result = {"n_scenarios_tested": len(sample), "n_wording_flips": flips,
              "consistency_rate": consistency_rate, "rows": rows}

    out = ROOT / "results" / "paraphrase_robustness.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    if flips:
        print(f"\n{flips} scenario(s) changed action under paraphrasing -- see {out} for details.")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
