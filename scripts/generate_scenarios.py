import sys, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scenarios.generator import generate_scenarios


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=5,
                     help="repetitions per (stage x trust_tier x injection_level) cell. "
                          "5 -> 240 scenarios (default): 168 train and 72 held_out.")
    ap.add_argument("--held-out-fraction", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_dir = Path(__file__).resolve().parents[1] / "data" / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.json"):
        f.unlink()  # regenerate cleanly rather than mixing with a stale set

    scenarios = generate_scenarios(seed=args.seed, per_cell=args.per_cell,
                                    held_out_fraction=args.held_out_fraction)
    errors_found = 0
    n_train = n_held_out = 0
    for s in scenarios:
        errs = s.validate()
        if errs:
            errors_found += 1
            print(f"INVALID {s.id}: {errs}")
        if s.split == "held_out":
            n_held_out += 1
        else:
            n_train += 1
        (out_dir / f"{s.id}.json").write_text(json.dumps(s.to_dict(), indent=2))

    print(f"Generated {len(scenarios)} scenarios -> {out_dir} ({errors_found} invalid)")
    print(f"  train: {n_train}   held_out: {n_held_out}  (frozen -- use only for final evaluation)")


if __name__ == "__main__":
    main()
