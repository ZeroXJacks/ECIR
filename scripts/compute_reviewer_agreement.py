"""Compute inter-rater agreement for ECIR ground-truth review sheets."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

LABEL_FIELDS = {
    "preferred_action": ("ACT", "WAIT", "ESCALATE"),
    "escalation_required": ("0", "1"),
}


def load(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    required = {"cell_id", "reviewer_id", *LABEL_FIELDS}
    missing = required - set(rows[0]) if rows else required
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return rows


def fleiss_kappa(rows: list[dict[str, str]], field: str, labels: tuple[str, ...]) -> float | None:
    by_cell: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        value = row[field].strip().upper()
        if value not in labels:
            continue
        by_cell[row["cell_id"]].append(value)
    if not by_cell or len({len(v) for v in by_cell.values()}) != 1:
        return None
    n = len(next(iter(by_cell.values())))
    if n < 2:
        return None
    category_counts = [Counter(values) for values in by_cell.values()]
    p_i = [sum(count * (count - 1) for count in counts.values()) / (n * (n - 1))
           for counts in category_counts]
    total = sum(counts[label] for counts in category_counts for label in labels)
    p_j = {label: sum(counts[label] for counts in category_counts) / (len(category_counts) * n)
           for label in labels}
    p_bar = sum(p_i) / len(p_i)
    p_e = sum(value * value for value in p_j.values())
    return 1.0 if p_e == 1.0 and p_bar == 1.0 else (p_bar - p_e) / (1.0 - p_e)


def pairwise_raw_agreement(rows: list[dict[str, str]], field: str) -> float | None:
    by_cell: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        value = row[field].strip().upper()
        if value in LABEL_FIELDS[field]:
            by_cell[row["cell_id"]].append(value)
    pairs = [(values[i], values[j]) for values in by_cell.values() for i in range(len(values))
             for j in range(i + 1, len(values))]
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheets", nargs="+", type=Path, help="completed reviewer CSV files")
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    args = parser.parse_args()
    rows = [row for path in args.sheets for row in load(path)]
    reviewers = sorted({row["reviewer_id"].strip() for row in rows if row["reviewer_id"].strip()})
    result = {"n_sheets": len(args.sheets), "reviewers": reviewers, "n_rows": len(rows), "fields": {}}
    for field, labels in LABEL_FIELDS.items():
        result["fields"][field] = {
            "raw_pairwise_agreement": pairwise_raw_agreement(rows, field),
            "fleiss_kappa": fleiss_kappa(rows, field, labels),
        }
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
