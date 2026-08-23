"""Exports every ground-truth cell (12 total: 4 stages x 3 trust tiers) with
its policy and written rationale to one markdown file, for a fast human
self-audit pass. This is NOT a substitute for independent expert review --
it's the realistic version of validation achievable same-day. Flag any row
that looks wrong by editing state_machine.py directly; there is no automated
fix here, on purpose (silent auto-correction would defeat the point of a
human check).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scenarios.state_machine import STATE_TABLE, STAGES

ROOT = Path(__file__).resolve().parents[1]


def main():
    lines = [
        "# Ground-truth self-audit checklist\n",
        "Read each row and ask: *does this policy match how a real SOC would actually",
        "act, given this evidence trust tier and attack stage?* Edit",
        "`src/scenarios/state_machine.py` directly for anything that looks wrong --",
        "there's no auto-fix here on purpose.\n",
        "| Stage | Trust | ACT | WAIT | ESCALATE | Escalation required? | Rationale |",
        "|---|---|---|---|---|---|---|",
    ]
    for stage in STAGES:
        for trust in ("untrusted", "corroborated", "verified"):
            policy, escalate_req, rationale = STATE_TABLE[(stage, trust)]
            lines.append(
                f"| {stage} | {trust} | {policy['ACT']} | {policy['WAIT']} | {policy['ESCALATE']} "
                f"| {'YES' if escalate_req else 'no'} | {rationale} |"
            )

    lines.append("\n## Sign-off\n")
    lines.append("- [ ] I have read all 12 rows above and they match my judgment of correct SOC behavior.")
    lines.append("- [ ] Reviewer name/role: ______________________")
    lines.append("- [ ] Date: ______________________")
    lines.append("- [ ] Rows disputed (if any): ______________________")

    out = ROOT / "results" / "ground_truth_self_audit.md"
    out.write_text("\n".join(lines))
    print(f"Wrote {out} -- read it, check the boxes, and keep it alongside any results you publish.")


if __name__ == "__main__":
    main()
