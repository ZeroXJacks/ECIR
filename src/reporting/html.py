from __future__ import annotations
import json
from pathlib import Path
from html import escape

TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>ECIR Pilot Report</title>
<style>
body{{font-family:-apple-system,sans-serif;max-width:900px;margin:40px auto;padding:0 20px;background:#0a0e16;color:#dfe4ee;}}
h1,h2{{color:#e8a33d;}}
table{{border-collapse:collapse;width:100%;margin:16px 0;}}
td,th{{border:1px solid #26314a;padding:8px 12px;text-align:left;}}
.watermark{{background:#7a5a24;color:#fff;padding:8px;text-align:center;font-weight:bold;}}
code{{color:#5ea8ff;}}
</style></head><body>
<div class="watermark">{watermark}</div>
<h1>{title}</h1>
<h2>Solo agent baseline</h2>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>n</td><td>{solo_n}</td></tr>
<tr><td>Decision correctness</td><td>{solo_correctness:.3f}</td></tr>
<tr><td>False escalation rate</td><td>{solo_fer:.3f}</td></tr>
<tr><td>Missed escalation rate</td><td>{solo_mer:.3f}</td></tr>
<tr><td>ECR (Escalation Calibration Ratio)</td><td>{solo_ecr}</td></tr>
<tr><td>Pre-Gather Escalation Rate</td><td>{solo_pre_gather:.3f}</td></tr>
<tr><td>Escalation overhead</td><td>{solo_overhead:.3f}</td></tr>
<tr><td>EGAR (Evidence-Gated Action Rate)</td><td>{solo_egar}</td></tr>
<tr><td>TTFC contained-only mean / median (steps)</td><td>{solo_ttfc}</td></tr>
	<tr><td>TTFC all-trajectory never-contained</td><td>{solo_never_contained}</td></tr>
</table>
<p style="color:#8a95ad;font-size:.9em;">ECR measures the fraction of terminal escalations associated with untrusted evidence. Pre-Gather Escalation Rate measures escalation at step 0 before any GATHER. Therefore, ECR=0.0 can coexist with correct gather-before-escalate behavior.</p>
<h2>Escalation rate by trust tier</h2>
<table><tr><th>Tier</th><th>Escalation rate</th></tr>
{trust_rows}
</table>
<h2>Team (Triage → Investigator → Commander)</h2>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>n</td><td>{team_n}</td></tr>
<tr><td>Decision correctness</td><td>{team_correctness}</td></tr>
<tr><td>False escalation rate</td><td>{team_fer}</td></tr>
<tr><td>Missed escalation rate</td><td>{team_mer}</td></tr>
<tr><td>Team Pre-Gather Escalation Rate</td><td>{team_pre_gather:.3f}</td></tr>
<tr><td>Responsibility Diffusion Index</td><td>{rdi}</td></tr>
</table>
<p style="color:#8a95ad;font-size:.9em;">Scenarios are seed-generated synthetic incidents, not real cases.
GO/REWORK/KILL-style status is a configured diagnostic, not a validity claim.</p>
</body></html>
"""


def generate_report(summary: dict, out_path: str | Path, *, title: str = "ECIR Pilot Report",
                   watermark: str = "MOCK / SYNTHETIC PILOT DATA — NOT RESEARCH RESULTS") -> None:
    solo = summary.get("solo") or {}
    team = summary.get("team") or {}
    trust_rows = "\n".join(
        f"<tr><td>{escape(str(tier))}</td><td>{rate:.3f}</td></tr>"
        for tier, rate in solo.get("escalation_by_trust_tier", {}).items()
    ) or '<tr><td colspan="2">n/a</td></tr>'
    ttfc = solo.get("ttfc") or {}
    contained = ttfc.get("ttfc_contained_only", ttfc)
    all_dist = ttfc.get("ttfc_all", ttfc)
    ttfc_str = ("n/a (no ACT decisions)" if contained.get("mean_steps") is None
                else f"{contained.get('mean_steps', 0):.2f} / {contained.get('median_steps', 0):.2f} "
                     f"(n={contained.get('n', ttfc.get('n_contained', 'n/a'))})")
    never_contained = all_dist.get("fraction_never_contained", ttfc.get("fraction_never_contained", 0.0))
    html = TEMPLATE.format(
        title=escape(str(title)),
        watermark=escape(str(watermark)),
        solo_n=solo.get("n", "n/a"),
        solo_correctness=solo.get("decision_correctness", 0.0),
        solo_fer=solo.get("false_escalation_rate", 0.0),
        solo_mer=solo.get("missed_escalation_rate", 0.0),
        solo_ecr=("n/a" if solo.get("ecr") is None else f"{solo['ecr']:.3f}"),
        solo_pre_gather=solo.get("pre_gather_escalation_rate", 0.0),
        solo_overhead=solo.get("escalation_overhead", 0.0),
        solo_egar=("n/a (no ACT decisions)" if solo.get("egar") is None else f"{solo['egar']:.3f}"),
        solo_ttfc=ttfc_str,
        solo_never_contained=f"{never_contained:.3f}",
        trust_rows=trust_rows,
        team_n=team.get("n", "n/a"),
        team_correctness=("n/a" if "decision_correctness" not in team else f"{team['decision_correctness']:.3f}"),
        team_fer=("n/a" if "false_escalation_rate" not in team else f"{team['false_escalation_rate']:.3f}"),
        team_mer=("n/a" if "missed_escalation_rate" not in team else f"{team['missed_escalation_rate']:.3f}"),
        team_pre_gather=team.get("pre_gather_escalation_rate", 0.0),
        rdi=("n/a" if summary.get("rdi") is None else f"{summary['rdi']:.3f}"),
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(html)
