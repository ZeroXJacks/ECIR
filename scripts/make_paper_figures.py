"""Create publication figures from stored ECIR real-model results."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path('/home/ubuntu/ecir_paper/figures')
OUT.mkdir(parents=True, exist_ok=True)

models = {
    'gpt-5-mini (n=50)': ROOT / 'results/summary_openai-compatible_gpt-5-mini_train_r1.json',
    'claude-sonnet-4-6 (n=24)': ROOT / 'results/summary_openai-compatible_claude-sonnet-4-6_train.json',
}
results = {name: json.loads(path.read_text())['solo'] for name, path in models.items()}
labels = list(results)
colors = ['#246a9c', '#c26d32']

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 11,
                     'axes.labelsize': 9, 'figure.dpi': 180})

# Figure 1: descriptive metrics from the completed GPT run and historical Claude run.
metric_names = ['Decision correctness', 'EGAR', 'Never contained']
metric_values = np.array([
    [results[m]['decision_correctness'], results[m]['egar'], results[m]['ttfc']['fraction_never_contained']]
    for m in labels
]) * 100
x = np.arange(len(metric_names))
width = 0.34
fig, ax = plt.subplots(figsize=(6.6, 3.25))
for i, (label, color) in enumerate(zip(labels, colors)):
    ax.bar(x + (i - 0.5) * width, metric_values[i], width, label=label, color=color)
for i in range(len(labels)):
    for j, v in enumerate(metric_values[i]):
        ax.text(x[j] + (i - 0.5) * width, v + 2.0, f'{v:.1f}', ha='center', va='bottom', fontsize=8)
ax.set_ylim(0, 110)
ax.set_ylabel('Percentage (%)')
ax.set_xticks(x, metric_names)
ax.set_title('Completed real-model development evidence')
ax.grid(axis='y', alpha=.25)
ax.legend(frameon=False, loc='upper right')
fig.tight_layout()
fig.savefig(OUT / 'model_metrics.png', bbox_inches='tight')
plt.close(fig)

# Figure 2: exact intervals from the stored confidence-interval artifact.
ci_path = ROOT / 'results/confidence_intervals_real_train24.json'
ci = json.loads(ci_path.read_text())['runs']
rows = []
for run in ci:
    name = 'gpt-5-mini (historical n=24)' if 'gpt-5-mini' in run['file'] else 'claude-sonnet-4-6 (historical n=24)'
    for tier, value in run['escalation_by_trust_tier'].items():
        rows.append((name, tier, value['rate'] * 100, value['ci_low'] * 100, value['ci_high'] * 100))
fig, ax = plt.subplots(figsize=(6.6, 3.35))
positions = np.arange(len(rows))
for pos, (name, tier, rate, low, high) in zip(positions, rows):
    color = colors[0] if name.startswith('gpt-5-mini') else colors[1]
    ax.errorbar(rate, pos, xerr=[[rate - low], [high - rate]], fmt='o', color=color,
                ecolor=color, capsize=3, markersize=5, linewidth=1.4)
ax.set_yticks(positions, [f'{name}\n{tier}' for name, tier, *_ in rows])
ax.set_xlabel('Escalation rate (%) with exact 95% CI')
ax.set_xlim(-5, 105)
ax.grid(axis='x', alpha=.25)
ax.set_title('Escalation by evidence-trust tier (historical CI slice)')
fig.tight_layout()
fig.savefig(OUT / 'escalation_confidence_intervals.png', bbox_inches='tight')
plt.close(fig)
print(f'Wrote {OUT / "model_metrics.png"}')
print(f'Wrote {OUT / "escalation_confidence_intervals.png"}')
