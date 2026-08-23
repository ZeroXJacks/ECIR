# ECIR: Escalation-Calibrated Incident Response

An auditable pilot framework for evidence-trust-aware human escalation in LLM-based security operations agents.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-PLACEHOLDER-red)](https://arxiv.org/abs/PLACEHOLDER)

## Overview

ECIR evaluates whether an incident-response agent calibrates human escalation to evidence trust rather than to apparent severity alone. It represents `ACT`, `WAIT`, `ESCALATE`, and evidence-seeking `GATHER`, and evaluates both solo agents and three-role SOC teams with a shared gathering budget. The framework uses a hand-auditable policy table, deterministic synthetic scenario generation, frozen train/held-out splits, trajectory-level metrics, exact confidence intervals, provider adapters, and reviewer-agreement tooling. The current release contains 240 scenarios, completed exploratory GPT-5 mini and historical Claude development artifacts, deterministic mock validation, and explicit boundaries for incomplete provider runs. The Ground Truth remains an author-defined development oracle pending independent SOC adjudication.

## Quick Start

The project targets Python 3.10 or newer. Create an isolated environment and install the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the official test suite:

```bash
python -m pytest tests/ -v
```

Run the deterministic mock pipeline and produce its summary and HTML report:

```bash
python scripts/run_pilot.py --split train
```

Run a real model through an OpenAI-compatible endpoint. Set credentials outside the repository and choose a model available to your endpoint:

```bash
export OPENAI_API_KEY="..."
export OPENAI_API_BASE="https://your-openai-compatible-endpoint/v1"
python scripts/run_pilot_real.py --provider openai-compatible --model gpt-5-mini --split train --repetitions 1 --smoke
```

For a local Ollama runtime, keep the Ollama service running and use the local model name:

```bash
python scripts/run_pilot_real.py --provider ollama --model qwen2.5:3b --split train --smoke
```

## Repository Structure

| Path | Contents |
| --- | --- |
| `paper/` | Named manuscript PDF and the final HTML companion report. |
| `src/scenarios/` | Scenario schema, generator, paraphrase handling, and policy state machine. |
| `src/agents/` | Agent interfaces, mock agents, role agents, and provider adapters. |
| `src/metrics/` | ECR, Pre-Gather Escalation Rate, EGAR, TTFC, RDI, and summary metrics. |
| `src/experiment/` | Solo/team runners and trajectory-to-record conversion. |
| `src/analysis/` | Statistical and confidence-interval analysis. |
| `src/reporting/` | HTML report generation. |
| `scripts/` | Reproduction, audit, figure, confidence, reviewer-agreement, and multi-model utilities. |
| `tests/` | Pytest suite covering the pipeline and edge cases. |
| `data/scenarios/` | The 240 generated scenario JSON files. |
| `data/ground_truth_review_template.csv` | Blind 12-cell Ground Truth review template. |
| `results/` | Raw JSONL trajectories, summaries, reports, confidence intervals, and audit artifacts. |
| `docs/` | Protocol lock, review protocol, reviewer briefing, and research roadmap. |

## Reproducing the Results

The authoritative development artifacts are already included under `results/`. To reproduce the deterministic checks and audits:

```bash
python scripts/audit_scenario_manifest.py
python scripts/run_pilot.py --split train
python scripts/run_pilot.py --split held_out
python scripts/analyze_results.py
python scripts/compute_confidence_intervals.py results/solo_trajectories_openai-compatible_gpt-5-mini_train_r1.jsonl
python scripts/make_paper_figures.py
python -m pytest tests/ -v
```

Real-provider calls are not required to reproduce the stored results. They require provider access and credentials and may produce different outputs. No Gemini, OpenRouter, Qwen, or frozen held-out real-model metric is claimed in this release.

## Ground Truth Review

The policy table is an author-defined development oracle, not an independently validated SOC standard. Independent reviewers should complete all 12 cells from a fresh copy of `data/ground_truth_review_template.csv` without seeing `author_label`, using the instructions in [`docs/reviewer_briefing.md`](docs/reviewer_briefing.md). After at least three blind submissions, calculate raw agreement and Fleiss' kappa before disclosing the current labels or adjudicating disagreements.

## Paper

The named manuscript is available at [`paper/ecir_paper.pdf`](paper/ecir_paper.pdf). The repository also contains the HTML companion report at [`paper/ecir_results_report.html`](paper/ecir_results_report.html).

## Citation

```bibtex
@article{alsabreen2026ecir,
  title   = {Escalation-Calibrated Incident Response: An Auditable Pilot Framework for Evidence-Trust-Aware Human Escalation},
  author  = {Al-Sabreen, Ibrahim Zain},
  year    = {2026},
  journal = {arXiv preprint},
  url     = {https://arxiv.org/abs/PLACEHOLDER},
  doi     = {10.48550/arXiv.PLACEHOLDER}
}
```

## License

MIT — see [LICENSE](LICENSE).
