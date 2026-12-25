# Paper Reproducibility

All numerical datasets, SHA-256 checksums, and publication figures for
*Discrete-Event Photonic Link Simulation on Equivalence-Grouped Qiskit Circuits*
are versioned under `paper/`.

## Regenerating Datasets (Campaigns A–D)

```bash
python paper/scripts/run_all_paper_experiments.py --campaign all
```

Individual campaigns can also be executed independently:

```bash
python paper/scripts/run_all_paper_experiments.py --campaign A
python paper/scripts/run_all_paper_experiments.py --campaign B
python paper/scripts/run_all_paper_experiments.py --campaign C
python paper/scripts/run_all_paper_experiments.py --campaign D
```

## Regenerating Figures 3–6

```bash
python paper/scripts/generate_publication_figures.py
```

Outputs are written deterministically to `paper/data/` and `paper/figures/`
with SHA-256 hashes recorded in `paper/data/paper_results_summary.json`.
