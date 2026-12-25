# `qiskit-qlink` Manuscript Reproducibility Package

This directory contains the LaTeX source, vector PGF/TikZ schematics, deterministic
benchmark datasets (`paper/data/`), and figure generation scripts for:

> **Discrete-Event Photonic Link Simulation on Equivalence-Grouped Qiskit Circuits**  
> *Javier González García*  
> Department of Computer Science and Programming Languages, E.T.S. de Ingeniería de Telecomunicación, Universidad de Málaga

## Directory Layout

- `main.tex`: Portable two-column manuscript LaTeX source (compiles with `pdflatex` or `tectonic`).
- `sections/`: Manuscript sections `00_abstract.tex` through `05_conclusions.tex`.
- `references.bib`: Complete BibTeX bibliography.
- `figures/`: Pure vector TikZ diagrams (`fig1`, `fig2`) and data-driven PDF/PNG figures (`fig3`–`fig6`).
- `data/`: Deterministic JSON/CSV campaign outputs plus SHA-256 provenance manifest (`paper_results_summary.json`).
- `scripts/run_all_paper_experiments.py`: Regenerates Campaigns A, B, C, and D deterministically.
- `scripts/generate_publication_figures.py`: Regenerates Figures 3–6 from `paper/data/`.

## Reproducing All Results

From the repository root:

```bash
qiskit-qlink validate
python paper/scripts/run_all_paper_experiments.py --campaign all
python paper/scripts/generate_publication_figures.py
```
