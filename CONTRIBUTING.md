# Contributing to `qiskit-qlink`

Thank you for your interest in contributing to `qiskit-qlink`! This project is
actively maintained and welcomes bug reports, physical channel/detector models,
experimental validation presets, Qiskit 2.x plugin enhancements, and documentation
improvements.

## Support Expectations

- **Status:** Actively maintained (`experimental` / `4 - Beta` API while evolving toward `1.0`).
- **Qiskit Compatibility:** Tested continuously against Qiskit SDK `>=2.0,<3.0` and V2 Primitives (`BaseSamplerV2`, `BackendV2`, `Target`).
- **Response Policy:** Issues and pull requests are triaged by the maintainers via GitHub Issues.

## Local Development Setup

```bash
git clone https://github.com/JaviCKP/qiskit-qlink.git
cd qiskit-qlink
uv sync --extra aer --extra plot --extra dev
```

Or with standard `pip`:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[aer,plot,dev]"
```

## Quality Gates

Before opening a pull request, please ensure all checks pass locally:

```bash
ruff check src/ tests/ examples/ paper/scripts/
pytest --cov=src/qiskit_qlink -q
qiskit-qlink validate
qiskit-qlink ecosystem-check
```

## Scientific & Physical Modeling Standards

1. **Zero-free-parameter benchmarks:** New experimental presets must derive intrinsic optical depolarization in closed form from published state characterizations (e.g., baseline visibility, fidelity, or negativity) without fitted fudge factors.
2. **Epistemic rigor:** Undefined ratios (zero coincidences or empty CHSH settings) must return `None` rather than coercing to `0.0`.
3. **Deterministic provenance:** Every scenario must be representable as an immutable dataclass with a deterministic `canonical_digest()`.
4. **Code of Conduct:** All contributors agree to follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
