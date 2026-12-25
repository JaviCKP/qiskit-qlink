# `qiskit-qlink`

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Qiskit 2.x](https://img.shields.io/badge/Qiskit-%3E%3D2.0%2C%3C3.0-6929C4.svg?logo=qiskit)](https://www.ibm.com/quantum/qiskit)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![CI](https://github.com/JaviCKP/qiskit-qlink/actions/workflows/ci.yml/badge.svg)](https://github.com/JaviCKP/qiskit-qlink/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-6929C4.svg)](https://javickp.github.io/qiskit-qlink/)

**Discrete-event photonic quantum link and entanglement distribution simulator with native Qiskit 2.x `BackendV2`, `BaseSamplerV2`, and transpiler plugins.**

`qiskit-qlink` bridges the structural gap between gate-based Qiskit 2.x quantum circuits and physical-layer optical quantum communication links. It separates variable photon-number Fock spaces, multi-medium optical propagation (fiber, turbulent free-space, slant-path LEO satellite, underwater), and non-Markovian SPAD/PBS receiver physics from equivalence-grouped Qiskit circuits and Kraus density-matrix evolution.

---

## Key Capabilities

- **Native Qiskit 2.x Plugins & V2 Primitives:**
  - `PhotonicLinkBackend(BackendV2)` with physical `Target` flight times, Kraus depolarization rates, Aer `NoiseModel` generation, `transpile()` compatibility, and `BackendSamplerV2` interop.
  - `PhotonicLinkSamplerV2(BaseSamplerV2)` accepting standard Qiskit V2 PUBs `(circuit, parameter_values, shots)` and returning `BitArray` classical samples plus optical loss and erasure diagnostics.
  - `PhotonicLinkInitPlugin` registered under `qiskit.transpiler.init` (`init_method="qiskit_qlink"`), automatically injecting calibrated optical polarization rotations and channel markers.
- **Three-Tier Equivalence-Grouped Qiskit Execution:**
  - `grouped_qiskit`: collapses identical circuit shots into at most 8 single-qubit or 4 two-qubit equivalence classes for Aer `SamplerV2` (**34.7x** direct speedup over ungrouped dispatch at 2,048 pairs).
  - `statevector_qiskit`: lazy survivor filtering coupled to cached Qiskit `Statevector` / Aer Kraus density-matrix Born tables (**9.16M–26.4M pulses/s** at 20 dB loss).
  - `count_space_qiskit`: exact 64-bit multinomial count-space coupling simulating full **$6.25 \times 10^9$-pair orbital satellite passes in 13.3 ms** with flat $O(1)$ memory (**0.127 MiB**).
- **Four Zero-Free-Parameter Experimental Benchmarks:** Reproduces published entanglement visibility, coincidence rate, state fidelity, and Bell–CHSH violations across telecom fiber (100 km, 300 km), turbulent free-space (144 km), and LEO satellite (1,203 km) links with zero fitted parameters.
- **Epistemic Statistical Rigor:** Analytical Delta-method CHSH 95% confidence intervals and local-realism $p$-values, enforcing strict `None` vs. `0.0` separation under high-loss coincidence starvation.

---

## Installation

Install directly from GitHub:

```bash
pip install "git+https://github.com/JaviCKP/qiskit-qlink.git"
# With Qiskit Aer noise simulation and plotting support:
pip install "qiskit-qlink[aer,plot] @ git+https://github.com/JaviCKP/qiskit-qlink.git"
```

Or clone and develop locally with [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/JaviCKP/qiskit-qlink.git
cd qiskit-qlink
uv sync --extra aer --extra plot --extra dev
```

---

## 30-Second Quickstart

### 1. Physical Entanglement Link & Kraus Tomography

```python
from qiskit_qlink import (
    ChannelSpec,
    DetectorSpec,
    LinkScenario,
    SourceSpec,
    inspect_quantum_link,
    per_arm_depol,
    plc_dmzi_chain_visibility,
    simulate_link,
    werner_depol_from_visibility,
)

p_arm = per_arm_depol(
    werner_depol_from_visibility(plc_dmzi_chain_visibility(20.0, stages=3))
)
arm = ChannelSpec(
    medium="fiber",
    distance_km=150.0,
    attenuation_db_km=0.205,
    fixed_loss_db=1.25,
    depolarizing_prob=p_arm,
)
scenario = LinkScenario(
    mode="dual_arm_entanglement",
    source=SourceSpec(
        kind="spdc_entangled_pair",
        repetition_rate_hz=2.0e9,
        mean_photon_number=0.10,
        bell_state="phi_plus",
    ),
    arm_a_channel=arm,
    arm_b_channel=arm,
    detector=DetectorSpec(
        efficiency=0.20,
        receiver_insertion_loss_db=3.0,
        dark_count_rate_hz=15.0,
        gating_window_s=100e-12,
    ),
    pulses=1_500_000_000_000,
    execution_engine="count_space_qiskit",
)
result = simulate_link(scenario)
tomography = inspect_quantum_link(scenario)
print(f"V={result.visibility:.4f}, S={result.chsh_s:.3f} +/- {result.chsh_se:.3f}")
```

### 2. Native Qiskit 2.x `BaseSamplerV2`, `BackendV2` & Transpiler Plugin

```python
from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_qlink import PhotonicLinkProvider

provider = PhotonicLinkProvider()
backend = provider.get_backend("inagaki_2013_300km_fiber")
sampler = provider.sampler("inagaki_2013_300km_fiber", default_shots=4096)

qc = QuantumCircuit(2, 2)
qc.h(0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])

# Transpile using the registered qiskit.transpiler.init entry-point plugin
pm = generate_preset_pass_manager(
    optimization_level=1,
    backend=backend,
    init_method="qiskit_qlink",
)
compiled = pm.run(qc)

# Execute via native Qiskit V2 Sampler primitive
pub_result = sampler.run([(compiled, None, 4096)]).result()[0]
print("Counts:", pub_result.data.c.get_counts())
print("Optical link metadata:", pub_result.metadata["photonic_link"])
```

See also the interactive Jupyter tutorial in [`examples/qiskit_qlink_tutorial.ipynb`](examples/qiskit_qlink_tutorial.ipynb) and the hosted documentation at [`https://javickp.github.io/qiskit-qlink/`](https://javickp.github.io/qiskit-qlink/).

---

## Experimental Validation Benchmarks

Run all four zero-free-parameter benchmarks from the CLI:

```bash
qiskit-qlink validate
qiskit-qlink ecosystem-check
```

| Preset | Experiment & Medium | Published Metric | `qiskit-qlink` (10-seed mean) |
| :--- | :--- | :--- | :--- |
| `hubel_2007_100km_fiber` | Hübel et al., *Opt. Express* (2007) — 100 km fiber | Raw $V = 89\%$ | $V = 89.97\% \pm 0.24\%$ |
| `inagaki_2013_300km_fiber` | Inagaki et al., *Opt. Express* (2013) — 300 km DSF fiber (64 dB) | $V = 84\%$, $S = 2.41 \pm 0.14$ | $V = 85.39\% \pm 2.87\%$, $S = 2.415 \pm 0.081$ |
| `fedrizzi_2009_tenerife_144km` | Fedrizzi et al., *Nat. Phys.* (2009) — 144 km FSO (64 dB) | $S = 2.612 \pm 0.114$ | $S = 2.627 \pm 0.027$ |
| `yin_2017_micius_1203km` | Yin et al. / *Micius*, *Science* (2017) — 1,203 km LEO satellite | $R_c = 1.1\text{ Hz}$, $F = 0.869 \pm 0.085$, $S = 2.37 \pm 0.09$ | $R_c = 1.096 \pm 0.022\text{ Hz}$, $F = 0.894 \pm 0.020$, $S = 2.429 \pm 0.074$ |

---

## Command-Line Interface

```bash
qiskit-qlink presets                             # List curated experimental presets
qiskit-qlink run yin_2017_micius_1203km --json   # Simulate a preset with JSON provenance
qiskit-qlink inspect inagaki_2013_300km_fiber    # OpenQASM 2.0 + Kraus tomography
qiskit-qlink validate                            # Validate all 4 published benchmarks
qiskit-qlink ecosystem-check                     # Verify Qiskit 2.x BackendV2/SamplerV2/plugin compliance
```

---

## Reproducing the Paper

All campaign datasets and vector figures from the accompanying paper live under [`paper/`](paper/):

```bash
python paper/scripts/run_all_paper_experiments.py --campaign all
python paper/scripts/generate_publication_figures.py
```

---

## Citation

If you use `qiskit-qlink` in academic work, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@article{gonzalez2026qiskitqlink,
  title   = {Discrete-Event Photonic Link Simulation on Equivalence-Grouped Qiskit Circuits},
  author  = {Gonz{\'a}lez Garc{\'i}a, Javier},
  year    = {2026}
}
```

---

## Contributing & License

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) (adhering to the [Qiskit Code of Conduct](https://qisk.it/coc)).
- **License:** [Apache License 2.0](LICENSE).
