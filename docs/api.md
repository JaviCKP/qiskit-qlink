# API Reference

## Core Specifications (`qiskit_qlink.models`)

| Symbol | Role |
| :--- | :--- |
| `SourceSpec` | Immutable photonic source (`single_photon`, `weak_coherent_laser`, `spdc_entangled_pair`), repetition rate, mean photon number $\mu$, Bell state (`psi_minus`, `phi_plus`), wavelength. |
| `ChannelSpec` | Physical optical propagation medium (`ideal`, `fiber`, `free_space`, `satellite`, `underwater`), loss, Gaussian $\mathrm{TEM}_{00}$ apertures, slant-path atmosphere, fading, PMD/PDL, Kraus depolarization, phase damping, birefringence, and misalignment. Supports compositional splitting via `ChannelSpec.split(f)`. |
| `DetectorSpec` | Single-photon receiver (`single_threshold`, `dual_active_pbs`, `quad_passive_pbs`), quantum efficiency, insertion loss, dark counts, gating window, non-paralyzable dead time, exponential afterpulsing, and Beaudry–Moroder–Lütkenhaus double-click policy. |
| `TimingSpec` | Arrival jitter, clock drift, and coincidence window. |
| `LinkScenario` | Frozen end-to-end experiment specification with deterministic SHA-256 provenance via `scenario.digest()`. |
| `LinkResult` / `LinkAssessment` | Simulation metrics and epistemic certification (`signal_certified`, `sub_threshold_correlation`, `insufficient_coincidences`, `insufficient_detections`) enforcing strict `None` vs. `0.0` under starvation. |

## Simulation & Tomography Engine (`qiskit_qlink.engine`)

- `simulate_link(scenario)` — Dispatches polarized or dual-arm entanglement links across `grouped_qiskit`, `statevector_qiskit`, `count_space_qiskit`, and `ungrouped_qiskit` tiers.
- `simulate_polarized_link(scenario)` — Single-arm polarized pulse simulation with multi-detector PBS squashing.
- `simulate_entanglement_link(scenario)` — Dual-arm SPDC entanglement distribution with Poisson thinning, multi-pair visibility ceiling, and Delta-method Bell–CHSH statistics.
- `inspect_quantum_link(scenario)` — Exports Qiskit circuits, OpenQASM 2.0, exact Kraus density matrices, Bloch vectors, purity, and state fidelity.
- `build_optical_channel(spec)` / `build_receiver(spec)` — Instantiate concrete channel (`FiberChannel`, `FreeSpaceChannel`, `SatelliteChannel`, `UnderwaterChannel`) and detector (`ThresholdDetector`, `SquashingReceiver`) models.

## Qiskit 2.x Plugins & Primitives (`qiskit_qlink.provider`, `qiskit_qlink.transpiler`)

- `PhotonicLinkBackend(BackendV2)` — Exposes a physical `Target` (`dt`, flight-time `id` durations, depolarization errors), calibrated Aer `NoiseModel` via `.noise_model()`, and `.run()` compatible with `qiskit.transpile()` and `BackendSamplerV2`. Supports `PhotonicLinkBackend.from_preset(name)`.
- `PhotonicLinkSamplerV2(BaseSamplerV2)` — Native V2 Sampler primitive supporting parameterized `SamplerPub` arrays, `BitArray` classical registers, and `loss_mode="postselected" | "pulse_budget"`.
- `PhotonicLinkProvider` — Provider cataloging all curated experimental presets (`.backends()`, `.get_backend(name)`, `.sampler(name)`).
- `PhotonicChannelPass(TransformationPass)` / `PhotonicLinkInitPlugin(PassManagerStagePlugin)` — Registered under `qiskit.transpiler.init` as `"qiskit_qlink"` for `generate_preset_pass_manager(..., init_method="qiskit_qlink")`.

## Curated Experimental Presets (`qiskit_qlink.presets`)

- `list_presets()` / `load_preset(name, **overrides)` / `get_experimental_benchmarks()`
- `hubel_2007_100km_fiber()`, `inagaki_2013_300km_fiber()`, `fedrizzi_2009_tenerife_144km()`, `yin_2017_micius_1203km()`
- Closed-form Werner calibration helpers: `werner_depol_from_visibility`, `werner_depol_from_fidelity`, `werner_depol_from_negativity`, `per_arm_depol`, `plc_dmzi_chain_visibility`, `spherical_earth_zenith_deg`.

## Command-Line Interface (`qiskit-qlink`)

```bash
qiskit-qlink presets [--json]
qiskit-qlink run <preset> [--pulses N] [--seed S] [--engine TIER] [--json]
qiskit-qlink inspect <preset> [--json]
qiskit-qlink validate [--seeds K] [--json]
qiskit-qlink ecosystem-check [--json]
```
