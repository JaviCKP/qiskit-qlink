# Changelog

All notable changes to `qiskit-qlink` are documented in this file.

## [0.1.0] - 2026-12-24

### Added
- Standalone physical-layer optical quantum link simulation engine on Qiskit 2.x (`qiskit>=2.0,<3.0`) with zero external domain dependencies.
- Immutable scenario specification (`LinkScenario`, `SourceSpec`, `ChannelSpec`, `DetectorSpec`, `TimingSpec`) with deterministic SHA-256 `canonical_digest()` and compositional link splitting `ChannelSpec.split(f)`.
- Physical propagation models across five media: `IdealChannel`, `FiberChannel`, `SpaceChannel`, `FreeSpaceChannel` (focused Gaussian TEM00 + log-normal scintillation + Rayleigh pointing jitter), `SatelliteChannel` (spherical-Earth slant atmospheric column), and `UnderwaterChannel`.
- Multi-detector optical benches (`ThresholdDetector`, `SquashingReceiver` with `dual_active` 2-SPAD and `quad_passive` 4-SPAD PBS architectures, non-paralyzable dead time, exponential afterpulsing, and Beaudry-Moroder-Lutkenhaus double-click squashing).
- Three-tier equivalence-grouped Qiskit 2.x execution (`grouped_qiskit`, `statevector_qiskit`, `count_space_qiskit`) plus `inspect_quantum_link` (OpenQASM 2.0, Kraus density matrices, Bloch vectors, purity, and fidelity).
- Four zero-free-parameter experimental entanglement benchmarks: `hubel_2007_100km_fiber`, `inagaki_2013_300km_fiber`, `fedrizzi_2009_tenerife_144km`, and `yin_2017_micius_1203km`.
- Native Qiskit 2.x plugin interfaces: `PhotonicLinkBackend(BackendV2)`, `PhotonicLinkSamplerV2(BaseSamplerV2)`, `PhotonicLinkProvider`, `PhotonicChannelPass(TransformationPass)`, and `PhotonicLinkInitPlugin(PassManagerStagePlugin)` registered via `qiskit.transpiler.init`.
- CLI (`qiskit-qlink presets|run|inspect|validate|ecosystem-check`) and full publication dataset/figure reproducibility pipeline under `paper/`.
