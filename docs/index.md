# `qiskit-qlink` Documentation

`qiskit-qlink` is an open-source physical-layer optical quantum link and
entanglement distribution simulator built on **Qiskit SDK 2.x** (`qiskit>=2.0,<3.0`).

## Architecture Overview

Rather than expanding gate-based circuit registers to encode variable photon
numbers and timing timestamps, `qiskit-qlink` couples two clean layers:

1. **Discrete-Event Photonic Track:** Tracks Fock-space photon/pair multiplicity,
   optical attenuation across fiber, turbulent free-space, slant-path LEO
   satellite, and underwater channels, plus non-Markovian SPAD dead time,
   exponential afterpulsing, and 2-/4-SPAD PBS squashing.
2. **Equivalence-Grouped Qiskit 2.x Track:** Evolves single- and two-qubit
   polarization states through at most 8 single-qubit or 4 two-qubit equivalence
   classes using Qiskit `Statevector`, Qiskit Aer `SamplerV2`, and exact Kraus
   `DensityMatrix` channels.

## Native Qiskit 2.x Interfaces

- `PhotonicLinkBackend(BackendV2)`: Physical `Target` + `run()` compatible with
  `qiskit.transpile()` and `BackendSamplerV2`.
- `PhotonicLinkSamplerV2(BaseSamplerV2)`: Native V2 Sampler primitive supporting
  parameterized PUBs, `BitArray` outputs, and optical loss/erasure metadata.
- `PhotonicLinkInitPlugin`: Registered `qiskit.transpiler.init` plugin
  (`init_method="qiskit_qlink"`).

## Next Steps

- Follow the [Quickstart](quickstart.md) to run a 300 km entanglement link in 30 seconds.
- Explore the [Qiskit 2.x Plugin Guide](qiskit_plugin.md) for `BackendV2`, `BaseSamplerV2`, and transpiler integration.
- Review the four zero-free-parameter [Experimental Benchmarks](benchmarks.md) or browse the [API Reference](api.md).
