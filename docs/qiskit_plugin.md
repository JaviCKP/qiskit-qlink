# Qiskit 2.x Plugin Guide

`qiskit-qlink` implements Qiskit's modern V2 provider, primitive, and transpiler
stage plugin interfaces so optical quantum links integrate seamlessly into
standard Qiskit 2.x workflows.

## 1. `PhotonicLinkBackend` (`BackendV2`)

```python
from qiskit import QuantumCircuit, transpile
from qiskit.primitives import BackendSamplerV2
from qiskit_qlink import PhotonicLinkBackend

backend = PhotonicLinkBackend.from_preset("inagaki_2013_300km_fiber")

qc = QuantumCircuit(2, 2)
qc.h(0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])

compiled = transpile(qc, backend=backend)
counts = backend.run(compiled, shots=2048).result().get_counts()

# Compatible with Qiskit's built-in BackendSamplerV2
wrapped = BackendSamplerV2(backend=backend)
pub_res = wrapped.run([(compiled, None, 1024)]).result()[0]
```

## 2. `PhotonicLinkSamplerV2` (`BaseSamplerV2`)

Accepts standard Qiskit V2 PUBs `(circuit, parameter_values, shots)` with two
loss accounting modes:

- `loss_mode="postselected"` (default): `shots` counts detected/coincidence
  events and reports the required emitted pulse budget and accidental background
  fraction in `pub_result.metadata["photonic_link"]`.
- `loss_mode="pulse_budget"`: `shots` represents emitted optical pulses and
  explicitly records photon vacuum erasure (`photons_erased` vs.
  `photons_detected`).

```python
from qiskit_qlink import PhotonicLinkProvider

provider = PhotonicLinkProvider(loss_mode="postselected")
sampler = provider.sampler("yin_2017_micius_1203km", default_shots=4096)
result = sampler.run([(qc, None, 4096)]).result()
print(result[0].data.c.get_counts())
print(result[0].metadata["photonic_link"])
```

## 3. Transpiler Entry-Point Plugin (`qiskit.transpiler.init`)

Installing `qiskit-qlink` registers `"qiskit_qlink"` under the
`qiskit.transpiler.init` entry point group:

```python
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.transpiler.preset_passmanagers.plugin import list_stage_plugins

assert "qiskit_qlink" in list_stage_plugins("init")

pm = generate_preset_pass_manager(
    optimization_level=1,
    backend=backend,
    init_method="qiskit_qlink",
)
compiled = pm.run(qc)
```

Verify all plugin contracts at any time with:

```bash
qiskit-qlink ecosystem-check
```
