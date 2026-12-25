"""Qiskit 2.x plugin showcase: BackendV2, BaseSamplerV2, and transpiler init plugin."""

from __future__ import annotations

import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import BackendSamplerV2
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.transpiler.preset_passmanagers.plugin import list_stage_plugins

from qiskit_qlink import PhotonicLinkProvider


def main() -> None:
    provider = PhotonicLinkProvider()
    print("Available photonic backends:", [b.name for b in provider.backends()])
    print("Registered Qiskit init plugins:", list_stage_plugins("init"))

    backend = provider.get_backend("yin_2017_micius_1203km")
    sampler = provider.sampler("yin_2017_micius_1203km", default_shots=4096, seed=2017)

    # Parameterized Bell analyzer circuit
    theta = Parameter("theta")
    qc = QuantumCircuit(2, 2, name="micius_bell_sweep")
    qc.h(0)
    qc.x(1)
    qc.cx(0, 1)
    qc.z(0)
    qc.ry(-theta, 1)
    qc.measure([0, 1], [0, 1])

    # Transpile against the physical optical Target
    init_method = (
        "qiskit_qlink" if "qiskit_qlink" in list_stage_plugins("init") else "default"
    )
    pm = generate_preset_pass_manager(
        optimization_level=1,
        backend=backend,
        init_method=init_method,
    )
    compiled = pm.run(qc)

    # Run parameterized sweep through native BaseSamplerV2
    angles = np.linspace(0.0, math.pi, 5)
    pub_result = sampler.run([(compiled, angles, 4096)]).result()[0]
    for idx, angle in enumerate(angles):
        counts = pub_result.data.c[idx].get_counts()
        same = counts.get("00", 0) + counts.get("11", 0)
        corr = (2 * same - 4096) / 4096
        print(f"  theta={angle:5.2f} rad -> E(theta) = {corr:+.3f}")

    # Interoperability with Qiskit's generic BackendSamplerV2 wrapper
    qc_static = QuantumCircuit(2, 2)
    qc_static.h(0)
    qc_static.cx(0, 1)
    qc_static.measure([0, 1], [0, 1])
    wrapped = BackendSamplerV2(backend=backend)
    w_counts = wrapped.run([(qc_static, None, 1024)]).result()[0].data.c.get_counts()
    print("BackendSamplerV2 interop counts:", w_counts)


if __name__ == "__main__":
    main()
