"""Tests for native Qiskit 2.x BackendV2, BaseSamplerV2, and Transpiler plugins."""

from __future__ import annotations

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.primitives import BackendSamplerV2, BaseSamplerV2
from qiskit.primitives.containers import PrimitiveResult, SamplerPubResult
from qiskit.providers import BackendV2, JobStatus
from qiskit.transpiler import PassManagerConfig

from qiskit_qlink import (
    ChannelSpec,
    DetectorSpec,
    LinkScenario,
    PhotonicChannelPass,
    PhotonicLinkBackend,
    PhotonicLinkInitPlugin,
    PhotonicLinkProvider,
    PhotonicLinkSamplerV2,
    SourceSpec,
    inspect_quantum_link,
    per_arm_depol,
    plc_dmzi_chain_visibility,
    simulate_link,
    werner_depol_from_visibility,
)


def _bell_phi_plus_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2, name="phi_plus")
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def test_paper_section_iii_a_snippet_runs_verbatim() -> None:
    """Verify the exact Section III.A code listing from the manuscript runs as-is."""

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

    assert result.coincidence_count > 100
    assert result.visibility is not None and 0.75 <= result.visibility <= 0.95
    assert result.bell_violation_certified is True
    assert len(tomography["circuits"]) == 4


def test_photonic_link_backend_v2_target_transpile_and_run() -> None:
    backend = PhotonicLinkBackend.from_preset("inagaki_2013_300km_fiber", seed=2013)
    assert isinstance(backend, BackendV2)
    assert backend.num_qubits == 2
    assert backend.target.dt == pytest.approx(1.0 / 2.0e9)
    assert "id" in backend.target.operation_names
    assert "ry" in backend.target.operation_names
    assert "cx" in backend.target.operation_names
    assert backend.noise_model() is not None

    qc = _bell_phi_plus_circuit()
    tqc = transpile(qc, backend=backend, optimization_level=1)
    job = backend.run(tqc, shots=2048, seed_simulator=123, memory=True)
    assert job.status() == JobStatus.DONE
    res = job.result()
    counts = res.get_counts()
    assert sum(counts.values()) == 2048
    same = counts.get("00", 0) + counts.get("11", 0)
    # Inagaki 300 km visibility ~0.85 -> strong |00>/|11> correlation
    assert same / 2048 > 0.85

    mem = res.get_memory()
    assert len(mem) == 2048

    # Interoperability with Qiskit's built-in BackendSamplerV2
    wrapped = BackendSamplerV2(backend=backend)
    wrapped_res = wrapped.run([(tqc, None, 512)]).result()
    w_counts = wrapped_res[0].data.c.get_counts()
    assert sum(w_counts.values()) == 512


def test_photonic_link_sampler_v2_parameterized_pubs_and_loss_modes() -> None:
    sampler = PhotonicLinkSamplerV2.from_preset(
        "hubel_2007_100km_fiber",
        default_shots=2000,
        seed=77,
    )
    assert isinstance(sampler, BaseSamplerV2)

    theta = Parameter("theta")
    qc = QuantumCircuit(2, 2, name="param_bell")
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(theta, 1)
    qc.measure([0, 1], [0, 1])

    angles = np.array([0.0, math.pi])
    job = sampler.run([(qc, angles, 2000)])
    result = job.result()
    assert isinstance(result, PrimitiveResult)
    assert isinstance(result[0], SamplerPubResult)
    assert result[0].data.c.shape == (2,)

    counts_0 = result[0].data.c[0].get_counts()
    counts_pi = result[0].data.c[1].get_counts()
    same_0 = (counts_0.get("00", 0) + counts_0.get("11", 0)) / 2000.0
    diff_pi = (counts_pi.get("01", 0) + counts_pi.get("10", 0)) / 2000.0
    assert same_0 > 0.85
    assert diff_pi > 0.85

    # Pulse-budget mode honestly tracks photon vacuum erasure under high fiber loss
    high_loss = LinkScenario(
        mode="polarized_pulse",
        source=SourceSpec(kind="single_photon"),
        channel=ChannelSpec(medium="fiber", distance_km=50.0, attenuation_db_km=0.2),
        detector=DetectorSpec(efficiency=0.5, dark_count_rate_hz=0.0),
        seed=19,
    )
    budget_sampler = PhotonicLinkSamplerV2(
        high_loss,
        default_shots=4000,
        loss_mode="pulse_budget",
    )
    qc1 = QuantumCircuit(1, 1)
    qc1.x(0)
    qc1.measure(0, 0)
    b_res = budget_sampler.run([(qc1, None, 4000)]).result()
    meta = b_res[0].metadata["photonic_link"]
    # 50 km * 0.2 dB/km = 10 dB (eta=0.1), det=0.5 -> ~5% survival (~200 / 4000)
    assert 120 <= meta["photons_detected"] <= 280
    assert meta["photons_detected"] + meta["photons_erased"] == 4000
    assert b_res[0].data.c.num_shots == meta["photons_detected"]


def test_photonic_channel_pass_idempotence_and_no_double_counting() -> None:
    ch = ChannelSpec(
        medium="fiber",
        distance_km=5.0,
        optical_misalignment_error=0.08,
        depolarizing_prob=0.06,
    )
    scen = LinkScenario(
        mode="polarized_pulse",
        source=SourceSpec(kind="single_photon"),
        channel=ch,
        detector=DetectorSpec(efficiency=1.0, dark_count_rate_hz=0.0),
        seed=5,
        use_aer_noise=True,
    )
    backend = PhotonicLinkBackend(scen)
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)

    plugin = PhotonicLinkInitPlugin()
    pm = plugin.pass_manager(PassManagerConfig(target=backend.target))
    compiled_once = pm.run(qc)
    compiled_twice = pm.run(compiled_once)
    assert compiled_once.metadata["qiskit_qlink_channel_applied"] is True
    assert compiled_once.count_ops() == compiled_twice.count_ops()

    # Running raw vs compiled circuit produces identical statistical distribution
    s1 = PhotonicLinkSamplerV2(scen, seed=99).run([(qc, None, 4000)]).result()
    s2 = (
        PhotonicLinkSamplerV2(scen, seed=99)
        .run([(compiled_once, None, 4000)])
        .result()
    )
    assert s1[0].data.c.get_counts() == s2[0].data.c.get_counts()

    # Pass acts cleanly as a no-op on unrelated targets without optical channels
    noop_pm = plugin.pass_manager(PassManagerConfig())
    untouched = noop_pm.run(qc)
    assert untouched.count_ops() == qc.count_ops()

    # Direct pass usage with ChannelSpec
    direct_qc = PhotonicChannelPass(ch)(qc)
    assert "id" in direct_qc.count_ops()
    assert "ry" in direct_qc.count_ops()


def test_provider_lists_all_curated_presets() -> None:
    provider = PhotonicLinkProvider()
    backends = provider.backends()
    assert len(backends) == 4
    b = provider.get_backend("yin_2017_micius_1203km")
    assert b.name == "qiskit_qlink_yin_2017_micius_1203km"
    s = provider.sampler("fedrizzi_2009_tenerife_144km", default_shots=128)
    assert isinstance(s, BaseSamplerV2)
    with pytest.raises(KeyError):
        provider.get_backend("nonexistent_preset")
