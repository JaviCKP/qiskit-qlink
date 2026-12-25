"""Comprehensive unit and integration tests for the qiskit_qlink package."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import qiskit_qlink as qlink
from qiskit_qlink import (
    ChannelSpec,
    DetectorSpec,
    LinkScenario,
    SourceSpec,
    TimingSpec,
    build_optical_channel,
    cli,
    inspect_quantum_link,
    list_presets,
    load_preset,
    simulate_entanglement_link,
    simulate_link,
    simulate_polarized_link,
)


def test_public_namespace_and_outputs_are_json_serializable(capsys) -> None:
    assert qlink.__all__
    for symbol in qlink.__all__:
        assert hasattr(qlink, symbol), f"Missing exported symbol: {symbol}"

    for name in list_presets():
        scen = load_preset(name)
        insp = inspect_quantum_link(scen)
        json.dumps(insp, allow_nan=False)
        res = simulate_link(scen)
        json.dumps(res.to_dict(), allow_nan=False)

    assert cli.main(["presets", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload.keys()) == set(list_presets())


def test_immutable_specs_validation_and_canonical_digest() -> None:
    s1 = LinkScenario(
        mode="polarized_pulse",
        source=SourceSpec(kind="weak_coherent_laser", mean_photon_number=0.2),
        channel=ChannelSpec(medium="fiber", distance_km=25.0, attenuation_db_km=0.2),
        detector=DetectorSpec(architecture="dual_active_pbs", efficiency=0.6),
        timing=TimingSpec(jitter_std_s=50e-12, coincidence_window_s=1e-9),
        pulses=200,
        seed=7,
    )
    s2 = LinkScenario(
        mode="polarized_pulse",
        source=SourceSpec(kind="weak_coherent_laser", mean_photon_number=0.2),
        channel=ChannelSpec(medium="fiber", distance_km=25.0, attenuation_db_km=0.2),
        detector=DetectorSpec(architecture="dual_active_pbs", efficiency=0.6),
        timing=TimingSpec(jitter_std_s=50e-12, coincidence_window_s=1e-9),
        pulses=200,
        seed=7,
    )
    assert s1.digest() == s2.digest()
    assert len(s1.digest()) == 64

    with pytest.raises(ValueError):
        SourceSpec(kind="unknown_source")
    with pytest.raises(ValueError):
        ChannelSpec(medium="fiber", optical_misalignment_error=0.6)
    with pytest.raises(ValueError):
        ChannelSpec(medium="satellite", zenith_angle_deg=90.0)
    with pytest.raises(ValueError):
        DetectorSpec(efficiency=1.5)
    with pytest.raises(ValueError):
        LinkScenario(pulses=0)


def test_compositional_channel_split_invariance() -> None:
    base = ChannelSpec(
        medium="fiber",
        distance_km=40.0,
        attenuation_db_km=0.2,
        fixed_loss_db=2.0,
        pdl_db=3.0,
        depolarizing_prob=0.08,
        phase_damping_prob=0.06,
        background_rate_hz=500.0,
    )
    mono_scen = LinkScenario(
        mode="polarized_pulse",
        channel=base,
        pulses=64,
        seed=11,
        execution_engine="statevector_qiskit",
    )
    mono_insp = inspect_quantum_link(mono_scen)
    mono_plus = next(st for st in mono_insp["states"] if st["label"] == "|+>")

    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        seg_a, seg_b = base.split(frac)
        eta_a = build_optical_channel(seg_a).transmittance()
        eta_b = build_optical_channel(seg_b).transmittance()
        eta_tot = build_optical_channel(base).transmittance()
        assert math.isclose(eta_a * eta_b, eta_tot, rel_tol=1e-12)
        assert math.isclose(
            (1.0 - seg_a.depolarizing_prob) * (1.0 - seg_b.depolarizing_prob),
            1.0 - base.depolarizing_prob,
            rel_tol=1e-12,
        )
        assert math.isclose(
            (1.0 - seg_a.phase_damping_prob) * (1.0 - seg_b.phase_damping_prob),
            1.0 - base.phase_damping_prob,
            rel_tol=1e-12,
        )

        split_scen = LinkScenario(
            mode="polarized_pulse",
            channel=base,
            split_fraction=frac,
            pulses=64,
            seed=11,
            execution_engine="statevector_qiskit",
        )
        split_insp = inspect_quantum_link(split_scen)
        split_plus = next(st for st in split_insp["states"] if st["label"] == "|+>")
        assert math.isclose(
            split_plus["state_fidelity"],
            mono_plus["state_fidelity"],
            abs_tol=1e-11,
        )
        assert math.isclose(
            split_plus["purity_after"],
            mono_plus["purity_after"],
            abs_tol=1e-11,
        )


def test_polarized_link_across_execution_engines_and_receivers() -> None:
    for engine in (
        "grouped_qiskit",
        "ungrouped_qiskit",
        "statevector_qiskit",
        "count_space_qiskit",
    ):
        scen = LinkScenario(
            mode="polarized_pulse",
            source=SourceSpec(kind="single_photon", repetition_rate_hz=1e6),
            channel=ChannelSpec(
                medium="fiber",
                distance_km=5.0,
                attenuation_db_km=0.2,
                depolarizing_prob=0.04,
                phase_damping_prob=0.02,
                optical_misalignment_error=0.01,
            ),
            detector=DetectorSpec(
                architecture="dual_active_pbs",
                efficiency=0.9,
                dark_count_rate_hz=100.0,
                readout_flip_prob=0.01,
            ),
            pulses=256,
            seed=101,
            execution_engine=engine,
            use_aer_noise=True,
        )
        res = simulate_polarized_link(scen)
        assert res.detected_count > 100
        assert res.optical_error_rate is not None
        assert 0.0 <= res.optical_error_rate < 0.20
        assert res.state_fidelity is not None
        assert 0.85 < res.state_fidelity <= 1.0
        assert res.assessment.status == "signal_certified"

    # Quad passive PBS with multi-photon WCP generates double clicks
    wcp_scen = LinkScenario(
        mode="polarized_pulse",
        source=SourceSpec(kind="weak_coherent_laser", mean_photon_number=2.5),
        channel=ChannelSpec(medium="ideal"),
        detector=DetectorSpec(
            architecture="quad_passive_pbs",
            efficiency=0.85,
            double_click_policy="random_squash",
        ),
        pulses=2000,
        seed=55,
        execution_engine="statevector_qiskit",
    )
    wcp_res = simulate_polarized_link(wcp_scen)
    assert wcp_res.double_click_count > 100
    assert wcp_res.double_click_rate > 0.05


def test_multi_pair_spdc_exact_visibility_and_car_identity() -> None:
    """Verify exact pulsed SPDC multi-pair ceiling: CAR = 1/mu, V = 1/(1+mu)."""

    for mu in (0.05, 0.10, 0.25):
        arm = ChannelSpec(medium="fiber", distance_km=50.0, attenuation_db_km=0.2)
        det = DetectorSpec(efficiency=0.20, dark_count_rate_hz=0.0)
        scen = LinkScenario(
            mode="dual_arm_entanglement",
            source=SourceSpec(
                kind="spdc_entangled_pair",
                repetition_rate_hz=1e9,
                mean_photon_number=mu,
                bell_state="psi_minus",
            ),
            arm_a_channel=arm,
            arm_b_channel=arm,
            arm_a_detector=det,
            arm_b_detector=det,
            pulses=2_000_000_000,
            seed=777,
            execution_engine="count_space_qiskit",
            use_aer_noise=False,
        )
        res = simulate_entanglement_link(scen)
        assert res.car is not None
        assert res.visibility is not None
        assert math.isclose(res.car, 1.0 / mu, rel_tol=0.05)
        assert math.isclose(res.visibility, 1.0 / (1.0 + mu), abs_tol=0.015)


def test_werner_depolarizing_law_and_engine_parity() -> None:
    p_depol = 0.15
    arm_a = ChannelSpec(medium="ideal")
    arm_b = ChannelSpec(medium="ideal", depolarizing_prob=p_depol)
    det = DetectorSpec(efficiency=1.0, dark_count_rate_hz=0.0)

    expected_s = 2.0 * math.sqrt(2.0) * (1.0 - p_depol)
    expected_f = 1.0 - 0.75 * p_depol

    for engine, pulses in (
        ("grouped_qiskit", 8000),
        ("statevector_qiskit", 8000),
        ("count_space_qiskit", 200_000),
        ("ungrouped_qiskit", 400),
    ):
        scen = LinkScenario(
            mode="dual_arm_entanglement",
            source=SourceSpec(kind="spdc_entangled_pair", bell_state="psi_minus"),
            arm_a_channel=arm_a,
            arm_b_channel=arm_b,
            arm_a_detector=det,
            arm_b_detector=det,
            pulses=pulses,
            seed=909,
            execution_engine=engine,
            use_aer_noise=True,
        )
        res = simulate_entanglement_link(scen)
        assert res.chsh_s is not None
        assert res.chsh_se is not None
        assert res.state_fidelity is not None
        tol = 4.0 * res.chsh_se + 0.02
        assert abs(res.chsh_s - expected_s) < tol
        assert abs(res.state_fidelity - expected_f) < 0.08


def test_epistemic_none_guards_at_zero_coincidences_and_detections() -> None:
    extreme = ChannelSpec(medium="fiber", distance_km=1000.0, attenuation_db_km=0.25)
    det = DetectorSpec(efficiency=0.1, dark_count_rate_hz=0.0)

    ent_scen = LinkScenario(
        mode="dual_arm_entanglement",
        source=SourceSpec(kind="spdc_entangled_pair", mean_photon_number=0.05),
        arm_a_channel=extreme,
        arm_b_channel=extreme,
        arm_a_detector=det,
        arm_b_detector=det,
        pulses=1000,
        seed=1,
        execution_engine="count_space_qiskit",
    )
    ent_res = simulate_entanglement_link(ent_scen)
    assert ent_res.coincidence_count == 0
    assert ent_res.chsh_s is None
    assert ent_res.chsh_se is None
    assert ent_res.visibility is None
    assert ent_res.state_fidelity is None
    assert ent_res.optical_error_rate is None
    assert ent_res.bell_violation_certified is None
    assert ent_res.assessment.status == "insufficient_coincidences"

    pol_scen = LinkScenario(
        mode="polarized_pulse",
        source=SourceSpec(kind="single_photon"),
        channel=extreme,
        detector=det,
        pulses=200,
        seed=1,
        execution_engine="statevector_qiskit",
    )
    pol_res = simulate_polarized_link(pol_scen)
    assert pol_res.detected_count == 0
    assert pol_res.optical_error_rate is None
    assert pol_res.visibility is None
    assert pol_res.state_fidelity is None
    assert pol_res.assessment.status == "insufficient_detections"


def test_inspect_quantum_link_density_matrix_validity() -> None:
    scen = load_preset("inagaki_2013_300km_fiber")
    insp = inspect_quantum_link(scen)
    assert len(insp["circuits"]) == 4
    assert all("OPENQASM 2.0;" in c["qasm2"] for c in insp["circuits"])
    st = insp["states"][0]
    rho = np.array(st["density_matrix_real"]) + 1j * np.array(st["density_matrix_imag"])
    assert math.isclose(float(np.real(np.trace(rho))), 1.0, abs_tol=1e-10)
    assert np.allclose(rho, rho.conj().T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(rho)
    assert float(np.min(eigvals)) >= -1e-10


def test_cli_subcommands_end_to_end(capsys) -> None:
    assert cli.main(["validate"]) == 0
    out_val = capsys.readouterr().out
    assert "[PASS] inagaki_2013_300km_fiber" in out_val
    assert "[PASS] hubel_2007_100km_fiber" in out_val
    assert "[PASS] fedrizzi_2009_tenerife_144km" in out_val
    assert "[PASS] yin_2017_micius_1203km" in out_val

    assert cli.main(["run", "hubel_2007_100km_fiber", "--json"]) == 0
    run_payload = json.loads(capsys.readouterr().out)
    assert run_payload["bell_violation_certified"] is True

    assert cli.main(["inspect", "yin_2017_micius_1203km", "--json"]) == 0
    insp_payload = json.loads(capsys.readouterr().out)
    assert insp_payload["mode"] == "dual_arm_entanglement"


def test_closed_form_werner_preset_derivations_zero_misalignment_knob() -> None:
    """Verify closed-form Werner derivations and zero e_det across all presets."""

    assert math.isclose(qlink.werner_depol_from_visibility(0.932), 0.068, abs_tol=1e-12)
    assert math.isclose(qlink.werner_depol_from_fidelity(0.907), 0.124, abs_tol=1e-12)
    assert math.isclose(
        qlink.werner_depol_from_negativity(0.93), 0.14 / 3.0, abs_tol=1e-12
    )
    p_tot = qlink.werner_depol_from_fidelity(0.907)
    p_arm = qlink.per_arm_depol(p_tot)
    assert math.isclose((1.0 - p_arm) ** 2, 1.0 - p_tot, abs_tol=1e-12)

    v_plc = qlink.plc_dmzi_chain_visibility(20.0, stages=3)
    assert math.isclose(v_plc, (0.99 / 1.01) ** 3, abs_tol=1e-12)

    for name in list_presets():
        scen = load_preset(name)
        assert scen.effective_arm_a_channel.optical_misalignment_error == 0.0
        assert scen.effective_arm_b_channel.optical_misalignment_error == 0.0
