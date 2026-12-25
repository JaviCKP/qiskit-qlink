"""Physical-layer optical quantum link and entanglement simulation engine.

Couples discrete-event Fock-space photonic propagation and non-Markovian
single-photon detector physics to Qiskit 2.x quantum circuits and Qiskit Aer
Kraus/readout noise models.
"""

from __future__ import annotations

import importlib.util
import math
import random
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import qiskit
from qiskit import QuantumCircuit, qasm2
from qiskit.quantum_info import (
    DensityMatrix,
    Kraus,
    Operator,
    Statevector,
    partial_trace,
    state_fidelity,
)

from .channels import (
    FiberChannel,
    FreeSpaceChannel,
    IdealChannel,
    SatelliteChannel,
    UnderwaterChannel,
)
from .detectors import SquashingReceiver, ThresholdDetector
from .models import (
    ChannelSpec,
    DetectorSpec,
    LinkAssessment,
    LinkResult,
    LinkScenario,
)
from .statistics import chsh_statistical_summary

_PAULI_I = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
_PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
_PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

OpticalChannel = (
    IdealChannel
    | FiberChannel
    | FreeSpaceChannel
    | SatelliteChannel
    | UnderwaterChannel
)


def _clean_float(value: float) -> float:
    cleaned = float(value)
    if abs(cleaned) < 1e-15:
        return 0.0
    return cleaned


def _has_qiskit_aer() -> bool:
    return importlib.util.find_spec("qiskit_aer") is not None


def _qiskit_aer_version() -> str | None:
    try:
        import qiskit_aer  # type: ignore[import-not-found]

        return str(qiskit_aer.__version__)
    except Exception:
        return None


def _double_click_policy_internal(policy: str) -> str:
    return "random" if policy == "random_squash" else "discard"


def build_optical_channel(spec: ChannelSpec) -> OpticalChannel:
    """Instantiate the concrete physical propagation channel for ``spec``."""

    if spec.medium == "ideal":
        return IdealChannel()
    if spec.medium == "fiber":
        return FiberChannel(
            distance_km=spec.distance_km,
            attenuation_db_km=spec.attenuation_db_km,
            fixed_loss_db=spec.fixed_loss_db,
        )
    if spec.medium == "free_space":
        return FreeSpaceChannel(
            distance_km=spec.distance_km,
            wavelength_nm=spec.wavelength_nm,
            transmitter_aperture_m=spec.transmitter_aperture_m,
            receiver_aperture_m=spec.receiver_aperture_m,
            beam_divergence_rad=spec.beam_divergence_rad,
            fixed_loss_db=spec.fixed_loss_db,
            beam_profile=spec.beam_profile,
            atmospheric_extinction_db_km=spec.atmospheric_extinction_db_km,
            scintillation_sigma=spec.scintillation_sigma,
            pointing_jitter_rad=spec.pointing_jitter_rad,
        )
    if spec.medium == "satellite":
        return SatelliteChannel(
            distance_km=spec.distance_km,
            wavelength_nm=spec.wavelength_nm,
            transmitter_aperture_m=spec.transmitter_aperture_m,
            receiver_aperture_m=spec.receiver_aperture_m,
            beam_divergence_rad=spec.beam_divergence_rad,
            fixed_loss_db=spec.fixed_loss_db,
            beam_profile=spec.beam_profile,
            atmospheric_extinction_db_km=spec.atmospheric_extinction_db_km,
            scintillation_sigma=spec.scintillation_sigma,
            pointing_jitter_rad=spec.pointing_jitter_rad,
            atmospheric_scale_height_km=spec.atmospheric_scale_height_km,
            zenith_angle_deg=spec.zenith_angle_deg,
        )
    if spec.medium == "underwater":
        return UnderwaterChannel(
            distance_km=spec.distance_km,
            wavelength_nm=spec.wavelength_nm,
            transmitter_aperture_m=spec.transmitter_aperture_m,
            receiver_aperture_m=spec.receiver_aperture_m,
            beam_divergence_rad=spec.beam_divergence_rad,
            fixed_loss_db=spec.fixed_loss_db,
            beam_profile=spec.beam_profile,
            underwater_extinction_m_inv=spec.water_attenuation_m_inv,
            scintillation_sigma=spec.scintillation_sigma,
            pointing_jitter_rad=spec.pointing_jitter_rad,
        )
    raise ValueError(f"Unsupported channel medium: {spec.medium!r}")


def build_receiver(spec: DetectorSpec) -> ThresholdDetector | SquashingReceiver:
    """Instantiate the physical single- or multi-detector receiver model."""

    policy = _double_click_policy_internal(spec.double_click_policy)
    if spec.architecture == "single_threshold":
        return ThresholdDetector(
            efficiency=spec.effective_efficiency,
            dark_count_rate_hz=spec.dark_count_rate_hz,
            gate_width_s=spec.gating_window_s,
            double_click_policy=policy,
            dead_time_s=spec.dead_time_s,
            afterpulse_probability=spec.afterpulse_prob,
            afterpulse_tau_s=spec.afterpulse_decay_s,
        )
    arch = (
        "quad_passive" if spec.architecture == "quad_passive_pbs" else "dual_active"
    )
    return SquashingReceiver(
        receiver_architecture=arch,
        efficiency=spec.efficiency,
        dark_count_rate_hz=spec.dark_count_rate_hz,
        gate_width_s=spec.gating_window_s,
        double_click_policy=policy,
        dead_time_s=spec.dead_time_s,
        afterpulse_probability=spec.afterpulse_prob,
        afterpulse_tau_s=spec.afterpulse_decay_s,
        receiver_insertion_loss_db=spec.receiver_insertion_loss_db,
    )


def _sample_channel_transmittance(
    channel: OpticalChannel,
    rng: random.Random,
) -> float:
    if hasattr(channel, "sample_transmittance"):
        return float(channel.sample_transmittance(rng))
    return float(channel.transmittance())


def _channel_has_fading(spec: ChannelSpec) -> bool:
    return (
        spec.medium in {"free_space", "satellite", "underwater"}
        and (spec.scintillation_sigma > 0.0 or spec.pointing_jitter_rad > 0.0)
    )


def _pdl_factor(spec: ChannelSpec, *, bit: int, basis: str) -> float:
    if spec.pdl_db == 0.0:
        return 1.0
    min_factor = 10.0 ** (-spec.pdl_db / 10.0)
    if basis != spec.pdl_axis_basis:
        return 0.5 * (1.0 + min_factor)
    return 1.0 if bit == spec.pdl_axis_bit else min_factor


def _sample_poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0.0:
        return 0
    if lam < 30.0:
        limit = math.exp(-lam)
        prod = 1.0
        k = 0
        while True:
            k += 1
            prod *= rng.random()
            if prod <= limit:
                return k - 1
    # Normal approximation fallback for very large mean photon numbers
    return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))


def _sample_binomial(rng: random.Random, n: int, p: float) -> int:
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    if n == 1:
        return 1 if rng.random() < p else 0
    rand = rng.random
    k = 0
    for _ in range(n):
        if rand() < p:
            k += 1
    return k


# ---------------------------------------------------------------------------
# Qiskit 2.x circuit builders & Aer noise adapters
# ---------------------------------------------------------------------------


def build_single_qubit_circuit(
    *,
    bit: int,
    prep_basis: str,
    meas_basis: str,
    channel: ChannelSpec,
    preparation_bit_flip: bool = False,
) -> QuantumCircuit:
    """Construct a Qiskit 2.x single-qubit polarized pulse transmission circuit."""

    prepared_bit = 1 - bit if preparation_bit_flip else bit
    qc = QuantumCircuit(1, 1, name="polarized_pulse_measure")
    if prepared_bit == 1:
        qc.x(0)
    if prep_basis == "X":
        qc.h(0)
    qc.id(0)
    if channel.polarization_rotation_y_rad != 0.0:
        qc.ry(channel.polarization_rotation_y_rad, 0)
    if channel.polarization_rotation_z_rad != 0.0:
        qc.rz(channel.polarization_rotation_z_rad, 0)
    misalign = channel.misalignment_angle_rad
    if misalign != 0.0:
        qc.ry(misalign, 0)
    if meas_basis == "X":
        qc.h(0)
    qc.measure(0, 0)
    qc.metadata = {
        "mode": "polarized_pulse",
        "bit": bit,
        "prep_basis": prep_basis,
        "meas_basis": meas_basis,
    }
    return qc


def build_bell_pair_circuit(
    *,
    bell_state: str,
    alice_angle_rad: float,
    bob_angle_rad: float,
    arm_a_channel: ChannelSpec,
    arm_b_channel: ChannelSpec,
) -> QuantumCircuit:
    """Construct a Qiskit 2.x two-qubit entangled pair measurement circuit."""

    qc = QuantumCircuit(2, 2, name="bell_pair_measure")
    if bell_state == "phi_plus":
        qc.h(0)
        qc.cx(0, 1)
    else:
        qc.h(0)
        qc.x(1)
        qc.cx(0, 1)
        qc.z(0)

    # Independent physical channel markers and polarization unitaries per arm.
    qc.id(0)
    if arm_a_channel.polarization_rotation_y_rad != 0.0:
        qc.ry(arm_a_channel.polarization_rotation_y_rad, 0)
    if arm_a_channel.polarization_rotation_z_rad != 0.0:
        qc.rz(arm_a_channel.polarization_rotation_z_rad, 0)
    mis_a = arm_a_channel.misalignment_angle_rad
    if mis_a != 0.0:
        qc.ry(mis_a, 0)

    qc.id(1)
    if arm_b_channel.polarization_rotation_y_rad != 0.0:
        qc.ry(arm_b_channel.polarization_rotation_y_rad, 1)
    if arm_b_channel.polarization_rotation_z_rad != 0.0:
        qc.rz(arm_b_channel.polarization_rotation_z_rad, 1)
    mis_b = arm_b_channel.misalignment_angle_rad
    if mis_b != 0.0:
        qc.ry(-mis_b, 1)

    if alice_angle_rad != 0.0:
        qc.ry(-alice_angle_rad, 0)
    if bob_angle_rad != 0.0:
        qc.ry(-bob_angle_rad, 1)

    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.metadata = {
        "mode": "dual_arm_entanglement",
        "bell_state": bell_state,
        "alice_angle_rad": float(alice_angle_rad),
        "bob_angle_rad": float(bob_angle_rad),
    }
    return qc


def _build_single_qubit_aer_noise(
    channel: ChannelSpec,
    detector: DetectorSpec,
) -> Any | None:
    has_quantum = (
        channel.depolarizing_prob > 0.0 or channel.phase_damping_prob > 0.0
    )
    has_readout = detector.readout_flip_prob > 0.0
    if not (has_quantum or has_readout) or not _has_qiskit_aer():
        return None
    from qiskit_aer.noise import (  # type: ignore[import-not-found]
        NoiseModel,
        ReadoutError,
        depolarizing_error,
        phase_damping_error,
    )

    nm = NoiseModel()
    qerr = None
    if channel.depolarizing_prob > 0.0:
        qerr = depolarizing_error(channel.depolarizing_prob, 1)
    if channel.phase_damping_prob > 0.0:
        perr = phase_damping_error(channel.phase_damping_prob)
        qerr = perr if qerr is None else qerr.compose(perr)
    if qerr is not None:
        nm.add_quantum_error(qerr, ["id"], [0])
    if has_readout:
        p = detector.readout_flip_prob
        nm.add_readout_error(ReadoutError([[1.0 - p, p], [p, 1.0 - p]]), [0])
    return nm


def _build_dual_arm_aer_noise(
    arm_a_channel: ChannelSpec,
    arm_b_channel: ChannelSpec,
    arm_a_detector: DetectorSpec,
    arm_b_detector: DetectorSpec,
) -> Any | None:
    has_any = (
        arm_a_channel.depolarizing_prob > 0.0
        or arm_a_channel.phase_damping_prob > 0.0
        or arm_b_channel.depolarizing_prob > 0.0
        or arm_b_channel.phase_damping_prob > 0.0
        or arm_a_detector.readout_flip_prob > 0.0
        or arm_b_detector.readout_flip_prob > 0.0
    )
    if not has_any or not _has_qiskit_aer():
        return None
    from qiskit_aer.noise import (  # type: ignore[import-not-found]
        NoiseModel,
        ReadoutError,
        depolarizing_error,
        phase_damping_error,
    )

    nm = NoiseModel()
    for qubit, ch, det in (
        (0, arm_a_channel, arm_a_detector),
        (1, arm_b_channel, arm_b_detector),
    ):
        qerr = None
        if ch.depolarizing_prob > 0.0:
            qerr = depolarizing_error(ch.depolarizing_prob, 1)
        if ch.phase_damping_prob > 0.0:
            perr = phase_damping_error(ch.phase_damping_prob)
            qerr = perr if qerr is None else qerr.compose(perr)
        if qerr is not None:
            nm.add_quantum_error(qerr, ["id"], [qubit])
        if det.readout_flip_prob > 0.0:
            p = det.readout_flip_prob
            nm.add_readout_error(
                ReadoutError([[1.0 - p, p], [p, 1.0 - p]]),
                [qubit],
            )
    return nm


def _apply_single_qubit_kraus(
    rho: DensityMatrix,
    channel: ChannelSpec,
    *,
    target_qubit: int = 0,
    invert_misalignment: bool = False,
) -> DensityMatrix:
    """Apply exact Qiskit Kraus depolarizing, phase damping, and unitaries."""

    evolved = rho
    p = channel.depolarizing_prob
    if p > 0.0:
        w0 = math.sqrt(max(0.0, 1.0 - 0.75 * p))
        wp = math.sqrt(max(0.0, 0.25 * p))
        depol = Kraus([w0 * _PAULI_I, wp * _PAULI_X, wp * _PAULI_Y, wp * _PAULI_Z])
        evolved = evolved.evolve(depol, qargs=[target_qubit])

    gamma = channel.phase_damping_prob
    if gamma > 0.0:
        k0 = np.array(
            [[1.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - gamma))]],
            dtype=complex,
        )
        k1 = np.array(
            [[0.0, 0.0], [0.0, math.sqrt(max(0.0, gamma))]],
            dtype=complex,
        )
        evolved = evolved.evolve(Kraus([k0, k1]), qargs=[target_qubit])

    mis = channel.misalignment_angle_rad
    if invert_misalignment:
        mis = -mis
    if (
        channel.polarization_rotation_y_rad != 0.0
        or channel.polarization_rotation_z_rad != 0.0
        or mis != 0.0
    ):
        u_qc = QuantumCircuit(1)
        if channel.polarization_rotation_y_rad != 0.0:
            u_qc.ry(channel.polarization_rotation_y_rad, 0)
        if channel.polarization_rotation_z_rad != 0.0:
            u_qc.rz(channel.polarization_rotation_z_rad, 0)
        if mis != 0.0:
            u_qc.ry(mis, 0)
        evolved = evolved.evolve(Operator(u_qc), qargs=[target_qubit])
    return evolved


def _apply_incoherent_channel_kraus(
    rho: DensityMatrix,
    channel: ChannelSpec,
    *,
    target_qubit: int,
) -> DensityMatrix:
    """Apply depolarizing and phase-damping Kraus maps on ``target_qubit``."""

    evolved = rho
    p = channel.depolarizing_prob
    if p > 0.0:
        w0 = math.sqrt(max(0.0, 1.0 - 0.75 * p))
        wp = math.sqrt(max(0.0, 0.25 * p))
        depol = Kraus([w0 * _PAULI_I, wp * _PAULI_X, wp * _PAULI_Y, wp * _PAULI_Z])
        evolved = evolved.evolve(depol, qargs=[target_qubit])
    gamma = channel.phase_damping_prob
    if gamma > 0.0:
        k0 = np.array(
            [[1.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - gamma))]],
            dtype=complex,
        )
        k1 = np.array(
            [[0.0, 0.0], [0.0, math.sqrt(max(0.0, gamma))]],
            dtype=complex,
        )
        evolved = evolved.evolve(Kraus([k0, k1]), qargs=[target_qubit])
    return evolved


def _evolve_kraus_density_matrix(
    unitary: QuantumCircuit,
    channels_by_qubit: Mapping[int, ChannelSpec],
) -> DensityMatrix:
    """Evolve a circuit via pure-Qiskit Kraus ``DensityMatrix`` at ``id`` anchors."""

    rho = DensityMatrix.from_label("0" * unitary.num_qubits)
    for inst in unitary.data:
        op = inst.operation
        if op.name in {"barrier", "delay"}:
            continue
        qargs = [unitary.find_bit(q).index for q in inst.qubits]
        if op.name == "id":
            for q_idx in qargs:
                ch = channels_by_qubit.get(q_idx)
                if ch is not None:
                    rho = _apply_incoherent_channel_kraus(
                        rho,
                        ch,
                        target_qubit=q_idx,
                    )
        else:
            rho = rho.evolve(op, qargs=qargs)
    return rho


def _single_qubit_bit1_prob(
    circuit: QuantumCircuit,
    *,
    noise_model: Any | None,
    readout_flip_prob: float,
    dm_sim: Any | None = None,
    channel: ChannelSpec | None = None,
    apply_noise: bool = False,
) -> float:
    unitary = circuit.remove_final_measurements(inplace=False)
    if noise_model is None:
        if apply_noise and channel is not None and (
            channel.depolarizing_prob > 0.0
            or channel.phase_damping_prob > 0.0
            or readout_flip_prob > 0.0
        ):
            dm = _evolve_kraus_density_matrix(unitary, {0: channel})
            probs = dm.probabilities_dict()
            p1 = float(probs.get("1", 0.0))
            p0 = 1.0 - p1
            r = readout_flip_prob
            return min(1.0, max(0.0, p0 * r + p1 * (1.0 - r)))
        probs = Statevector.from_instruction(unitary).probabilities_dict()
        return min(1.0, max(0.0, float(probs.get("1", 0.0))))

    if dm_sim is None:
        from qiskit_aer import AerSimulator  # type: ignore[import-not-found]

        dm_sim = AerSimulator(method="density_matrix", noise_model=noise_model)
    dm_qc = unitary.copy()
    dm_qc.save_density_matrix()
    dm = dm_sim.run(dm_qc).result().data(0)["density_matrix"]
    probs = dm.probabilities_dict()
    p1 = float(probs.get("1", 0.0))
    p0 = 1.0 - p1
    r = readout_flip_prob
    return min(1.0, max(0.0, p0 * r + p1 * (1.0 - r)))


def _bell_outcome_probs(
    circuit: QuantumCircuit,
    *,
    noise_model: Any | None,
    readout_flip_a: float,
    readout_flip_b: float,
    dm_sim: Any | None = None,
    arm_a_channel: ChannelSpec | None = None,
    arm_b_channel: ChannelSpec | None = None,
    apply_noise: bool = False,
) -> tuple[float, float, float, float]:
    """Return exact ordered probabilities ``(P00, P01, P10, P11)`` for ``(yA, yB)``.

    Uses Qiskit 2.x ``Statevector`` (noiseless), ``AerSimulator`` density-matrix
    evolution when Qiskit Aer is installed, or pure-Qiskit Kraus
    ``DensityMatrix`` evolution as an exact fallback, followed by independent
    per-arm readout confusion matrices.
    """

    unitary = circuit.remove_final_measurements(inplace=False)
    use_pure_kraus = (
        noise_model is None
        and apply_noise
        and (
            (
                arm_a_channel is not None
                and (
                    arm_a_channel.depolarizing_prob > 0.0
                    or arm_a_channel.phase_damping_prob > 0.0
                )
            )
            or (
                arm_b_channel is not None
                and (
                    arm_b_channel.depolarizing_prob > 0.0
                    or arm_b_channel.phase_damping_prob > 0.0
                )
            )
            or readout_flip_a > 0.0
            or readout_flip_b > 0.0
        )
    )
    if noise_model is None and not use_pure_kraus:
        raw = Statevector.from_instruction(unitary).probabilities_dict()
    elif use_pure_kraus:
        ch_map: dict[int, ChannelSpec] = {}
        if arm_a_channel is not None:
            ch_map[0] = arm_a_channel
        if arm_b_channel is not None:
            ch_map[1] = arm_b_channel
        raw = _evolve_kraus_density_matrix(unitary, ch_map).probabilities_dict()
    else:
        if dm_sim is None:
            from qiskit_aer import AerSimulator  # type: ignore[import-not-found]

            dm_sim = AerSimulator(method="density_matrix", noise_model=noise_model)
        dm_qc = unitary.copy()
        dm_qc.save_density_matrix()
        dm = dm_sim.run(dm_qc).result().data(0)["density_matrix"]
        raw = dm.probabilities_dict()

    # Qiskit bitstring "ba": c[0] (Arm A) is on the right, c[1] (Arm B) on the left.
    p_a0_b0 = float(raw.get("00", 0.0))
    p_a0_b1 = float(raw.get("10", 0.0))
    p_a1_b0 = float(raw.get("01", 0.0))
    p_a1_b1 = float(raw.get("11", 0.0))

    if (noise_model is not None or use_pure_kraus) and (
        readout_flip_a > 0.0 or readout_flip_b > 0.0
    ):
        ra = readout_flip_a
        rb = readout_flip_b
        ma = np.array([[1.0 - ra, ra], [ra, 1.0 - ra]], dtype=float)
        mb = np.array([[1.0 - rb, rb], [rb, 1.0 - rb]], dtype=float)
        p_mat = np.array([[p_a0_b0, p_a0_b1], [p_a1_b0, p_a1_b1]], dtype=float)
        eff = ma @ p_mat @ mb.T
        p_a0_b0 = float(eff[0, 0])
        p_a0_b1 = float(eff[0, 1])
        p_a1_b0 = float(eff[1, 0])
        p_a1_b1 = float(eff[1, 1])

    probs = [max(0.0, p_a0_b0), max(0.0, p_a0_b1), max(0.0, p_a1_b0), max(0.0, p_a1_b1)]
    total = sum(probs)
    if total <= 0.0:
        return (0.25, 0.25, 0.25, 0.25)
    return (
        probs[0] / total,
        probs[1] / total,
        probs[2] / total,
        probs[3] / total,
    )


def _sample_aer_sampler_pubs(
    circuits_and_shots: Sequence[tuple[QuantumCircuit, int]],
    *,
    noise_model: Any | None,
    seed: int,
) -> list[list[str]]:
    """Run Qiskit 2.x SamplerV2 (Aer when noisy, StatevectorSampler when ideal)."""

    pubs = [(qc, None, int(shots)) for qc, shots in circuits_and_shots]
    if noise_model is not None:
        from qiskit_aer.primitives import SamplerV2  # type: ignore[import-not-found]

        sampler = SamplerV2(
            seed=seed,
            options={"backend_options": {"noise_model": noise_model}},
        )
    else:
        from qiskit.primitives import StatevectorSampler

        sampler = StatevectorSampler(seed=seed)

    result = sampler.run(pubs).result()
    return [list(pub_res.data.c.get_bitstrings()) for pub_res in result]


# ---------------------------------------------------------------------------
# Exact Dual-Arm Entanglement & Multi-Pair SPDC Simulation
# ---------------------------------------------------------------------------


def _slot_coincidence_probabilities(
    *,
    mu: float | None,
    emission_prob: float,
    eta_a: float,
    eta_b: float,
    p_d_a: float,
    p_d_b: float,
    rep_rate_hz: float,
    dead_time_a: float,
    dead_time_b: float,
    afterpulse_a: float,
    afterpulse_b: float,
) -> tuple[float, float, float, float, float]:
    """Return ``(p_true, p_acc, p_det_a, p_det_b, dead_suppression_frac)``.

    Uses exact Poisson thinning for multi-pair SPDC (``mu is not None``) and
    exact Bernoulli statistics for single-pair SPDC (``mu is None``).
    """

    if mu is not None:
        # Exact Poisson thinning: S ~ Pois(mu*eta_a*eta_b),
        # U ~ Pois(mu*eta_a*(1-eta_b)), V ~ Pois(mu*(1-eta_a)*eta_b) are independent.
        p_no_a = math.exp(-mu * eta_a) * (1.0 - p_d_a)
        p_no_b = math.exp(-mu * eta_b) * (1.0 - p_d_b)
        p_inc_a = max(0.0, min(1.0, 1.0 - p_no_a))
        p_inc_b = max(0.0, min(1.0, 1.0 - p_no_b))

        # Include first-order renewal afterpulsing contribution to effective dark click.
        p_eff_d_a = min(1.0, p_d_a + afterpulse_a * p_inc_a)
        p_eff_d_b = min(1.0, p_d_b + afterpulse_b * p_inc_b)

        p_no_a = math.exp(-mu * eta_a) * (1.0 - p_eff_d_a)
        p_no_b = math.exp(-mu * eta_b) * (1.0 - p_eff_d_b)
        p_no_ab = (
            math.exp(-mu * (eta_a + eta_b - eta_a * eta_b))
            * (1.0 - p_eff_d_a)
            * (1.0 - p_eff_d_b)
        )
        p_coinc_raw = max(0.0, 1.0 - p_no_a - p_no_b + p_no_ab)
        p_true_raw = (
            mu
            * eta_a
            * eta_b
            * math.exp(-mu * (eta_a + eta_b - eta_a * eta_b))
            * (1.0 - p_eff_d_a)
            * (1.0 - p_eff_d_b)
        )
    else:
        p_sig_a = emission_prob * eta_a
        p_sig_b = emission_prob * eta_b
        p_inc_a = min(1.0, p_sig_a + (1.0 - p_sig_a) * p_d_a)
        p_inc_b = min(1.0, p_sig_b + (1.0 - p_sig_b) * p_d_b)

        p_eff_d_a = min(1.0, p_d_a + afterpulse_a * p_inc_a)
        p_eff_d_b = min(1.0, p_d_b + afterpulse_b * p_inc_b)

        p_a_given_emit = 1.0 - (1.0 - eta_a) * (1.0 - p_eff_d_a)
        p_b_given_emit = 1.0 - (1.0 - eta_b) * (1.0 - p_eff_d_b)
        p_coinc_raw = (
            emission_prob * p_a_given_emit * p_b_given_emit
            + (1.0 - emission_prob) * p_eff_d_a * p_eff_d_b
        )
        p_true_raw = (
            emission_prob
            * eta_a
            * eta_b
            * (1.0 - p_eff_d_a)
            * (1.0 - p_eff_d_b)
        )

    # Non-paralyzable dead-time live-time fractions per station.
    r_inc_a = rep_rate_hz * p_inc_a
    r_inc_b = rep_rate_hz * p_inc_b
    live_a = 1.0 / (1.0 + r_inc_a * dead_time_a) if dead_time_a > 0.0 else 1.0
    live_b = 1.0 / (1.0 + r_inc_b * dead_time_b) if dead_time_b > 0.0 else 1.0
    live_joint = live_a * live_b

    p_coinc = max(0.0, min(1.0, p_coinc_raw * live_joint))
    p_true = max(0.0, min(p_coinc, p_true_raw * live_joint))
    p_acc = max(0.0, p_coinc - p_true)
    p_det_a = p_inc_a * live_a
    p_det_b = p_inc_b * live_b
    dead_supp = max(0.0, 1.0 - live_joint)
    return p_true, p_acc, p_det_a, p_det_b, dead_supp


def _ideal_chsh_magnitude(
    bell_state: str,
    alice_angles: tuple[float, float],
    bob_angles: tuple[float, float],
) -> float:
    sign = 1.0 if bell_state == "phi_plus" else -1.0
    e00 = sign * math.cos(alice_angles[0] - bob_angles[0])
    e01 = sign * math.cos(alice_angles[0] - bob_angles[1])
    e10 = sign * math.cos(alice_angles[1] - bob_angles[0])
    e11 = sign * math.cos(alice_angles[1] - bob_angles[1])
    return abs(e00 - e01 + e10 + e11)


def simulate_entanglement_link(scenario: LinkScenario) -> LinkResult:
    """Simulate a symmetric or asymmetric dual-arm entangled photon link."""

    t0 = time.perf_counter()
    ch_a_spec = scenario.effective_arm_a_channel
    ch_b_spec = scenario.effective_arm_b_channel
    det_a_spec = scenario.effective_arm_a_detector
    det_b_spec = scenario.effective_arm_b_detector

    ch_a = build_optical_channel(ch_a_spec)
    ch_b = build_optical_channel(ch_b_spec)

    eta_ch_a_base = float(ch_a.transmittance())
    eta_ch_b_base = float(ch_b.transmittance())
    arm_a_loss_db = -10.0 * math.log10(max(eta_ch_a_base, 1e-300))
    arm_b_loss_db = -10.0 * math.log10(max(eta_ch_b_base, 1e-300))
    total_channel_loss_db = arm_a_loss_db + arm_b_loss_db

    a_angles = (scenario.alice_angles_rad[0], scenario.alice_angles_rad[1])
    b_angles = (scenario.bob_angles_rad[0], scenario.bob_angles_rad[1])
    chsh_settings = (
        (0, 0, a_angles[0], b_angles[0], 1),
        (0, 1, a_angles[0], b_angles[1], -1),
        (1, 0, a_angles[1], b_angles[0], 1),
        (1, 1, a_angles[1], b_angles[1], 1),
    )

    noise_model = (
        _build_dual_arm_aer_noise(ch_a_spec, ch_b_spec, det_a_spec, det_b_spec)
        if scenario.use_aer_noise
        else None
    )

    # Build the 4 canonical Qiskit 2.x Bell-pair measurement circuits.
    circuits: list[QuantumCircuit] = [
        build_bell_pair_circuit(
            bell_state=scenario.source.bell_state,
            alice_angle_rad=ang_a,
            bob_angle_rad=ang_b,
            arm_a_channel=ch_a_spec,
            arm_b_channel=ch_b_spec,
        )
        for _i, _j, ang_a, ang_b, _coeff in chsh_settings
    ]

    dm_sim = None
    if noise_model is not None and scenario.execution_engine in {
        "statevector_qiskit",
        "count_space_qiskit",
    }:
        from qiskit_aer import AerSimulator  # type: ignore[import-not-found]

        dm_sim = AerSimulator(method="density_matrix", noise_model=noise_model)

    setting_probs: list[tuple[float, float, float, float]] = [
        _bell_outcome_probs(
            qc,
            noise_model=noise_model,
            readout_flip_a=det_a_spec.readout_flip_prob,
            readout_flip_b=det_b_spec.readout_flip_prob,
            dm_sim=dm_sim,
            arm_a_channel=ch_a_spec,
            arm_b_channel=ch_b_spec,
            apply_noise=scenario.use_aer_noise,
        )
        for qc in circuits
    ]

    p_d_a = det_a_spec.dark_probability_per_gate(ch_a_spec.background_rate_hz)
    p_d_b = det_b_spec.dark_probability_per_gate(ch_b_spec.background_rate_hz)
    eta_det_a = det_a_spec.effective_efficiency
    eta_det_b = det_b_spec.effective_efficiency
    mu = scenario.source.mean_photon_number
    p_emit = scenario.source.emission_probability
    rep_hz = scenario.source.repetition_rate_hz

    rng = random.Random(scenario.seed)
    np_rng = np.random.default_rng(scenario.seed + 0x9E3779B9)

    n_pulses = scenario.pulses
    base_per_setting = n_pulses // 4
    rem = n_pulses % 4
    pulses_per_setting = [
        base_per_setting + (1 if idx < rem else 0) for idx in range(4)
    ]

    fading_active = _channel_has_fading(ch_a_spec) or _channel_has_fading(ch_b_spec)

    # Track per-setting counts: [n_true, n_acc, n_00, n_01, n_10, n_11]
    setting_true_counts = [0, 0, 0, 0]
    setting_acc_counts = [0, 0, 0, 0]
    setting_outcome_counts = [[0, 0, 0, 0] for _ in range(4)]

    qiskit_circuits_executed = 0
    qiskit_unique_circuits = 4
    est_dead_supp_num = 0.0
    est_dead_supp_den = 0.0
    total_singles_a_est = 0.0
    total_singles_b_est = 0.0
    faded_eta_a_samples: list[float] = []
    faded_eta_b_samples: list[float] = []

    if scenario.execution_engine == "count_space_qiskit":
        # Exact 64-bit multinomial sampling with optional coherence-block fading.
        n_blocks = 256 if fading_active else 1
        for s_idx in range(4):
            n_s = pulses_per_setting[s_idx]
            if n_s == 0:
                continue
            block_base = n_s // n_blocks
            block_rem = n_s % n_blocks
            p_qiskit = setting_probs[s_idx]
            for b_idx in range(n_blocks):
                n_blk = block_base + (1 if b_idx < block_rem else 0)
                if n_blk == 0:
                    continue
                eta_ch_a = (
                    _sample_channel_transmittance(ch_a, rng)
                    if fading_active
                    else eta_ch_a_base
                )
                eta_ch_b = (
                    _sample_channel_transmittance(ch_b, rng)
                    if fading_active
                    else eta_ch_b_base
                )
                if fading_active:
                    faded_eta_a_samples.append(eta_ch_a)
                    faded_eta_b_samples.append(eta_ch_b)
                p_true, p_acc, p_det_a, p_det_b, dead_supp = (
                    _slot_coincidence_probabilities(
                        mu=mu,
                        emission_prob=p_emit,
                        eta_a=eta_ch_a * eta_det_a,
                        eta_b=eta_ch_b * eta_det_b,
                        p_d_a=p_d_a,
                        p_d_b=p_d_b,
                        rep_rate_hz=rep_hz,
                        dead_time_a=det_a_spec.dead_time_s,
                        dead_time_b=det_b_spec.dead_time_s,
                        afterpulse_a=det_a_spec.afterpulse_prob,
                        afterpulse_b=det_b_spec.afterpulse_prob,
                    )
                )
                p_none = max(0.0, 1.0 - p_true - p_acc)
                counts_blk = np_rng.multinomial(n_blk, [p_true, p_acc, p_none])
                n_true_blk = int(counts_blk[0])
                n_acc_blk = int(counts_blk[1])
                setting_true_counts[s_idx] += n_true_blk
                setting_acc_counts[s_idx] += n_acc_blk
                est_dead_supp_num += dead_supp * n_blk
                est_dead_supp_den += n_blk
                total_singles_a_est += p_det_a * n_blk
                total_singles_b_est += p_det_b * n_blk

                if n_true_blk > 0:
                    out_true = np_rng.multinomial(n_true_blk, p_qiskit)
                    for k in range(4):
                        setting_outcome_counts[s_idx][k] += int(out_true[k])
                if n_acc_blk > 0:
                    out_acc = np_rng.multinomial(n_acc_blk, [0.25, 0.25, 0.25, 0.25])
                    for k in range(4):
                        setting_outcome_counts[s_idx][k] += int(out_acc[k])
        qiskit_circuits_executed = 4
    else:
        # Pulse-by-pulse discrete-event survival followed by Qiskit 2.x execution.
        for s_idx in range(4):
            n_s = pulses_per_setting[s_idx]
            if n_s == 0:
                continue
            if not fading_active:
                p_true, p_acc, p_det_a, p_det_b, dead_supp = (
                    _slot_coincidence_probabilities(
                        mu=mu,
                        emission_prob=p_emit,
                        eta_a=eta_ch_a_base * eta_det_a,
                        eta_b=eta_ch_b_base * eta_det_b,
                        p_d_a=p_d_a,
                        p_d_b=p_d_b,
                        rep_rate_hz=rep_hz,
                        dead_time_a=det_a_spec.dead_time_s,
                        dead_time_b=det_b_spec.dead_time_s,
                        afterpulse_a=det_a_spec.afterpulse_prob,
                        afterpulse_b=det_b_spec.afterpulse_prob,
                    )
                )
                p_none = max(0.0, 1.0 - p_true - p_acc)
                counts_s = np_rng.multinomial(n_s, [p_true, p_acc, p_none])
                setting_true_counts[s_idx] = int(counts_s[0])
                setting_acc_counts[s_idx] = int(counts_s[1])
                est_dead_supp_num += dead_supp * n_s
                est_dead_supp_den += n_s
                total_singles_a_est += p_det_a * n_s
                total_singles_b_est += p_det_b * n_s
            else:
                for _ in range(n_s):
                    eta_ch_a = _sample_channel_transmittance(ch_a, rng)
                    eta_ch_b = _sample_channel_transmittance(ch_b, rng)
                    faded_eta_a_samples.append(eta_ch_a)
                    faded_eta_b_samples.append(eta_ch_b)
                    p_true, p_acc, p_det_a, p_det_b, dead_supp = (
                        _slot_coincidence_probabilities(
                            mu=mu,
                            emission_prob=p_emit,
                            eta_a=eta_ch_a * eta_det_a,
                            eta_b=eta_ch_b * eta_det_b,
                            p_d_a=p_d_a,
                            p_d_b=p_d_b,
                            rep_rate_hz=rep_hz,
                            dead_time_a=det_a_spec.dead_time_s,
                            dead_time_b=det_b_spec.dead_time_s,
                            afterpulse_a=det_a_spec.afterpulse_prob,
                            afterpulse_b=det_b_spec.afterpulse_prob,
                        )
                    )
                    u = rng.random()
                    if u < p_true:
                        setting_true_counts[s_idx] += 1
                    elif u < p_true + p_acc:
                        setting_acc_counts[s_idx] += 1
                    est_dead_supp_num += dead_supp
                    est_dead_supp_den += 1.0
                    total_singles_a_est += p_det_a
                    total_singles_b_est += p_det_b

        # Execute Qiskit 2.x circuits for all surviving true coincidences.
        if scenario.execution_engine == "statevector_qiskit":
            for s_idx in range(4):
                n_t = setting_true_counts[s_idx]
                if n_t > 0:
                    out_true = np_rng.multinomial(n_t, setting_probs[s_idx])
                    for k in range(4):
                        setting_outcome_counts[s_idx][k] += int(out_true[k])
                    qiskit_circuits_executed += n_t
        elif scenario.execution_engine == "grouped_qiskit":
            active = [
                (s_idx, circuits[s_idx], setting_true_counts[s_idx])
                for s_idx in range(4)
                if setting_true_counts[s_idx] > 0
            ]
            qiskit_unique_circuits = len(active)
            if active:
                bitstring_lists = _sample_aer_sampler_pubs(
                    [(qc, shots) for _idx, qc, shots in active],
                    noise_model=noise_model,
                    seed=scenario.seed + 0xBEEF,
                )
                for (s_idx, _qc, shots), bitstrings in zip(
                    active,
                    bitstring_lists,
                    strict=True,
                ):
                    qiskit_circuits_executed += shots
                    for bs in bitstrings:
                        y_a = int(bs[-1])
                        y_b = int(bs[-2])
                        setting_outcome_counts[s_idx][2 * y_a + y_b] += 1
        elif scenario.execution_engine == "ungrouped_qiskit":
            max_batch = 256
            expanded: list[tuple[int, QuantumCircuit]] = []
            for s_idx in range(4):
                for _ in range(setting_true_counts[s_idx]):
                    expanded.append((s_idx, circuits[s_idx].copy()))
            qiskit_unique_circuits = len(expanded)
            for start in range(0, len(expanded), max_batch):
                chunk = expanded[start : start + max_batch]
                bitstring_lists = _sample_aer_sampler_pubs(
                    [(qc, 1) for _s, qc in chunk],
                    noise_model=noise_model,
                    seed=scenario.seed + 0xCAFE + start,
                )
                for (s_idx, _qc), bitstrings in zip(
                    chunk,
                    bitstring_lists,
                    strict=True,
                ):
                    bs = bitstrings[0]
                    y_a = int(bs[-1])
                    y_b = int(bs[-2])
                    setting_outcome_counts[s_idx][2 * y_a + y_b] += 1
                    qiskit_circuits_executed += 1

        # Add uncorrelated accidental coincidence outcomes.
        for s_idx in range(4):
            n_a = setting_acc_counts[s_idx]
            if n_a > 0:
                out_acc = np_rng.multinomial(n_a, [0.25, 0.25, 0.25, 0.25])
                for k in range(4):
                    setting_outcome_counts[s_idx][k] += int(out_acc[k])

    # Aggregate statistics & CHSH Bell test.
    true_total = sum(setting_true_counts)
    acc_total = sum(setting_acc_counts)
    coinc_total = true_total + acc_total
    duration_s = n_pulses / rep_hz
    coincidence_rate_hz = coinc_total / duration_s
    detected_est = int(round(0.5 * (total_singles_a_est + total_singles_b_est)))
    detected_rate_hz = detected_est / duration_s

    setting_rows: list[dict[str, Any]] = []
    e_values: list[float] = []
    all_four_present = True
    for s_idx, (i_a, i_b, ang_a, ang_b, coeff) in enumerate(chsh_settings):
        c00, c01, c10, c11 = setting_outcome_counts[s_idx]
        n_ij = c00 + c01 + c10 + c11
        same = c00 + c11
        diff = c01 + c10
        if n_ij > 0:
            corr = (same - diff) / n_ij
            e_values.append(coeff * corr)
        else:
            corr = None
            all_four_present = False
        setting_rows.append(
            {
                "setting_index": s_idx,
                "alice_index": i_a,
                "bob_index": i_b,
                "alice_angle_rad": ang_a,
                "bob_angle_rad": ang_b,
                "chsh_coefficient": coeff,
                "used_for_chsh": True,
                "coincidences": n_ij,
                "true_coincidences": setting_true_counts[s_idx],
                "accidental_coincidences": setting_acc_counts[s_idx],
                "same": same,
                "different": diff,
                "correlation": corr,
            },
        )

    ideal_s_mag = _ideal_chsh_magnitude(
        scenario.source.bell_state,
        a_angles,
        b_angles,
    )

    chsh_s: float | None = None
    chsh_se: float | None = None
    chsh_ci_95: tuple[float | None, float | None] = (None, None)
    chsh_z: float | None = None
    chsh_p: float | None = None
    bell_certified: bool | None = None
    visibility: float | None = None
    fidelity: float | None = None
    optical_error_rate: float | None = None

    if all_four_present and coinc_total > 0:
        chsh_s = abs(sum(e_values))
        summary = chsh_statistical_summary(setting_rows, chsh_s)
        chsh_se = summary["standard_error"]
        ci = summary["confidence_interval"]
        chsh_ci_95 = (ci[0], ci[1])
        raw_z = summary["z_score_above_classical"]
        chsh_z = float(raw_z) if raw_z is not None and math.isfinite(raw_z) else None
        raw_p = summary["p_value_local_realism"]
        chsh_p = float(raw_p) if raw_p is not None and math.isfinite(raw_p) else None
        bell_certified = summary["statistically_significant_violation"]
        if ideal_s_mag > 0.0:
            visibility = min(1.0, max(0.0, chsh_s / ideal_s_mag))
            fidelity = min(1.0, max(0.0, 0.25 * (1.0 + 3.0 * visibility)))
            optical_error_rate = 0.5 * (1.0 - visibility)

    car: float | None = (
        float(true_total) / float(acc_total) if acc_total > 0 else None
    )

    # Expected analytical CAR at baseline transmittance for diagnostics.
    p_true_base, p_acc_base, _, _, _ = _slot_coincidence_probabilities(
        mu=mu,
        emission_prob=p_emit,
        eta_a=eta_ch_a_base * eta_det_a,
        eta_b=eta_ch_b_base * eta_det_b,
        p_d_a=p_d_a,
        p_d_b=p_d_b,
        rep_rate_hz=rep_hz,
        dead_time_a=det_a_spec.dead_time_s,
        dead_time_b=det_b_spec.dead_time_s,
        afterpulse_a=det_a_spec.afterpulse_prob,
        afterpulse_b=det_b_spec.afterpulse_prob,
    )
    expected_car = p_true_base / p_acc_base if p_acc_base > 0.0 else None

    if coinc_total == 0 or not all_four_present:
        assessment = LinkAssessment(
            status="insufficient_coincidences",
            bell_violation_certified=None,
            notes=(
                "Fewer than four populated CHSH analyzer settings; correlation "
                "estimates are withheld as None rather than coerced to zero.",
            ),
        )
    elif bell_certified:
        assessment = LinkAssessment(
            status="signal_certified",
            bell_violation_certified=True,
            notes=(
                f"CHSH violation certified at 95% confidence (S={chsh_s:.4f} "
                f"+/- {1.96 * (chsh_se or 0.0):.4f} > 2.0).",
            ),
        )
    else:
        assessment = LinkAssessment(
            status="sub_threshold_correlation",
            bell_violation_certified=False,
            notes=(
                f"CHSH lower 95% confidence bound does not exceed 2.0 "
                f"(S={chsh_s:.4f}).",
            ),
        )

    dead_frac = (
        est_dead_supp_num / est_dead_supp_den if est_dead_supp_den > 0.0 else 0.0
    )

    # Total two-arm end-to-end loss including detector insertion/quantum efficiencies.
    total_end_to_end_loss_db = -10.0 * math.log10(
        max(eta_ch_a_base * eta_det_a * eta_ch_b_base * eta_det_b, 1e-300),
    )
    faded_total_channel_loss_db = None
    if faded_eta_a_samples and faded_eta_b_samples:
        mean_prod = math.fsum(
            a * b
            for a, b in zip(faded_eta_a_samples, faded_eta_b_samples, strict=True)
        ) / len(faded_eta_a_samples)
        faded_total_channel_loss_db = -10.0 * math.log10(max(mean_prod, 1e-300))

    elapsed_s = time.perf_counter() - t0
    return LinkResult(
        mode="dual_arm_entanglement",
        scenario_digest=scenario.digest(),
        execution_engine=scenario.execution_engine,
        pulses_emitted=n_pulses,
        channel_loss_db=total_channel_loss_db,
        arm_a_loss_db=arm_a_loss_db,
        arm_b_loss_db=arm_b_loss_db,
        total_two_arm_loss_db=total_channel_loss_db,
        detected_count=detected_est,
        detected_rate_hz=detected_rate_hz,
        coincidence_count=coinc_total,
        true_coincidence_count=true_total,
        accidental_coincidence_count=acc_total,
        coincidence_rate_hz=coincidence_rate_hz,
        car=car,
        visibility=visibility,
        state_fidelity=fidelity,
        optical_error_rate=optical_error_rate,
        chsh_s=chsh_s,
        chsh_se=chsh_se,
        chsh_ci_95=chsh_ci_95,
        chsh_z_score=chsh_z,
        chsh_p_value_local_realism=chsh_p,
        bell_violation_certified=bell_certified,
        double_click_count=0,
        double_click_rate=0.0,
        dead_time_suppressed_count=int(round(dead_frac * coinc_total)),
        dead_time_suppressed_fraction=dead_frac,
        afterpulse_count=0,
        afterpulse_fraction=0.0,
        qiskit_circuits_executed=qiskit_circuits_executed,
        qiskit_unique_circuits=qiskit_unique_circuits,
        assessment=assessment,
        setting_correlations=tuple(setting_rows),
        diagnostics={
            "duration_s": duration_s,
            "elapsed_wall_s": elapsed_s,
            "expected_car_baseline": expected_car,
            "car_unbounded": acc_total == 0 and true_total > 0,
            "total_end_to_end_loss_db": total_end_to_end_loss_db,
            "faded_two_arm_channel_loss_db": faded_total_channel_loss_db,
            "qiskit_version": qiskit.__version__,
            "qiskit_aer_version": _qiskit_aer_version(),
        },
    )


# ---------------------------------------------------------------------------
# Single-Arm Polarized Pulse Transmission & State Tomography
# ---------------------------------------------------------------------------


def simulate_polarized_link(scenario: LinkScenario) -> LinkResult:
    """Simulate a single-arm optical polarized pulse link with Qiskit 2.x."""

    t0 = time.perf_counter()
    ch_spec = scenario.channel
    det_spec = scenario.detector

    if scenario.split_fraction is not None:
        seg_a_spec, seg_b_spec = ch_spec.split(scenario.split_fraction)
        segments = (seg_a_spec, seg_b_spec)
        channels = (
            build_optical_channel(seg_a_spec),
            build_optical_channel(seg_b_spec),
        )
    else:
        segments = (ch_spec,)
        channels = (build_optical_channel(ch_spec),)

    base_transmittance = 1.0
    for ch in channels:
        base_transmittance *= float(ch.transmittance())
    channel_loss_db = -10.0 * math.log10(max(base_transmittance, 1e-300))

    noise_model = (
        _build_single_qubit_aer_noise(ch_spec, det_spec)
        if scenario.use_aer_noise
        else None
    )

    dm_sim = None
    if noise_model is not None:
        from qiskit_aer import AerSimulator  # type: ignore[import-not-found]

        dm_sim = AerSimulator(method="density_matrix", noise_model=noise_model)

    # Precompute exact Qiskit single-photon P(y=1) for all (bit, prep, meas) specs.
    p_bit1_table: dict[tuple[int, str, str], float] = {}
    circuit_cache: dict[tuple[int, str, str], QuantumCircuit] = {}
    for bit in (0, 1):
        for p_basis in ("Z", "X"):
            for m_basis in ("Z", "X"):
                qc = build_single_qubit_circuit(
                    bit=bit,
                    prep_basis=p_basis,
                    meas_basis=m_basis,
                    channel=ch_spec,
                )
                circuit_cache[(bit, p_basis, m_basis)] = qc
                p_bit1_table[(bit, p_basis, m_basis)] = _single_qubit_bit1_prob(
                    qc,
                    noise_model=noise_model,
                    readout_flip_prob=det_spec.readout_flip_prob,
                    dm_sim=dm_sim,
                    channel=ch_spec,
                    apply_noise=scenario.use_aer_noise,
                )

    rng = random.Random(scenario.seed)
    n_pulses = scenario.pulses
    rep_hz = scenario.source.repetition_rate_hz
    dt_s = 1.0 / rep_hz
    bases = scenario.prepared_bases
    mu = scenario.source.mean_photon_number
    p_emit = scenario.source.emission_probability
    prep_err = scenario.source.preparation_error_prob
    fading = any(_channel_has_fading(seg) for seg in segments)
    bg_hz = ch_spec.background_rate_hz

    receiver = build_receiver(det_spec)
    is_squashing = isinstance(receiver, SquashingReceiver)
    is_quad = det_spec.architecture == "quad_passive_pbs"

    # Generate pulse train specs & surviving photon counts.
    pulse_bits: list[int] = []
    pulse_prep: list[str] = []
    pulse_meas: list[str] = []
    pulse_photons: list[int] = []
    surviving_indices: list[int] = []

    for idx in range(n_pulses):
        bit = rng.randrange(2)
        eff_bit = 1 - bit if (prep_err > 0.0 and rng.random() < prep_err) else bit
        p_basis = bases[rng.randrange(len(bases))]
        m_basis = bases[rng.randrange(len(bases))]

        if scenario.source.kind == "weak_coherent_laser":
            emitted_k = _sample_poisson(rng, float(mu or 0.0))
        else:
            emitted_k = 1 if rng.random() < p_emit else 0

        if emitted_k > 0:
            eta = 1.0
            for seg_spec, seg_ch in zip(segments, channels, strict=True):
                seg_eta = (
                    _sample_channel_transmittance(seg_ch, rng)
                    if fading
                    else float(seg_ch.transmittance())
                )
                eta *= seg_eta * _pdl_factor(seg_spec, bit=eff_bit, basis=p_basis)
            surv_k = _sample_binomial(rng, emitted_k, min(1.0, max(0.0, eta)))
        else:
            surv_k = 0

        pulse_bits.append(bit)
        pulse_prep.append(p_basis)
        pulse_meas.append(m_basis)
        pulse_photons.append(surv_k)
        if surv_k > 0:
            surviving_indices.append(idx)

    # Quantum measurement outcomes for single-photon events via selected engine.
    qiskit_bits: dict[int, int] = {}
    qiskit_circuits_executed = 0
    qiskit_unique_circuits = 0

    if scenario.execution_engine == "grouped_qiskit" and surviving_indices:
        groups: dict[tuple[int, str, str], list[int]] = {}
        for idx in surviving_indices:
            spec = (pulse_bits[idx], pulse_prep[idx], pulse_meas[idx])
            groups.setdefault(spec, []).append(idx)
        qiskit_unique_circuits = len(groups)
        pubs_in = [
            (circuit_cache[spec], len(indices)) for spec, indices in groups.items()
        ]
        bitstring_lists = _sample_aer_sampler_pubs(
            pubs_in,
            noise_model=noise_model,
            seed=scenario.seed + 0x1234,
        )
        for (_spec, indices), bitstrings in zip(
            groups.items(),
            bitstring_lists,
            strict=True,
        ):
            qiskit_circuits_executed += len(indices)
            for idx, bs in zip(indices, bitstrings, strict=True):
                qiskit_bits[idx] = int(bs[-1])
    elif scenario.execution_engine == "ungrouped_qiskit" and surviving_indices:
        max_batch = 256
        qiskit_unique_circuits = len(surviving_indices)
        for start in range(0, len(surviving_indices), max_batch):
            chunk_idx = surviving_indices[start : start + max_batch]
            pubs_in = [
                (
                    circuit_cache[
                        (pulse_bits[i], pulse_prep[i], pulse_meas[i])
                    ].copy(),
                    1,
                )
                for i in chunk_idx
            ]
            bitstring_lists = _sample_aer_sampler_pubs(
                pubs_in,
                noise_model=noise_model,
                seed=scenario.seed + 0x2345 + start,
            )
            for i, bs_list in zip(chunk_idx, bitstring_lists, strict=True):
                qiskit_bits[i] = int(bs_list[0][-1])
                qiskit_circuits_executed += 1
    else:
        # statevector_qiskit or count_space_qiskit: exact cached Qiskit probabilities
        qiskit_unique_circuits = len(circuit_cache)
        for idx in surviving_indices:
            p1 = p_bit1_table[(pulse_bits[idx], pulse_prep[idx], pulse_meas[idx])]
            qiskit_bits[idx] = 1 if rng.random() < p1 else 0
            qiskit_circuits_executed += 1

    # Physical receiver evaluation with dead time, afterpulsing, and PBS squashing.
    detected_count = 0
    matched_count = 0
    matched_errors = 0
    double_clicks = 0
    dead_time_blocked = 0
    afterpulse_count = 0

    for idx in range(n_pulses):
        time_s = idx * dt_s
        surv_k = pulse_photons[idx]
        bit = pulse_bits[idx]
        p_basis = pulse_prep[idx]
        m_basis = pulse_meas[idx]

        if is_squashing:
            assert isinstance(receiver, SquashingReceiver)
            p1_z = p_bit1_table[(bit, p_basis, "Z")]
            p1_x = p_bit1_table[(bit, p_basis, "X")]
            det_res = receiver.detect_fast(
                signal_present=surv_k > 0,
                signal_photon_number=surv_k,
                measured_bit=qiskit_bits.get(idx) if surv_k == 1 else None,
                rng=rng,
                time_s=time_s,
                background_count_rate_hz=bg_hz,
                p_bit1=(
                    p_bit1_table[(bit, p_basis, m_basis)] if not is_quad else None
                ),
                p_bit1_z=p1_z,
                p_bit1_x=p1_x,
                basis=None if is_quad else m_basis,
            )
            eff_meas_basis = det_res.measured_basis or m_basis
        else:
            assert isinstance(receiver, ThresholdDetector)
            det_res = receiver.detect_fast(
                signal_present=surv_k > 0,
                signal_photon_number=surv_k,
                measured_bit=qiskit_bits.get(idx),
                rng=rng,
                time_s=time_s,
                background_count_rate_hz=bg_hz,
            )
            eff_meas_basis = m_basis

        if det_res.blocked_by_dead_time:
            dead_time_blocked += 1
        if det_res.double_click:
            double_clicks += 1
        if det_res.afterpulse:
            afterpulse_count += 1
        if det_res.detected and det_res.bob_bit is not None:
            detected_count += 1
            if eff_meas_basis == p_basis:
                matched_count += 1
                if det_res.bob_bit != bit:
                    matched_errors += 1

    # Exact Qiskit Kraus average state fidelity over prepared states.
    fidelities: list[float] = []
    for p_basis in bases:
        for bit in (0, 1):
            prep = QuantumCircuit(1)
            if bit == 1:
                prep.x(0)
            if p_basis == "X":
                prep.h(0)
            rho0 = DensityMatrix.from_instruction(prep)
            rho_out = rho0
            for seg in segments:
                rho_out = _apply_single_qubit_kraus(rho_out, seg, target_qubit=0)
            fidelities.append(
                min(1.0, max(0.0, float(state_fidelity(rho0, rho_out)))),
            )
    mean_kraus_fidelity = math.fsum(fidelities) / len(fidelities)

    duration_s = n_pulses / rep_hz
    detected_rate_hz = detected_count / duration_s
    double_click_rate = double_clicks / n_pulses
    dead_frac = dead_time_blocked / n_pulses
    afterpulse_frac = (
        afterpulse_count / detected_count if detected_count > 0 else 0.0
    )

    if matched_count == 0:
        opt_err = None
        visibility = None
        assessment = LinkAssessment(
            status="insufficient_detections",
            bell_violation_certified=None,
            notes=(
                "Zero matched-basis detections recorded; optical error rate and "
                "visibility are withheld as None.",
            ),
        )
    else:
        opt_err = matched_errors / matched_count
        visibility = max(0.0, 1.0 - 2.0 * opt_err)
        status = (
            "signal_certified" if opt_err < 0.25 else "sub_threshold_correlation"
        )
        assessment = LinkAssessment(
            status=status,
            bell_violation_certified=None,
            notes=(
                f"Recorded {detected_count} detections ({matched_count} matched-basis, "
                f"optical error rate={opt_err:.4f}).",
            ),
        )

    elapsed_s = time.perf_counter() - t0
    return LinkResult(
        mode="polarized_pulse",
        scenario_digest=scenario.digest(),
        execution_engine=scenario.execution_engine,
        pulses_emitted=n_pulses,
        channel_loss_db=channel_loss_db,
        arm_a_loss_db=None,
        arm_b_loss_db=None,
        total_two_arm_loss_db=None,
        detected_count=detected_count,
        detected_rate_hz=detected_rate_hz,
        coincidence_count=0,
        true_coincidence_count=0,
        accidental_coincidence_count=0,
        coincidence_rate_hz=0.0,
        car=None,
        visibility=visibility,
        state_fidelity=mean_kraus_fidelity if matched_count > 0 else None,
        optical_error_rate=opt_err,
        chsh_s=None,
        chsh_se=None,
        chsh_ci_95=(None, None),
        chsh_z_score=None,
        chsh_p_value_local_realism=None,
        bell_violation_certified=None,
        double_click_count=double_clicks,
        double_click_rate=double_click_rate,
        dead_time_suppressed_count=dead_time_blocked,
        dead_time_suppressed_fraction=dead_frac,
        afterpulse_count=afterpulse_count,
        afterpulse_fraction=afterpulse_frac,
        qiskit_circuits_executed=qiskit_circuits_executed,
        qiskit_unique_circuits=qiskit_unique_circuits,
        assessment=assessment,
        diagnostics={
            "matched_basis_detections": matched_count,
            "matched_basis_errors": matched_errors,
            "kraus_channel_fidelity": mean_kraus_fidelity,
            "split_fraction": scenario.split_fraction,
            "duration_s": duration_s,
            "elapsed_wall_s": elapsed_s,
            "qiskit_version": qiskit.__version__,
            "qiskit_aer_version": _qiskit_aer_version(),
        },
    )


def simulate_link(scenario: LinkScenario) -> LinkResult:
    """Dispatch a ``LinkScenario`` to the appropriate physical simulation path."""

    if scenario.mode == "dual_arm_entanglement":
        return simulate_entanglement_link(scenario)
    return simulate_polarized_link(scenario)


# ---------------------------------------------------------------------------
# Quantum Link Inspector (QASM, Kraus Density Matrix, Bloch Vector, Purity)
# ---------------------------------------------------------------------------


def _bloch_vector(rho: DensityMatrix) -> list[float]:
    data = np.asarray(rho.data, dtype=complex)
    return [
        _clean_float(float(np.real(np.trace(data @ _PAULI_X)))),
        _clean_float(float(np.real(np.trace(data @ _PAULI_Y)))),
        _clean_float(float(np.real(np.trace(data @ _PAULI_Z)))),
    ]


def _purity(rho: DensityMatrix) -> float:
    data = np.asarray(rho.data, dtype=complex)
    return min(1.0, max(0.0, _clean_float(float(np.real(np.trace(data @ data))))))


def _serialize_circuit(label: str, circuit: QuantumCircuit) -> dict[str, Any]:
    gates: list[dict[str, Any]] = []
    for instruction in circuit.data:
        op = instruction.operation
        gates.append(
            {
                "gate": str(op.name),
                "qubits": [int(circuit.find_bit(b).index) for b in instruction.qubits],
                "clbits": [int(circuit.find_bit(b).index) for b in instruction.clbits],
                "params": [_clean_float(float(p)) for p in op.params],
            },
        )
    return {
        "label": label,
        "ascii_diagram": str(circuit.draw(output="text")),
        "qasm2": qasm2.dumps(circuit),
        "gates": gates,
        "num_qubits": int(circuit.num_qubits),
        "num_clbits": int(circuit.num_clbits),
        "depth": int(circuit.depth()),
        "metadata": dict(circuit.metadata or {}),
    }


def _matrix_real_imag(
    rho: DensityMatrix,
) -> tuple[list[list[float]], list[list[float]]]:
    data = np.asarray(rho.data, dtype=complex)
    real_part = [[_clean_float(v.real) for v in row] for row in data]
    imag_part = [[_clean_float(v.imag) for v in row] for row in data]
    return real_part, imag_part


def inspect_quantum_link(scenario: LinkScenario) -> dict[str, Any]:
    """Return Qiskit OpenQASM, Kraus density matrices, Bloch vectors, and fidelity."""

    if scenario.mode == "dual_arm_entanglement":
        ch_a = scenario.effective_arm_a_channel
        ch_b = scenario.effective_arm_b_channel
        opt_a = build_optical_channel(ch_a)
        opt_b = build_optical_channel(ch_b)
        a0, a1 = scenario.alice_angles_rad[0], scenario.alice_angles_rad[1]
        b0, b1 = scenario.bob_angles_rad[0], scenario.bob_angles_rad[1]

        circuits = [
            _serialize_circuit(
                f"CHSH ({label})",
                build_bell_pair_circuit(
                    bell_state=scenario.source.bell_state,
                    alice_angle_rad=ang_a,
                    bob_angle_rad=ang_b,
                    arm_a_channel=ch_a,
                    arm_b_channel=ch_b,
                ),
            )
            for label, ang_a, ang_b in (
                ("a0,b0", a0, b0),
                ("a0,b1", a0, b1),
                ("a1,b0", a1, b0),
                ("a1,b1", a1, b1),
            )
        ]

        prep = QuantumCircuit(2)
        if scenario.source.bell_state == "phi_plus":
            prep.h(0)
            prep.cx(0, 1)
            label = "|Phi+>"
        else:
            prep.h(0)
            prep.x(1)
            prep.cx(0, 1)
            prep.z(0)
            label = "|Psi->"

        rho_before = DensityMatrix.from_instruction(prep)
        rho_mid = _apply_single_qubit_kraus(rho_before, ch_a, target_qubit=0)
        rho_after = _apply_single_qubit_kraus(
            rho_mid,
            ch_b,
            target_qubit=1,
            invert_misalignment=True,
        )
        dm_real, dm_imag = _matrix_real_imag(rho_after)
        raw_fid = _clean_float(float(state_fidelity(rho_before, rho_after)))
        fid = min(1.0, max(0.0, raw_fid))
        states = [
            {
                "label": label,
                "bell_state": scenario.source.bell_state,
                "reduced_arm_a_bloch": _bloch_vector(partial_trace(rho_after, [1])),
                "reduced_arm_b_bloch": _bloch_vector(partial_trace(rho_after, [0])),
                "purity_before": _purity(rho_before),
                "purity_after": _purity(rho_after),
                "state_fidelity": fid,
                "density_matrix_real": dm_real,
                "density_matrix_imag": dm_imag,
            },
        ]
        eta_a = float(opt_a.transmittance())
        eta_b = float(opt_b.transmittance())
        channel_summary: Mapping[str, Any] = {
            "arm_a_medium": ch_a.medium,
            "arm_b_medium": ch_b.medium,
            "arm_a_loss_db": -10.0 * math.log10(max(eta_a, 1e-300)),
            "arm_b_loss_db": -10.0 * math.log10(max(eta_b, 1e-300)),
            "total_two_arm_loss_db": -10.0 * math.log10(max(eta_a * eta_b, 1e-300)),
        }
    else:
        ch = scenario.channel
        segments = (
            ch.split(scenario.split_fraction)
            if scenario.split_fraction is not None
            else (ch,)
        )
        total_eta = 1.0
        for seg in segments:
            total_eta *= float(build_optical_channel(seg).transmittance())

        circuits = [
            _serialize_circuit(
                f"Polarized pulse {lbl}",
                build_single_qubit_circuit(
                    bit=b,
                    prep_basis=pb,
                    meas_basis=mb,
                    channel=ch,
                ),
            )
            for lbl, b, pb, mb in (
                ("|0> (Z->Z)", 0, "Z", "Z"),
                ("|1> (Z->Z)", 1, "Z", "Z"),
                ("|+> (X->X)", 0, "X", "X"),
                ("|-> (X->X)", 1, "X", "X"),
            )
        ]

        states = []
        probe_states = (
            ("|0>", 0, "Z"),
            ("|1>", 1, "Z"),
            ("|+>", 0, "X"),
            ("|->", 1, "X"),
        )
        for lbl, b, pb in probe_states:
            prep = QuantumCircuit(1)
            if b == 1:
                prep.x(0)
            if pb == "X":
                prep.h(0)
            rho_before = DensityMatrix.from_instruction(prep)
            rho_after = rho_before
            for seg in segments:
                rho_after = _apply_single_qubit_kraus(rho_after, seg, target_qubit=0)
            dm_real, dm_imag = _matrix_real_imag(rho_after)
            fid = min(
                1.0,
                max(0.0, _clean_float(float(state_fidelity(rho_before, rho_after)))),
            )
            states.append(
                {
                    "label": lbl,
                    "basis": pb,
                    "bit": b,
                    "bloch_before": _bloch_vector(rho_before),
                    "bloch_after": _bloch_vector(rho_after),
                    "purity_before": _purity(rho_before),
                    "purity_after": _purity(rho_after),
                    "state_fidelity": fid,
                    "density_matrix_real": dm_real,
                    "density_matrix_imag": dm_imag,
                },
            )

        channel_summary = {
            "medium": ch.medium,
            "distance_km": ch.distance_km,
            "split_fraction": scenario.split_fraction,
            "transmittance": _clean_float(total_eta),
            "loss_db": -10.0 * math.log10(max(total_eta, 1e-300)),
            "pdl_db": ch.pdl_db,
            "depolarizing_prob": ch.depolarizing_prob,
            "phase_damping_prob": ch.phase_damping_prob,
            "optical_misalignment_error": ch.optical_misalignment_error,
        }

    return {
        "mode": scenario.mode,
        "scenario_digest": scenario.digest(),
        "qiskit_version": qiskit.__version__,
        "qiskit_aer_version": _qiskit_aer_version(),
        "circuits": circuits,
        "states": states,
        "channel_summary": dict(channel_summary),
    }
