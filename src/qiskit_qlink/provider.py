"""Native Qiskit 2.x BackendV2, BaseSamplerV2 primitive, and Provider plugins.

Exposes physical optical quantum links as first-class Qiskit 2.x objects:
- :class:`PhotonicLinkBackend`: a :class:`~qiskit.providers.BackendV2` carrying
  a physical :class:`~qiskit.transpiler.Target`, calibrated Aer
  :class:`NoiseModel`, and :meth:`run` compatible with ``transpile()`` and
  :class:`~qiskit.primitives.BackendSamplerV2`.
- :class:`PhotonicLinkSamplerV2`: a native :class:`~qiskit.primitives.BaseSamplerV2`
  primitive accepting standard Qiskit V2 PUBs ``(circuit, param_values, shots)``
  and returning :class:`~qiskit.primitives.PrimitiveResult` with
  :class:`~qiskit.primitives.BitArray` data bins plus photonic loss/erasure and
  SPAD metadata.
- :class:`PhotonicLinkProvider`: convenience provider cataloging the curated
  experimental benchmarks and custom optical link backends.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from qiskit.circuit import Delay, Measure, Parameter, QuantumCircuit
from qiskit.circuit.library import (
    CXGate,
    CZGate,
    HGate,
    IGate,
    RXGate,
    RYGate,
    RZGate,
    SdgGate,
    SGate,
    UGate,
    XGate,
    YGate,
    ZGate,
)
from qiskit.primitives import BaseSamplerV2, PrimitiveJob
from qiskit.primitives.containers import (
    BitArray,
    DataBin,
    PrimitiveResult,
    SamplerPub,
    SamplerPubLike,
    SamplerPubResult,
)
from qiskit.providers import BackendV2, JobStatus, JobV1, Options
from qiskit.quantum_info import DensityMatrix, Kraus
from qiskit.result import Result
from qiskit.transpiler import InstructionProperties, Target

from .engine import (
    _PAULI_I,
    _PAULI_X,
    _PAULI_Y,
    _PAULI_Z,
    _build_dual_arm_aer_noise,
    _build_single_qubit_aer_noise,
    _slot_coincidence_probabilities,
    build_optical_channel,
)
from .models import ChannelSpec, DetectorSpec, LinkScenario, SourceSpec
from .presets import list_presets, load_preset
from .transpiler import PhotonicChannelPass

_C_FIBER_M_S = 2.0e8
_C_VACUUM_M_S = 2.99792458e8
_LOSS_MODES = frozenset({"postselected", "pulse_budget"})


def _channel_flight_time_s(spec: ChannelSpec) -> float:
    speed = _C_FIBER_M_S if spec.medium in {"fiber", "underwater"} else _C_VACUUM_M_S
    return max(1e-12, (spec.distance_km * 1_000.0) / speed)


def _package_version() -> str:
    try:
        from importlib.metadata import version

        return version("qiskit-qlink")
    except Exception:
        return "0.1.0"


def _circuit_measurement_map(
    circuit: QuantumCircuit,
) -> tuple[list[tuple[int, int]], list[tuple[str, list[int]]]]:
    """Return ``(qubit_to_clbit_pairs, creg_bit_positions)``."""

    meas_pairs: list[tuple[int, int]] = []
    for inst in circuit.data:
        if inst.operation.name == "measure":
            q_idx = circuit.find_bit(inst.qubits[0]).index
            c_idx = circuit.find_bit(inst.clbits[0]).index
            meas_pairs.append((q_idx, c_idx))
    creg_positions: list[tuple[str, list[int]]] = []
    for creg in circuit.cregs:
        positions = [circuit.find_bit(bit).index for bit in creg]
        creg_positions.append((creg.name, positions))
    return meas_pairs, creg_positions


def _apply_incoherent_kraus(
    rho: DensityMatrix,
    channel: ChannelSpec,
    *,
    target_qubit: int,
) -> DensityMatrix:
    """Apply incoherent Kraus depolarization and phase damping only.

    Coherent birefringence and optical misalignment unitaries are applied once
    at the circuit level via :class:`PhotonicChannelPass` to avoid double-
    counting when circuits are transpiled with ``init_method="qiskit_qlink"``.
    """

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


def _evolve_circuit_outcome_probs(
    circuit: QuantumCircuit,
    *,
    channels_by_qubit: dict[int, ChannelSpec],
    detectors_by_qubit: dict[int, DetectorSpec],
    use_aer_noise: bool,
) -> tuple[np.ndarray, int]:
    """Compute exact Qiskit Born outcome probabilities over measured clbits.

    Returns ``(probs, num_clbits)`` where index ``idx`` corresponds to little-
    endian integer value of ``clbits`` (bit 0 = ``c[0]``).
    """

    num_clbits = circuit.num_clbits
    if num_clbits == 0:
        return np.array([1.0], dtype=float), 0

    meas_pairs, _ = _circuit_measurement_map(circuit)
    if not meas_pairs:
        probs = np.zeros(1 << num_clbits, dtype=float)
        probs[0] = 1.0
        return probs, num_clbits

    # Apply physical optical channel rotations once if not already transpiled.
    active_circuit = circuit
    already_applied = bool((circuit.metadata or {}).get("qiskit_qlink_channel_applied"))
    if not already_applied and channels_by_qubit:
        active_circuit = PhotonicChannelPass(channels_by_qubit)(circuit)

    unitary = active_circuit.remove_final_measurements(inplace=False)
    clean_qc = QuantumCircuit(unitary.num_qubits)
    for inst in unitary.data:
        if inst.operation.name in {"barrier", "delay"}:
            continue
        clean_qc.append(inst.operation, inst.qubits)

    rho = DensityMatrix.from_instruction(clean_qc)
    if use_aer_noise:
        for q_idx, ch in sorted(channels_by_qubit.items()):
            if q_idx < clean_qc.num_qubits:
                rho = _apply_incoherent_kraus(rho, ch, target_qubit=q_idx)

    raw_q_probs = np.real(np.diag(np.asarray(rho.data, dtype=complex)))
    raw_q_probs = np.clip(raw_q_probs, 0.0, 1.0)
    total_raw = float(np.sum(raw_q_probs))
    if total_raw > 0.0:
        raw_q_probs /= total_raw

    # Project qubit basis probabilities onto classical bits (with readout flips).
    n_states = 1 << clean_qc.num_qubits
    c_probs = np.zeros(1 << num_clbits, dtype=float)

    # First map noiseless qubit outcomes to classical register outcomes.
    for q_state in range(n_states):
        p_state = float(raw_q_probs[q_state])
        if p_state <= 0.0:
            continue
        c_state = 0
        for q_idx, c_idx in meas_pairs:
            if (q_state >> q_idx) & 1:
                c_state |= 1 << c_idx
        c_probs[c_state] += p_state

    # Apply independent symmetric readout bit-flip confusion on measured qubits.
    if use_aer_noise:
        for q_idx, c_idx in meas_pairs:
            det = detectors_by_qubit.get(q_idx)
            if det is None or det.readout_flip_prob <= 0.0:
                continue
            r = det.readout_flip_prob
            next_probs = np.zeros_like(c_probs)
            bit_mask = 1 << c_idx
            for c_state in range(1 << num_clbits):
                p = c_probs[c_state]
                if p <= 0.0:
                    continue
                next_probs[c_state] += p * (1.0 - r)
                next_probs[c_state ^ bit_mask] += p * r
            c_probs = next_probs

    total_c = float(np.sum(c_probs))
    if total_c > 0.0:
        c_probs /= total_c
    else:
        c_probs = np.full(1 << num_clbits, 1.0 / (1 << num_clbits), dtype=float)
    return c_probs, num_clbits


def _link_detection_statistics(
    scenario: LinkScenario,
    num_qubits: int,
) -> dict[str, float]:
    """Compute physical optical link survival, dark/accidental, and CAR metrics."""

    if scenario.mode == "dual_arm_entanglement" and num_qubits >= 2:
        ch_a = scenario.effective_arm_a_channel
        ch_b = scenario.effective_arm_b_channel
        det_a = scenario.effective_arm_a_detector
        det_b = scenario.effective_arm_b_detector
        eta_ch_a = float(build_optical_channel(ch_a).transmittance())
        eta_ch_b = float(build_optical_channel(ch_b).transmittance())
        p_d_a = det_a.dark_probability_per_gate(ch_a.background_rate_hz)
        p_d_b = det_b.dark_probability_per_gate(ch_b.background_rate_hz)
        p_true, p_acc, _p_det_a, _p_det_b, dead_supp = _slot_coincidence_probabilities(
            mu=scenario.source.mean_photon_number,
            emission_prob=scenario.source.emission_probability,
            eta_a=eta_ch_a * det_a.effective_efficiency,
            eta_b=eta_ch_b * det_b.effective_efficiency,
            p_d_a=p_d_a,
            p_d_b=p_d_b,
            rep_rate_hz=scenario.source.repetition_rate_hz,
            dead_time_a=det_a.dead_time_s,
            dead_time_b=det_b.dead_time_s,
            afterpulse_a=det_a.afterpulse_prob,
            afterpulse_b=det_b.afterpulse_prob,
        )
        p_total = p_true + p_acc
        loss_db = -10.0 * math.log10(max(eta_ch_a * eta_ch_b, 1e-300))
        acc_frac = p_acc / p_total if p_total > 0.0 else 0.0
        return {
            "channel_loss_db": loss_db,
            "p_true": p_true,
            "p_accidental": p_acc,
            "p_detect": p_total,
            "accidental_fraction": acc_frac,
            "dead_time_suppression": dead_supp,
        }

    ch = scenario.channel
    det = scenario.detector
    eta_ch = float(build_optical_channel(ch).transmittance())
    eta_eff = eta_ch * det.effective_efficiency
    mu = scenario.source.mean_photon_number
    if scenario.source.kind == "weak_coherent_laser" and mu is not None:
        p_sig = -math.expm1(-mu * eta_eff)
    else:
        p_sig = scenario.source.emission_probability * eta_eff
    p_dark = det.dark_probability_per_gate(ch.background_rate_hz)
    p_inc = min(1.0, p_sig + (1.0 - p_sig) * p_dark)
    r_inc = scenario.source.repetition_rate_hz * p_inc
    live = 1.0 / (1.0 + r_inc * det.dead_time_s) if det.dead_time_s > 0.0 else 1.0
    p_true = p_sig * (1.0 - p_dark) * live
    p_total = p_inc * live
    p_acc = max(0.0, p_total - p_true)
    loss_db = -10.0 * math.log10(max(eta_ch, 1e-300))
    acc_frac = p_acc / p_total if p_total > 0.0 else 0.0
    return {
        "channel_loss_db": loss_db,
        "p_true": p_true,
        "p_accidental": p_acc,
        "p_detect": p_total,
        "accidental_fraction": acc_frac,
        "dead_time_suppression": max(0.0, 1.0 - live),
    }


def _sample_photonic_circuit_outcomes(
    circuit: QuantumCircuit,
    *,
    scenario: LinkScenario,
    shots: int,
    loss_mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample integer classical-register outcomes for one bound circuit.

    Returns ``(outcomes_int_array, metadata_dict)``.
    """

    if scenario.mode == "dual_arm_entanglement" and circuit.num_qubits >= 2:
        ch_map = {
            0: scenario.effective_arm_a_channel,
            1: scenario.effective_arm_b_channel,
        }
        det_map = {
            0: scenario.effective_arm_a_detector,
            1: scenario.effective_arm_b_detector,
        }
    else:
        ch_map = {0: scenario.channel}
        det_map = {0: scenario.detector}

    c_probs, num_clbits = _evolve_circuit_outcome_probs(
        circuit,
        channels_by_qubit=ch_map,
        detectors_by_qubit=det_map,
        use_aer_noise=scenario.use_aer_noise,
    )
    stats = _link_detection_statistics(scenario, circuit.num_qubits)
    p_det = stats["p_detect"]
    acc_frac = stats["accidental_fraction"]
    n_outcomes = 1 << num_clbits
    uniform = np.full(n_outcomes, 1.0 / n_outcomes, dtype=float)
    mixed_probs = (1.0 - acc_frac) * c_probs + acc_frac * uniform
    mixed_probs = np.clip(mixed_probs, 0.0, 1.0)
    mixed_probs /= float(np.sum(mixed_probs))

    if loss_mode == "pulse_budget":
        n_detected = int(rng.binomial(shots, min(1.0, max(0.0, p_det))))
        n_erased = shots - n_detected
        expected_pulses = float(shots)
    else:
        n_detected = int(shots)
        expected_pulses = float(shots) / p_det if p_det > 0.0 else math.inf
        n_erased = (
            max(0, int(round(expected_pulses - n_detected)))
            if math.isfinite(expected_pulses)
            else 0
        )

    if n_detected > 0:
        counts = rng.multinomial(n_detected, mixed_probs)
        samples = np.repeat(np.arange(n_outcomes, dtype=np.int64), counts)
        rng.shuffle(samples)
    else:
        samples = np.empty(0, dtype=np.int64)

    meta: dict[str, Any] = {
        "loss_mode": loss_mode,
        "scenario_name": scenario.name or scenario.mode,
        "scenario_digest": scenario.digest(),
        "channel_loss_db": stats["channel_loss_db"],
        "detection_probability_per_slot": p_det,
        "accidental_fraction": acc_frac,
        "dead_time_suppression": stats["dead_time_suppression"],
        "photons_detected": n_detected,
        "photons_erased": n_erased,
        "expected_emitted_pulses": (
            expected_pulses if math.isfinite(expected_pulses) else None
        ),
        "qiskit_qlink_version": _package_version(),
    }
    return samples, meta


class PhotonicTarget(Target):
    """Qiskit ``Target`` subclass carrying optical link channel specifications."""

    photonic_channels: dict[int, ChannelSpec]

    def __new__(
        cls,
        *args: Any,
        photonic_channels: dict[int, ChannelSpec] | None = None,
        **kwargs: Any,
    ) -> PhotonicTarget:
        obj = super().__new__(cls, *args, **kwargs)
        obj.photonic_channels = dict(photonic_channels or {})
        return obj


class PhotonicLinkJob(JobV1):
    """Completed synchronous Qiskit ``JobV1`` from :class:`PhotonicLinkBackend`."""

    def __init__(
        self,
        backend: PhotonicLinkBackend,
        job_id: str,
        result: Result,
    ) -> None:
        super().__init__(backend, job_id)
        self._result = result

    def submit(self) -> None:
        return None

    def result(self) -> Result:
        return self._result

    def status(self) -> JobStatus:
        return JobStatus.DONE


class PhotonicLinkBackend(BackendV2):
    """Native Qiskit 2.x ``BackendV2`` backed by a physical optical quantum link.

    Constructs a Qiskit :class:`~qiskit.transpiler.Target` whose gate set,
    propagation durations, and error rates reflect the physical optical
    :class:`LinkScenario`, and executes arbitrary 1- or 2-qubit circuits with
    Kraus depolarization, optical misalignment, photon survival, and SPAD noise.
    Compatible with ``qiskit.transpile`` and ``BackendSamplerV2``.
    """

    def __init__(
        self,
        scenario: LinkScenario | None = None,
        *,
        name: str | None = None,
        loss_mode: str = "postselected",
        provider: Any | None = None,
    ) -> None:
        if loss_mode not in _LOSS_MODES:
            raise ValueError(
                f"loss_mode must be one of {sorted(_LOSS_MODES)}, got {loss_mode!r}",
            )
        self._scenario = scenario or LinkScenario()
        self._loss_mode = loss_mode
        backend_name = name or (
            f"qiskit_qlink_{self._scenario.name}"
            if self._scenario.name
            else f"qiskit_qlink_{self._scenario.mode}"
        )
        super().__init__(
            provider=provider,
            name=backend_name,
            description=(
                f"Physical optical quantum link backend ({self._scenario.mode}, "
                f"medium={self._scenario.channel.medium})."
            ),
            backend_version=_package_version(),
        )
        self._target = self._build_target(self._scenario)

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        *,
        loss_mode: str = "postselected",
        seed: int | None = None,
        provider: Any | None = None,
    ) -> PhotonicLinkBackend:
        """Instantiate a ``BackendV2`` from a curated experimental link preset."""

        scenario = load_preset(preset_name, seed=seed)
        return cls(
            scenario,
            name=f"qiskit_qlink_{preset_name}",
            loss_mode=loss_mode,
            provider=provider,
        )

    @property
    def scenario(self) -> LinkScenario:
        return self._scenario

    @property
    def loss_mode(self) -> str:
        return self._loss_mode

    @property
    def target(self) -> Target:
        return self._target

    @property
    def max_circuits(self) -> int:
        return 1024

    @classmethod
    def _default_options(cls) -> Options:
        return Options(
            shots=1024,
            seed_simulator=None,
            memory=False,
            loss_mode=None,
        )

    def noise_model(self) -> Any | None:
        """Return the calibrated Qiskit Aer ``NoiseModel`` for this optical link."""

        if not self._scenario.use_aer_noise:
            return None
        if self._scenario.mode == "dual_arm_entanglement":
            return _build_dual_arm_aer_noise(
                self._scenario.effective_arm_a_channel,
                self._scenario.effective_arm_b_channel,
                self._scenario.effective_arm_a_detector,
                self._scenario.effective_arm_b_detector,
            )
        return _build_single_qubit_aer_noise(
            self._scenario.channel,
            self._scenario.detector,
        )

    @staticmethod
    def _build_target(scenario: LinkScenario) -> PhotonicTarget:
        is_dual = scenario.mode == "dual_arm_entanglement"
        num_qubits = 2 if is_dual else 1
        dt = 1.0 / scenario.source.repetition_rate_hz

        if is_dual:
            ch_map = {
                0: scenario.effective_arm_a_channel,
                1: scenario.effective_arm_b_channel,
            }
            det_map = {
                0: scenario.effective_arm_a_detector,
                1: scenario.effective_arm_b_detector,
            }
        else:
            ch_map = {0: scenario.channel}
            det_map = {0: scenario.detector}

        target = PhotonicTarget(
            description=f"qiskit-qlink optical target ({scenario.mode})",
            num_qubits=num_qubits,
            dt=dt,
            photonic_channels=ch_map,
        )

        id_props = {
            (q,): InstructionProperties(
                duration=_channel_flight_time_s(ch),
                error=ch.depolarizing_prob,
            )
            for q, ch in ch_map.items()
        }
        target.add_instruction(IGate(), id_props)

        theta = Parameter("theta")
        phi = Parameter("phi")
        lam = Parameter("lam")
        unitary_props = {
            (q,): InstructionProperties(duration=1e-12, error=0.0)
            for q in range(num_qubits)
        }
        for gate in (
            XGate(),
            YGate(),
            ZGate(),
            HGate(),
            SGate(),
            SdgGate(),
            RXGate(theta),
            RYGate(theta),
            RZGate(theta),
            UGate(theta, phi, lam),
        ):
            target.add_instruction(gate, unitary_props)

        if num_qubits == 2:
            entangle_props = {
                (0, 1): InstructionProperties(duration=1e-12, error=0.0),
                (1, 0): InstructionProperties(duration=1e-12, error=0.0),
            }
            target.add_instruction(CXGate(), entangle_props)
            target.add_instruction(CZGate(), entangle_props)

        meas_props = {
            (q,): InstructionProperties(
                duration=det.gating_window_s,
                error=det.readout_flip_prob,
            )
            for q, det in det_map.items()
        }
        target.add_instruction(Measure(), meas_props)
        target.add_instruction(
            Delay(Parameter("t")),
            {(q,): None for q in range(num_qubits)},
        )
        return target

    def run(
        self,
        run_input: QuantumCircuit | Sequence[QuantumCircuit],
        **options: Any,
    ) -> PhotonicLinkJob:
        """Execute one or more circuits through the physical optical link model."""

        circuits = (
            [run_input]
            if isinstance(run_input, QuantumCircuit)
            else list(run_input)
        )
        shots = int(options.get("shots", self.options.shots))
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}")
        memory = bool(options.get("memory", self.options.memory))
        loss_mode = str(options.get("loss_mode") or self._loss_mode)
        if loss_mode not in _LOSS_MODES:
            raise ValueError(
                f"loss_mode must be one of {sorted(_LOSS_MODES)}, got {loss_mode!r}",
            )
        seed = options.get("seed_simulator", self.options.seed_simulator)
        if seed is None:
            seed = self._scenario.seed
        rng = np.random.default_rng(int(seed))

        exp_results: list[dict[str, Any]] = []
        for qc in circuits:
            if qc.num_qubits > self.num_qubits:
                raise ValueError(
                    f"Circuit requires {qc.num_qubits} qubits, but backend "
                    f"{self.name!r} supports {self.num_qubits}.",
                )
            samples, meta = _sample_photonic_circuit_outcomes(
                qc,
                scenario=self._scenario,
                shots=shots,
                loss_mode=loss_mode,
                rng=rng,
            )
            counts_hex: dict[str, int] = {}
            if samples.size > 0:
                vals, freqs = np.unique(samples, return_counts=True)
                for val, freq in zip(vals.tolist(), freqs.tolist(), strict=True):
                    counts_hex[hex(int(val))] = int(freq)

            data_payload: dict[str, Any] = {"counts": counts_hex}
            if memory:
                data_payload["memory"] = [hex(int(v)) for v in samples.tolist()]

            creg_sizes = [[reg.name, len(reg)] for reg in qc.cregs]
            clbit_labels = []
            for idx, bit in enumerate(qc.clbits):
                regs = qc.find_bit(bit).registers
                if regs:
                    clbit_labels.append([regs[0][0].name, regs[0][1]])
                else:
                    clbit_labels.append(["c", idx])
            exp_results.append(
                {
                    "shots": int(samples.size),
                    "success": True,
                    "data": data_payload,
                    "header": {
                        "name": qc.name,
                        "creg_sizes": creg_sizes,
                        "memory_slots": qc.num_clbits,
                        "clbit_labels": clbit_labels,
                        "n_qubits": qc.num_qubits,
                    },
                    "metadata": meta,
                },
            )

        job_id = str(uuid.uuid4())
        result = Result.from_dict(
            {
                "backend_name": self.name,
                "backend_version": self.backend_version,
                "qobj_id": job_id,
                "job_id": job_id,
                "success": True,
                "results": exp_results,
            },
        )
        return PhotonicLinkJob(self, job_id, result)


class PhotonicLinkSamplerV2(BaseSamplerV2):
    """Native Qiskit 2.x ``BaseSamplerV2`` primitive for physical optical links.

    Accepts standard Qiskit V2 PUBs ``(circuit, parameter_values, shots)`` and
    returns :class:`~qiskit.primitives.PrimitiveResult` containing
    :class:`~qiskit.primitives.SamplerPubResult` entries with
    :class:`~qiskit.primitives.BitArray` classical-register samples and optical
    channel loss/erasure diagnostics in ``pub_result.metadata``.
    """

    def __init__(
        self,
        scenario: LinkScenario | None = None,
        *,
        channel: ChannelSpec | None = None,
        detector: DetectorSpec | None = None,
        source: SourceSpec | None = None,
        default_shots: int = 1024,
        seed: int | None = None,
        loss_mode: str = "postselected",
    ) -> None:
        if loss_mode not in _LOSS_MODES:
            raise ValueError(
                f"loss_mode must be one of {sorted(_LOSS_MODES)}, got {loss_mode!r}",
            )
        if default_shots <= 0:
            raise ValueError(f"default_shots must be positive, got {default_shots}")
        if scenario is None:
            scenario = LinkScenario(
                source=source or SourceSpec(),
                channel=channel or ChannelSpec(),
                detector=detector or DetectorSpec(),
                seed=42 if seed is None else int(seed),
            )
        elif seed is not None:
            scenario = replace(scenario, seed=int(seed))
        self._scenario = scenario
        self._default_shots = int(default_shots)
        self._seed = self._scenario.seed if seed is None else int(seed)
        self._loss_mode = loss_mode

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        *,
        default_shots: int = 1024,
        seed: int | None = None,
        loss_mode: str = "postselected",
    ) -> PhotonicLinkSamplerV2:
        """Instantiate a ``BaseSamplerV2`` from a curated experimental preset."""

        scenario = load_preset(preset_name, seed=seed)
        return cls(
            scenario,
            default_shots=default_shots,
            seed=seed,
            loss_mode=loss_mode,
        )

    @property
    def scenario(self) -> LinkScenario:
        return self._scenario

    @property
    def default_shots(self) -> int:
        return self._default_shots

    def _run_pub(
        self,
        pub: SamplerPub,
        rng: np.random.Generator,
    ) -> SamplerPubResult:
        bound_array = pub.parameter_values.bind_all(pub.circuit)
        flat_circuits: list[QuantumCircuit] = np.ravel(bound_array).tolist()
        shape = pub.shape
        _, creg_positions = _circuit_measurement_map(pub.circuit)

        # Evaluate each bound circuit and pack BitArrays per classical register.
        per_reg_bitarrays: dict[str, list[BitArray]] = {
            name: [] for name, _ in creg_positions
        }
        pub_metas: list[dict[str, Any]] = []

        for qc in flat_circuits:
            samples, meta = _sample_photonic_circuit_outcomes(
                qc,
                scenario=self._scenario,
                shots=pub.shots,
                loss_mode=self._loss_mode,
                rng=rng,
            )
            pub_metas.append(meta)
            for reg_name, positions in creg_positions:
                n_bits = len(positions)
                if samples.size == 0:
                    empty = np.zeros((0, n_bits), dtype=np.bool_)
                    per_reg_bitarrays[reg_name].append(
                        BitArray.from_bool_array(empty, order="big"),
                    )
                else:
                    # BitArray order="big": column 0 is MSB (highest register index).
                    bool_mat = np.empty((samples.size, n_bits), dtype=np.bool_)
                    for bit_pos, clbit_idx in enumerate(positions):
                        col = n_bits - 1 - bit_pos
                        bool_mat[:, col] = ((samples >> clbit_idx) & 1).astype(np.bool_)
                    per_reg_bitarrays[reg_name].append(
                        BitArray.from_bool_array(bool_mat, order="big"),
                    )

        bin_fields: dict[str, BitArray] = {}
        for reg_name, ba_list in per_reg_bitarrays.items():
            if not shape:
                bin_fields[reg_name] = ba_list[0]
            else:
                # Stack along parameter axes when shot counts match across bindings.
                stacked = np.stack(
                    [ba.array for ba in ba_list],
                    axis=0,
                ).reshape((*shape, ba_list[0].num_shots, ba_list[0].array.shape[-1]))
                bin_fields[reg_name] = BitArray(stacked, ba_list[0].num_bits)

        data_bin = DataBin(**bin_fields, shape=shape)
        metadata: dict[str, Any] = {
            "shots": pub.shots,
            "circuit_metadata": dict(pub.circuit.metadata or {}),
            "photonic_link": (
                pub_metas[0] if len(pub_metas) == 1 else pub_metas
            ),
        }
        return SamplerPubResult(data=data_bin, metadata=metadata)

    def run(
        self,
        pubs: Iterable[SamplerPubLike],
        *,
        shots: int | None = None,
    ) -> PrimitiveJob[PrimitiveResult[SamplerPubResult]]:
        """Execute an iterable of Qiskit V2 PUBs over the physical optical link."""

        resolved_shots = self._default_shots if shots is None else int(shots)
        if resolved_shots <= 0:
            raise ValueError(f"shots must be positive, got {resolved_shots}")
        coerced = [SamplerPub.coerce(pub, resolved_shots) for pub in pubs]

        def _execute() -> PrimitiveResult[SamplerPubResult]:
            rng = np.random.default_rng(self._seed)
            results = [self._run_pub(pub, rng) for pub in coerced]
            return PrimitiveResult(
                results,
                metadata={
                    "version": 2,
                    "sampler": "PhotonicLinkSamplerV2",
                    "scenario_digest": self._scenario.digest(),
                    "loss_mode": self._loss_mode,
                    "qiskit_qlink_version": _package_version(),
                },
            )

        job = PrimitiveJob(_execute)
        job._submit()
        return job


class PhotonicLinkProvider:
    """Provider exposing curated experimental and custom optical link backends."""

    def __init__(self, *, loss_mode: str = "postselected") -> None:
        if loss_mode not in _LOSS_MODES:
            raise ValueError(
                f"loss_mode must be one of {sorted(_LOSS_MODES)}, got {loss_mode!r}",
            )
        self._loss_mode = loss_mode

    def backends(self, name: str | None = None) -> list[PhotonicLinkBackend]:
        """Return all curated experimental optical link ``BackendV2`` instances."""

        all_backends = [
            PhotonicLinkBackend.from_preset(
                preset,
                loss_mode=self._loss_mode,
                provider=self,
            )
            for preset in list_presets()
        ]
        if name is None:
            return all_backends
        key = name.strip().lower()
        return [
            b
            for b in all_backends
            if b.name.lower() == key or b.scenario.name.lower() == key
        ]

    def get_backend(self, name: str) -> PhotonicLinkBackend:
        """Retrieve a single optical link ``BackendV2`` by preset or backend name."""

        matches = self.backends(name=name)
        if not matches:
            available = [b.name for b in self.backends()]
            raise KeyError(
                f"Unknown photonic backend {name!r}; available: {available}",
            )
        return matches[0]

    def sampler(
        self,
        name: str,
        *,
        default_shots: int = 1024,
        seed: int | None = None,
    ) -> PhotonicLinkSamplerV2:
        """Return a :class:`PhotonicLinkSamplerV2` configured for ``name``."""

        backend = self.get_backend(name)
        return PhotonicLinkSamplerV2(
            backend.scenario,
            default_shots=default_shots,
            seed=seed,
            loss_mode=self._loss_mode,
        )
