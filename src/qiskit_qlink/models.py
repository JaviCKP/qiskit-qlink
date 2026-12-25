"""Immutable physical-layer specifications and result containers for qiskit-qlink."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from typing import Any

SOURCE_KINDS = frozenset(
    {"single_photon", "weak_coherent_laser", "spdc_entangled_pair"},
)
BELL_STATES = frozenset({"psi_minus", "phi_plus"})
CHANNEL_MEDIA = frozenset({"ideal", "fiber", "free_space", "satellite", "underwater"})
BEAM_PROFILES = frozenset({"gaussian_tem00", "friis_airy", "top_hat_legacy"})
DETECTOR_ARCHITECTURES = frozenset(
    {"single_threshold", "dual_active_pbs", "quad_passive_pbs"},
)
DOUBLE_CLICK_POLICIES = frozenset({"random_squash", "discard"})
LINK_MODES = frozenset({"polarized_pulse", "dual_arm_entanglement"})
EXECUTION_ENGINES = frozenset(
    {
        "grouped_qiskit",
        "ungrouped_qiskit",
        "statevector_qiskit",
        "count_space_qiskit",
    },
)
ASSESSMENT_STATUSES = frozenset(
    {
        "signal_certified",
        "sub_threshold_correlation",
        "insufficient_coincidences",
        "insufficient_detections",
    },
)


def _req_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _req_non_negative(name: str, value: Any) -> float:
    out = _req_finite(name, value)
    if out < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {out}")
    return out


def _req_positive(name: str, value: Any) -> float:
    out = _req_finite(name, value)
    if out <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {out}")
    return out


def _req_prob(name: str, value: Any) -> float:
    out = _req_finite(name, value)
    if not (0.0 <= out <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {out}")
    return out


def _req_choice(name: str, value: Any, allowed: frozenset[str]) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {value!r}")
    norm = value.strip().lower()
    if norm not in allowed:
        raise ValueError(
            f"{name} must be one of {sorted(allowed)}, got {value!r}",
        )
    return norm


def _req_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _req_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _split_compositional_prob(p_total: float, frac: float) -> float:
    """Split a depolarizing or phase-damping probability compositionally."""

    if frac <= 0.0 or p_total <= 0.0:
        return 0.0
    if frac >= 1.0:
        return p_total
    if p_total >= 1.0:
        return 1.0
    return 1.0 - (1.0 - p_total) ** frac


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_digest(payload: Any) -> str:
    """Return the canonical SHA-256 hex digest of a JSON-serializable object."""

    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """Photonic source specification for pulsed or entangled optical links."""

    kind: str = "single_photon"
    repetition_rate_hz: float = 1e6
    mean_photon_number: float | None = None
    bell_state: str = "psi_minus"
    emission_probability: float = 1.0
    wavelength_nm: float = 1550.0
    preparation_error_prob: float = 0.0

    def __post_init__(self) -> None:
        kind = _req_choice("kind", self.kind, SOURCE_KINDS)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(
            self,
            "repetition_rate_hz",
            _req_positive("repetition_rate_hz", self.repetition_rate_hz),
        )
        mu = self.mean_photon_number
        if mu is None and kind == "weak_coherent_laser":
            mu = 0.1
        if mu is not None:
            mu = _req_non_negative("mean_photon_number", mu)
        object.__setattr__(self, "mean_photon_number", mu)
        object.__setattr__(
            self,
            "bell_state",
            _req_choice("bell_state", self.bell_state, BELL_STATES),
        )
        object.__setattr__(
            self,
            "emission_probability",
            _req_prob("emission_probability", self.emission_probability),
        )
        object.__setattr__(
            self,
            "wavelength_nm",
            _req_positive("wavelength_nm", self.wavelength_nm),
        )
        object.__setattr__(
            self,
            "preparation_error_prob",
            _req_prob("preparation_error_prob", self.preparation_error_prob),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "repetition_rate_hz": self.repetition_rate_hz,
            "mean_photon_number": self.mean_photon_number,
            "bell_state": self.bell_state,
            "emission_probability": self.emission_probability,
            "wavelength_nm": self.wavelength_nm,
            "preparation_error_prob": self.preparation_error_prob,
        }

    def digest(self) -> str:
        return canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class ChannelSpec:
    """Physical optical propagation medium and quantum polarization-channel spec."""

    medium: str = "fiber"
    distance_km: float = 0.0
    attenuation_db_km: float = 0.2
    fixed_loss_db: float = 0.0
    wavelength_nm: float = 1550.0
    transmitter_aperture_m: float = 0.15
    receiver_aperture_m: float = 1.0
    beam_divergence_rad: float = 0.0
    beam_profile: str = "gaussian_tem00"
    atmospheric_extinction_db_km: float = 0.0
    atmospheric_scale_height_km: float = 8.0
    zenith_angle_deg: float = 0.0
    scintillation_sigma: float = 0.0
    pointing_jitter_rad: float = 0.0
    water_attenuation_m_inv: float = 0.0
    pmd_ps_sqrt_km: float = 0.0
    pdl_db: float = 0.0
    pdl_axis_basis: str = "Z"
    pdl_axis_bit: int = 0
    depolarizing_prob: float = 0.0
    phase_damping_prob: float = 0.0
    polarization_rotation_y_rad: float = 0.0
    polarization_rotation_z_rad: float = 0.0
    optical_misalignment_error: float = 0.0
    background_rate_hz: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "medium",
            _req_choice("medium", self.medium, CHANNEL_MEDIA),
        )
        object.__setattr__(
            self,
            "distance_km",
            _req_non_negative("distance_km", self.distance_km),
        )
        object.__setattr__(
            self,
            "attenuation_db_km",
            _req_non_negative("attenuation_db_km", self.attenuation_db_km),
        )
        object.__setattr__(
            self,
            "fixed_loss_db",
            _req_non_negative("fixed_loss_db", self.fixed_loss_db),
        )
        object.__setattr__(
            self,
            "wavelength_nm",
            _req_positive("wavelength_nm", self.wavelength_nm),
        )
        object.__setattr__(
            self,
            "transmitter_aperture_m",
            _req_positive("transmitter_aperture_m", self.transmitter_aperture_m),
        )
        object.__setattr__(
            self,
            "receiver_aperture_m",
            _req_positive("receiver_aperture_m", self.receiver_aperture_m),
        )
        object.__setattr__(
            self,
            "beam_divergence_rad",
            _req_non_negative("beam_divergence_rad", self.beam_divergence_rad),
        )
        object.__setattr__(
            self,
            "beam_profile",
            _req_choice("beam_profile", self.beam_profile, BEAM_PROFILES),
        )
        object.__setattr__(
            self,
            "atmospheric_extinction_db_km",
            _req_non_negative(
                "atmospheric_extinction_db_km",
                self.atmospheric_extinction_db_km,
            ),
        )
        object.__setattr__(
            self,
            "atmospheric_scale_height_km",
            _req_positive(
                "atmospheric_scale_height_km",
                self.atmospheric_scale_height_km,
            ),
        )
        zenith = _req_finite("zenith_angle_deg", self.zenith_angle_deg)
        if not (0.0 <= zenith <= 89.0):
            raise ValueError(f"zenith_angle_deg must be in [0.0, 89.0], got {zenith}")
        object.__setattr__(self, "zenith_angle_deg", zenith)
        object.__setattr__(
            self,
            "scintillation_sigma",
            _req_non_negative("scintillation_sigma", self.scintillation_sigma),
        )
        object.__setattr__(
            self,
            "pointing_jitter_rad",
            _req_non_negative("pointing_jitter_rad", self.pointing_jitter_rad),
        )
        object.__setattr__(
            self,
            "water_attenuation_m_inv",
            _req_non_negative(
                "water_attenuation_m_inv",
                self.water_attenuation_m_inv,
            ),
        )
        object.__setattr__(
            self,
            "pmd_ps_sqrt_km",
            _req_non_negative("pmd_ps_sqrt_km", self.pmd_ps_sqrt_km),
        )
        object.__setattr__(
            self,
            "pdl_db",
            _req_non_negative("pdl_db", self.pdl_db),
        )
        basis = str(self.pdl_axis_basis).strip().upper()
        if basis not in {"Z", "X"}:
            raise ValueError(f"pdl_axis_basis must be 'Z' or 'X', got {basis!r}")
        object.__setattr__(self, "pdl_axis_basis", basis)
        if (
            isinstance(self.pdl_axis_bit, bool)
            or not isinstance(self.pdl_axis_bit, int)
            or self.pdl_axis_bit not in {0, 1}
        ):
            raise ValueError(
                f"pdl_axis_bit must be 0 or 1, got {self.pdl_axis_bit!r}",
            )
        object.__setattr__(
            self,
            "depolarizing_prob",
            _req_prob("depolarizing_prob", self.depolarizing_prob),
        )
        object.__setattr__(
            self,
            "phase_damping_prob",
            _req_prob("phase_damping_prob", self.phase_damping_prob),
        )
        object.__setattr__(
            self,
            "polarization_rotation_y_rad",
            _req_finite(
                "polarization_rotation_y_rad",
                self.polarization_rotation_y_rad,
            ),
        )
        object.__setattr__(
            self,
            "polarization_rotation_z_rad",
            _req_finite(
                "polarization_rotation_z_rad",
                self.polarization_rotation_z_rad,
            ),
        )
        e_det = _req_finite(
            "optical_misalignment_error",
            self.optical_misalignment_error,
        )
        if not (0.0 <= e_det <= 0.5):
            raise ValueError(
                f"optical_misalignment_error must be in [0.0, 0.5], got {e_det}",
            )
        object.__setattr__(self, "optical_misalignment_error", e_det)
        object.__setattr__(
            self,
            "background_rate_hz",
            _req_non_negative("background_rate_hz", self.background_rate_hz),
        )

    @property
    def misalignment_angle_rad(self) -> float:
        """Return unitary Ry angle corresponding to optical misalignment error."""

        if self.optical_misalignment_error == 0.0:
            return 0.0
        return 2.0 * math.asin(math.sqrt(self.optical_misalignment_error))

    def split(self, fraction: float) -> tuple[ChannelSpec, ChannelSpec]:
        """Compositionally split this channel into ``(fraction, 1 - fraction)``."""

        frac_a = _req_prob("fraction", fraction)
        frac_b = 1.0 - frac_a
        total_theta = self.misalignment_angle_rad

        def _segment(frac: float) -> ChannelSpec:
            seg_theta = total_theta * frac
            seg_misalign = math.sin(0.5 * seg_theta) ** 2 if seg_theta > 0.0 else 0.0
            return replace(
                self,
                distance_km=self.distance_km * frac,
                fixed_loss_db=self.fixed_loss_db * frac,
                scintillation_sigma=self.scintillation_sigma * math.sqrt(frac),
                pdl_db=self.pdl_db * frac,
                depolarizing_prob=_split_compositional_prob(
                    self.depolarizing_prob,
                    frac,
                ),
                phase_damping_prob=_split_compositional_prob(
                    self.phase_damping_prob,
                    frac,
                ),
                polarization_rotation_y_rad=self.polarization_rotation_y_rad * frac,
                polarization_rotation_z_rad=self.polarization_rotation_z_rad * frac,
                optical_misalignment_error=min(0.5, max(0.0, seg_misalign)),
                background_rate_hz=self.background_rate_hz * frac,
            )

        return _segment(frac_a), _segment(frac_b)

    def to_dict(self) -> dict[str, Any]:
        return {
            "medium": self.medium,
            "distance_km": self.distance_km,
            "attenuation_db_km": self.attenuation_db_km,
            "fixed_loss_db": self.fixed_loss_db,
            "wavelength_nm": self.wavelength_nm,
            "transmitter_aperture_m": self.transmitter_aperture_m,
            "receiver_aperture_m": self.receiver_aperture_m,
            "beam_divergence_rad": self.beam_divergence_rad,
            "beam_profile": self.beam_profile,
            "atmospheric_extinction_db_km": self.atmospheric_extinction_db_km,
            "atmospheric_scale_height_km": self.atmospheric_scale_height_km,
            "zenith_angle_deg": self.zenith_angle_deg,
            "scintillation_sigma": self.scintillation_sigma,
            "pointing_jitter_rad": self.pointing_jitter_rad,
            "water_attenuation_m_inv": self.water_attenuation_m_inv,
            "pmd_ps_sqrt_km": self.pmd_ps_sqrt_km,
            "pdl_db": self.pdl_db,
            "pdl_axis_basis": self.pdl_axis_basis,
            "pdl_axis_bit": self.pdl_axis_bit,
            "depolarizing_prob": self.depolarizing_prob,
            "phase_damping_prob": self.phase_damping_prob,
            "polarization_rotation_y_rad": self.polarization_rotation_y_rad,
            "polarization_rotation_z_rad": self.polarization_rotation_z_rad,
            "optical_misalignment_error": self.optical_misalignment_error,
            "background_rate_hz": self.background_rate_hz,
        }

    def digest(self) -> str:
        return canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class DetectorSpec:
    """Single-photon receiver architecture and temporal-response specification."""

    architecture: str = "dual_active_pbs"
    efficiency: float = 0.8
    receiver_insertion_loss_db: float = 0.0
    dark_count_rate_hz: float = 0.0
    gating_window_s: float = 1e-9
    dead_time_s: float = 0.0
    afterpulse_prob: float = 0.0
    afterpulse_decay_s: float | None = None
    double_click_policy: str = "random_squash"
    readout_flip_prob: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "architecture",
            _req_choice("architecture", self.architecture, DETECTOR_ARCHITECTURES),
        )
        object.__setattr__(
            self,
            "efficiency",
            _req_prob("efficiency", self.efficiency),
        )
        object.__setattr__(
            self,
            "receiver_insertion_loss_db",
            _req_non_negative(
                "receiver_insertion_loss_db",
                self.receiver_insertion_loss_db,
            ),
        )
        object.__setattr__(
            self,
            "dark_count_rate_hz",
            _req_non_negative("dark_count_rate_hz", self.dark_count_rate_hz),
        )
        object.__setattr__(
            self,
            "gating_window_s",
            _req_positive("gating_window_s", self.gating_window_s),
        )
        object.__setattr__(
            self,
            "dead_time_s",
            _req_non_negative("dead_time_s", self.dead_time_s),
        )
        object.__setattr__(
            self,
            "afterpulse_prob",
            _req_prob("afterpulse_prob", self.afterpulse_prob),
        )
        if self.afterpulse_decay_s is not None:
            object.__setattr__(
                self,
                "afterpulse_decay_s",
                _req_positive("afterpulse_decay_s", self.afterpulse_decay_s),
            )
        object.__setattr__(
            self,
            "double_click_policy",
            _req_choice(
                "double_click_policy",
                self.double_click_policy,
                DOUBLE_CLICK_POLICIES,
            ),
        )
        object.__setattr__(
            self,
            "readout_flip_prob",
            _req_prob("readout_flip_prob", self.readout_flip_prob),
        )

    @property
    def insertion_transmittance(self) -> float:
        return 10.0 ** (-self.receiver_insertion_loss_db / 10.0)

    @property
    def effective_efficiency(self) -> float:
        return min(1.0, max(0.0, self.efficiency * self.insertion_transmittance))

    @property
    def detector_count(self) -> int:
        if self.architecture == "quad_passive_pbs":
            return 4
        if self.architecture == "dual_active_pbs":
            return 2
        return 1

    def dark_probability_per_gate(self, background_rate_hz: float = 0.0) -> float:
        """Return total arm dark+background click probability in one gate."""

        bg = _req_non_negative("background_rate_hz", background_rate_hz)
        total_rate = self.dark_count_rate_hz + bg * self.insertion_transmittance
        if total_rate <= 0.0:
            return 0.0
        return -math.expm1(-total_rate * self.gating_window_s)

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "efficiency": self.efficiency,
            "receiver_insertion_loss_db": self.receiver_insertion_loss_db,
            "dark_count_rate_hz": self.dark_count_rate_hz,
            "gating_window_s": self.gating_window_s,
            "dead_time_s": self.dead_time_s,
            "afterpulse_prob": self.afterpulse_prob,
            "afterpulse_decay_s": self.afterpulse_decay_s,
            "double_click_policy": self.double_click_policy,
            "readout_flip_prob": self.readout_flip_prob,
        }

    def digest(self) -> str:
        return canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class TimingSpec:
    """Timing synchronization and coincidence window specification."""

    jitter_std_s: float = 0.0
    clock_drift_ppm: float = 0.0
    coincidence_window_s: float = 1e-9

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "jitter_std_s",
            _req_non_negative("jitter_std_s", self.jitter_std_s),
        )
        object.__setattr__(
            self,
            "clock_drift_ppm",
            _req_finite("clock_drift_ppm", self.clock_drift_ppm),
        )
        object.__setattr__(
            self,
            "coincidence_window_s",
            _req_positive("coincidence_window_s", self.coincidence_window_s),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "jitter_std_s": self.jitter_std_s,
            "clock_drift_ppm": self.clock_drift_ppm,
            "coincidence_window_s": self.coincidence_window_s,
        }

    def digest(self) -> str:
        return canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class LinkScenario:
    """Immutable end-to-end physical quantum link scenario specification."""

    mode: str = "polarized_pulse"
    source: SourceSpec = field(default_factory=SourceSpec)
    channel: ChannelSpec = field(default_factory=ChannelSpec)
    detector: DetectorSpec = field(default_factory=DetectorSpec)
    split_fraction: float | None = None
    arm_a_channel: ChannelSpec | None = None
    arm_b_channel: ChannelSpec | None = None
    arm_a_detector: DetectorSpec | None = None
    arm_b_detector: DetectorSpec | None = None
    alice_angles_rad: tuple[float, ...] = (0.0, math.pi / 2.0)
    bob_angles_rad: tuple[float, ...] = (math.pi / 4.0, 3.0 * math.pi / 4.0)
    timing: TimingSpec = field(default_factory=TimingSpec)
    pulses: int = 10_000
    seed: int = 42
    execution_engine: str = "grouped_qiskit"
    use_aer_noise: bool = True
    prepared_bases: tuple[str, ...] = ("Z", "X")
    name: str = ""

    def __post_init__(self) -> None:
        mode = _req_choice("mode", self.mode, LINK_MODES)
        object.__setattr__(self, "mode", mode)
        if self.split_fraction is not None:
            object.__setattr__(
                self,
                "split_fraction",
                _req_prob("split_fraction", self.split_fraction),
            )
        object.__setattr__(
            self,
            "pulses",
            _req_positive_int("pulses", self.pulses),
        )
        object.__setattr__(
            self,
            "seed",
            _req_non_negative_int("seed", self.seed),
        )
        object.__setattr__(
            self,
            "execution_engine",
            _req_choice(
                "execution_engine",
                self.execution_engine,
                EXECUTION_ENGINES,
            ),
        )
        if not isinstance(self.use_aer_noise, bool):
            raise ValueError("use_aer_noise must be a boolean")

        a_angles = tuple(
            _req_finite(f"alice_angles_rad[{i}]", angle)
            for i, angle in enumerate(self.alice_angles_rad)
        )
        b_angles = tuple(
            _req_finite(f"bob_angles_rad[{i}]", angle)
            for i, angle in enumerate(self.bob_angles_rad)
        )
        if len(a_angles) < 2 or len(b_angles) < 2:
            raise ValueError(
                "alice_angles_rad and bob_angles_rad must each have at least 2 angles",
            )
        object.__setattr__(self, "alice_angles_rad", a_angles)
        object.__setattr__(self, "bob_angles_rad", b_angles)

        bases = tuple(str(b).strip().upper() for b in self.prepared_bases)
        if not bases or any(b not in {"Z", "X"} for b in bases):
            raise ValueError("prepared_bases must contain non-empty 'Z' and/or 'X'")
        object.__setattr__(self, "prepared_bases", bases)

    @property
    def effective_arm_a_channel(self) -> ChannelSpec:
        return self.arm_a_channel if self.arm_a_channel is not None else self.channel

    @property
    def effective_arm_b_channel(self) -> ChannelSpec:
        return self.arm_b_channel if self.arm_b_channel is not None else self.channel

    @property
    def effective_arm_a_detector(self) -> DetectorSpec:
        return self.arm_a_detector if self.arm_a_detector is not None else self.detector

    @property
    def effective_arm_b_detector(self) -> DetectorSpec:
        return self.arm_b_detector if self.arm_b_detector is not None else self.detector

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "source": self.source.to_dict(),
            "channel": self.channel.to_dict(),
            "detector": self.detector.to_dict(),
            "split_fraction": self.split_fraction,
            "arm_a_channel": (
                self.arm_a_channel.to_dict()
                if self.arm_a_channel is not None
                else None
            ),
            "arm_b_channel": (
                self.arm_b_channel.to_dict()
                if self.arm_b_channel is not None
                else None
            ),
            "arm_a_detector": (
                self.arm_a_detector.to_dict()
                if self.arm_a_detector is not None
                else None
            ),
            "arm_b_detector": (
                self.arm_b_detector.to_dict()
                if self.arm_b_detector is not None
                else None
            ),
            "alice_angles_rad": list(self.alice_angles_rad),
            "bob_angles_rad": list(self.bob_angles_rad),
            "timing": self.timing.to_dict(),
            "pulses": self.pulses,
            "seed": self.seed,
            "execution_engine": self.execution_engine,
            "use_aer_noise": self.use_aer_noise,
            "prepared_bases": list(self.prepared_bases),
        }

    def digest(self) -> str:
        return canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class LinkAssessment:
    """Epistemic status and statistical certification summary for a link run."""

    status: str
    bell_violation_certified: bool | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "status",
            _req_choice("status", self.status, ASSESSMENT_STATUSES),
        )
        if self.bell_violation_certified is not None and not isinstance(
            self.bell_violation_certified,
            bool,
        ):
            raise ValueError("bell_violation_certified must be bool or None")
        object.__setattr__(self, "notes", tuple(str(n) for n in self.notes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "bell_violation_certified": self.bell_violation_certified,
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class LinkResult:
    """Physical-layer optical quantum link simulation result."""

    mode: str
    scenario_digest: str
    execution_engine: str
    pulses_emitted: int
    channel_loss_db: float
    arm_a_loss_db: float | None
    arm_b_loss_db: float | None
    total_two_arm_loss_db: float | None
    detected_count: int
    detected_rate_hz: float
    coincidence_count: int
    true_coincidence_count: int
    accidental_coincidence_count: int
    coincidence_rate_hz: float
    car: float | None
    visibility: float | None
    state_fidelity: float | None
    optical_error_rate: float | None
    chsh_s: float | None
    chsh_se: float | None
    chsh_ci_95: tuple[float | None, float | None]
    chsh_z_score: float | None
    chsh_p_value_local_realism: float | None
    bell_violation_certified: bool | None
    double_click_count: int
    double_click_rate: float
    dead_time_suppressed_count: int
    dead_time_suppressed_fraction: float
    afterpulse_count: int
    afterpulse_fraction: float
    qiskit_circuits_executed: int
    qiskit_unique_circuits: int
    assessment: LinkAssessment
    setting_correlations: tuple[dict[str, Any], ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "scenario_digest": self.scenario_digest,
            "execution_engine": self.execution_engine,
            "pulses_emitted": self.pulses_emitted,
            "channel_loss_db": self.channel_loss_db,
            "arm_a_loss_db": self.arm_a_loss_db,
            "arm_b_loss_db": self.arm_b_loss_db,
            "total_two_arm_loss_db": self.total_two_arm_loss_db,
            "detected_count": self.detected_count,
            "detected_rate_hz": self.detected_rate_hz,
            "coincidence_count": self.coincidence_count,
            "true_coincidence_count": self.true_coincidence_count,
            "accidental_coincidence_count": self.accidental_coincidence_count,
            "coincidence_rate_hz": self.coincidence_rate_hz,
            "car": self.car,
            "visibility": self.visibility,
            "state_fidelity": self.state_fidelity,
            "optical_error_rate": self.optical_error_rate,
            "chsh_s": self.chsh_s,
            "chsh_se": self.chsh_se,
            "chsh_ci_95": [self.chsh_ci_95[0], self.chsh_ci_95[1]],
            "chsh_z_score": self.chsh_z_score,
            "chsh_p_value_local_realism": self.chsh_p_value_local_realism,
            "bell_violation_certified": self.bell_violation_certified,
            "double_click_count": self.double_click_count,
            "double_click_rate": self.double_click_rate,
            "dead_time_suppressed_count": self.dead_time_suppressed_count,
            "dead_time_suppressed_fraction": self.dead_time_suppressed_fraction,
            "afterpulse_count": self.afterpulse_count,
            "afterpulse_fraction": self.afterpulse_fraction,
            "qiskit_circuits_executed": self.qiskit_circuits_executed,
            "qiskit_unique_circuits": self.qiskit_unique_circuits,
            "assessment": self.assessment.to_dict(),
            "setting_correlations": [dict(r) for r in self.setting_correlations],
            "diagnostics": dict(self.diagnostics),
        }
