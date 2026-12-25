"""Single-photon threshold detectors and PBS squashing receivers for qiskit-qlink.

Models non-paralyzable dead time, exponential afterpulsing, dark and background
counts, and Beaudry-Moroder-Lutkenhaus (2008) multi-detector squashing benches:
- ``dual_active``: active basis selector + polarizing beam splitter feeding two
  independent detectors ``D0`` and ``D1``.
- ``quad_passive``: passive 50:50 beam splitter routing each incoming photon
  randomly to a Z-basis PBS ``(DZ0, DZ1)`` or an X-basis PBS ``(DX0, DX1)``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from ._validation import (
    require_bool,
    require_choice,
    require_finite_number,
    require_non_empty_str,
    require_non_negative_int,
    require_non_negative_number,
    require_optional_probability,
    require_positive_number,
    require_probability,
)

DOUBLE_CLICK_POLICIES = frozenset({"discard", "random", "error"})
SQUASHING_ARCHITECTURES = frozenset({"dual_active", "quad_passive"})
TIME_COMPARISON_TOLERANCE_S = 1e-15

_ORIGIN_PRIORITY = ("signal", "background", "dark", "afterpulse")
_ORIGIN_RANK = {"signal": 0, "background": 1, "dark": 2, "afterpulse": 3, "none": 4}
_CLICKED_D0: tuple[str, ...] = ("D0",)
_CLICKED_D1: tuple[str, ...] = ("D1",)
_CLICKED_D0_D1: tuple[str, ...] = ("D0", "D1")
_CLICKED_DZ0: tuple[str, ...] = ("DZ0",)
_CLICKED_DZ1: tuple[str, ...] = ("DZ1",)
_CLICKED_DX0: tuple[str, ...] = ("DX0",)
_CLICKED_DX1: tuple[str, ...] = ("DX1",)


def _validate_optional_bit(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value not in {0, 1}:
        raise ValueError(f"{name} must be 0, 1, or None")
    return value


def _sample_binomial(n: int, probability: float, rng: random.Random) -> int:
    if n <= 0 or probability <= 0.0:
        return 0
    if probability >= 1.0:
        return n
    if n == 1:
        return 1 if rng.random() < probability else 0
    rand = rng.random
    count = 0
    for _ in range(n):
        if rand() < probability:
            count += 1
    return count


def _merge_origins(origins: list[str]) -> str:
    for candidate in _ORIGIN_PRIORITY:
        if candidate in origins:
            return candidate
    return "none"


def _merge_two_origins(first: str, second: str) -> str:
    return first if _ORIGIN_RANK[first] <= _ORIGIN_RANK[second] else second


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Single-gate optical receiver measurement outcome."""

    detected: bool
    bob_bit: int | None
    detection_origin: str
    detection_pattern: str | None = None
    blocked_by_dead_time: bool = False
    afterpulse: bool = False
    detector_fired: bool = False
    double_click: bool = False
    clicked_detectors: tuple[str, ...] = ()
    measured_basis: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "detected", require_bool("detected", self.detected))
        object.__setattr__(
            self,
            "bob_bit",
            _validate_optional_bit("bob_bit", self.bob_bit),
        )
        object.__setattr__(
            self,
            "blocked_by_dead_time",
            require_bool("blocked_by_dead_time", self.blocked_by_dead_time),
        )
        object.__setattr__(
            self,
            "afterpulse",
            require_bool("afterpulse", self.afterpulse),
        )
        object.__setattr__(
            self,
            "detector_fired",
            require_bool("detector_fired", self.detector_fired),
        )
        object.__setattr__(
            self,
            "double_click",
            require_bool("double_click", self.double_click),
        )
        if not isinstance(self.clicked_detectors, tuple):
            object.__setattr__(
                self,
                "clicked_detectors",
                tuple(self.clicked_detectors),
            )
        if self.measured_basis is not None:
            basis = str(self.measured_basis).strip().upper()
            if basis not in {"Z", "X"}:
                raise ValueError("measured_basis must be 'Z', 'X', or None")
            object.__setattr__(self, "measured_basis", basis)

    @property
    def outcome_bit(self) -> int | None:
        """Alias for ``bob_bit`` representing the resolved detector outcome."""

        return self.bob_bit

    @classmethod
    def _unchecked(
        cls,
        *,
        detected: bool,
        bob_bit: int | None,
        detection_origin: str,
        detection_pattern: str | None = None,
        blocked_by_dead_time: bool = False,
        afterpulse: bool = False,
        detector_fired: bool = False,
        double_click: bool = False,
        clicked_detectors: tuple[str, ...] = (),
        measured_basis: str | None = None,
    ) -> DetectionResult:
        obj = object.__new__(cls)
        set_attr = object.__setattr__
        set_attr(obj, "detected", detected)
        set_attr(obj, "bob_bit", bob_bit)
        set_attr(obj, "detection_origin", detection_origin)
        set_attr(obj, "detection_pattern", detection_pattern)
        set_attr(obj, "blocked_by_dead_time", blocked_by_dead_time)
        set_attr(obj, "afterpulse", afterpulse)
        set_attr(obj, "detector_fired", detector_fired)
        set_attr(obj, "double_click", double_click)
        set_attr(obj, "clicked_detectors", clicked_detectors)
        set_attr(obj, "measured_basis", measured_basis)
        return obj


_NO_CLICK_RESULT = DetectionResult(
    detected=False,
    bob_bit=None,
    detection_origin="none",
    detection_pattern="no_click",
)
_DEAD_TIME_RESULT = DetectionResult(
    detected=False,
    bob_bit=None,
    detection_origin="none",
    detection_pattern="dead_time",
    blocked_by_dead_time=True,
)
_DOUBLE_CLICK_DISCARD_RESULT = DetectionResult(
    detected=False,
    bob_bit=None,
    detection_origin="none",
    detection_pattern="double_click_discard",
    detector_fired=True,
    double_click=True,
)
_CHANNEL_NO_CLICK: tuple[bool, str, bool, bool] = (False, "none", False, False)
_CHANNEL_DEAD_TIME: tuple[bool, str, bool, bool] = (False, "none", True, False)

_NO_CLICK_SQUASH_RESULT = _NO_CLICK_RESULT
_NO_CLICK_SQUASH_BY_BASIS: dict[str | None, DetectionResult] = {
    None: _NO_CLICK_RESULT,
    "Z": DetectionResult._unchecked(
        detected=False,
        bob_bit=None,
        detection_origin="none",
        detection_pattern="no_click",
        measured_basis="Z",
    ),
    "X": DetectionResult._unchecked(
        detected=False,
        bob_bit=None,
        detection_origin="none",
        detection_pattern="no_click",
        measured_basis="X",
    ),
}
_DEAD_TIME_SQUASH_BY_BASIS: dict[str | None, DetectionResult] = {
    None: _DEAD_TIME_RESULT,
    "Z": DetectionResult._unchecked(
        detected=False,
        bob_bit=None,
        detection_origin="none",
        detection_pattern="dead_time",
        blocked_by_dead_time=True,
        measured_basis="Z",
    ),
    "X": DetectionResult._unchecked(
        detected=False,
        bob_bit=None,
        detection_origin="none",
        detection_pattern="dead_time",
        blocked_by_dead_time=True,
        measured_basis="X",
    ),
}


@dataclass(slots=True)
class ThresholdDetector:
    """Single-photon threshold detector with dead time and afterpulsing.

    ``dark_count_rate_hz`` and ``gate_width_s`` determine the per-gate dark
    probability ``p_dark = 1 - exp(-dark_count_rate_hz * gate_width_s)``.
    """

    efficiency: float = 1.0
    dark_count_rate_hz: float = 0.0
    gate_width_s: float = 1e-9
    double_click_policy: str = "discard"
    dead_time_s: float = 0.0
    afterpulse_probability: float = 0.0
    afterpulse_tau_s: float | None = None
    _available_at_s: float = field(default=-math.inf, init=False, repr=False)
    _last_detection_time_s: float | None = field(default=None, init=False, repr=False)
    _dark_prob: float = field(default=0.0, init=False, repr=False, compare=False)
    _one_minus_eff: float = field(default=0.0, init=False, repr=False, compare=False)
    _cached_dark_rate: float = field(
        default=0.0,
        init=False,
        repr=False,
        compare=False,
    )
    _cached_gate_width: float = field(
        default=0.0,
        init=False,
        repr=False,
        compare=False,
    )
    _cached_eff: float = field(default=0.0, init=False, repr=False, compare=False)
    _cached_bg_rate: float = field(default=0.0, init=False, repr=False, compare=False)
    _cached_bg_gate_width: float = field(
        default=0.0,
        init=False,
        repr=False,
        compare=False,
    )
    _cached_bg_prob: float = field(default=0.0, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.efficiency = require_probability("efficiency", self.efficiency)
        self.dark_count_rate_hz = require_non_negative_number(
            "dark_count_rate_hz",
            self.dark_count_rate_hz,
        )
        self.gate_width_s = require_positive_number("gate_width_s", self.gate_width_s)
        self.double_click_policy = require_choice(
            "double_click_policy",
            self.double_click_policy,
            DOUBLE_CLICK_POLICIES,
        )
        self.dead_time_s = require_non_negative_number(
            "dead_time_s",
            self.dead_time_s,
        )
        self.afterpulse_probability = require_probability(
            "afterpulse_probability",
            self.afterpulse_probability,
        )
        if self.afterpulse_tau_s is not None:
            self.afterpulse_tau_s = require_finite_number(
                "afterpulse_tau_s",
                self.afterpulse_tau_s,
            )
            if self.afterpulse_tau_s <= 0.0:
                raise ValueError("afterpulse_tau_s must be positive or None")
        self._cached_dark_rate = self.dark_count_rate_hz
        self._cached_gate_width = self.gate_width_s
        self._dark_prob = 1.0 - math.exp(
            -self.dark_count_rate_hz * self.gate_width_s,
        )
        self._cached_eff = self.efficiency
        self._one_minus_eff = 1.0 - self.efficiency
        self._cached_bg_rate = 0.0
        self._cached_bg_gate_width = self.gate_width_s
        self._cached_bg_prob = 0.0

    @property
    def dark_count_probability(self) -> float:
        if (
            self.dark_count_rate_hz == self._cached_dark_rate
            and self.gate_width_s == self._cached_gate_width
        ):
            return self._dark_prob
        self._cached_dark_rate = self.dark_count_rate_hz
        self._cached_gate_width = self.gate_width_s
        self._dark_prob = 1.0 - math.exp(
            -self.dark_count_rate_hz * self.gate_width_s,
        )
        return self._dark_prob

    def _background_prob_fast(self, background_count_rate_hz: float) -> float:
        if background_count_rate_hz == 0.0:
            return 0.0
        if (
            background_count_rate_hz == self._cached_bg_rate
            and self.gate_width_s == self._cached_bg_gate_width
        ):
            return self._cached_bg_prob
        prob = 1.0 - math.exp(-background_count_rate_hz * self.gate_width_s)
        self._cached_bg_rate = background_count_rate_hz
        self._cached_bg_gate_width = self.gate_width_s
        self._cached_bg_prob = prob
        return prob

    def background_count_probability(self, background_count_rate_hz: float) -> float:
        background_count_rate_hz = require_non_negative_number(
            "background_count_rate_hz",
            background_count_rate_hz,
        )
        return self._background_prob_fast(background_count_rate_hz)

    def _sync_cached_params(self) -> None:
        if (
            self.dark_count_rate_hz != self._cached_dark_rate
            or self.gate_width_s != self._cached_gate_width
        ):
            self._cached_dark_rate = self.dark_count_rate_hz
            self._cached_gate_width = self.gate_width_s
            self._dark_prob = 1.0 - math.exp(
                -self.dark_count_rate_hz * self.gate_width_s,
            )
        if self.efficiency != self._cached_eff:
            self._cached_eff = self.efficiency
            self._one_minus_eff = 1.0 - self.efficiency

    def detect_fast(
        self,
        *,
        signal_present: bool,
        signal_photon_number: int | None = None,
        measured_bit: int | None = None,
        rng: random.Random,
        time_s: float | None = None,
        background_count_rate_hz: float = 0.0,
    ) -> DetectionResult:
        """Fast unchecked single-detector gate evaluation."""

        detection_time_s = 0.0 if time_s is None else time_s
        if (
            self.dead_time_s > 0.0
            and detection_time_s < self._available_at_s - TIME_COMPARISON_TOLERANCE_S
        ):
            return _DEAD_TIME_RESULT

        if signal_photon_number is None:
            photons = 1 if signal_present else 0
        else:
            photons = signal_photon_number

        if photons == 0:
            signal_click_probability = 0.0
        elif photons == 1:
            signal_click_probability = self.efficiency
        else:
            signal_click_probability = 1.0 - self._one_minus_eff**photons

        signal_sample = rng.random()
        signal_click = signal_present and signal_sample < signal_click_probability
        dark_probability = self._dark_prob
        dark_click = dark_probability > 0.0 and rng.random() < dark_probability
        if background_count_rate_hz > 0.0:
            background_click = rng.random() < self._background_prob_fast(
                background_count_rate_hz,
            )
        else:
            background_click = False

        afterpulse_click = False
        if (
            not signal_click
            and not dark_click
            and not background_click
            and self._last_detection_time_s is not None
            and self.afterpulse_probability > 0.0
        ):
            afterpulse_probability = self._afterpulse_probability(detection_time_s)
            if afterpulse_probability > 0.0 and rng.random() < afterpulse_probability:
                afterpulse_click = True

        if not (signal_click or dark_click or background_click or afterpulse_click):
            return _NO_CLICK_RESULT

        if signal_click and (dark_click or background_click):
            result = self._resolve_double_click(measured_bit, rng)
            self._last_detection_time_s = detection_time_s
            self._available_at_s = detection_time_s + self.dead_time_s
            return result

        self._last_detection_time_s = detection_time_s
        self._available_at_s = detection_time_s + self.dead_time_s
        if signal_click:
            return DetectionResult._unchecked(
                detected=True,
                bob_bit=measured_bit,
                detection_origin="signal",
                detection_pattern="signal",
            )
        if background_click:
            return DetectionResult._unchecked(
                detected=True,
                bob_bit=rng.randrange(2),
                detection_origin="background",
                detection_pattern="background",
            )
        if dark_click:
            return DetectionResult._unchecked(
                detected=True,
                bob_bit=rng.randrange(2),
                detection_origin="dark",
                detection_pattern="dark",
            )
        return DetectionResult._unchecked(
            detected=True,
            bob_bit=rng.randrange(2),
            detection_origin="afterpulse",
            detection_pattern="afterpulse",
            afterpulse=True,
        )

    def detect(
        self,
        *,
        signal_present: bool,
        signal_photon_number: int | None = None,
        measured_bit: int | None,
        rng: random.Random,
        time_s: float | None = None,
        background_count_rate_hz: float = 0.0,
    ) -> DetectionResult:
        """Resolve one detection gate using the shared simulation RNG."""

        measured_bit = _validate_optional_bit("measured_bit", measured_bit)
        background_count_rate_hz = require_non_negative_number(
            "background_count_rate_hz",
            background_count_rate_hz,
        )
        if signal_photon_number is None:
            signal_photon_number = 1 if signal_present else 0
        signal_photon_number = require_non_negative_int(
            "signal_photon_number",
            signal_photon_number,
        )
        if signal_present and signal_photon_number == 0:
            raise ValueError("signal_photon_number must be positive for a signal")
        if not signal_present and signal_photon_number != 0:
            raise ValueError("signal_photon_number must be zero without a signal")
        if signal_present and measured_bit is None:
            raise ValueError("measured_bit is required when signal_present is true")
        detection_time_s = (
            0.0 if time_s is None else require_finite_number("time_s", time_s)
        )
        self._sync_cached_params()
        return self.detect_fast(
            signal_present=signal_present,
            signal_photon_number=signal_photon_number,
            measured_bit=measured_bit,
            rng=rng,
            time_s=detection_time_s,
            background_count_rate_hz=background_count_rate_hz,
        )

    def detect_channel_fast(
        self,
        photon_number: int,
        rng: random.Random,
        time_s: float = 0.0,
        background_count_rate_hz: float = 0.0,
    ) -> tuple[bool, str, bool, bool]:
        """Fast unchecked single-channel evaluation."""

        if (
            self.dead_time_s > 0.0
            and time_s < self._available_at_s - TIME_COMPARISON_TOLERANCE_S
        ):
            return _CHANNEL_DEAD_TIME

        dark_prob = self._dark_prob
        if (
            photon_number == 0
            and dark_prob == 0.0
            and background_count_rate_hz == 0.0
            and (
                self.afterpulse_probability == 0.0
                or self._last_detection_time_s is None
            )
        ):
            return _CHANNEL_NO_CLICK

        if photon_number > 0 and self.efficiency > 0.0:
            if photon_number == 1:
                signal_click_probability = self.efficiency
            else:
                signal_click_probability = 1.0 - self._one_minus_eff**photon_number
            signal_click = rng.random() < signal_click_probability
        else:
            signal_click = False

        dark_click = dark_prob > 0.0 and rng.random() < dark_prob
        if background_count_rate_hz > 0.0:
            background_click = rng.random() < self._background_prob_fast(
                background_count_rate_hz,
            )
        else:
            background_click = False

        afterpulse_click = False
        if (
            not signal_click
            and not dark_click
            and not background_click
            and self._last_detection_time_s is not None
            and self.afterpulse_probability > 0.0
        ):
            ap_prob = self._afterpulse_probability(time_s)
            if ap_prob > 0.0 and rng.random() < ap_prob:
                afterpulse_click = True

        if signal_click:
            origin = "signal"
        elif background_click:
            origin = "background"
        elif dark_click:
            origin = "dark"
        elif afterpulse_click:
            origin = "afterpulse"
        else:
            return _CHANNEL_NO_CLICK

        self._last_detection_time_s = time_s
        self._available_at_s = time_s + self.dead_time_s
        return True, origin, False, origin == "afterpulse"

    def detect_channel(
        self,
        *,
        photon_number: int,
        rng: random.Random,
        time_s: float = 0.0,
        background_count_rate_hz: float = 0.0,
    ) -> tuple[bool, str, bool, bool]:
        """Evaluate one physical single-photon detector channel (no bit mapping).

        Returns ``(fired, origin, blocked_by_dead_time, afterpulse)``.
        """

        photon_number = require_non_negative_int("photon_number", photon_number)
        background_count_rate_hz = require_non_negative_number(
            "background_count_rate_hz",
            background_count_rate_hz,
        )
        detection_time_s = require_finite_number("time_s", time_s)
        self._sync_cached_params()
        return self.detect_channel_fast(
            photon_number,
            rng,
            detection_time_s,
            background_count_rate_hz,
        )

    def _afterpulse_probability(self, detection_time_s: float) -> float:
        p0 = self.afterpulse_probability
        if p0 == 0.0 or self._last_detection_time_s is None:
            return 0.0
        if self.afterpulse_tau_s is None:
            return p0
        delta_t = max(0.0, detection_time_s - self._last_detection_time_s)
        return min(1.0, max(0.0, p0 * math.exp(-delta_t / self.afterpulse_tau_s)))

    def _resolve_double_click(
        self,
        measured_bit: int | None,
        rng: random.Random,
    ) -> DetectionResult:
        if self.double_click_policy == "discard":
            return _DOUBLE_CLICK_DISCARD_RESULT
        if self.double_click_policy == "random":
            return DetectionResult._unchecked(
                detected=True,
                bob_bit=rng.randrange(2),
                detection_origin="signal",
                detection_pattern="double_click_random",
                detector_fired=True,
                double_click=True,
            )
        bob_bit = rng.randrange(2) if measured_bit is None else 1 - measured_bit
        return DetectionResult._unchecked(
            detected=True,
            bob_bit=bob_bit,
            detection_origin="signal",
            detection_pattern="double_click_error",
            detector_fired=True,
            double_click=True,
        )


@dataclass(slots=True)
class SquashingReceiver:
    """Multi-detector PBS receiver with Beaudry-Moroder-Lutkenhaus squashing."""

    receiver_architecture: str = "dual_active"
    efficiency: float = 1.0
    dark_count_rate_hz: float = 0.0
    gate_width_s: float = 1e-9
    double_click_policy: str = "random"
    dead_time_s: float = 0.0
    afterpulse_probability: float = 0.0
    afterpulse_tau_s: float | None = None
    receiver_insertion_loss_db: float = 0.0
    detectors: dict[str, ThresholdDetector] = field(init=False, repr=False)
    _is_dual_active: bool = field(init=False, repr=False, compare=False)
    _insertion_transmittance: float = field(init=False, repr=False, compare=False)
    _per_det_bg_scale: float = field(init=False, repr=False, compare=False)
    _det_d0: ThresholdDetector | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _det_d1: ThresholdDetector | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _det_dz0: ThresholdDetector | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _det_dz1: ThresholdDetector | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _det_dx0: ThresholdDetector | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _det_dx1: ThresholdDetector | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        architecture = require_non_empty_str(
            "receiver_architecture",
            self.receiver_architecture,
        ).lower()
        self.receiver_architecture = require_choice(
            "receiver_architecture",
            architecture,
            SQUASHING_ARCHITECTURES,
        )
        self.efficiency = require_probability("efficiency", self.efficiency)
        self.dark_count_rate_hz = require_non_negative_number(
            "dark_count_rate_hz",
            self.dark_count_rate_hz,
        )
        self.gate_width_s = require_positive_number("gate_width_s", self.gate_width_s)
        self.double_click_policy = require_choice(
            "double_click_policy",
            self.double_click_policy,
            DOUBLE_CLICK_POLICIES,
        )
        self.dead_time_s = require_non_negative_number("dead_time_s", self.dead_time_s)
        self.afterpulse_probability = require_probability(
            "afterpulse_probability",
            self.afterpulse_probability,
        )
        if self.afterpulse_tau_s is not None:
            self.afterpulse_tau_s = require_finite_number(
                "afterpulse_tau_s",
                self.afterpulse_tau_s,
            )
            if self.afterpulse_tau_s <= 0.0:
                raise ValueError("afterpulse_tau_s must be positive or None")
        self.receiver_insertion_loss_db = require_non_negative_number(
            "receiver_insertion_loss_db",
            self.receiver_insertion_loss_db,
        )
        self._is_dual_active = self.receiver_architecture == "dual_active"
        self._insertion_transmittance = 10.0 ** (
            -self.receiver_insertion_loss_db / 10.0
        )
        eff = self.effective_efficiency
        self.detectors = {
            name: ThresholdDetector(
                efficiency=eff,
                dark_count_rate_hz=self.dark_count_rate_hz,
                gate_width_s=self.gate_width_s,
                double_click_policy=self.double_click_policy,
                dead_time_s=self.dead_time_s,
                afterpulse_probability=self.afterpulse_probability,
                afterpulse_tau_s=self.afterpulse_tau_s,
            )
            for name in self.detector_names
        }
        self._per_det_bg_scale = self._insertion_transmittance / len(self.detectors)
        if self._is_dual_active:
            self._det_d0 = self.detectors["D0"]
            self._det_d1 = self.detectors["D1"]
        else:
            self._det_dz0 = self.detectors["DZ0"]
            self._det_dz1 = self.detectors["DZ1"]
            self._det_dx0 = self.detectors["DX0"]
            self._det_dx1 = self.detectors["DX1"]

    @property
    def detector_names(self) -> tuple[str, ...]:
        if self.receiver_architecture == "quad_passive":
            return ("DZ0", "DZ1", "DX0", "DX1")
        return ("D0", "D1")

    @property
    def insertion_transmittance(self) -> float:
        return 10.0 ** (-self.receiver_insertion_loss_db / 10.0)

    @property
    def effective_efficiency(self) -> float:
        return min(1.0, max(0.0, self.efficiency * self.insertion_transmittance))

    @property
    def dark_count_probability(self) -> float:
        return 1.0 - math.exp(-self.dark_count_rate_hz * self.gate_width_s)

    @property
    def total_dark_count_probability(self) -> float:
        p_d = self.dark_count_probability
        return 1.0 - (1.0 - p_d) ** len(self.detectors)

    def background_count_probability(self, background_count_rate_hz: float) -> float:
        background_count_rate_hz = require_non_negative_number(
            "background_count_rate_hz",
            background_count_rate_hz,
        )
        per_det = (
            background_count_rate_hz * self.insertion_transmittance
        ) / len(self.detectors)
        return 1.0 - math.exp(-per_det * self.gate_width_s)

    def detect_fast(
        self,
        *,
        signal_present: bool,
        signal_photon_number: int | None = None,
        measured_bit: int | None = None,
        rng: random.Random,
        time_s: float | None = None,
        background_count_rate_hz: float = 0.0,
        p_bit1: float | None = None,
        p_bit1_z: float | None = None,
        p_bit1_x: float | None = None,
        basis: str | None = None,
    ) -> DetectionResult:
        """Fast unchecked receiver gate evaluation."""

        photons = (
            (1 if signal_present else 0)
            if signal_photon_number is None
            else signal_photon_number
        )
        detection_time_s = 0.0 if time_s is None else time_s
        per_detector_bg_hz = (
            background_count_rate_hz * self._per_det_bg_scale
            if background_count_rate_hz > 0.0
            else 0.0
        )
        if self._is_dual_active:
            return self._detect_dual_active(
                photons=photons,
                measured_bit=measured_bit,
                p_bit1=p_bit1,
                p_bit1_z=p_bit1_z,
                p_bit1_x=p_bit1_x,
                basis=basis,
                rng=rng,
                time_s=detection_time_s,
                per_detector_bg_hz=per_detector_bg_hz,
            )
        return self._detect_quad_passive(
            photons=photons,
            measured_bit=measured_bit,
            p_bit1=p_bit1,
            p_bit1_z=p_bit1_z,
            p_bit1_x=p_bit1_x,
            basis=basis,
            rng=rng,
            time_s=detection_time_s,
            per_detector_bg_hz=per_detector_bg_hz,
        )

    def detect(
        self,
        *,
        signal_present: bool,
        signal_photon_number: int | None = None,
        measured_bit: int | None = None,
        rng: random.Random,
        time_s: float | None = None,
        background_count_rate_hz: float = 0.0,
        p_bit1: float | None = None,
        p_bit1_z: float | None = None,
        p_bit1_x: float | None = None,
        basis: str | None = None,
    ) -> DetectionResult:
        """Resolve one detection gate across all physical receiver detectors."""

        measured_bit = _validate_optional_bit("measured_bit", measured_bit)
        background_count_rate_hz = require_non_negative_number(
            "background_count_rate_hz",
            background_count_rate_hz,
        )
        p_bit1 = require_optional_probability("p_bit1", p_bit1)
        p_bit1_z = require_optional_probability("p_bit1_z", p_bit1_z)
        p_bit1_x = require_optional_probability("p_bit1_x", p_bit1_x)
        normalized_basis: str | None = None
        if basis is not None:
            normalized_basis = require_non_empty_str("basis", basis).upper()
            if normalized_basis not in {"Z", "X"}:
                raise ValueError("basis must be 'Z', 'X', or None")

        if signal_photon_number is None:
            signal_photon_number = 1 if signal_present else 0
        signal_photon_number = require_non_negative_int(
            "signal_photon_number",
            signal_photon_number,
        )
        if signal_present and signal_photon_number == 0:
            raise ValueError("signal_photon_number must be positive for a signal")
        if not signal_present and signal_photon_number != 0:
            raise ValueError("signal_photon_number must be zero without a signal")
        if (
            signal_present
            and measured_bit is None
            and p_bit1 is None
            and p_bit1_z is None
            and p_bit1_x is None
        ):
            raise ValueError(
                "measured_bit or a single-photon probability (p_bit1 / p_bit1_z / "
                "p_bit1_x) is required when signal_present is true",
            )

        detection_time_s = (
            0.0 if time_s is None else require_finite_number("time_s", time_s)
        )
        per_detector_bg_hz = (
            background_count_rate_hz * self._per_det_bg_scale
            if background_count_rate_hz > 0.0
            else 0.0
        )

        if self._is_dual_active:
            return self._detect_dual_active(
                photons=signal_photon_number,
                measured_bit=measured_bit,
                p_bit1=p_bit1,
                p_bit1_z=p_bit1_z,
                p_bit1_x=p_bit1_x,
                basis=normalized_basis,
                rng=rng,
                time_s=detection_time_s,
                per_detector_bg_hz=per_detector_bg_hz,
            )
        return self._detect_quad_passive(
            photons=signal_photon_number,
            measured_bit=measured_bit,
            p_bit1=p_bit1,
            p_bit1_z=p_bit1_z,
            p_bit1_x=p_bit1_x,
            basis=normalized_basis,
            rng=rng,
            time_s=detection_time_s,
            per_detector_bg_hz=per_detector_bg_hz,
        )

    def _detect_dual_active(
        self,
        *,
        photons: int,
        measured_bit: int | None,
        p_bit1: float | None,
        p_bit1_z: float | None,
        p_bit1_x: float | None,
        basis: str | None,
        rng: random.Random,
        time_s: float,
        per_detector_bg_hz: float,
    ) -> DetectionResult:
        d0 = self._det_d0
        d1 = self._det_d1
        assert d0 is not None and d1 is not None

        if photons == 0:
            k0 = 0
            k1 = 0
            prob1 = -1.0
        else:
            if p_bit1 is not None:
                prob1 = p_bit1
            elif basis == "Z" and p_bit1_z is not None:
                prob1 = p_bit1_z
            elif basis == "X" and p_bit1_x is not None:
                prob1 = p_bit1_x
            elif measured_bit is not None:
                prob1 = float(measured_bit)
            else:
                prob1 = 0.5
            k1 = _sample_binomial(photons, prob1, rng)
            k0 = photons - k1

        f0, o0, b0, ap0 = d0.detect_channel_fast(k0, rng, time_s, per_detector_bg_hz)
        f1, o1, b1, ap1 = d1.detect_channel_fast(k1, rng, time_s, per_detector_bg_hz)

        if not f0 and not f1:
            if not b0 and not b1:
                return _NO_CLICK_SQUASH_BY_BASIS[basis]
            all_blocked = (
                (b0 and k0 > 0)
                or (b1 and k1 > 0)
                or (
                    time_s < d0._available_at_s - TIME_COMPARISON_TOLERANCE_S
                    and time_s < d1._available_at_s - TIME_COMPARISON_TOLERANCE_S
                )
            )
            return (
                _DEAD_TIME_SQUASH_BY_BASIS[basis]
                if all_blocked
                else _NO_CLICK_SQUASH_BY_BASIS[basis]
            )

        if f0 and not f1:
            return DetectionResult._unchecked(
                detected=True,
                bob_bit=0,
                detection_origin=o0,
                detection_pattern=o0,
                afterpulse=o0 == "afterpulse",
                detector_fired=True,
                double_click=False,
                clicked_detectors=_CLICKED_D0,
                measured_basis=basis,
            )

        if f1 and not f0:
            return DetectionResult._unchecked(
                detected=True,
                bob_bit=1,
                detection_origin=o1,
                detection_pattern=o1,
                afterpulse=o1 == "afterpulse",
                detector_fired=True,
                double_click=False,
                clicked_detectors=_CLICKED_D1,
                measured_basis=basis,
            )

        origin = _merge_two_origins(o0, o1)
        if measured_bit is not None:
            expected_bit = measured_bit
        else:
            if prob1 < 0.0:
                if p_bit1 is not None:
                    prob1 = p_bit1
                elif basis == "Z" and p_bit1_z is not None:
                    prob1 = p_bit1_z
                elif basis == "X" and p_bit1_x is not None:
                    prob1 = p_bit1_x
                else:
                    prob1 = 0.5
            expected_bit = 1 if prob1 >= 0.5 else 0
        return self._resolve_multi_click(
            origin=origin,
            expected_bit=expected_bit,
            clicked_detectors=_CLICKED_D0_D1,
            measured_basis=basis,
            afterpulse=origin == "afterpulse" or ap0 or ap1,
            rng=rng,
        )

    def _detect_quad_passive(
        self,
        *,
        photons: int,
        measured_bit: int | None,
        p_bit1: float | None,
        p_bit1_z: float | None,
        p_bit1_x: float | None,
        basis: str | None,
        rng: random.Random,
        time_s: float,
        per_detector_bg_hz: float,
    ) -> DetectionResult:
        dz0 = self._det_dz0
        dz1 = self._det_dz1
        dx0 = self._det_dx0
        dx1 = self._det_dx1
        assert (
            dz0 is not None
            and dz1 is not None
            and dx0 is not None
            and dx1 is not None
        )

        if photons == 0:
            k_z0 = k_z1 = k_x0 = k_x1 = 0
            pz1 = -1.0
            px1 = -1.0
        else:
            if p_bit1_z is not None:
                pz1 = p_bit1_z
            elif basis == "Z" and p_bit1 is not None:
                pz1 = p_bit1
            elif basis == "Z" and measured_bit is not None:
                pz1 = float(measured_bit)
            else:
                pz1 = 0.5

            if p_bit1_x is not None:
                px1 = p_bit1_x
            elif basis == "X" and p_bit1 is not None:
                px1 = p_bit1
            elif basis == "X" and measured_bit is not None:
                px1 = float(measured_bit)
            else:
                px1 = 0.5

            k_z = _sample_binomial(photons, 0.5, rng)
            k_x = photons - k_z
            k_z1 = _sample_binomial(k_z, pz1, rng)
            k_z0 = k_z - k_z1
            k_x1 = _sample_binomial(k_x, px1, rng)
            k_x0 = k_x - k_x1

        fz0, oz0, bz0, apz0 = dz0.detect_channel_fast(
            k_z0,
            rng,
            time_s,
            per_detector_bg_hz,
        )
        fz1, oz1, bz1, apz1 = dz1.detect_channel_fast(
            k_z1,
            rng,
            time_s,
            per_detector_bg_hz,
        )
        fx0, ox0, bx0, apx0 = dx0.detect_channel_fast(
            k_x0,
            rng,
            time_s,
            per_detector_bg_hz,
        )
        fx1, ox1, bx1, apx1 = dx1.detect_channel_fast(
            k_x1,
            rng,
            time_s,
            per_detector_bg_hz,
        )

        n_clicks = fz0 + fz1 + fx0 + fx1
        if n_clicks == 0:
            if not (bz0 or bz1 or bx0 or bx1):
                return _NO_CLICK_SQUASH_RESULT
            all_blocked = (
                (bz0 and k_z0 > 0)
                or (bz1 and k_z1 > 0)
                or (bx0 and k_x0 > 0)
                or (bx1 and k_x1 > 0)
                or (
                    time_s < dz0._available_at_s - TIME_COMPARISON_TOLERANCE_S
                    and time_s < dz1._available_at_s - TIME_COMPARISON_TOLERANCE_S
                    and time_s < dx0._available_at_s - TIME_COMPARISON_TOLERANCE_S
                    and time_s < dx1._available_at_s - TIME_COMPARISON_TOLERANCE_S
                )
            )
            return _DEAD_TIME_RESULT if all_blocked else _NO_CLICK_SQUASH_RESULT

        if n_clicks == 1:
            if fz0:
                return DetectionResult._unchecked(
                    detected=True,
                    bob_bit=0,
                    detection_origin=oz0,
                    detection_pattern=oz0,
                    afterpulse=oz0 == "afterpulse",
                    detector_fired=True,
                    double_click=False,
                    clicked_detectors=_CLICKED_DZ0,
                    measured_basis="Z",
                )
            if fz1:
                return DetectionResult._unchecked(
                    detected=True,
                    bob_bit=1,
                    detection_origin=oz1,
                    detection_pattern=oz1,
                    afterpulse=oz1 == "afterpulse",
                    detector_fired=True,
                    double_click=False,
                    clicked_detectors=_CLICKED_DZ1,
                    measured_basis="Z",
                )
            if fx0:
                return DetectionResult._unchecked(
                    detected=True,
                    bob_bit=0,
                    detection_origin=ox0,
                    detection_pattern=ox0,
                    afterpulse=ox0 == "afterpulse",
                    detector_fired=True,
                    double_click=False,
                    clicked_detectors=_CLICKED_DX0,
                    measured_basis="X",
                )
            return DetectionResult._unchecked(
                detected=True,
                bob_bit=1,
                detection_origin=ox1,
                detection_pattern=ox1,
                afterpulse=ox1 == "afterpulse",
                detector_fired=True,
                double_click=False,
                clicked_detectors=_CLICKED_DX1,
                measured_basis="X",
            )

        clicked: list[str] = []
        origins: list[str] = []
        afterpulse_any = False
        if fz0:
            clicked.append("DZ0")
            origins.append(oz0)
            if apz0:
                afterpulse_any = True
        if fz1:
            clicked.append("DZ1")
            origins.append(oz1)
            if apz1:
                afterpulse_any = True
        if fx0:
            clicked.append("DX0")
            origins.append(ox0)
            if apx0:
                afterpulse_any = True
        if fx1:
            clicked.append("DX1")
            origins.append(ox1)
            if apx1:
                afterpulse_any = True

        if pz1 < 0.0:
            if p_bit1_z is not None:
                pz1 = p_bit1_z
            elif basis == "Z" and p_bit1 is not None:
                pz1 = p_bit1
            elif basis == "Z" and measured_bit is not None:
                pz1 = float(measured_bit)
            else:
                pz1 = 0.5
        if px1 < 0.0:
            if p_bit1_x is not None:
                px1 = p_bit1_x
            elif basis == "X" and p_bit1 is not None:
                px1 = p_bit1
            elif basis == "X" and measured_bit is not None:
                px1 = float(measured_bit)
            else:
                px1 = 0.5

        origin = _merge_origins(origins)
        clicked_tuple = tuple(clicked)
        has_z = fz0 or fz1
        has_x = fx0 or fx1
        if has_z and not has_x:
            resolved_basis: str | None = "Z"
            expected_bit = 1 if pz1 >= 0.5 else 0
        elif has_x and not has_z:
            resolved_basis = "X"
            expected_bit = 1 if px1 >= 0.5 else 0
        else:
            if self.double_click_policy == "discard":
                resolved_basis = None
                expected_bit = 0
            else:
                resolved_basis = "Z" if rng.randrange(2) == 0 else "X"
                expected_bit = (
                    1 if (pz1 if resolved_basis == "Z" else px1) >= 0.5 else 0
                )

        return self._resolve_multi_click(
            origin=origin,
            expected_bit=expected_bit,
            clicked_detectors=clicked_tuple,
            measured_basis=resolved_basis,
            afterpulse=origin == "afterpulse" or afterpulse_any,
            rng=rng,
        )

    def _resolve_multi_click(
        self,
        *,
        origin: str,
        expected_bit: int,
        clicked_detectors: tuple[str, ...],
        measured_basis: str | None,
        afterpulse: bool,
        rng: random.Random,
    ) -> DetectionResult:
        if self.double_click_policy == "discard":
            return DetectionResult._unchecked(
                detected=False,
                bob_bit=None,
                detection_origin="none",
                detection_pattern="double_click_discard",
                afterpulse=False,
                detector_fired=True,
                double_click=True,
                clicked_detectors=clicked_detectors,
                measured_basis=measured_basis,
            )
        if self.double_click_policy == "random":
            return DetectionResult._unchecked(
                detected=True,
                bob_bit=rng.randrange(2),
                detection_origin=origin,
                detection_pattern="double_click_random",
                afterpulse=afterpulse and origin == "afterpulse",
                detector_fired=True,
                double_click=True,
                clicked_detectors=clicked_detectors,
                measured_basis=measured_basis,
            )
        return DetectionResult._unchecked(
            detected=True,
            bob_bit=1 - expected_bit,
            detection_origin=origin,
            detection_pattern="double_click_error",
            afterpulse=afterpulse and origin == "afterpulse",
            detector_fired=True,
            double_click=True,
            clicked_detectors=clicked_detectors,
            measured_basis=measured_basis,
        )
