"""Physical optical propagation channels for qiskit-qlink.

Models event-level photon survival across lossless ideal links, optical fiber,
diffraction-limited vacuum beams, turbulent terrestrial free-space paths,
slant-path low-Earth-orbit satellite downlinks, and underwater optical links.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from ._validation import (
    require_choice,
    require_finite_number,
    require_non_empty_str,
    require_non_negative_number,
    require_positive_number,
    require_probability,
)

BEAM_PROFILES = frozenset({"gaussian_tem00", "friis_airy", "top_hat_legacy"})


@dataclass(frozen=True, slots=True)
class IdealChannel:
    """Lossless optical channel with unit transmittance and zero attenuation."""

    @property
    def loss_db(self) -> float:
        return 0.0

    def transmittance(self) -> float:
        """Return the probability that an emitted photon reaches the receiver."""

        return 1.0

    def transmit(self, rng: random.Random) -> bool:
        """Return whether a photon survives the channel using the shared RNG."""

        return rng.random() < self.transmittance()


@dataclass(frozen=True, slots=True)
class FiberChannel:
    """Single-span optical fiber channel.

    Distances are in kilometers and attenuation is in dB/km. Photon loss is
    modeled as event-level vacuum erasure rather than qubit amplitude damping.
    """

    distance_km: float
    attenuation_db_km: float = 0.2
    fixed_loss_db: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "distance_km",
            require_non_negative_number("distance_km", self.distance_km),
        )
        object.__setattr__(
            self,
            "attenuation_db_km",
            require_non_negative_number(
                "attenuation_db_km",
                self.attenuation_db_km,
            ),
        )
        object.__setattr__(
            self,
            "fixed_loss_db",
            require_non_negative_number("fixed_loss_db", self.fixed_loss_db),
        )

    @property
    def loss_db(self) -> float:
        return self.attenuation_db_km * self.distance_km + self.fixed_loss_db

    def transmittance(self) -> float:
        """Return eta_channel = 10 ** (-loss_db / 10)."""

        return 10.0 ** (-self.loss_db / 10.0)

    def transmit(self, rng: random.Random) -> bool:
        """Return whether a photon survives fiber attenuation."""

        return rng.random() < self.transmittance()


@dataclass(frozen=True, slots=True)
class SpaceChannel:
    """Diffraction-limited vacuum optical link.

    The event-layer loss combines geometric beam-spreading loss with fixed
    optical insertion loss. Vacuum propagation does not include atmospheric
    extinction or stochastic fading in this baseline model.
    """

    distance_km: float
    wavelength_nm: float = 850.0
    transmitter_aperture_m: float = 0.10
    receiver_aperture_m: float = 0.50
    beam_divergence_rad: float = 0.0
    fixed_loss_db: float = 0.0
    beam_profile: str = "gaussian_tem00"

    def __post_init__(self) -> None:
        _validate_common_link(self)

    @property
    def divergence_rad(self) -> float:
        """Return effective full-angle divergence for the active beam profile."""

        wavelength_m = self.wavelength_nm * 1e-9
        if self.beam_profile == "gaussian_tem00":
            diffraction_rad = (
                4.0 * wavelength_m / (math.pi * self.transmitter_aperture_m)
            )
            return max(diffraction_rad, self.beam_divergence_rad)
        if self.beam_divergence_rad > 0.0:
            return self.beam_divergence_rad
        return 2.44 * wavelength_m / self.transmitter_aperture_m

    @property
    def beam_radius_m(self) -> float:
        """Return the beam radius at the receiver plane."""

        distance_m = _distance_m(self)
        if self.beam_profile == "gaussian_tem00":
            if distance_m == 0.0:
                return self.transmitter_aperture_m / 2.0
            wavelength_m = self.wavelength_nm * 1e-9
            w_diff = (
                wavelength_m
                * distance_m
                / (math.pi * (self.transmitter_aperture_m / 2.0))
            )
            return max(w_diff, 0.5 * self.beam_divergence_rad * distance_m)
        return (self.transmitter_aperture_m + self.divergence_rad * distance_m) / 2.0

    @property
    def beam_diameter_m(self) -> float:
        """Return the beam diameter at the receiver plane."""

        return 2.0 * self.beam_radius_m

    @property
    def geometric_transmittance(self) -> float:
        """Return aperture-coupling transmittance from beam spreading."""

        distance_m = _distance_m(self)
        if self.beam_profile == "gaussian_tem00":
            if distance_m == 0.0:
                return 1.0
            w_l = self.beam_radius_m
            r_r = self.receiver_aperture_m / 2.0
            eta = -math.expm1(-2.0 * (r_r / w_l) ** 2)
            return _clip_probability(eta)
        if self.beam_profile == "friis_airy":
            if distance_m == 0.0:
                return 1.0
            wavelength_m = self.wavelength_nm * 1e-9
            eta = (
                math.pi
                * self.transmitter_aperture_m
                * self.receiver_aperture_m
                / (4.0 * wavelength_m * distance_m)
            ) ** 2
            return _clip_probability(min(1.0, eta))
        if self.distance_km == 0.0 and self.receiver_aperture_m >= self.beam_diameter_m:
            return 1.0
        eta = (self.receiver_aperture_m / self.beam_diameter_m) ** 2
        return _clip_probability(eta)

    @property
    def loss_db(self) -> float:
        eta = max(self.transmittance(), 1e-300)
        return -10.0 * math.log10(eta)

    def transmittance(self) -> float:
        """Return deterministic baseline photon survival probability."""

        return _clip_probability(
            self.geometric_transmittance * _db_transmittance(self.fixed_loss_db),
        )

    def sample_transmittance(self, rng: random.Random) -> float:
        """Return instantaneous photon survival probability for one pulse."""

        return self.transmittance()

    def transmit(self, rng: random.Random) -> bool:
        """Return whether one photon survives the link."""

        return rng.random() < self.sample_transmittance(rng)


@dataclass(frozen=True, slots=True)
class FreeSpaceChannel(SpaceChannel):
    """Atmospheric terrestrial free-space optical link.

    Combines geometric spreading, atmospheric extinction, and fixed optics.
    ``sample_transmittance`` adds optional mean-one log-normal scintillation
    and Rayleigh pointing jitter per pulse.
    """

    atmospheric_extinction_db_km: float = 0.0
    scintillation_sigma: float = 0.0
    pointing_jitter_rad: float = 0.0

    def __post_init__(self) -> None:
        SpaceChannel.__post_init__(self)
        object.__setattr__(
            self,
            "atmospheric_extinction_db_km",
            require_non_negative_number(
                "atmospheric_extinction_db_km",
                self.atmospheric_extinction_db_km,
            ),
        )
        object.__setattr__(
            self,
            "scintillation_sigma",
            require_non_negative_number(
                "scintillation_sigma",
                self.scintillation_sigma,
            ),
        )
        object.__setattr__(
            self,
            "pointing_jitter_rad",
            require_non_negative_number(
                "pointing_jitter_rad",
                self.pointing_jitter_rad,
            ),
        )

    @property
    def effective_atmospheric_distance_km(self) -> float:
        return self.distance_km

    @property
    def atmospheric_loss_db(self) -> float:
        return (
            self.atmospheric_extinction_db_km
            * self.effective_atmospheric_distance_km
        )

    def transmittance(self) -> float:
        """Return clear-air baseline survival probability before fading."""

        return _clip_probability(
            self.geometric_transmittance
            * _db_transmittance(self.fixed_loss_db + self.atmospheric_loss_db),
        )

    def sample_transmittance(self, rng: random.Random) -> float:
        """Return a pulse-level survival probability with fading."""

        eta = self.transmittance()
        eta *= _mean_one_lognormal(rng, self.scintillation_sigma)
        eta *= _pointing_factor(
            rng,
            pointing_jitter_rad=self.pointing_jitter_rad,
            distance_m=_distance_m(self),
            beam_radius_m=self.beam_radius_m,
        )
        return _clip_probability(eta)


@dataclass(frozen=True, slots=True)
class SatelliteChannel(FreeSpaceChannel):
    """Orbital satellite-to-ground optical link with slant-path atmosphere.

    An orbital downlink traverses an effective atmospheric column of thickness
    ``min(distance_km, atmospheric_scale_height_km / cos(zenith_angle_deg))``.
    """

    atmospheric_scale_height_km: float = 8.0
    zenith_angle_deg: float = 0.0

    def __post_init__(self) -> None:
        FreeSpaceChannel.__post_init__(self)
        object.__setattr__(
            self,
            "atmospheric_scale_height_km",
            require_positive_number(
                "atmospheric_scale_height_km",
                self.atmospheric_scale_height_km,
            ),
        )
        zenith = require_finite_number("zenith_angle_deg", self.zenith_angle_deg)
        if not (0.0 <= zenith <= 89.0):
            raise ValueError("zenith_angle_deg must be between 0.0 and 89.0")
        object.__setattr__(self, "zenith_angle_deg", zenith)

    @property
    def effective_atmospheric_distance_km(self) -> float:
        slant_km = self.atmospheric_scale_height_km / math.cos(
            math.radians(self.zenith_angle_deg),
        )
        return min(self.distance_km, slant_km)

    @property
    def atmospheric_loss_db(self) -> float:
        return (
            self.atmospheric_extinction_db_km * self.effective_atmospheric_distance_km
        )


@dataclass(frozen=True, slots=True)
class UnderwaterChannel(SpaceChannel):
    """Underwater optical link with Beer-Lambert seawater extinction.

    Distances are in kilometers while water extinction is in inverse meters.
    """

    underwater_extinction_m_inv: float = 0.0
    scintillation_sigma: float = 0.0
    pointing_jitter_rad: float = 0.0

    def __post_init__(self) -> None:
        SpaceChannel.__post_init__(self)
        object.__setattr__(
            self,
            "underwater_extinction_m_inv",
            require_non_negative_number(
                "underwater_extinction_m_inv",
                self.underwater_extinction_m_inv,
            ),
        )
        object.__setattr__(
            self,
            "scintillation_sigma",
            require_non_negative_number(
                "scintillation_sigma",
                self.scintillation_sigma,
            ),
        )
        object.__setattr__(
            self,
            "pointing_jitter_rad",
            require_non_negative_number(
                "pointing_jitter_rad",
                self.pointing_jitter_rad,
            ),
        )

    @property
    def water_extinction_factor(self) -> float:
        return math.exp(-self.underwater_extinction_m_inv * _distance_m(self))

    def transmittance(self) -> float:
        """Return baseline Beer-Lambert and geometric survival probability."""

        return _clip_probability(
            self.geometric_transmittance
            * self.water_extinction_factor
            * _db_transmittance(self.fixed_loss_db),
        )

    def sample_transmittance(self, rng: random.Random) -> float:
        """Return a pulse-level survival probability with water fading."""

        eta = self.transmittance()
        eta *= _mean_one_lognormal(rng, self.scintillation_sigma)
        eta *= _pointing_factor(
            rng,
            pointing_jitter_rad=self.pointing_jitter_rad,
            distance_m=_distance_m(self),
            beam_radius_m=self.beam_radius_m,
        )
        return _clip_probability(eta)


def _validate_common_link(channel: SpaceChannel) -> None:
    object.__setattr__(
        channel,
        "distance_km",
        require_non_negative_number("distance_km", channel.distance_km),
    )
    object.__setattr__(
        channel,
        "wavelength_nm",
        require_positive_number("wavelength_nm", channel.wavelength_nm),
    )
    object.__setattr__(
        channel,
        "transmitter_aperture_m",
        require_positive_number(
            "transmitter_aperture_m",
            channel.transmitter_aperture_m,
        ),
    )
    object.__setattr__(
        channel,
        "receiver_aperture_m",
        require_positive_number("receiver_aperture_m", channel.receiver_aperture_m),
    )
    object.__setattr__(
        channel,
        "beam_divergence_rad",
        require_non_negative_number(
            "beam_divergence_rad",
            channel.beam_divergence_rad,
        ),
    )
    object.__setattr__(
        channel,
        "fixed_loss_db",
        require_non_negative_number("fixed_loss_db", channel.fixed_loss_db),
    )
    beam_profile = require_non_empty_str("beam_profile", channel.beam_profile).lower()
    object.__setattr__(
        channel,
        "beam_profile",
        require_choice("beam_profile", beam_profile, BEAM_PROFILES),
    )


def _distance_m(channel: SpaceChannel) -> float:
    return channel.distance_km * 1_000.0


def _db_transmittance(loss_db: float) -> float:
    return 10.0 ** (-loss_db / 10.0)


def _mean_one_lognormal(rng: random.Random, sigma: float) -> float:
    if sigma == 0.0:
        return 1.0
    return rng.lognormvariate(-0.5 * sigma * sigma, sigma)


def _pointing_factor(
    rng: random.Random,
    *,
    pointing_jitter_rad: float,
    distance_m: float,
    beam_radius_m: float,
) -> float:
    if pointing_jitter_rad == 0.0 or distance_m == 0.0:
        return 1.0
    sigma_m = pointing_jitter_rad * distance_m
    radial_offset_m = sigma_m * math.sqrt(-2.0 * math.log1p(-rng.random()))
    return math.exp(-2.0 * (radial_offset_m / beam_radius_m) ** 2)


def _clip_probability(value: float) -> float:
    return require_probability("transmittance", min(1.0, max(0.0, value)))
