"""Curated experimental optical entanglement link presets for qiskit-qlink.

Each preset reproduces the published optical link geometry, source statistics,
detector efficiencies, dark/background counts, and intrinsic polarization
imperfections of a landmark peer-reviewed entanglement distribution experiment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from .models import (
    ChannelSpec,
    DetectorSpec,
    LinkScenario,
    SourceSpec,
    TimingSpec,
)


def spherical_earth_zenith_deg(
    slant_km: float,
    *,
    altitude_km: float = 500.0,
    earth_radius_km: float = 6371.0,
) -> float:
    """Return local zenith angle (degrees) for a LEO slant range ``slant_km``."""

    cos_z = (
        2.0 * earth_radius_km * altitude_km
        + altitude_km * altitude_km
        - slant_km * slant_km
    ) / (2.0 * earth_radius_km * slant_km)
    cos_z = max(-1.0, min(1.0, cos_z))
    return math.degrees(math.acos(cos_z))


def werner_depol_from_visibility(v0: float) -> float:
    """Map baseline two-photon visibility ``V0`` to Werner ``p_depol = 1 - V0``."""

    if not 0.0 <= v0 <= 1.0:
        raise ValueError(f"Baseline visibility v0 must lie in [0, 1], got {v0!r}")
    return 1.0 - float(v0)


def werner_depol_from_fidelity(f0: float) -> float:
    """Map Bell-state fidelity ``F0`` to Werner ``p_depol = 4*(1 - F0)/3``."""

    if not 0.25 <= f0 <= 1.0:
        raise ValueError(f"Werner Bell fidelity f0 must lie in [0.25, 1], got {f0!r}")
    return (4.0 * (1.0 - float(f0))) / 3.0


def werner_depol_from_negativity(negativity: float) -> float:
    """Map normalized Werner negativity ``N`` to ``p_depol = 2*(1 - N)/3``."""

    if not 0.0 <= negativity <= 1.0:
        raise ValueError(
            f"Normalized negativity must lie in [0, 1], got {negativity!r}"
        )
    return (2.0 * (1.0 - float(negativity))) / 3.0


def per_arm_depol(total_depol: float) -> float:
    """Split total two-arm Werner depolarization symmetrically across two arms."""

    if not 0.0 <= total_depol <= 1.0:
        raise ValueError(
            f"Total depolarization must lie in [0, 1], got {total_depol!r}"
        )
    return 1.0 - math.sqrt(max(0.0, 1.0 - float(total_depol)))


def plc_dmzi_chain_visibility(
    extinction_db: float = 20.0,
    *,
    stages: int = 3,
) -> float:
    """Return baseline visibility across ``stages`` serial delayed MZIs."""

    if extinction_db <= 0.0:
        raise ValueError(
            f"Interferometer extinction_db must be positive, got {extinction_db!r}"
        )
    if stages < 1:
        raise ValueError(f"stages must be >= 1, got {stages!r}")
    leak = 10.0 ** (-float(extinction_db) / 10.0)
    single_stage_v = (1.0 - leak) / (1.0 + leak)
    return single_stage_v**stages


@dataclass(frozen=True, slots=True)
class ExperimentalBenchmark:
    """Metadata and reference tolerances for a curated experimental preset."""

    name: str
    citation: str
    doi: str
    summary: str
    scenario: LinkScenario
    reference_metrics: dict[str, Any]
    validation_bounds: dict[str, tuple[float, float]]


def inagaki_2013_300km_fiber(
    *,
    pulses: int = 1_500_000_000_000,
    seed: int = 2013,
    execution_engine: str = "count_space_qiskit",
    plc_extinction_db: float | None = 20.0,
) -> LinkScenario:
    """Inagaki et al., Optics Express 21, 23241 (2013): 300 km DSF fiber SPDC.

    Intrinsic baseline visibility derives from the 3-stage silica PLC 1-bit
    delayed Mach-Zehnder interferometer chain (pump + signal + idler) at
    standard 20 dB PLC extinction ratio (or ``plc_extinction_db=None`` for the
    ideal zero-depolarization SPDC multi-pair ceiling), with zero optical
    misalignment knob (``optical_misalignment_error = 0.0``).
    """

    v0 = (
        1.0
        if plc_extinction_db is None
        else plc_dmzi_chain_visibility(plc_extinction_db, stages=3)
    )
    p_arm = per_arm_depol(werner_depol_from_visibility(v0))
    arm_a = ChannelSpec(
        medium="fiber",
        distance_km=150.0,
        attenuation_db_km=0.205,
        fixed_loss_db=1.25,
        wavelength_nm=1551.0,
        depolarizing_prob=p_arm,
        optical_misalignment_error=0.0,
    )
    arm_b = ChannelSpec(
        medium="fiber",
        distance_km=150.0,
        attenuation_db_km=0.205,
        fixed_loss_db=1.25,
        wavelength_nm=1551.0,
        depolarizing_prob=p_arm,
        optical_misalignment_error=0.0,
    )
    det_a = DetectorSpec(
        architecture="dual_active_pbs",
        efficiency=0.15,
        receiver_insertion_loss_db=3.0,
        dark_count_rate_hz=10.0,
        gating_window_s=100e-12,
        dead_time_s=50e-9,
    )
    det_b = DetectorSpec(
        architecture="dual_active_pbs",
        efficiency=0.20,
        receiver_insertion_loss_db=3.0,
        dark_count_rate_hz=15.0,
        gating_window_s=100e-12,
        dead_time_s=50e-9,
    )
    return LinkScenario(
        name="inagaki_2013_300km_fiber",
        mode="dual_arm_entanglement",
        source=SourceSpec(
            kind="spdc_entangled_pair",
            repetition_rate_hz=2.0e9,
            mean_photon_number=0.10,
            bell_state="phi_plus",
            wavelength_nm=1551.0,
        ),
        channel=arm_a,
        detector=det_a,
        arm_a_channel=arm_a,
        arm_b_channel=arm_b,
        arm_a_detector=det_a,
        arm_b_detector=det_b,
        timing=TimingSpec(jitter_std_s=40e-12, coincidence_window_s=100e-12),
        pulses=pulses,
        seed=seed,
        execution_engine=execution_engine,
        use_aer_noise=True,
    )


def hubel_2007_100km_fiber(
    *,
    pulses: int = 20_000_000_000,
    seed: int = 2007,
    execution_engine: str = "count_space_qiskit",
    reported_negativity_100km: float = 0.93,
) -> LinkScenario:
    """Hubel et al., Optics Express 15, 7853 (2007): 100 km asymmetric telecom SPDC.

    Intrinsic polarization depolarization on the 100 km telecom arm is derived
    deterministically from Hubel et al.'s reported background-subtracted
    tomographic negativity ``N_100km = 0.93`` via ``p_depol = 2*(1 - N)/3``
    with zero misalignment knob (``optical_misalignment_error = 0.0``).
    """

    p_depol_b = werner_depol_from_negativity(reported_negativity_100km)
    arm_a = ChannelSpec(
        medium="fiber",
        distance_km=0.002,
        attenuation_db_km=0.20,
        fixed_loss_db=4.0,
        wavelength_nm=810.0,
        depolarizing_prob=0.0,
        optical_misalignment_error=0.0,
    )
    arm_b = ChannelSpec(
        medium="fiber",
        distance_km=100.0,
        attenuation_db_km=0.20,
        fixed_loss_db=2.0,
        wavelength_nm=1550.0,
        depolarizing_prob=p_depol_b,
        optical_misalignment_error=0.0,
    )
    det_a = DetectorSpec(
        architecture="dual_active_pbs",
        efficiency=0.50,
        receiver_insertion_loss_db=0.0,
        dark_count_rate_hz=200.0,
        gating_window_s=2.5e-9,
        dead_time_s=50e-9,
    )
    det_b = DetectorSpec(
        architecture="dual_active_pbs",
        efficiency=0.10,
        receiver_insertion_loss_db=0.0,
        dark_count_rate_hz=12_000.0,
        gating_window_s=2.5e-9,
        dead_time_s=10e-6,
    )
    return LinkScenario(
        name="hubel_2007_100km_fiber",
        mode="dual_arm_entanglement",
        source=SourceSpec(
            kind="spdc_entangled_pair",
            repetition_rate_hz=400.0e6,
            mean_photon_number=0.015,
            bell_state="psi_minus",
            wavelength_nm=1550.0,
        ),
        channel=arm_b,
        detector=det_b,
        arm_a_channel=arm_a,
        arm_b_channel=arm_b,
        arm_a_detector=det_a,
        arm_b_detector=det_b,
        timing=TimingSpec(jitter_std_s=250e-12, coincidence_window_s=2.5e-9),
        pulses=pulses,
        seed=seed,
        execution_engine=execution_engine,
        use_aer_noise=True,
    )


def fedrizzi_2009_tenerife_144km(
    *,
    pulses: int = 320_000_000_000,
    seed: int = 2009,
    execution_engine: str = "count_space_qiskit",
    source_visibility: float = 0.99,
    optics_visibility: float = 0.95,
) -> LinkScenario:
    """Fedrizzi et al., Nature Physics 5, 389 (2009): 144 km free-space link.

    Intrinsic baseline visibility derives directly from Fedrizzi et al.'s
    reported local Sagnac source visibility (~99%) and single-photon telescope
    polarization contrast (~95%), ``V0 = V_src * V_opt = 0.9405``, yielding
    ``p_depol = 1 - V0 = 0.0595`` with ``optical_misalignment_error = 0.0``.
    """

    p_depol_b = werner_depol_from_visibility(source_visibility * optics_visibility)
    arm_a = ChannelSpec(
        medium="fiber",
        distance_km=0.005,
        attenuation_db_km=0.20,
        fixed_loss_db=20.86,
        wavelength_nm=810.0,
        depolarizing_prob=0.0,
        optical_misalignment_error=0.0,
    )
    arm_b = ChannelSpec(
        medium="free_space",
        distance_km=144.0,
        wavelength_nm=810.0,
        transmitter_aperture_m=0.15,
        receiver_aperture_m=1.00,
        beam_divergence_rad=45e-6,
        beam_profile="gaussian_tem00",
        atmospheric_extinction_db_km=0.12,
        fixed_loss_db=3.6,
        scintillation_sigma=0.35,
        pointing_jitter_rad=2.5e-6,
        depolarizing_prob=p_depol_b,
        optical_misalignment_error=0.0,
        background_rate_hz=450.0,
    )
    det_a = DetectorSpec(
        architecture="dual_active_pbs",
        efficiency=0.45,
        receiver_insertion_loss_db=1.0,
        dark_count_rate_hz=200.0,
        gating_window_s=1.25e-9,
        dead_time_s=50e-9,
    )
    det_b = DetectorSpec(
        architecture="dual_active_pbs",
        efficiency=0.45,
        receiver_insertion_loss_db=1.0,
        dark_count_rate_hz=200.0,
        gating_window_s=1.25e-9,
        dead_time_s=50e-9,
    )
    return LinkScenario(
        name="fedrizzi_2009_tenerife_144km",
        mode="dual_arm_entanglement",
        source=SourceSpec(
            kind="spdc_entangled_pair",
            repetition_rate_hz=800.0e6,
            mean_photon_number=0.0125,
            bell_state="psi_minus",
            wavelength_nm=810.0,
        ),
        channel=arm_b,
        detector=det_b,
        arm_a_channel=arm_a,
        arm_b_channel=arm_b,
        arm_a_detector=det_a,
        arm_b_detector=det_b,
        timing=TimingSpec(jitter_std_s=200e-12, coincidence_window_s=1.25e-9),
        pulses=pulses,
        seed=seed,
        execution_engine=execution_engine,
        use_aer_noise=True,
    )


def yin_2017_micius_1203km(
    *,
    slant_a_km: float = 800.0,
    slant_b_km: float = 940.0,
    duration_s: float = 1059.0,
    seed: int = 2017,
    execution_engine: str = "count_space_qiskit",
    onboard_source_fidelity: float = 0.907,
) -> LinkScenario:
    """Yin et al., Science 356, 1140 (2017): Micius 1,203 km LEO dual-arm downlink.

    Intrinsic polarization depolarization is derived in closed form from the
    reported on-orbit PPKTP Sagnac Bell-state fidelity ``F0 = 0.907 +/- 0.007``
    via ``p_tot = 4*(1 - F0)/3 = 0.124`` split symmetrically across both arms
    (``p_arm = 1 - sqrt(1 - p_tot) = 0.064051``), with zero misalignment knob.
    """

    zenith_a = spherical_earth_zenith_deg(slant_a_km, altitude_km=500.0)
    zenith_b = spherical_earth_zenith_deg(slant_b_km, altitude_km=500.0)
    p_arm = per_arm_depol(werner_depol_from_fidelity(onboard_source_fidelity))
    arm_a = ChannelSpec(
        medium="satellite",
        distance_km=slant_a_km,
        wavelength_nm=810.0,
        transmitter_aperture_m=0.30,
        receiver_aperture_m=1.20,
        beam_divergence_rad=10e-6,
        beam_profile="gaussian_tem00",
        atmospheric_extinction_db_km=0.35,
        atmospheric_scale_height_km=8.0,
        zenith_angle_deg=zenith_a,
        fixed_loss_db=11.1,
        scintillation_sigma=0.25,
        pointing_jitter_rad=0.6e-6,
        depolarizing_prob=p_arm,
        optical_misalignment_error=0.0,
        background_rate_hz=800.0,
    )
    arm_b = ChannelSpec(
        medium="satellite",
        distance_km=slant_b_km,
        wavelength_nm=810.0,
        transmitter_aperture_m=0.18,
        receiver_aperture_m=1.80,
        beam_divergence_rad=10e-6,
        beam_profile="gaussian_tem00",
        atmospheric_extinction_db_km=0.35,
        atmospheric_scale_height_km=8.0,
        zenith_angle_deg=zenith_b,
        fixed_loss_db=12.1,
        scintillation_sigma=0.25,
        pointing_jitter_rad=0.6e-6,
        depolarizing_prob=p_arm,
        optical_misalignment_error=0.0,
        background_rate_hz=1200.0,
    )
    det_a = DetectorSpec(
        architecture="dual_active_pbs",
        efficiency=0.50,
        receiver_insertion_loss_db=1.0,
        dark_count_rate_hz=200.0,
        gating_window_s=2.5e-9,
        dead_time_s=50e-9,
    )
    det_b = DetectorSpec(
        architecture="dual_active_pbs",
        efficiency=0.50,
        receiver_insertion_loss_db=1.0,
        dark_count_rate_hz=200.0,
        gating_window_s=2.5e-9,
        dead_time_s=50e-9,
    )
    rep_rate_hz = 5.9e6
    pulses = max(4, int(round(duration_s * rep_rate_hz)))
    return LinkScenario(
        name="yin_2017_micius_1203km",
        mode="dual_arm_entanglement",
        source=SourceSpec(
            kind="spdc_entangled_pair",
            repetition_rate_hz=rep_rate_hz,
            mean_photon_number=None,
            emission_probability=1.0,
            bell_state="psi_minus",
            wavelength_nm=810.0,
        ),
        channel=arm_a,
        detector=det_a,
        arm_a_channel=arm_a,
        arm_b_channel=arm_b,
        arm_a_detector=det_a,
        arm_b_detector=det_b,
        timing=TimingSpec(jitter_std_s=250e-12, coincidence_window_s=2.5e-9),
        pulses=pulses,
        seed=seed,
        execution_engine=execution_engine,
        use_aer_noise=True,
    )


def get_experimental_benchmarks() -> dict[str, ExperimentalBenchmark]:
    """Return all curated experimental optical link benchmarks with reference bounds."""

    return {
        "inagaki_2013_300km_fiber": ExperimentalBenchmark(
            name="inagaki_2013_300km_fiber",
            citation="Inagaki et al., Optics Express 21, 23241 (2013)",
            doi="10.1364/OE.21.023241",
            summary=(
                "Symmetric 150+150 km DSF fiber entanglement distribution with "
                "2 GHz PPLN SPDC (mu=0.10) and low-noise SSPDs."
            ),
            scenario=inagaki_2013_300km_fiber(),
            reference_metrics={
                "two_arm_channel_loss_db": 64.0,
                "visibility": 0.84,
                "chsh_s": 2.41,
                "chsh_se_published": 0.14,
            },
            validation_bounds={
                "total_two_arm_loss_db": (61.0, 66.0),
                "visibility": (0.78, 0.90),
                "chsh_s": (2.20, 2.60),
            },
        ),
        "hubel_2007_100km_fiber": ExperimentalBenchmark(
            name="hubel_2007_100km_fiber",
            citation="Hubel et al., Optics Express 15, 7853 (2007)",
            doi="10.1364/OE.15.007853",
            summary=(
                "Asymmetric 810 nm local Si-APD herald + 100 km 1550 nm telecom "
                "fiber arm with InGaAs SPAD reproducing raw visibility without "
                "dark-count subtraction."
            ),
            scenario=hubel_2007_100km_fiber(),
            reference_metrics={
                "arm_b_loss_db": 22.0,
                "visibility_raw": 0.89,
            },
            validation_bounds={
                "visibility": (0.84, 0.94),
                "chsh_s": (2.38, 2.68),
            },
        ),
        "fedrizzi_2009_tenerife_144km": ExperimentalBenchmark(
            name="fedrizzi_2009_tenerife_144km",
            citation="Fedrizzi et al., Nature Physics 5, 389 (2009)",
            doi="10.1038/nphys1255",
            summary=(
                "144 km turbulent horizontal free-space link (La Palma to ESA "
                "Tenerife OGS) at 810 nm with 64 dB total two-arm attenuation."
            ),
            scenario=fedrizzi_2009_tenerife_144km(),
            reference_metrics={
                "total_end_to_end_loss_db": 64.0,
                "chsh_s": 2.612,
                "chsh_se_published": 0.114,
            },
            validation_bounds={
                "chsh_s": (2.40, 2.75),
                "visibility": (0.85, 0.96),
            },
        ),
        "yin_2017_micius_1203km": ExperimentalBenchmark(
            name="yin_2017_micius_1203km",
            citation="Yin et al., Science 356, 1140 (2017)",
            doi="10.1126/science.aan3211",
            summary=(
                "Micius 500 km LEO satellite dual-arm entanglement downlink to "
                "Delingha (1.2 m) and Lijiang (1.8 m) over 1,203 km separation."
            ),
            scenario=yin_2017_micius_1203km(),
            reference_metrics={
                "two_arm_loss_db_range": [64.0, 82.0],
                "coincidence_rate_hz": 1.1,
                "state_fidelity": 0.869,
                "chsh_s": 2.37,
                "chsh_se_published": 0.09,
            },
            validation_bounds={
                "coincidence_rate_hz": (0.5, 2.0),
                "state_fidelity": (0.80, 0.94),
                "chsh_s": (2.18, 2.58),
            },
        ),
    }


def list_presets() -> tuple[str, ...]:
    """Return sorted names of all curated experimental link presets."""

    return tuple(sorted(get_experimental_benchmarks().keys()))


def load_preset(
    name: str,
    *,
    pulses: int | None = None,
    seed: int | None = None,
    execution_engine: str | None = None,
) -> LinkScenario:
    """Load a curated experimental link scenario with optional overrides."""

    benchmarks = get_experimental_benchmarks()
    key = name.strip().lower()
    if key not in benchmarks:
        raise KeyError(
            f"Unknown preset {name!r}; available presets: {sorted(benchmarks)}",
        )
    scenario = benchmarks[key].scenario
    updates: dict[str, Any] = {}
    if pulses is not None:
        updates["pulses"] = pulses
    if seed is not None:
        updates["seed"] = seed
    if execution_engine is not None:
        updates["execution_engine"] = execution_engine
    return replace(scenario, **updates) if updates else scenario
