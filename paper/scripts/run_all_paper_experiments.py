"""Reproducible publication benchmark and dataset generator for qiskit-qlink.

Generates deterministic JSON + CSV datasets for Campaigns A, B, C, and D plus
the consolidated SHA-256 provenance manifest ``paper_results_summary.json``
under ``paper/data/``.

Usage:
    uv run --no-sync python paper/scripts/run_all_paper_experiments.py --campaign A
    uv run --no-sync python paper/scripts/run_all_paper_experiments.py --campaign B
    uv run --no-sync python paper/scripts/run_all_paper_experiments.py --campaign C
    uv run --no-sync python paper/scripts/run_all_paper_experiments.py --campaign D
    uv run --no-sync python paper/scripts/run_all_paper_experiments.py --campaign all
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import platform
import random
import sys
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import qiskit  # noqa: E402

from qiskit_qlink import (  # noqa: E402
    ChannelSpec,
    DetectorSpec,
    LinkScenario,
    SourceSpec,
    build_optical_channel,
    fedrizzi_2009_tenerife_144km,
    hubel_2007_100km_fiber,
    inagaki_2013_300km_fiber,
    inspect_quantum_link,
    simulate_entanglement_link,
    simulate_polarized_link,
    yin_2017_micius_1203km,
)
from qiskit_qlink.channels import (  # noqa: E402
    FreeSpaceChannel,
    SatelliteChannel,
    SpaceChannel,
)
from qiskit_qlink.detectors import (  # noqa: E402
    SquashingReceiver,
    ThresholdDetector,
)
from qiskit_qlink.statistics import t_interval  # noqa: E402

DATA_DIR = REPO_ROOT / "paper" / "data"


# ---------------------------------------------------------------------------
# Generic numeric, JSON, CSV, and provenance helpers
# ---------------------------------------------------------------------------


def _qiskit_aer_version() -> str:
    try:
        import qiskit_aer  # type: ignore[import-not-found]

        return str(qiskit_aer.__version__)
    except Exception:
        return "unavailable"


def _assert_finite_tree(value: Any, path: str = "root") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
    elif isinstance(value, Mapping):
        for k, v in value.items():
            _assert_finite_tree(v, f"{path}.{k}")
    elif isinstance(value, list | tuple):
        for idx, item in enumerate(value):
            _assert_finite_tree(item, f"{path}[{idx}]")


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    _assert_finite_tree(payload, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8", newline="\n")
        return path
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            _assert_finite_tree(row, path.name)
            writer.writerow(row)
    return path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _mean_std_ci95(values: Sequence[float]) -> dict[str, float | int | None]:
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "ci95_low": None,
            "ci95_high": None,
            "ci95_half_width": None,
        }
    mean = math.fsum(values) / n
    if n == 1:
        return {
            "n": 1,
            "mean": mean,
            "std": 0.0,
            "ci95_low": None,
            "ci95_high": None,
            "ci95_half_width": None,
        }
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(max(0.0, var))
    ci = t_interval(values, level=0.95)
    hw = (
        0.5 * (ci.upper - ci.lower)
        if ci.lower is not None and ci.upper is not None
        else None
    )
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_low": ci.lower,
        "ci95_high": ci.upper,
        "ci95_half_width": hw,
    }


def _provenance_header(campaign: str, elapsed_s: float) -> dict[str, Any]:
    return {
        "package": "qiskit-qlink",
        "campaign": campaign,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "qiskit_version": qiskit.__version__,
        "qiskit_aer_version": _qiskit_aer_version(),
        "numpy_version": np.__version__,
        "elapsed_wall_s": elapsed_s,
    }


# ---------------------------------------------------------------------------
# CAMPAIGN A: Internal Analytical Verification & Qiskit Tomography
# ---------------------------------------------------------------------------


def run_campaign_a() -> dict[str, Any]:
    t0 = time.perf_counter()

    # A1: Multi-photon PBS splitting & same-port dark-count coincidence
    eta_a1 = 0.80
    trials_a1 = 40_000
    a1_rows: list[dict[str, Any]] = []
    for k_photons in (1, 2, 3, 4, 5):
        rng_d = random.Random(10_000 + k_photons)
        rng_q = random.Random(20_000 + k_photons)
        rng_s = random.Random(30_000 + k_photons)

        dual_rx = SquashingReceiver(
            receiver_architecture="dual_active",
            efficiency=eta_a1,
            dark_count_rate_hz=0.0,
            double_click_policy="random",
        )
        quad_rx = SquashingReceiver(
            receiver_architecture="quad_passive",
            efficiency=eta_a1,
            dark_count_rate_hz=0.0,
            double_click_policy="random",
        )
        single_rx = ThresholdDetector(
            efficiency=eta_a1,
            dark_count_rate_hz=0.0,
            double_click_policy="random",
        )

        dc_dual = 0
        dc_quad = 0
        dc_single = 0
        for _ in range(trials_a1):
            if dual_rx.detect_fast(
                signal_present=True,
                signal_photon_number=k_photons,
                p_bit1=0.5,
                basis="Z",
                rng=rng_d,
            ).double_click:
                dc_dual += 1
            if quad_rx.detect_fast(
                signal_present=True,
                signal_photon_number=k_photons,
                p_bit1_z=0.5,
                p_bit1_x=0.5,
                rng=rng_q,
            ).double_click:
                dc_quad += 1
            if single_rx.detect_fast(
                signal_present=True,
                signal_photon_number=k_photons,
                measured_bit=0,
                rng=rng_s,
            ).double_click:
                dc_single += 1

        emp_dual = dc_dual / trials_a1
        emp_quad = dc_quad / trials_a1
        emp_single = dc_single / trials_a1
        th_dual = (
            1.0 - 2.0 * (1.0 - 0.5 * eta_a1) ** k_photons + (1.0 - eta_a1) ** k_photons
        )
        th_quad = (
            1.0
            - 4.0 * (1.0 - 0.75 * eta_a1) ** k_photons
            + 3.0 * (1.0 - eta_a1) ** k_photons
        )

        a1_rows.append(
            {
                "surviving_photons_k": k_photons,
                "detector_efficiency": eta_a1,
                "trials": trials_a1,
                "dual_active_empirical": emp_dual,
                "dual_active_analytical": th_dual,
                "dual_active_abs_error": abs(emp_dual - th_dual),
                "quad_passive_empirical": emp_quad,
                "quad_passive_analytical": th_quad,
                "quad_passive_abs_error": abs(emp_quad - th_quad),
                "single_threshold_empirical": emp_single,
                "single_threshold_analytical": 0.0,
            },
        )

    # Single-photon dark-count discard anomaly: K=1, eta=0.90, p_d=0.05
    eta_anom = 0.90
    p_d_anom = 0.05
    gate_anom = 1e-9
    dark_rate_total = -math.log1p(-p_d_anom) / gate_anom
    dark_rate_per_det = -math.log1p(-0.5 * p_d_anom) / gate_anom
    rng_anom_s = random.Random(41_001)
    rng_anom_d = random.Random(41_002)
    single_anom = ThresholdDetector(
        efficiency=eta_anom,
        dark_count_rate_hz=dark_rate_total,
        gate_width_s=gate_anom,
        double_click_policy="discard",
    )
    dual_anom = SquashingReceiver(
        receiver_architecture="dual_active",
        efficiency=eta_anom,
        dark_count_rate_hz=dark_rate_per_det,
        gate_width_s=gate_anom,
        double_click_policy="discard",
    )
    dc_anom_single = 0
    dc_anom_dual = 0
    for _ in range(trials_a1):
        if single_anom.detect_fast(
            signal_present=True,
            signal_photon_number=1,
            measured_bit=0,
            rng=rng_anom_s,
        ).double_click:
            dc_anom_single += 1
        if dual_anom.detect_fast(
            signal_present=True,
            signal_photon_number=1,
            p_bit1=0.0,
            basis="Z",
            rng=rng_anom_d,
        ).double_click:
            dc_anom_dual += 1
    a1_dark_anomaly = {
        "surviving_photons_k": 1,
        "detector_efficiency": eta_anom,
        "arm_dark_prob": p_d_anom,
        "trials": trials_a1,
        "single_threshold_discard_rate": dc_anom_single / trials_a1,
        "single_threshold_analytical": eta_anom * p_d_anom,
        "dual_active_pbs_discard_rate": dc_anom_dual / trials_a1,
        "dual_active_pbs_analytical": eta_anom * (0.5 * p_d_anom),
        "false_discard_overestimate_factor": (dc_anom_single / max(1, dc_anom_dual)),
    }

    # A2: Non-Markovian SPAD dead-time saturation & afterpulsing memory
    flux_grid = (
        1e4,
        3e4,
        1e5,
        3e5,
        1e6,
        3e6,
        1e7,
        3e7,
        1e8,
    )
    a2_rows: list[dict[str, Any]] = []
    n_arrivals = 25_000
    for dead_ns in (50.0, 500.0):
        tau_dead = dead_ns * 1e-9
        for p_ap in (0.0, 0.05, 0.12):
            tau_ap = 200e-9
            for r_inc in flux_grid:
                rng_a2 = random.Random(
                    50_000
                    + int(dead_ns) * 100
                    + int(round(p_ap * 1000))
                    + int(math.log10(r_inc) * 10),
                )
                det = ThresholdDetector(
                    efficiency=1.0,
                    dark_count_rate_hz=0.0,
                    gate_width_s=1e-9,
                    dead_time_s=tau_dead,
                    afterpulse_probability=p_ap,
                    afterpulse_tau_s=tau_ap,
                )
                t_cur = 0.0
                detected = 0
                blocked = 0
                afterpulses = 0
                # Simulate Poisson arrivals and recovery probes for afterpulses.
                for _ in range(n_arrivals):
                    dt_arr = rng_a2.expovariate(r_inc)
                    t_cur += dt_arr
                    # Check post-dead-time afterpulse before next photon arrival.
                    if p_ap > 0.0 and det._last_detection_time_s is not None:
                        t_rec = det._last_detection_time_s + tau_dead
                        if t_rec < t_cur:
                            res_ap = det.detect_fast(
                                signal_present=False,
                                signal_photon_number=0,
                                measured_bit=None,
                                rng=rng_a2,
                                time_s=t_rec,
                            )
                            if res_ap.afterpulse:
                                detected += 1
                                afterpulses += 1
                    res = det.detect_fast(
                        signal_present=True,
                        signal_photon_number=1,
                        measured_bit=0,
                        rng=rng_a2,
                        time_s=t_cur,
                    )
                    if res.blocked_by_dead_time:
                        blocked += 1
                    elif res.detected:
                        detected += 1

                r_det_mc = detected / max(t_cur, 1e-30)
                r_det_renewal = r_inc / (1.0 + r_inc * tau_dead)
                rel_err_renewal = (
                    abs(r_det_mc - r_det_renewal) / r_det_renewal
                    if p_ap == 0.0 and r_det_renewal > 0.0
                    else None
                )
                a2_rows.append(
                    {
                        "incident_flux_hz": r_inc,
                        "dead_time_ns": dead_ns,
                        "afterpulse_prob": p_ap,
                        "afterpulse_decay_ns": 200.0,
                        "detected_rate_mc_hz": r_det_mc,
                        "renewal_theory_rate_hz": r_det_renewal,
                        "renewal_relative_error": rel_err_renewal,
                        "blocked_fraction": blocked / n_arrivals,
                        "afterpulse_count": afterpulses,
                        "afterpulse_fraction": afterpulses / max(1, detected),
                    },
                )

    # Rapid pulse-train optical error inflation from afterpulsing (50 MHz, 10 dB loss)
    a2_pulse_train_errors: list[dict[str, Any]] = []
    for p_ap in (0.0, 0.05, 0.12):
        scen = LinkScenario(
            mode="polarized_pulse",
            source=SourceSpec(
                kind="single_photon",
                repetition_rate_hz=50e6,
                emission_probability=1.0,
            ),
            channel=ChannelSpec(
                medium="fiber", distance_km=50.0, attenuation_db_km=0.2
            ),
            detector=DetectorSpec(
                architecture="single_threshold",
                efficiency=0.50,
                dark_count_rate_hz=100.0,
                gating_window_s=1e-9,
                dead_time_s=50e-9,
                afterpulse_prob=p_ap,
                afterpulse_decay_s=200e-9,
            ),
            pulses=30_000,
            seed=60_000 + int(round(p_ap * 100)),
            execution_engine="statevector_qiskit",
            use_aer_noise=False,
        )
        res = simulate_polarized_link(scen)
        a2_pulse_train_errors.append(
            {
                "afterpulse_prob": p_ap,
                "detected_count": res.detected_count,
                "afterpulse_count": res.afterpulse_count,
                "afterpulse_fraction": res.afterpulse_fraction,
                "optical_error_rate": res.optical_error_rate,
                "dead_time_suppressed_fraction": res.dead_time_suppressed_fraction,
            },
        )

    # A3: Fractional link composition & Qiskit density-matrix state tomography
    fiber_40km = ChannelSpec(
        medium="fiber",
        distance_km=40.0,
        attenuation_db_km=0.20,
        fixed_loss_db=1.0,
        pmd_ps_sqrt_km=0.5,
        pdl_db=3.0,
        depolarizing_prob=0.08,
        phase_damping_prob=0.06,
    )
    mono_eta = build_optical_channel(fiber_40km).transmittance()
    mono_insp = inspect_quantum_link(
        LinkScenario(
            mode="polarized_pulse",
            channel=fiber_40km,
            pulses=64,
            seed=70_000,
            execution_engine="statevector_qiskit",
        ),
    )
    mono_plus = next(s for s in mono_insp["states"] if s["label"] == "|+>")
    a3_rows: list[dict[str, Any]] = []
    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        seg_a, seg_b = fiber_40km.split(frac)
        eta_a = build_optical_channel(seg_a).transmittance()
        eta_b = build_optical_channel(seg_b).transmittance()
        insp = inspect_quantum_link(
            LinkScenario(
                mode="polarized_pulse",
                channel=fiber_40km,
                split_fraction=frac,
                pulses=64,
                seed=70_000,
                execution_engine="statevector_qiskit",
            ),
        )
        st_plus = next(s for s in insp["states"] if s["label"] == "|+>")
        a3_rows.append(
            {
                "split_fraction": frac,
                "seg_a_distance_km": seg_a.distance_km,
                "seg_b_distance_km": seg_b.distance_km,
                "seg_a_depolarizing_prob": seg_a.depolarizing_prob,
                "seg_b_depolarizing_prob": seg_b.depolarizing_prob,
                "seg_a_phase_damping_prob": seg_a.phase_damping_prob,
                "seg_b_phase_damping_prob": seg_b.phase_damping_prob,
                "transmittance_product": eta_a * eta_b,
                "transmittance_monolithic": mono_eta,
                "transmittance_abs_error": abs(eta_a * eta_b - mono_eta),
                "pdl_sum_db": seg_a.pdl_db + seg_b.pdl_db,
                "plus_state_fidelity": st_plus["state_fidelity"],
                "plus_state_fidelity_abs_error": abs(
                    st_plus["state_fidelity"] - mono_plus["state_fidelity"],
                ),
                "plus_state_purity": st_plus["purity_after"],
                "plus_state_purity_abs_error": abs(
                    st_plus["purity_after"] - mono_plus["purity_after"],
                ),
                "plus_bloch_x": st_plus["bloch_after"][0],
                "plus_bloch_y": st_plus["bloch_after"][1],
                "plus_bloch_z": st_plus["bloch_after"][2],
            },
        )

    # A4: Two-qubit Werner decoherence & 100-seed Delta-method CHSH CI coverage
    p_grid = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 1.0 - 1.0 / math.sqrt(2.0), 0.35)
    werner_seeds = (8001, 8002, 8003, 8004, 8005)
    a4_rows: list[dict[str, Any]] = []
    for p_dep in p_grid:
        s_vals: list[float] = []
        v_vals: list[float] = []
        f_vals: list[float] = []
        se_vals: list[float] = []
        cert_count = 0
        for sd in werner_seeds:
            scen = LinkScenario(
                mode="dual_arm_entanglement",
                source=SourceSpec(kind="spdc_entangled_pair", bell_state="psi_minus"),
                arm_a_channel=ChannelSpec(medium="ideal"),
                arm_b_channel=ChannelSpec(medium="ideal", depolarizing_prob=p_dep),
                arm_a_detector=DetectorSpec(efficiency=1.0, dark_count_rate_hz=0.0),
                arm_b_detector=DetectorSpec(efficiency=1.0, dark_count_rate_hz=0.0),
                pulses=8_000,
                seed=sd,
                execution_engine="grouped_qiskit",
                use_aer_noise=True,
            )
            res = simulate_entanglement_link(scen)
            assert (
                res.chsh_s is not None
                and res.visibility is not None
                and res.state_fidelity is not None
            )
            s_vals.append(res.chsh_s)
            v_vals.append(res.visibility)
            f_vals.append(res.state_fidelity)
            if res.chsh_se is not None:
                se_vals.append(res.chsh_se)
            if res.bell_violation_certified:
                cert_count += 1

        s_stat = _mean_std_ci95(s_vals)
        v_stat = _mean_std_ci95(v_vals)
        f_stat = _mean_std_ci95(f_vals)
        s_th = 2.0 * math.sqrt(2.0) * (1.0 - p_dep)
        v_th = 1.0 - p_dep
        f_th = 1.0 - 0.75 * p_dep
        a4_rows.append(
            {
                "depolarizing_prob": p_dep,
                "seeds": len(werner_seeds),
                "pairs_per_seed": 8_000,
                "chsh_s_mean": s_stat["mean"],
                "chsh_s_std": s_stat["std"],
                "chsh_s_ci95_hw": s_stat["ci95_half_width"],
                "chsh_s_analytical": s_th,
                "chsh_s_abs_error": abs(float(s_stat["mean"]) - s_th),
                "visibility_mean": v_stat["mean"],
                "visibility_analytical": v_th,
                "fidelity_mean": f_stat["mean"],
                "fidelity_analytical": f_th,
                "mean_delta_se": math.fsum(se_vals) / len(se_vals),
                "certified_fraction": cert_count / len(werner_seeds),
            },
        )

    # 100-seed empirical 95% Delta-method CI coverage test at p_depol = 0.15
    p_cov = 0.15
    s_true_cov = 2.0 * math.sqrt(2.0) * (1.0 - p_cov)
    cov_hits = 0
    cov_s_vals: list[float] = []
    cov_se_vals: list[float] = []
    for idx in range(100):
        scen = LinkScenario(
            mode="dual_arm_entanglement",
            source=SourceSpec(kind="spdc_entangled_pair", bell_state="psi_minus"),
            arm_a_channel=ChannelSpec(medium="ideal"),
            arm_b_channel=ChannelSpec(medium="ideal", depolarizing_prob=p_cov),
            arm_a_detector=DetectorSpec(efficiency=1.0, dark_count_rate_hz=0.0),
            arm_b_detector=DetectorSpec(efficiency=1.0, dark_count_rate_hz=0.0),
            pulses=8_000,
            seed=90_000 + idx,
            execution_engine="statevector_qiskit",
            use_aer_noise=True,
        )
        res = simulate_entanglement_link(scen)
        assert res.chsh_s is not None and res.chsh_se is not None
        lo, hi = res.chsh_ci_95
        assert lo is not None and hi is not None
        cov_s_vals.append(res.chsh_s)
        cov_se_vals.append(res.chsh_se)
        if lo <= s_true_cov <= hi:
            cov_hits += 1

    cov_stat = _mean_std_ci95(cov_s_vals)
    a4_coverage = {
        "depolarizing_prob": p_cov,
        "true_chsh_s": s_true_cov,
        "seeds": 100,
        "pairs_per_seed": 8_000,
        "empirical_coverage_95": cov_hits / 100.0,
        "covered_count": cov_hits,
        "mean_chsh_s": cov_stat["mean"],
        "empirical_sd_chsh_s": cov_stat["std"],
        "mean_analytical_delta_se": math.fsum(cov_se_vals) / len(cov_se_vals),
        "chsh_nonlocality_threshold_p": 1.0 - 1.0 / math.sqrt(2.0),
        "werner_entanglement_threshold_p": 2.0 / 3.0,
    }

    elapsed_s = time.perf_counter() - t0
    payload = {
        "provenance": _provenance_header("A", elapsed_s),
        "a1_pbs_multiphoton_splitting": a1_rows,
        "a1_single_photon_dark_discard_anomaly": a1_dark_anomaly,
        "a2_deadtime_afterpulse_saturation": a2_rows,
        "a2_pulse_train_afterpulse_error_inflation": a2_pulse_train_errors,
        "a3_fractional_link_composition": a3_rows,
        "a4_werner_decoherence_sweep": a4_rows,
        "a4_delta_method_100seed_coverage": a4_coverage,
    }

    _write_json(DATA_DIR / "campaign_a_internal.json", payload)
    _write_csv(DATA_DIR / "campaign_a1_pbs_splitting.csv", a1_rows)
    _write_csv(DATA_DIR / "campaign_a2_deadtime_afterpulse.csv", a2_rows)
    _write_csv(DATA_DIR / "campaign_a3_fractional_split.csv", a3_rows)
    _write_csv(DATA_DIR / "campaign_a4_werner_chsh.csv", a4_rows)
    return payload


# ---------------------------------------------------------------------------
# CAMPAIGN B: Zero-Fit Fiber & Turbulent Free-Space Experimental Validations
# ---------------------------------------------------------------------------


def run_campaign_b() -> dict[str, Any]:
    t0 = time.perf_counter()

    # B1: Symmetric fiber distance sweep L in [20, 360] km across mu values.
    inagaki_base = inagaki_2013_300km_fiber()
    b1_sweep_rows: list[dict[str, Any]] = []
    distance_grid = (20.0, 60.0, 100.0, 140.0, 180.0, 220.0, 260.0, 300.0, 330.0, 360.0)
    mu_grid = (0.02, 0.05, 0.10, 0.20)
    for mu in mu_grid:
        for total_l_km in distance_grid:
            half_l = 0.5 * total_l_km
            # Scale pulse count smoothly so even 360 km collects strong statistics
            pulses = 2_000_000_000_000 if total_l_km >= 260.0 else 40_000_000_000
            arm_a = replace(inagaki_base.effective_arm_a_channel, distance_km=half_l)
            arm_b = replace(inagaki_base.effective_arm_b_channel, distance_km=half_l)
            scen = replace(
                inagaki_base,
                source=replace(inagaki_base.source, mean_photon_number=mu),
                arm_a_channel=arm_a,
                arm_b_channel=arm_b,
                pulses=pulses,
                seed=21_000 + int(mu * 1000) + int(total_l_km),
            )
            res = simulate_entanglement_link(scen)
            v0 = (1.0 - arm_a.depolarizing_prob) * (1.0 - arm_b.depolarizing_prob)
            b1_sweep_rows.append(
                {
                    "total_distance_km": total_l_km,
                    "arm_distance_km": half_l,
                    "mean_pair_number_mu": mu,
                    "two_arm_channel_loss_db": res.total_two_arm_loss_db,
                    "coincidence_count": res.coincidence_count,
                    "coincidence_rate_hz": res.coincidence_rate_hz,
                    "car": res.car,
                    "expected_car": res.diagnostics["expected_car_baseline"],
                    "visibility": res.visibility,
                    "multipair_visibility_ceiling": v0 / (1.0 + mu),
                    "state_fidelity": res.state_fidelity,
                    "chsh_s": res.chsh_s,
                    "chsh_se": res.chsh_se,
                    "bell_violation_certified": res.bell_violation_certified,
                },
            )

    # Asymmetric InGaAs-SPAD dark-count CAR rollover sweep (Hubel 2007 platform)
    hubel_base = hubel_2007_100km_fiber()
    b1_hubel_rollover_rows: list[dict[str, Any]] = []
    for l_km in (20.0, 50.0, 80.0, 100.0, 120.0, 140.0, 160.0, 180.0, 200.0):
        arm_b = replace(hubel_base.effective_arm_b_channel, distance_km=l_km)
        pulses = 40_000_000_000 if l_km >= 140.0 else 20_000_000_000
        scen = replace(
            hubel_base,
            arm_b_channel=arm_b,
            pulses=pulses,
            seed=22_000 + int(l_km),
        )
        res = simulate_entanglement_link(scen)
        b1_hubel_rollover_rows.append(
            {
                "arm_b_distance_km": l_km,
                "two_arm_channel_loss_db": res.total_two_arm_loss_db,
                "coincidence_count": res.coincidence_count,
                "coincidence_rate_hz": res.coincidence_rate_hz,
                "car": res.car,
                "expected_car": res.diagnostics["expected_car_baseline"],
                "visibility": res.visibility,
                "chsh_s": res.chsh_s,
                "chsh_se": res.chsh_se,
                "bell_violation_certified": res.bell_violation_certified,
            },
        )

    # Multi-seed (10 seeds) operating points: Inagaki (300 km) & Hubel (100 km).
    inagaki_seeds = tuple(20_130 + i for i in range(10))
    inagaki_v: list[float] = []
    inagaki_s: list[float] = []
    inagaki_car: list[float] = []
    inagaki_rc: list[float] = []
    for sd in inagaki_seeds:
        res = simulate_entanglement_link(inagaki_2013_300km_fiber(seed=sd))
        assert (
            res.visibility is not None
            and res.chsh_s is not None
            and res.car is not None
        )
        inagaki_v.append(res.visibility)
        inagaki_s.append(res.chsh_s)
        inagaki_car.append(res.car)
        inagaki_rc.append(res.coincidence_rate_hz)

    hubel_seeds = tuple(20_070 + i for i in range(10))
    hubel_v: list[float] = []
    hubel_s: list[float] = []
    hubel_car: list[float] = []
    for sd in hubel_seeds:
        res = simulate_entanglement_link(hubel_2007_100km_fiber(seed=sd))
        assert (
            res.visibility is not None
            and res.chsh_s is not None
            and res.car is not None
        )
        hubel_v.append(res.visibility)
        hubel_s.append(res.chsh_s)
        hubel_car.append(res.car)

    # B2: 144 km Canary Islands turbulent free-space link (Fedrizzi 2009).
    fed_base = fedrizzi_2009_tenerife_144km()
    fed_base_res = simulate_entanglement_link(fed_base)
    base_e2e_db = float(fed_base_res.diagnostics["total_end_to_end_loss_db"])
    base_fixed_b = fed_base.effective_arm_b_channel.fixed_loss_db
    base_fixed_a = fed_base.effective_arm_a_channel.fixed_loss_db

    b2_sweep_rows: list[dict[str, Any]] = []
    for target_loss_db in (
        36.0,
        42.0,
        48.0,
        54.0,
        58.0,
        61.0,
        64.0,
        67.0,
        70.0,
        73.0,
        76.0,
    ):
        delta_db = target_loss_db - base_e2e_db
        # Shift Arm B fixed loss budget (overflow onto Arm A if negative).
        new_fixed_b = base_fixed_b + delta_db
        new_fixed_a = base_fixed_a
        if new_fixed_b < 0.0:
            new_fixed_a = max(0.0, base_fixed_a + new_fixed_b)
            new_fixed_b = 0.0
        pulses = 2_000_000_000_000 if target_loss_db >= 70.0 else 320_000_000_000
        for regime, sc_sigma, pj_rad in (
            ("turbulent_fading", 0.35, 2.5e-6),
            ("static_no_turbulence", 0.0, 0.0),
        ):
            arm_a = replace(fed_base.effective_arm_a_channel, fixed_loss_db=new_fixed_a)
            arm_b = replace(
                fed_base.effective_arm_b_channel,
                fixed_loss_db=new_fixed_b,
                scintillation_sigma=sc_sigma,
                pointing_jitter_rad=pj_rad,
            )
            scen = replace(
                fed_base,
                arm_a_channel=arm_a,
                arm_b_channel=arm_b,
                pulses=pulses,
                seed=24_000
                + int(target_loss_db * 10)
                + (1 if regime == "turbulent_fading" else 0),
            )
            res = simulate_entanglement_link(scen)
            b2_sweep_rows.append(
                {
                    "target_total_loss_db": target_loss_db,
                    "regime": regime,
                    "actual_end_to_end_loss_db": res.diagnostics[
                        "total_end_to_end_loss_db"
                    ],
                    "faded_channel_loss_db": res.diagnostics[
                        "faded_two_arm_channel_loss_db"
                    ],
                    "coincidence_count": res.coincidence_count,
                    "coincidence_rate_hz": res.coincidence_rate_hz,
                    "car": res.car,
                    "visibility": res.visibility,
                    "state_fidelity": res.state_fidelity,
                    "chsh_s": res.chsh_s,
                    "chsh_se": res.chsh_se,
                    "bell_violation_certified": res.bell_violation_certified,
                },
            )

    fed_seeds = tuple(20_090 + i for i in range(10))
    fed_s: list[float] = []
    fed_v: list[float] = []
    fed_f: list[float] = []
    fed_rc: list[float] = []
    for sd in fed_seeds:
        res = simulate_entanglement_link(fedrizzi_2009_tenerife_144km(seed=sd))
        assert (
            res.chsh_s is not None
            and res.visibility is not None
            and res.state_fidelity is not None
        )
        fed_s.append(res.chsh_s)
        fed_v.append(res.visibility)
        fed_f.append(res.state_fidelity)
        fed_rc.append(res.coincidence_rate_hz)

    # B3: Parameter-sensitivity & zero-depolarization bound audit across all 4 presets.
    sens_seeds = (51_001, 51_002, 51_003, 51_004, 51_005)
    b3_sensitivity_rows: list[dict[str, Any]] = []

    def _run_sens_case(
        experiment: str,
        parameter: str,
        setting_label: str,
        builder,
    ) -> None:
        v_list: list[float] = []
        s_list: list[float] = []
        f_list: list[float] = []
        rc_list: list[float] = []
        for sd in sens_seeds:
            r_s = simulate_entanglement_link(builder(sd))
            assert (
                r_s.visibility is not None
                and r_s.chsh_s is not None
                and r_s.state_fidelity is not None
            )
            v_list.append(r_s.visibility)
            s_list.append(r_s.chsh_s)
            f_list.append(r_s.state_fidelity)
            rc_list.append(r_s.coincidence_rate_hz)
        v_st = _mean_std_ci95(v_list)
        s_st = _mean_std_ci95(s_list)
        f_st = _mean_std_ci95(f_list)
        rc_st = _mean_std_ci95(rc_list)
        b3_sensitivity_rows.append(
            {
                "experiment": experiment,
                "parameter": parameter,
                "setting": setting_label,
                "seeds": len(sens_seeds),
                "visibility_mean": v_st["mean"],
                "visibility_ci95_hw": v_st["ci95_half_width"],
                "chsh_s_mean": s_st["mean"],
                "chsh_s_ci95_hw": s_st["ci95_half_width"],
                "state_fidelity_mean": f_st["mean"],
                "state_fidelity_ci95_hw": f_st["ci95_half_width"],
                "coincidence_rate_hz_mean": rc_st["mean"],
                "bell_certified_all_seeds": all(s > 2.0 for s in s_list),
            },
        )

    for er_label, er_val in (
        ("18 dB", 18.0),
        ("20 dB (nominal)", 20.0),
        ("23 dB", 23.0),
        ("inf (ideal V0=1)", None),
    ):
        _run_sens_case(
            "inagaki_2013_300km",
            "plc_extinction_db",
            er_label,
            lambda sd, er=er_val: inagaki_2013_300km_fiber(
                seed=sd, plc_extinction_db=er
            ),
        )

    for neg_label, neg_val in (
        ("0.91", 0.91),
        ("0.93 (reported 100 km)", 0.93),
        ("0.95", 0.95),
        ("0.99 (local 0 km source)", 0.99),
    ):
        _run_sens_case(
            "hubel_2007_100km",
            "tomographic_negativity",
            neg_label,
            lambda sd, nv=neg_val: hubel_2007_100km_fiber(
                seed=sd, reported_negativity_100km=nv
            ),
        )

    for vopt_label, vopt_val in (
        ("0.93", 0.93),
        ("0.95 (reported nominal)", 0.95),
        ("0.97", 0.97),
    ):
        _run_sens_case(
            "fedrizzi_2009_144km",
            "optics_visibility",
            vopt_label,
            lambda sd, vo=vopt_val: fedrizzi_2009_tenerife_144km(
                seed=sd, optics_visibility=vo
            ),
        )

    for bg_label, bg_hz in (
        ("225 Hz (-50%)", 225.0),
        ("450 Hz (nominal)", 450.0),
        ("675 Hz (+50%)", 675.0),
    ):
        _run_sens_case(
            "fedrizzi_2009_144km",
            "background_rate_hz",
            bg_label,
            lambda sd, bg=bg_hz: replace(
                fedrizzi_2009_tenerife_144km(seed=sd),
                arm_b_channel=replace(
                    fedrizzi_2009_tenerife_144km(seed=sd).effective_arm_b_channel,
                    background_rate_hz=bg,
                ),
            ),
        )

    for f0_label, f0_val in (
        ("0.893 (-2sigma)", 0.893),
        ("0.907 (reported nominal)", 0.907),
        ("0.921 (+2sigma)", 0.921),
    ):
        _run_sens_case(
            "yin_2017_micius_1203km",
            "onboard_source_fidelity",
            f0_label,
            lambda sd, fv=f0_val: yin_2017_micius_1203km(
                seed=sd, onboard_source_fidelity=fv
            ),
        )

    for atm_label, atm_db_km in (
        ("0.28 dB/km (-20%)", 0.28),
        ("0.35 dB/km (nominal)", 0.35),
        ("0.42 dB/km (+20%)", 0.42),
    ):
        def _micius_atm(sd: int, alpha: float = atm_db_km) -> LinkScenario:
            base_m = yin_2017_micius_1203km(seed=sd)
            return replace(
                base_m,
                arm_a_channel=replace(
                    base_m.effective_arm_a_channel,
                    atmospheric_extinction_db_km=alpha,
                ),
                arm_b_channel=replace(
                    base_m.effective_arm_b_channel,
                    atmospheric_extinction_db_km=alpha,
                ),
            )

        _run_sens_case(
            "yin_2017_micius_1203km",
            "atmospheric_extinction_db_km",
            atm_label,
            _micius_atm,
        )

    elapsed_s = time.perf_counter() - t0
    payload = {
        "provenance": _provenance_header("B", elapsed_s),
        "b1_inagaki_2013_distance_mu_sweep": b1_sweep_rows,
        "b1_hubel_2007_dark_count_rollover_sweep": b1_hubel_rollover_rows,
        "b1_inagaki_2013_300km_operating_point": {
            "citation": "Inagaki et al., Optics Express 21, 23241 (2013)",
            "published_two_arm_channel_loss_db": 64.0,
            "published_visibility": 0.84,
            "published_chsh_s": 2.41,
            "published_chsh_se": 0.14,
            "simulated_two_arm_channel_loss_db": 64.0,
            "visibility": _mean_std_ci95(inagaki_v),
            "chsh_s": _mean_std_ci95(inagaki_s),
            "car": _mean_std_ci95(inagaki_car),
            "coincidence_rate_hz": _mean_std_ci95(inagaki_rc),
        },
        "b1_hubel_2007_100km_operating_point": {
            "citation": "Hubel et al., Optics Express 15, 7853 (2007)",
            "published_raw_visibility": 0.89,
            "visibility": _mean_std_ci95(hubel_v),
            "chsh_s": _mean_std_ci95(hubel_s),
            "car": _mean_std_ci95(hubel_car),
        },
        "b2_fedrizzi_2009_loss_sweep": b2_sweep_rows,
        "b2_fedrizzi_2009_64db_operating_point": {
            "citation": "Fedrizzi et al., Nature Physics 5, 389 (2009)",
            "published_total_loss_db": 64.0,
            "published_chsh_s": 2.612,
            "published_chsh_se": 0.114,
            "simulated_total_loss_db": base_e2e_db,
            "chsh_s": _mean_std_ci95(fed_s),
            "visibility": _mean_std_ci95(fed_v),
            "state_fidelity": _mean_std_ci95(fed_f),
            "coincidence_rate_hz": _mean_std_ci95(fed_rc),
        },
        "b3_parameter_sensitivity_audit": b3_sensitivity_rows,
    }

    _write_json(DATA_DIR / "campaign_b_fiber_freespace.json", payload)
    _write_csv(DATA_DIR / "campaign_b1_fiber_entanglement.csv", b1_sweep_rows)
    _write_csv(DATA_DIR / "campaign_b1_hubel_rollover.csv", b1_hubel_rollover_rows)
    _write_csv(DATA_DIR / "campaign_b2_freespace_tenerife.csv", b2_sweep_rows)
    _write_csv(DATA_DIR / "campaign_b3_sensitivity.csv", b3_sensitivity_rows)
    return payload


# ---------------------------------------------------------------------------
# CAMPAIGN C: Orbital LEO Dual-Arm Entanglement (Yin et al., Science 2017)
# ---------------------------------------------------------------------------


def run_campaign_c() -> dict[str, Any]:
    t0 = time.perf_counter()

    # Orbital pass epochs from near-zenith to low-elevation horizon
    pass_epochs = (
        ("near_zenith", 650.0, 850.0),
        ("high_elev", 720.0, 890.0),
        ("mid_pass_nominal", 800.0, 940.0),
        ("moderate_elev", 900.0, 1020.0),
        ("low_elev_1", 1000.0, 1110.0),
        ("low_elev_2", 1080.0, 1180.0),
        ("horizon_edge", 1150.0, 1250.0),
    )

    pass_rows: list[dict[str, Any]] = []
    for idx, (label, slant_a, slant_b) in enumerate(pass_epochs):
        scen = yin_2017_micius_1203km(
            slant_a_km=slant_a,
            slant_b_km=slant_b,
            duration_s=1059.0,
            seed=30_100 + idx,
        )
        res = simulate_entanglement_link(scen)
        ch_a = scen.effective_arm_a_channel
        ch_b = scen.effective_arm_b_channel
        det_loss_two_arm_db = -10.0 * math.log10(
            scen.effective_arm_a_detector.effective_efficiency
            * scen.effective_arm_b_detector.effective_efficiency,
        )

        # 1. Exact SatelliteChannel (Gaussian TEM00 + slant-path atmosphere)
        sat_a = SatelliteChannel(
            distance_km=ch_a.distance_km,
            wavelength_nm=ch_a.wavelength_nm,
            transmitter_aperture_m=ch_a.transmitter_aperture_m,
            receiver_aperture_m=ch_a.receiver_aperture_m,
            beam_divergence_rad=ch_a.beam_divergence_rad,
            fixed_loss_db=ch_a.fixed_loss_db,
            beam_profile="gaussian_tem00",
            atmospheric_extinction_db_km=ch_a.atmospheric_extinction_db_km,
            atmospheric_scale_height_km=ch_a.atmospheric_scale_height_km,
            zenith_angle_deg=ch_a.zenith_angle_deg,
        )
        sat_b = SatelliteChannel(
            distance_km=ch_b.distance_km,
            wavelength_nm=ch_b.wavelength_nm,
            transmitter_aperture_m=ch_b.transmitter_aperture_m,
            receiver_aperture_m=ch_b.receiver_aperture_m,
            beam_divergence_rad=ch_b.beam_divergence_rad,
            fixed_loss_db=ch_b.fixed_loss_db,
            beam_profile="gaussian_tem00",
            atmospheric_extinction_db_km=ch_b.atmospheric_extinction_db_km,
            atmospheric_scale_height_km=ch_b.atmospheric_scale_height_km,
            zenith_angle_deg=ch_b.zenith_angle_deg,
        )
        sat_e2e_db = sat_a.loss_db + sat_b.loss_db + det_loss_two_arm_db

        # 2. Legacy uniform-atmosphere FreeSpaceChannel (without underflow clamp)
        fs_a = FreeSpaceChannel(
            distance_km=ch_a.distance_km,
            wavelength_nm=ch_a.wavelength_nm,
            transmitter_aperture_m=ch_a.transmitter_aperture_m,
            receiver_aperture_m=ch_a.receiver_aperture_m,
            beam_divergence_rad=ch_a.beam_divergence_rad,
            fixed_loss_db=ch_a.fixed_loss_db,
            beam_profile="gaussian_tem00",
            atmospheric_extinction_db_km=ch_a.atmospheric_extinction_db_km,
        )
        fs_b = FreeSpaceChannel(
            distance_km=ch_b.distance_km,
            wavelength_nm=ch_b.wavelength_nm,
            transmitter_aperture_m=ch_b.transmitter_aperture_m,
            receiver_aperture_m=ch_b.receiver_aperture_m,
            beam_divergence_rad=ch_b.beam_divergence_rad,
            fixed_loss_db=ch_b.fixed_loss_db,
            beam_profile="gaussian_tem00",
            atmospheric_extinction_db_km=ch_b.atmospheric_extinction_db_km,
        )
        uniform_atm_e2e_db = (
            -10.0 * math.log10(max(fs_a.geometric_transmittance, 1e-300))
            + fs_a.atmospheric_loss_db
            + fs_a.fixed_loss_db
            + -10.0 * math.log10(max(fs_b.geometric_transmittance, 1e-300))
            + fs_b.atmospheric_loss_db
            + fs_b.fixed_loss_db
            + det_loss_two_arm_db
        )

        # 3. Legacy diffraction-limited Airy top-hat vs Gaussian TEM00 two-arm error
        diff_g_a = SpaceChannel(
            distance_km=ch_a.distance_km,
            wavelength_nm=ch_a.wavelength_nm,
            transmitter_aperture_m=ch_a.transmitter_aperture_m,
            receiver_aperture_m=ch_a.receiver_aperture_m,
            beam_divergence_rad=0.0,
            beam_profile="gaussian_tem00",
        )
        diff_g_b = SpaceChannel(
            distance_km=ch_b.distance_km,
            wavelength_nm=ch_b.wavelength_nm,
            transmitter_aperture_m=ch_b.transmitter_aperture_m,
            receiver_aperture_m=ch_b.receiver_aperture_m,
            beam_divergence_rad=0.0,
            beam_profile="gaussian_tem00",
        )
        diff_th_a = SpaceChannel(
            distance_km=ch_a.distance_km,
            wavelength_nm=ch_a.wavelength_nm,
            transmitter_aperture_m=ch_a.transmitter_aperture_m,
            receiver_aperture_m=ch_a.receiver_aperture_m,
            beam_divergence_rad=0.0,
            beam_profile="top_hat_legacy",
        )
        diff_th_b = SpaceChannel(
            distance_km=ch_b.distance_km,
            wavelength_nm=ch_b.wavelength_nm,
            transmitter_aperture_m=ch_b.transmitter_aperture_m,
            receiver_aperture_m=ch_b.receiver_aperture_m,
            beam_divergence_rad=0.0,
            beam_profile="top_hat_legacy",
        )
        airy_tophat_two_arm_error_db = (diff_th_a.loss_db + diff_th_b.loss_db) - (
            diff_g_a.loss_db + diff_g_b.loss_db
        )
        airy_tophat_rate_suppression = 10.0 ** (airy_tophat_two_arm_error_db / 10.0)

        pass_rows.append(
            {
                "epoch": label,
                "slant_delingha_km": slant_a,
                "slant_lijiang_km": slant_b,
                "zenith_delingha_deg": ch_a.zenith_angle_deg,
                "zenith_lijiang_deg": ch_b.zenith_angle_deg,
                "satellite_two_arm_channel_loss_db": sat_a.loss_db + sat_b.loss_db,
                "satellite_two_arm_end_to_end_loss_db": sat_e2e_db,
                "faded_two_arm_channel_loss_db": res.diagnostics[
                    "faded_two_arm_channel_loss_db"
                ],
                "uniform_atm_two_arm_loss_db": uniform_atm_e2e_db,
                "uniform_atm_error_db": uniform_atm_e2e_db - sat_e2e_db,
                "airy_tophat_two_arm_geom_error_db": airy_tophat_two_arm_error_db,
                "airy_tophat_rate_suppression_factor": airy_tophat_rate_suppression,
                "coincidence_count_1059s": res.coincidence_count,
                "coincidence_rate_hz": res.coincidence_rate_hz,
                "visibility": res.visibility,
                "state_fidelity": res.state_fidelity,
                "chsh_s": res.chsh_s,
                "chsh_se": res.chsh_se,
                "bell_violation_certified": res.bell_violation_certified,
            },
        )

    # Integrated 1,059 s pass across 10 independent seeds
    seed_rows: list[dict[str, Any]] = []
    for idx in range(10):
        sd = 31_000 + idx
        scen = yin_2017_micius_1203km(
            slant_a_km=800.0,
            slant_b_km=940.0,
            duration_s=1059.0,
            seed=sd,
        )
        res = simulate_entanglement_link(scen)
        assert (
            res.chsh_s is not None
            and res.state_fidelity is not None
            and res.visibility is not None
        )
        seed_rows.append(
            {
                "seed": sd,
                "emitted_pairs": res.pulses_emitted,
                "two_arm_channel_loss_db": res.total_two_arm_loss_db,
                "two_arm_end_to_end_loss_db": res.diagnostics[
                    "total_end_to_end_loss_db"
                ],
                "coincidence_count": res.coincidence_count,
                "true_coincidence_count": res.true_coincidence_count,
                "accidental_coincidence_count": res.accidental_coincidence_count,
                "coincidence_rate_hz": res.coincidence_rate_hz,
                "visibility": res.visibility,
                "state_fidelity": res.state_fidelity,
                "chsh_s": res.chsh_s,
                "chsh_se": res.chsh_se,
                "bell_violation_certified": res.bell_violation_certified,
                "elapsed_wall_s": res.diagnostics["elapsed_wall_s"],
            },
        )

    integrated_summary = {
        "citation": "Yin et al., Science 356, 1140 (2017)",
        "integration_duration_s": 1059.0,
        "pair_production_rate_hz": 5.9e6,
        "emitted_pairs_per_seed": seed_rows[0]["emitted_pairs"],
        "seeds": len(seed_rows),
        "published_two_arm_loss_db_range": [64.0, 82.0],
        "simulated_pass_end_to_end_loss_db_range": [
            min(r["satellite_two_arm_end_to_end_loss_db"] for r in pass_rows),
            max(r["satellite_two_arm_end_to_end_loss_db"] for r in pass_rows),
        ],
        "published_coincidence_rate_hz": 1.1,
        "published_coincidences_1059s": 1167,
        "published_state_fidelity": 0.869,
        "published_state_fidelity_se": 0.085,
        "published_chsh_s": 2.37,
        "published_chsh_se": 0.09,
        "coincidence_count": _mean_std_ci95(
            [float(r["coincidence_count"]) for r in seed_rows]
        ),
        "coincidence_rate_hz": _mean_std_ci95(
            [float(r["coincidence_rate_hz"]) for r in seed_rows]
        ),
        "visibility": _mean_std_ci95([float(r["visibility"]) for r in seed_rows]),
        "state_fidelity": _mean_std_ci95(
            [float(r["state_fidelity"]) for r in seed_rows]
        ),
        "chsh_s": _mean_std_ci95([float(r["chsh_s"]) for r in seed_rows]),
        "certified_fraction": sum(1 for r in seed_rows if r["bell_violation_certified"])
        / len(seed_rows),
        "mean_wall_time_ms": 1000.0
        * math.fsum(float(r["elapsed_wall_s"]) for r in seed_rows)
        / len(seed_rows),
    }

    elapsed_s = time.perf_counter() - t0
    payload = {
        "provenance": _provenance_header("C", elapsed_s),
        "c1_orbital_pass_loss_comparison": pass_rows,
        "c2_integrated_1059s_seeds": seed_rows,
        "c2_integrated_1059s_summary": integrated_summary,
    }

    _write_json(DATA_DIR / "campaign_c_micius_satellite.json", payload)
    _write_csv(DATA_DIR / "campaign_c_micius_pass.csv", pass_rows)
    _write_csv(DATA_DIR / "campaign_c_micius_integrated_seeds.csv", seed_rows)
    return payload


# ---------------------------------------------------------------------------
# CAMPAIGN D: Qiskit 2.x Execution Engine Throughput & O(1) Memory
# ---------------------------------------------------------------------------


def _time_and_mem(fn) -> tuple[Any, float, float]:
    """Measure unbiased wall-clock time separately from tracemalloc peak memory."""

    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0

    tracemalloc.start()
    tracemalloc.reset_peak()
    fn()
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak / (1024.0 * 1024.0)


def run_campaign_d() -> dict[str, Any]:
    t0 = time.perf_counter()

    n_grid = (128, 256, 512, 2_048, 8_192, 32_768, 131_072)
    ungrouped_max_n = 2_048

    workloads = (
        (
            "1q_aer_noisy",
            lambda n, eng: LinkScenario(
                mode="polarized_pulse",
                source=SourceSpec(kind="single_photon", repetition_rate_hz=1e6),
                channel=ChannelSpec(
                    medium="ideal",
                    depolarizing_prob=0.10,
                    phase_damping_prob=0.10,
                ),
                detector=DetectorSpec(
                    architecture="dual_active_pbs",
                    efficiency=1.0,
                    dark_count_rate_hz=0.0,
                    readout_flip_prob=0.02,
                ),
                pulses=n,
                seed=40_001,
                execution_engine=eng,
                use_aer_noise=True,
            ),
            simulate_polarized_link,
        ),
        (
            "2q_aer_0db",
            lambda n, eng: LinkScenario(
                mode="dual_arm_entanglement",
                source=SourceSpec(kind="spdc_entangled_pair", bell_state="psi_minus"),
                arm_a_channel=ChannelSpec(medium="ideal"),
                arm_b_channel=ChannelSpec(medium="ideal", depolarizing_prob=0.05),
                arm_a_detector=DetectorSpec(efficiency=1.0, dark_count_rate_hz=0.0),
                arm_b_detector=DetectorSpec(efficiency=1.0, dark_count_rate_hz=0.0),
                pulses=n,
                seed=40_002,
                execution_engine=eng,
                use_aer_noise=True,
            ),
            simulate_entanglement_link,
        ),
        (
            "2q_aer_20db_filtered",
            lambda n, eng: LinkScenario(
                mode="dual_arm_entanglement",
                source=SourceSpec(kind="spdc_entangled_pair", bell_state="psi_minus"),
                arm_a_channel=ChannelSpec(
                    medium="fiber", distance_km=50.0, attenuation_db_km=0.20
                ),
                arm_b_channel=ChannelSpec(
                    medium="fiber",
                    distance_km=50.0,
                    attenuation_db_km=0.20,
                    depolarizing_prob=0.05,
                ),
                arm_a_detector=DetectorSpec(efficiency=1.0, dark_count_rate_hz=0.0),
                arm_b_detector=DetectorSpec(efficiency=1.0, dark_count_rate_hz=0.0),
                pulses=n,
                seed=40_003,
                execution_engine=eng,
                use_aer_noise=True,
            ),
            simulate_entanglement_link,
        ),
    )

    aer_rows: list[dict[str, Any]] = []
    for workload_name, builder, runner in workloads:
        # Warm up Qiskit Aer once per workload to exclude one-time import/JIT overhead
        runner(builder(64, "grouped_qiskit"))
        for n in n_grid:
            res_g, t_g, mem_g = _time_and_mem(
                lambda n=n, b=builder, r=runner: r(b(n, "grouped_qiskit"))
            )
            res_sv, t_sv, mem_sv = _time_and_mem(
                lambda n=n, b=builder, r=runner: r(b(n, "statevector_qiskit")),
            )
            if n <= ungrouped_max_n:
                res_u, t_u, mem_u = _time_and_mem(
                    lambda n=n, b=builder, r=runner: r(b(n, "ungrouped_qiskit")),
                )
                u_circuits = res_u.qiskit_circuits_executed
                u_unique = res_u.qiskit_unique_circuits
                speedup_u_vs_g = t_u / max(t_g, 1e-9)
            else:
                t_u = None
                mem_u = None
                u_circuits = None
                u_unique = None
                speedup_u_vs_g = None

            aer_rows.append(
                {
                    "workload": workload_name,
                    "pulses": n,
                    "ungrouped_wall_s": t_u,
                    "ungrouped_peak_mib": mem_u,
                    "ungrouped_circuits_executed": u_circuits,
                    "ungrouped_unique_circuits": u_unique,
                    "grouped_wall_s": t_g,
                    "grouped_peak_mib": mem_g,
                    "grouped_circuits_executed": res_g.qiskit_circuits_executed,
                    "grouped_unique_circuits": res_g.qiskit_unique_circuits,
                    "grouped_throughput_pulses_s": n / max(t_g, 1e-9),
                    "statevector_wall_s": t_sv,
                    "statevector_peak_mib": mem_sv,
                    "statevector_throughput_pulses_s": n / max(t_sv, 1e-9),
                    "speedup_ungrouped_over_grouped": speedup_u_vs_g,
                },
            )

    # Count-space Qiskit runtime from N = 1e5 to 1e10 (incl. 6.2481e9 Micius).
    cs_grid = (
        100_000,
        1_000_000,
        10_000_000,
        100_000_000,
        1_000_000_000,
        6_248_100_000,
        10_000_000_000,
    )
    cs_rows: list[dict[str, Any]] = []
    # Warm up density-matrix Aer simulator
    simulate_entanglement_link(yin_2017_micius_1203km(duration_s=1.0, seed=42_000))
    for n_pairs in cs_grid:
        duration_s = n_pairs / 5.9e6
        scen = yin_2017_micius_1203km(duration_s=duration_s, seed=42_001)
        scen = replace(scen, pulses=n_pairs)
        res_cs, t_cs, mem_cs = _time_and_mem(
            lambda sc=scen: simulate_entanglement_link(sc),
        )
        cs_rows.append(
            {
                "emitted_pairs": n_pairs,
                "equivalent_micius_duration_s": duration_s,
                "wall_time_s": t_cs,
                "wall_time_ms": t_cs * 1000.0,
                "peak_memory_mib": mem_cs,
                "coincidence_count": res_cs.coincidence_count,
                "chsh_s": res_cs.chsh_s,
                "qiskit_unique_circuits": res_cs.qiskit_unique_circuits,
                "effective_throughput_pairs_s": n_pairs / max(t_cs, 1e-9),
            },
        )

    elapsed_s = time.perf_counter() - t0
    payload = {
        "provenance": _provenance_header("D", elapsed_s),
        "d1_aer_execution_scaling": aer_rows,
        "d2_count_space_micius_scaling": cs_rows,
    }

    _write_json(DATA_DIR / "campaign_d_performance.json", payload)
    _write_csv(DATA_DIR / "campaign_d_aer_scaling.csv", aer_rows)
    _write_csv(DATA_DIR / "campaign_d_count_space_scaling.csv", cs_rows)
    return payload


# ---------------------------------------------------------------------------
# Consolidated Provenance & Headline Results Summary
# ---------------------------------------------------------------------------


def build_summary() -> dict[str, Any]:
    t0 = time.perf_counter()
    ca = json.loads((DATA_DIR / "campaign_a_internal.json").read_text(encoding="utf-8"))
    cb = json.loads(
        (DATA_DIR / "campaign_b_fiber_freespace.json").read_text(encoding="utf-8")
    )
    cc = json.loads(
        (DATA_DIR / "campaign_c_micius_satellite.json").read_text(encoding="utf-8")
    )
    cd = json.loads(
        (DATA_DIR / "campaign_d_performance.json").read_text(encoding="utf-8")
    )

    checksums: dict[str, dict[str, Any]] = {}
    for p in sorted(DATA_DIR.glob("*")):
        if p.is_file() and p.name != "paper_results_summary.json":
            checksums[p.name] = {
                "sha256": _sha256_file(p),
                "bytes": p.stat().st_size,
            }

    a1_max_err_dual = max(
        r["dual_active_abs_error"] for r in ca["a1_pbs_multiphoton_splitting"]
    )
    a1_max_err_quad = max(
        r["quad_passive_abs_error"] for r in ca["a1_pbs_multiphoton_splitting"]
    )
    a2_no_ap = [
        r["renewal_relative_error"]
        for r in ca["a2_deadtime_afterpulse_saturation"]
        if r["renewal_relative_error"] is not None
    ]
    a3_max_fid_err = max(
        r["plus_state_fidelity_abs_error"] for r in ca["a3_fractional_link_composition"]
    )

    d1_rows = cd["d1_aer_execution_scaling"]
    max_measured_speedup_row = max(
        (r for r in d1_rows if r["speedup_ungrouped_over_grouped"] is not None),
        key=lambda r: float(r["speedup_ungrouped_over_grouped"]),
    )
    micius_cs_row = next(
        r
        for r in cd["d2_count_space_micius_scaling"]
        if r["emitted_pairs"] == 6_248_100_000
    )

    elapsed_s = time.perf_counter() - t0
    summary = {
        "provenance": _provenance_header("summary", elapsed_s),
        "dataset_files": checksums,
        "headlines": {
            "campaign_a": {
                "a1_max_abs_err_dual_pbs": a1_max_err_dual,
                "a1_max_abs_err_quad_pbs": a1_max_err_quad,
                "a1_dark_discard_overestimate_factor": ca[
                    "a1_single_photon_dark_discard_anomaly"
                ]["false_discard_overestimate_factor"],
                "a2_max_renewal_rel_error_no_afterpulse": max(a2_no_ap),
                "a3_max_split_fidelity_abs_error": a3_max_fid_err,
                "a4_100seed_ci95_coverage": ca["a4_delta_method_100seed_coverage"][
                    "empirical_coverage_95"
                ],
                "a4_mean_delta_se": ca["a4_delta_method_100seed_coverage"][
                    "mean_analytical_delta_se"
                ],
                "a4_empirical_sd": ca["a4_delta_method_100seed_coverage"][
                    "empirical_sd_chsh_s"
                ],
            },
            "campaign_b": {
                "inagaki_2013_300km_visibility_mean": cb[
                    "b1_inagaki_2013_300km_operating_point"
                ]["visibility"]["mean"],
                "inagaki_2013_300km_chsh_s_mean": cb[
                    "b1_inagaki_2013_300km_operating_point"
                ]["chsh_s"]["mean"],
                "hubel_2007_100km_visibility_mean": cb[
                    "b1_hubel_2007_100km_operating_point"
                ]["visibility"]["mean"],
                "fedrizzi_2009_144km_64db_chsh_s_mean": cb[
                    "b2_fedrizzi_2009_64db_operating_point"
                ]["chsh_s"]["mean"],
                "fedrizzi_2009_144km_64db_fidelity_mean": cb[
                    "b2_fedrizzi_2009_64db_operating_point"
                ]["state_fidelity"]["mean"],
            },
            "campaign_c": {
                "micius_pass_e2e_loss_db_range": cc["c2_integrated_1059s_summary"][
                    "simulated_pass_end_to_end_loss_db_range"
                ],
                "micius_coincidence_rate_hz_mean": cc["c2_integrated_1059s_summary"][
                    "coincidence_rate_hz"
                ]["mean"],
                "micius_coincidence_count_1059s_mean": cc[
                    "c2_integrated_1059s_summary"
                ]["coincidence_count"]["mean"],
                "micius_state_fidelity_mean": cc["c2_integrated_1059s_summary"][
                    "state_fidelity"
                ]["mean"],
                "micius_chsh_s_mean": cc["c2_integrated_1059s_summary"]["chsh_s"][
                    "mean"
                ],
                "micius_airy_tophat_two_arm_error_db": cc[
                    "c1_orbital_pass_loss_comparison"
                ][2]["airy_tophat_two_arm_geom_error_db"],
                "micius_uniform_atm_midpass_loss_db": cc[
                    "c1_orbital_pass_loss_comparison"
                ][2]["uniform_atm_two_arm_loss_db"],
            },
            "campaign_d": {
                "max_measured_aer_speedup": max_measured_speedup_row[
                    "speedup_ungrouped_over_grouped"
                ],
                "max_measured_aer_speedup_workload": max_measured_speedup_row[
                    "workload"
                ],
                "max_measured_aer_speedup_pulses": max_measured_speedup_row["pulses"],
                "micius_6_25e9_pairs_wall_time_ms": micius_cs_row["wall_time_ms"],
                "micius_6_25e9_pairs_peak_mib": micius_cs_row["peak_memory_mib"],
            },
        },
    }

    _write_json(DATA_DIR / "paper_results_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run qiskit-qlink publication benchmark campaigns.",
    )
    parser.add_argument(
        "--campaign",
        choices=("A", "B", "C", "D", "summary", "all"),
        default="all",
        help="Benchmark campaign to execute.",
    )
    args = parser.parse_args(argv)

    if args.campaign in ("A", "all"):
        print("[Campaign A] Running internal analytical & tomography benchmarks...")
        res_a = run_campaign_a()
        print(f"  Done in {res_a['provenance']['elapsed_wall_s']:.2f}s")
    if args.campaign in ("B", "all"):
        print("[Campaign B] Running fiber & free-space experimental validations...")
        res_b = run_campaign_b()
        print(f"  Done in {res_b['provenance']['elapsed_wall_s']:.2f}s")
    if args.campaign in ("C", "all"):
        print("[Campaign C] Running Micius LEO satellite dual-arm validation...")
        res_c = run_campaign_c()
        print(f"  Done in {res_c['provenance']['elapsed_wall_s']:.2f}s")
    if args.campaign in ("D", "all"):
        print("[Campaign D] Running Qiskit 2.x scaling & count-space benchmarks...")
        res_d = run_campaign_d()
        print(f"  Done in {res_d['provenance']['elapsed_wall_s']:.2f}s")
    if args.campaign in ("summary", "all"):
        print("[Summary] Generating paper_results_summary.json with SHA-256 digests...")
        summ = build_summary()
        print(f"  Indexed {len(summ['dataset_files'])} dataset files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
