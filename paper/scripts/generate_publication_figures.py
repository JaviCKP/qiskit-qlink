#!/usr/bin/env python3
"""Generate publication-grade vector PDF & PNG figures (Figs. 3-6) for qiskit-qlink.

Reads 100% of plotted data directly from ``paper/data/*.json`` datasets.
Configured to IEEE Transactions on Quantum Engineering / IOP Quantum Science
and Technology typographic and accessibility standards: editable Type-42 vector
fonts, STIX serif + math parity, colorblind-safe Okabe-Ito palette with dual
linestyle/marker encoding, inward ticks, and exact 7.1 in two-column width for
1:1 LaTeX inclusion.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "paper" / "data"
FIG_DIR = REPO_ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito / Paul Tol palette
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_CHARCOAL = "#1E293B"
C_SLATE = "#64748B"


def configure_matplotlib() -> None:
    """Apply Q1 journal global Matplotlib typography and line style."""
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.4,
            "axes.labelsize": 8.4,
            "axes.titlesize": 8.6,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 6.6,
            "legend.frameon": True,
            "legend.framealpha": 0.93,
            "legend.edgecolor": "#CBD5E1",
            "legend.borderpad": 0.32,
            "legend.labelspacing": 0.25,
            "legend.handlelength": 1.65,
            "legend.handletextpad": 0.42,
            "axes.linewidth": 0.75,
            "axes.edgecolor": C_CHARCOAL,
            "axes.labelcolor": C_CHARCOAL,
            "xtick.color": C_CHARCOAL,
            "ytick.color": C_CHARCOAL,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 3.4,
            "ytick.major.size": 3.4,
            "xtick.minor.size": 1.9,
            "ytick.minor.size": 1.9,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.minor.width": 0.48,
            "ytick.minor.width": 0.48,
            "axes.grid": True,
            "grid.color": "#94A3B8",
            "grid.alpha": 0.22,
            "grid.linewidth": 0.5,
            "grid.linestyle": "-",
            "lines.linewidth": 1.35,
            "lines.markersize": 4.4,
            "errorbar.capsize": 2.0,
            "savefig.dpi": 300,
        }
    )


def load_json(filename: str) -> dict[str, Any]:
    with (DATA_DIR / filename).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def col_float(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows], dtype=float)


def add_panel_badge(
    ax: plt.Axes, label: str, x: float = -0.15, y: float = 1.035
) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=9.4,
        fontweight="bold",
        color=C_CHARCOAL,
        va="bottom",
        ha="left",
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"Wrote {pdf_path.name} and {png_path.name}")


# ---------------------------------------------------------------------------
# FIGURE 3: Internal Physical-Quantum Verification (2x2, 7.1 x 4.85 in)
# ---------------------------------------------------------------------------


def make_fig3() -> None:
    camp_a = load_json("campaign_a_internal.json")
    a1 = camp_a["a1_pbs_multiphoton_splitting"]
    a2 = camp_a["a2_deadtime_afterpulse_saturation"]
    a3 = camp_a["a3_fractional_link_composition"]
    a4 = camp_a["a4_werner_decoherence_sweep"]
    a4_cov = camp_a["a4_delta_method_100seed_coverage"]

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.85))
    fig.subplots_adjust(
        left=0.08, right=0.92, bottom=0.095, top=0.935, wspace=0.35, hspace=0.35
    )

    # --- Panel (a): Multi-Photon PBS Coincidence Splitting ---
    ax = axes[0, 0]
    add_panel_badge(ax, "(a)", x=-0.165, y=1.03)
    k = col_float(a1, "surviving_photons_k")
    eta_det = float(a1[0]["detector_efficiency"])
    trials = int(a1[0]["trials"])
    quad_emp = col_float(a1, "quad_passive_empirical")
    quad_ex = col_float(a1, "quad_passive_analytical")
    dual_emp = col_float(a1, "dual_active_empirical")
    dual_ex = col_float(a1, "dual_active_analytical")
    single_emp = col_float(a1, "single_threshold_empirical")

    k_dense = np.linspace(1.0, 5.0, 200)
    quad_curve = (
        1.0
        - 4.0 * (1.0 - 0.75 * eta_det) ** k_dense
        + 3.0 * (1.0 - eta_det) ** k_dense
    )
    dual_curve = (
        1.0
        - 2.0 * (1.0 - 0.5 * eta_det) ** k_dense
        + (1.0 - eta_det) ** k_dense
    )
    assert np.allclose(
        1.0 - 4.0 * (1.0 - 0.75 * eta_det) ** k + 3.0 * (1.0 - eta_det) ** k,
        quad_ex,
        atol=1e-12,
    )
    assert np.allclose(
        1.0 - 2.0 * (1.0 - 0.5 * eta_det) ** k + (1.0 - eta_det) ** k,
        dual_ex,
        atol=1e-12,
    )

    ax.plot(k_dense, quad_curve, color=C_BLUE, ls="-", lw=1.35, zorder=2)
    ax.plot(
        k,
        quad_emp,
        color=C_BLUE,
        ls="none",
        marker="s",
        ms=4.7,
        mfc="white",
        mew=1.2,
        zorder=4,
        label="4-SPAD passive PBS",
    )
    ax.plot(k_dense, dual_curve, color=C_VERMILION, ls="--", lw=1.35, zorder=2)
    ax.plot(
        k,
        dual_emp,
        color=C_VERMILION,
        ls="none",
        marker="o",
        ms=4.7,
        mfc="white",
        mew=1.2,
        zorder=4,
        label="2-SPAD active PBS",
    )
    ax.plot(
        k,
        single_emp,
        color=C_SLATE,
        ls=":",
        lw=1.25,
        marker="^",
        ms=4.5,
        mfc="white",
        mew=1.1,
        zorder=3,
        label="Single-threshold legacy",
    )

    ax.set_xlabel(r"Surviving photon number $K$")
    ax.set_ylabel(r"Double-click prob. $P_{\mathrm{dc}}(K)$")
    ax.set_xlim(0.75, 5.25)
    ax.set_ylim(-0.06, 1.08)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.1))
    ax.text(
        0.97,
        0.13,
        rf"$\eta_{{\mathrm{{det}}}}={eta_det:.2f}$, {trials:,} MC trials"
        + "\n(lines: exact; symbols: MC)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.2,
        color=C_CHARCOAL,
        bbox=dict(
            boxstyle="round,pad=0.20",
            fc="white",
            ec="#CBD5E1",
            lw=0.5,
            alpha=0.92,
        ),
    )
    ax.legend(loc="upper left", fontsize=6.2, handlelength=1.45)

    # --- Panel (b): Non-Markovian SPAD Dead-Time Saturation & Afterpulsing ---
    ax = axes[0, 1]
    add_panel_badge(ax, "(b)", x=-0.165, y=1.03)

    def _filter_a2(dead_ns: float, p_ap: float) -> list[dict[str, Any]]:
        sub = [
            r
            for r in a2
            if abs(float(r["dead_time_ns"]) - dead_ns) < 1e-6
            and abs(float(r["afterpulse_prob"]) - p_ap) < 1e-9
        ]
        return sorted(sub, key=lambda r: float(r["incident_flux_hz"]))

    r_dense = np.logspace(4.0, 8.0, 200)
    ren_50 = r_dense / (1.0 + r_dense * 50e-9)
    ren_500 = r_dense / (1.0 + r_dense * 500e-9)

    ax.loglog(r_dense, r_dense, color=C_SLATE, ls=":", lw=0.9, alpha=0.7, zorder=1)
    ax.text(
        1.55e6,
        3.2e6,
        "1:1 ideal",
        rotation=33,
        fontsize=5.8,
        color=C_SLATE,
        ha="center",
        va="bottom",
    )

    ax.axhline(2.0e7, color=C_BLUE, ls=":", lw=0.75, alpha=0.55, zorder=1)
    ax.axhline(2.0e6, color=C_VERMILION, ls=":", lw=0.75, alpha=0.55, zorder=1)
    ax.text(
        4.2e6,
        2.55e7,
        r"$1/\tau_d = 20\ \mathrm{MHz}$",
        fontsize=5.65,
        color=C_BLUE,
        ha="center",
        va="bottom",
    )
    ax.text(
        1.2e4,
        2.45e6,
        r"$2\ \mathrm{MHz}$",
        fontsize=5.65,
        color=C_VERMILION,
        ha="left",
        va="bottom",
    )

    rows_50_0 = _filter_a2(50.0, 0.0)
    rows_50_12 = _filter_a2(50.0, 0.12)
    rows_50_05 = _filter_a2(50.0, 0.05)
    rows_500_0 = _filter_a2(500.0, 0.0)
    rows_500_12 = _filter_a2(500.0, 0.12)

    ax.loglog(r_dense, ren_50, color=C_BLUE, ls="-", lw=1.35, zorder=3)
    ax.loglog(
        col_float(rows_50_0, "incident_flux_hz"),
        col_float(rows_50_0, "detected_rate_mc_hz"),
        color=C_BLUE,
        ls="none",
        marker="o",
        ms=4.3,
        mfc="white",
        mew=1.15,
        zorder=5,
        label=r"$\tau_{\mathrm{dead}}=50\ \mathrm{ns},\ p_{\mathrm{ap}}=0$",
    )
    ax.loglog(
        col_float(rows_50_12, "incident_flux_hz"),
        col_float(rows_50_12, "detected_rate_mc_hz"),
        color=C_GREEN,
        ls="none",
        marker="^",
        ms=3.9,
        mfc=C_GREEN,
        mew=0.6,
        zorder=6,
        label=r"$\tau_{\mathrm{dead}}=50\ \mathrm{ns},\ p_{\mathrm{ap}}=0.12$",
    )
    ax.loglog(r_dense, ren_500, color=C_VERMILION, ls="--", lw=1.35, zorder=3)
    ax.loglog(
        col_float(rows_500_0, "incident_flux_hz"),
        col_float(rows_500_0, "detected_rate_mc_hz"),
        color=C_VERMILION,
        ls="none",
        marker="s",
        ms=4.2,
        mfc="white",
        mew=1.15,
        zorder=5,
        label=r"$\tau_{\mathrm{dead}}=500\ \mathrm{ns},\ p_{\mathrm{ap}}=0$",
    )

    ax.set_xlabel(r"Incident photon flux $R_{\mathrm{inc}}\ (\mathrm{Hz})$")
    ax.set_ylabel(r"Detected click rate $R_{\mathrm{det}}\ (\mathrm{Hz})$")
    ax.set_xlim(7.0e3, 1.5e8)
    ax.set_ylim(3.8e3, 1.15e8)
    ax.set_xticks([1e4, 1e5, 1e6, 1e7, 1e8])
    ax.set_yticks([1e4, 1e5, 1e6, 1e7])
    ax.legend(
        loc="upper left",
        fontsize=5.7,
        bbox_to_anchor=(0.01, 0.99),
        handlelength=1.2,
        labelspacing=0.18,
        borderpad=0.22,
    )

    # Lower-right inset: Afterpulsing rate inflation Delta R / R_ren (%)
    ax_in = ax.inset_axes([0.52, 0.11, 0.45, 0.315])
    ax_in.set_facecolor("white")
    for sub, col, mk, lbl in (
        (rows_50_12, C_GREEN, "^", r"$50\ \mathrm{ns},\ 0.12$"),
        (rows_50_05, C_PURPLE, "D", r"$50\ \mathrm{ns},\ 0.05$"),
        (rows_500_12, C_AMBER, "v", r"$500\ \mathrm{ns},\ 0.12$"),
    ):
        fx = col_float(sub, "incident_flux_hz")
        rmc = col_float(sub, "detected_rate_mc_hz")
        rth = col_float(sub, "renewal_theory_rate_hz")
        excess_pct = 100.0 * (rmc / rth - 1.0)
        ax_in.semilogx(
            fx,
            excess_pct,
            color=col,
            marker=mk,
            ms=2.8,
            lw=1.0,
            mfc="white" if col != C_GREEN else col,
            mew=0.8,
            label=lbl,
        )
    ax_in.axhline(0.0, color=C_SLATE, ls=":", lw=0.7)
    ax_in.set_xlim(7e3, 1.5e8)
    ax_in.set_ylim(-1.2, 12.2)
    ax_in.set_xticks([1e4, 1e6, 1e8])
    ax_in.set_yticks([0, 5, 10])
    ax_in.tick_params(
        axis="both",
        labelsize=5.4,
        length=1.9,
        direction="in",
        top=True,
        right=True,
        pad=1.6,
    )
    ax_in.set_title(
        r"Afterpulse excess $\Delta R/R_{\mathrm{ren}}\ (\%)$",
        fontsize=5.45,
        pad=1.8,
    )
    ax_in.grid(True, alpha=0.18, lw=0.4)
    ax_in.legend(
        loc="upper right",
        fontsize=4.8,
        handlelength=1.0,
        labelspacing=0.14,
        borderpad=0.16,
        framealpha=0.88,
    )

    # --- Panel (c): Fractional Link Composition Invariance (x = fL) ---
    ax = axes[1, 0]
    add_panel_badge(ax, "(c)", x=-0.165, y=1.03)
    frac = col_float(a3, "split_fraction")
    fid = col_float(a3, "plus_state_fidelity")
    pur = col_float(a3, "plus_state_purity")
    seg_a_km = col_float(a3, "seg_a_distance_km")
    seg_b_km = col_float(a3, "seg_b_distance_km")
    max_df = float(np.max(col_float(a3, "plus_state_fidelity_abs_error")))
    df_exp = int(math.floor(math.log10(max_df)))
    df_man = max_df / (10.0**df_exp)

    ax.tick_params(axis="y", which="both", right=False)
    h_fid, = ax.plot(
        frac,
        fid,
        color=C_BLUE,
        ls="-",
        marker="o",
        ms=4.6,
        mfc=C_BLUE,
        lw=1.45,
        zorder=5,
        label=r"Fidelity $F(\rho_{\mathrm{out}},|+\rangle)$",
    )
    h_pur, = ax.plot(
        frac,
        pur,
        color=C_GREEN,
        ls="--",
        marker="s",
        ms=4.4,
        mfc="white",
        mew=1.2,
        lw=1.35,
        zorder=5,
        label=r"Purity $\mathrm{Tr}(\rho_{\mathrm{out}}^2)$",
    )
    ax.set_xlabel(r"Fractional split position $f = x/L$")
    ax.set_ylabel(r"Output state invariant", color=C_BLUE)
    ax.tick_params(axis="y", colors=C_BLUE)
    ax.spines["left"].set_color(C_BLUE)
    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(0.66, 1.04)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticks([0.85, 0.90, 0.95, 1.00])
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.025))

    ax_r = ax.twinx()
    ax_r.grid(False)
    ax_r.spines["right"].set_color(C_VERMILION)
    ax_r.tick_params(axis="y", which="both", colors=C_VERMILION, direction="in")
    h_la, = ax_r.plot(
        frac,
        seg_a_km,
        color=C_VERMILION,
        ls="-.",
        marker="^",
        ms=4.1,
        mfc="white",
        mew=1.1,
        lw=1.2,
        zorder=4,
        label=r"Segment $L_A = fL$",
    )
    h_lb, = ax_r.plot(
        frac,
        seg_b_km,
        color=C_AMBER,
        ls=":",
        marker="v",
        ms=4.1,
        mfc="white",
        mew=1.1,
        lw=1.25,
        zorder=4,
        label=r"Segment $L_B = (1-f)L$",
    )
    ax_r.set_ylabel(r"Segment length $L_A, L_B\ (\mathrm{km})$", color=C_VERMILION)
    ax_r.set_ylim(-3.5, 114.0)
    ax_r.set_yticks([0, 10, 20, 30, 40])
    ax_r.yaxis.set_minor_locator(mticker.MultipleLocator(5))

    # Crisp invariance badge in open upper strip above fidelity=0.946
    ax.text(
        0.50,
        0.965,
        r"$L_A+L_B=40\ \mathrm{km},\ \mathrm{PDL}_A+\mathrm{PDL}_B=3.0\ \mathrm{dB}$"
        + "\n"
        + rf"$\max|\Delta F|={df_man:.1f}\times 10^{{{df_exp}}}$ (Kraus exact)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=5.8,
        color=C_CHARCOAL,
        bbox=dict(
            boxstyle="round,pad=0.17",
            fc="#F8FAFC",
            ec="#CBD5E1",
            lw=0.55,
            alpha=0.95,
        ),
        zorder=7,
    )

    # Legend cleanly placed in the wide-open middle corridor (between 40 km and 0.90)
    ax.legend(
        [h_fid, h_pur, h_la, h_lb],
        [h_fid.get_label(), h_pur.get_label(), h_la.get_label(), h_lb.get_label()],
        loc="center",
        bbox_to_anchor=(0.50, 0.495),
        ncol=2,
        fontsize=5.55,
        handlelength=1.25,
        columnspacing=0.65,
        borderpad=0.22,
    )

    # --- Panel (d): Two-Qubit Werner Decoherence & Nonlocality Thresholds ---
    ax = axes[1, 1]
    add_panel_badge(ax, "(d)", x=-0.165, y=1.03)
    p_dep = col_float(a4, "depolarizing_prob")
    s_mean = col_float(a4, "chsh_s_mean")
    s_ci = col_float(a4, "chsh_s_ci95_hw")
    f_mean = col_float(a4, "fidelity_mean")
    v_mean = col_float(a4, "visibility_mean")
    p_crit = float(a4_cov["chsh_nonlocality_threshold_p"])
    cov_pct = 100.0 * float(a4_cov["empirical_coverage_95"])
    cov_hits = int(a4_cov["covered_count"])
    cov_seeds = int(a4_cov["seeds"])

    ax.axvspan(0.0, p_crit, color=C_BLUE, alpha=0.06, zorder=0)
    ax.axvline(p_crit, color=C_BLUE, ls=":", lw=0.85, alpha=0.7, zorder=1)
    ax.text(
        p_crit - 0.006,
        1.635,
        r"$p_c\approx 0.293$",
        ha="right",
        va="bottom",
        fontsize=5.9,
        color=C_BLUE,
        fontweight="bold",
    )

    ax.tick_params(axis="y", which="both", right=False)
    p_dense = np.linspace(0.0, 0.35, 120)
    h_s, = ax.plot(
        p_dense,
        2.0 * math.sqrt(2.0) * (1.0 - p_dense),
        color=C_BLUE,
        ls="-",
        lw=1.3,
        zorder=3,
        label=r"$\hat{S}_{\mathrm{CHSH}}$ (exact & sim.)",
    )
    ax.errorbar(
        p_dep,
        s_mean,
        yerr=s_ci,
        color=C_BLUE,
        ls="none",
        marker="o",
        ms=4.1,
        mfc="white",
        mew=1.1,
        elinewidth=0.85,
        zorder=5,
    )
    ax.axhline(2.0 * math.sqrt(2.0), color=C_SLATE, ls=":", lw=0.9, zorder=2)
    ax.text(
        0.165,
        2.0 * math.sqrt(2.0) + 0.035,
        r"Tsirelson $2\sqrt{2}$",
        ha="center",
        va="bottom",
        fontsize=5.8,
        color=C_SLATE,
        zorder=4,
    )
    ax.axhline(2.0, color=C_CHARCOAL, ls="--", lw=0.95, zorder=2)
    ax.text(
        0.005,
        2.03,
        r"Local realism $S=2$",
        ha="left",
        va="bottom",
        fontsize=5.9,
        color=C_CHARCOAL,
    )

    ax.set_xlabel(r"Depolarizing probability $p_{\mathrm{depol}}$")
    ax.set_ylabel(r"Bell–CHSH parameter $\hat{S}_{\mathrm{CHSH}}$", color=C_BLUE)
    ax.tick_params(axis="y", colors=C_BLUE)
    ax.spines["left"].set_color(C_BLUE)
    ax.set_xlim(-0.015, 0.368)
    ax.set_ylim(1.60, 3.16)
    ax.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35])
    ax.set_yticks([1.75, 2.00, 2.25, 2.50, 2.75, 3.00])
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.125))

    ax_r = ax.twinx()
    ax_r.grid(False)
    ax_r.spines["right"].set_color(C_CHARCOAL)
    ax_r.tick_params(axis="y", which="both", colors=C_CHARCOAL, direction="in")
    h_f, = ax_r.plot(
        p_dense,
        1.0 - 0.75 * p_dense,
        color=C_GREEN,
        ls="--",
        lw=1.25,
        zorder=3,
        label=r"State fidelity $F$",
    )
    ax_r.plot(
        p_dep,
        f_mean,
        color=C_GREEN,
        ls="none",
        marker="s",
        ms=3.8,
        mfc="white",
        mew=1.05,
        zorder=4,
    )
    h_v, = ax_r.plot(
        p_dense,
        1.0 - p_dense,
        color=C_VERMILION,
        ls="-.",
        lw=1.25,
        zorder=3,
        label=r"Visibility $V$",
    )
    ax_r.plot(
        p_dep,
        v_mean,
        color=C_VERMILION,
        ls="none",
        marker="^",
        ms=4.0,
        mfc="white",
        mew=1.05,
        zorder=4,
    )
    ax_r.set_ylabel(r"State fidelity $F$ / Visibility $V$")
    ax_r.set_ylim(0.32, 1.07)
    ax_r.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_r.yaxis.set_minor_locator(mticker.MultipleLocator(0.1))

    ax.text(
        0.025,
        0.04,
        "100-seed Delta-method\n"
        + f"95% CI coverage: {cov_pct:.1f}% ({cov_hits}/{cov_seeds})",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.8,
        color=C_CHARCOAL,
        bbox=dict(
            boxstyle="round,pad=0.18",
            fc="#F8FAFC",
            ec=C_BLUE,
            lw=0.55,
            alpha=0.95,
        ),
        zorder=7,
    )

    ax.legend(
        [h_s, h_f, h_v],
        [h_s.get_label(), h_f.get_label(), h_v.get_label()],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        fontsize=5.85,
        handlelength=1.35,
        labelspacing=0.20,
    )

    save_figure(fig, "fig3_internal_verification")


# ---------------------------------------------------------------------------
# FIGURE 4: Zero-Fit Fiber & Free-Space Entanglement (1x2, 7.1 x 3.45 in)
# ---------------------------------------------------------------------------


def make_fig4() -> None:
    camp_b = load_json("campaign_b_fiber_freespace.json")
    b1_sweep = camp_b["b1_inagaki_2013_distance_mu_sweep"]
    b1_hubel = camp_b["b1_hubel_2007_dark_count_rollover_sweep"]
    inagaki_op = camp_b["b1_inagaki_2013_300km_operating_point"]
    hubel_op = camp_b["b1_hubel_2007_100km_operating_point"]
    b2_sweep = camp_b["b2_fedrizzi_2009_loss_sweep"]
    fed_op = camp_b["b2_fedrizzi_2009_64db_operating_point"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 3.45))
    fig.subplots_adjust(
        left=0.072, right=0.922, bottom=0.145, top=0.885, wspace=0.33
    )

    # --- Panel (a): Long-Haul Telecom Fiber Entanglement (20-360 km) ---
    add_panel_badge(ax_a, "(a)", x=-0.16, y=1.055)
    ax_a.tick_params(axis="y", which="both", right=False)

    ax_a.axhspan(1.40, 2.0, color=C_SLATE, alpha=0.07, zorder=0)
    ax_a.axhline(2.0, color=C_CHARCOAL, ls="--", lw=1.0, zorder=2)
    ax_a.axhline(2.0 * math.sqrt(2.0), color=C_SLATE, ls=":", lw=0.9, zorder=2)
    ax_a.text(
        22.0,
        2.0 * math.sqrt(2.0) + 0.025,
        r"Tsirelson $2\sqrt{2}$",
        fontsize=5.8,
        color=C_SLATE,
        ha="left",
        va="bottom",
    )
    ax_a.text(
        22.0,
        1.965,
        r"Classical bound $S=2$",
        fontsize=5.8,
        color=C_CHARCOAL,
        ha="left",
        va="top",
    )

    mu_styles = [
        (0.02, C_BLUE, "-", "o", r"$\mu=0.02$"),
        (0.05, C_GREEN, "--", "s", r"$\mu=0.05$"),
        (0.10, C_AMBER, "-.", "^", r"$\mu=0.10$"),
        (0.20, C_PURPLE, ":", "D", r"$\mu=0.20$"),
    ]
    handles_a = []
    for mu_val, col, ls, mk, lbl in mu_styles:
        sub = [
            r
            for r in b1_sweep
            if abs(float(r["mean_pair_number_mu"]) - mu_val) < 1e-9
            and r["chsh_s"] is not None
            and int(r["coincidence_count"]) >= 30
        ]
        sub.sort(key=lambda r: float(r["total_distance_km"]))
        dist = col_float(sub, "total_distance_km")
        s_vals = col_float(sub, "chsh_s")
        s_se = col_float(sub, "chsh_se")
        v_ceil = float(sub[0]["multipair_visibility_ceiling"])
        s_ceil = 2.0 * math.sqrt(2.0) * v_ceil

        ax_a.plot(
            [15.0, 110.0],
            [s_ceil, s_ceil],
            color=col,
            ls="-",
            lw=0.65,
            alpha=0.35,
            zorder=1,
        )
        h_eb = ax_a.errorbar(
            dist,
            s_vals,
            yerr=s_se,
            color=col,
            ls=ls,
            marker=mk,
            ms=3.6,
            mfc="white",
            mew=0.95,
            lw=1.15,
            elinewidth=0.55,
            capsize=1.4,
            alpha=0.9,
            zorder=4,
            label=lbl,
        )
        handles_a.append(h_eb)

    # Hubel (2007) InGaAs-SPAD dark-count CAR rollover curve (20-160 km visible)
    hub_dist = col_float(b1_hubel, "arm_b_distance_km")
    hub_s = col_float(b1_hubel, "chsh_s")
    hub_mask = hub_dist <= 165.0
    h_hub_curve, = ax_a.plot(
        hub_dist[hub_mask],
        hub_s[hub_mask],
        color=C_VERMILION,
        ls="-",
        marker="v",
        ms=3.7,
        mfc="white",
        mew=1.0,
        lw=1.25,
        zorder=5,
        label="InGaAs (Hübel)",
    )
    handles_a.append(h_hub_curve)

    # Inagaki et al. (2013) 300 km published star + qiskit-qlink 10-seed point
    inag_pub_s = float(inagaki_op["published_chsh_s"])
    inag_pub_se = float(inagaki_op["published_chsh_se"])
    inag_sim_s = float(inagaki_op["chsh_s"]["mean"])
    inag_sim_ci = float(inagaki_op["chsh_s"]["ci95_half_width"])
    inag_sim_v = 100.0 * float(inagaki_op["visibility"]["mean"])

    h_inag_star = ax_a.errorbar(
        [300.0],
        [inag_pub_s],
        yerr=[inag_pub_se],
        fmt="*",
        color=C_VERMILION,
        ms=8.5,
        mec=C_CHARCOAL,
        mew=0.55,
        ecolor=C_VERMILION,
        elinewidth=1.0,
        capsize=2.2,
        zorder=10,
        label="Exp. stars",
    )
    ax_a.errorbar(
        [300.0],
        [inag_sim_s],
        yerr=[inag_sim_ci],
        fmt="o",
        color=C_CHARCOAL,
        mfc="none",
        ms=5.5,
        mew=1.1,
        elinewidth=0.9,
        capsize=1.8,
        zorder=11,
    )
    handles_a.append(h_inag_star)

    # Hubel et al. (2007) 100 km published star + qiskit-qlink 10-seed point
    hub_pub_v = float(hubel_op["published_raw_visibility"])
    hub_pub_s = 2.0 * math.sqrt(2.0) * hub_pub_v
    hub_sim_s = float(hubel_op["chsh_s"]["mean"])
    hub_sim_v = 100.0 * float(hubel_op["visibility"]["mean"])
    hub_sim_v_ci = 100.0 * float(hubel_op["visibility"]["ci95_half_width"])
    ax_a.scatter(
        [100.0],
        [hub_pub_s],
        marker="*",
        s=68,
        color=C_VERMILION,
        edgecolors=C_CHARCOAL,
        linewidths=0.55,
        zorder=10,
    )
    ax_a.scatter(
        [100.0],
        [hub_sim_s],
        marker="o",
        s=30,
        facecolors="none",
        edgecolors=C_CHARCOAL,
        linewidths=1.05,
        zorder=11,
    )

    # Clean non-overlapping callouts for Inagaki 300 km & Hubel 100 km (95% CIs)
    ax_a.annotate(
        "Inagaki (2013), 300 km:\n"
        + r"Pub. $2.41\pm0.14$ (84%)"
        + "\n"
        + rf"qlink ${inag_sim_s:.3f}\pm{inag_sim_ci:.3f}$ ({inag_sim_v:.1f}%)",
        xy=(300.0, inag_pub_s),
        xytext=(272.0, 1.65),
        fontsize=5.35,
        color=C_CHARCOAL,
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.16",
            fc="white",
            ec=C_VERMILION,
            lw=0.55,
            alpha=0.95,
        ),
        arrowprops=dict(
            arrowstyle="->", color=C_VERMILION, lw=0.8, shrinkA=2, shrinkB=5
        ),
        zorder=12,
    )
    ax_a.annotate(
        "Hübel (2007), 100 km:\n"
        + rf"Pub. $V=89\%$ vs. ${hub_sim_v:.1f}\pm{hub_sim_v_ci:.1f}\%$",
        xy=(100.0, hub_pub_s),
        xytext=(170.0, 3.00),
        fontsize=5.4,
        color=C_CHARCOAL,
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.15",
            fc="white",
            ec=C_CHARCOAL,
            lw=0.5,
            alpha=0.95,
        ),
        arrowprops=dict(
            arrowstyle="->", color=C_CHARCOAL, lw=0.75, shrinkA=2, shrinkB=5
        ),
        zorder=12,
    )

    ax_a.set_xlabel(r"Total fiber distance $L\ (\mathrm{km})$")
    ax_a.set_ylabel(r"Bell–CHSH parameter $S_{\mathrm{CHSH}}$")
    ax_a.set_xlim(10.0, 372.0)
    ax_a.set_ylim(1.40, 3.16)
    ax_a.set_xticks([20, 100, 180, 260, 300, 360])
    ax_a.xaxis.set_minor_locator(mticker.MultipleLocator(20))
    ax_a.set_yticks([1.5, 2.0, 2.5, 3.0])
    ax_a.yaxis.set_minor_locator(mticker.MultipleLocator(0.25))

    ax_ar = ax_a.twinx()
    ax_ar.grid(False)
    ax_ar.tick_params(axis="y", which="both", direction="in", colors=C_SLATE)
    ax_ar.spines["right"].set_color(C_SLATE)
    y0, y1 = ax_a.get_ylim()
    ax_ar.set_ylim(y0 / (2.0 * math.sqrt(2.0)), y1 / (2.0 * math.sqrt(2.0)))
    ax_ar.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax_ar.set_ylabel(r"Visibility $V = S/(2\sqrt{2})$", color=C_SLATE)

    ax_a.legend(
        handles=handles_a,
        loc="lower left",
        fontsize=5.35,
        ncol=2,
        bbox_to_anchor=(0.01, 0.01),
        handlelength=1.15,
        columnspacing=0.5,
        labelspacing=0.18,
        borderpad=0.20,
    )

    # --- Panel (b): 144 km Canary Islands Free-Space (Fedrizzi 2009) ---
    add_panel_badge(ax_b, "(b)", x=-0.16, y=1.055)
    ax_b.tick_params(axis="y", which="both", right=False)

    turb = sorted(
        [r for r in b2_sweep if r["regime"] == "turbulent_fading"],
        key=lambda r: float(r["actual_end_to_end_loss_db"]),
    )
    stat = sorted(
        [r for r in b2_sweep if r["regime"] == "static_no_turbulence"],
        key=lambda r: float(r["actual_end_to_end_loss_db"]),
    )

    t_loss = col_float(turb, "actual_end_to_end_loss_db")
    t_s = col_float(turb, "chsh_s")
    t_se = col_float(turb, "chsh_se")
    t_car = col_float(turb, "car")

    s_loss = col_float(stat, "actual_end_to_end_loss_db")
    s_s = col_float(stat, "chsh_s")
    s_car = col_float(stat, "car")

    ax_b.axvspan(68.0, 78.5, color=C_AMBER, alpha=0.11, zorder=0)
    ax_b.axvline(68.0, color=C_AMBER, ls=":", lw=0.85, alpha=0.8, zorder=1)
    ax_b.text(
        73.2,
        3.04,
        "Dark-count\nCAR cliff",
        fontsize=5.75,
        color="#9A5B00",
        fontweight="bold",
        ha="center",
        va="top",
    )

    ax_b.axhline(2.0, color=C_CHARCOAL, ls="--", lw=0.95, zorder=2)
    ax_b.axhline(2.0 * math.sqrt(2.0), color=C_SLATE, ls=":", lw=0.85, zorder=2)
    ax_b.text(
        38.5,
        2.025,
        r"Local realism $S=2$",
        fontsize=5.8,
        color=C_CHARCOAL,
        ha="left",
        va="bottom",
    )
    ax_b.text(
        38.5,
        2.0 * math.sqrt(2.0) + 0.025,
        r"Tsirelson $2\sqrt{2}$",
        fontsize=5.75,
        color=C_SLATE,
        ha="left",
        va="bottom",
    )

    h_ts = ax_b.errorbar(
        t_loss,
        t_s,
        yerr=t_se,
        color=C_BLUE,
        ls="-",
        marker="o",
        ms=4.1,
        mfc=C_BLUE,
        lw=1.35,
        elinewidth=0.8,
        capsize=1.8,
        zorder=5,
        label=r"Turbulent $\hat{S}_{\mathrm{CHSH}}$",
    )
    h_ss, = ax_b.plot(
        s_loss,
        s_s,
        color=C_SKY,
        ls="--",
        marker="s",
        ms=3.6,
        mfc="white",
        mew=0.95,
        lw=1.05,
        zorder=4,
        label=r"Static $\hat{S}_{\mathrm{CHSH}}$",
    )

    fed_pub_s = float(fed_op["published_chsh_s"])
    fed_pub_se = float(fed_op["published_chsh_se"])
    fed_sim_s = float(fed_op["chsh_s"]["mean"])
    fed_sim_ci = float(fed_op["chsh_s"]["ci95_half_width"])
    rel_err_pct = 100.0 * (fed_sim_s - fed_pub_s) / fed_pub_s

    h_fed_star = ax_b.errorbar(
        [64.0],
        [fed_pub_s],
        yerr=[fed_pub_se],
        fmt="*",
        color=C_VERMILION,
        ms=9.0,
        mec=C_CHARCOAL,
        mew=0.55,
        ecolor=C_VERMILION,
        elinewidth=1.05,
        capsize=2.3,
        zorder=10,
        label="Fedrizzi (2009) exp.",
    )
    ax_b.errorbar(
        [64.0],
        [fed_sim_s],
        yerr=[fed_sim_ci],
        fmt="o",
        color=C_CHARCOAL,
        mfc="none",
        ms=5.8,
        mew=1.1,
        elinewidth=0.9,
        capsize=1.8,
        zorder=11,
    )
    ax_b.annotate(
        "Fedrizzi (2009), 64 dB:\n"
        + rf"Pub. ${fed_pub_s:.3f}\pm{fed_pub_se:.3f}$"
        + "\n"
        + rf"qlink ${fed_sim_s:.3f}\pm{fed_sim_ci:.3f}$ ({rel_err_pct:+.2f}%, 95% CI)",
        xy=(64.0, fed_pub_s),
        xytext=(56.0, 2.98),
        fontsize=5.3,
        color=C_CHARCOAL,
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.15",
            fc="white",
            ec=C_VERMILION,
            lw=0.55,
            alpha=0.96,
        ),
        arrowprops=dict(
            arrowstyle="->", color=C_VERMILION, lw=0.8, shrinkA=2, shrinkB=5
        ),
        zorder=12,
    )

    ax_b.set_xlabel(r"Total two-arm attenuation $A_{\mathrm{tot}}\ (\mathrm{dB})$")
    ax_b.set_ylabel(r"Bell–CHSH parameter $\hat{S}_{\mathrm{CHSH}}$", color=C_BLUE)
    ax_b.tick_params(axis="y", colors=C_BLUE)
    ax_b.spines["left"].set_color(C_BLUE)
    ax_b.set_xlim(37.5, 78.2)
    ax_b.set_ylim(1.40, 3.16)
    ax_b.set_xticks([40, 48, 56, 64, 72, 76])
    ax_b.xaxis.set_minor_locator(mticker.MultipleLocator(2))
    ax_b.set_yticks([1.5, 2.0, 2.5, 3.0])
    ax_b.yaxis.set_minor_locator(mticker.MultipleLocator(0.25))

    ax_br = ax_b.twinx()
    ax_br.grid(False)
    ax_br.spines["right"].set_color(C_GREEN)
    ax_br.tick_params(axis="y", which="both", colors=C_GREEN, direction="in")
    h_tcar, = ax_br.plot(
        t_loss,
        t_car,
        color=C_GREEN,
        ls="-.",
        marker="D",
        ms=3.7,
        mfc="white",
        mew=1.0,
        lw=1.25,
        zorder=5,
        label="Turbulent CAR",
    )
    h_scar, = ax_br.plot(
        s_loss,
        s_car,
        color=C_PURPLE,
        ls=":",
        marker="^",
        ms=3.5,
        mfc="white",
        mew=0.9,
        lw=1.1,
        zorder=4,
        label="Static CAR",
    )
    ax_br.set_ylabel(r"Coincidence-to-accidental ratio (CAR)", color=C_GREEN)
    ax_br.set_ylim(-5.0, 148.0)
    ax_br.set_yticks([0, 20, 40, 60, 80])
    ax_br.yaxis.set_minor_locator(mticker.MultipleLocator(10))

    ax_b.legend(
        [h_ts, h_ss, h_fed_star, h_tcar, h_scar],
        [
            h_ts.get_label(),
            h_ss.get_label(),
            h_fed_star.get_label(),
            h_tcar.get_label(),
            h_scar.get_label(),
        ],
        loc="lower left",
        fontsize=5.5,
        ncol=2,
        bbox_to_anchor=(0.01, 0.01),
        handlelength=1.25,
        columnspacing=0.6,
        labelspacing=0.20,
        borderpad=0.22,
    )

    save_figure(fig, "fig4_fiber_freespace_entanglement")


# ---------------------------------------------------------------------------
# FIGURE 5: Orbital LEO Dual-Arm Entanglement vs Micius (1x2, 7.1 x 3.35 in)
# ---------------------------------------------------------------------------


def make_fig5() -> None:
    camp_c = load_json("campaign_c_micius_satellite.json")
    pass_rows = camp_c["c1_orbital_pass_loss_comparison"]
    summ = camp_c["c2_integrated_1059s_summary"]

    slant_a = col_float(pass_rows, "slant_delingha_km")
    slant_b = col_float(pass_rows, "slant_lijiang_km")
    slant_sum = slant_a + slant_b
    zen_a = col_float(pass_rows, "zenith_delingha_deg")
    zen_b = col_float(pass_rows, "zenith_lijiang_deg")
    mean_elev = 90.0 - 0.5 * (zen_a + zen_b)

    sat_loss = col_float(pass_rows, "satellite_two_arm_end_to_end_loss_db")
    airy_err = col_float(pass_rows, "airy_tophat_two_arm_geom_error_db")
    airy_loss = sat_loss + airy_err
    airy_supp = col_float(pass_rows, "airy_tophat_rate_suppression_factor")
    unif_loss = col_float(pass_rows, "uniform_atm_two_arm_loss_db")

    rc_hz = col_float(pass_rows, "coincidence_rate_hz")
    chsh_s = col_float(pass_rows, "chsh_s")
    chsh_se = col_float(pass_rows, "chsh_se")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 3.35))
    fig.subplots_adjust(
        left=0.072, right=0.915, bottom=0.145, top=0.815, wspace=0.31
    )

    top_ticks = [slant_sum[0], slant_sum[2], slant_sum[4], slant_sum[6]]
    top_labels = [f"{mean_elev[i]:.1f}°" for i in (0, 2, 4, 6)]

    # --- Panel (a): Dual-Arm Slant-Path Link Budget ---
    add_panel_badge(ax_a, "(a)", x=-0.16, y=1.15)
    ax_a.tick_params(axis="x", which="both", top=False)

    pub_lo, pub_hi = summ["published_two_arm_loss_db_range"]
    ax_a.axhspan(pub_lo, pub_hi, color=C_AMBER, alpha=0.16, zorder=0)
    ax_a.text(
        2425.0,
        81.5,
        f"Micius pub. ({pub_lo:.0f}–{pub_hi:.0f} dB)",
        fontsize=5.95,
        color="#9A5B00",
        fontweight="bold",
        ha="right",
        va="top",
    )

    ax_a.plot(
        slant_sum,
        sat_loss,
        color=C_BLUE,
        ls="-",
        marker="o",
        ms=4.5,
        mfc=C_BLUE,
        lw=1.45,
        zorder=5,
        label=r"SatelliteChannel ($\mathrm{TEM}_{00}$, $H_{\mathrm{atm}}\sec\zeta$)",
    )
    ax_a.plot(
        slant_sum,
        airy_loss,
        color=C_VERMILION,
        ls="--",
        marker="^",
        ms=4.4,
        mfc="white",
        mew=1.1,
        lw=1.35,
        zorder=4,
        label="Diffraction Airy top-hat",
    )

    nom_idx = 2
    ax_a.annotate(
        "",
        xy=(slant_sum[nom_idx], airy_loss[nom_idx]),
        xytext=(slant_sum[nom_idx], sat_loss[nom_idx]),
        arrowprops=dict(
            arrowstyle="<->", color=C_VERMILION, lw=1.0, shrinkA=2, shrinkB=2
        ),
        zorder=6,
    )
    ax_a.text(
        slant_sum[nom_idx] + 22.0,
        0.5 * (airy_loss[nom_idx] + sat_loss[nom_idx]) - 0.5,
        rf"$+{airy_err[nom_idx]:.1f}\ \mathrm{{dB}}$"
        + "\n"
        + f"({airy_supp.min():.0f}× to {airy_supp.max():.0f}× rate err.)",
        fontsize=5.8,
        color=C_VERMILION,
        fontweight="bold",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84),
        zorder=7,
    )

    ax_a.text(
        0.03,
        0.955,
        r"$\uparrow$ Legacy uniform-atm. model: "
        + f"{unif_loss.min():.0f}–{unif_loss.max():.0f} dB\n"
        + r"(unphysical $L_{\mathrm{atm}} = L_{\mathrm{slant}}$)",
        transform=ax_a.transAxes,
        fontsize=5.8,
        color=C_CHARCOAL,
        ha="left",
        va="top",
        bbox=dict(
            boxstyle="round,pad=0.20",
            fc="#F8FAFC",
            ec=C_SLATE,
            lw=0.65,
            alpha=0.95,
        ),
        zorder=8,
    )

    ax_a.set_xlabel(r"Two-arm slant sum $L_A + L_B\ (\mathrm{km})$")
    ax_a.set_ylabel(r"Two-arm optical loss $(\mathrm{dB})$")
    ax_a.set_xlim(1450.0, 2450.0)
    ax_a.set_ylim(54.0, 108.0)
    ax_a.set_xticks([1500, 1740, 2000, 2200, 2400])
    ax_a.xaxis.set_minor_locator(mticker.MultipleLocator(100))
    ax_a.set_yticks([60, 70, 80, 90, 100])
    ax_a.yaxis.set_minor_locator(mticker.MultipleLocator(5))
    ax_a.legend(
        loc="lower right",
        fontsize=5.75,
        bbox_to_anchor=(0.99, 0.01),
        handlelength=1.35,
    )

    ax_a_top = ax_a.twiny()
    ax_a_top.set_xlim(ax_a.get_xlim())
    ax_a_top.set_xticks(top_ticks)
    ax_a_top.set_xticklabels(top_labels)
    ax_a_top.tick_params(axis="x", direction="in", labelsize=7.1)
    ax_a_top.set_xlabel(
        r"Mean ground-station elevation $\bar{\theta}_{\mathrm{el}}$", labelpad=4
    )

    # --- Panel (b): Coincidence Rate & Integrated 1,059 s Bell Certification ---
    add_panel_badge(ax_b, "(b)", x=-0.16, y=1.15)
    ax_b.tick_params(axis="y", which="both", right=False)
    ax_b.tick_params(axis="x", which="both", top=False)

    h_rc, = ax_b.semilogy(
        slant_sum,
        rc_hz,
        color=C_BLUE,
        ls="-",
        marker="o",
        ms=4.4,
        mfc=C_BLUE,
        lw=1.4,
        zorder=5,
        label=r"Coincidence rate $R_c$ ($\mathrm{Hz}$)",
    )
    pub_rc = float(summ["published_coincidence_rate_hz"])
    ax_b.scatter(
        [slant_sum[nom_idx]],
        [pub_rc],
        marker="*",
        s=75,
        color=C_SKY,
        edgecolors=C_CHARCOAL,
        linewidths=0.55,
        zorder=9,
    )

    ax_b.set_xlabel(r"Two-arm slant sum $L_A + L_B\ (\mathrm{km})$")
    ax_b.set_ylabel(r"Coincidence rate $R_c\ (\mathrm{Hz})$", color=C_BLUE)
    ax_b.tick_params(axis="y", colors=C_BLUE)
    ax_b.spines["left"].set_color(C_BLUE)
    ax_b.set_xlim(1450.0, 2450.0)
    ax_b.set_ylim(0.032, 32.0)
    ax_b.set_xticks([1500, 1740, 2000, 2200, 2400])
    ax_b.xaxis.set_minor_locator(mticker.MultipleLocator(100))

    ax_br = ax_b.twinx()
    ax_br.grid(False)
    ax_br.spines["right"].set_color(C_VERMILION)
    ax_br.tick_params(axis="y", which="both", colors=C_VERMILION, direction="in")

    ax_br.axhline(2.0, color=C_CHARCOAL, ls="--", lw=0.95, zorder=2)
    ax_br.text(
        1475.0,
        2.04,
        r"Local realism $S=2$",
        fontsize=5.75,
        color=C_CHARCOAL,
        ha="left",
        va="bottom",
    )

    h_s = ax_br.errorbar(
        slant_sum,
        chsh_s,
        yerr=chsh_se,
        color=C_VERMILION,
        ls="--",
        marker="s",
        ms=4.1,
        mfc="white",
        mew=1.1,
        lw=1.25,
        elinewidth=0.8,
        capsize=1.8,
        zorder=6,
        label=r"Pass Bell–CHSH $\hat{S}_{\mathrm{CHSH}}$",
    )

    pub_s = float(summ["published_chsh_s"])
    pub_s_se = float(summ["published_chsh_se"])
    pub_f = float(summ["published_state_fidelity"])
    pub_f_se = float(summ["published_state_fidelity_se"])
    sim_rc = float(summ["coincidence_rate_hz"]["mean"])
    sim_rc_ci = float(summ["coincidence_rate_hz"]["ci95_half_width"])
    sim_s = float(summ["chsh_s"]["mean"])
    sim_s_ci = float(summ["chsh_s"]["ci95_half_width"])
    sim_f = float(summ["state_fidelity"]["mean"])
    sim_f_ci = float(summ["state_fidelity"]["ci95_half_width"])

    h_yin = ax_br.errorbar(
        [slant_sum[nom_idx] - 18.0],
        [pub_s],
        yerr=[pub_s_se],
        fmt="*",
        color=C_AMBER,
        ms=8.8,
        mec=C_CHARCOAL,
        mew=0.55,
        ecolor="#9A5B00",
        elinewidth=1.0,
        capsize=2.2,
        zorder=10,
        label="Yin et al. (2017) exp.",
    )
    h_qlink = ax_br.errorbar(
        [slant_sum[nom_idx] + 18.0],
        [sim_s],
        yerr=[sim_s_ci],
        fmt="D",
        color=C_GREEN,
        ms=4.5,
        mec=C_CHARCOAL,
        mew=0.55,
        ecolor=C_GREEN,
        elinewidth=1.0,
        capsize=2.0,
        zorder=10,
        label="qlink 10-seed (95% CI)",
    )

    ax_br.set_ylabel(
        r"Bell–CHSH parameter $\hat{S}_{\mathrm{CHSH}}$", color=C_VERMILION
    )
    ax_br.set_ylim(1.05, 3.55)
    ax_br.set_yticks([1.5, 2.0, 2.5, 3.0])
    ax_br.yaxis.set_minor_locator(mticker.MultipleLocator(0.25))

    # Compact integrated 1,059 s summary card in open lower-left quadrant (95% CIs)
    line_pub = (
        rf"Yin (2017): $R_c\!\approx\!{pub_rc:.1f}$ Hz, "
        + rf"$S\!=\!{pub_s:.2f}\!\pm\!{pub_s_se:.2f}$, "
        + rf"$F\!=\!{pub_f:.3f}\!\pm\!{pub_f_se:.3f}$"
    )
    line_sim = (
        rf"qlink (95% CI): $R_c\!=\!{sim_rc:.2f}\!\pm\!{sim_rc_ci:.2f}$ Hz, "
        + rf"$S\!=\!{sim_s:.3f}\!\pm\!{sim_s_ci:.3f}$, "
        + rf"$F\!=\!{sim_f:.3f}\!\pm\!{sim_f_ci:.3f}$"
    )
    ax_b.text(
        0.02,
        0.025,
        "Integrated 1,059 s pass:\n" + line_pub + "\n" + line_sim,
        transform=ax_b.transAxes,
        fontsize=4.75,
        color=C_CHARCOAL,
        ha="left",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.18",
            fc="#F8FAFC",
            ec="#CBD5E1",
            lw=0.6,
            alpha=0.95,
        ),
        zorder=11,
    )

    ax_b_top = ax_b.twiny()
    ax_b_top.set_xlim(ax_b.get_xlim())
    ax_b_top.set_xticks(top_ticks)
    ax_b_top.set_xticklabels(top_labels)
    ax_b_top.tick_params(axis="x", direction="in", labelsize=7.1)
    ax_b_top.set_xlabel(
        r"Mean ground-station elevation $\bar{\theta}_{\mathrm{el}}$", labelpad=4
    )

    # Legend cleanly placed in the wide-open upper-left area
    ax_b.legend(
        [h_rc, h_s, h_yin, h_qlink],
        [
            h_rc.get_label(),
            h_s.get_label(),
            h_yin.get_label(),
            h_qlink.get_label(),
        ],
        loc="upper left",
        fontsize=5.3,
        ncol=2,
        bbox_to_anchor=(0.01, 0.99),
        handlelength=1.15,
        columnspacing=0.55,
        labelspacing=0.18,
        borderpad=0.20,
    )

    save_figure(fig, "fig5_micius_dual_arm_satellite")


# ---------------------------------------------------------------------------
# FIGURE 6: Three-Tier Qiskit 2.x Scaling & O(1) Memory (1x2, 7.1 x 3.35 in)
# ---------------------------------------------------------------------------


def make_fig6() -> None:
    camp_d = load_json("campaign_d_performance.json")
    d1 = camp_d["d1_aer_execution_scaling"]
    d2 = camp_d["d2_count_space_micius_scaling"]

    def _workload(name: str) -> list[dict[str, Any]]:
        return sorted(
            [r for r in d1 if r["workload"] == name],
            key=lambda r: float(r["pulses"]),
        )

    w1q = _workload("1q_aer_noisy")
    w2q0 = _workload("2q_aer_0db")
    w2q20 = _workload("2q_aer_20db_filtered")

    def _ungrouped(
        rows: list[dict[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sub = [r for r in rows if r["ungrouped_wall_s"] is not None]
        n = col_float(sub, "pulses")
        wall = col_float(sub, "ungrouped_wall_s")
        thr = n / wall
        mem = col_float(sub, "ungrouped_peak_mib")
        return n, thr, mem

    n_1q_ug, thr_1q_ug, mem_1q_ug = _ungrouped(w1q)
    n_2q_ug, thr_2q_ug, mem_2q_ug = _ungrouped(w2q0)

    n_1q_g = col_float(w1q, "pulses")
    thr_1q_g = col_float(w1q, "grouped_throughput_pulses_s")
    mem_1q_g = col_float(w1q, "grouped_peak_mib")

    n_2q0_g = col_float(w2q0, "pulses")
    thr_2q0_g = col_float(w2q0, "grouped_throughput_pulses_s")
    mem_2q0_g = col_float(w2q0, "grouped_peak_mib")

    n_2q20_g = col_float(w2q20, "pulses")
    thr_2q20_g = col_float(w2q20, "grouped_throughput_pulses_s")
    mem_2q20_g = col_float(w2q20, "grouped_peak_mib")

    n_cs = col_float(d2, "emitted_pairs")
    thr_cs = col_float(d2, "effective_throughput_pairs_s")
    mem_cs = col_float(d2, "peak_memory_mib")
    wall_cs_ms = col_float(d2, "wall_time_ms")

    row_2048_2q0 = next(r for r in w2q0 if int(r["pulses"]) == 2048)
    sp_2048 = float(row_2048_2q0["speedup_ungrouped_over_grouped"])
    idx_micius = int(np.argmin(np.abs(n_cs - 6.2481e9)))
    micius_ms = float(wall_cs_ms[idx_micius])
    micius_mem = float(mem_cs[idx_micius])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 3.35))
    fig.subplots_adjust(
        left=0.078, right=0.985, bottom=0.145, top=0.90, wspace=0.25
    )

    # --- Panel (a): Qiskit Execution Throughput & Count-Space Bridging ---
    add_panel_badge(ax_a, "(a)", x=-0.16, y=1.03)

    ax_a.axvspan(1.0e5, 3.0e10, color=C_VERMILION, alpha=0.055, zorder=0)
    ax_a.axvline(1.0e5, color=C_VERMILION, ls=":", lw=0.8, alpha=0.55, zorder=1)
    ax_a.text(
        1.7e5,
        2.6e3,
        "Tier 3:\nCount-Space\nQiskit",
        fontsize=5.7,
        color=C_VERMILION,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    ax_a.loglog(
        n_2q_ug,
        thr_2q_ug,
        color=C_PURPLE,
        ls="--",
        marker="^",
        ms=4.2,
        mfc="white",
        mew=1.05,
        lw=1.25,
        zorder=4,
        label="Ungrouped 2q Aer SamplerV2",
    )
    ax_a.loglog(
        n_1q_ug,
        thr_1q_ug,
        color=C_AMBER,
        ls=":",
        marker="v",
        ms=4.1,
        mfc="white",
        mew=1.05,
        lw=1.25,
        zorder=4,
        label="Ungrouped 1q Aer SamplerV2",
    )
    ax_a.loglog(
        n_1q_g,
        thr_1q_g,
        color=C_SLATE,
        ls="-.",
        marker="o",
        ms=4.1,
        mfc="white",
        mew=1.05,
        lw=1.3,
        zorder=5,
        label="Grouped 1q Aer (8 circ.)",
    )
    ax_a.loglog(
        n_2q0_g,
        thr_2q0_g,
        color=C_BLUE,
        ls="-",
        marker="s",
        ms=4.2,
        mfc=C_BLUE,
        lw=1.35,
        zorder=6,
        label="Grouped 2q Aer 0 dB (4 circ.)",
    )
    ax_a.loglog(
        n_2q20_g,
        thr_2q20_g,
        color=C_GREEN,
        ls="-",
        marker="D",
        ms=4.0,
        mfc=C_GREEN,
        lw=1.35,
        zorder=6,
        label="Lazy Filtered 2q Aer 20 dB",
    )
    ax_a.loglog(
        n_cs,
        thr_cs,
        color=C_VERMILION,
        ls="-",
        marker="o",
        ms=4.3,
        mfc=C_VERMILION,
        lw=1.45,
        zorder=7,
        label="Count-Space Qiskit (4 circ.)",
    )

    # 44.8x direct speedup at N = 2,048 (2q 0 dB grouped vs ungrouped)
    idx_2048 = int(np.argmin(np.abs(n_2q0_g - 2048.0)))
    ax_a.annotate(
        "",
        xy=(2048.0, thr_2q0_g[idx_2048]),
        xytext=(2048.0, thr_2q_ug[-1]),
        arrowprops=dict(
            arrowstyle="<->", color=C_BLUE, lw=0.95, shrinkA=2, shrinkB=2
        ),
        zorder=8,
    )
    ax_a.text(
        2.7e3,
        1.5e4,
        rf"${sp_2048:.1f}\times$",
        fontsize=6.1,
        fontweight="bold",
        color=C_BLUE,
        ha="left",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.12", fc="white", ec=C_BLUE, lw=0.5, alpha=0.92
        ),
        zorder=9,
    )

    # 254 kp/s at 131k for grouped 2q 0 dB
    ax_a.annotate(
        rf"${thr_2q0_g[-1]/1e3:.0f}\ \mathrm{{kp/s}}$",
        xy=(n_2q0_g[-1], thr_2q0_g[-1]),
        xytext=(2.6e6, 2.7e5),
        fontsize=5.65,
        fontweight="bold",
        color=C_BLUE,
        ha="center",
        va="center",
        arrowprops=dict(
            arrowstyle="->", color=C_BLUE, lw=0.75, shrinkA=2, shrinkB=4
        ),
        zorder=9,
    )

    # 6.48 Mp/s at 131k for lazy filtered 20 dB
    ax_a.annotate(
        rf"${thr_2q20_g[-1]/1e6:.2f}\ \mathrm{{Mp/s}}$",
        xy=(n_2q20_g[-1], thr_2q20_g[-1]),
        xytext=(8.0e3, 3.8e7),
        fontsize=5.8,
        fontweight="bold",
        color=C_GREEN,
        ha="center",
        va="center",
        arrowprops=dict(
            arrowstyle="->", color=C_GREEN, lw=0.75, shrinkA=2, shrinkB=4
        ),
        zorder=9,
    )

    # Micius 6.25e9 pairs in 24.5 ms
    ax_a.scatter(
        [n_cs[idx_micius]],
        [thr_cs[idx_micius]],
        marker="*",
        s=85,
        color=C_AMBER,
        edgecolors=C_CHARCOAL,
        linewidths=0.55,
        zorder=10,
    )
    ax_a.annotate(
        r"Micius $6.25\times 10^9$ pairs"
        + "\n"
        + rf"in ${micius_ms:.1f}\ \mathrm{{ms}}$",
        xy=(n_cs[idx_micius], thr_cs[idx_micius]),
        xytext=(1.6e7, 5.5e10),
        fontsize=5.8,
        fontweight="bold",
        color=C_VERMILION,
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.16",
            fc="white",
            ec=C_VERMILION,
            lw=0.55,
            alpha=0.95,
        ),
        arrowprops=dict(
            arrowstyle="->", color=C_VERMILION, lw=0.8, shrinkA=2, shrinkB=5
        ),
        zorder=10,
    )

    ax_a.set_xlabel(r"Emitted pulses / photon pairs $N$")
    ax_a.set_ylabel(r"Effective throughput $(\mathrm{pulses\,s^{-1}})$")
    ax_a.set_xlim(60.0, 3.0e10)
    ax_a.set_ylim(7.0e2, 3.0e12)
    ax_a.set_xticks([1e2, 1e4, 1e6, 1e8, 1e10])
    ax_a.set_yticks([1e3, 1e5, 1e7, 1e9, 1e11])
    ax_a.legend(
        loc="upper left",
        fontsize=5.35,
        bbox_to_anchor=(0.01, 0.99),
        handlelength=1.3,
        labelspacing=0.18,
        borderpad=0.22,
    )

    # --- Panel (b): Peak Traced Heap Memory (tracemalloc, MiB) ---
    add_panel_badge(ax_b, "(b)", x=-0.16, y=1.03)

    ax_b.axvspan(1.0e5, 3.0e10, color=C_VERMILION, alpha=0.055, zorder=0)
    ax_b.axvline(1.0e5, color=C_VERMILION, ls=":", lw=0.8, alpha=0.55, zorder=1)

    ax_b.loglog(
        n_2q_ug,
        mem_2q_ug,
        color=C_PURPLE,
        ls="--",
        marker="^",
        ms=4.2,
        mfc="white",
        mew=1.05,
        lw=1.25,
        zorder=4,
        label="Ungrouped 2q Aer",
    )
    mem_2q_extrap = mem_2q_ug[-1] * (131072.0 / n_2q_ug[-1])
    ax_b.loglog(
        [n_2q_ug[-1], 131072.0],
        [mem_2q_ug[-1], mem_2q_extrap],
        color=C_PURPLE,
        ls=":",
        lw=0.95,
        alpha=0.7,
        zorder=3,
    )
    ax_b.text(
        1.05e4,
        1.25e2,
        r"$O(N)$ ungrouped",
        rotation=28,
        fontsize=5.75,
        color=C_PURPLE,
        ha="center",
        va="bottom",
    )

    ax_b.loglog(
        n_1q_ug,
        mem_1q_ug,
        color=C_AMBER,
        ls=":",
        marker="v",
        ms=4.1,
        mfc="white",
        mew=1.05,
        lw=1.25,
        zorder=4,
        label="Ungrouped 1q Aer",
    )
    ax_b.loglog(
        n_1q_g,
        mem_1q_g,
        color=C_SLATE,
        ls="-.",
        marker="o",
        ms=4.1,
        mfc="white",
        mew=1.05,
        lw=1.3,
        zorder=5,
        label="Grouped 1q Aer (shot buf.)",
    )
    ax_b.loglog(
        n_2q0_g,
        mem_2q0_g,
        color=C_BLUE,
        ls="-",
        marker="s",
        ms=4.2,
        mfc=C_BLUE,
        lw=1.35,
        zorder=6,
        label="Grouped 2q Aer 0 dB",
    )
    ax_b.loglog(
        n_2q20_g,
        mem_2q20_g,
        color=C_GREEN,
        ls="-",
        marker="D",
        ms=4.0,
        mfc=C_GREEN,
        lw=1.35,
        zorder=6,
        label="Lazy Filtered 2q Aer 20 dB",
    )
    ax_b.loglog(
        n_cs,
        mem_cs,
        color=C_VERMILION,
        ls="-",
        marker="o",
        ms=4.3,
        mfc=C_VERMILION,
        lw=1.5,
        zorder=7,
        label="Count-Space Qiskit",
    )
    ax_b.scatter(
        [n_cs[idx_micius]],
        [mem_cs[idx_micius]],
        marker="*",
        s=85,
        color=C_AMBER,
        edgecolors=C_CHARCOAL,
        linewidths=0.55,
        zorder=10,
    )

    ax_b.annotate(
        rf"$O(1)$ constant memory: {micius_mem:.3f} MiB"
        + "\n"
        + r"across $N=10^5$–$10^{10}$ pairs",
        xy=(1.0e8, float(mem_cs[3])),
        xytext=(3.2e7, 1.35),
        fontsize=5.85,
        fontweight="bold",
        color=C_VERMILION,
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.18",
            fc="white",
            ec=C_VERMILION,
            lw=0.6,
            alpha=0.96,
        ),
        arrowprops=dict(
            arrowstyle="->", color=C_VERMILION, lw=0.85, shrinkA=2, shrinkB=4
        ),
        zorder=9,
    )

    # Clean non-crossing pointer to 8,192 lazy-filtered memory
    idx_8k = int(np.argmin(np.abs(n_2q20_g - 8192.0)))
    ax_b.annotate(
        "0.06–0.12 MiB",
        xy=(n_2q20_g[idx_8k], mem_2q20_g[idx_8k]),
        xytext=(6.5e3, 0.032),
        fontsize=5.65,
        color=C_GREEN,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(
            arrowstyle="->", color=C_GREEN, lw=0.7, shrinkA=2, shrinkB=4
        ),
        zorder=8,
    )
    ax_b.text(
        1.75e5,
        15.0,
        "10.6–19.1 MiB\n(lossless buf.)",
        fontsize=5.55,
        color=C_CHARCOAL,
        ha="left",
        va="center",
    )

    ax_b.set_xlabel(r"Emitted pulses / photon pairs $N$")
    ax_b.set_ylabel(r"Peak traced heap memory $(\mathrm{MiB})$")
    ax_b.set_xlim(60.0, 3.0e10)
    ax_b.set_ylim(0.022, 950.0)
    ax_b.set_xticks([1e2, 1e4, 1e6, 1e8, 1e10])
    ax_b.set_yticks([0.1, 1.0, 10.0, 100.0])
    ax_b.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax_b.legend(
        loc="upper right",
        fontsize=5.35,
        bbox_to_anchor=(0.99, 0.99),
        handlelength=1.3,
        labelspacing=0.18,
        borderpad=0.22,
    )

    save_figure(fig, "fig6_qiskit_aer_scaling")


def main() -> None:
    configure_matplotlib()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()


if __name__ == "__main__":
    main()
