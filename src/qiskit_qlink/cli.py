"""Command-line interface for qiskit-qlink physical optical quantum link engine."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from .engine import inspect_quantum_link, simulate_link
from .presets import get_experimental_benchmarks, list_presets, load_preset
from .provider import PhotonicLinkProvider


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


def _cmd_presets(args: argparse.Namespace) -> int:
    benchmarks = get_experimental_benchmarks()
    if args.json:
        _print_json(
            {
                name: {
                    "citation": bm.citation,
                    "doi": bm.doi,
                    "summary": bm.summary,
                    "scenario_digest": bm.scenario.digest(),
                    "reference_metrics": bm.reference_metrics,
                }
                for name, bm in benchmarks.items()
            },
        )
        return 0
    for name in list_presets():
        bm = benchmarks[name]
        print(f"{name}: {bm.citation} ({bm.doi})")
        print(f"  {bm.summary}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    scenario = load_preset(
        args.preset,
        pulses=args.pulses,
        seed=args.seed,
        execution_engine=args.engine,
    )
    result = simulate_link(scenario)
    if args.json:
        _print_json(result.to_dict())
        return 0
    print(f"Preset: {scenario.name} [{result.scenario_digest[:12]}]")
    print(f"  Mode / Engine      : {result.mode} / {result.execution_engine}")
    print(f"  Pulses emitted     : {result.pulses_emitted:,}")
    if result.total_two_arm_loss_db is not None:
        end_to_end = result.diagnostics.get("total_end_to_end_loss_db")
        print(
            f"  Two-arm loss       : {result.total_two_arm_loss_db:.2f} dB channel "
            f"({end_to_end:.2f} dB end-to-end)",
        )
        print(
            f"  Coincidences       : {result.coincidence_count:,} "
            f"(true={result.true_coincidence_count:,}, "
            f"acc={result.accidental_coincidence_count:,}, "
            f"rate={result.coincidence_rate_hz:.3f} Hz)",
        )
        print(
            f"  Visibility / F     : V={result.visibility} / F={result.state_fidelity}",
        )
        print(
            f"  CHSH S             : {result.chsh_s} +/- {result.chsh_se} "
            f"(certified={result.bell_violation_certified})",
        )
    else:
        print(f"  Channel loss       : {result.channel_loss_db:.2f} dB")
        print(f"  Detections         : {result.detected_count:,}")
        print(f"  Optical error rate : {result.optical_error_rate}")
    print(f"  Assessment         : {result.assessment.status}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    scenario = load_preset(args.preset)
    payload = inspect_quantum_link(scenario)
    if args.json:
        _print_json(payload)
        return 0
    print(f"Inspection: {scenario.name} [{payload['scenario_digest'][:12]}]")
    print(
        f"  Qiskit / Aer : {payload['qiskit_version']} / "
        f"{payload['qiskit_aer_version']}",
    )
    print(f"  Circuits     : {len(payload['circuits'])}")
    for st in payload["states"]:
        print(
            f"  State {st['label']}: purity={st['purity_after']:.4f}, "
            f"fidelity={st['state_fidelity']:.4f}",
        )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    benchmarks = get_experimental_benchmarks()
    n_seeds = max(1, int(getattr(args, "seeds", 10)))
    report: dict[str, Any] = {"all_passed": True, "seeds": n_seeds, "benchmarks": {}}
    for name in list_presets():
        bm = benchmarks[name]
        base_seed = bm.scenario.seed
        runs = [
            simulate_link(replace(bm.scenario, seed=base_seed + idx))
            for idx in range(n_seeds)
        ]
        first = runs[0]
        mean_metrics = {
            "coincidence_count": math.fsum(r.coincidence_count for r in runs) / n_seeds,
            "coincidence_rate_hz": math.fsum(r.coincidence_rate_hz for r in runs)
            / n_seeds,
            "total_two_arm_loss_db": first.total_two_arm_loss_db,
            "visibility": (
                math.fsum(r.visibility for r in runs if r.visibility is not None)
                / n_seeds
                if all(r.visibility is not None for r in runs)
                else None
            ),
            "state_fidelity": (
                math.fsum(
                    r.state_fidelity for r in runs if r.state_fidelity is not None
                )
                / n_seeds
                if all(r.state_fidelity is not None for r in runs)
                else None
            ),
            "chsh_s": (
                math.fsum(r.chsh_s for r in runs if r.chsh_s is not None) / n_seeds
                if all(r.chsh_s is not None for r in runs)
                else None
            ),
            "chsh_se": (
                math.fsum(r.chsh_se for r in runs if r.chsh_se is not None) / n_seeds
                if all(r.chsh_se is not None for r in runs)
                else None
            ),
        }
        if n_seeds == 1:
            ensemble_certified = bool(first.bell_violation_certified)
        else:
            s_vals = [float(r.chsh_s) for r in runs if r.chsh_s is not None]
            if len(s_vals) == n_seeds and mean_metrics["chsh_s"] is not None:
                s_mean = float(mean_metrics["chsh_s"])
                s_var = math.fsum((x - s_mean) ** 2 for x in s_vals) / (n_seeds - 1)
                # Two-sided 95% Student-t critical value (df=9 -> 2.262).
                t_crit = 2.262157 if n_seeds == 10 else 2.5
                s_lo_95 = s_mean - t_crit * math.sqrt(s_var / n_seeds)
                ensemble_certified = s_lo_95 > 2.0
            else:
                ensemble_certified = False
        checks: dict[str, dict[str, Any]] = {}
        passed = True
        for metric, (low, high) in bm.validation_bounds.items():
            val = mean_metrics.get(metric, getattr(first, metric, None))
            ok = val is not None and low <= float(val) <= high
            if not ok:
                passed = False
            checks[metric] = {
                "value": val,
                "bounds": [low, high],
                "passed": ok,
            }
        if not ensemble_certified:
            passed = False
        checks["bell_violation_certified"] = {
            "value": ensemble_certified,
            "single_seed_certified_count": sum(
                1 for r in runs if r.bell_violation_certified
            ),
            "passed": ensemble_certified,
        }
        if not passed:
            report["all_passed"] = False
        report["benchmarks"][name] = {
            "citation": bm.citation,
            "passed": passed,
            "seeds": n_seeds,
            "coincidence_count": mean_metrics["coincidence_count"],
            "coincidence_rate_hz": mean_metrics["coincidence_rate_hz"],
            "total_two_arm_loss_db": first.total_two_arm_loss_db,
            "total_end_to_end_loss_db": first.diagnostics.get(
                "total_end_to_end_loss_db",
            ),
            "visibility": mean_metrics["visibility"],
            "state_fidelity": mean_metrics["state_fidelity"],
            "chsh_s": mean_metrics["chsh_s"],
            "chsh_se": mean_metrics["chsh_se"],
            "checks": checks,
        }

    if args.json:
        _print_json(report)
    else:
        for name, row in report["benchmarks"].items():
            tag = "PASS" if row["passed"] else "FAIL"
            print(
                f"[{tag}] {name} ({row['citation']}): "
                f"loss={row['total_two_arm_loss_db']:.2f} dB ch "
                f"({row['total_end_to_end_loss_db']:.2f} dB e2e), "
                f"R_c={row['coincidence_rate_hz']:.3f} Hz, "
                f"V={row['visibility']:.4f}, "
                f"F={row['state_fidelity']:.4f}, "
                f"S={row['chsh_s']:.4f} +/- {row['chsh_se']:.4f}",
            )
    return 0 if report["all_passed"] else 1


def _cmd_ecosystem_check(args: argparse.Namespace) -> int:
    import qiskit
    from qiskit import QuantumCircuit
    from qiskit.primitives import BackendSamplerV2, BaseSamplerV2
    from qiskit.providers import BackendV2
    from qiskit.transpiler.preset_passmanagers.plugin import list_stage_plugins

    qiskit_ver = str(qiskit.__version__)
    major = int(qiskit_ver.split(".", 1)[0])
    provider = PhotonicLinkProvider()
    backend = provider.get_backend("inagaki_2013_300km_fiber")
    sampler = provider.sampler("inagaki_2013_300km_fiber", default_shots=256, seed=7)

    qc = QuantumCircuit(2, 2, name="bell_check")
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    sampler_res = sampler.run([(qc, None, 256)]).result()
    v2_counts = sampler_res[0].data.c.get_counts()

    wrapped_sampler = BackendSamplerV2(backend=backend)
    wrapped_res = wrapped_sampler.run([(qc, None, 256)]).result()
    wrapped_counts = wrapped_res[0].data.c.get_counts()

    init_plugins = sorted(list_stage_plugins("init"))
    checks = {
        "qiskit_v2_sdk": major >= 2,
        "backend_v2_subclass": isinstance(backend, BackendV2),
        "sampler_v2_subclass": isinstance(sampler, BaseSamplerV2),
        "sampler_v2_pub_execution": sum(v2_counts.values()) == 256,
        "backend_sampler_v2_interop": sum(wrapped_counts.values()) == 256,
        "transpiler_init_plugin_registered": "qiskit_qlink" in init_plugins,
    }
    payload = {
        "qiskit_version": qiskit_ver,
        "available_backends": [b.name for b in provider.backends()],
        "init_stage_plugins": init_plugins,
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"Qiskit SDK: {qiskit_ver}")
        for key, ok in checks.items():
            print(f"  [{'PASS' if ok else 'WARN'}] {key}")
    return 0 if payload["all_passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qiskit-qlink",
        description=(
            "Physical-layer optical quantum communication link and "
            "entanglement distribution simulation engine on Qiskit 2.x."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_presets = sub.add_parser(
        "presets",
        help="List curated experimental link presets.",
    )
    p_presets.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_presets.set_defaults(func=_cmd_presets)

    p_run = sub.add_parser("run", help="Simulate a curated experimental link preset.")
    p_run.add_argument("preset", choices=list_presets(), help="Preset name.")
    p_run.add_argument("--pulses", type=int, default=None, help="Override pulse count.")
    p_run.add_argument("--seed", type=int, default=None, help="Override RNG seed.")
    p_run.add_argument(
        "--engine",
        choices=(
            "grouped_qiskit",
            "ungrouped_qiskit",
            "statevector_qiskit",
            "count_space_qiskit",
        ),
        default=None,
        help="Override execution engine.",
    )
    p_run.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_run.set_defaults(func=_cmd_run)

    p_inspect = sub.add_parser(
        "inspect",
        help="Inspect Qiskit circuits, Kraus density matrices, and channel budget.",
    )
    p_inspect.add_argument("preset", choices=list_presets(), help="Preset name.")
    p_inspect.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_val = sub.add_parser(
        "validate",
        help="Verify all curated experimental benchmarks against published tolerances.",
    )
    p_val.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="Number of deterministic PRNG seeds per preset (default: 10).",
    )
    p_val.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_val.set_defaults(func=_cmd_validate)

    p_eco = sub.add_parser(
        "ecosystem-check",
        help="Verify Qiskit 2.x BackendV2, BaseSamplerV2, and plugin integration.",
    )
    p_eco.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_eco.set_defaults(func=_cmd_ecosystem_check)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
