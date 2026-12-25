"""Quickstart: 300 km telecom-fiber entanglement link and Kraus tomography.

Matches the Section III.A code listing in the accompanying paper.
"""

from __future__ import annotations

from qiskit_qlink import (
    ChannelSpec,
    DetectorSpec,
    LinkScenario,
    SourceSpec,
    inspect_quantum_link,
    per_arm_depol,
    plc_dmzi_chain_visibility,
    simulate_link,
    werner_depol_from_visibility,
)


def main() -> None:
    p_arm = per_arm_depol(
        werner_depol_from_visibility(plc_dmzi_chain_visibility(20.0, stages=3))
    )
    arm = ChannelSpec(
        medium="fiber",
        distance_km=150.0,
        attenuation_db_km=0.205,
        fixed_loss_db=1.25,
        depolarizing_prob=p_arm,
    )
    scenario = LinkScenario(
        mode="dual_arm_entanglement",
        source=SourceSpec(
            kind="spdc_entangled_pair",
            repetition_rate_hz=2.0e9,
            mean_photon_number=0.10,
            bell_state="phi_plus",
        ),
        arm_a_channel=arm,
        arm_b_channel=arm,
        detector=DetectorSpec(
            efficiency=0.20,
            receiver_insertion_loss_db=3.0,
            dark_count_rate_hz=15.0,
            gating_window_s=100e-12,
        ),
        pulses=1_500_000_000_000,
        execution_engine="count_space_qiskit",
    )
    result = simulate_link(scenario)
    tomography = inspect_quantum_link(scenario)

    print(f"Scenario digest : {result.scenario_digest[:16]}")
    print(f"Two-arm loss    : {result.total_two_arm_loss_db:.2f} dB")
    print(
        f"Coincidences    : {result.coincidence_count:,} "
        f"({result.coincidence_rate_hz:.3f} Hz)"
    )
    print(f"Visibility      : {result.visibility:.4f}")
    print(f"CHSH S          : {result.chsh_s:.4f} +/- {result.chsh_se:.4f}")
    print(f"Bell certified  : {result.bell_violation_certified}")
    print(f"Bell fidelity   : {tomography['states'][0]['state_fidelity']:.4f}")


if __name__ == "__main__":
    main()
