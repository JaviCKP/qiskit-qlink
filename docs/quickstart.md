# Quickstart

## Installation

```bash
pip install "qiskit-qlink[aer] @ git+https://github.com/JaviCKP/qiskit-qlink.git"
```

## Simulate a 300 km Fiber Entanglement Link

```python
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
```

## Compositional Link Splitting

Partition any channel at fractional coordinate $f \in [0, 1]$ while preserving
total transmittance, Kraus purity, and state fidelity:

```python
seg_a, seg_b = arm.split(0.4)
```
