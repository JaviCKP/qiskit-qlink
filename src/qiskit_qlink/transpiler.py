"""Qiskit 2.x transpiler pass and entry-point stage plugin for optical links.

Exposes:
- :class:`PhotonicChannelPass`: a Qiskit :class:`TransformationPass` that
  injects physical optical channel marker gates (``id``) and calibrated
  polarization birefringence / misalignment unitaries (``ry``, ``rz``) before
  final measurements on optical link qubits.
- :class:`PhotonicLinkInitPlugin`: a :class:`PassManagerStagePlugin` registered
  under the ``qiskit.transpiler.init`` entry point group as ``"qiskit_qlink"``,
  enabling discovery via ``list_stage_plugins("init")`` and native usage in
  ``generate_preset_pass_manager(..., init_method="qiskit_qlink")``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import IGate, RYGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import PassManager, PassManagerConfig, TransformationPass
from qiskit.transpiler.preset_passmanagers.plugin import PassManagerStagePlugin

from .models import ChannelSpec


def _append_channel_ops(
    qc: QuantumCircuit,
    qubit_index: int,
    spec: ChannelSpec,
    *,
    invert_misalignment: bool = False,
) -> None:
    qc.append(IGate(), [qubit_index])
    if spec.polarization_rotation_y_rad != 0.0:
        qc.append(RYGate(spec.polarization_rotation_y_rad), [qubit_index])
    if spec.polarization_rotation_z_rad != 0.0:
        qc.append(RZGate(spec.polarization_rotation_z_rad), [qubit_index])
    mis = spec.misalignment_angle_rad
    if invert_misalignment:
        mis = -mis
    if mis != 0.0:
        qc.append(RYGate(mis), [qubit_index])


class PhotonicChannelPass(TransformationPass):
    """Inject physical optical channel markers and polarization unitaries.

    Inserts an ``id`` Kraus-noise anchor and calibrated ``ry``/``rz``
    birefringence and misalignment rotations on configured optical-link qubits
    immediately before their first measurement (or at the end of the circuit if
    unmeasured). Circuits already tagged with
    ``metadata["qiskit_qlink_channel_applied"] = True`` are passed through
    unchanged to guarantee idempotence.
    """

    def __init__(
        self,
        channels: (
            ChannelSpec | Sequence[ChannelSpec] | Mapping[int, ChannelSpec] | None
        ) = None,
        *,
        invert_second_arm_misalignment: bool = True,
    ) -> None:
        super().__init__()
        self._channel_map: dict[int, ChannelSpec] = {}
        if isinstance(channels, ChannelSpec):
            self._channel_map[0] = channels
        elif isinstance(channels, Mapping):
            self._channel_map = {int(k): v for k, v in channels.items()}
        elif channels is not None:
            for idx, spec in enumerate(channels):
                self._channel_map[idx] = spec
        self._invert_second_arm = bool(invert_second_arm_misalignment)

    @property
    def channel_map(self) -> dict[int, ChannelSpec]:
        return dict(self._channel_map)

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        circuit = dag_to_circuit(dag)
        meta = dict(circuit.metadata or {})
        if meta.get("qiskit_qlink_channel_applied"):
            return dag

        # Allow per-circuit channel specs via metadata when pass has no fixed map.
        active_map = dict(self._channel_map)
        if not active_map and isinstance(meta.get("qiskit_qlink_channels"), Mapping):
            for k, v in meta["qiskit_qlink_channels"].items():
                if isinstance(v, ChannelSpec):
                    active_map[int(k)] = v

        if not active_map:
            return dag

        new_qc = QuantumCircuit(*circuit.qregs, *circuit.cregs, name=circuit.name)
        new_qc.global_phase = circuit.global_phase
        applied_qubits: set[int] = set()

        for inst in circuit.data:
            op = inst.operation
            q_indices = [circuit.find_bit(q).index for q in inst.qubits]
            if op.name == "measure":
                for q_idx in q_indices:
                    if q_idx in active_map and q_idx not in applied_qubits:
                        _append_channel_ops(
                            new_qc,
                            q_idx,
                            active_map[q_idx],
                            invert_misalignment=(
                                self._invert_second_arm and q_idx == 1
                            ),
                        )
                        applied_qubits.add(q_idx)
            new_qc.append(op, inst.qubits, inst.clbits)

        for q_idx, spec in sorted(active_map.items()):
            if q_idx < circuit.num_qubits and q_idx not in applied_qubits:
                _append_channel_ops(
                    new_qc,
                    q_idx,
                    spec,
                    invert_misalignment=(self._invert_second_arm and q_idx == 1),
                )
                applied_qubits.add(q_idx)

        meta["qiskit_qlink_channel_applied"] = True
        new_qc.metadata = meta
        return circuit_to_dag(new_qc)


class PhotonicLinkInitPlugin(PassManagerStagePlugin):
    """Qiskit ``init`` stage plugin registered as ``qiskit_qlink``.

    When ``generate_preset_pass_manager(..., init_method="qiskit_qlink")`` is
    invoked against a :class:`~qiskit_qlink.provider.PhotonicLinkBackend` (or a
    circuit carrying ``metadata["qiskit_qlink_channels"]``), this plugin
    injects physical optical channel markers and polarization rotations during
    the ``init`` stage. For unrelated targets without optical channel specs,
    the pass acts cleanly as a no-op.
    """

    def pass_manager(
        self,
        pass_manager_config: PassManagerConfig,
        optimization_level: int | None = None,
    ) -> PassManager:
        channels: dict[int, ChannelSpec] = {}
        target = pass_manager_config.target
        if target is not None:
            attached = getattr(target, "photonic_channels", None)
            if isinstance(attached, Mapping):
                channels = {int(k): v for k, v in attached.items()}
        return PassManager([PhotonicChannelPass(channels or None)])
