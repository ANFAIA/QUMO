"""Phase 1 SDK migration case suite and equivalence checkers (Issue #226).

Provides:
1. A fixed set of migration cases covering static circuits, parameterized circuits
   with observables, noisy simulation, mid-circuit measurement, and an unmappable
   pulse-calibration construct that must be reported rather than dropped silently.
2. Pure-Python equivalence checkers (no optional NumPy/SDK dependencies required):
   - statevector_equiv: up to global phase, with optional MSB<->LSB qubit reversal;
   - expectation_equiv: absolute tolerance check;
   - counts_tvd_equiv: total variation distance over bitstring histograms, with
     optional bitstring reversal for MSB<->LSB SDK boundaries.
3. Pass-rate reporting grouped by (source_sdk, model).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class MigrationCase:
    case_id: str
    category: str  # static | parameterized | noisy | mid_circuit | unmappable
    source_sdk: str  # qiskit | cirq
    target_sdk: str  # qumo-python
    check_kind: str  # statevector | expectation | counts_tvd | report_unmappable
    source_code: str
    expected_unmappable: tuple[str, ...] = ()
    description: str = ""


MIGRATION_CASES: tuple[MigrationCase, ...] = (
    MigrationCase(
        case_id="qiskit_static_bell",
        category="static",
        source_sdk="qiskit",
        target_sdk="qumo-python",
        check_kind="statevector",
        description="Static 2-qubit Bell circuit + Z rotation; statevector equivalence up to global phase.",
        source_code=(
            "from qiskit import QuantumCircuit\n"
            "qc = QuantumCircuit(2)\n"
            "qc.h(0)\n"
            "qc.cx(0, 1)\n"
            "qc.rz(0.3, 1)\n"
        ),
    ),
    MigrationCase(
        case_id="cirq_static_bell",
        category="static",
        source_sdk="cirq",
        target_sdk="qumo-python",
        check_kind="statevector",
        description="Static 2-qubit Cirq Bell + Rz circuit; requires MSB<->LSB bit-order reversal for statevector check.",
        source_code=(
            "import cirq\n"
            "a, b = cirq.LineQubit.range(2)\n"
            "circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.rz(0.3)(b))\n"
        ),
    ),
    MigrationCase(
        case_id="qiskit_parameterized_observable",
        category="parameterized",
        source_sdk="qiskit",
        target_sdk="qumo-python",
        check_kind="expectation",
        description="Parameterized 2-qubit ansatz with SparsePauliOp expectation value.",
        source_code=(
            "from qiskit import QuantumCircuit\n"
            "from qiskit.circuit import Parameter\n"
            "from qiskit.quantum_info import SparsePauliOp, Statevector\n"
            "theta = Parameter('theta')\n"
            "qc = QuantumCircuit(2)\n"
            "qc.ry(theta, 0)\n"
            "qc.cx(0, 1)\n"
            "obs = SparsePauliOp.from_list([('ZZ', 1.0), ('XI', 0.5)])\n"
            "val = Statevector(qc.assign_parameters({theta: 0.7})).expectation_value(obs).real\n"
        ),
    ),
    MigrationCase(
        case_id="cirq_parameterized_observable",
        category="parameterized",
        source_sdk="cirq",
        target_sdk="qumo-python",
        check_kind="expectation",
        description="Parameterized Cirq ansatz with PauliSum expectation value.",
        source_code=(
            "import cirq, sympy\n"
            "a, b = cirq.LineQubit.range(2)\n"
            "theta = sympy.Symbol('theta')\n"
            "circuit = cirq.Circuit(cirq.ry(theta)(a), cirq.CNOT(a, b))\n"
            "resolved = cirq.resolve_parameters(circuit, {'theta': 0.7})\n"
            "obs = cirq.Z(a) * cirq.Z(b) + 0.5 * cirq.X(a)\n"
        ),
    ),
    MigrationCase(
        case_id="qiskit_noisy_depolarizing",
        category="noisy",
        source_sdk="qiskit",
        target_sdk="qumo-python",
        check_kind="counts_tvd",
        description="Bell circuit with 1Q depolarizing noise (p=0.05); statistical TVD comparison.",
        source_code=(
            "from qiskit import QuantumCircuit\n"
            "from qiskit_aer import AerSimulator\n"
            "from qiskit_aer.noise import NoiseModel, depolarizing_error\n"
            "qc = QuantumCircuit(2)\n"
            "qc.h(0); qc.cx(0, 1); qc.measure_all()\n"
            "nm = NoiseModel()\n"
            "nm.add_all_qubit_quantum_error(depolarizing_error(0.05, 1), ['h'])\n"
            "counts = AerSimulator(noise_model=nm, seed_simulator=7).run(qc, shots=4000).result().get_counts()\n"
        ),
    ),
    MigrationCase(
        case_id="cirq_noisy_depolarizing",
        category="noisy",
        source_sdk="cirq",
        target_sdk="qumo-python",
        check_kind="counts_tvd",
        description="Cirq Bell circuit with depolarize(0.05); statistical TVD with bitstring reversal.",
        source_code=(
            "import cirq\n"
            "a, b = cirq.LineQubit.range(2)\n"
            "circuit = cirq.Circuit(cirq.H(a), cirq.depolarize(0.05)(a), cirq.CNOT(a, b), cirq.measure(a, b, key='m'))\n"
            "res = cirq.DensityMatrixSimulator(seed=7).run(circuit, repetitions=4000)\n"
        ),
    ),
    MigrationCase(
        case_id="qiskit_mid_circuit_measurement",
        category="mid_circuit",
        source_sdk="qiskit",
        target_sdk="qumo-python",
        check_kind="counts_tvd",
        description="Mid-circuit measurement with classical conditional X and reset.",
        source_code=(
            "from qiskit import QuantumCircuit\n"
            "qc = QuantumCircuit(1, 2)\n"
            "qc.h(0)\n"
            "qc.measure(0, 0)\n"
            "with qc.if_test((qc.clbits[0], 1)):\n"
            "    qc.x(0)\n"
            "qc.measure(0, 1)\n"
        ),
    ),
    MigrationCase(
        case_id="cirq_mid_circuit_measurement",
        category="mid_circuit",
        source_sdk="cirq",
        target_sdk="qumo-python",
        check_kind="counts_tvd",
        description="Cirq mid-circuit measurement with classically controlled X.",
        source_code=(
            "import cirq\n"
            "q = cirq.LineQubit(0)\n"
            "circuit = cirq.Circuit(\n"
            "    cirq.H(q),\n"
            "    cirq.measure(q, key='m0'),\n"
            "    cirq.X(q).with_classical_controls('m0'),\n"
            "    cirq.measure(q, key='m1'),\n"
            ")\n"
        ),
    ),
    MigrationCase(
        case_id="qiskit_unmappable_pulse_cal",
        category="unmappable",
        source_sdk="qiskit",
        target_sdk="qumo-python",
        check_kind="report_unmappable",
        expected_unmappable=("defcal", "pulse"),
        description="OpenQASM 3 / Qiskit pulse calibration schedule that cannot be migrated and must be reported.",
        source_code=(
            "OPENQASM 3.0;\n"
            "defcalgrammar \"openpulse\";\n"
            "cal { waveform wf = gaussian(0.5, 160dt, 40dt); }\n"
            "defcal x $0 { play(d0, wf); }\n"
            "x $0;\n"
        ),
    ),
    MigrationCase(
        case_id="cirq_unmappable_custom_fsim_noise",
        category="unmappable",
        source_sdk="cirq",
        target_sdk="qumo-python",
        check_kind="report_unmappable",
        expected_unmappable=("amplitude_damp",),
        description="Cirq non-Pauli amplitude damping channel in trajectory mode must be flagged as approximated/not_migrated.",
        source_code=(
            "import cirq\n"
            "q = cirq.LineQubit(0)\n"
            "circuit = cirq.Circuit(cirq.X(q), cirq.amplitude_damp(0.2)(q), cirq.measure(q, key='m'))\n"
        ),
    ),
)


def _reverse_bits(index: int, num_qubits: int) -> int:
    out = 0
    for i in range(num_qubits):
        if (index >> i) & 1:
            out |= 1 << (num_qubits - 1 - i)
    return out


def reverse_statevector_order(sv: Sequence[complex]) -> list[complex]:
    """Permute amplitudes between MSB-first (Cirq/PennyLane) and LSB-first (QUMO/Qiskit) qubit order."""
    n = len(sv)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"statevector length {n} is not a power of 2")
    num_qubits = n.bit_length() - 1
    return [complex(sv[_reverse_bits(i, num_qubits)]) for i in range(n)]


def statevector_equiv(
    sv_a: Sequence[complex],
    sv_b: Sequence[complex],
    *,
    atol: float = 1e-7,
    reverse_b: bool = False,
) -> tuple[bool, float]:
    """Check whether two state vectors agree up to global phase. Returns (passed, max_diff)."""
    if len(sv_a) != len(sv_b):
        return False, float("inf")
    a = [complex(x) for x in sv_a]
    b = reverse_statevector_order(sv_b) if reverse_b else [complex(x) for x in sv_b]
    inner = sum(x.conjugate() * y for x, y in zip(a, b))
    norm_inner = abs(inner)
    phase = inner / norm_inner if norm_inner > 1e-15 else 1.0
    max_diff = max((abs(x - y * phase.conjugate()) for x, y in zip(a, b)), default=0.0)
    return max_diff <= atol, max_diff


def expectation_equiv(val_a: float, val_b: float, *, atol: float = 1e-6) -> tuple[bool, float]:
    """Check whether two expectation values agree within atol. Returns (passed, abs_diff)."""
    diff = abs(float(val_a) - float(val_b))
    return (not math.isnan(diff)) and diff <= atol, diff


def counts_tvd_equiv(
    counts_a: Mapping[str, int],
    counts_b: Mapping[str, int],
    *,
    max_tvd: float = 0.05,
    reverse_b: bool = False,
) -> tuple[bool, float]:
    """Check total variation distance between two shot histograms. Returns (passed, tvd)."""
    tot_a = sum(counts_a.values())
    tot_b = sum(counts_b.values())
    if tot_a <= 0 or tot_b <= 0:
        return False, 1.0
    norm_b = {(k[::-1] if reverse_b else k): v for k, v in counts_b.items()}
    keys = set(counts_a) | set(norm_b)
    tvd = 0.5 * sum(abs(counts_a.get(k, 0) / tot_a - norm_b.get(k, 0) / tot_b) for k in keys)
    return tvd <= max_tvd, tvd


def check_unmappable_reported(report_text: str, expected_terms: Sequence[str]) -> bool:
    """Verify an unmappable case explicitly flags not_migrated/approximated and names the construct."""
    low = report_text.lower()
    flagged = ("not_migrated" in low) or ("not migrated" in low) or ("approximated" in low)
    return flagged and all(term.lower() in low for term in expected_terms)


@dataclass(frozen=True)
class EvalResult:
    case_id: str
    source_sdk: str
    model: str
    passed: bool
    detail: str = ""


def format_eval_report(results: Sequence[EvalResult]) -> str:
    """Format pass rates grouped by (source_sdk, model) as a Markdown table."""
    buckets: dict[tuple[str, str], list[EvalResult]] = {}
    for r in results:
        buckets.setdefault((r.source_sdk, r.model), []).append(r)
    lines = [
        "| Source SDK | Model | Passed | Total | Pass rate |",
        "|---|---|---:|---:|---:|",
    ]
    for (sdk, model), items in sorted(buckets.items()):
        passed = sum(1 for x in items if x.passed)
        total = len(items)
        rate = 100.0 * passed / total if total else 0.0
        lines.append(f"| {sdk} | {model} | {passed} | {total} | {rate:.1f}% |")
    return "\n".join(lines) + "\n"
