---
title: From Cirq
section: guides
status: guide
---

# Coming from Cirq

This page maps common [Cirq](https://quantumai.google/cirq) workflows to QUMO (Python, Mojo, and CLI) and shows how to move circuits back and forth via OpenQASM 2. For a step-by-step introduction read [Tutorial: your first hour](tutorial.md); for other SDK comparisons see [From Qiskit, Cirq or PennyLane](from-qiskit.md) and [From Amazon Braket](from-braket.md).

What was checked: the Cirq round-trip snippet was run against `cirq-core 1.7.0` and QUMO with Mojo 1.3.0, and the Mojo import list compiles there.

## What is different

- **Bit order (MSB vs LSB).** Cirq's `LineQubit(0)` is the **most** significant bit of a state-vector index and measurement bitstring. QUMO follows OpenQASM and Qiskit: qubit `0` is the **least** significant bit, and the leftmost character of a measurement key is the highest classical bit. When comparing state vectors directly, reverse qubit order (or compare expectation values of Pauli operators, which are independent of bitstring endianness).
- **Integer qubits instead of `LineQubit` / `GridQubit`.** Cirq attaches topology to qubit objects (`GridQubit(r, c)`) and groups operations into `Moment`s. QUMO uses integer indices `0..n-1` in a flat circuit IR; device topology (`"grid:4x4/sc_cz"`, `"line:8"`, or an explicit coupling map) is data passed to `transpile` as a `Target`.
- **Target gateset + routing in one pass.** In Cirq, gateset compilation (`optimize_for_target_gateset`) and qubit routing (`RouteCQC`) are separate steps. QUMO's `transpile(c, target, level)` performs layout, routing, basis decomposition, and optimization together from a single target specification.
- **Noise lives in the circuit in both.** Like Cirq's `cirq.depolarize(p)`, QUMO noise channels are instructions in the circuit (`c.depolarize1(p, q)`). For full-device noise, `emulate(compiled, target, shots)` injects channels from a `Target`'s error rates automatically.
- **Default precision.** Cirq's `cirq.Simulator()` defaults to single precision (`complex64`); QUMO's CPU state-vector simulator defaults to double precision (`complex128`), matching `cirq.Simulator(dtype=np.complex128)`.
- **Observables are text.** `"Z0 Z1 + 0.5*X2"` means $Z_0 Z_1 + 0.5 X_2$, equivalent to `cirq.Z(q0) * cirq.Z(q1) + 0.5 * cirq.X(q2)`.
- **Three ways in.** Use QUMO from Python (`import qumo`, [QUMO from Python](python.md)), from Mojo (`qumo.*`, the full API), or from the CLI (`build/qumo`). Everything is seeded: same seed, same counts.

## Mapping table

`circuit` is a Cirq `Circuit` on `a, b = cirq.LineQubit.range(2)`; `c` is a QUMO `Circuit(2)`.

| Task | Cirq | QUMO (Python) | QUMO (Mojo) |
|---|---|---|---|
| Create qubits & circuit | `a, b = cirq.LineQubit.range(2); circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b))` | `c = qumo.Circuit(2).h(0).cx(0, 1)` | `var c = Circuit(2); c.h(0); c.cx(0, 1)` |
| Rotations | `cirq.rx(0.3)(a)`, `cirq.ry(0.5)(a)`, `cirq.rz(0.7)(a)` | `c.rx(0.3, 0)`, `c.ry(0.5, 0)`, `c.rz(0.7, 0)` | `c.rx(0.3, 0)`, `c.ry(0.5, 0)`, `c.rz(0.7, 0)` |
| Two-qubit gates | `cirq.CNOT(a, b)`, `cirq.CZ(a, b)`, `cirq.SWAP(a, b)` | `c.cx(0, 1)`, `c.cz(0, 1)`, `c.swap(0, 1)` | `c.cx(0, 1)`, `c.cz(0, 1)`, `c.swap(0, 1)` |
| Measure | `circuit + cirq.measure(a, b, key="m")` | `c.measure_all()` or `c.measure(0, 0)` | `c.measure_all()` or `c.measure(0, 0)` |
| Sample counts | `cirq.Simulator(seed=7).run(circuit, repetitions=1000).histogram(key="m")` | `qumo.sample(c, shots=1000, seed=7)` | `sample(c, 1000, seed=7).counts` |
| State vector | `cirq.final_state_vector(circuit)` | `qumo.statevector(c)` (`complex128` NumPy array) | `var sv = evolve(c)` (`sv.re[i]`, `sv.im[i]`) |
| Expectation value | `cirq.Simulator().simulate_expectation_values(circuit, [cirq.Z(a) * cirq.Z(b)])` | `qumo.expectation(c, "Z0 Z1")` | `expectation(c, parse_pauli_sum("Z0 Z1"))` |
| Free parameter | `th = sympy.Symbol("theta"); cirq.ry(th)(a)` | `c.ry("theta", 0)` or `th = c.parameter("theta"); c.ry(2 * th, 0)` | `var th = c.parameter("theta"); c.ry(th, 0)` |
| Bind parameters | `cirq.resolve_parameters(circuit, {"theta": 1.0})` | `c.bind(theta=1.0)` | `c.bind([1.0])` |
| Compile to gateset + topology | `cirq.optimize_for_target_gateset(circuit, gateset=cirq.CZTargetGateset())` (+ `RouteCQC` for grid) | `r = qumo.transpile(c, "grid:2x2/sc_cz", level=2)` | `transpile(c, parse_target("grid:2x2/sc_cz"), 2)` |
| Noise channel | `circuit.with_noise(cirq.depolarize(0.02))` | `c.depolarize1(0.02, 0)` after a gate | `c.depolarize1(0.02, 0)` or `emulate(compiled, target, shots)` |
| Clifford / stabilizer sim | `cirq.CliffordSimulator(seed=7).run(circuit, repetitions=1000)` | `qumo.sample(c, shots=1000, seed=7)` (auto-selects stabilizer tableau) | `sample_auto(c, 1000, seed=7)` |
| Draw | `print(circuit)` | `print(c)` or `c.draw(style="unicode")` | `c.draw()` or `c.draw(style="unicode")` |
| OpenQASM 2 out | `cirq.qasm(circuit)` | `c.to_qasm2()` | `to_qasm2(c)` |
| OpenQASM 2 in | `cirq.contrib.qasm_import.circuit_from_qasm(text)` | `qumo.load(text)` (reads OpenQASM 2 or 3) | `parse_qasm(text)`, `load_qasm(path)` |

Mojo imports for the QUMO (Mojo) column:

```mojo
from qumo.ir.circuit import Circuit
from qumo.ir.pauli import parse_pauli_sum
from qumo.ir.qasm import parse_qasm, load_qasm
from qumo.ir.qasm2 import to_qasm2
from qumo.sim.runner import sample, evolve, expectation
from qumo.gpu.dispatch import sample_auto
from qumo.device.target import parse_target
from qumo.compiler.pass_manager import transpile
from qumo.noise.emulate import emulate
```

## Moving a circuit with OpenQASM 2

Cirq writes and reads OpenQASM 2 (`cirq.qasm` and `cirq.contrib.qasm_import.circuit_from_qasm`). QUMO reads both OpenQASM 2 and 3 via `qumo.load`, and exports OpenQASM 2 via `c.to_qasm2()` (or `build/qumo convert --to qasm2`).

```python
# Cirq -> QUMO -> Cirq through OpenQASM 2, checked with expectation values and unitaries.
import cirq
from cirq.contrib.qasm_import import circuit_from_qasm
import qumo

a, b = cirq.LineQubit.range(2)
circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.rz(0.3)(b))

# 1. Cirq -> QUMO
c = qumo.load(cirq.qasm(circuit))
z = cirq.Z(a) * cirq.Z(b)
x = cirq.X(a) * cirq.X(b)
psi = cirq.final_state_vector(circuit)
qm = {a: 0, b: 1}
print("QUMO:", qumo.expectation(c, "Z0 Z1"), qumo.expectation(c, "X0 X1"))
print("Cirq:", z.expectation_from_state_vector(psi, qm).real, x.expectation_from_state_vector(psi, qm).real)

# 2. QUMO -> Cirq
back = circuit_from_qasm(c.to_qasm2())
print("same unitary up to global phase:",
      cirq.equal_up_to_global_phase(cirq.unitary(back), cirq.unitary(circuit), atol=1e-9))
```

```
QUMO: 1.0 0.9553364890839552
Cirq: 0.9999999403953552 0.9553363919258118
same unitary up to global phase: True
```

The Cirq numbers differ in the eighth digit because Cirq's default simulator uses single precision (`complex64`).

### From the command line

Any Cirq circuit saved with `cirq.qasm(circuit)` can be validated, run, or compiled directly from the CLI:

```bash
build/qumo validate my_cirq_circuit.qasm
build/qumo run my_cirq_circuit.qasm --shots 1000 --seed 7
build/qumo transpile my_cirq_circuit.qasm --target grid:2x2/sc_cz -o compiled.qasm
build/qumo convert compiled.qasm --to qasm2 -o back_for_cirq.qasm
```

## What does not cross

- **Moment boundaries and `GridQubit` names.** OpenQASM 2 flattens `Moment`s and maps qubits to `q[0]..q[n-1]`. After compiling in QUMO, use `r.initial_layout` and `r.final_layout` from `qumo.transpile(...)` to map logical qubits back to physical indices.
- **Cirq-specific gates.** Gates outside Cirq's OpenQASM 2 exporter (such as `FSimGate` or custom `Gate` subclasses) should be decomposed to a standard basis (e.g. `cirq.optimize_for_target_gateset(circuit, gateset=cirq.CZTargetGateset())`) before calling `cirq.qasm(circuit)`.
- **Noise channels.** OpenQASM 2 has no noise pragmas; QUMO exports `#pragma qumo ...` in OpenQASM 3 and replaces noise channels with comments (`// noise channel not exported: ...`) in OpenQASM 2. Transfer the noiseless circuit and attach noise on the target side.
- **Global phase.** QUMO tracks global phase and emits `gphase(...)` in OpenQASM 3, which OpenQASM 2 omits; measurement distributions and expectation values are unaffected.

## Cirq examples in QUMO

QUMO includes runnable examples adapted from Cirq and verified against pinned Cirq reference outputs. List and run them with:

```bash
bench/.venv/bin/python examples/run_examples.py --framework cirq --list
bench/.venv/bin/python examples/run_examples.py --framework cirq
```

See [examples/origins/cirq/](../../examples/origins/cirq/) for provenance notes and reference numbers.
