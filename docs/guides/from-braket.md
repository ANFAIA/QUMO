---
title: From Amazon Braket
section: guides
status: guide
---

# Coming from Amazon Braket

This page maps common [Amazon Braket](https://github.com/amazon-braket/amazon-braket-sdk-python) workflows to QUMO (Python, Mojo, and CLI) and shows how to move circuits across with OpenQASM 3. For a step-by-step introduction read [Tutorial: your first hour](tutorial.md); for Qiskit, Cirq and PennyLane see [From Qiskit, Cirq or PennyLane](from-qiskit.md) and [From Cirq](from-cirq.md).

What was checked: `amazon-braket-sdk` is not installed in this project's Python environment, so the Braket column and Braket-side calls below are from Amazon Braket's documentation and were **not run here**. The QUMO imports, the noise calls and the Braket-origin examples ([examples/origins/braket/](../../examples/origins/braket/)) were run with Mojo 1.3.0.

## What is different

- **Bit order (qubit 0 leftmost vs rightmost).** Amazon Braket writes bitstrings with character `i` = qubit `i` (qubit `0` is leftmost / most significant bit). QUMO follows OpenQASM and Qiskit: qubit `0` is the least significant bit, and the leftmost character of a measurement key is the highest classical bit. Reverse bitstrings when comparing Braket counts directly with QUMO counts.
- **OpenQASM 3 is native to both.** Braket exports and imports OpenQASM 3 (`to_ir(IRType.OPENQASM)` / `Circuit.from_ir(...)`), and QUMO reads and writes OpenQASM 3 natively (`qumo.load`, `c.to_qasm()`, `parse_qasm`, `to_qasm`). QUMO silently skips `#pragma braket ...` directives on import.
- **Gate argument order.** In Braket, rotations take target qubit first and angle second: `c.rx(0, 0.3)`. In QUMO (both Python and Mojo), angles come first and qubits second: `c.rx(0.3, 0)` (matching OpenQASM and Qiskit).
- **Local simulators vs cloud devices.** Braket uses `LocalSimulator("braket_sv")` / `LocalSimulator("braket_dm")` or remote `AwsDevice` ARNs. In QUMO, there are no device objects in the core: `sample`, `statevector`, and `expectation` run directly in the compiled Mojo core (auto-selecting state vector or stabilizer tableau), and a `Target` is plain data (`"grid:4x4/sc_cz"`, `"trapped_ion:8"`). Remote hardware submission lives in [Hardware plugins](hardware-plugins.md).
- **Noise lives in the circuit in both.** Like Braket's `Noise.Depolarizing(p)` / `apply_gate_noise`, QUMO attaches noise channels as circuit instructions (`c.depolarize1(p, q)`, `c.x_error(p, q)` for a bit flip, `c.z_error(p, q)` for a phase flip), or derives them from a `Target`'s error rates with `emulate(compiled, target, shots)`. Non-Pauli channels on one or two qubits, amplitude damping included, are Kraus channels and `sample` runs them as state-vector trajectories ([A custom noise channel](extending.md#2-a-custom-noise-channel)). `NoiseModel` represents T1/T2 by their Pauli twirl.
- **Observables are text.** `"Z0 Z1 + 0.5*X2"` means $Z_0 Z_1 + 0.5 X_2$, equivalent to `Observable.Z() @ Observable.Z()` on qubits `0, 1` plus `0.5 * Observable.X()` on qubit `2`.
- **Three ways in.** Use QUMO from Python (`import qumo`, [QUMO from Python](python.md)), from Mojo (`qumo.*`, the complete API), or from the CLI (`build/qumo`). Everything is seeded: same seed, same counts.

## Mapping table

`bc` is a Braket `Circuit()`; `c` is a QUMO `Circuit(2)`.

| Task | Amazon Braket (Python) | QUMO (Python) | QUMO (Mojo) |
|---|---|---|---|
| Build a circuit | `bc = Circuit().h(0).cnot(0, 1)` | `c = qumo.Circuit(2).h(0).cx(0, 1)` | `var c = Circuit(2); c.h(0); c.cx(0, 1)` |
| Rotations | `bc.rx(0, 0.3).ry(0, 0.5).rz(0, 0.7)` | `c.rx(0.3, 0).ry(0.5, 0).rz(0.7, 0)` | `c.rx(0.3, 0); c.ry(0.5, 0); c.rz(0.7, 0)` |
| Two-qubit gates | `bc.cnot(0, 1)`, `bc.cz(0, 1)`, `bc.swap(0, 1)` | `c.cx(0, 1)`, `c.cz(0, 1)`, `c.swap(0, 1)` | `c.cx(0, 1)`, `c.cz(0, 1)`, `c.swap(0, 1)` |
| Measure | implicit on all qubits, or `bc.measure([0, 1])` | `c.measure_all()` or `c.measure(0, 0)` | `c.measure_all()` or `c.measure(0, 0)` |
| Sample counts | `LocalSimulator().run(bc, shots=1000).result().measurement_counts` | `qumo.sample(c, shots=1000, seed=7)` | `sample(c, 1000, seed=7).counts` |
| State vector | `bc.state_vector(); LocalSimulator().run(bc, shots=0).result().values[0]` | `qumo.statevector(c)` (`complex128` NumPy array) | `var sv = evolve(c)` (`sv.re[i]`, `sv.im[i]`) |
| Expectation value | `bc.expectation(Observable.Z() @ Observable.Z(), target=[0, 1])` | `qumo.expectation(c, "Z0 Z1")` | `expectation(c, parse_pauli_sum("Z0 Z1"))` |
| Free parameter | `th = FreeParameter("theta"); bc.ry(0, th)` | `c.ry("theta", 0)` or `th = c.parameter("theta"); c.ry(2 * th, 0)` | `var th = c.parameter("theta"); c.ry(th, 0)` |
| Bind parameters | `bc.make_bound_circuit({"theta": 1.0})` | `c.bind(theta=1.0)` | `c.bind([1.0])` |
| Compile to a target | handled server-side on `AwsDevice` (or `add_verbatim_box` to bypass) | `r = qumo.transpile(c, "grid:2x2/sc_cz", level=2)` | `transpile(c, parse_target("grid:2x2/sc_cz"), 2)` |
| Noise channel | `bc.depolarizing(0, 0.02)` or `bc.apply_gate_noise(Noise.Depolarizing(0.02))` | `c.depolarize1(0.02, 0)` after a gate | `c.depolarize1(0.02, 0)` or `emulate(compiled, target, shots)` |
| Draw | `print(bc)` | `print(c)` or `c.draw(style="unicode")` | `c.draw()` or `c.draw(style="unicode")` |
| OpenQASM 3 out | `bc.to_ir(IRType.OPENQASM).source` | `c.to_qasm()` | `to_qasm(c)` |
| OpenQASM 3 in | `Circuit.from_ir(text)` | `qumo.load(text)` (reads OpenQASM 2 or 3) | `parse_qasm(text)`, `load_qasm(path)` |

Mojo imports for the QUMO (Mojo) column:

```mojo
from qumo.ir.circuit import Circuit
from qumo.ir.pauli import parse_pauli_sum
from qumo.ir.qasm import parse_qasm, load_qasm, to_qasm
from qumo.sim.runner import sample, evolve, expectation
from qumo.device.target import parse_target
from qumo.compiler.pass_manager import transpile
from qumo.noise.emulate import emulate
```

## Moving a circuit with OpenQASM 3

Braket and QUMO both speak OpenQASM 3 directly:

```python
# Braket -> QUMO -> Braket through OpenQASM 3 (Braket side not executed here).
from braket.circuits import Circuit
from braket.ir.openqasm import Program
from braket.circuits.serialization import IRType
import qumo

bc = Circuit().h(0).cnot(0, 1).rz(1, 0.3)

# 1. Braket -> QUMO
qasm3_src = bc.to_ir(IRType.OPENQASM).source
c = qumo.load(qasm3_src)
print("QUMO <Z0 Z1>:", qumo.expectation(c, "Z0 Z1"))
print("QUMO <X0 X1>:", qumo.expectation(c, "X0 X1"))

# 2. Compile in QUMO for a target topology and basis
r = qumo.transpile(c, "line:2/sc_cz", level=2)

# 3. QUMO -> Braket
back = Circuit.from_ir(Program(source=r.circuit.to_qasm()))
```

### From the command line

Any OpenQASM 3 file exported from Braket can be validated, simulated, or compiled directly from the QUMO CLI:

```bash
build/qumo validate my_braket_circuit.qasm
build/qumo run my_braket_circuit.qasm --shots 1000 --seed 7
build/qumo transpile my_braket_circuit.qasm --target grid:2x2/sc_cz -o compiled.qasm
```

## What does not cross

- **`#pragma braket ...` directives.** QUMO skips `#pragma braket ...` lines silently on import (including `verbatim` box pragmas and Braket result-type pragmas). Pass observables explicitly to `qumo.expectation` or `build/qumo expect`.
- **`#pragma qumo ...` noise channels.** QUMO writes noise channels, detectors, and observables as `#pragma qumo ...` in OpenQASM 3, which Braket does not interpret. Transfer the noiseless circuit and attach noise on the target side.
- **Non-Pauli noise channels.** Braket writes them as `#pragma braket noise ...`, which QUMO skips. Add them again in QUMO: `amplitude_damping`, `phase_damping` or your own `KrausChannel` with `apply_channel` in Mojo, `#pragma qumo kraus1` / `kraus2` in OpenQASM, `c.kraus1(...)` in Python.
- **Bitstring endianness.** Braket's `"10"` means `q0=1, q1=0`; QUMO's `"10"` means `q1=1, q0=0`. Reverse bitstrings when comparing measurement histograms across the two SDKs.
- **Layouts.** After `qumo.transpile(...)`, the compiled circuit acts on physical qubits; keep `r.initial_layout` and `r.final_layout` to map results back to logical qubits.

## Amazon Braket examples in QUMO

QUMO includes runnable examples adapted from the Amazon Braket examples and algorithm library (among them Simon's algorithm, Deutsch-Jozsa & Bernstein-Vazirani, noise simulation, and ZNE error mitigation) verified against analytic and recorded reference outputs:

```bash
bench/.venv/bin/python examples/run_examples.py --framework braket --list
bench/.venv/bin/python examples/run_examples.py --framework braket
```

See [examples/origins/braket/](../../examples/origins/braket/) for provenance notes and reference numbers.
