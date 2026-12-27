# SDK Knowledge Pack: Cirq <-> QUMO

Checked against: `cirq-core 1.7.0`, QUMO (Mojo 1.3.0 / `pyqumo`).
Reference docs: `docs/guides/from-cirq.md`, `docs/guides/from-qiskit.md`.

## Conventions (silent-bug hazards)

- **Bit order (CRITICAL)**: Cirq's `LineQubit(0)` is the **most** significant bit (MSB) of a state-vector index and measurement bitstring. QUMO's qubit `0` is the **least** significant bit (LSB). When comparing state vectors or bitstring histograms between Cirq and QUMO, reverse qubit/bit order (or compare Pauli expectation values, which are endianness-independent).
- **Qubit objects & Moments**: Cirq uses `LineQubit` / `GridQubit` / `NamedQubit` grouped in `Moment`s. QUMO uses integer qubit indices `0..n-1` in a flat circuit; topology (`"grid:2x2/sc_cz"`) lives on `Target`.
- **Default precision**: Cirq's `cirq.Simulator()` defaults to `complex64` (`float32`), causing ~1e-7 differences against QUMO's `complex128` (`float64`). Use `cirq.Simulator(dtype=np.complex128)` when checking tight tolerances.
- **Rotation argument order**: Cirq uses curried gates `cirq.rx(0.3)(q0)`; QUMO uses `c.rx(0.3, 0)`.
- **OpenQASM dialect**: Cirq writes and reads OpenQASM 2 (`cirq.qasm`, `circuit_from_qasm`); QUMO reads OpenQASM 2/3 (`qumo.load`) and writes OpenQASM 2 via `c.to_qasm2()`.

## API mapping (Cirq -> QUMO Python)

| Concept | Cirq | QUMO Python (`import qumo`) |
|---|---|---|
| Circuit & qubits | `a, b = cirq.LineQubit.range(2); cirq.Circuit(cirq.H(a), cirq.CNOT(a, b))` | `qumo.Circuit(2).h(0).cx(0, 1)` |
| Rotations | `cirq.rx(t)(a)`, `cirq.ry(t)(a)`, `cirq.rz(t)(a)` | `c.rx(t, 0)`, `c.ry(t, 0)`, `c.rz(t, 0)` |
| Measure | `cirq.measure(a, b, key="m")` | `c.measure_all()` or `c.measure(0, 0)` |
| Sample | `cirq.Simulator(seed=7).run(circuit, repetitions=1000).histogram(key="m")` | `qumo.sample(c, shots=1000, seed=7)` |
| Statevector | `cirq.final_state_vector(circuit)` | `qumo.statevector(c)` (reverse qubit order when comparing) |
| Expectation | `cirq.Simulator().simulate_expectation_values(circuit, [cirq.Z(a)*cirq.Z(b)])` | `qumo.expectation(c, "Z0 Z1")` |
| Parameters | `th = sympy.Symbol("theta"); cirq.resolve_parameters(circuit, {"theta": 1.0})` | `c.ry("theta", 0); c.bind(theta=1.0)` |
| Gateset + routing | `optimize_for_target_gateset` + `RouteCQC` | `qumo.transpile(c, "grid:2x2/sc_cz", level=2)` |
| Noise | `circuit.with_noise(cirq.depolarize(0.02))` | `c.depolarize1(0.02, q)` after each gate |
| Clifford sim | `cirq.CliffordSimulator(seed=7)` | `qumo.sample(c, shots=1000, seed=7)` (auto-selects stabilizer tableau) |
| Mid-circuit meas | `cirq.measure(a, key="k")` + `.with_classical_controls("k")` / `cirq.reset(a)` | OpenQASM 3 `Program` (`if (c[0] == 1) { ... }`, `reset q[0];`) |

## Unmappable or partial constructs (must be reported, never dropped)

- **`Moment` timing semantics**: Flattened in QUMO circuits; report as `approximated` if timing/crosstalk matters.
- **Custom `cirq.Gate` / `FSimGate` / `PhasedXZGate` in QASM 2 export**: Decompose to `{rz, sx, x, cx/cz}` first or report as `not_migrated`.
- **Non-Pauli channels (`amplitude_damp`, `asymmetric_depolarize` with non-Pauli Kraus)**: Report as `approximated` (Pauli twirl) or `not_migrated` for trajectory simulation.
- **Named measurement keys (`key="m1"`, `key="m2"`)**: QUMO uses indexed classical bits; document the classical bit mapping explicitly.
