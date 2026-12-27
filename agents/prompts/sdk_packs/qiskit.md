# SDK Knowledge Pack: Qiskit <-> QUMO

Checked against: `qiskit 2.6.1`, `qiskit-aer 0.18.2`, QUMO (Mojo 1.3.0 / `pyqumo`).
Reference doc: `docs/guides/from-qiskit.md`.

## Conventions (silent-bug hazards)

- **Bit order**: Both Qiskit and QUMO use little-endian ordering (qubit `0` is LSB; leftmost character in a measurement bitstring is the highest classical bit). State vectors compare directly up to global phase.
- **Rotation argument order**: Both put angle first, qubit second (`qc.rx(0.3, 0)` <-> `c.rx(0.3, 0)`).
- **Global phase**: QUMO tracks global phase and writes `gphase(...)` in OpenQASM 3. Compare state vectors/unitaries up to global phase (`|⟨a|b⟩| ≈ 1`).
- **Default seeds & precision**: QUMO CPU statevector uses `complex128` (`float64`). Always pass explicit `seed=` to `qumo.sample` and `StatevectorSampler` when comparing counts.
- **Noise placement**: Qiskit attaches `NoiseModel` to `AerSimulator`; QUMO embeds noise channels directly as circuit instructions (`c.depolarize1(p, q)`) or injects device noise via `emulate(compiled, target, shots)`.

## API mapping (Qiskit -> QUMO Python)

| Concept | Qiskit | QUMO Python (`import qumo`) |
|---|---|---|
| Circuit | `QuantumCircuit(n)` | `qumo.Circuit(n)` |
| 1Q/2Q gates | `qc.h(0)`, `qc.rx(t, 0)`, `qc.cx(0, 1)`, `qc.cz(0, 1)` | `c.h(0)`, `c.rx(t, 0)`, `c.cx(0, 1)`, `c.cz(0, 1)` |
| Measure | `qc.measure_all()`, `qc.measure(q, c)` | `c.measure_all()`, `c.measure(q, c)` |
| Sample | `StatevectorSampler(seed=7).run([qc], shots=1000)` | `qumo.sample(c, shots=1000, seed=7)` |
| Statevector | `Statevector(qc).data` | `qumo.statevector(c)` |
| Expectation | `Statevector(qc).expectation_value(SparsePauliOp("ZZ"))` | `qumo.expectation(c, "Z0 Z1")` |
| Parameters | `th = Parameter("theta"); qc.ry(th, 0); qc.assign_parameters({th: 1.0})` | `c.ry("theta", 0); c.bind(theta=1.0)` |
| Transpile | `transpile(qc, coupling_map=..., basis_gates=..., optimization_level=2)` | `qumo.transpile(c, coupling_map=..., basis=..., level=2)` or `qumo.transpile(c, "line:3/sc_cz", level=2)` |
| Noise | `NoiseModel` + `depolarizing_error(p, 1)` | `c.depolarize1(p, q)` after each gate, or `emulate` for full device |
| Mid-circuit meas / control flow | `with qc.if_test((clbit, 1)):` / `qc.reset(q)` | `Program` via OpenQASM 3 (`if (c[0] == 1) { ... }`, `reset q[0];`) |
| OpenQASM | `qasm3.dumps(qc)` / `qasm3.loads(s)` | `c.to_qasm()` / `qumo.load(s)` |

## Unmappable or partial constructs (must be reported, never dropped)

- **Pulse-level `cal` / `defcal` / `ScheduleBlock`**: No equivalent in QUMO. Report as `not_migrated` and keep the logical gate only if explicitly requested.
- **Non-Pauli Kraus / amplitude-damping channels in trajectory mode**: QUMO's trajectory engine is Pauli-only (`NoiseModel` uses Pauli twirl for T1/T2); exact non-Pauli channels require `density_matrix` for small circuits. Report as `approximated` or `not_migrated`.
- **Vendor-specific runtime sessions / Qiskit Functions / `SamplerV2` cloud options**: Keep QUMO vendor-neutral; point to `docs/guides/hardware-plugins.md` for hardware submission.
- **Custom Python `Instruction` subclasses**: Decompose to standard gates or report as `not_migrated`.
