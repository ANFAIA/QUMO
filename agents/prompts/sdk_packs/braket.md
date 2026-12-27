# SDK Knowledge Pack: Amazon Braket <-> QUMO

Status: Reference pack from Amazon Braket SDK documentation and QUMO's Braket-origin examples (`examples/origins/braket/`). `amazon-braket-sdk` is **not installed** in this repository's Python environment; Braket-side calls were not executed here.
Reference doc: `docs/guides/from-braket.md`.

## Conventions (silent-bug hazards)

- **Bit order (CRITICAL)**: Braket writes bitstrings with character `i` = qubit `i` (qubit `0` leftmost / MSB). QUMO uses little-endian bitstrings (highest qubit leftmost). Reverse bitstrings when comparing counts.
- **Rotation argument order (CRITICAL)**: Braket puts **qubit first, angle second** (`bc.rx(0, 0.3)`). QUMO puts **angle first, qubit second** (`c.rx(0.3, 0)`).
- **OpenQASM 3**: Both speak OpenQASM 3 natively (`bc.to_ir(IRType.OPENQASM).source` <-> `qumo.load(...)`). QUMO skips `#pragma braket ...` directives silently.

## API mapping (Braket -> QUMO Python)

| Concept | Amazon Braket | QUMO Python (`import qumo`) |
|---|---|---|
| Circuit | `Circuit().h(0).cnot(0, 1)` | `qumo.Circuit(2).h(0).cx(0, 1)` |
| Rotations | `bc.rx(0, 0.3)` | `c.rx(0.3, 0)` |
| Sample | `LocalSimulator().run(bc, shots=1000).result().measurement_counts` | `qumo.sample(c, shots=1000, seed=7)` |
| Expectation | `bc.expectation(Observable.Z() @ Observable.Z(), target=[0, 1])` | `qumo.expectation(c, "Z0 Z1")` |
| Parameters | `FreeParameter("theta"); bc.make_bound_circuit({"theta": 1.0})` | `c.ry("theta", 0); c.bind(theta=1.0)` |
| Noise | `bc.depolarizing(0, 0.02)` / `apply_gate_noise` | `c.depolarize1(0.02, 0)` |

## Unmappable or partial constructs (must be reported, never dropped)

- **`#pragma braket verbatim` / result-type pragmas**: Skipped on QASM 3 import; pass observables explicitly and document as `approximated` / `not_migrated`.
- **Non-Pauli channels (`AmplitudeDamping`, `PhaseDamping`, custom `Kraus`)**: Braket writes them as `#pragma braket noise ...`, which QUMO skips on QASM 3 import. Re-attach them explicitly in QUMO: `amplitude_damping`, `phase_damping`, or a custom `KrausChannel` with `apply_channel` in Mojo (`docs/guides/extending.md#2-a-custom-noise-channel`), `#pragma qumo kraus1`/`kraus2` in OpenQASM, or `c.kraus1(...)` in Python (`NoiseModel` uses the Pauli twirl for T1/T2).
- **Analog Hamiltonian Simulation (`AnalogHamiltonianSimulation`)**: Map global-drive Rydberg programs to `qumo.ir.analog` / `qumo.sim.rydberg` only if within scope; report local detuning / Aquila-specific fields as `not_migrated`.
