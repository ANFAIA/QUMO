# SDK Knowledge Pack: PennyLane <-> QUMO

Status: Reference pack from PennyLane 0.45.1 documentation and QUMO's QML examples (`docs/reference/qml.md`). PennyLane is **not installed** in this repository's Python environment; PennyLane-side calls were not executed here.

## Conventions (silent-bug hazards)

- **Wire order (CRITICAL)**: PennyLane wire `0` is the **most** significant bit (MSB); PennyLane wire `w` corresponds to QUMO qubit `n - 1 - w` when comparing state vectors or bitstrings.
- **Functional QNode vs imperative Circuit**: PennyLane executes a Python function decorated with `@qml.qnode(dev)`; QUMO builds an explicit `Circuit` object and passes it to `qumo.sample`, `qumo.statevector`, `qumo.expectation`, or `qumo.vqe`.
- **Gradients**: PennyLane's `qml.grad` uses autodiff/adjoint/parameter-shift automatically; QUMO provides `qumo.algorithms.gradients` (adjoint and parameter shift).

## API mapping (PennyLane -> QUMO Python)

| Concept | PennyLane | QUMO Python (`import qumo`) |
|---|---|---|
| Circuit | `@qml.qnode(dev)` with `qml.Hadamard(0); qml.CNOT([0, 1])` | `c = qumo.Circuit(2).h(0).cx(0, 1)` |
| Expectation | `return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))` | `qumo.expectation(c, "Z0 Z1")` |
| Counts | `qml.device("default.qubit", shots=1000)` + `return qml.counts()` | `qumo.sample(c, shots=1000, seed=7)` |
| Statevector | `return qml.state()` | `qumo.statevector(c)` (mind wire order) |
| Import QASM | `qml.from_qasm(text)` | `qumo.load(text)` |

## Unmappable or partial constructs (must be reported, never dropped)

- **Torch/JAX hybrid autograd tape integration**: QUMO does not hook into PyTorch/JAX autodiff tapes natively; export QUMO gradients explicitly or report as `not_migrated`.
- **Continuous-variable (photonic) operations (`strawberryfields` / CV gates)**: Not supported in QUMO; report as `not_migrated`.
- **Dynamic mid-circuit classical post-processing inside a QNode**: Map to OpenQASM 3 `Program` where possible, otherwise report as `not_migrated`.
