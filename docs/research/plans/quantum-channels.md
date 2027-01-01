---
title: Plan: quantum channels as circuit instructions
section: research
status: proposal
---

# Quantum channels as circuit instructions

**Status:** Exploratory SOTA proposal (tracking issue: [#256](https://github.com/ANFAIA/QUMO/issues/256)). Nothing in `qumo/` or `plugins/hardware/` is implemented yet.

## 1. Summary

QUMO should add first-class **quantum channel (CPTP map)** instructions on one or two qubits, placed on a circuit like a gate. The author of the circuit states the intended map, and the compiler picks a form that hardware can execute:

1. **Unitary mixture**, enumerated or sampled (no extra qubits),
2. **Stinespring dilation** (coherent circuit with ancillas),
3. **Measure-and-branch** (at most 1 ancilla, with mid-circuit `MEASURE`, `RESET` and feed-forward),
4. **Signed mixture** (quasi-probability, opt-in) for unbiased expectation values without ancillas.

This is for researchers and agent developers who want an open-system step (damping, dephasing, thermalisation, a random unitary) to *happen* on hardware, not to model the noise of that hardware.

Channels as circuit instructions already exist for simulators, and standalone compilers from channels to coherent ancilla circuits already exist. What is missing is the piece in between: a circuit instruction whose meaning is *"make this CPTP map happen"*, lowered to random gates, ancillas or feed-forward depending on the channel and on what the target can do.

## 2. Landscape (checked 2026-12-31)

Checked against `samplomatic` 0.22.0 and `qiskit` 2.6.3:

| Project / piece | What it does | What is missing |
|---|---|---|
| Qiskit `Kraus` instruction | Sits on a circuit for simulation | `transpile` to a hardware basis fails (`unable to synthesize kraus`) |
| [Samplomatic](https://pypi.org/project/samplomatic/) `InjectNoise` | Draws from a Pauli-Lindblad map inside a twirled box (reproduces depolarizing within sampling error) | Pauli-Lindblad maps only, framed as noise |
| Samplex `parameter_values` | Different gate angles per randomization (reproduces a mixture of non-Clifford unitaries) | The user draws the angles by hand; the circuit does not record the channel |
| Samplomatic annotations | Fixed table of supported types | A custom channel annotation raises `BuildError` |
| [UniversalQCompiler](https://arxiv.org/abs/1904.01072) (2019) | Compiles channels to circuits, exports OpenQASM | Mathematica package, not a circuit instruction |
| [ChannelIR](https://arxiv.org/abs/2605.23358) (May 2026) | Channel-first compiler for open-system simulation | Coherent ancilla circuits only; no randomization or mid-circuit measurement and reset in the sections reviewed |

## 3. Where QUMO stands today

QUMO already has `KrausChannel` (`qumo/ir/kraus.mojo`) and `Circuit.apply_channel` (`qumo/ir/circuit.mojo`). They validate trace preservation (Σₖ Kₖ† Kₖ = I) and run on the density-matrix and trajectory simulators through `Op.KRAUS1` / `Op.KRAUS2`.

Those opcodes mean **noise** (`op_is_noise == True`), so the channel never reaches hardware:

- Compiler passes leave them in place and never lower them.
- OpenQASM 2 export replaces them with a comment.
- The hardware plugins refuse the noise ops listed in `SIMULATION_ONLY` (`plugins/hardware/qumo_hardware/compile.py`), because hardware brings its own noise. That list does not contain `kraus1`, `kraus2`, `pauli_channel_2` or `correlated_error`, so by reading the code those are dropped silently in the OpenQASM 2 step. This is an existing bug, separate from this proposal.

Leaving noise out is right for a noise model and wrong for an intended operation. Intended channels therefore need their own opcodes, not a flag on `KRAUS1` / `KRAUS2`.

## 4. Proposed design

### 4.1 Opcodes and side table, with no silent drops

- Add **two opcodes**, `Op.CHANNEL1` and `Op.CHANNEL2`, after `Op.TICK` in `qumo/ir/gates.mojo`. Separate 1q and 2q opcodes keep `op_arity(k)` a pure function of the opcode, and the numbers in `rl/qrl/gates.mojo` do not change.
- `op_is_noise(k)` and `op_is_unitary(k)` are both `False`.
- Store the payload in a side table on `Circuit`, in the form the user gave: a **unitary mixture** `[(p_i, U_i)]` or **Kraus operators** `[K_k]`.

```python
# Proposed Python API (exploratory, not implemented)
c = qumo.Circuit(2).h(0).cx(0, 1)
c.channel(qumo.mixture([(0.9, I), (0.1, V)]), 0)   # unitary mixture
c.channel(qumo.kraus([K0, K1]), 1)                 # dilation or measure-and-branch
program = qumo.lower_channels(c, target)           # variants + weighted rows
```

**An opcode that is neither unitary nor noise is the main risk of Step 1.** Several consumers handle "unitary, measure, reset or noise" and skip anything else. A probe on `sota` (`eee4a95`) added an unassigned opcode (63) before a measurement:

| Consumer | Result today |
|---|---|
| `sample`, `density_evolve`, `sample_branching`, `sample_stabilizer` | **Ignored, no error** |
| `to_qasm` (OpenQASM 3) | Writes `unknown;`, which is not valid |
| `to_qasm2`, `to_qir` | Error (`QM-E552`, `QM-E591`) |

Step 1 must therefore add a predicate such as `op_is_channel(k)` and audit every `op_is_unitary` / `op_is_noise` branch. That includes:

- `has_noise` and `is_dynamic`, which choose the static sampling path,
- `without_noise`, which must keep channels,
- `inverse`, and circuit composition (side-table offset),
- the GPU and Python paths.

Each consumer either executes the channel or raises a `QM-Exxx` error.

### 4.2 Lowering routes

| Route | Applies to | Ancillas | Needs from the target | What is exact |
|---|---|---|---|---|
| **1. Unitary mixture** | Every *unital* 1q channel; 2q only when the user supplies the mixture | 0 | Nothing special | The channel averaged over rows; shots of one row share a unitary |
| **2. Stinespring dilation** | Any channel | ⌈log₂ r⌉ for Kraus rank r: up to 2 for 1q, up to 4 for 2q | Fresh ancillas in state 0 per channel, or `RESET` to reuse them | Every shot |
| **3. Measure-and-branch** | Any channel | At most 1 | Mid-circuit `MEASURE`, `RESET` to reuse the ancilla, feed-forward | Every shot |
| **4. Signed mixture** (opt-in) | Channels with a known signed decomposition | 0 | Depends on the terms | Expectation values only, with shot overhead κ² |

1. **Unitary mixture.** Every unital 1q channel (E(I) = I) is a mixture of at most four unitaries, found with one 3×3 SVD of its Bloch map. A 2q unital channel is *not* always a mixture of unitaries, so this route must not be inferred from unitality for 2q. A 1q slot is one symbolic `U(theta, phi, lam)`, using the existing `Parameter` / `bind` machinery. A 2q mixture uses either a KAK template or one circuit variant per unitary when they are simple gates (for example `{I, CX}`).
2. **Stinespring dilation.** For non-unital channels on targets without mid-circuit measurement.
3. **Measure-and-branch.** Follows [Iten, Colbeck and Christandl](https://arxiv.org/abs/1609.08103), who give a circuit with at most one ancilla for any channel from m to n qubits, and [Shen et al.](https://arxiv.org/abs/1611.03463).
4. **Signed mixture.** κ = Σᵢ |wᵢ|. For example, amplitude damping of strength 0.3 is `{I, Z, reset}` with weights `(0.768, -0.068, 0.3)`, so κ² ≈ 1.29, and it needs `RESET`. It must be opt-in because single shots do not follow the distribution of the physical channel.

### 4.3 Lowered contract

One template plus a parameter table cannot express every route: `{I, CX}` and `{I, Z, reset}` differ in *structure*, not only in angles. One shot count for all rows also wastes shots on unlikely branches: for weights (0.97, 0.01, 0.01, 0.01) it gives only about 27% of the effective shots. `lower_channels(circuit, target)` therefore returns variants and rows, with no vendor types:

```text
LoweredChannelProgram
  variants:  List[Circuit]     # one or more templates, symbolic U(theta, phi, lam) slots
  rows:      [(variant, params, weight, shots)]
  metadata:  route, extra_ancillas, added_2q_gates, l1_norm, seed
```

Routes 2 and 3 return one variant and one row. Results always report the rows and the shots per row.

### 4.4 Shot allocation

Let S be the total shots, R the row budget, K = ∏ⱼ Kⱼ the number of branch combinations with non-zero weight, κ = Σᵣ |wᵣ| and qᵣ = |wᵣ| / κ. **Every row in the program has at least one shot**, so the mean of a row is always defined.

- **Enumerate** when K = 1 or K ≤ min(R, S/10). Each row keeps its exact weight wᵣ and gets ⌈(S - K) · qᵣ⌉ shots. The few shots left over go to the largest weights, so the total is exactly S.
  - A rare row gets at least one shot, because qᵣ > 0.
  - Every row has at least (S - K) · qᵣ shots, so the variance stays within S / (S - K) of the ideal proportional split: at most about 11% above it when K ≤ S/10.
- **Sample** otherwise, with D = min(R, S) seeded draws, stratified per channel and shuffled independently, and at least one shot per draw. Each draw has weight sign · κ / D, *not* the exact branch weight. Keeping exact weights for only the branches that were drawn gives a biased result.
- The switch depends on the number of rows, not on S · minᵣ |wᵣ| < 1. One very rare branch costs a single shot and does not need sampling.
- S < 1 is an error. If a backend returns no valid shots for a row, combining the results raises an error instead of dividing by zero or skipping the row.
- Where a provider uses one shot count for every row, allocate blocks of s shots with the same rule (S/s in place of S, with S a multiple of s) and repeat the row. IBM's `QuantumProgram` works this way: `shots` is set once for the whole program (`qiskit-ibm-runtime` 0.53.0).

**Combining results.** With meanᵣ the mean and countsᵣ(x) the counts of row r, which ran nᵣ shots:

- Expectation values are Σᵣ wᵣ · meanᵣ.
- Probabilities are Σᵣ wᵣ · countsᵣ(x) / nᵣ.
- Do not add raw counts across enumerated rows, even when all weights are positive, because the one-shot minimum makes nᵣ / S differ from wᵣ.

### 4.5 Place in the compiler

`lower_channels` runs **before** layout and routing:

- The router enforces adjacency only for *unitary* 2q ops. In a probe, a 2q Kraus op on qubits 0 and 2 of a 0-1-2 line came out of `transpile` still on `q[0], q[2]`. An unlowered `CHANNEL2` would do the same.
- Ancillas must exist before layout, and the circuit plus its ancillas must fit the target.
- `Target` (`qumo/device/target.mojo`) has no fields for mid-circuit measurement, reset or feed-forward. They must be added before routes can be chosen automatically.

The core emits variants and rows only. `plugins/hardware` maps them to a provider (for IBM, Samplomatic / Executor); other targets run a batch of bound circuits.

### 4.6 Limits of the first version

These cases raise a `QM-Exxx` error:

- **Channels inside runtime loops** (`Program` `WHILE` / `FOR`). One drawn row would repeat the same unitary in every iteration, which is a different channel. For dephasing with p = 0.25 over two iterations, coherence should be 0.25 but would stay at 1.
- **Classically conditioned channels**, until conditions are defined for every route.

### 4.7 Validation and verification

- Mixtures: pᵢ ≥ 0, Σᵢ pᵢ = 1, each Uᵢ unitary. Kraus operators: Σₖ Kₖ† Kₖ = I.
- **Analytical check:** compare the Choi matrices of the target and the lowered program. Use `< 1e-13` only for inputs that are trace preserving to machine precision. `KrausChannel.validate()` accepts deviations up to `1e-9`, and a channel it accepts gave a Choi error of 7e-10, so for user input the tolerance must scale with the deviation of the input.
- **Allocation tests:** every row has at least one shot, the total is exactly S, and a branch with S · qᵣ < 1 is still included without bias.
- **Statistical tests:** seeded convergence of the sampler, in addition to the analytical check.

## 5. Prototype numerical evidence (pre-implementation)

Small standalone prototypes, plus a 3-qubit QUMO simulator check for dilation:

| Part | Test | Result |
|---|---|---|
| Unitary mixture (1q SVD) | 200 random unital 1q channels rebuilt from at most 4 unitaries | Largest error 1e-15 |
| Dilation | Amplitude damping (4 strengths) in a 3-qubit QUMO circuit vs `kraus1` | Largest error 6e-17 |
| Measure-and-branch | 200 random 1q channels (4 Kraus operators, 2 rounds, 1 ancilla) | Largest error 1e-15 |
| Signed mixture | Amplitude damping (4 strengths) | Largest error 2e-16 |
| Enumerated allocation | 4,000 random mixtures, positive and signed, 1 to 59 rows | At least 1 shot per row, total exactly S, variance never above the S / (S - K) bound |
| Sampled allocation | 3 channels (one signed), 36 branches, 12 draws, 40,000 repeats; true value -0.1114 | -0.1115 ± 0.0006 with weight κ / D; 0.0345 (biased) with exact weights on the drawn rows |
| Adding raw counts | 91 rows, 1,000 shots, true value 0.80 | 0.64 from raw counts; weighting each row by wᵣ has no such bias |

Shots of one row share a unitary, so they are correlated. In the worst case, 40 draws × 100 shots had about 100 times the variance of 4,000 independent shots. This is why small mixtures are enumerated and why rows and shots per row are always reported.

Nothing has run on hardware. On current devices the noise of the added 2q gates, resets and feed-forward may exceed the effect of the target channel.

## 6. Phased implementation plan

1. **Instruction and simulation.** Opcodes, side table, the consumer audit of section 4.1, JSON and OpenQASM 3 round trip, Mojo and Python builders, reusing the Kraus density-matrix and trajectory kernels. *Done when a channel and the equivalent `kraus1` / `kraus2` give the same density matrix, and a test over every simulator, exporter and pass shows that none drops a channel silently.*
2. **Unitary-mixture lowering.** 1q unital classifier, `LoweredChannelProgram`, enumeration, sampling and shot allocation. *Done when the Choi check passes for random unital 1q channels and for user-supplied 1q and 2q mixtures, the allocation tests pass, and non-unital input gets a clear error.*
3. **IBM plugin.** Map variants and rows to Samplomatic / Executor in `plugins/hardware`, using equal blocks of shots. *Done when a local run reproduces a known mixture, followed by one hardware run approved by a maintainer.*
4. **Ancilla routes.** Add the `Target` capability fields, then dilation and measure-and-branch. The hardware plugins currently go through OpenQASM 2, which rejects single-bit conditions on a wider register, so feed-forward also needs an OpenQASM 3 path there. *Done when both routes match the density-matrix oracle and report `extra_ancillas` and `added_2q_gates`.*
5. **Extensions.** Signed mixtures, quantum instruments (channels that return classical outcomes), channels in loops, and more qubits.

## 7. Open decisions

- [ ] **Approve Steps 1 and 2 on `sota`.** Suggested: as two PRs, because the Step 1 audit touches many files and is easier to review alone.
- [ ] **QUMO only first, or propose a channel annotation upstream to Samplomatic?** Suggested: QUMO first, with a working example.
- [ ] **Builder name.** Suggested: `c.channel(...)`, with `apply_channel` renamed to `apply_noise_channel` and kept as a deprecated alias. The alternative `c.cptp(...)` avoids the rename, but noise channels are CPTP too, so the name does not separate the two meanings.

## 8. References

- Iten, Colbeck and Christandl, *Quantum Circuits for Quantum Channels* ([arXiv:1609.08103](https://arxiv.org/abs/1609.08103))
- Shen et al., *Quantum Channel Construction with Circuit Quantum Electrodynamics* ([arXiv:1611.03463](https://arxiv.org/abs/1611.03463))
- Iten et al., *Introduction to UniversalQCompiler* ([arXiv:1904.01072](https://arxiv.org/abs/1904.01072))
- Huang, Gao, Zhou and Ying, *A Compilation Framework for Quantum Simulation of Non-unitary Dynamics* (introduces ChannelIR, [arXiv:2605.23358](https://arxiv.org/abs/2605.23358))
