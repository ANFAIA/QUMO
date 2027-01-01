---
title: Plan: quantum channels as circuit instructions
section: research
status: proposal
---

# Quantum channels as circuit instructions

**Status:** Exploratory SOTA proposal (tracking issue: [#256](https://github.com/ANFAIA/QUMO/issues/256)). Nothing in `qumo/` or `plugins/hardware/` is implemented yet.

## 1. Summary

QUMO should add first-class **quantum channel (CPTP map)** instructions on one or two qubits, placed on a circuit like a gate, that the compiler lowers into something hardware can execute. The author of the circuit states the intended map; the compiler picks the realization:

1. **Randomised / enumerated unitaries** when exact (zero extra qubits),
2. **Stinespring dilation** (coherent circuit with 1–2 ancillas),
3. **Measure-and-branch** (at most 1 ancilla + mid-circuit `MEASURE`/`RESET`/`c_if`),
4. **Opt-in signed mixtures (quasi-probability)** for unbiased expectation values without ancillas.

Channels as circuit instructions already exist for simulators, and standalone compilers from channels to coherent ancilla circuits already exist. What is missing across the ecosystem is the piece in between: a first-class circuit instruction whose meaning is *"make this CPTP map happen"* and which lowers to randomised gates, an ancilla, or mid-circuit feed-forward depending on the channel and target capabilities.

## 2. Landscape (checked 2026-12-31)

Checked against `samplomatic` 0.22.0 and `qiskit` 2.6.3:

| Project / piece | What it does | What is missing |
|---|---|---|
| Qiskit `Kraus` instruction | Sits on a circuit for simulation | `transpile` to a hardware basis fails (`unable to synthesize kraus`) |
| [Samplomatic](https://pypi.org/project/samplomatic/) `InjectNoise` | Draws from a Pauli-Lindblad map inside a twirled box (reproduces depolarizing within sampling error) | Pauli-Lindblad maps only, framed as noise |
| Samplex `parameter_values` | Different gate angles per randomization (reproduces a mixture of non-Clifford unitaries) | User draws angles by hand; circuit does not record the channel |
| Samplomatic annotations | Fixed table of supported types | Custom channel annotation raises `BuildError` |
| [UniversalQCompiler](https://arxiv.org/abs/1904.01072) (2019) | Compiles channels to circuits, exports OpenQASM | Mathematica package, not a circuit instruction |
| [ChannelIR](https://arxiv.org/abs/2605.23358) (May 2026) | Compiler with channels as first-class objects on Qiskit | Coherent ancilla circuits only; no randomization or mid-circuit measurement/reset in reviewed sections *(verify exact citation before publication)* |

## 3. Where QUMO stands today

QUMO already has `KrausChannel` (`qumo/ir/kraus.mojo`) and `Circuit.apply_channel` (`qumo/ir/circuit.mojo`), which validate trace preservation ($\sum_k K_k^\dagger K_k = I$) and execute on the density-matrix and trajectory simulators via `Op.KRAUS1` / `Op.KRAUS2`.

Because those opcodes represent **hardware noise** (`op_is_noise == True`), every hardware path discards or rejects them:

- Hardware plugins refuse circuits with noise ops ("hardware brings its own noise").
- OpenQASM 2 export replaces noise ops with comments.
- Compiler passes leave them in place and never lower them.

That behavior is right for noise models and wrong for an intended CPTP operation. Intended channels therefore need their own non-noise opcodes rather than a flag on `KRAUS1`/`KRAUS2`.

## 4. Proposed design

### 4.1 IR opcodes and side table

- Add **two opcodes** — `Op.CHANNEL1` and `Op.CHANNEL2` — placed after `Op.TICK` in `qumo/ir/gates.mojo` (preserving `rl/qrl/gates.mojo` synthesis opcodes). Keeping 1q and 2q separate keeps `op_arity(k)` a pure function of the opcode `k` across `routing.mojo`, `draw.mojo`, `json.mojo`, `qasm_emit.mojo`, and `qir.mojo`.
- `op_is_noise(k)` is `False` and `op_is_unitary(k)` is `False`.
- Store the channel payload in a side table on `Circuit`, preserving the representation supplied by the user: either a **unitary mixture** `[(p_i, U_i)]` (validated: $p_i \ge 0$, $\sum_i p_i = 1$, $U_i^\dagger U_i = I$) or **Kraus operators** `[K_k]` (validated: $\sum_k K_k^\dagger K_k = I$), with stable `QM-Exxx` diagnostics.

```python
# Proposed Python API (exploratory, not implemented)
c = qumo.Circuit(2).h(0).cx(0, 1)
c.channel(qumo.mixture([(0.9, I), (0.1, V)]), 0)   # randomised / enumerated gates
c.channel(qumo.kraus([K0, K1]), 1)                 # ancilla dilation or measure-and-branch
program = qumo.lower_channels(c, target)           # template + weighted sampler
```

### 4.2 Lowering routes

1. **Randomised / enumerated unitaries (exact, 0 ancillas):**
   - For **1q channels**: every unital channel ($\mathcal{E}(I) = I$) is a convex mixture of at most four unitaries, recoverable via a single $3 \times 3$ SVD on the affine Bloch map.
   - For **2q channels**: v1 uses this route when the user supplies an explicit unitary mixture.
   - **Template representation:** a single symbolic `U(theta, phi, lam)` slot per 1q channel instance (using QUMO's existing `Parameter` / `bind` machinery); for 2q mixtures, either a KAK/Cartan template (3 CX + 15 parameters) or a small discrete circuit-variant table when the mixture is a finite set of simple gates (e.g. `{I, CX}`).
   - **Deterministic enumeration before Monte Carlo:** when the product of mixture sizes across channels $\prod_j K_j$ fits within the randomization budget $R$ (e.g., 4 unitaries for a single 1q channel), enumerate all branches deterministically with exact weights $w_r = \prod_j p_{j, k_j}$. Only fall back to stratified / Monte Carlo sampling when $\prod_j K_j > R$, eliminating unnecessary draw-count variance.
2. **Stinespring dilation (exact, 1–2 ancillas, coherent):** for non-unital channels on targets without mid-circuit measurement/reset.
3. **Measure-and-branch (exact, $\le 1$ ancilla + `MEASURE`/`RESET`/`c_if`):** following [Iten, Colbeck & Christandl](https://arxiv.org/abs/1609.08103) and [Shen et al.](https://arxiv.org/abs/1611.03463), selected when the target supports dynamic circuits.
4. **Opt-in signed mixtures / quasi-probability (0 ancillas, unbiased expectations only):** e.g., amplitude damping ($\gamma = 0.3$) as `{I, Z, reset}` with weights `(0.768, -0.068, 0.3)` and shot overhead $\gamma_{\ell_1}^2 \approx 1.29\times$. Must be opt-in because individual shots do not follow the physical channel distribution.

### 4.3 Lowered contract and compiler integration

- `lower_channels(circuit, target)` returns a vendor-neutral `LoweredChannelProgram`:
  - `template: Circuit` (symbolic parameters),
  - `param_rows[R, P]`, `weights[R]` (signed `Float64`, supporting exact enumeration, stratified sampling, and future signed mixtures without API breakage), `shots_per_draw`, `seed`,
  - cost metadata: `route`, `extra_ancillas`, `added_2q_gates`, `l1_norm`.
- **Pass ordering:** `lower_channels` runs **before** routing and hardware optimization (`qumo/compiler/routing.mojo` treats non-unitary, non-noise ops as global sequential barriers). Lowering first lets symbolic `U` slots and ancillas be routed cleanly onto physical topologies.
- **No silent drops:** any exporter (OpenQASM 2/3, QIR, hardware plugin) that cannot represent an unlowered `CHANNEL1`/`CHANNEL2` raises a `QM-Exxx` error or lowers first.
- **No vendor in core:** core emits the template and weighted parameter table; `plugins/hardware` (e.g. the IBM plugin) maps it onto Samplomatic / Executor, while other targets run a batch of bound circuits.

## 5. Prototype numerical evidence (pre-implementation)

Small standalone prototypes (plus a 3-qubit QUMO simulator check for dilation):

| Route | Test | Largest error |
|---|---|---|
| Randomise (1q SVD) | 200 random unital 1q channels rebuilt from $\le 4$ unitaries | $10^{-15}$ |
| Dilate | Amplitude damping (4 strengths) in a 3-qubit QUMO circuit vs `kraus1` | $6 \times 10^{-17}$ |
| Measure-and-branch | 200 random 1q channels (4 Kraus ops, 2 rounds, 1 ancilla) | $10^{-15}$ |
| Signed mixture | Amplitude damping (4 strengths) | $2 \times 10^{-16}$ |

Note on shot correlation: in worst-case pure Monte Carlo sampling, 40 draws × 100 shots had ~100× the variance of 4,000 independent shots — motivating deterministic enumeration (when $\prod_j K_j \le R$), stratified sampling, and always reporting `(R, shots_per_draw)` in results.

Nothing has run on real hardware yet; ancilla routes add 2Q gates, resets, and possibly feed-forward whose native noise may exceed the target channel on current devices.

## 6. Phased implementation plan

1. **Instruction & simulation:** add `Op.CHANNEL1`/`Op.CHANNEL2`, side table, JSON and OpenQASM round trip, Mojo and Python builders; reuse the Kraus density-matrix and trajectory kernels. *Done when `channel` and `kraus1`/`kraus2` produce identical density matrices.*
2. **Randomised / enumerated lowering:** add the 1q unital SVD classifier, `LoweredChannelProgram` (`template`, `param_rows`, `weights`), deterministic enumeration + seeded stratified sampler, and an exact analytical Choi-matrix verification check ($\|J_{\text{decomposed}} - J_{\text{target}}\| < 10^{-13}$) alongside statistical convergence tests.
3. **IBM plugin:** map `(template, param_rows)` through the Executor in `plugins/hardware`. *Done when a local run reproduces a known mixture, followed by one maintainer-approved hardware run.*
4. **Ancilla routes:** add Stinespring dilation and measure-and-branch selected by `Target` capabilities, reporting `extra_ancillas` and `added_2q_gates`. *Done when both match the density-matrix oracle.*
5. **Extensions:** opt-in signed mixtures, quantum instruments (channels returning classical outcomes), and multi-qubit channels.

## 7. Open decisions

- [ ] Approve Steps 1 and 2 as the first implementation PR on `sota`.
- [ ] Keep in QUMO first before proposing a channel annotation upstream to Samplomatic (recommended: QUMO first with a working example).
- [ ] Builder naming: `Circuit.apply_channel` already exists for **noise** (`Op.KRAUS1`/`Op.KRAUS2`). Decide between `c.channel(...)` paired with renaming/aliasing `apply_channel` → `apply_noise_channel`, or naming the new method `c.cptp(...)` to avoid ambiguity for users and LLM agents.
