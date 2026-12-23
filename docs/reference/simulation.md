---
title: Simulation
section: reference
status: reference
aliases: [docs/SIMULATION.md]
---

# State-vector simulation (CPU)

`qumo.sim.statevector` (kernels) and `qumo.sim.runner` (execution) implement
QUMO's exact state-vector simulator: double precision, split re/im storage,
SIMD + multi-threaded kernels, gate fusion, and cache blocking with **qubit
reordering** (index-bit swaps). Everything here is plain Mojo on the CPU and
vendor-neutral: it relies only on "there is a cache hierarchy and SIMD
registers", and the two tunables (`W`, `BLOCK_BITS`) are portable constants.

```mojo
from qumo import parse_pauli_sum, sample, evolve, expectation
var sv = evolve(circuit)                  # StateVector, canonical qubit order
var res = sample(circuit, 1000, seed=7)   # res.counts, res.method
var e = expectation(circuit, parse_pauli_sum("Z0 Z1"))
```

`evolve` and `expectation` return one pure state, so they refuse a circuit that has a
`reset`, a noise channel (Pauli noise, Kraus, correlated error) or a measurement
followed by more gates on the measured qubit (QM-E416; classically conditioned gates
are QM-E401). Terminal measurements, barriers, ticks, detectors and observables are
ignored. The same check runs in `GpuStateVector.evolve` and in the exact path of
`run_estimator` (`precision <= 0`; with `precision > 0` it samples, so these circuits run). For
those circuits use `sample` (trajectories) or the density-matrix simulator; to get the
ideal value on purpose, `circuit.without_noise()` returns a copy with the channels removed. The check is
`qumo.sim.runner.check_pure_state_circuit`; `evolve_into` and `build_plan` do not run it
(they are the building blocks that `sample` and the trajectory code call).

A gate angle that is NaN or infinite once `params` are bound (a product `coeff * value` past
the largest double too), or a global phase that is, is QM-E482 on entry to every simulator that
takes rotations (`evolve`, `expectation`, `sample`, `sample_split`, `density_evolve`,
`sample_ptsbe`, `sample_branching`, `mps_evolve`, `propagate_pauli`, the GPU state vector), the
estimator primitive and the gradient and VQE functions (`Circuit.check_finite_angles`). It would
run on as a NaN state, and `sample` returned plausible counts. The stabilizer and Pauli-frame
simulators refuse an angle that is not Clifford, NaN included, with QM-E701. The gradient and VQE
functions refuse a parameter value that is not finite too, once per call (`vqe` at the start
point it runs, given or seeded): an optimiser's own steps are not checked. The building blocks
(`evolve_into`, `build_plan`, the per-step methods of `ExpectationEngine`) and the Mojo
algorithms that call them with their own inputs (the quantum-kernel embeddings, `mpf`) do not
check. Neither does `Circuit.validate()`: the QIR exporter reports such an angle with QM-E591,
`to_qasm` writes it as `inf`, `bind()` and `draw` keep it, and `transpile` turns it into a NaN
global phase. A Program with run-time control flow checks it at the gate that reads it, an `input`
or a variable, with the source line.

## 1. Layers

| Layer | Where | What |
|---|---|---|
| Kernels | `qumo.sim.statevector` (`k1_range`, `kcx_range`, `kswap_range`, ...) | One gate on an index range of any amplitude array. Pair/quad index enumeration with `insert_zero`, `W = 8` SIMD lanes; gates on qubits 0..2 use in-vector lane shuffles / masks (qsim's low-qubit kernels). |
| Drivers | `StateVector.apply_1q`, `apply_cx`, `apply_swap`, ... | One pass (`run_chunks`) per gate over the whole state: on one thread below `PAR_MIN_QUBITS` = 17 qubits, split over the cores from there (handing a sweep to the thread pool costs more than the sweep on a small state; measured in the comment at the constant). Public, stable. |
| Bit swaps | `StateVector.apply_swap_layer(qa, qb)` | Exchanges several pairs of amplitude-index bits in one in-place pass. |
| Plan | `runner.build_plan` -> `List[KOp]` | Unitary part of a circuit; runs of 1-qubit gates are fused per wire into one 2x2 matrix. Also executed by the GPU backend. |
| Executor | `runner.execute_plan` | n < 19: one pass per op (parallel from 17 qubits). n >= 19: `execute_plan_reordered` (below). |
| Entry points | `evolve`, `evolve_into`, `sample`, `expectation` | Static circuits evolve once and sample all shots; dynamic or noisy circuits run per-shot trajectories (gate by gate, `apply_instruction`). |
| Long circuits | `PlanBuilder`, `PLAN_CHUNK_OPS` | `evolve_into` plans and runs 65,536 instructions at a time, so the plan (640 bytes per kernel op) stays under 42 MB whatever the gate count; runs of 1q gates still fuse across the cut. `build_plan` returns the whole plan, as the GPU path needs. |
| Shots in batches | `sample_split(circuit, shot_batches, seed)` | One `SampleResult` per batch, as when a job is spread over several devices. A static circuit is evolved once and one sweep of the amplitudes serves every batch; batch i equals `sample(circuit, shot_batches[i], seed + i)` count for count. Dynamic or noisy circuits run each batch as trajectories. Example: `examples/simulation/split_shots_over_qpus.mojo`. |

### 1.1 Classical bits written more than once

`sample` packs measurement results into a classical register (bit c =
clbit c; keys are Qiskit-style, leftmost = highest clbit). When several
MEASUREs write the same clbit, **the last one in program order wins**, as in
Qiskit/Aer: `x q[0]; measure q[0]->c[1]; measure q[1]->c[1]; measure q[0]->c[0]`
gives `01` on every shot. All samplers agree:

| Path | `SampleResult.method` | How the last write wins |
|---|---|---|
| static (terminal measurements only) | `statevector:static` | `terminal_measure_map(circuit)` keeps one source qubit per clbit (the last MEASURE into it); `TerminalMeasureMap.pack(index)` ORs those bits (`outcome & mask` when every pair is qubit k -> clbit k) |
| per-shot trajectories | `statevector:trajectories` | each MEASURE sets or clears its clbit |
| stabilizer / Pauli frames | `stabilizer`, `pauli_frame` | per-clbit store / records replayed in order (`qumo.sim.stabilizer`, `qumo.sim.dispatch.counts_from_measurements`) |

`terminal_measure_map` is public so that other static samplers (the GPU
state vector) can share the exact semantics. Before 2026-10-12 the static
path ORed every MEASURE into the register, so an earlier 1 survived a later
0 (the example above gave `11`); `tests/test_sim.mojo`
(`test_repeated_clbit_last_write_wins`) covers the reported cases and 150
random circuits against the trajectory path and the stabilizer sampler.

### 1.2 Programs

`qumo.sim.program_runner.sample_program` interprets a `Program` shot by shot: blocks
of quantum ops go to a `ShotBackend`, classical statements run on a `CStore` that is
allocated once per worker, and a shot past `max_iterations` back-edges raises QM-E480.

* A program without runtime regions goes to `sample`, so `Program.from_circuit` gives
  identical counts.
* Otherwise Clifford gates with Pauli noise go to the tableau, and the rest to the state
  vector, through `run_trajectory_ops`, the loop of `sample`, in the same RNG order.
  Pending 1q gates survive block boundaries, and long stretches of static gates run from
  one `build_plan`.
* 'gpu' runs on the CPU with QM-W020, because each shot branches on its own. 'density',
  'ptsbe' and 'frame' are QM-E483: each needs one fixed sequence of operations.
* Shots run in parallel up to `PAR_SHOTS_MAX_QUBITS` qubits, each on `rng.split(shot)`,
  so the counts do not depend on the number of workers. Above that, shots run in series
  and the kernels in parallel.

The classical rules are in [Control flow and classical variables](control-flow.md).

## 2. Cache blocking with qubit reordering

Above 2^19 amplitudes (8 MiB) the state no longer fits in cache and a pass
per gate is memory-bound. The executor therefore splits the amplitude index
into **local** bits `[0, nb)` and **global** bits `[nb, n)`, with
`nb = min(BLOCK_BITS = 15, n - 5)`: a block is 2^15 amplitudes = 512 KiB
(fits L2) and there are at least 32 blocks so every core gets work. A
*block pass* loads each block once and applies a whole run of ops to it while
it is resident (`_apply_run`, one parallel task per block).

### 2.1 The logical -> physical invariant (`QubitMap`)

During execution the state is stored under a permutation of the index bits:
logical qubit `q` lives at physical bit `l2p[q]` (`p2l` is the inverse).
Every op is translated to physical bits right before it runs (`_phys`).
Invariant: *amplitude `i` of the physical array is the amplitude of the
logical basis state obtained by moving bit `l2p[q]` of `i` to position `q`*.

### 2.2 Which ops can run inside a block

An op runs in a block pass when every qubit it acts on **non-diagonally** is
local (`_op_need`). Diagonal factors and controls on global bits are
constant inside a block (read from the block's base index), so they never
force a data movement:

| Op | Must be local |
|---|---|
| fused 1q matrix | its qubit, unless the matrix is diagonal |
| CX / controlled-1q | the target (control may be global) |
| CZ / CP / RZZ | nothing (diagonal) |
| diagonal controlled-1q (CRZ, CP-like) | nothing |
| dense 2q (RXX, iSWAP, ECR, ...) | both qubits |
| SWAP | nothing: it is a **relabel** of the map, no data moves |
| 3q gates (CCX, CSWAP, CCZ) | applied as one full-state pass (physical qubits) |

`apply_kop_block` contains the global-bit variants (e.g. CX with a global
control = X on the target in blocks whose control bit is 1; RZZ with one
global bit = a diagonal 1q phase on the local bit).

### 2.3 Scheduling

* Greedy, in plan order, with commutation: pending ops are scanned (up to
  `REORDER_WINDOW = 4096`); an op that cannot run blocks its wires, later ops
  on other wires may still run (gates on disjoint wires commute).
  `_collect_run` gathers every op that can run now into one block pass.
* When the head op needs a global bit, `_select_local` scans ahead and builds
  the set S of <= nb physical bits that lets the longest dependency-respecting
  stream of upcoming ops run (lookahead). If that saves at least
  `SWAP_GAIN_FIRST = 4` (first remap, which must also pay for the final
  restore) or `SWAP_GAIN = 2` (later remaps) full-state passes, ONE
  `apply_swap_layer` pass exchanges the global bits of S with local bits.
  Otherwise the head op runs as one full-state pass.
* Victims (local bits that become global): bits >= 3 first (an in-vector
  bit would cost an extra pass in the swap layer), then the bit whose next
  use is farthest away (Belady), ties -> the higher bit (longer contiguous
  runs in the swap pass).
* The "bits >= 3 first" rule is only a preference: when S fills the whole
  block there is no spare local bit >= 3 and in-vector bits 0..2 must go
  (one extra vectorized full-state pass each at swap-in, and usually again
  in the restore). In that case (`nb >= 6`) the selection is recomputed
  with bits 0..2 pinned local (they occupy 3 of the nb slots) and the pinned
  set is used when it loses at most as many upcoming ops as lane victims it
  avoids and still meets the gain threshold. Lane pairs remain possible
  (`ReorderStats.vector_pairs` counts them).

### 2.4 Restore at the end

When the plan is done, the permutation is undone so callers always see the
canonical little-endian order (qubit k = index bit k). Any permutation is
the product of two involutions: each cycle `c_0 -> c_1 -> ... -> c_{m-1}`
(data at `c_i` must move to `c_{i+1}`) is written as `tau2 o tau1` with
`tau1: c_i <-> c_{-i}` and `tau2: c_i <-> c_{1-i}`, so the restore is at most
two swap layers (a 2-cycle needs only one; the identity needs none, e.g. when
SWAP gates cancel). Cycles start at their lowest bit, which `tau1` fixes, so
qubits 0..2 mostly appear in a single layer.

### 2.5 Which APIs see which order

| API | Qubit order |
|---|---|
| `evolve`, `evolve_into`, `expectation`, `sample` (static and trajectories) | canonical (logical) |
| `execute_plan`, `execute_plan_reordered[_stats]` | canonical on return |
| `StateVector` methods (`probabilities`, `sample`, `expectation`, `measure`, `reset_qubit`, `apply_*`) | whatever the array holds; always canonical outside the executor |
| `apply_kop_block`, `_apply_run`, `QubitMap` | physical (executor internals) |

Nothing outside `execute_plan_reordered_stats` ever observes a permuted
state, so measurement, reset, feed-forward, noise, adjoint gradients
(`qumo.algorithms`), the Python extension and the GPU backend are unaffected.

### 2.6 Introspection

`execute_plan_reordered_stats(sv, plan, nb) -> ReorderStats` runs the
executor and reports `block_passes`, `block_ops`, `global_ops`,
`swap_layers`, `swapped_bits`, `relabels`, `restore_layers`, `restore_pairs`,
`restore_min_bit` and `vector_pairs` (pairs with an in-vector bit 0..2, at
swap-in or restore: each is one extra vectorized full-state pass). Example
(QFT, 24 qubits, nb = 15): `block_passes=2, block_ops=300, global_ops=0,
swap_layers=2, swapped_bits=18, relabels=12, restore_layers=2,
restore_pairs=20, vector_pairs=3` - the 312-gate circuit costs 2 block
passes + 2 swap-in passes + 2 restore passes + 3 vectorized lane passes
instead of ~300 passes (the 3 lane pairs come from QFT's final SWAPs of
qubits 0..2, which are relabels).

In-vector pairs before / after the pinned re-selection of §2.3
(deterministic counts, nb = 15, `vector_pairs` / swap-in layers / restore
layers):

| circuit | before | after |
|---|---|---|
| layered 20 | 4 / 1 / 1 | 0 / 2 / 2 (and one more block pass) |
| layered 22 | 6 / 2 / 2 | 0 / 2 / 2 |
| layered 24 | 6 / 2 / 2 | 0 / 2 / 1 |
| qft 20 / 22 / 24 | 5 / 6 / 6 | 3 / 5 / 3 (swap-in and restore layers unchanged) |
| random 20 / 22 / 24 | 7 / 10 / 11 | 5 / 7 / 7 (swap-in layers unchanged) |

Wall time of the two variants was within noise on the loaded development
machine (interleaved, order flipped every round): 22 qubits, 15 rounds at
load 44-69: the new variant won 28 of 45 paired runs, medians 0.99-1.07x;
24 qubits, 6 rounds at load 37-48: 9 of 18, medians 0.96-1.03x; 22 + 24
qubits, 7 rounds at load 15-48: 26 of 42, medians 1.00-1.15x. The change is
kept because it removes passes by count and, by construction, gives up at
most one op per avoided lane pass; no wall-time gain is claimed.

## 3. `apply_swap_layer`: index-bit swaps

`apply_swap_layer(qa, qb)` applies the disjoint SWAPs `(qa[i], qb[i])`
together, i.e. exchanges amplitude-index bits (cuStateVec `swapIndexBits`,
Aer chunk swap). All 2k positions must be distinct and in `[0, n)`
(QM-E407).

* Pairs whose low bit is an in-vector bit (0..2) run as one vectorized SWAP
  pass each (lane shuffles / masked selects in `kswap_range`). A combined
  pass for all such pairs was implemented and measured no faster (per-group
  overhead; vectors 2^y apart alias the same cache set), so it was dropped.
* All other pairs run in ONE pass. Writing an index as `(rest, H, P, low)`
  with `H` = the high bits of the pairs, `P` = the low bits and `low` = the
  `2^r` contiguous amplitudes below the lowest swapped bit `r`, the
  permutation exchanges the run at `(H=h, P=p)` with the run at `(H=p, P=h)`.
  Runs with `h == p` are fixed points and are never touched, so a k-pair
  layer reads and writes a fraction `1 - 2^-k` of the state exactly once.
* Runs are swapped directly with vector loads/stores (`_swap_runs`); when a
  run is shorter than a 128-byte line (`r = 3`) the lowest pair is folded
  into a 2x2 tile so both halves of each line are used while resident. Runs
  longer than `2^SWAP_RUN_BITS = 4096` amplitudes are cut into work items so
  that every core gets work even when only one or two runs move.
* **Memory: none.** No scratch buffer, no allocation proportional to the
  state or to the run length; the only allocations are O(2^k) bit-deposit
  tables.

## 4. Numbers

All numbers: Apple M5 (10 cores, 32 GB), fp64, `evolve()` wall time
(plan + execution), 2026-10-12, on a **shared, heavily loaded machine**
(1-minute load average 22-44 during the QUMO runs). Baseline = the
pre-reorder simulator (cache blocking only for runs of ops on qubits < 15),
built from the same tree with the old `runner.mojo` / `statevector.mojo`.
Baseline and new binaries were alternated back-to-back (order flipped every
round), 3 rounds; the table shows the median and the three samples.

**layered** (10 x [ry+rz on every qubit, CX brick]; the original benchmark)

| qubits | baseline s | reordered s | speedup |
|---|---|---|---|
| 20 | 0.087 (0.087, 0.097, 0.087) | 0.044 (0.090, 0.038, 0.044) | 1.99x |
| 22 | 0.577 (0.470, 0.593, 0.577) | 0.364 (0.302, 0.364, 0.420) | 1.58x |
| 24 | 2.460 (2.460, 3.495, 2.245) | 1.840 (1.840, 2.710, 1.793) | 1.34x |
| 26 | 12.66 (12.62, 12.66, 13.82) | 8.18 (7.54, 8.18, 11.05) | 1.55x |

**qft** (h + cp on every pair + final swaps; most cp gates touch high qubits)

| qubits | baseline s | reordered s | speedup |
|---|---|---|---|
| 20 | 0.028 (0.028, 0.026, 0.052) | 0.022 (0.025, 0.020, 0.022) | 1.30x |
| 22 | 0.268 (0.256, 0.268, 0.337) | 0.100 (0.100, 0.091, 0.108) | 2.68x |
| 24 | 1.566 (1.511, 1.566, 1.680) | 0.823 (0.823, 0.857, 0.625) | 1.90x |
| 26 | 7.51 (8.65, 6.65, 7.51) | 4.21 (4.21, 4.77, 4.17) | 1.78x |

**random** (10 x [u3 on every qubit, CX on a random perfect matching])

| qubits | baseline s | reordered s | speedup |
|---|---|---|---|
| 20 | 0.120 (0.110, 0.141, 0.120) | 0.057 (0.057, 0.055, 0.062) | 2.09x |
| 22 | 0.834 (0.689, 0.836, 0.834) | 0.342 (0.303, 0.342, 0.399) | 2.44x |
| 24 | 4.114 (4.672, 4.114, 3.806) | 2.415 (2.783, 2.120, 2.415) | 1.70x |
| 26 | 16.50 (15.09, 16.50, 16.59) | 11.42 (11.42, 8.24, 11.43) | 1.45x |

Below 19 qubits the executor is unchanged (one parallel pass per op); A/B
medians at 14/16/18 qubits were within the run-to-run spread (2-5x between
repetitions of the same binary under this load).

Absolute times are 2-3x above the quiet-machine figures quoted in the
README (e.g. layered 26: 5.65 s baseline) because of the load; the ratios are
what the interleaving protects.

The tables above rest on 3 samples per configuration and the spread is wide
(e.g. layered 26 reordered: 7.54-11.05 s). An independent re-run on the same
machine under heavier load confirms the direction but with smaller ratios
(baseline / reordered, medians):

| run | layered | qft | random | reordered faster |
|---|---|---|---|---|
| 22 q, 5 rounds, load 141-276 | 1.19x | 1.56x | 1.53x | 15/15 rounds |
| 24 q, 5 rounds, load 141-276 | 1.26x | 1.53x | 1.14x | 13/15 rounds |
| 26 q, 3 rounds, load 44-83 | 1.22x | 1.57x | 1.27x | 9/9 rounds |

Treat the speedups as "1.1-2.7x depending on load and family"; a quiet
machine is needed for tighter numbers.

**Where the time goes** (24 qubits, instrumented copy): block passes
dominate (L2-resident compute); each swap-in layer costs ~0.02-0.04 s
(about half a streaming pass); the restore 0.04-0.09 s (more when it must
move in-vector bits 0..2, e.g. after QFT's final reversal). A swap layer with
3 in-vector pairs measured 0.033-0.058 s against 0.014-0.017 s for a 4-pair
layer on bits >= 3 (24 qubits, load ~87), which is why lane victims are
avoided (§2.3).

**Swap-layer memory/time fix** (`apply_swap_layer` with the lowest swapped
bit r >= 10 used to allocate and zero-fill a 4 x 2^r-double staging buffer
per task and copy fixed-point tiles out and back; reached via the final
restore whenever the permutation cycles only among high bits):

| case | before (buffered tiles) | after (in-place runs) |
|---|---|---|
| peak RSS, 24 q, `evolve` with a final SWAP of the top two qubits | 781 MB | 269 MB (= the state) |
| peak RSS, 26 q, same | 2057-2723 MB | 1037 MB (= the state) |
| `apply_swap_layer([22],[23])`, 24 q (median of 3x5) | 0.035 s | 0.0049 s (apply_swap: 0.0039 s) |
| `apply_swap_layer([14],[23])`, 24 q | 0.0117 s | 0.0050 s (apply_swap: 0.0040 s) |
| 4 pairs `[3..6] <-> [23..20]`, 24 q | 0.0146 s | 0.0119 s (4 x apply_swap: 0.025 s) |

**QUMO vs Qiskit Aer** (qiskit-aer, `AerSimulator(method="statevector",
precision="double")`, default fusion and threads; `bench/bench_sv_aer.py`
builds the identical circuits). QUMO (reordered) and Aer were alternated
back-to-back, 3 rounds, load average 27-45. Aer wall time includes
`run().result()`; its own `time_taken` (one extra run, `--aer-internal`) is
within noise of the wall time, so harness overhead is not what separates them.

| family | qubits | QUMO s | Aer wall s | Aer internal s | Aer / QUMO |
|---|---|---|---|---|---|
| layered | 24 | 1.50 (1.50, 1.29, 1.63) | 3.94 (3.74, 3.94, 4.53) | 4.35 | 2.63x |
| layered | 26 | 7.07 (7.07, 4.61, 7.12) | 15.68 (17.40, 13.89, 15.68) | 15.22 | 2.22x |
| qft | 24 | 0.73 (0.68, 0.77, 0.73) | 2.95 (2.95, 3.08, 2.87) | 3.43 | 4.05x |
| qft | 26 | 4.71 (6.55, 3.44, 4.71) | 13.95 (15.72, 13.95, 13.80) | 15.28 | 2.97x |
| random | 24 | 1.65 (1.95, 1.65, 1.25) | 3.99 (4.42, 3.16, 3.99) | 4.02 | 2.41x |
| random | 26 | 10.45 (7.50, 10.45, 12.28) | 14.39 (14.39, 13.28, 16.36) | 14.71 | 1.38x |

The `random` family at 26 qubits has the smallest margin (1.4x, and the
widest QUMO spread, 7.5-12.3 s). Every layer puts a dense u3 on all qubits and
CX on random pairs, so the executor needs a swap-in layer per circuit layer
(6 at 24 qubits) and each block pass applies one dense 1q matrix per qubit.
Aer fuses several gates into one dense multi-qubit matrix, which plausibly
helps most on this family; multi-qubit fusion is not implemented in QUMO yet
(see Limitations), so that explanation is not measured.

## 5. Reproducing

```bash
make bench-sv                                    # layered, QUMO 16..26 + Aer
.venv/bin/mojo build -I . -o build/bench_sv bench/bench_sv.mojo
./build/bench_sv 26 qft 20 3                     # nmax family nmin reps (median)
bench/.venv/bin/python bench/bench_sv_aer.py 26 qft 20 3   # same circuits on Aer
bench/.venv/bin/python bench/bench_sv_aer.py 26 qft 20 3 --aer-internal
```

`bench/bench_sv_aer.py` rebuilds the `layered`, `qft` and `random` circuits
gate for gate (the `random` family uses the same 64-bit LCG); the final
amplitudes of both sides were checked to agree to 1e-15 at 5 and 8 qubits.
For A/B comparisons on a shared machine, alternate the two binaries
back-to-back, repeat >= 3 times, report medians and the load average.

## 6. Noise beyond per-shot trajectories

### Noise channels and the pragma syntax

Noise is part of the circuit: a channel is an instruction placed where the error
happens. Each one has a `Circuit` method and an OpenQASM form, a `#pragma qumo`
line that other OpenQASM tools skip. `to_qasm` writes the same lines back.

| Channel | Mojo (`Circuit` method) | OpenQASM 3 |
|---|---|---|
| X, Y or Z error with probability p | `c.x_error(p, q)`, `c.y_error(p, q)`, `c.z_error(p, q)` | `#pragma qumo x_error(0.01) q[0]` |
| 1-qubit depolarizing (X, Y, Z with p/3 each) | `c.depolarize1(p, q)` | `#pragma qumo depolarize1(0.02) q[0]` |
| 2-qubit depolarizing (15 Paulis with p/15 each) | `c.depolarize2(p, a, b)` | `#pragma qumo depolarize2(0.05) q[0], q[1]` |
| 1-qubit Pauli channel | `c.pauli_channel_1(px, py, pz, q)` | `#pragma qumo pauli_channel_1(0.01, 0.02, 0.03) q[1]` |
| 2-qubit Pauli channel, 15 probabilities IX, IY, IZ, XI, ... ZZ | `c.pauli_channel_2(probs, a, b)` | `#pragma qumo pauli_channel_2(p1, ..., p15) q[0], q[1]` |
| Correlated Pauli error (Stim's `E`), and its `ELSE` | `c.correlated_error(p, qubits, letters)` | `#pragma qumo correlated_error(0.01) x q[0], z q[1]`, `#pragma qumo else_correlated_error(0.02) z q[0]` |
| Any 1- or 2-qubit channel by Kraus matrices | `c.apply_channel(KrausChannel, q0, q1=-1)` | `#pragma qumo kraus1 "name" (re, im, ...) q[0];`, `#pragma qumo kraus2 "name" (re, im, ...) q[0], q[1];` |
| Noise under a classical condition | `c.c_if(clbit, value)` after the channel | `#pragma qumo if (c[0] == 1) x_error(0.1) q[1];` |

Rules of the pragma lines: the trailing `;` is optional, `pragma qumo ...` without
the `#` is accepted, and arguments may be constant expressions (`sqrt(0.7)`, `pi/4`). Kraus values are (real, imaginary) pairs, row-major, one matrix after the
other: 8 numbers per matrix for `kraus1`, 32 for `kraus2`; the channel must preserve
the trace (QM-E414). A malformed pragma is QM-E560. Related, non-noise pragmas
(`detector`, `observable`, `tick`, `param`) are in [AI-native interface](ai-native.md#qumo-pragmas)
and [Error correction](qec.md). Worked examples: step 5 of [Tutorial: your first hour](../guides/tutorial.md),
[`examples/noise_and_mitigation/noisy_bell.qasm`](../../examples/noise_and_mitigation/noisy_bell.qasm),
and a custom Kraus channel in [Extending QUMO](../guides/extending.md#2-a-custom-noise-channel).

Which sampler runs a noisy circuit: `sample()` always uses state-vector trajectories
(one error pattern per shot) and accepts every channel above. `sample_auto`
(`qumo.gpu.dispatch`) and the CLI switch to Pauli frames or the tableau when the
circuit is Clifford with Pauli noise; those refuse Kraus channels (QM-E414). To
derive channels from a device's error rates instead of writing them by hand, use
`NoiseModel` + `apply_noise_model` (`qumo.noise.characterization`) or `emulate` below.

### Simulators for noise

`sample()` draws one Pauli error pattern per shot and evolves one state per shot.
Three opt-in simulators cover what that cannot do cheaply:

| | `sample_ptsbe` (`qumo.sim.ptsbe`) | `density_evolve` (`qumo.sim.density`) | `sample_branching` (`qumo.sim.branching`) |
|---|---|---|---|
| State | a state vector per distinct error pattern | rho on 2n qubits | one Clifford frame and a sparse amplitude list |
| Noise | Pauli, exact | Pauli and Kraus, exact, no sampling | Pauli, per shot |
| Limit | static circuits (QM-E409), 2^n | 15 qubits, 16 GiB (QM-E410) | 2^20 branches (QM-E412), 512 qubits |
| Classical conditions | no | no (QM-E411) | yes |
| Cost follows | distinct patterns | 4^n | non-Clifford rotations that do not commute |

**Pattern grouping.** The chance of a Pauli pattern does not depend on the state, so
all patterns can be drawn first and identical ones grouped, which CUDA-Q calls
pre-trajectory sampling. Patterns sharing a prefix share its evolution (the
simulation walks a trie), and the output has the distribution of `sample()`: against
the exact density matrix, 200000 shots of a 6-qubit noisy GHZ differ by TV 0.0025
with 699 patterns. `plan_trajectories` counts patterns without simulating.
`max_trajectories` caps them and the result says it is biased. On a 16-qubit
layered circuit with 20000 shots (`bench/crosscheck/tier1.py ptsbe`):

| p | distinct patterns | error-free shots | speedup over `sample()` |
|---|---|---|---|
| 1e-4 | 203 | 19758 | 213x |
| 1e-3 | 939 | 17403 | 94x |
| 1e-2 | 9189 | 4757 | 5x |

Nothing changes for callers of `sample()`. `qumo.noise.emulate` uses this path.

**Density matrix.** Entry i + 2^n j of a 2n-qubit `StateVector` is rho_ij, so a gate
is U on qubit q and conj(U) on q + n with the same kernels. A channel is one dense
S = sum_k K_k (x) conj(K_k), so its cost does not grow with the number of Kraus
operators. Measurements are non-selective: rho has no branch to follow, so
classical conditions raise QM-E411, and `sample_density` needs terminal
measurements. Six random 5-qubit noisy circuits match Aer's `density_matrix` to
6e-16. `Circuit.apply_channel(KrausChannel, q0, q1=-1)` adds a channel;
`amplitude_damping`, `phase_damping` and `thermal_relaxation` (rho_11 = exp(-t/T1),
rho_01 = exp(-t/T2)) are in `qumo.ir.kraus`. `sample()` runs Kraus channels as
unbiased quantum trajectories; stabilizer and frame simulators refuse them (QM-E414).

**Stabilizer branching.** QDK 1.32's idea: the state is C sum_x a_x |x>. Clifford
gates change C only, and a rotation exp(-i t/2 P) acts on the amplitudes through
C^dag P C, at most doubling them. QDK's measurement keeps projected pairs, so a
measurement can double the list too. Here the frame absorbs the projection with
the column operations of the tableau measurement, so each pair collapses to one
string and measuring never grows the list: 30 qubits of a T-rotated GHZ state stay
at 2 branches to the last measurement. Every Pauli expectation matches the state
vector on random Clifford + rotation circuits to 1e-9. 200 shots of 400 qubits with
12 T take about 0.01 s. `qumo.ft.emulate.run_physical` picks it past 26 qubits.

`qumo.noise.emulate.emulate(circuit, target, shots, seed)` is the device-level entry
point: it checks conformance, builds `NoiseModel.from_target`, drops unused physical
qubits and runs the cheapest exact sampler; `method` in the result says which.

From the command line, `build/qumo emulate <file> --target SPEC [--shots N] [--seed S]`
does the same and compiles the circuit first when it does not fit the target (it
says so; `--no-compile` makes that an error, QM-E615). The output gives the counts,
the method, and the estimated fidelity of the circuit on the device; with `--json`
the fields are `counts`, `method`, `shots`, `seed`, `num_qubits`, `compiled`,
`estimated_fidelity` and `target` (the MCP tool `qumo_emulate` returns the same).

### Pauli propagation (Heisenberg picture)

`propagate_pauli(circuit, observable, options, params)` (`qumo.sim.pauli_prop`)
computes <0^n| U^dag O U |0^n> without a state: it walks the circuit backwards and
replaces each Pauli string P of O by G^dag P G. A Clifford opcode maps one string
to one (the shared table `qumo.ir.clifford_table.clifford_heisenberg`); a rotation
exp(-i t G/2) leaves commuting strings alone and turns an anticommuting one into
cos(t) P + sin(t) (-i P G). Other gates are rewritten exactly as rotations and
Cliffords (T, U, CP, CRX/CRY/CRZ, CH, CCX, CCZ, CSWAP); X/Y/Z_ERROR,
PAULI_CHANNEL_1 and DEPOLARIZE1/2 multiply each string by 1 - 2 (probability of the
anticommuting Paulis), which is exact. The method and its error bound are those of
Rudolph et al., [arXiv:2505.21606](https://arxiv.org/abs/2505.21606) (PauliPropagation.jl).

| Option | Effect |
|---|---|
| `min_abs_coeff` (default 0, off) | drop strings with \|c\| below it after every gate |
| `max_weight` (default -1, off) | drop strings on more qubits than it after every gate |
| `max_terms` (default 2^22) | hard cap: QM-E436 when more strings survive a gate; memory peaks at about 140 bytes per string of the cap (600 MB at the default) |

The result holds `expectation`, the propagated operator (`observable`),
`discarded_terms` and `discarded_abs_sum`, the sum of |c| over every dropped
string. In exact arithmetic |exact - expectation| <= `discarded_abs_sum`, for any
angles, noise included, and the same holds for the returned operator evaluated in
any other state (a dropped piece D contributes |Tr(rho D)| <= ||D|| <= sum |c|, and
unitaries and Pauli channels do not increase the norm). It is a worst-case bound, not an estimate: on the random circuits of
`tests/test_pauli_prop.mojo` the actual error averages 1.6% of it, and on the
32-qubit, 32-layer example below it is 3.3, larger than the range of the
observable, so it says nothing there. With no truncation (`is_exact()`) nothing is
dropped but exact zeros.

Numbers (`tests/test_pauli_prop.mojo`, `examples/simulation/pauli_propagation.mojo`):
every opcode after a random 3-qubit state, on all 63 Pauli strings, matches the
state vector to 7.8e-16; 40 seeded random circuits of 2 to 10 qubits with every
supported gate, untruncated, to 6.7e-16 (up to 758137 strings); 12 noisy circuits
match the density matrix to 7e-17. The README case of PauliPropagation.jl (32-qubit
periodic TFI Trotter circuit, 32 layers, dt = 0.1, <Z_16>, max_weight 6,
min_abs_coeff 1e-4) gives 0.1545967282414, the README's 0.154596728241, in 0.01 s.

Limits: at most 64 qubits (one 64-bit word per X and Z part); initial state
|0^n> only (prepend X gates for another basis state, or evaluate the returned
operator in any state); no resets, mid-circuit measurements, classical conditions,
Kraus channels, PAULI_CHANNEL_2 or correlated errors (QM-E435; terminal
measurements are ignored, as `expectation()` does). Single-threaded; strings are
merged with a hash index rebuilt at every rotation. No frequency or path
truncation, no Monte Carlo, no OBP.

### Reading results

`print(sv)` of a `StateVector` lists the nonzero amplitudes by bitstring (the
highest qubit is the leftmost character), up to 16 of them:

```
StateVector(2 qubits)
  |00>: 0.7071067811865476 + 0.0j
  |11>: 0.7071067811865476 + 0.0j
```

`print(r)` of a `SampleResult` prints the counts (`{"00": 484, "11": 516}`) and
`r.to_json()` gives `{"counts": {...}, "shots": 1000, "num_clbits": 2, "method":
"statevector:static"}`. `VQEResult.to_json()` (`qumo.algorithms.variational`) does
the same for an optimisation: energy, parameters and their names, history, counters.

Sampling a circuit without measurements is QM-E402 in every sampler and through
`sample_auto` / `sample_on`, whichever simulator the dispatch picks. The CLI and
the MCP tools measure all qubits instead and add the note QM-W004.

## 7. Limitations

* 3-qubit gates (CCX, CSWAP, CCZ) are not blocked: each is one full-state
  pass. Transpile them to 1q/2q gates for large states.
* No multi-qubit gate fusion: blocks receive one op per fused 1q run / 2q
  gate. Inside a block the work is L2-bandwidth/compute bound, which now
  dominates (fusing 1q gates into neighbouring 2q gates, as qsim does, is the
  next step).
* The scheduler is greedy (lookahead window 4096, fixed gain thresholds);
  it is not an optimal swap schedule.
* In-vector bits 0..2 are still moved when SWAP gates relabel qubits that
  sit on them (e.g. QFT's final reversal: the restore must undo it) and when
  a full selection is worth more than the lane passes it costs: one extra
  vectorized pass per such pair (`ReorderStats.vector_pairs`).
* `BLOCK_BITS = 15` was kept: a sweep of nb = 12..16 at 24 qubits was within
  noise on the (heavily loaded) development machine.
* fp64, shared memory, one node. The GPU backend consumes the same fused plan
  (`build_plan`) but not this executor or its index-bit swaps: it has its own
  shared-memory tile scheduler (`qumo/gpu/tiles.mojo`, docs/guides/gpu.md).

* Pauli propagation (`propagate_pauli`) stops at 64 qubits and at `max_terms`
  strings (QM-E435, QM-E436); its truncation error bound is worst case and can
  exceed the range of the observable on deep circuits.
* The density matrix has no selective measurement; the state-vector path covers
  feed-forward. `sample_density` refuses mid-circuit measurements.
* `sample_ptsbe` takes the Pauli channels X, Y, Z, DEPOLARIZE1/2, PAULI_CHANNEL_1 and
  PAULI_CHANNEL_2 (QM-E409 for Kraus channels). It refuses CORRELATED_ERROR and
  ELSE_CORRELATED_ERROR with QM-E414: a chain of them draws one outcome among several
  Pauli products on any number of qubits, which the one-error-per-site patterns do not
  hold. `sample()` takes them.

## 8. Origins

* **qsim** (Google): gate fusion and SIMD kernels with special in-register
  paths for low qubits.
* **Qiskit Aer**: cache blocking (`blocking_enable` / `blocking_qubits`), whose
  transpiler pass inserts chunk swaps that bring the qubits of upcoming gates
  into a chunk.
* **cuStateVec** (`custatevecSwapIndexBits`): index-bit swaps as a primitive,
  used here as `apply_swap_layer`.
* Belady's farthest-next-use rule (cache replacement) for choosing which
  qubits leave the block.

Errors: `QM-E407` (invalid swap-layer bits), `QM-E408` (invalid block size);
see docs/reference/errors.md.

## 9. Matrix product states

`qumo.sim.mps` simulates noiseless circuits as a matrix product state (Vidal,
[quant-ph/0301063](https://arxiv.org/abs/quant-ph/0301063)): one tensor per qubit, so memory and
time grow linearly in the number of qubits and polynomially in the bond dimension. It is not a
replacement for the state vector: it wins when the entanglement across every cut of the qubit
line stays low, and automatic dispatch (`qumo.sim.dispatch`, `qumo.gpu.dispatch`) never chooses it.
Call it directly:

```mojo
from qumo.ir.circuit import Circuit
from qumo.sim.mps import mps_evolve

var c = Circuit(60)
c.h(0)
for q in range(59):
    c.cx(q, q + 1)
var st = mps_evolve(c, max_bond=64, cutoff=1e-14)   # an MPS from |0...0>
var counts = st.sample(1000, 7)                     # Dict[String, Int], keys as in sample()
var label = String("Z")
for _ in range(58):
    label += "I"
label += "Z"
var zz = st.expectation_label(label)              # leftmost character = qubit 59
print(zz, len(counts), st.error_bound, st.discarded_weight, st.bond_dims()[30])
```

| What | How |
|---|---|
| Gates | 1- and 2-qubit unitaries on any pair. A gate on non-neighbours swaps the farther qubit next to the nearer one, applies the gate and swaps it back, so qubit k stays on site k. CCX, CCZ and CSWAP run through the exact rewrite of `qumo.ir.gateset.expand_rule`. |
| Not supported (QM-E432) | a gate on a qubit after it was measured, reset, noise channels, classically conditioned gates. Terminal measurements, barriers and annotations are ignored, as in `evolve`. |
| Splitting | every 2-qubit gate moves the orthogonality centre to its left site (`thin_qr`), contracts the two sites and splits them with the complex thin SVD of `qumo.core.svd` (one-sided Jacobi for `min(2 D_l, 2 D_r) < 25`, Golub–Kahan bidiagonal QR otherwise). |
| Truncation | singular values are kept while the index is below `max_bond` (1 to 512), the value is non-zero and larger than `cutoff` (in [0, 1)) times the largest one. |
| Queries | `amplitude(bits)` (bits[q] = value of qubit q), `amplitude_index(i)` (little-endian, n <= 62), `expectation_label`, `expectation_ops`, `expectation(PauliSum)` (normalized state), `sample(shots, seed)` (all qubits, Qiskit-style keys, normalized state), `bond_dims()`, `norm_sq()`. |
| Limits (QM-E433) | 1 to 4096 qubits; tensors that could exceed 4 GiB for the given `max_bond` are refused before anything runs; 1 to 10^7 shots, and at most 2^27 sampled bits (shots x qubits) per `sample` call, since every distinct outcome keeps an n-character key. |
| Non-finite values (QM-E482) | a gate angle (after binding `params`) or a global phase that is NaN or infinite is refused: it would run on as a NaN state with an error bound of 0. |

**What the reported error bounds.** The state is not renormalized after a truncation.
`discarded_weight` is the sum over truncations of the squared singular values dropped there,
and equals 1 - ||phi||^2 for the final MPS phi (each truncation is an orthogonal projection,
because the environment of the split is orthonormal). `error_bound` is the sum over
truncations of the square root of the weight dropped there, and bounds the 2-norm distance
||psi - phi|| to the exact final state psi: the earlier error is mapped by a unitary or a
projection, neither of which increases a norm, and each truncation adds a component of norm
sqrt(w). With delta = `error_bound`: amplitudes are within delta, the normalized state used by
`expectation` and `sample` is within 2 delta, a Pauli expectation value is within 4 delta per
unit of |coefficient|, and the sampled distribution is within total variation 2 delta. Rounding
is not included (about 1e-13 on the 12-qubit example). The bound is a sum of norms and is loose:
on strongly entangled circuits it passes 2 and says nothing. With `cutoff = 0` and `max_bond` at
least 2^floor(n/2) nothing is truncated and both numbers are exactly 0.

**Checks.** `tests/test_mps.mojo` compares every amplitude of seeded random circuits (1 to 9
qubits, every 1-, 2- and 3-qubit opcode, adjacent and non-adjacent, both operand orders) with
`evolve` (max distance 1e-12), Pauli expectation values, and sampled frequencies (5 sigma); under
truncation it checks ||psi - phi|| <= `error_bound`, the norm identity and expectation values
within 4 delta; and GHZ states on 64 and 100 qubits, past the 32-qubit state vector, against
their closed form. `examples/simulation/mps_wide_states.mojo` adds an 80-qubit cluster state and
a table of distance against bound for bond dimensions 2 to 64.

**Cost.** One split is an SVD of a (2D) x (2D) matrix, O(D^3), single-threaded. Measured on an
Apple M5 (one run each, `mps_evolve`, default cutoff): a 1000-qubit GHZ chain in 0.002 s; 50 qubits,
20 layers of random 1-qubit gates and a CX brickwork, in 0.19 s at `max_bond` 16, 8.2 s at 64 and
57 s at 128 (all three truncate; the bounds are 12.9, 8.1 and 3.2, so vacuous). The SVD alone takes
0.19 s at 256 x 256 and 1.6 s at 512 x 512.

**Not done.** Noise, mid-circuit measurement and feed-forward; a layout that follows the swaps
instead of undoing them; time evolution (TDVP) and DMRG; GPU; parallel SVDs.

## 10. Adaptive stopping with confidence sequences

`qumo.sim.cseq` implements the empirical-Bernstein confidence sequence used by Hart and Cirstoiu
([arXiv:2612.06471](https://arxiv.org/abs/2612.06471), Eq. 9, from Waudby-Smith et al. Theorem 2). For i.i.d.
samples in [0, 1] the interval C_t contains the mean for every t at once with probability at least 1 - delta, so a
run may stop at a data-dependent time. `EBConfidenceSequence(eps, delta, c=0.5)` uses the plug-in
lambda_t = min(c, eps / (eps + V_{t-1})) of Eq. 20 and reports the running intersection; `reached()` is the stopping
rule |C_t| <= 2 eps. `adaptive_expectation(run, circuit, h, eps, delta)` measures an observable whose terms commute
qubit-wise (one setting) through the caller's sampler, maps the per-shot value to [0, 1] with its range
2 sum |c_k| and stops when the interval is 2 eps wide; it returns the midpoint, the interval and the shots used.
`hoeffding_shots(eps, delta, R)` is the fixed plan of Eq. 4.

What the guarantee covers: |value - <h>| <= eps with probability >= 1 - delta, when the shots are i.i.d. If
`max_shots` runs out first, `stopped` is false and the interval is valid but wider. Not implemented: the relative
accuracy plug-in, the Hoeffding/Bernstein mixture rule and energies over several measurement settings (split delta
yourself with a union bound). Example: `examples/noise_and_mitigation/adaptive_stopping.mojo`.

## 11. Analog Rydberg programs

Not every neutral-atom device runs gates. An analog one holds atoms at fixed positions and drives all
of them with one laser; the program is where the atoms are and how the laser changes in time.
`qumo/ir/analog.mojo` is that program model (`AnalogProgram`, `AnalogPulse`, `Waveform`: constant,
ramp or piecewise linear) and `qumo/sim/rydberg.mojo` simulates it:

    H(t) = sum_i Omega(t)/2 (cos(phi) X_i - sin(phi) Y_i) - delta(t) sum_i n_i + sum_{i<j} C6/r_ij^6 n_i n_j

with Omega and delta in rad/us, durations in ns, positions in um, and n_i = 1 when atom i is excited.
Both modules are neutral: they name no device and import no vendor code. A vendor's wire format and
device limits live with its client under `plugins/hardware/native`.

```mojo
from std.math import pi
from qumo.ir.analog import AnalogProgram, adiabatic_sweep, c6_for_level
from qumo.sim.rydberg import simulate_analog, sample_analog

var prog = AnalogProgram("chain")
for i in range(5):
    prog.add_atom(5.0 * Float64(i), 0.0)
adiabatic_sweep(prog, 2.0 * pi, -3.0 * pi, 3.0 * pi, 500, 3000, 500)
var probs = simulate_analog(prog, c6_for_level(60))     # 2^n probabilities, bit i = atom i excited
var counts = sample_analog(probs, 5, 200, 7)            # {"10101": 178, ...}, atom 0 leftmost
```

How it works: a dense state vector of 2^n amplitudes (`MAX_ATOMS` = 20), advanced by a second-order
Strang splitting per step (half the diagonal part, the drive as exact single-atom rotations, the
other half), with the waveforms read at the middle of the step. Adjacent interior half-steps are
fused into a single diagonal phase using precomputed interaction phases `exp(-i V_b dt)` per pulse
step size and an `(n + 1)`-entry detuning table, fused with L1-blocked SIMD low-qubit drive passes
(and multithreaded across blocks/pairs on larger registers). `step_ns` (default 1.0) sets the step.
What it does not model: noise of any kind (preparation and measurement errors, dephasing, decay,
atom motion), local addressing, and levels other than the two. A device gives broader distributions.

Checked in `tests/test_rydberg.mojo` against references that share no code with it: the resonant and
detuned Rabi formulas, a Ramsey sequence that fixes the signs of the phase and of the detuning, the
sqrt(2) collective frequency of two blockaded atoms, and a dense propagator of the full Hamiltonian
for three unequal atoms and for time-dependent waveforms. Against that propagator the largest error
in a probability is below 1e-6 at `step_ns` = 0.02 on the three-atom case, and on a two-atom sweep
below 2e-3 at the default step and below 2e-4 at 0.25 ns; halving the step divides the error by four.
Example: `examples/simulation/rydberg_mis.mojo`.

## 12. Shot allocation over measurement settings

`qwc_hits` lists, for each qubit-wise-commuting setting of an observable, every term that setting
diagonalises. This is a superset of the setting's group: a setting also reads the terms of other groups
whose basis it matches. `qwc_estimate_pooled` reads each term from every setting that hits it, so a term
is estimated from all N_P shots that hit it, not only from its own group. `allocate_shots` chooses how
many shots each setting gets and returns a `ShotPlan`.

The source is Lu, Liu and Zhu, arXiv:2612.17178: Theorem 1 bounds the variance of the estimate by
sigma^2 with sigma = sum_P |c_P| / sqrt(N_P), for any state; Eqs. 3-5 give the objective, the score and
a certificate; End Matter B Eq. B2 is the update. `ShotPlan.bound` is sigma at the integer shots,
`ShotPlan.lower` is the Eq. 5 lower end (no allocation over the same settings has a smaller sigma),
`ShotPlan.s_max` is the score maximum (1 at the optimum, Theorem 2) and `ShotPlan.converged` says whether
s_max - 1 reached the tolerance. `pooled_bound(h, hits, shots)` evaluates sigma for any integer schedule.

```mojo
var groups = h.group_qwc()
var plan = allocate_shots(h, groups, 10000)          # plan.shots, plan.bound, plan.lower, plan.s_max
var est = qwc_estimate_pooled(run, circuit, h, plan, seed)   # (value, standard error)
```

Reported standard error: for a setting with m_j >= 2 shots, the variance of its per-shot values (which already
includes the covariance of the terms it reads) is the unbiased sample variance, divided by m_j, so the reported std
is unbiased over seeds. For a setting with m_j = 1 there is no sample variance; it contributes a_j^2, where
a_j = sum_{P in hits_j} |c_P| m_j / N_P bounds every per-shot value of that setting in absolute value.

Limits:
  * Only product-basis (depth-0) settings. The paper's entangling measurement circuits and its circuit
    search, which give its headline savings, are not implemented.
  * The integer rounding is QUMO's rule, not the paper's: one shot for every setting that is the only
    cover of some term, the rest by largest remainder (ties to the lower index).
  * The bound minimised is sigma of Theorem 1: state-independent and conservative, not the variance.
    For a partition read-out, `shots_for_precision` uses the tighter sqrt(sum_g L_g^2 / S); under that
    bound the best split would be proportional to L_g, not to L_g^(2/3).
  * Opt-in. `qwc_estimate`, `run_estimator`, `sampled_expectation` and T-REX keep equal shots.

Measured: H2 on 4 qubits, 10000 shots. The Theorem 1 bound is 0.0270 for the allocated plan against 0.0424 for the
equal split of QUMO's partition read-out. The tighter partition bound sqrt(sum_g L_g^2 / m_g), the one
`shots_for_precision` uses, is 0.0203 for the allocated plan against 0.0384 for the equal split. On these disjoint
settings a split proportional to L_g reaches about 0.0189 under that bound, so the H2 gain comes from unequal shots,
and the method's own gain is on terms that several settings cover (the overlap operator in the tests). Tested against
the closed form, a simplex grid, raw-shot reconstruction, the state vector and the exact variance of the pooled
estimator (`tests/test_shot_allocation.mojo`). Example: `examples/chemistry_and_physics/shot_allocation.mojo`.
