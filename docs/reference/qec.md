---
title: Error correction
section: reference
status: reference
aliases: [docs/QEC.md]
---

# QUMO QEC + experimentalist stack

Pure-Mojo replacement for the Stim → PyMatching → Sinter pipeline, plus the
hardware-characterization tooling an experimentalist needs (noise models from
calibration data, randomized benchmarking, T1/Ramsey, readout mitigation).
Everything shares the one QUMO `Circuit` IR (noise channels, `DETECTOR`,
`OBSERVABLE`, measurement records), so there is no Cirq↔Stim↔Qiskit
conversion step anywhere.

```mermaid
flowchart LR
  CO["qumo.qec.codes"] --> CI["Circuit (+coords)"] --> DEM["qumo.qec.dem"] --> M["DetectorErrorModel<br/>(Stim-exact)"] --> DEC["qumo.qec.decoders"]
  DEC --> MG["MatchingGraph"] --> SB["qumo.qec.sparse_blossom"]
  CI --> ST["qumo.sim.stabilizer<br/>tableau: reference sample, exact trajectories"]
  CI --> FR["qumo.sim.frame<br/>bit-packed Pauli frames: 512 shots / SIMD op"]
  CO --> EX["qumo.qec.experiments<br/>fused parallel sample+decode, Sinter-style stopping"]
  FR --> EX
  NM["qumo.noise.characterization<br/>NoiseModel(T1, T2, gates, readout) → apply_noise_model"] -->|any of the above| CI
```

Run the tests / examples / benchmarks:

```bash
.venv/bin/mojo run -I . tests/test_stabilizer.mojo      # tableau vs state vector
.venv/bin/mojo run -I . tests/test_qec.mojo             # whole QEC stack
.venv/bin/mojo run -I . tests/test_qec_sparse_blossom.mojo  # sparse blossom exactness suite
.venv/bin/mojo run -I . tests/test_qec_gap.mojo               # complementary gap vs brute force
.venv/bin/mojo run -I . examples/error_correction/qec_memory_experiment.mojo
.venv/bin/mojo run -I . examples/noise_and_mitigation/qec_characterization.mojo
.venv/bin/mojo run -I . examples/error_correction/qec_custom_decoder.mojo
.venv/bin/mojo run -I . bench/bench_qec.mojo 200000     # throughput + LER grid
bench/.venv/bin/python bench/bench_qec.py --shots 1000000   # cross-check vs Stim + PyMatching (parts A + B)
bench/.venv/bin/python bench/bench_qec.py --part B --tp-shots 30000 --reps 5   # identical-syndrome decoder table
```

## Where each idea comes from

| Piece | Inspiration | QUMO module |
|---|---|---|
| Inverse-tableau stabilizer sim, O(n/64) deterministic measurement, collapse by gates "at the beginning of time" | Stim `TableauSimulator`, Aaronson–Gottesman CHP | `qumo/sim/stabilizer.mojo` |
| Reference sample + bit-packed Pauli frames, Z-gauge randomisation after M/R | Stim `FrameSimulator` | `qumo/sim/frame.mojo` |
| Circuit-level noise parameters (`after_clifford_depolarization`, …) and generated memory circuits, hook-safe N/Z CX order | Stim `Circuit.generated` | `qumo/qec/codes.mojo` |
| Detector error model, backward sensitivity propagation, disjoint→independent channel conversion, `^` decomposition | Stim `ErrorAnalyzer` | `qumo/qec/dem.mojo` |
| Matching graph from DEM, log((1-p)/p) weights, virtual boundary node | PyMatching | `qumo/qec/decoders.mojo` |
| Union-Find decoder with weighted growth + peeling | Delfosse–Nickerson; Huang–Newman–Brown | `UnionFindDecoder` |
| Exact MWPM on the detector graph: graph fill regions, integer event queue, alternating trees, blossoms, compressed edges | Sparse blossom (Higgott & Gidney 2023, PyMatching 2) | `qumo/qec/sparse_blossom.mojo` |
| Complementary gap of class-restricted matching (extra detector on the observable's edges) | Extra-detector construction as cited by Pandey arXiv:2611.35323 (Sec. 2; Gidney et al. arXiv:2312.04522, Meister et al. arXiv:2405.07433); the per-observable gap that rule B of Pandey is built from | `qumo/qec/gap.mojo` |
| Calibration slope of the gap, residual-risk estimate, fixed-threshold limits, risk-budget gate threshold | Chen, Deng and Chen arXiv:2612.20553 (Eq. 1, 4, 5; Supplemental Material Eq. S3, S7, S8, S11) | `qumo/qec/gap_calibration.mojo` |
| Dense exact MWPM (APSP table, Edmonds blossom) | PyMatching v0, van Rantwijk's mwmatching | `MwpmDecoder`, `BlossomMatcher` |
| Decoder plug-in interface, batch decode | CUDA-Q QEC `decoder` API | `trait Decoder` |
| Fused sample+decode, `max_errors` early stop, Wilson intervals, CSV/JSON tables | Sinter | `qumo/qec/experiments.mojo` |
| Noise model from calibration (T1/T2/gate/readout), RB, T1/Ramsey, readout mitigation | Qibocal, Cirq experiments, Qiskit Experiments / Aer `NoiseModel.from_backend` | `qumo/noise/characterization.mojo` |
| Stim text export (`QUBIT_COORDS`, `DETECTOR(x,y,t)`, `rec[-k]`) for Crumble/Sinter cross-checks | Stim | `to_stim()` |

## Simulators

### `qumo.sim.stabilizer` — inverse tableau

We store the inverse tableau of the Clifford `C` that prepared the state:
row `X_q` = C† X_q C and row `Z_q` = C† Z_q C, each a bit-packed Pauli string
(`UInt64` words) with a sign bit.

* **Gates** are row operations: T'⁻¹(P) = T⁻¹(G† P G), i.e. at most two
  Pauli-string products per gate (O(n/64), phases tracked with popcounts of the
  XY/YZ/ZX "plus" and "minus" masks). Primitives: X, Y, Z, H, S, S†, √X, √X†,
  CX, CZ, SWAP; CY, iSWAP(†), ECR and RX/RY/RZ/P/RXX/RYY/RZZ at multiples of
  π/2 are lowered to them.
* **Measurement of Z_q** is deterministic iff row Z_q has no X support (an
  O(n/64) scan) and the outcome is its sign bit — after the first QEC round
  every stabilizer measurement takes this fast path.
* **Random outcomes** are collapsed Stim-style: CX gates from a pivot input
  qubit (a no-op on |0⟩) clear the other X support, then H (or H_YZ) on the
  pivot and an optional X fix the outcome; these are column operations.
* `run(circuit)` supports mid-circuit measurement, reset, single-bit and
  register feed-forward, and Pauli noise (per-shot trajectories).
  `reference_sample()` forces random outcomes to 0 (Stim's convention).
* Validated against the state-vector simulator on 300 random Clifford
  circuits (all gates, every Pauli expectation) and 200 post-measurement
  collapse checks; GHZ-1200 with 1200 mid-circuit measurements runs in ~0.5 ms.

### `qumo.sim.frame` — bit-packed Pauli frames

One shot = one bit; a batch is `FW = 8` UInt64 words = **512 shots** and every
frame gate is one `SIMD[uint64, 8]` load/xor/store per operand. Noise lanes
are drawn by geometric skipping over the whole 512-shot batch (O(512·p) work
per channel). Measurement flips are the X component of the frame; Z is
re-randomised after every measurement/reset and at start (Z on a Z eigenstate
is a gauge), which makes non-deterministic measurements correctly random.
Detectors and observables are XORs of record flips (Stim's detection events).
Batches are seeded by `(seed, batch index)` and run in parallel → output is
bit-identical for any thread count. Only Pauli feedback conditioned on one
measured bit is frame-simulable (QM-E704 otherwise).

Outputs: `DetectorSamples` (bit-packed detection events + observable flips,
`fired(shot)`, `detector_fraction(d)`, …) and `MeasurementSamples`.

## Codes (`qumo.qec.codes`)

* `repetition_code_memory(d, rounds, noise)` — Stim layout (data = even qubits).
* `surface_code_memory(d, rounds, noise, basis="Z"|"X")` — rotated surface
  code, d² data + d²−1 measure qubits, X checks in "N" order
  (NE, SE, NW, SW), Z checks in "Z" order (NE, NW, SE, SW): hook errors are
  perpendicular to the logical they could shorten, so the circuit distance
  equals d (`MatchingGraph.graphlike_distance()` checks this in the tests and
  Stim's `shortest_graphlike_error` agrees; `circuit_distance` (below) certifies it on the undecomposed model, hyperedges whole, for d = 3 and 5, and `circuit_distance_reduced` for d = 3 to 15).
* `NoiseParams(after_clifford_depolarization, before_measure_flip_probability,
  after_reset_flip_probability, before_round_data_depolarization)`;
  `NoiseParams.uniform(p)` = Stim/Sinter "uniform circuit noise".
* `CodeCircuit` carries qubit/detector coordinates, data/X/Z qubit lists;
  `to_stim()` exports Stim text (verified: Stim parses it, finds every
  detector deterministic and the graph-like distance = d).

## Detector error models (`qumo.qec.dem`)

`detector_error_model(circuit, decompose=True)` walks the frame program
**backwards** keeping, per qubit, the sorted set of detectors/observables an
X or Z error at that moment would flip (CX: `sx[c] ^= sx[t]`,
`sz[t] ^= sz[c]`; M adds its record's detectors to `sx`; R clears). Every
noise channel met contributes one mechanism per Pauli component; identical
mechanisms merge with p = p₁(1−p₂) + p₂(1−p₁). DEPOLARIZE1/2 and
PAULI_CHANNEL_1 are converted to independent mechanisms exactly like Stim.
A Z-sensitivity reaching a measurement/reset raises **QM-E703**
(non-deterministic detector).

`decompose=True` splits each mechanism along its channel's single-qubit
X/Z basis errors into graph-like pieces (singles first, else an irreducible
pair + singles), reproducing Stim's `decompose_errors`. Result on the
d = 3, 5 surface codes and the repetition code: **the same mechanisms with
the same probabilities as Stim (max relative difference ~1e-15)**, and the
`MatchingGraph` built from it is edge-for-edge identical to PyMatching's
graph from Stim's DEM. Extraction cost: d=11, 11 rounds (1320 detectors,
24k mechanisms) in ~40 ms.

`to_text()` prints Stim DEM syntax (`error(p) D0 D1 L0`, `^` separators,
`detector(x, y, t) Dk`).

### Comparing two models (`qumo.qec.dem_compare`)

```mojo
from qumo.qec.dem_compare import compare_dem, gather_dem

var r = compare_dem(detector_error_model(circuit), parse_dem(other_text))  # tol=1e-9, floor=1e-15, keep=8
if not r.consistent:
    print(r)   # u, delta, then the worst classes, largest difference first
```

This is the comparison oracle of DEMVal (Luo and Suzuki,
[arXiv:2611.20501](https://arxiv.org/abs/2611.20501), Sec. 4.2). A mechanism's
*symptom class* is the pair (detectors, observables) it flips, after the `^`
pieces are XOR-combined. `gather_dem` merges mechanisms of equal class with
x + y - 2xy, drops the empty class, p <= 0, and any class whose merged probability
is 0, and returns one undecomposed mechanism per class in the extractor's order. `compare_dem` gathers both models
and computes

* `unmatched` (u): classes on one side only with p > `floor`;
* `invalid` (i): mechanisms of the raw inputs with p outside [0, 1]; a probability
  outside [0, 1], including NaN, is counted here and makes the verdict inconsistent;
* `max_rel` (delta): the largest |pa - pb| / max(pa, pb) over shared classes;
* `consistent` = (u == 0 and i == 0 and delta <= `tol`); `worst` lists up to `keep`
  offending classes. Equal detector and observable counts are reported apart, in
  `same_shape`.

The paper used tolerances from 1e-12 to 1e-6 depending on the tool; 1e-9 is the
default here. QUMO's extractor and a DEM derived by hand from the channel formulas
agree to about 2e-15 (`examples/error_correction/dem_exact_comparison.mojo`), and a
model survives `to_text()` / `parse_dem` unchanged. `tests/test_dem_compare.mojo`
seeds five of the paper's six defect classes (depolarizing taken as p/3, a two-qubit
channel applied to its first qubit only, classes that differ only in observables
merged, an observable-only mechanism dropped, duplicates added instead of
XOR-combined) and each is reported. The sixth, a `repeat` export that loses a tick,
concerns circuit export and is not covered.

What a consistent verdict does not prove: it compares tables of independent
mechanisms, which is enough for equal distributions but is not a test of
distribution equality in general. It is symmetric and says that two models differ,
not which one is wrong. It compares full symptoms, so a decomposed and an
undecomposed model of one circuit compare equal and the decompositions themselves
are not checked. Detector labels are not aligned: both models must number
detectors and observables the same way. Compare models with `compare_dem`, not by
`to_text()` of gathered models: merging in a different order can change the last
digit of a rate.

### Exact circuit distance (`qumo.qec.distance`)

```mojo
from qumo.qec.distance import circuit_distance, verify_witness

var dem = detector_error_model(cc.circuit, decompose=False)
var r = circuit_distance(dem)            # max_weight=32, node_limit=50_000_000
print(r)                                 # DistanceResult(status=exact, lower=5, upper=5, weight=5, nodes=2060362)
```

The circuit distance is the fewest error mechanisms whose detectors cancel and whose observables
do not: min |F| over nonempty F with the XOR of the symptoms empty and the XOR of the observables
nonzero. The symptoms are the full `dets` of each mechanism, so hyperedges (more than two
detectors) stay whole. Probabilities are ignored, repeated ids inside one mechanism cancel, equal
mechanisms are merged, and `^` pieces are checked to XOR to the symptom but otherwise not used.
A decomposed model gives the same value, so `decompose=False` is the clearer choice.

The method is Cheng, Guo and Pan, arXiv:2611.08247, SI Sec. 5.1: iterative deepening on the
weight, roots anchored at the smallest column, branching on an unsatisfied detector, a covering
bound computed in integer arithmetic, and a close at zero syndrome (Lemma 5.1). QUMO adds one
restriction: only columns that flip an observable are used as anchors.

`DistanceResult` has `status`, `lower`, `upper`, `exact`, `witness` (indices into `dem.errors`)
and `nodes`:

* `exact`: `lower == upper == len(witness)` is the distance. The witness is re-checked by
  `verify_witness` before it is returned.
* `budget`: `node_limit` ran out inside threshold `K`. `lower = K`, `upper = -1`, no witness. A
  budget never yields an upper bound.
* `above_max_weight`: no logical of weight up to `max_weight`; `lower = max_weight + 1`.
* `no_logical`: no mechanism flips an observable; `lower = max_weight + 1`, no search.

`lower` is always a proven bound: the thresholds always start at 1, so no caller claim is needed.

Measured here (Mojo, one laptop run, `tests/test_qec_distance.mojo` and the example): the surface
Z memory with rounds = d, p = 0.001, full DEM, takes 749 nodes and about 0.1 ms for d = 3 and
2,060,362 nodes and about 240 ms for d = 5; the repetition code with d = 5 takes 560 nodes. The
Python prototype in the review did not finish d = 7 within 80M nodes. Measured in Mojo: surface Z
memory with d = 7, rounds = 7, p = 0.001, full DEM (5473 mechanisms), the default `node_limit` gives
status `budget` with lower = 5 after 50,000,001 nodes, about 9.5 s, and no upper bound. So d = 7 is
not certified by this minimal search; `circuit_distance_reduced` below certifies it.

#### Past d = 5: row projection and lifting

```mojo
from qumo.qec.distance import circuit_distance_reduced, circuit_distance_with_sectors
from qumo.qec.distance import detector_sectors, projected_distance

var r = circuit_distance_reduced(dem)    # surface Z memory d = 7: exact 7, 27,599 nodes, about 10 ms
```

`circuit_distance_reduced(dem)` returns the same quantity, with the same `status`, `lower`,
`upper` and `witness` semantics, as `circuit_distance`; only the route and the `nodes` count
differ (the witness may be another one of the same weight). It follows the reductions of the same
paper (Methods, "Reductions, relaxation and lifting"; SI Sec. 5.4):

1. **Row projection, a lower bound.** Keep only the detectors of a set S. Any F that solves the
   model also solves the projection (its detectors on S still cancel, its observables still flip),
   so the projected optimum is at most the circuit distance, for any S. The projection keeps a
   mechanism whose detectors all fall outside S when it flips an observable (it is a weight-1
   logical of the projection); dropping it would make the bound unsound.
2. **Exact projected optimum.** When every projected mechanism has at most 2 detectors (true for the
   measured-basis sector of QUMO's surface and repetition memories), the optimum is the shortest
   closed walk with an odd observable bit, in the graph with one boundary vertex, minimised over
   every start vertex and every observable bit. A BFS on the parity double cover finds it in
   polynomial time. (A walk taken mod 2 is a solution no longer than the walk; an optimal solution
   is an even subgraph, one of whose cycles is odd.) The BFS starts at every vertex, not only at
   the boundary: an odd cycle need not touch it. This odd-walk solver is QUMO's own: the paper
   solves projected problems with a rank dynamic program or the weight-bounded search. Otherwise the weight-bounded search above runs on
   the projection.
3. **Lifting, the upper bound.** Each optimal projected solution (up to 64 are kept) is lifted by
   picking one original mechanism per projected column, with the same projected detectors and the
   same observables, so that the detectors outside S cancel (at most 65,536 tries). A lifted set of
   weight equal to the lower bound that passes `verify_witness` on the original model gives
   `exact`. A failed lift proves nothing.
4. **Fallback.** When no lift is found, the weight-bounded search on the full model runs from
   threshold K = lower bound. The thresholds below are already excluded by step 1, so the first
   solution found is still a minimum. `node_limit` covers the odd-walk states and both searches;
   lifting has its own bound (64 projected solutions, 65,536 tries each).

`detector_sectors(dem)` picks S automatically: components of the graph of 2-detector
mechanisms, leaving out an edge {a, b} whose observable mask is the XOR of a 1-detector mechanism
on a and one on b (a Y-type fault at a boundary, which joins the two bases). On QUMO's CSS memories
the components are the two bases' detectors; for the rotated surface code the measured-basis
sector has 55, 301, 883 and 1945 merged columns for d = 3, 5, 7, 9, the column counts of the
sector problems in the paper's SI Tables 1 and 3. The choice of S changes how strong the bound
is, never whether it is sound. `circuit_distance_with_sectors(dem, sectors)` takes your own
sectors (an empty list is plain `circuit_distance`), and `projected_distance(dem, sector)` returns
the projected optimum alone: a lower bound, whose witness solves the projection but not
necessarily the model. A bad sector (empty, or an id that is neither below num_detectors nor up to the largest id a
mechanism names) raises
QM-E741.

Measured here (Mojo, one Apple laptop run of `tests/test_qec_distance.mojo` and the example, surface
memory, rounds = d, p = 0.001, full DEM, both bases): exact distance d with a witness replayed on
the full model for d = 7 (5473 mechanisms, 27,599 nodes, about 10 ms), 9 (128,847 nodes, about
30 ms), 11 (436,288 nodes, about 90 ms), 13 (about 0.2 s) and 15 (66,089 mechanisms, about 0.4 s),
for both Z and X memories (node counts are those of the Z memory). The d = 7 sector bound is cross-checked in the test by the plain search
on an independently projected model (exact 7, 1,131,393 nodes).

Limits: the lower bound is only as strong as the sectors. A circuit whose sector problem has a
lower distance than the circuit (a schedule whose bad faults touch both bases), or whose
projections have hyperedges and a large distance, falls back to the full search and its cost.
`detector_sectors` is a heuristic tuned on CSS memories; it is not a proof of anything, and
nothing depends on it being right.

`MatchingGraph.graphlike_distance()` is a different quantity: the fewest edges of the decomposed
matching graph whose XOR flips no detector and at least one observable (the shortest cycle, through
the boundary or not, with odd parity on some observable). It counts graph edges, not mechanisms: a
hyperedge counts as its decomposition pieces, parallel errors are one edge (with conflicting
observables only one survives, `num_conflicts`), undecomposable hyperedges (`num_dropped`) and
mechanisms without detectors (`num_undetectable`) are not in the graph. So it is neither an upper
nor a lower bound on the circuit distance in general. Two hand models from
`tests/test_qec.mojo`: `D0 D1 L0 ^ D2 D3`, `D2 D3`, `D0`, `D1` has graph-like distance 3 and
circuit distance 4; `D0 L0 ^ D1 D2`, `D0 D1 D2` (the second is dropped) has no graph-like logical
(-1) and circuit distance 2. On a model whose errors all have at most two detectors and no `^`
pieces, on distinct detector pairs, with no undetectable mechanism, the two are equal. On the hook-safe surface schedule both
give d.

Until 2026-11-27 `graphlike_distance()` started its search only at the boundary when the boundary
had an edge, and read observable 0 only. An odd cycle that avoids the boundary was missed (the
model `D0`, `D0 D1 L0`, `D1 D2`, `D0 D2` gave 5 instead of 3) and a logical on another observable
was not seen (`D0 L1`, `D0 D1`, `D1` gave -1 instead of 3). It now starts at every node (nodes
already used as a start are skipped) and takes the minimum over observables. The surface (Z and X)
and repetition values for d = 3, 5, 7 are unchanged (d). Cost: one breadth-first search per node
and per observable that some edge flips, with pruning at the best value found; about 1 ms for the
surface d = 7 graph (337 nodes) and 25 ms for d = 11 (1321 nodes) on one laptop run, against
0.03 ms and 0.1 ms before.

Not implemented: rank DP, time collapse, completion tables, symmetry, the dual ascent, and the
paper's per-circuit sector-exactness check (QUMO lifts and replays each witness instead).

### Magic-state factory error by fault enumeration (example)

`examples/error_correction/magic_state_distillation_exact.mojo` computes the exact acceptance and
output error of three small factories from Balada Gaggioli and Marecek, arXiv:2610.31115: 3 T to
CS|++>, the 8-input CCZ cube factory, and the 9-input T factory of their Proposition 7. No library
code is added; the example uses `Circuit`, `evolve` and `StateVector`.

Noise model (the paper's): each input |T> = (|0> + e^{i pi/4}|1>)/sqrt(2) is replaced by Z|T> with
probability p, independently; Cliffords, Pauli measurements and decoding are ideal. For every one of
the 2^n fault patterns the example prepares the noisy inputs, projects onto the code by applying
(I + g)/2 per stabilizer, and records the accepted weight a_e and the part h_e that is not the
target. Weighting by p^|e| (1-p)^(n-|e|) and summing is the exact density-matrix result, and
eps = sum w h / sum w a is the error conditional on acceptance.

What it confirms (CHECK lines, all against the simulation):

| Factory | Fault-free acceptance | eps(p) | Checked how |
|---|---|---|---|
| 3 T to CS | 1/2 | 3p(1-p) | exact, at four p |
| 9-input T (Prop. 7) | 1/128 | N(p)/D(p), (27/2) p^2 + O(p^3) | acceptance D/256 and harmful weight N/256 at four p, harmful counts 36, 45, 90, 75, 76, 15, 6, 1 at weights 2 to 9 |
| 8-input CCZ | 1/16 (single-code form), 1 (circuit form) | 28 p^2 + O(p^3) | odd weights rejected, all 28 weight-2 patterns harmful, p^2 coefficient 28 |

The CCZ factory is built twice. The paper's single-code form (X on even and Y on odd cube
vertices, Z on four faces; the rendered text gives no signs, and + is the choice with G_00 = 1/16)
postselects every stabilizer outcome. The circuit form puts data a, b, c and a check qubit in |+>,
applies T or T^dag on the eight parities u.(a,b,c) xor check (their phases sum to CCZ on the data
and the identity on the check) and keeps the run when the check reads + in X. It accepts the
fault-free run always, and is compared with CCZ|+++> built by a separate circuit. Both forms reject
and harm the same patterns, so their eps(p) agree; the harmful counts are 28, 56 and 28 at
weights 2, 4 and 6, and eps(0.001) = 2.806e-5.

Not checked: the paper's optimality and lower-bound claims (from code searches), the 36- and
48-input CCZ factories, and the 15-to-1 figure 35 p^3 (checked instead by `examples/ft/magic_prep_sign_faults.mojo`: 35 harmful
triples of sign faults on the 15-to-1 circuit, leading coefficient 35). The p_out = 35 p_in^3 used by
`qumo.compiler.resources` is unchanged.

## Decoders (`qumo.qec.decoders`)

```mojo
trait Decoder(Copyable, Deinitable):
    def decode(mut self, fired: List[Int]) -> UInt64: ...   # sorted detector ids -> observable mask
    def name(self) -> String: ...
```

* `MatchingGraph(dem)`: nodes = detectors + boundary; edges from graph-like
  errors and decomposition pieces, weight log((1−p)/p); undecomposed
  hyperedges are decomposed against existing edges or dropped (counted).
  `graphlike_distance()` = fewest graph edges forming a logical on any
  observable (see "Exact circuit distance" for what it does and does not bound).
  DEM import (`parse_dem`) keeps Stim's `^` pieces; `graph_pieces`
  (`qumo/qec/decoders.mojo`) is the one rule for them, shared by
  `MatchingGraph`, `graphlike_dem` and the correlated decoder. A piece with no
  detector only carries an observable flip (`error(0.1) D0 ^ L0`): its
  observable mask is XORed into the adjacent piece (previous, else next) and
  the empty piece disappears; a mechanism with no detector at all is
  undetectable and is skipped (`num_undetectable` counts those with an
  observable). A piece with more than two detectors is not graph-like: it is
  decomposed against the existing edges like an undecomposed hyperedge, or
  dropped and counted in `num_dropped` if that fails.
* `UnionFindDecoder`: weighted cluster growth on integer edge lengths (32 per
  nat), event-driven growth step, union by size, boundary vertex grounds
  clusters, peeling on a BFS spanning forest rooted at the boundary.
* `SparseBlossomDecoder` (`qumo.qec.sparse_blossom`, decoder name `mwpm` /
  `sparse_blossom`): exact MWPM by sparse blossom — the default matcher, see
  the next section.
* `MwpmDecoder` (decoder name `mwpm_dense`): exact, dense. All-pairs shortest
  paths (distance + observable parity) precomputed once per graph (≤ 3000
  nodes, ≤ 8 observables, shared by thread copies through an `ArcPointer`),
  otherwise per-defect Dijkstra. Defects are split into independent
  components (i, j interact only if d_ij < b_i + b_j); each component is
  solved by subset DP (≤ 10 defects) or Edmonds' blossom (port of van
  Rantwijk's O(n³) algorithm) on the reduced graph
  w'(i,j) = min(d_ij, b_i + b_j) plus one boundary vertex for odd counts.
  Per-shot cost is O(k³) in the largest component: fine for d ≤ 5, slow
  beyond (kept as an independent reference implementation).
* `LookupTableDecoder(dem, max_weight=2)`: most likely observable per
  syndrome over all ≤ max_weight error combinations; ≤ 64 detectors.
* Batch helpers: `decode_samples`, `count_logical_errors`, `count_disagreements`
  (two decoders on the same shots) (parallel over 512-shot batches, one
  decoder copy per worker).

All of them correct every single fault of the d = 3, 5, 7 surface codes
(Z and X memory) — checked in `tests/test_qec.mojo` and
`tests/test_qec_sparse_blossom.mojo`.

### Sparse blossom (`qumo.qec.sparse_blossom`)

Port of the algorithm behind PyMatching 2 — O. Higgott & C. Gidney,
*"Sparse Blossom: correcting a million errors per core second with
minimum-weight matching"*, Quantum 9, 1600 (2025), arXiv:2303.15933. Instead
of building shortest paths and a complete graph of defects (the dense
decoder), Edmonds' primal-dual blossom algorithm runs **directly on the
detector graph**; dual variables are regions of the graph, so per-shot work
is proportional to the area the regions sweep (local at low p).

```mojo
from qumo.qec.sparse_blossom import SparseBlossomDecoder, MatchingOracle, CompressedEdge
var dec = SparseBlossomDecoder(MatchingGraph(dem))   # or SparseBlossomDecoder.from_dem(dem)
var obs  = dec.decode(fired)               # UInt64 observable mask (trait Decoder)
var es   = dec.decode_to_edges(fired)      # List[CompressedEdge(a, b, obs)], b = -1: boundary
var prs  = dec.decode_to_matches(fired)    # [a0, b0, a1, b1, ...] (PyMatching's decode_to_matched_dets_array)
var w    = dec.last_weight()               # matching weight (integer units; / (2 * dec.weight_scale()) = nats)
# counters: dec.failures (odd component without boundary), dec.ignored (bad / repeated ids), dec.anomalies (QM-E712, must be 0)
```

* **Integer weights** (PyMatching's discretisation): w_int = 2·round(w·c)
  with c = (2²⁴ − 1)/max|w|. Even weights make every collision happen at an
  integer time (two growing fronts close an even gap at rate 2), so all
  arithmetic is exact `Int` (`discretize_weights`, `weight_scale()`).
* **Graph fill regions**: one per detection event plus one per blossom. A
  region's radius is `y + slope·t` with slope +1 (outer node of an
  alternating tree), −1 (inner) or 0 (matched, or a blossom child). Each
  detector node stores the region that reached it, its top-level blossom, the
  source detection event, the arrival radius, a cached "wrapped radius"
  (frozen radii of intermediate blossom children) and the observables
  crossed from the source. Node data are graph-sized arrays allocated once
  and reset lazily through a touched-node list; regions and tree nodes come
  from pools that keep their capacity across shots (no per-shot allocation).
* **Event queue (flooder)**: a binary min-heap of (time, node | region)
  with PyMatching's queued/desired-time trackers, so stale entries are
  dropped lazily. Node events: a growing region reaches an empty neighbour,
  hits another region, or hits the boundary; the next event time at a node
  is one branch-free scan of its CSR neighbours (empty nodes belong to a
  frozen zero-radius sentinel region). Region events: a shrinking region gives
  back its last node (LIFO shell), a trivial inner region implodes (its two
  tree neighbours touch → blossom), an inner blossom reaches radius 0 and
  shatters.
* **Matcher**: alternating trees of (inner, outer) region pairs. A collision
  either grows a tree by a matched pair, augments (two trees meet, or a tree
  meets the boundary or a boundary-matched region: re-root at the collision
  and dissolve the tree into matches), or forms a blossom (a tree hits
  itself: the odd cycle through the lowest common ancestor becomes a new
  growing region). Shattering puts the even path between the blossom's two
  tree edges back into the tree and matches the rest of the cycle in pairs.
* **Compressed edges**: every match / tree / blossom edge stores only its two
  endpoint detection events and the XOR of the observables along the region
  path between them; the prediction is the XOR over the final matching's
  compressed edges (blossoms expanded recursively), so no path is traced.
* **Thread safety**: the immutable integer graph is shared by decoder copies
  through an `ArcPointer`; each copy owns its mutable state, so
  `sample_and_decode` / `decode_samples` run one copy per worker.

**Verification.** `tests/test_qec_sparse_blossom.mojo` compares every result
against `MatchingOracle` — an independent reference on the *same* integer
weights (Dijkstra from every node on the product graph node × observable
mask, plus the dense exact matcher): primal weight of the returned pairs ==
dual objective == oracle optimum, every detection event matched exactly once,
and each pair's observable mask is that of some shortest path between its
endpoints (so the prediction is the observable of a minimum-weight
correction). Suite: surface Z/X and repetition codes, d = 3, 5, 7,
p ∈ {0.001, 0.005, 0.01}, sampled + dense random syndromes (10k), and 300
random graphs with heterogeneous / tied weights and 1–3 observables (7.5k
syndromes): **0 mismatches**. Offline we ran the same check on 198k
syndromes (d ≤ 7) and 4.8k syndromes at d = 9, 11 (up to 245 detection
events per syndrome): 0 mismatches, 0 anomalies. Because the discretisation
is PyMatching's, QUMO and PyMatching 2.4 return **the same prediction on
299 999 of 300 000** identical Stim-sampled syndromes in the benchmark below;
the single difference is a degenerate tie (two minimum-weight matchings of
exactly equal integer weight with different observable parity).

## Experiments (`qumo.qec.experiments`)

```mojo
var r = memory_experiment("surface_z", distance=5, rounds=-1, p=0.002,
                          shots=2_000_000, decoder="mwpm", seed=7, max_errors=200)
print(r)              # p_L, Wilson 95% interval, per-round rate, throughput
print(r.to_json())    # machine-readable for agents
print(threshold_sweep("surface_z", [3, 5, 7], [0.003, 0.006, 0.01], 200_000, "mwpm"))
```

Decoder names (`canonical_decoder_name`): `mwpm` (= sparse blossom, the
default; aliases `matching`, `pymatching`), `sparse_blossom`, `mwpm_dense`
(APSP + dense blossom `MwpmDecoder`), `mwpm_correlated` (aliases `correlated`,
`pymatching-correlated`; see Correlated matching below), `uf` (aliases
`union_find`, `unionfind`), `lookup`. A decoder object's `name()` is the name of
its implementation, not of the registry entry: `sparse_blossom` for `mwpm`,
`union_find` for `uf`, and `mwpm_dense`, `mwpm_correlated`, `lookup` as written.

`sample_and_decode(prog, decoder, shots, seed, max_errors)` is the fused
loop: each worker propagates a 512-shot frame batch, extracts fired detectors
(CSR), decodes, and compares with the sampled observables — detection events
never hit memory in bulk. Shots are processed in waves of 64 batches; the run
stops after the first wave reaching `max_errors` (deterministic). Results:
`ExperimentResult` with `logical_error_rate()`, `std_error()`,
`wilson_interval()`, `per_round_error_rate()`, `csv_row()`, `to_json()`.

## Characterization (`qumo.noise.characterization`)

This code is in the package `qumo.noise` (it is used below QEC, by the simulators'
callers, the algorithms and the execution layer): import `qumo.noise.characterization` and
`qumo.noise.mthree`.

* `NoiseModel` (per-qubit T1, T2, readout P(1|0)/P(0|1), 1q gate error; 2q
  error; gate/measure/reset durations). `apply_noise_model(circuit, model)`:
  * relaxation during gates and idling (ASAP schedule) as the Pauli twirl of
    amplitude+phase damping: px = py = (1−e^{−t/T1})/4, pz = (1−e^{−t/T2})/2 − px.
    A qubit idles while it waits for the other qubits of a gate, for every qubit at
    a barrier, and, before a conditioned operation, for the end of the measurements
    whose bits the condition reads (`Target.estimate_duration_ns` waits the same
    way; no controller latency is added). A qubit still in |0>, before its first
    gate or after a reset, gets no idle noise, since relaxation leaves it there.
    Noise after a conditioned gate is added on every shot, also when the gate is
    skipped: an upper bound;
  * the remaining gate infidelity e as DEPOLARIZE1(3e/2) / DEPOLARIZE2(5e/4)
    (thermal part subtracted, like Aer's `from_backend`);
  * readout as X_ERROR((p01+p10)/2) before measurement (the asymmetric part
    is handled by mitigation).
  * gates of arity 3 (CCX, CSWAP, CCZ) have no gate-error rule: when the model
    has any gate error (1q, 2q or per-edge), `apply_noise_model` rejects them
    with QM-E739; decompose them into 1q and 2q gates first
    (`qumo.compiler.basis.unroll_3q`). With zero gate error they pass, with idle
    noise only.
* `randomized_benchmarking_1q(lengths, num_sequences, shots, seed,
  depolarizing_per_clifford, model)` — 24-element Clifford group from H/S
  BFS, inverting Clifford, frame-simulated survival, `fit_decay` →
  EPC = (1−p)/2. Test: injected 1 % depolarizing per Clifford → EPC 0.00668
  vs. 0.00667 expected.
* `t1_experiment` / `ramsey_experiment` (+ `t1_circuit`, `ramsey_circuit`)
  and `fit_exponential_decay` (variable projection: log grid + golden section
  on the rate, linear LS for amplitude/offset). Test: T1=50 → 51.4,
  T2=30 → 30.3.
* `ReadoutCalibration.from_counts(...)` from `readout_calibration_circuits(n)`
  and `mitigate_counts(counts, cal)` (tensored inverse, quasi-probabilities),
  `expectation_z(probs, qubits)`.

## Stim interoperability (`qumo.qec.stim_text`)

`from_stim(text)` makes the stack usable on any Stim circuit: `REPEAT` unrolls,
`rec[-k]` becomes an absolute record, coordinates are kept. Gates: every single-qubit
and two-qubit Clifford name of Stim's reference that has a unitary, checked one by
one against `stim.Tableau` (40 of 40). `MPP`, `MX`, `MY`, `MRX`, `MXX`, `MZZ`,
`RX`, `RY` lower to a basis change, a CX ladder and `M`, as `stim.Circuit.decomposed()`
does, so no simulator needed a new opcode. `M(p)` flips the record and not the qubit,
which `X_ERROR` cannot do, so it measures a copy on one spare qubit. `to_stim` gives
Stim text back, with MPP lowered.

Limits, enforced by the parsers (QM-E734 for circuits, QM-E735 for detector error
models): `REPEAT` blocks nest at most 256 levels, the same as the OpenQASM
parser's `MAX_NESTING` (deeper text used to overflow the stack and crash the process);
a circuit unrolls to at most 50,000,000 lines and a detector error model to at most
2,000,000 lines, counted per pass of every `REPEAT`, so an empty body is charged too.
The detector error model limit is about 1 GB of memory at a million mechanisms.
`from_stim` counts the unrolled lines before it builds any, so a circuit past the limit
is refused before anything is built, and before the error of any instruction that would run first; a
`REPEAT` nested too deeply, a bad count, an unclosed block or a stray `}` that comes
before the limit is reached is still the error. `parse_dem` counts as it builds. The
limit counts lines, not operations: `H 0 1 2` is one line and three operations, so a
circuit within the limit can still need many gigabytes.

Text outside `#` comments is ASCII. Stim also allows other text in tags, but QUMO
refuses every tag. The parsers cut lines by bytes, and a non-ASCII character used to
stop the process. The error names the line and the character with its code point, for
example `'−' (U+2212)` for a look-alike minus. Qubit targets, record lookbacks,
`REPEAT` / `repeat` counts, `shift_detectors` and `D` / `L` ids are plain decimal
digits, with no sign, `_` or spaces, and at most 18 digits after leading zeros (Stim
takes detector ids up to 2^60 - 1). Probabilities and coordinates are floating-point
numbers, as before (`X_ERROR(1e-3)`, `DETECTOR(-1.5, 2)`).

- Qubit targets go up to 16,777,215 (2^24 - 1, Stim's limit).
- Record lookbacks start at `rec[-1]`. Stim parses `rec[-0]`, but its sampler refuses it.
- An `OBSERVABLE_INCLUDE` index is a whole number below 10^18.
- `REPEAT` / `repeat` needs a count.
- Detector error model targets are `D<k>`, `L<k>` or `^`.
- The `shift_detectors` of a detector error model add up to at most 999999999999999999.
  Stim does not bound the total.

`DEPOLARIZE2`, `PAULI_CHANNEL_2`, `MXX`, `MYY` and `MZZ` take pairs of targets.

Two noise opcodes use side tables, since `Instruction` holds three qubits:
`PAULI_CHANNEL_2` (`Circuit.noise_table`) and `E` / `ELSE_CORRELATED_ERROR`
(`Circuit.pauli_table`). Frames, the tableau, trajectories and DEM extraction take
them; the GPU frame sampler does not (dispatch stays on the CPU); DEMs take
`PAULI_CHANNEL_2` with disjoint outcomes treated as independent across channels,
Stim's `approximate_disjoint_errors`, and refuse `ELSE_CORRELATED_ERROR` (QM-E733).
Both survive `to_qasm` (`#pragma qumo pauli_channel_2(...) q[0], q[1];`,
`#pragma qumo correlated_error(p) x q[0], z q[1];`) and circuit JSON, like Kraus
channels (`#pragma qumo kraus1 "name" (re, im, ...) q[0];`). The compiler refuses `E`
(QM-E624): no pass reads its qubits, so compile first and add noise afterwards.

Checked on generated rotated and unrotated surface, repetition and colour codes at
d = 3, 5: 8620 DEM mechanisms through `from_stim`, largest relative difference from
Stim 6e-16. Not imported (QM-E734): rec-controlled gates, `HERALDED_*`, sweep bits,
`MPAD`, `SPP`.

`parse_dem(text)` reads Stim's DEM format (`error`, `^` separators, `detector`,
`logical_observable`, `shift_detectors`, `repeat`), and `sample_dem(dem, shots, seed)`
samples detection events from a model with no circuit, by geometric skips. On a d = 5
model with 1953 errors, marginals over 1e6 shots agree with
`stim.DetectorErrorModel.compile_sampler()` within |z| = 3.2.

## Detector lint (`qumo.qec.lint`)

QM-E703 catches a declared detector that is not deterministic. `missing_detectors(c,
unknown_input=False)` is the other direction: deterministic parities of measurements
that nothing declares, as record lists. It reduces the null space of noiseless
samples by the declared detectors and observables, with `shots = records + 96`, so
a wrong answer has probability about 2^-64. `count_determined_measurements` counts
the relations. Same numbers as Stim 1.16 at d = 3 and 5, with and without
`unknown_input`, and with one detector deleted. As in Stim the returned basis is
not unique: a diagnostic, not a detector solver. Clifford circuits only (QM-E737).

## Correlated matching (`qumo.qec.correlated`, decoder `mwpm_correlated`)

Fowler's two-pass reweighting as PyMatching 2.3 does it. Decode, expand each matched
pair to its graph edges, lower the weights of edges that fire together with those
(P(f | e) = joint / marginal), decode again, restore in reverse order. Opt-in:
`mwpm` still means plain matching. Identical Stim syndromes, uniform circuit noise,
rotated memory Z, rounds = d (`bench/crosscheck/tier1.py correlated`):

| d | p | shots | PyMatching plain / correlated | QUMO plain / correlated | gain QUMO | gain PyMatching |
|---|---|---|---|---|---|---|
| 3 | 0.003 | 600000 | 3842 / 4117 | 3842 / 4117 | **0.933** | 0.933 |
| 5 | 0.003 | 600000 | 1975 / 1443 | 1976 / 1440 | 1.372 | 1.369 |
| 5 | 0.005 | 300000 | 4236 / 3260 | 4240 / 3262 | 1.300 | 1.299 |
| 7 | 0.005 | 300000 | 3032 / 1805 | 3031 / 1811 | 1.674 | 1.680 |

Use it at d >= 5. At d = 3 it is measurably **worse**, in both implementations, by
a statistically clear margin; the upstream notes do not mention this. It costs about
3 times the decoding time. Each thread gets its own weights, so a copy of this
decoder copies the integer graph, while plain sparse blossom threads share it.

## Complementary gap and post-selection (`qumo.qec.gap`)

```mojo
from qumo.qec.gap import GapDecoder, gap_dem, postselection_curve

var gd = GapDecoder(dem, observable=0)   # dem from detector_error_model(circuit) (decompose=True)
var r = gd.decode_gap(fired)             # GapResult(obs, w0, w1, gap, iw0, iw1)
var L = postselection_curve(scores, fail, alphas)   # mean fail over the top alpha of scores
```

For a syndrome `s` and a logical observable `k`, `W_c` (c = 0, 1) is the smallest total weight
of a set of matching-graph edges whose detectors XOR to `s` and which flips `k` an odd (c = 1) or
even (c = 0) number of times. The matching decoder returns the class `argmin_c W_c`. The
complementary gap `G = |W1 - W0|` (nats, weights log((1-p)/p)) says how much more likely the best
correction of the chosen class is than the best of the other class. This is the per-observable gap
that rule B of Pandey (arXiv:2611.35323) is built from. Rule B itself takes the minimum over the X
and Z parts, `G = min(G_X, G_Z)`; this module computes one part, and a caller can form the minimum
with two `GapDecoder`s (one per observable). QUMO has no code-capacity depolarizing model to run
rule B on.

Construction: one extra detector `D*` (id = `num_detectors`) is put on every
matching-graph edge that flips `k`, and both `W_c` come from two exact sparse-blossom matchings on
that graph, with `D*` forced to `c` (fired for c = 1, not fired for c = 0). The graph is the one the
matching decoders use (`MatchingGraph(dem)`: merged parallel edges, decomposed hyperedges), with
each boundary edge that flips `k` redirected to `D*`, so `min(W0, W1)` is the weight the plain
decoder finds and the argmin is its class whenever the gap is not zero. It stays a matching problem
only if every edge that flips `k` has one detector (a boundary edge): `gap_dem` refuses an edge
between two detectors that flips `k` (QM-E742). It also refuses a model with parallel matching-graph
edges that have different observable masks (QM-E742): `MatchingGraph` keeps only the likelier one,
so the class-restricted weights would be wrong. QUMO's memory circuits with
`detector_error_model(circuit, decompose=True)` satisfy both; their `decompose=False` models do
not (surface Z, d = 3: 15 internal edges flip L0).

Attribution: Pandey (arXiv:2611.35323, Sec. 2) obtains the class-restricted weights `W0`, `W1` by
adding one detector node on the support of the logical operator, citing Gidney, Newman, Brooks and
Jones, "Yoked surface codes", arXiv:2312.04522, and Meister, Pattison and Preskill, arXiv:2405.07433.
Meister et al. describe the complementary gap as a previously formulated soft-output modification
of MWPM.

Units: the weights are sparse blossom's (2^24 levels). `iw0` and `iw1` are the integer class
weights, and nats = `last_weight() / (2 * weight_scale())`, so `w0 = iw0 / (2 * weight_scale())`.
`W_c` is exact for the discretised weights and within about `n_edges * 0.5 / weight_scale()` nats
of the real-valued optimum.

Conventions: on a tie (`W0 == W1` in integer units) the decision is class 0. A class with no edge
set has `W_c = +inf` and integer weight `-1`; `gap` is then `+inf`. If both classes are impossible
(a defect in a component without a boundary), the result has `obs = 0`, `W0 = W1 = +inf` and
`gap = 0`. Undetectable mechanisms (no detector) are skipped, as the matching graph skips them.
`GapDecoder` also implements the `Decoder` trait, so `decode_samples` runs it; its `decode`
returns the chosen class's observable mask.

`postselection_curve(scores, fail, alphas)` accepts the fraction `alpha` of shots with the highest
score and returns the mean of `fail` over the accepted shots, for each alpha. Shots tied at the
cut are accepted fractionally (the exact expectation over random tie-breaking). `fail` holds 0/1
outcomes or failure probabilities in [0, 1]; scores may be `+inf`. Inputs that are empty, of
unequal length, contain a NaN score or a failure outside [0, 1], or an alpha outside (0, 1] are
refused (QM-E742).

Verification: `tests/test_qec_gap.mojo` compares `W0` and `W1` with an enumeration of every edge
subset on repetition codes (capacity d = 3, 5, 7; phenomenological d = 3 with 3 rounds) and 40
random graphs, on every syndrome; it checks `min(W0, W1)` against sparse blossom and
`MatchingOracle`, and the class against the decoder's prediction, on sampled shots of surface and
repetition memories. `examples/error_correction/gap_postselection.mojo` checks the gap by
enumeration (a d = 7 repetition code and a d = 3 X-noise surface model) and the post-selection
curve against a threshold-count reference.

Caveat from the paper: Pandey (arXiv:2611.35323, v1, not peer reviewed, no code) finds that for
the rotated surface code under depolarizing code-capacity noise, ranking shots by this gap is far
from the maximum-likelihood ranking (d = 11, p = 0.05, alpha = 0.5: ln(L_B / L_A) = 7.14 ± 0.18;
the loss is in the ranking, not in the matching decision), and much smaller under independent X
noise. QUMO does not reproduce these numbers: it has no depolarizing code-capacity model and no
exact class posterior. The example compares the gap with the exact maximum-likelihood ranking only
on a d = 3 X-noise model, where the two agree on every alpha it prints.

Not implemented: a code-capacity depolarizing model and exact class posteriors (the paper's rule
A), the correlated gap (rule B'), a joint gap over several observables.

## Gap calibration (`qumo.qec.gap_calibration`)

```mojo
from qumo.qec.gap_calibration import fit_gap_slope, residual_risk, gate_threshold, deferred_fraction_limit, residual_limit

var fit = fit_gap_slope(gaps, fail)              # GapSlope(a, se, n_used, n_excluded, iterations)
var risk = residual_risk(gaps, 4.0, fit.a)       # estimated Pr(accepted and wrong) at tau = 4
var gt = gate_threshold(p_fast, p_slow, 0.25)    # GateThreshold(tau, deferred, ratio, needs_gate)
```

Pure functions on the gaps of decoded shots (for example `GapResult.gap` from `GapDecoder`) and
their failure outcomes; they run no decoder. They follow T. Chen, Y. Deng and F. Chen,
"Nishimori-Calibrated Decoding Cascades for Topological Quantum Codes", arXiv:2612.20553 (v1,
not peer reviewed). The gap is calibrated when Pr(fail | g) = 1 / (1 + e^(a g)) with a = 1, the
Nishimori value (Eq. 1, S3): then the gap behaves like the exact posterior log-odds of the two
classes. a < 1 means the gap overstates confidence, a > 1 that it understates it. For a matching
gap the law is empirical; the paper measures a = 0.81 to 0.90 for plain matching (the gap
`GapDecoder` computes) and 0.94 to 1.03 for its shared-graph correlated gap on surface codes at d <= 9 (up to 1.145 at d = 13)
(Table S1). QUMO has not measured a on its own decoders.

* `fit_gap_slope(gaps, fail, g_max = 12.0)`: maximum-likelihood a (safeguarded Newton on the
  score, which is decreasing in a). Shots with `gap >= g_max` are the overflow bin and are left
  out, as in the paper's fits (Table S1); a `+inf` gap is always in that bin. Zero gaps (ties)
  are kept but carry no information. `fail` holds 0/1 outcomes or failure probabilities in
  [0, 1]. `se` is the Wald standard error 1/sqrt(Fisher information) for independent 0/1
  outcomes; the paper gives profile-likelihood intervals instead. A negative a is returned.
  Data with no failure, or no success, at a positive gap below `g_max` have an infinite
  maximum-likelihood a and are refused.
* `residual_risk(gaps, tau, a = 1.0)` (Eq. S8): (1/N) sum over shots with `gap >= tau` of
  1 / (1 + e^(a gap)), with N = all shots. Under the calibration law its mean is the probability
  that a shot is committed (gap >= tau) and wrong.
* `deferred_fraction_limit(tau, a = 1.0)` = 2 sinh(a tau / 2) and `residual_limit(tau, a = 1.0)` =
  e^(-a tau / 2) (Eq. 4, S7): the limits of U(tau) / P_c and E_res(tau) / P_c at fixed tau when
  the variance of the gap distribution grows with d (7.25 and 0.135 at a = 1, tau = 4). They are
  asymptotic: the paper measures E_res(4) / P_c = 0.094 to 0.156 on surface codes, and the d = 7
  repetition model of the example gives U(4) / P_c = 7.25 but E_res(4) / P_c = 0.080.
* `gate_threshold(p_fast, p_slow, eta, a = 1.0)` (Eq. 5, S11): the threshold that makes the
  committed fast-decoder error eta * p_slow in that limit, tau* = (2/a) ln(r) with
  r = p_fast / (eta p_slow), and the deferred fraction U(tau*) = p_fast (r - 1/r). For r <= 1 no
  gate is needed (`tau = 0`, `deferred = 0`, `needs_gate = False`). U(tau*) is not clamped: the
  formula holds only where it is small.

The paper's Eq. 4 and Eq. 5 use the local boundary slope near g = 0 (a_loc, SM S1.2). QUMO fits only
the global slope (`fit_gap_slope`) and does not measure a_loc: `gate_threshold`,
`deferred_fraction_limit` and `residual_limit` take the a you pass as a stand-in for a_loc, as the
paper's Table S1 "lin." column does. `residual_risk` takes the global a, for calibration over the
full gap range (SM S1.2). `U(tau*)` from `gate_threshold` is the small-P formula value: it is not
clamped and can exceed 1, and it is meaningful only when it is much less than 1.

There is no default tau: the paper's tau = 4 comes from its own decoder pair (P_c / P_s of 1.5 to
2, eta about 0.25). Gaps are compared with tau in floating point (nats). Invalid input raises
QM-E744.

Verification: `tests/test_qec_gap_calibration.mojo` checks the fit against hand-solved
likelihoods (a = ln 2 and its standard error sqrt(15/58) on two gap values, a = ln(3)/2 on one,
a = -ln 3), the overflow bin (keeping a failure at g = 12 changes a to -0.062), fractional
outcomes drawn from the law (a recovered to 1e-9), 20000 sampled shots (within 5 standard errors),
a gap of 2000 nats, and every refusal; the other functions against closed forms and the paper's
quoted values. `examples/error_correction/gap_calibration.mojo` uses the d = 7 repetition code
under capacity noise, where the gap is the exact log-likelihood ratio and a = 1 exactly: a fitted
on exact failure probabilities is 1 to 1e-9, `residual_risk` equals the sum of the exact
posteriors of the committed shots, and both agree with enumeration over all 2^7 errors.

Not implemented (they need decisions first): the boundary cap tau_cap on the gap, a gap-gated
cascade wrapper, the shared-graph correlated gap, a slow hypergraph decoder. None of the paper's
accuracy, threshold or timing numbers is reproduced.

## Sliding-window decoding (`qumo.qec.window`)

`plan_windows(dem, rounds_of, window, step)` cuts a model into overlapping windows
and `SlidingWindowDecoder[D]` runs any `Decoder` over them, committing only the first
`step` rounds of each. `0 < step <= window`, and `(rounds - window) % step == 0` when
`window < rounds` (cudaq-qec's rule); a window of `rounds` or more is one window (QM-E736).
The `Decoder` trait returns an observable mask and says nothing about edges, so each
window's model adds virtual observables on the detectors a committed error touches
past the commit region; with more of those than free mask bits a window has several
decoders on the same syndrome. That needs deterministic decoders, which all of
QUMO's are. Errors touching an already decided round are removed from later windows.

| d = 5, 24 rounds, p = 0.004, 40000 shots | logical errors |
|---|---|
| plain sparse blossom | 1483 |
| window 13, step 4 | 1483 |
| window 7, step 2 | 1495 |
| window 5, step 5 (no buffer) | 2835 |

`window >= rounds` is the plain decoder, shot for shot (tested).

### Paired shots (Delta-b)

The window is an approximation of matching the whole record. Failure counts hide how often the
two differ, since a failure lost on one shot and one gained on another cancel.
`count_disagreements(a, b, samples)` (`qumo.qec.decoders`) counts the shots on which two decoders
predict different observable flips on the same samples. With the window as `a` and plain matching
as `b` this is QUMO's window-vs-full Delta-b, analogous to the paper's Delta-b: Li,
[arXiv:2612.16049](https://arxiv.org/abs/2612.16049) (v1, one author, no peer review), counts the
trajectories on which any two of full matching, exact fusion and the window differ in the logical
bit (Table 1). There, with blocks of d rounds and a buffer of d rounds at d = 13, 15 and 17 over
10,000 rounds, that Delta-b was 0 on 10^8 trajectories at p = 0.1%, and 4 / 2 / 0 at 0.2% and
303 / 76 / 13 at 0.3% (of 10^6 each). The paper does not show the window equals full matching
in general; neither does QUMO.

The paper's setting is a rotated surface code X-memory, d = 13 to 17, 10,000 rounds, with Stim 1.16.0
circuit noise (depolarising after Clifford gates and on data qubits, independent reset and measurement
flips, all four equal to p). The table below is not that setting: it uses a surface_z memory with
QUMO's uniform circuit noise, so only the trend is compared.

surface_z memory, rounds 6d - 1 (`plan_windows` counts 6d rounds: the final readout detectors are the
last round), uniform circuit noise, 200000 shots, seed 7, block d rounds; buffer 0 is window d / step d,
buffer d is 2d / d (the paper's schedule), buffer 2d is 3d / d:

| d | p | full matching | PyMatching 2.4.0 | window 2d / d | Delta-b, buffer 0 | buffer d | buffer 2d |
|---|---|---|---|---|---|---|---|
| 3 | 0.001 | 830 | 830 | 832 | 2306 | 2 | 0 |
| 3 | 0.002 | 3216 | 3216 | 3219 | 4958 | 7 | 0 |
| 3 | 0.003 | 7059 | 7059 | 7059 | 7738 | 22 | 0 |
| 3 | 0.005 | 17381 | 17381 | 17390 | 14037 | 65 | 0 |
| 5 | 0.001 | 162 | 162 | 162 | 624 | 0 | 0 |
| 5 | 0.002 | 1298 | 1298 | 1299 | 2824 | 3 | 0 |
| 5 | 0.003 | 4052 | 4052 | 4057 | 6261 | 9 | 0 |
| 5 | 0.005 | 16437 | 16437 | 16467 | 17203 | 84 | 0 |

Window-vs-full Delta-b rises with p. Its fall as the buffer grows is QUMO's own observation: the
paper's table uses one buffer of d, so only the rise with p is comparable to it. It is not zero in
general: at a buffer of d rounds it is 2 shots at d = 3, p = 0.001, and 0 at d = 5, p = 0.001. The
distances and round counts are far from the paper's, so only the trend is compared. PyMatching decoded the same shots on the graph-like model
QUMO exports and agreed with QUMO's plain decoder on every shot; the plain decoder's weight equals
`MatchingOracle`'s optimum on the d = 3 shots checked. Not measured: the window's committed weight
(Delta-W; the `Decoder` trait returns no weight), the far-boundary flag, a ragged last block (QUMO
keeps cudaq-qec's rule) and exact fusion. Example:
[`examples/error_correction/window_paired_shots.mojo`](../../examples/error_correction/window_paired_shots.mojo),
reference [`window_paired_shots_ref.py`](../../examples/error_correction/window_paired_shots_ref.py);
tests: `tests/test_qec_window_paired.mojo`.

## Readout mitigation past 24 qubits

`qumo.noise.mthree.mitigate_counts_m3(counts, cal, hamming=3)` is M3: the assignment
matrix restricted to observed strings within a Hamming distance, renormalised, solved
by preconditioned BiCGSTAB. It has no 2^n allocation; 40 qubits and 1116 strings run
in a test, and quasi-probabilities match `mthree` 3.0 to 5e-9 at 12 and 30 qubits.
At full Hamming range on all strings it equals `mitigate_counts`. T-REX, which
targets expectation values, is in [Algorithms](algorithms.md).

## Plugging in an AI decoder (AlphaQubit-style)

A neural decoder is just another `Decoder`:

```mojo
struct NeuralDecoder(Decoder):
    var model: MyCompiledModel        # e.g. a MAX graph / ONNX session handle (ArcPointer-shared)
    var coords: List[Float64]         # CodeCircuit.detector_coords: (x, y, t) per detector
    def name(self) -> String: return "neural"
    def decode(mut self, fired: List[Int]) -> UInt64:
        # build the (rounds x stabilizers) event tensor from `fired` + coords,
        # run the network, threshold the logit(s) -> observable mask
        ...
```

* **Training data**: `FrameSimulator.sample_detectors()` produces labelled
  data (detection events + true observable flips) at >10⁷ shots/s with
  deterministic seeds; `CodeCircuit.detector_coords` gives the spatial/
  temporal layout a transformer/recurrent model needs (AlphaQubit consumes
  per-round stabilizer events in exactly this form). Calibrated noise
  (`apply_noise_model`) gives the realistic, non-uniform training
  distribution; `detector_error_model` gives per-edge priors that can be fed
  as extra inputs (as AlphaQubit does with PyMatching-style weights).
* **Inference** runs inside `sample_and_decode` / `decode_samples`, one copy
  per worker thread; share heavy weights through an `ArcPointer` as
  `MwpmDecoder` does with its distance table. For GPU batch inference,
  implement batching in your own loop over `DetectorSamples` (bit-packed,
  detector-major per 512-shot batch) and keep `decode()` for the single-shot
  fallback.
* **Evaluation** is apples-to-apples with MWPM/UF: same circuits, seeds,
  `ExperimentResult` statistics and Sinter-style stopping.
* Soft readout information (analog IQ) is not modelled yet; the natural
  extension is a per-measurement confidence array next to `MeasurementSamples`.

## Error codes (QM-E7xx)

| Code | Meaning | Hint |
|---|---|---|
| QM-E701 | Non-Clifford gate/rotation in the stabilizer, frame, DEM or Stim-export path | use `qumo.sim.runner` (state vector), or angles that are multiples of π/2 |
| QM-E702 | Unbound symbolic parameter in a Clifford-only path | `circuit.bind(values)` first |
| QM-E703 | Non-deterministic detector/observable (anticommutes with a measurement, reset or the initial state) | fix first-round detectors / logical basis |
| QM-E704 | Unsupported feed-forward for frame simulation / Stim export (only X/Y/Z conditioned on one measured clbit) | use `sample_stabilizer()` |
| QM-E705 | Size limit (clbits > 62 for integer counts, > 64 observables, > 64 detectors for lookup, > 24 qubits for dense mitigation) | use bit-packed outputs / another decoder |
| QM-E706 | Invalid code parameters (name, distance, rounds, basis) | `surface_z`, `surface_x`, `repetition`; d ≥ 2, rounds ≥ 1 |
| QM-E707 | Unknown decoder name | `mwpm` (sparse blossom), `sparse_blossom`, `mwpm_dense`, `mwpm_correlated`, `uf`, `lookup`, or pass a `Decoder` to `sample_and_decode` |
| QM-E708 | Reserved: decoding failure (decoders currently count isolated defects in `failures` instead of raising) | check DEM connectivity |
| QM-E709 | Invalid calibration / noise model (T2 > 2·T1; a readout or one-qubit gate error outside [0, 0.5]; a two-qubit gate error outside [0, 0.75]; a circuit wider than the model; singular confusion matrix; empty counts; M3 solve that does not converge) | check units and calibration data |
| QM-E710 | Fit failure (fewer than 3 points, RB inverse not found) | more lengths / delays |
| QM-E711 | Noise probability outside [0, 1] | e.g. `NoiseParams.uniform(0.001)` |
| QM-E712 | Internal invariant violation in sparse blossom (never raised per shot; counted in `SparseBlossomDecoder.anomalies`, must stay 0) | report the syndrome; decode it with `mwpm_dense` meanwhile |
| QM-E713 | Stabilizer tableau too large: the limit is 262144 qubits (about n²/2 bytes, 32 GiB) | split the circuit, or drop the wires no operation uses |
| QM-E731 | Correlated matching (`mwpm_correlated`) got an error probability above 0.5 | use plain `mwpm` for this detector error model |
| QM-E732 | Invalid `PAULI_CHANNEL_2` or correlated error: wrong number of probabilities or letters | 15 probabilities in Stim's order; one Pauli letter per qubit |
| QM-E733 | `ELSE_CORRELATED_ERROR` has no detector error model | sample it with the Pauli-frame simulator |
| QM-E734 | Stim circuit text could not be parsed or uses an instruction that is not imported | see Stim interoperability above |
| QM-E735 | Stim detector error model text could not be parsed (the message has the line), or a probability above 1 | Stim's format: `error(p) D0 D1 ^ D2 L0`, `detector`, `logical_observable`, `shift_detectors`, `repeat` |
| QM-E736 | Invalid sliding-window setup: `step <= 0`, `window < step`, `(rounds - window) % step != 0` when `window < rounds`, no detector rounds, a decoder count that differs from the window count, or more than 63 observables | `0 < step <= window` and `(rounds - window) % step == 0`; `window >= rounds` is allowed and is the plain decoder |
| QM-E737 | `missing_detectors` needs a Clifford circuit with at most 20000 measurements | bind parameters and remove non-Clifford gates |
| QM-E740 | `circuit_distance`: `max_weight < 1`, `node_limit < 1`, more than 64 observables, a negative detector id, or `^` pieces that do not XOR to the symptom | use `max_weight >= 1` and `node_limit >= 1`; a spent budget is not an error (status `budget`) |
| QM-E742 | Complementary gap: observable not in the model or flipped by no edge, an edge between two detectors that flips it, conflicting parallel edges (different observable masks), or bad `postselection_curve` input (empty, unequal lengths, NaN score, failure outside [0, 1], alpha outside (0, 1]) | build the DEM with `decompose=True`; `0 < alpha <= 1` |
| QM-E744 | Gap calibration (`fit_gap_slope`, `residual_risk`, `gate_threshold`, `deferred_fraction_limit`, `residual_limit`): empty or unequal lists, NaN or negative gap, failure outside [0, 1], `g_max` NaN or <= 0, every shot in the overflow bin, no failure or no success at a positive gap below `g_max` (unbounded slope), tau or a or eta NaN, infinite or out of range, error rate outside (0, 1], ratio overflow, no convergence | a slope fit needs failures and successes at positive gaps below `g_max`; `tau >= 0`, `a > 0`, `eta > 0`, rates in (0, 1] |

## Benchmarks

All numbers: Apple M5 laptop (4 performance + 6 efficiency cores;
`parallelism_level()` = 4), shared with other jobs while measuring, so
absolute throughputs carry ±30 % noise; ratios come from interleaved A/B
runs. Rotated surface code memory-Z (rounds = d) unless stated, uniform
circuit noise p; Stim 1.16 and PyMatching 2.4.0 run on the *identical*
circuit exported by `to_stim()`.

### Part A — logical error rates (`bench/bench_qec.py --part A --shots 500000 --dense`)

QUMO samples with its own frame simulator and decodes in the fused parallel
loop; PyMatching decodes Stim samples (decode-only, one thread). 500 k shots
per point.

| d | p | DEM == Stim | p_L PyMatching | p_L QUMO `mwpm` (sparse blossom) | z | p_L QUMO `mwpm_dense` | p_L QUMO UF | Stim sample/s | QUMO sample/s (1 thr) | QUMO sample/s (all thr) | PyMatching dec/s (1 thr) | QUMO `mwpm` sample+dec/s (all thr) | QUMO UF sample+dec/s (all thr) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.001 | yes | 8.12e-04 | 8.46e-04 | +0.59 | 8.46e-04 | 8.74e-04 | 1.21e7 | 4.58e7 | 1.07e8 | 1.84e7 | 2.25e7 | 6.12e6 |
| 3 | 0.002 | yes | 3.10e-03 | 3.11e-03 | +0.05 | 3.11e-03 | 3.19e-03 | 6.5e6 | 2.93e7 | 6.28e7 | 4.47e6 | 4.23e6 | 2.15e6 |
| 3 | 0.003 | yes | 6.94e-03 | 6.86e-03 | -0.52 | 6.86e-03 | 7.04e-03 | 7.61e6 | 1.98e7 | 6.77e7 | 5.29e6 | 9.85e6 | 1.74e6 |
| 3 | 0.005 | yes | 1.76e-02 | 1.77e-02 | +0.61 | 1.77e-02 | 1.82e-02 | 4.99e6 | 1.86e7 | 4.68e7 | 3.15e6 | 8.24e6 | 1.02e6 |
| 5 | 0.001 | yes | 1.30e-04 | 1.22e-04 | -0.36 | 1.22e-04 | 1.34e-04 | 2.29e6 | 9.32e6 | 3.65e7 | 2.11e6 | 4.17e6 | 9.57e5 |
| 5 | 0.002 | yes | 9.96e-04 | 1.06e-03 | +1.03 | 1.06e-03 | 1.15e-03 | 1.72e6 | 7.48e6 | 2.82e7 | 7.87e5 | 3.97e6 | 5.81e5 |
| 5 | 0.003 | yes | 3.43e-03 | 3.44e-03 | +0.03 | 3.44e-03 | 3.67e-03 | 1.72e6 | 7.73e6 | 2.38e7 | 7.88e5 | 3.35e6 | 5.06e5 |
| 5 | 0.005 | yes | 1.40e-02 | 1.43e-02 | +1.28 | 1.43e-02 | 1.54e-02 | 1.15e6 | 6.01e6 | 1.04e7 | 3.04e5 | 1.39e6 | 2.0e5 |
| 7 | 0.001 | yes | 2.40e-05 | 1.40e-05 | -1.15 | 1.40e-05 | 1.60e-05 | 9.74e5 | 3.58e6 | 1.22e7 | 8.1e5 | 2.35e6 | 3.74e5 |
| 7 | 0.002 | yes | 2.84e-04 | 2.82e-04 | -0.06 | 2.82e-04 | 3.16e-04 | 6.87e5 | 1.92e6 | 5.25e6 | 3.27e5 | 1.26e6 | 1.66e5 |
| 7 | 0.003 | yes | 1.40e-03 | 1.41e-03 | +0.16 | 1.41e-03 | 1.52e-03 | 7.65e5 | 2.03e6 | 6.9e6 | 2.35e5 | 7.36e5 | 1.15e5 |
| 7 | 0.005 | yes | 1.03e-02 | 1.00e-02 | -1.36 | 1.00e-02 | 1.11e-02 | 3.97e5 | 2.48e6 | 7.4e6 | 8.02e4 | 3.36e5 | 5.91e4 |

* **DEM**: identical mechanism sets, max relative probability difference ≤ 7e-13.
* **MWPM vs PyMatching**: max |z| = 1.36 over 12 points — statistically
  indistinguishable. Sparse and dense MWPM report the *same* error count on
  all 12 points (same QUMO samples). UF is 3–14 % worse (expected), and
  with sparse blossom in place the exact matcher is now also 2–7× *faster*
  than QUMO's UF in the fused loop (UF still allocates per shot).
* **Sampling**: 2.6–6× Stim single-threaded, 8–19× with all cores (Stim
  timed with `bit_packed=True`, single-threaded as Stim is).

### Part B — identical syndromes (`bench/bench_qec.py --part B --tp-shots 30000 --reps 5`)

Stim samples detection events once (b8 file); PyMatching (`decode_batch`)
and QUMO's sparse blossom (`bench/bench_qec_decoders.mojo --decode`) decode
the *same* shots. Decode-only throughput, medians of 5 interleaved A/B
repetitions; QUMO "all thr" = one decoder copy per worker (4 workers).

| code | d | p | shots | events/shot | predictions differ | errors PyMatching | errors QUMO | PyMatching dec/s (1 thr) | QUMO dec/s (1 thr) | QUMO / PyMatching (1 thr) | QUMO dec/s (all thr) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| surface_z | 5 | 0.001 | 30000 | 1.7 | 0 | 4 | 4 | 2.73e6 | 3.88e6 | 1.42 | 9.24e6 |
| surface_z | 5 | 0.005 | 30000 | 8.3 | 0 | 444 | 444 | 5.12e5 | 7.26e5 | 1.42 | 2.16e6 |
| surface_z | 7 | 0.001 | 30000 | 5.4 | 0 | 0 | 0 | 1.08e6 | 1.70e6 | 1.57 | 4.12e6 |
| surface_z | 7 | 0.005 | 30000 | 25.0 | 0 | 310 | 310 | 1.72e5 | 2.32e5 | 1.34 | 6.67e5 |
| surface_z | 9 | 0.001 | 30000 | 12.0 | 0 | 0 | 0 | 5.34e5 | 7.40e5 | 1.38 | 1.77e6 |
| surface_z | 9 | 0.005 | 10000 | 55.7 | 0 | 68 | 68 | 7.44e4 | 1.04e5 | 1.39 | 2.91e5 |
| surface_z | 11 | 0.001 | 30000 | 22.6 | 0 | 0 | 0 | 2.19e5 | 3.56e5 | 1.63 | 9.61e5 |
| surface_z | 11 | 0.005 | 10000 | 105.2 | 0 | 49 | 49 | 4.14e4 | 5.56e4 | 1.34 | 1.50e5 |
| surface_x | 5 | 0.005 | 30000 | 8.4 | 0 | 486 | 486 | - | - | - | - |
| surface_x | 7 | 0.005 | 30000 | 25.3 | 1 | 365 | 366 | - | - | - | - |
| repetition | 7 | 0.01 | 30000 | 3.5 | 0 | 9 | 9 | - | - | - | - |
| repetition | 11 | 0.005 | 10000 | 4.7 | 0 | 0 | 0 | - | - | - | - |

* **Agreement**: identical predictions on 299 999 of 300 000 shots. The one
  difference (surface_x d=7, shot 26723, 54 detection events) is a genuine
  degenerate tie: QUMO's and PyMatching's matchings have the same integer
  weight 640 799 958 (= the oracle optimum; 126.3746815 nats) but pair six
  events differently, with opposite observable parity.
* **Speed**: QUMO's sparse blossom decodes 1.34–1.63× more shots per second
  than PyMatching 2 on one thread for d = 5–11 at p = 0.1 % and 0.5 % (the
  DoD target was "within 2×"). Hardware instruction counts (`/usr/bin/time
  -l`, decode-only deltas, single thread, same syndrome distribution) agree:
  at p = 0.5 % QUMO retires 0.81–0.96× PyMatching's instructions per shot
  (d = 7: 47.8 k vs 50.8 k; d = 11: 236 k vs 246 k), at p = 0.1 % and
  d ≥ 7 ~0.7×. PyMatching's figures include its batch-API overhead (one
  dense uint8 detector row per shot), so per-algorithm the two are close
  to parity rather than QUMO being fundamentally faster.
* **Profile** (d = 7, p = 0.5 %, 25 events/shot): ~93 node scans, 64 heap
  push/pop pairs, ~14 region collisions, 3.4 boundary hits and 0.4 blossoms
  per shot; neighbour scans are ~42 % of the time, the binary-heap event
  queue ~22 %, the rest is the matcher, region pools and extraction. About
  half the node events are lazy re-checks of nodes whose region froze (the
  same lazy-invalidation strategy as PyMatching).

### Sparse vs dense MWPM (`bench_qec_decoders --self ... 3`, single thread)

| d | p | events/shot | `mwpm_dense` µs/shot | `mwpm` (sparse blossom) µs/shot | speed-up |
|---|---|---|---|---|---|
| 3 | 0.001 | 0.3 | 0.13 | 0.024 | 5.4× |
| 3 | 0.005 | 1.4 | 0.66 | 0.17 | 3.7× |
| 5 | 0.001 | 1.8 | 0.69 | 0.17 | 4.0× |
| 5 | 0.005 | 8.3 | 16.3 | 1.09 | 15× |
| 7 | 0.001 | 5.4 | 5.4 | 0.82 | 6.6× |
| 7 | 0.005 | 25.0 | 223 | 4.3 | 52× |

(Measured back-to-back on the loaded machine; an earlier, quieter run gave
~64 µs/shot for the dense decoder at d = 7, p = 0.5 %.)

### QUMO only (`bench/bench_qec.mojo 200000`, earlier run, same machine; the MWPM column was measured with the dense decoder, which gives the same predictions)

| d | qubits | ops | detectors | DEM mechanisms | DEM extraction | sample shots/s (all thr) | shot·ops/s | UF p_L @ p=0.3 % | MWPM p_L @ p=0.3 % |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 17 | 414 | 24 | 285 | 2.3 ms | 1.0e8 | 4.3e10 | 6.95e-3 | 6.80e-3 |
| 5 | 49 | 1950 | 120 | 1945 | 15 ms | 2.2e7 | 4.3e10 | 3.55e-3 | 3.30e-3 |
| 7 | 97 | 5390 | 336 | 6077 | 40 ms | 9.2e6 | 5.0e10 | 1.54e-3 | 1.46e-3 |

Below threshold the logical error rate falls with distance (p = 0.1 %:
d=3 8e-4 → d=5 1.3e-4 → d=7 ~2e-5; UF crossing point ≈ 0.6–0.8 % from the
`threshold_sweep` example).

## Python streaming interface (`qumo_py.QecMemory`)

`qumo_py.qec_memory(code, distance, rounds, p)` returns a `QecMemory`
(generated circuit, detector error model, sparse-blossom decoder):
`sample(shots, seed, device, threads)` returns packed detection events and
observable flips as hex strings (one ceil(D/8)-byte record per shot, bit k
of byte j = detector 8j + k, Stim's b8 layout) from CPU or GPU Pauli frames;
`decode(dets_hex, shots, threads)` returns packed predictions (threads=1:
one decoder in this thread, 0: all cores); `info()`, `dem_text()`,
`stim_text()`. `examples/heterogeneous/realtime_qec` streams it to a pool of
decoder processes under a real-time budget. `dem_text()` is the graph-like
form (`decoders.graphlike_dem`): every hyperedge is written as the pieces the
matching decoders decompose it into, so PyMatching built from it matches
QUMO's decoders shot for shot except equal-weight ties (0-1 in 50,000 shots on
d = 5/7 surface and repetition codes).

## Limitations / next steps

* Sparse blossom (`mwpm`) is exact w.r.t. the discretised weights
  (2²⁴ levels, PyMatching's choice): two matchings whose float weights differ
  by less than the rounding step can be ranked differently than with exact
  real weights. Edge weights come from `MatchingGraph`, i.e. log((1−p)/p)
  clamped to [1e−3, 50] nats — p > 0.5 edges are *not* turned into negative
  weights as PyMatching does. `decode_to_edges` returns matched detection-event
  pairs with their observable masks; `mwpm_correlated` expands those to edges by
  shortest path, so with ties its path can differ from PyMatching's search flooder
  (the error counts above stay within noise). Events in an odd component without
  a boundary are counted in `failures`.
* Single-thread throughput is on par with PyMatching 2 (see Benchmarks); the
  remaining cost is dominated by neighbour scans (~45 % of instructions) and
  the binary-heap event queue (~20 %); PyMatching's radix heap and 32-bit
  cyclic times are not ported.
* The dense `mwpm_dense` decoder is O(k³) per component — only for small codes.
* Lookup decoder ≤ 64 detectors; DEM ≤ 64 observables; APSP table ≤ 3000 nodes.
* Frame simulation supports only single-clbit Pauli feedback; general
  feed-forward uses tableau trajectories (`sample_stabilizer`).
* Stabilizer-side noise is Pauli only (no leakage, no coherent errors);
  `PAULI_CHANNEL_2` and `E` give correlated crosstalk, and Kraus channels run on
  the density matrix and on trajectories. Asymmetric readout is handled by
  mitigation, not by the circuit noise model.
* Codes: repetition + rotated surface (Z/X memory). Color codes, lattice
  surgery, stability experiments are natural additions to `codes.mojo`.
* The complementary gap (`qumo.qec.gap`) needs the observable on boundary edges only (an
  internal edge that flips it is refused, QM-E742), and it runs two matchings per shot, about
  twice the decoding time (not measured).
