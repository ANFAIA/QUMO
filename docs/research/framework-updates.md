---
title: Framework updates
section: research
status: review
aliases: [docs/FRAMEWORK_UPDATES.md, docs/REVIEW_FRAMEWORK_UPDATES.md]
---

# Framework updates reviewed, 2026-11-26

What changed in the frameworks QUMO draws from, and what QUMO did about it. Status:
**done** (with the place it landed), **deferred** (worth doing, not in this round;
tier 2 or 3) or **skipped** (with the reason). "Have" means QUMO already had it.
Cross-checks live in `bench/crosscheck/tier1.py`; per-feature numbers are in the
module docs linked below.

Versions (2026-11-26): Qiskit 2.6.2, qiskit-ibm-runtime 0.52.1, Aer 0.18.4, pytket
2.18.5, tket-py 0.15.16, tket (Rust) 0.23.1, guppylang 1.2.2, guppyft 0.7.0, CUDA-Q
0.17.0, cudaq-qec 0.9.1, PennyLane 0.45.1, Catalyst 0.15.0, Cirq 1.7.0, Stim 1.16.0,
PyMatching 2.4.0, QDK 1.34.0, Braket 1.128.2, Qibo 0.3.7; also reviewed: bloqade-tsim
1.1.0, bloqade-analog 0.16.9. Toolchain: Mojo 1.3.0, MAX 26.8.0. The versions are those
of the latest review; rows from earlier rounds name the version they came from, and
"done" rows were not re-checked against the new releases. Candidates of the 2026-11-26
review are in [their own section](#candidates-of-the-2026-11-26-review).

## Language and IR

| Feature | Source | Status |
|---|---|---|
| `ctrl(k) @`, `negctrl(k) @` for any gate; MCX, MCPhase synthesis (`kg24`, `i15`, no-ancilla) | Qiskit 2.1-2.6 | done, `qumo.ir.mc`, [Algorithms](../reference/algorithms.md) |
| `hp24`, `sp22` MCX | Qiskit 2.6 | deferred: hp24 beats QUMO from 7 controls without ancillas |
| Lazy multi-controlled opcode with an `mc_synth` pass | Qiskit 3.0 direction | deferred |
| `box`, `box[dur]`, annotations | Qiskit 2.1, CUDA-Q atomic regions | done: barrier on each side, annotations warn (QM-W052) |
| `switch`, Qiskit's `switch_dummy` and V1 forms | OpenQASM 3, Qiskit | done, register conditions |
| Verbatim box semantics, `Circuit.protect` | Braket, CUDA-Q 0.16 | deferred: `box` only stops motion across it |
| `delay`, `stretch`, scheduling, dynamical decoupling | Qiskit, Cirq | deferred |
| Constant `break` / `continue` | QDK 1.31 | done through `Program`: a loop with either stays a region, simulated and compiled; [Control flow and classical variables](../reference/control-flow.md) |
| `while`, classical variables, CFG IR | Qiskit, Guppy; `cirq.While` exists only in 1.8.dev, unreleased (the latest Cirq release is 1.7.0) | done on the CPU, `qumo.ir.program`: regions on a tape with a derived CFG, a separate type from `Circuit`, [Control flow and classical variables](../reference/control-flow.md). Hardware and GPU are deferred |
| Text circuit drawer | Cirq, Qibo, PennyLane | done, `Circuit.draw()`, `qumo draw`, `qumo_draw`, `qumo_py.draw` |
| Quantikz / LaTeX drawing | Cirq 1.7 | deferred |
| Multi-qubit Pauli operators beyond 64 qubits | Qiskit `SparseObservable` | deferred; still needed for Pauli propagation past 64 qubits (`propagate_pauli` stops there with QM-E435) |
| `defcal`, QPY, C API, Rust internals, HUGR internals | Qiskit, Quantinuum | skipped: no neutral value, or vendor formats |
| `FreeParameterExpression` math functions | Braket 1.119 | skipped: affine `Param` is deliberate, adjoint gradients rely on it |
| OpenQASM 2 `^` as the power operator; `pi`, `tau`, `euler` rejected as declared names (QM-E522) | Qiskit 2.6.x fixes (expression domain errors, constant-name collisions); research-watch 2026-11-17 | done, `qumo/ir/qasm_parser.mojo`, regression tests in `tests/test_qasm_qiskit26.mojo`. Both were QUMO bugs the tests exposed |
| QIR export: QIR 1.0 Base Profile, LLVM text (`to_qir`, `qumo convert --to qir`, `qumo_convert` `to: "qir"`, Python `qumo.Circuit.to_qir()`); Adaptive Profile and QIR 2.0 deferred | QDK 1.34, Qibo; [QIR spec 1.0](https://github.com/qir-alliance/qir-spec/tree/1.0/specification) | done, `qumo/ir/qir.mojo`, checked with pyqir 0.12.9, llvm-as 18, qir-runner 0.9.7 and QDK 1.34 (`bench/crosscheck/qir.py`) |

## Compiler

| Feature | Source | Status |
|---|---|---|
| Target angle bounds, `WrapAngles` | Qiskit 2.2 | done, `wrap_angles`, spec `rzz[0:pi/2]`; plugin no longer needs `_is_valid_rzz_pub_helper`, `FoldRzzAngle` stays as a fallback |
| Calibration plumbing, `VF2PostLayout`, fidelity scoring | Qiskit 2.2, 2.3 | done, `post_layout`, `Target.set_calibration`, [Compiler](../reference/compiler.md) |
| Error-aware routing, KAK and 1q choice | Qiskit 2.5, 2.6 | deferred |
| `LitinskiTransformation`, PBC | Qiskit 2.2-2.5, PennyLane 0.44, Catalyst | done, `to_pbc`; `PPM` compilation passes (`ppr_to_ppm`, `reduce_t_depth`) deferred |
| T-count objective | Qiskit `COUNT_T`, tket T optimisation | done, `pauli_simp(objective=t)` |
| TODD (`t_opt`) | tket 0.15.10, PennyLane `todd` | deferred: largest T gain available, FT-only |
| PCOAST-style greedy synthesis | tket pg-libs | deferred |
| gridsynth, Clifford+T preset | Qiskit 2.3, CUDA-Q 0.16, Catalyst 0.14, Qibo | deferred: needs big integers |
| QM-E604 names the input gate | review finding | done |
| MCTS Pauli synthesis | Qiskit 2.6 | deferred |
| Measurement-aware cleanups, light cone | Qibo 0.3.6, Cirq 1.7 | deferred: must stay out of O0-O3 |
| QSD for 3-5 qubit unitaries | CUDA-Q 0.16, Qiskit | deferred: no n-qubit unitary op |
| `disentangle_cnot` | PennyLane 0.45 | deferred |
| Directed targets, native `gate_direction` | Cirq, Qibo | deferred |
| 3-iSWAP SU(4) | Cirq 1.8.dev | deferred, unreleased upstream |
| Multithreaded passes, foldhash | Qiskit 2.5 | skipped: Rust tuning; moves the speed baseline, rerun benchmarks against 2.6 |

## Noise and simulation

| Feature | Source | Status |
|---|---|---|
| `NoiseModel.from_target`, `emulate` | Braket 1.112 | done, `qumo.noise.emulate`, `qumo_emulate` |
| Trajectory deduplication | CUDA-Q 0.14 PTSBE | done, `sample_ptsbe`, [Simulation](../reference/simulation.md) |
| T-REX | Cirq contrib, `qiskit-mitigation` | done, `trex_expectation`; not compared with `qiskit_mitigation.TREX` |
| M3 | `mthree` 3.0 | done, `mitigate_counts_m3`, matches to 5e-9 |
| Density matrix, Kraus channels | QDK 1.28, CUDA-Q, Cirq, Aer | done, `qumo.sim.density`, `qumo.ir.kraus` |
| Stabilizer branching | QDK 1.32 | done, `qumo.sim.branching`, with a measurement that never grows the list |
| Pauli propagation | PauliPropagation.jl, Rudolph et al., arXiv:2505.21606; cuPauliProp, pauli-prop | done for <= 64 qubits, `qumo.sim.pauli_prop` (`propagate_pauli`), [Simulation](../reference/simulation.md); example `examples/simulation/pauli_propagation.mojo` reproduces the package's README value. Coefficient and weight truncation with a worst-case error bound (sum of dropped \|c\|), hard term cap, exact Pauli noise; no frequency/path truncation, Monte Carlo or threading. The prerequisite of the row above (Paulis wider than 64 qubits) is not removed: circuits past 64 qubits are refused |
| OBP (operator backpropagation) | addon-obp | deferred |
| MPS | CUDA-Q, qibotn, Aer | done, noiseless: `qumo.sim.mps` (Vidal, quant-ph/0301063) over `qumo.core.svd`; reports its truncation error bound; not in automatic dispatch; no noise, mid-circuit measurement or GPU |
| Twirling, template programs, Samplomatic model | Qiskit | deferred |
| PEC, PEA, Pauli-Lindblad learning | Qiskit | deferred |
| Native Pauli rotation kernel | Lightning 0.45 | deferred |
| Noisy GPU trajectories | QDK 1.25 | deferred |
| Qubit loss, leakage | QDK 1.25-1.32, cuStabilizer 0.5, Selene | deferred |
| Lindblad dynamics | CUDA-Q | deferred |
| Extended stabilizer, TDVP, DMRG | Aer, cuDensityMat | skipped: wait for MPS |
| FT cost of arbitrary rotations | PennyLane estimator | have (`SynthesisModel` in `qumo.compiler.resources`, commit 5a965fa) |
| Adaptive stopping with an empirical-Bernstein confidence sequence (`EBConfidenceSequence`, `adaptive_expectation`) | Hart and Cirstoiu, arXiv:2612.06471; research-watch 2026-12-07 | done for one-setting observables, absolute accuracy, `qumo.sim.cseq`, [Simulation](../reference/simulation.md#10-adaptive-stopping-with-confidence-sequences); relative accuracy and multi-group energies deferred |
| Pooled read-out and shot allocation with an optimality certificate (`allocate_shots`, `qwc_estimate_pooled`) | Lu, Liu and Zhu, arXiv:2612.17178 (Theorem 1, Eqs. 3-5, Eq. B2); research-watch 2026-12-14 | done for product-basis (QWC) settings, `qumo.sim.qwc`, [Simulation](../reference/simulation.md#12-shot-allocation-over-measurement-settings); entangling measurement circuits and circuit search deferred (P2, P3 of the deep review); the paper's rounding (S2.5) not used |
| Measurement-induced transition, long-range Clifford circuits (QCMI crossing) | Otsuka, Seki and Yunoki, arXiv:2504.03472 | example only, `examples/simulation/mipt_long_range_qcmi.mojo` (64 and 128 qubits, tableau); crossing near the paper's p_c = 0.20363 at alpha = 4; no library change, no finite-size fit |

## QEC and FT

| Feature | Source | Status |
|---|---|---|
| Correlated (two-pass) matching | PyMatching 2.3, sinter 1.16 | done, `mwpm_correlated`, opt-in; paired counts match PyMatching, worse at d = 3 in both |
| Stim text import, `PAULI_CHANNEL_2`, `E`, `MPP` | Stim, QDK-Stim | done, `from_stim`, [Error correction](../reference/qec.md) |
| DEM parser, DEM sampler | cudaq-qec 0.7, cuStabilizer 0.3 | done, `parse_dem`, `sample_dem` |
| Exact DEM comparison (`gather_dem`, `compare_dem`) | DEMVal, Luo and Suzuki, arXiv:2611.20501; research-watch 2026-11-22 | done, `qumo.qec.dem_compare`, [Error correction](../reference/qec.md); example `examples/error_correction/dem_exact_comparison.mojo`. Oracle only: no injection reference, no label alignment |
| Exact circuit distance of a DEM (`circuit_distance`) | Cheng, Guo and Pan, arXiv:2611.08247 (SI Sec. 5.1); research-watch 2026-11-27 | done, `qumo.qec.distance`, [Error correction](../reference/qec.md); example `examples/error_correction/circuit_distance_exact.mojo`. Weight-bounded search, plus row projection onto detector sectors (exact odd-closed-walk solve when graph-like) and lifting with a replayed witness (`circuit_distance_reduced`): surface-code memories certified to d = 15. No rank DP, time collapse or completion tables; tropidist not compared |
| Optimal nonadaptive Pauli verification of graph states (test operators, spectral gap, setting counts) | Li, Wu, Li and Zhu, arXiv:2612.17315 (Eqs. 1-4, B1, Thm. 2, Prop. 4, App. D, Fig. 2); research scan 2026-12-11 | done as an example only, `examples/algorithms/graph_state_verification.mojo`: gaps 1/2 and 2/3 for GHZ_3, GHZ_4, Bell, ring C_6 (2-colouring) and the cube reproduced (exact diagonalisation for n <= 7, syndrome spectrum (Eq. 3) for the 8-qubit cube), passing bound checked tight by sampling. Setting-count lower bounds, the open-chain 6-setting protocol and Table 1 asymptotics not reproduced |
| Complementary-gap soft output of matching (`GapDecoder`, `gap_dem`, `postselection_curve`) | Pandey, arXiv:2611.35323 (per-observable gap of rule B; extra-detector construction as cited there from Gidney et al., arXiv:2312.04522, and Meister et al., arXiv:2405.07433); research-watch 2026-11-30 | done, `qumo.qec.gap`, [Error correction](../reference/qec.md); example `examples/error_correction/gap_postselection.mojo`. Gap and post-selection curve only: no code-capacity depolarizing model, no exact class posterior, no correlated gap, so the paper's d = 11 comparison is not reproduced |
| Calibration of the complementary gap: logistic slope fit, residual-risk estimate, fixed-threshold limits, risk-budget gate threshold (`fit_gap_slope`, `residual_risk`, `deferred_fraction_limit`, `residual_limit`, `gate_threshold`) | Chen, Deng and Chen, arXiv:2612.20553 (Eq. 1, 4, 5; SM Eq. S3, S7, S8, S11, Table S1); deep review 2026-12-18 | done, `qumo.qec.gap_calibration`, [Error correction](../reference/qec.md); example `examples/error_correction/gap_calibration.mojo`. Calibration tools only: the boundary cap, the gap-gated cascade, the shared-graph correlated gap and a slow hypergraph decoder are not implemented, so no accuracy, threshold or timing number of the paper is reproduced |
| `missing_detectors`, `count_determined_measurements` | Stim 1.16 | done, `qumo.qec.lint`, matches Stim |
| Sliding-window decoder | cudaq-qec 0.5 | done, `SlidingWindowDecoder[D]` |
| Paired-shot check of the sliding window against full matching (window-vs-full Delta-b, `count_disagreements`) | Li, arXiv:2612.16049 (the paper's Delta-b, Table 1, is analogous and also counts exact fusion); research-watch 2026-12-14 | done, `qumo.qec.decoders.count_disagreements`, [Error correction](../reference/qec.md#paired-shots-delta-b); example `examples/error_correction/window_paired_shots.mojo` with the PyMatching reference `window_paired_shots_ref.py`. Window-vs-full Delta-b only, at d = 3 and 5: no committed weight (Delta-W), far-boundary flag, ragged last block or exact fusion |
| `reichardt` QEC style | guppyft 0.5 | done; not compared with guppyft on Selene |
| Iceberg Pauli exponentials | guppyft 0.5 | done, verified at theta = pi/2 |
| `helix_code()` | arXiv:2609.03194 | done: definition only |
| Exact fault-tolerance check of state preparation (`fault_tolerant_state_preparation`) | Schmid and Wille, arXiv:2611.25107 (Definition 1); research-watch 2026-11-23 | done, `qumo.ft.faults`, [Fault-tolerant programming](../reference/ft.md); example `examples/ft/ft_state_prep_check.mojo`, counts reproduced with Stim 1.16. Check constructions (Block, Bare, Cat) and the Pareto search deferred; MQT QECC not compared |
| Helix architecture | Quantinuum | deferred: needs hypergraph decoding and unreadable figures |
| BP+OSD, Relay-BP, BB codes | cudaq-qec 0.5-0.8 | deferred |
| QRE v3 Pareto estimator, tiered estimator | QDK 1.28-1.33, `pennylane.estimator`, CUDA-Q Logical | deferred |
| Colour codes, chunks, flows | Stim, Chromobius | deferred |
| Exact error of small magic-state factories (3 T to CS, 8-input CCZ, 9-input T) | Balada Gaggioli and Marecek, arXiv:2610.31115; research-watch 2026-11-27 | done as an example, `examples/error_correction/magic_state_distillation_exact.mojo`, [Error correction](../reference/qec.md). Polynomials and harmful counts confirmed by state-vector enumeration; optimality claims, larger factories and 15-to-1 not checked; `resources.mojo` unchanged |
| Exact sign-fault enumeration of magic-state preparations (`magic_state_sign_faults`): suppression order, harmful sets by weight, leading coefficient | Gao, Yuan and Yao, arXiv:2612.10263 (input-noise model of Theorem 3); deep review 2026-12-10 | done, `qumo.ft.magic_faults`, [Fault-tolerant programming](../reference/ft.md); example `examples/ft/magic_prep_sign_faults.mojo`, counts reproduced by a numpy reference. 15-to-1: 35 harmful triples. Class-`C` labels (PG(3,2) test) and the circuit-level coefficient B deferred |
| 15-to-1 distillation gadget | guppyft PR 483 | deferred, unreleased upstream |
| Parallel fused MWPM | NV-Fusion | deferred |
| `ChainedDecoder`, DEM options | cudaq-qec | deferred |
| AI predecoders with vendor weights | NVIDIA Ising | skipped: access-controlled weights |
| Real-time FPGA and GPU links | CUDA-Q Realtime, Backline | skipped: bound to vendor hardware |
| Kibble-Zurek kink full counting statistics (short-range limit) | Grabarits, Carr and del Campo, arXiv:2611.05273 (Eq. 35, Sec. III); examples 2026-12-11 | example only, `examples/chemistry_and_physics/kibble_zurek_kink_statistics.mojo`: 24-qubit state vector against free fermions; fractional long-range couplings and TDVP at L = 150 not reproduced |

## Algorithms

| Feature | Source | Status |
|---|---|---|
| Trim SQD, configuration recovery, `partition_subsample` | qiskit-addon-sqd 0.14 | done in `sqd.mojo`; not compared with the addon |
| IQP template, `iqp_expval` | PennyLane 0.44 | done, `qumo.algorithms.iqp` |
| CVaR objective for VQE and QAOA (`alpha`) | Barkoutsos et al., arXiv:1907.04769; Qiskit `VQE(aggregation=)`; research-watch 2026-11-17 | done, `vqe(alpha=)`, `qaoa_maxcut(alpha=)`, `CVaRObjective`, [Algorithms](../reference/algorithms.md); example `examples/optimization/qaoa_cvar.mojo`. Not a guaranteed gain: the example shows where it is flat |
| Dicke-state preparation | Bärtschi and Eidenbenz, arXiv:1904.07358; prompted by arXiv:2611.27640; research-watch 2026-11-22 | done, `dicke_state`, `append_dicke_state`, `dicke_amplitudes`, [Algorithms](../reference/algorithms.md); example `examples/algorithms/dicke_state.mojo`. The ancilla-free O(n)-gate, O(log n)-depth construction of 2611.27640 is deferred: no gate constants; for n <= 31, and for the 31-qubit blocks used when n >= 32, the paper relies on generic exact synthesis, so no explicit circuit is given |
| Fermi-Hubbard, lattices | Qibo 0.3.6, QDK 1.33 | done, `fermi_hubbard`, `Graph.square_lattice`, `Graph.triangular_lattice` |
| `lie_closure` | Qibo 0.3.6 | done, Pauli strings only |
| PUB `split` | Braket 1.120 | done, `split_pub`, seeds follow the original index |
| MPF | qiskit-addon-mpf | done, `qumo.algorithms.mpf` |
| Suzuki orders above 2 | PennyLane, CUDA-Q Algorithms | done, `trotter(order=4, 6, ...)` |
| Optimised order-8 product formula, 21 Strang steps | Maležič and Ostmeyer, arXiv:2611.27896 (Table 3); research-watch 2026-11-27 | done, `trotter(order=8, scheme="mo8_q21")`, `mo8_q21_weights`, [Algorithms](../reference/algorithms.md); example `examples/chemistry_and_physics/trotter_order8_cost.mojo`. Opt-in: Suzuki order 4 is cheaper at loose targets (1e-1, 1e-2) in the measured case (XZ chain, t = 10); where it loses depends on t. The 30-step generic scheme (Table 4) is deferred: it is not a list of Strang weights |
| Complex-parameter single and double excitations (polar construction) | Harada et al., arXiv:2612.03554 (Eqs. 15, 17); research-watch 2026-12-07 | done, `append_single_excitation_complex`, `append_double_excitation_complex`, [Algorithms](../reference/algorithms.md); example `examples/chemistry_and_physics/complex_ucc_excitations.mojo` |
| Late-time OTOCs of U(1) charge-conserving random circuits, closed form E[C2] = z mu_q (1 - 2/N) | Gharibyan et al., arXiv:2612.10163 (Section 2, Eq. 4); examples screen 2026-12-11 | done as an example, `examples/chemistry_and_physics/otoc_charge_conserving.mojo` (N = 12, 14; dense brute force at N = 4); no OTOC function in the library, N = 34 and hardware numbers not reproduced |
| QUOPS circuits, process polarization (Eq. 1), mirror-circuit fidelity estimation (Eqs. 37-41) and gated score Q | Proctor et al., arXiv:2609.12146 (SI II, Eqs. 1, 9-10, 37-41, Methods); examples screen 2026-12-14 | done as an example, `examples/noise_and_mitigation/quops_polarization_score.mojo` (2-4 qubits, exact density matrices, simulated depolarizing noise); no QUOPS function in the library, hardware scores (Table 1) not reproduced |
| Random-circuit sampling, patch XEB and the Frontier cost model (Eqs. 1-3, Table 1) | Sedrakyan et al., arXiv:2609.28657 | done as an example, `examples/simulation/rcs_patch_xeb.mojo` (20 qubits, state vector); patch XEB against fidelities set by construction, Table 1 t_samp from Eq. 3; hardware run and C_amp contractions not reproduced, no library change |
| First-order Trotter error: rigorous bound and leading-order estimate (`trotter_error`) | Dion and D'Anjou, arXiv:2611.33438 (eq. 6, 16, 19-20; eq. 6 is Childs et al., PRX 11, 011020); research-watch 2026-11-27 | done, `qumo.algorithms.trotter_error`, [Algorithms](../reference/algorithms.md); example `examples/chemistry_and_physics/trotter_error_bound.mojo`. Order 1 only: the paper's eq. 7 (second-order bound) is exceeded in tests as printed, and eq. 18 could not be reproduced; the estimate is labelled as not a bound |
| Stabilizer 2-Renyi entropy and diagonal Clifford-hierarchy levels from it | Lu and Kuo, arXiv:2612.10212 (Lemma 3.2, Eq. 54-55; Prop. 4.6, Eq. 82); Leone, Oliviero, Hamma, arXiv:2106.12587 (Eq. 1); research-watch 2026-12-11 | done, example `examples/simulation/stabilizer_renyi_magic.mojo` (n <= 7, 4^n Pauli sum, no library function); the general theorems are shown only on the paper's n = 4 instances |
| Arithmetic, QROM | QDK 1.25-1.31, PennyLane | deferred |
| LCU, qubitization, QSVT | CUDA-Q Algorithms, PennyLane, Qibo | deferred |
| Classical shadows, tomography | Qibo 0.3.6 | deferred |
| Fermion mappers, FCIDUMP | qiskit-fermions, CUDA-Q | deferred |
| Cutting in Mojo | addon-cutting | deferred |
| Momentum QNG, `conjugate()` | PennyLane | deferred |

## Candidates of the 2026-11-26 review

Proposals only: nothing in this table is implemented. Each row keeps the file's status vocabulary (nothing is **done**; "adopt now" and "prototype" rows are **deferred** until a change lands) and adds the review's rank.

| Feature | Source and date | Status |
|---|---|---|
| Import `T`, `T_DAG`, `S[T]`, `S_DAG[T]` in `from_stim`, with raw detector sampling and early post-selection on the branching simulator; other tagged forms get a coded error (today `I[R_Z(theta=...)]` raises an uncoded one) | tsim 1.1.0; 2026-11-26 | deferred (rank: adopt now): [plan](plans/tsim-bloqade.md#16-recommended-first-slice) |
| AHS JSON export with a capabilities-driven limits check, in the hardware plugins | bloqade-analog 0.16.9, Braket AHS schema; 2026-11-26 | deferred (rank: adopt now): [plan](plans/tsim-bloqade.md#25-recommended-first-slice) |
| Run the IBM plugin tests on qiskit-ibm-runtime 0.52.1, then document the result or bound the version (`>=0.50.1` has no upper bound; 0.52.0 is breaking) | qiskit-ibm-runtime 0.52.0 (2026-11-09), 0.52.1 (2026-11-12); 2026-11-26 | deferred (rank: adopt now): tests not run; the module paths the plugin imports for `is_isa_circuit`, `FoldRzzAngle` and the executor `Sampler` exist at tag 0.52.1 |
| Before a Mojo 1.3 upgrade, audit `String.find()`/`rfind()` uses and `UnsafePointer` | Mojo 1.3 nightly, unreleased (2026-11-25); 2026-11-26 | done with the Mojo 1.3.0 migration (2026-12-18) |
| Active-width planner (report only), then a compile-once active-state-vector sampler | tsim 1.0.0 (2026-11-04), Clifft; 2026-11-26 | deferred (rank: prototype): go/no-go on the measured width |
| Local detuning in `qumo.ir.analog` and `qumo.sim.rydberg` | bloqade-analog 0.16.9 (2026-03-02); 2026-11-26 | deferred (rank: prototype): must stay device-neutral |
| Parallel-window decoding | CUDA-Q QEC 0.9.0 (2026-11-16); 2026-11-26 | deferred (rank: prototype): QUMO has only the serial `SlidingWindowDecoder`; compare logical error rate and throughput |
| Learning DEM error rates from detector data | CUDA-Q QEC 0.9.0, closed source; 2026-11-26 | deferred (rank: prototype): needs an open published method first |
| Mixed (probabilistic) Rz synthesis | PennyLane development changelog (unreleased), arXiv:2203.10064 (not read); 2026-11-26 | deferred (rank: prototype): compare expected T count at equal channel error |
| Cross-check `pauli_simp(objective=t)` with `phase_fold` against tket Pauli-graph resynthesis | tket (Rust) 0.22.1 (2026-10-28); 2026-11-26 | deferred (rank: prototype): independent T and two-qubit counts |
| Amplitude estimation and iterative QPE as library functions | Qibo 0.3.7 (2026-11-10); 2026-11-26 | deferred (rank: prototype): `qumo.algorithms.library` has neither; some examples build their own |
| A user-facing agent skill for QUMO and an execution-verified evaluation of agents writing QUMO code | vendor agent skills (Qiskit, AWS, CUDA-Q Algorithms, tsim), arXiv:2604.08570; 2026-11-26 | skill done, `skills/qumo` (generated from the agent reference, `make check-skills`, [Getting started](../guides/getting-started.md#agent-skill)); the evaluation is deferred (rank: prototype): measure pass@1 with and without skill and feedback |
| tsim cross-check script (after the first slice) and AHS emulator cross-check (after the export); AHS import; blockade-subspace emulator | tsim 1.1.0, bloqade-analog 0.16.9; 2026-11-26 | deferred (rank: defer): optional, no CI dependency |
| Parametric ZX engine; non-Clifford fault distance and determined measurements | tsim (the last two unreleased and experimental); 2026-11-26 | deferred (rank: defer): depends on the width results |
| Native Braket AHS client or gate-model Braket provider | Braket SDK 1.128.2 (2026-11-23); 2026-11-26 | deferred (rank: defer): needs credentials and paid shots |
| Spacetime Pauli checks; fermion and boson operator packages | IBM QDC 2026 (2026-11-11); 2026-11-26 | deferred (rank: defer) |
| Gadget audit with certified fault-distance bounds | QDK `qdk.ec`, 1.33; 2026-11-26 | deferred (rank: defer): `qumo.ft.faults` covers state preparation only |
| Decoder ensembles, cancellation, task graphs, chunked DEMs | CUDA-Q QEC 0.9.0; 2026-11-26 | deferred (rank: defer): wait for a real-time use case |
| Stabilizer-rank sampling, a tsim or bloqade-analog Python bridge, GPU near-Clifford sampling, a sweep/builder language, three-level atom emulation | tsim 1.1.0, bloqade-analog 0.16.9; 2026-11-26 | skipped (rank: skip): provisional upstream, heavy dependencies or low value now |
| IBM `Calibrator`, `resource_units`, IBM Quantum Functions, pulse access | qiskit-ibm-runtime 0.52.0, QDC 2026; 2026-11-26 | skipped (rank: skip): vendor service features |
| CUDA-Q Decoding Server, EDEM, TCBP/JOBS, `custabilizer` | CUDA-Q 0.17.0, QEC 0.9.0 (2026-11-16); 2026-11-26 | skipped (rank: skip): vendor-bound, closed or declared unstable; QUMO has a GPU frame sampler (speed not compared) |

## Toolchain and ecosystem

| Change | Status |
|---|---|
| MCP tool annotations per tool (`ToolHints`); a tool without hints is no longer announced as read-only | done, `qumo/ai/tools.mojo`, [AI-native interface](../reference/ai-native.md); research-watch 2026-11-17 |
| Mojo 1.1 to 1.2, MAX 26.6 to 26.7 | done; pins in the Makefile |
| Mojo 1.2 to 1.3, MAX 26.7 to 26.8 (2026-12-17) | done: [Mojo guide](../guides/mojo-guide.md) lists what moved; pins in the Makefile |
| Qiskit 2.6 baselines | deferred: README and benchmark reports still compare with 2.5.2 |
| `qiskit-aer-gpu` wheels are back | docs updated earlier; the harness fallback is still there |
| `QAOAAnsatz` deprecation | done, `qaoa_ansatz` in the reference script |
| Plugin: `[helios]` and `[local-quantinuum]` conflict, `with_minimal_opt` | documented; code change deferred |
| Qiskit Functions, serverless, IBM-native instructions, Selene plugins | skipped: service or vendor plumbing |
