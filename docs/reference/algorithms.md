---
title: Algorithms
section: reference
status: reference
aliases: [docs/ALGORITHMS.md]
---

# QUMO algorithms (`qumo.algorithms`)

Composable quantum kernels, problem Hamiltonians, exact references, gradients,
optimisers and variational drivers. Everything is plain Mojo on top of the
QUMO IR (`Circuit`, `Param`, `PauliSum`) and the state-vector simulator.

```
qumo/algorithms/
  library.mojo       circuit builders ("kernels"): QFT, Grover, QPE, BV, DJ, ansatze, Pauli exponentials, Trotter
  hamiltonians.mojo  Graph, MaxCut/TFIM/XXZ/H2 Hamiltonians, PauliOperator (H|psi>), Lanczos, dense diag, exact evolution
  gradients.mojo     ExpectationEngine: adjoint / parameter-shift / finite-difference gradients, batched evaluation
  optimizers.mojo    Objective + Optimizer traits; BFGS, Adam, GradientDescent, SPSA, NelderMead; minimize()
  variational.mojo   VQE, QAOA-MaxCut, parameter sweeps / landscapes
  linalg.mojo        state-vector BLAS-1, Jacobi eigensolver, tridiagonal bisection, the Lanczos recurrence (`lanczos`)
  mitigation.mojo    zero-noise extrapolation: unitary folding, Richardson/poly/exp extrapolation, ZNE driver
  trotter_error.mojo first-order Trotter error: rigorous commutator bound and leading-order estimate
```

Run the tests and examples from the repo root:

```bash
.venv/bin/mojo run -I . tests/test_algorithms.mojo     # prints "test_algorithms OK"
.venv/bin/mojo run -I . tests/test_algorithms_ext.mojo # permutation oracles, order finding, subspace projection
.venv/bin/mojo run -I . tests/test_mitigation.mojo     # folding + zero-noise extrapolation
.venv/bin/mojo run -I . tests/test_trotter_error.mojo  # Trotter bound and estimate against dense exact errors
.venv/bin/mojo run -I . examples/chemistry_and_physics/vqe_h2.mojo
.venv/bin/mojo run -I . examples/optimization/qaoa_maxcut.mojo
.venv/bin/mojo run -I . examples/algorithms/grover.mojo
.venv/bin/mojo run -I . examples/algorithms/qpe.mojo
.venv/bin/mojo run -I . examples/qml/gradient_bench.mojo  # adjoint vs parameter-shift timing
```

## Conventions

* Little-endian qubits: bit k of a basis-state index is qubit k. Bitstring keys
  are Qiskit-style (leftmost char = highest clbit); `bitstring_to_int(key)` converts.
* Rotations: `R_P(theta) = exp(-i theta P / 2)`; `P(lambda) = diag(1, e^{i lambda})`.
* Parameters are affine `Param`s (`coeff * theta[i] + offset`) declared by name
  on the circuit (`c.parameter("gamma[0]")`). Parameter vectors are ordered by
  declaration; `circuit.param_names_str()` prints them.
* Two builder flavours: `append_*(mut c, ...)` writes into an existing circuit
  (zero copies; `Param`s must belong to `c`); value-returning builders create a
  fresh, named circuit.
* Every random choice takes an explicit `seed` (initial points, SPSA, sampling,
  Lanczos start vector) -> bit-identical reruns.

## Circuit library (`library.mojo`)

| Builder | Qubit layout | Params | Origin of the idea |
|---|---|---|---|
| `ghz(n)` | 0..n-1 | none | textbook |
| `dicke_state(n, k)` | 0..n-1, no ancillas; \|D_k^n> = C(n,k)^(-1/2) sum over the strings x with k ones of \|x> | none | Bärtschi-Eidenbenz (arXiv:1904.07358): X on the last k qubits, then split-and-cyclic-shift unitaries. With r = min(k, n-k), for 0 < k < n: n-1 CRY and T = (n-r)(r-1) + (r-1)(r-2)/2 doubly controlled RY (4 RY + 4 CX each), 2(n-1) + 6T CX, O(n) depth. k = 0 is empty, k = n is one X layer. For 2k > n it prepares \|D_{n-k}^n> and flips every qubit. n <= 64; D_1^n is the W state |
| `append_dicke_state(mut c, qubits, k)` | n = len(qubits); qubits[j] = bit j; the qubits must start in \|0> | none | as `dicke_state`, on any subset of a register |
| `dicke_amplitudes(n, k)` | - | - | closed form as a dense vector of 2^n entries, n <= 20 (tests, references) |
| `qft(n, do_swaps=True, approximation_degree=0)` | register value little-endian on 0..n-1; `QFT|j> = 2^{-n/2} sum_k e^{2 pi i jk/2^n} |k>` | none | Qiskit `QFT` (incl. AQFT degree) |
| `iqft(n, ...)` | as `qft` | none | built with the Adjoint functor (`inverse()`), Q# style |
| `append_qft(mut c, qubits, do_swaps, approximation_degree)` | qubits[k] = bit k | none | |
| `append_mcz(mut c, qubits, ancillas)` / `append_mcx(mut c, controls, target, ancillas)` | needs `num_mcz_ancillas(k) = max(0, k-3)` clean ancillas | none | Toffoli V-chain (Barenco et al.) |
| `phase_oracle(n, marked)` | search 0..n-1, ancillas n..n+max(0,n-3)-1 | none | Grover phase oracle |
| `grover_diffusion(n)` | as `phase_oracle` | none | |
| `grover(n, marked, iterations=-1, measure=False)` | as `phase_oracle`; measure q -> clbit q | none | iterations default `grover_optimal_iterations(n, M)` = floor(pi / 4 theta) |
| `grover_bitstrings(keys, iterations=-1, measure=True)` | n = key length | none | agent-friendly entry ("find '1011'") |
| `grover_optimal_iterations(n, M)`, `grover_success_probability(n, M, k)` | - | - | sin^2((2k+1) theta) |
| `bernstein_vazirani(n, secret, measure=False)` | 0..n-1 (phase-oracle form, no ancilla) | none | |
| `deutsch_jozsa(n, balanced_mask=0, constant_value=0, measure=False)` | inputs 0..n-1, ancilla n in \|-> | none | f(x) = mask.x XOR c |
| `qpe(unitary, n_eval, state_prep=None, measure=False)` | eval 0..n_eval-1 (little-endian, value ~ phi 2^n_eval), system n_eval.. | those of `unitary` | built from `power(2^j)` + `controlled_by` (every unitary gate), then `iqft` |
| `qpe_phase(value, n_eval)` | - | - | value / 2^n_eval |
| `append_pauli_rotation(mut c, x, z, theta)` | Pauli string from symplectic masks | theta (one gate: RZ/RZZ/ladder+RZ) | basis change + CX ladder + RZ (TKET `PauliExpBox`, Qiskit `PauliEvolutionGate`) |
| `append_pauli_exponential(mut c, term, t)` | | `exp(-i t c P)` (angle `2 c t`) | |
| `pauli_exponential(term, num_qubits, time=1.0, param_name="")` | 0..num_qubits-1 | optional symbolic time | |
| `trotter(h, time, steps, order=1, num_qubits=-1, param_name="", scheme="suzuki")` | 0..n-1 | optional symbolic total time | Lie-Trotter (order 1), Strang (order 2), Suzuki (even orders); `scheme="mo8_q21"`: 21-step order-8 formula (Maležič and Ostmeyer, arXiv:2611.27896) |
| `hardware_efficient_ansatz(n, layers, entanglement="linear", rotations="ry,rz", prefix="theta")` | 0..n-1; entanglement `linear` / `circular` / `full` / `none` | `theta[k]`, k < n R (layers+1), layer-major, then qubit, then rotation | Kandala 2017, Qiskit `EfficientSU2` |
| `append_entangler(mut c, n, entanglement)` | | none | |
| `qaoa_ansatz(cost, p, num_qubits=-1)` | 0..n-1 | `gamma[0..p-1]`, `beta[0..p-1]` (that order) | Farhi et al., Qiskit `QAOAAnsatz`; any diagonal cost (ZZ -> one RZZ, Z -> RZ), mixer RX(2 beta) |
| `qaoa_maxcut_ansatz(graph, p)` | node k = qubit k | as above; edge (u,v,w) -> RZZ(w gamma) | |
| `append_single_excitation(mut c, theta, p, q)` | p < q, Jordan-Wigner | `exp(theta (a+_q a_p - h.c.))`: 2 rotations sharing theta | Qiskit Nature / PennyLane qchem |
| `append_double_excitation(mut c, theta, p, q, r, s)` | p < q < r < s | 8 rotations sharing theta (angles +-theta/4) | Yordanov et al. |
| `append_single_excitation_complex(mut c, theta, phi, p, q)` | p < q, Jordan-Wigner | `exp(tau a+_q a_p - conj(tau) h.c.)`, tau = theta e^{i phi}: RZ(-phi) on q, the real gate, RZ(phi) on q; exact, no global phase, no extra CNOT | Harada et al., arXiv:2612.03554 (Eq. 15) |
| `append_double_excitation_complex(mut c, theta, phi, p, q, r, s)` | p < q < r < s | same with `a+_s a+_r a_q a_p`, RZ sandwich on s; exact | Harada et al. (Eq. 17) |
| `uccsd_ansatz(num_qubits, num_electrons, include_singles=True, include_doubles=True)` | interleaved spin orbitals (even = up); HF = X on 0..N_e-1 | `s(i->a)`, `d(i,j->a,b)` (spin-conserving) | UCCSD (Peruzzo 2014), first-order Trotterised |
| `h2_ansatz()` | = `uccsd_ansatz(4, 2)` | `s(0->2)`, `s(1->3)`, `d(0,1->2,3)` | exact for H2: d = 0.11177 |
| `append_controlled_permutation(mut c, controls, targets, perm, ancillas=[])` | targets[j] = bit j of x; needs `num_mcz_ancillas(len(controls) + len(targets))` clean ancillas | none | \|x> -> \|perm[x]> when all controls are 1: cycles -> transpositions -> Gray-code chains of multi-controlled X (2r - 1 MCX for Hamming distance r); generic reversible-oracle builder |
| `modmul_permutation(a, N, num_bits)` | - | - | x -> a x mod N for x < N, identity above (QM-E801 if gcd(a, N) != 1) |
| `append_controlled_modmul(mut c, control, targets, a, N, ancillas)` | as above, one control | none | controlled modular multiplication (Shor) |
| `order_finding(a, N, n_eval, measure=False)` | eval 0..n_eval-1, work register (L = bits of N) prepared in \|1>, then num_mcz_ancillas(L+1) ancillas | none | Shor order finding: eval qubit j controls x a^(2^j) mod N (classically precomputed), then `iqft` |
| `continued_fraction_convergents(num, den)`, `order_from_phase(measured, num_bits, a, N, max_multiple=4)` | - | - | classical post-processing: convergents p/q with 2 <= q <= N and small multiples of q, the first r with a^r = 1 mod N reduced to the true order; 0 on failure (e.g. measured 0) |

## Integer adders (`arithmetic.mojo`)

b := a + b mod 2^n on little-endian registers; `a` is unchanged and every ancilla returns to |0>.

| Builder | Qubit layout | Cost (no carry out) | Origin |
|---|---|---|---|
| `cuccaro_adder(n, carry_out=False)` | a 0..n-1, b n..2n-1, carry in 2n, carry out 2n+1 | 1 ancilla, 2(n-1) Toffolis | Cuccaro et al. quant-ph/0410184, simple MAJ / UMA form |
| `append_cuccaro_adder(mut c, a, b, carry_in, carry_out=-1)` | any disjoint qubits | as above; 2n Toffolis with carry out | `carry_in` is added too; `carry_out` is XORed |
| `gidney_adder(n, measured=True, carry_out=False)` | a 0..n-1, b n..2n-1, ancillas 2n..3n-2, carry out 3n-1 | n-1 ancillas, 4(n-1) T, n-1 measurements | Gidney arXiv:1709.06648 |
| `append_gidney_adder(mut c, a, b, ancillas, clbit=-1, carry_out=-1)` | any disjoint qubits; `ancillas` and `carry_out` start in \|0> | `clbit >= 0`: as above, reusing that bit; `clbit = -1`: unitary, 8(n-1) T | |

Subtraction is `cuccaro_adder(n).inverse()`. The measured Gidney adder is dynamic, so it has no
`inverse()` or `controlled()`; use `measured=False` for those. `order_finding` does not use these
adders yet. Tests: every input up to n = 4 (Cuccaro) and n = 3 (Gidney) with exact amplitudes, and
300 random 32-bit sums through a separate bit simulator (`tests/test_arithmetic.mojo`). Example:
[integer_adders.mojo](../../examples/algorithms/integer_adders.mojo).

## Hamiltonians and exact references (`hamiltonians.mojo`)

| API | Meaning |
|---|---|
| `Graph(n)`, `add_edge(u, v, w=1)`, `Graph.ring(n)`, `Graph.path(n)`, `Graph.complete(n)`, `Graph.parse("0-1 1-2:0.5")` | weighted undirected graph; node k <-> qubit k |
| `graph.cut_value(assignment)`, `graph.max_cut() -> (value, assignment)` | brute force (<= 26 nodes) |
| `maxcut(graph, include_offset=True)` | `H = sum w/2 (Z_u Z_v - 1)`, so `<z|H|z> = -cut(z)`; minimise |
| `transverse_field_ising(n, j=1, h=1, periodic=False)` | `-J sum ZZ - h sum X` |
| `heisenberg_xxz(n, j=1, delta=1, periodic=False, field=0)` | `J sum (XX + YY + delta ZZ) + field sum Z` |
| `h2_sto3g(num_qubits=4, include_nuclear_repulsion=True)` | H2/STO-3G, R = 0.735 A, generated from the MO integrals `H2_*` (Qiskit Nature/PySCF values). 4 qubits: Jordan-Wigner, interleaved spin orbitals, 15 terms, HF = \|0011>. 2 qubits: parity mapping + two-qubit reduction (identical to the Qiskit VQE tutorial operator). FCI energy `H2_EXACT_ENERGY = -1.1373060357534` Ha, HF `-1.1169989967540` Ha |
| `PauliOperator(h, n)`: `.apply(src, mut dst)`, `.expectation(mut psi)` | H\|psi>: Z-strings pre-summed into one diagonal vector, off-diagonal terms on the fly, multi-threaded |
| `apply_hamiltonian(h, src, mut dst)` | one-shot H\|psi> |
| `ground_state(h, n, max_iter=160, tol=1e-12, seed=2024) -> GroundState(energy, state, iterations, residual)` | Lanczos with full re-orthogonalisation (n <= 20) |
| `ground_energy(h, n=-1)` | Lanczos energy |
| `lanczos(op, x0r, x0i, max_steps, breakdown, conv_tol=0, check_every=4) -> LanczosRun` (`linalg.mojo`) | the one Lanczos recurrence (full re-orthogonalisation, complex vectors as two `List[Float64]`) behind `ground_state`, `subspace_ground_energy` and `subspace_ground_state`; `op` is any struct with the `HermitianOperator` trait (`apply_vec(xr, xi, mut yr, mut yi)`); `LanczosRun.lowest()` is the smallest Ritz value, `.ritz_vector(mut xr, mut xi)` its vector |
| `dense_matrix(h, n)` (n <= 12), `exact_spectrum(h, n)` (n <= 7) | dense Hermitian matrix; all eigenvalues by Jacobi (complex H via real embedding) |
| `exact_evolve(h, psi, t)` | `exp(-iHt)|psi>` by scaled Taylor series (Trotter reference) |
| `projected_hamiltonian(h, basis_states, n)` | dense (re, im) m x m matrix `<b_i|H|b_j>` on sampled basis states (m <= 4096, QM-E807; duplicates / out-of-range QM-E802); each Pauli string maps a basis state to one basis state, so the cost is O(m terms log m), no 2^n work |
| `subspace_ground_energy(h, basis_states, n, max_iter=300, tol=1e-13)` | lowest eigenvalue of H on span{\|b>} (variational): dense `jacobi_eigh` for m <= 192 (complex H via the 2m x 2m real embedding), sparse Lanczos with full re-orthogonalisation above; the engine of sample-based quantum diagonalisation (SQD / SKQD) |

## Error mitigation (`mitigation.mojo`)

Zero-noise extrapolation (Temme et al. 2017; Giurgica-Tiron et al. 2020; Mitiq):
run the circuit at amplified noise, extrapolate the expectation value to zero noise.

| API | Meaning | Origin |
|---|---|---|
| `fold_gates_global(c, scale)` | U (U^dag U)^k plus L^dag L for the last round(frac d / 2) gates; scale * d gates (+-1), same unitary and global phase | Mitiq `fold_global` |
| `fold_gates_from_left(c, scale)`, `fold_gates_at_random(c, scale, seed)`, `fold_gates(c, scale, "global"\|"left"\|"random", seed)` | local folding G -> G (G^dag G)^m with round(d (scale - 1)/2) single folds spread over the gates (extra folds on the leftmost / seeded random gates) | Mitiq `fold_gates_from_left` / `fold_gates_at_random` |
| `folded_scale(original, folded)` | achieved scale (unitary gate ratio) | |
| `richardson_extrapolate(scales, values)` | Lagrange polynomial through all points at scale 0 (exact on degree len-1 polynomials) | Mitiq `RichardsonFactory` |
| `linear_extrapolate`, `poly_extrapolate(scales, values, order)` | least squares (Vandermonde QR) at scale 0 | `LinearFactory`, `PolyFactory` |
| `exp_extrapolate(scales, values, asymptote=0)` | y = a + b e^{-c s}, log-linear fit with known asymptote | `ExpFactory` |
| `extrapolate(scales, values, "richardson"\|"linear"\|"poly2"\|"poly3"\|"exp")` | dispatch by name | |
| `sampled_expectation(c, h, shots, seed)` | (<h>, standard error) from shots: one basis-rotated measure-all setting per qubit-wise commuting group; noise channels in `c` are honoured (trajectories) | |
| `noisy_expectation(c, h, noise, shots, seed)` | same, with `apply_noise_model(c + rotations + measurements, noise)`, so basis changes and readout are noisy too | |
| `zne_expectation(c, h, noise, scales, shots, seed, method="richardson", folding="global", asymptote=0)` | fold -> noisy_expectation -> extrapolate over the achieved scales; returns `ZNEResult(scales, achieved_scales, values, stds, estimate, method, folding, shots)` with `raw()` | Braket + Mitiq notebook |

Folding rejects (QM-E801) scale < 1, noise channels (fold first, then add noise),
resets, classical control and mid-circuit measurements; terminal measurements are
removed and re-appended. The exact Estimator primitive (`run_estimator` with
`precision <= 0`) and `expectation` refuse a circuit with noise channels (QM-E416),
so noisy estimates sample instead.

`sampled_expectation`, `noisy_expectation`, `trex_expectation` and the shot path of
`run_estimator` are one estimator, `qumo/sim/qwc.mojo` (`qwc_setting`, `qwc_group_stats`,
`qwc_estimate`): the terms of a qubit-wise-commuting group are read from the same shots, and
the standard error is that of their per-shot weighted sum, covariance included.
For unequal shots over the same settings, with every term read from every setting that measures it, see `allocate_shots` and `qwc_estimate_pooled`
([Simulation](simulation.md#12-shot-allocation-over-measurement-settings)); the functions above do not use them.

Measured (tests/examples): GHZ-6 <Z^6> with gate errors e1 = 1e-3, e2 = 1e-2
(DEPOLARIZE1(1.5e-3), DEPOLARIZE2(1.25e-2)), scales [1, 3, 5], 20k shots:
raw 0.9327 -> ZNE (global, Richardson) 0.9952 (ideal 1). Folded circuits equal the
original state vector to 2e-15.

## Gradients (`gradients.mojo`)

```mojo
var eng = ExpectationEngine(ansatz, H)          # owns psi, lam, prepared H, scratch circuit
var e = eng.value(x)
var g = List[Float64]()
var e2 = eng.value_and_gradient(x, g, Grad.ADJOINT)   # or Grad.PARAM_SHIFT / Grad.FINITE_DIFF
var g2 = gradient(ansatz, H, x, Grad.PARAM_SHIFT)     # one-shot helper
var es = batch_expectation(ansatz, H, param_sets)      # parallel over sets for <= 12 qubits
var gs = batch_gradient(ansatz, H, param_sets, Grad.ADJOINT)
```

| Method | How | Cost per gradient | Origin |
|---|---|---|---|
| `Grad.ADJOINT` | forward psi, lam = H psi, reverse sweep applying U_k^dag to both and accumulating `2 Im<lam|G_k|psi>` with fused reductions | ~3-5 simulations, 2 state vectors, independent of #params | Jones & Gacon 2020; PennyLane-Lightning |
| `Grad.PARAM_SHIFT` | per gate occurrence: two-term rule (shift pi/2) for RX/RY/RZ/RXX/RYY/RZZ/P/CP and each U angle; four-term rule (pi/2, 3pi/2; c+- = (sqrt2 +- 1)/(4 sqrt2)) for CRX/CRY/CRZ; chain rule via `Param.coeff`, shared params summed | 2 (or 4) circuit runs per parametric gate (`shift_evaluations(c)`) | Mitarai 2018, Schuld 2019, PennyLane |
| `Grad.FINITE_DIFF` | central differences, step 1e-6 | 2 runs per parameter | universal fallback |

Generators used by the adjoint method (`U = exp(-i phi G)`): RX/RY/RZ -> X/2, Y/2, Z/2;
RXX/RYY/RZZ -> PP/2; P -> -\|1><1\|; CP -> -\|11><11\|; CRX/CRY/CRZ -> \|1><1\|_c (x) P/2;
U(theta, phi, lam) is peeled as RZ(phi) RY(theta) RZ(lam) (its global phase cancels).

Measured (tests): the three methods agree to 2e-10 on random 4-qubit circuits
containing every parametric gate kind with affine and shared parameters.
Benchmark (`examples/qml/gradient_bench.mojo`, 16 qubits, 96 params, 126 gates,
TFIM): one evaluation 2.3 ms, adjoint gradient 11 ms (4.8 evaluations),
parameter-shift 470 ms (193 executions), adjoint 42x faster, max difference 3e-14.

## Optimisers (`optimizers.mojo`)

```mojo
trait Objective:
    def num_params(self) -> Int
    def value(mut self, x: List[Float64]) raises -> Float64
    def value_and_gradient(mut self, x: List[Float64], mut grad: List[Float64]) raises -> Float64

trait Optimizer(Copyable):
    def name(self) -> String
    def minimize[O: Objective](self, mut obj: O, x0: List[Float64]) raises -> OptimizeResult

minimize[O: Objective](mut obj, x0, method="bfgs", maxiter=200, tol=1e-7, lr=0.05, seed=1234) -> OptimizeResult
OptimizeResult: x, fun, nfev, ngrad, nit, history, converged, message, method
```

Mojo closures are statically typed, so objectives are structs implementing
`Objective` (e.g. `VQEObjective`, `Rosenbrock`); optimisers are generic over them
(monomorphised, no dynamic dispatch).

| Optimiser | Notes | Origin |
|---|---|---|
| `BFGS(maxiter=200, gtol=1e-7, c1=1e-4, max_step=1.0)` | dense inverse-Hessian update, Armijo backtracking, curvature reset | SciPy `BFGS` |
| `Adam(lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8, maxiter=500, gtol=1e-6)` | returns best iterate | Kingma & Ba; PennyLane/Qiskit |
| `GradientDescent(lr=0.1, momentum=0.0, maxiter=500, gtol=1e-6)` | heavy-ball momentum | |
| `SPSA(maxiter=300, a=-1 (calibrate), c=0.1, alpha=0.602, gamma=0.101, stability=0, target_step=0.2, seed=1234)` | 2 evaluations/iteration, seeded Rademacher perturbations | Spall; Qiskit calibration |
| `NelderMead(maxiter=2000, initial_step=0.25, xatol=1e-8, fatol=1e-10, adaptive=True)` | adaptive coefficients | Gao & Han 2012, SciPy |

## Variational drivers (`variational.mojo`)

| API | Returns |
|---|---|
| `vqe(ansatz, h, method="bfgs", x0=[], maxiter=200, tol=1e-8, grad_method=Grad.ADJOINT, seed=7, alpha=1.0)` | `VQEResult(energy, params, param_names, history, nit, nfev, ngrad, circuit_evals, wall_time_s, converged, message, optimizer, grad_method)` |
| `vqe_with[Opt: Optimizer](ansatz, h, optimizer, x0=[], grad_method)` | same, with an optimiser instance (`vqe_with(a, H, SPSA(maxiter=300, seed=11))`) |
| `VQEObjective(ansatz, h, grad_method)` | `Objective` adapter owning an `ExpectationEngine` (buffers reused across the run) |
| `qaoa_maxcut(graph, p=1, method="bfgs", restarts=4, shots=1024, seed=7, maxiter=200, grad_method, alpha=1.0)` | `QAOAResult(p, energy, expected_cut, max_cut, approx_ratio, gammas, betas, best_bitstring, best_cut, sampled_ratio, prob_optimal, most_frequent, shots, history, nfev, circuit_evals, wall_time_s, optimizer)` |
| `QAOADiagObjective(num_qubits, p, maxcut_cut_table(graph))` | `Objective` of QAOA MaxCut with the cost as one diagonal: the energy and adjoint gradient of `VQEObjective(qaoa_maxcut_ansatz(graph, p), maxcut(graph))` to rounding, at O(p n 2^n) per evaluation whatever the number of edges. `qaoa_maxcut` trains on it with the default `grad_method` up to 20 nodes; another `grad_method` goes through the circuit |
| `parameter_sweep(circuit, h, index, values, base)`, `landscape_2d(circuit, h, i, j, values_i, values_j, base)`, `linspace(a, b, n)` | energies through `batch_expectation` |
| `default_initial_point(num_params, seed=7, scale=0.1)` | seeded small random angles (default `x0`) |

### CVaR objective (`alpha`)

`vqe(..., alpha=a)` and `qaoa_maxcut(..., alpha=a)` minimise the conditional value
at risk of the energy distribution (Barkoutsos et al., Quantum 4, 256, 2020; the
`aggregation` option of Qiskit's `VQE`): the mean of the lowest `a` fraction of
probability mass. `a` lies in (0, 1]. The default `a = 1.0` is the plain expectation
value and takes the unchanged code path, so existing results are bit-identical.

* `CVaRObjective(ansatz, h, alpha)` is the exact (infinite-shot) form. It needs a
  diagonal `h` (Z / ZZ terms, as in QAOA, QUBO and Ising problems) and at most 24
  qubits: the 2^n basis energies are tabulated and sorted once, each evaluation is
  one state-vector run plus a linear scan.
* `cvar_of_energies(energies, alpha)` is the sampled form: the mean of the lowest
  `ceil(alpha * N)` shot energies (Qiskit's convention). It rounds the cut up to whole
  shots, so for small N it differs from the exact form, which splits the last state's
  probability: energies [-1, 0, 2, 3] with equal weight and `alpha = 0.3` give -0.5
  sampled and -0.833 exact. The two agree as N grows.
* A smaller `alpha` never gives a larger value; `alpha -> 0` tends to the lowest
  energy in the support. CVaR is piecewise smooth, so gradients are central finite
  differences and `grad_method` is ignored; prefer `"nelder-mead"` or `"spsa"`.
* With `alpha < 1`, `QAOAResult.energy` is the CVaR value, `expected_cut` stays the
  exact mean cut, and `circuit_evals` counts every finite-difference evaluation.
* `alpha` outside (0, 1], or `alpha < 1` with a non-diagonal `h`, raises `QM-E804`.
* CVaR is no guarantee of a better answer. When `alpha` is at most the probability
  the starting state already puts on optimal strings, the objective is flat at its
  minimum and the optimiser has nothing to follow. On the 5-node ring at p = 1 the
  uniform state holds 10 optimal strings of 32, so `alpha = 0.2` ends with
  P(optimal) = 0.23 against 0.88 for the plain mean (`tests/test_algorithms.mojo`).

Runnable example with its checks: `examples/optimization/qaoa_cvar.mojo` (14 checks: the sampled and
exact forms against hand-computed and reference values, the monotonicity in alpha, and the ring limit).
Run: `.venv/bin/mojo run -I . examples/optimization/qaoa_cvar.mojo`.

Measured (tests/examples):

* H2 4-qubit UCCSD, BFGS + adjoint: |E - FCI| = 2e-14 in 11 iterations / 22 circuit
  executions / 0.4 ms. Adam + parameter-shift 2e-14, Nelder-Mead 1e-9, SPSA 3e-6
  (all within chemical accuracy 1.6e-3). 2-qubit parity H2 + hardware-efficient
  ansatz: 9e-16.
* QAOA MaxCut on rings: approximation ratio 0.75 / 0.833 / 0.875 for p = 1 / 2 / 3
  (matches the (2p+1)/(2p+2) law); optimal cut always found by sampling.
* Grover n = 3..8: success probability equals sin^2((2k+1) theta) to 1e-14.
* QPE: dyadic phases exact (P = 1), phase 1/3 converges at 2^-n_eval.
* Trotter (TFIM, n = 4, t = 1): infidelity scales as steps^-2 (order 1) and
  steps^-4 (order 2); 32 Strang steps -> 1.4e-7.
* Permutation oracles: random permutations on 3-5 targets with 0-2 controls map every
  basis state exactly (amplitude 1 at 1e-12) and act as the identity with a control
  off. Order finding: `order_finding(2, 15, 8)` reproduces the peaks {0, 64, 128, 192}
  at 0.25 (1e-12); `order_finding(2, 21, 8)` (16 qubits, 5904 gates) returns r = 6
  for 83% of the probability mass.
* Subspace projection: the full basis reproduces `ground_energy` to 4e-15 (10- and
  12-qubit Heisenberg, complex random Hamiltonians on 6 and 8 qubits); SKQD on a
  12-qubit Heisenberg chain with fields reaches 0.55% at Krylov dimension 8
  (examples/chemistry_and_physics/skqd_heisenberg.mojo).

## Multi-controlled gates (`qumo.ir.mc`)

`append_mcx`, `append_mcp`, `append_mcrz` and `controlled_by(circuit, controls)` work
for any number of controls and any unitary gate, and the OpenQASM parser uses them
for `ctrl(k) @` / `negctrl(k) @`. They expand to ordinary gates at build time, since
`Instruction` holds three qubits. `mode`: `auto` keeps the cheapest the ancillas
allow; idle qubits of a QASM register are borrowed as dirty ancillas. CX counts after
{u, cx} against Qiskit 2.5.2 (`bench/crosscheck/tier1.py mcx`; unitaries equal to
`MCXGate` for k <= 10, and states equal up to k = 20):

| controls | QUMO no ancilla | Qiskit v24 | Qiskit hp24 | QUMO 1 clean | Qiskit kg24 | QUMO k-2 dirty | Qiskit i15 |
|---|---|---|---|---|---|---|---|
| 3 | 14 | 14 | 20 | 12 | 12 | 18 | 14 |
| 5 | 62 | 84 | 88 | 24 | 24 | 34 | 34 |
| 6 | 118 | 140 | 124 | 30 | 30 | 42 | 42 |
| 7 | 198 | 220 | 180 | 36 | 36 | 50 | 50 |
| 8 | 302 | 324 | 252 | 42 | 42 | 58 | 58 |
| 10 | 558 | 580 | 452 | 54 | 54 | 74 | 74 |
| 20 | 2798 | 2820 | 2316 | 114 | 114 | 154 | 154 |

Without ancillas it ties v24 at 3 controls and beats it above (a Gray-code phase
polynomial up to 5 controls), and Qiskit's hp24 wins from 7 controls on; hp24 and the `sp22` of
Qiskit 2.6 are not ported. At 3 controls Qiskit's i15 falls back to its 14-CX gate,
as `auto` does here through the no-ancilla path. The 1-clean construction follows Khattar and Gidney's conditionally clean
ancillas; it needs an ancilla in |0>, so `mode="clean"` without `clean=True` is QM-E206.
Multi-gate `sub` circuits are controlled gate by gate.

`controlled_by` builds a controlled `u` two ways, with two controlled X (A X B X C) and with
three controlled rotations, and keeps the one with fewer two-qubit gates. With one control no
gate costs more than with `Circuit.controlled`, before or after `transpile` at level 3
(measured for all 34 gates on {u, cx} and on {rz, ry, rzz}), and `qpe` uses it. Two-qubit
gates after level 3 on {u, cx}, one added control:

| gate | before 2027-01-01 | now |
|---|---|---|
| `crz` | 8 | 4 |
| `cp` | 8 | 6 |
| `crx`, `cry` in `qpe` | refused (QM-E202) | 4 |
| `iswap` in `qpe` | refused (QM-E202) | 8 |

`conjugate(compute, action)` builds V U V^dag (Q# `within ... apply`), and
`controlled_conjugate(compute, action, controls)` controls the action alone, since V and
V^dag cancel when the controls are off. For a controlled +5 on 4 bits (QFT, phases, inverse
QFT) that is 20 two-qubit gates, against 92 plus 4 three-qubit gates when every gate is controlled.

## Time evolution: Suzuki and multi-product formulas

`trotter(..., order)` takes order 1 and any even order: Suzuki's recursion gives
5^(k-1) Strang steps per step at order 2k. Doubling the steps divides the state error
by 2^order at orders 2, 4 and 6 (tested). `qumo.algorithms.mpf`:
`mpf_coefficients(steps, order, symmetric, method)` solves the linear system of
`qiskit-addon-mpf` (its documented 0.0416667, -1.0666667, 2.025 for k = 1, 2, 3) or,
with `method="approx"`, bounds the L1 norm of the coefficients, which amplifies shot
noise (-1, 1.9648...). `mpf_expectation` post-processes Trotter expectations: on a
4-qubit Ising chain steps 2, 3, 4 give error 4.5e-6, against 2.2e-2 for 4 steps alone.

`trotter(..., order=8, scheme="mo8_q21")` replaces Suzuki's 125 Strang steps per step by the
21 of Maležič and Ostmeyer ([arXiv:2611.27896](https://arxiv.org/abs/2611.27896), Table 3;
`mo8_q21_weights()`, w_j = 2 c_j). It is order 8: from 2 to 4 steps the state error on a
4-qubit Ising chain falls by 245 (tested), and at 126 against 125 Strang steps it is 2.7e5 times
smaller than Suzuki's order 8 there. On the paper's XZ chain (L = 6, local ordering, t = 10,
`examples/chemistry_and_physics/trotter_order8_cost.mojo`) it needs the fewest rotations for a
state error of 1e-4, 1e-6 and 1e-8 (at 1e-6: 13020, against 22475 for Suzuki order 6 and 62000
for order 8) and more than Suzuki order 4 at 1e-1 and 1e-2 (2604 against 1860, 3906 against 3100).
These are noiseless results; the paper finds Strang the best choice at a two-qubit error rate of
1e-3. The default stays `scheme="suzuki"`. Rotation counts are those `trotter` emits; the half
steps where two Strang steps meet are not merged.

## Trotter error: a bound and an estimate (`trotter_error.mojo`)

`trotter_error(h, time, steps, order=1, num_qubits=-1, norm="auto") -> TrotterError` gives two
numbers for the circuit `trotter(h, time, steps, order=1)`, in its term order (terms[0] applied
first; reordering the terms changes both). With tau = time / steps and
C_p = -(i/2) sum_{q<p} [H_p, H_q] (`trotter_commutators(h)`, real Pauli sums built with
`pauli_half_commutator` of `qumo.ir.pauli`):

| field | value | what it is |
|---|---|---|
| `bound` | steps * alpha_1 * tau^2, alpha_1 = sum_p \|\|C_p\|\| | **rigorous** upper bound on \|\|e^{-iHt} - S(tau)^steps\|\| (spectral norm), for every time and step count |
| `estimate` | steps * \|\|C_1 + ... + C_m\|\| * tau^2 | **estimate, not a bound**: the leading term of the error, exact as tau -> 0 |

The bound is the first-order commutator bound of Childs, Su, Tran, Wiebe and Zhu (PRX 11, 011020,
2021), eq. 6 of Dion and D'Anjou ([arXiv:2611.33438](https://arxiv.org/abs/2611.33438)); the
estimate is that paper's phase-operator term ||Phi_2|| tau^2 (eq. 16, 19-20). estimate <= bound
always, with equality for two terms. `norm`: `"l1"` (sum of |coefficients|, an upper bound at
any size), `"exact"` (dense eigenvalues, n <= 7; the bound adds 1e-12 times the L1 norm for the
eigensolver's rounding), `"auto"` (exact up to 7 qubits). No Lanczos norm is used: a Ritz value
is a lower bound on the norm.

How far the estimate can be from the true error (deep review of the paper, 2026-11-27, numpy
`expm`, independent of QUMO): over one step, the true error exceeded the estimate in 32% of 300
random Pauli Hamiltonians at tau ||H|| = 0.003 (by under 0.1%, since it is exact to leading order), 3% at
tau ||H|| = 1 (up to 1.29x) and 1.1% at tau ||H|| = 2 (up to 1.57x), with a 4.1x outlier in another
sample. Over many steps the true error usually falls below the estimate (0.88x at 6152 steps in
the example); the paper's argument that it becomes a per-step bound for many steps is a
heuristic, and needed 10 to 30 steps in the worst cases. `tests/test_trotter_error.mojo` checks
the bound against dense exact errors on 48 seeded random Hamiltonians (2 to 4 qubits, 3 to 16
random Pauli strings, 1, 2 and 5 steps, t ||H||_1 from 0.1 to 6): never exceeded, max ratio
0.99998; the estimate was exceeded by up to 1.047x there.

Example (`examples/chemistry_and_physics/trotter_error_bound.mojo`): an open 6-qubit XXZ chain
with a field (21 terms) has alpha_1 / ||Phi_2|| = 2.94. For an error of 1e-3 at t = 1 the bound
asks for 20595 steps, the estimate for 7006, and the true minimum is 6152. For the 3-term guide
Hamiltonian (`hamiltonian_simulation_guide.mojo`) the guide's 0.54 / 2 = 0.27 is already
alpha_1 and equals ||Phi_2||.

Not implemented: order 2 and higher (`order != 1` raises QM-E808). The paper's second-order
bound (eq. 7) is exceeded by the true error in tests when read with the ordering of its eq. 4 (up
to 2.0x), and its eq. 18 (second-order Phi_3 = 1/4 of the first-order one) could not be
reproduced, so neither is shipped.

## Lattice models

`Graph.square_lattice(rows, cols, periodic)`, `Graph.triangular_lattice(rows, cols)`
and `fermi_hubbard(graph, t, u, mu)` by Jordan-Wigner, up spins on qubits 0..L-1 and
down spins after. The 2-site half-filled energy is (U - sqrt(U^2 + 16 t^2)) / 2 in the
right sector, tested at four values of U.

## Dynamical Lie algebras

`lie_closure(generators, max_dim)` in `qumo.algorithms.qgeometry` closes a set of Pauli
strings under commutators (strings up to 64 qubits; distinct strings are never merged), the Qibo 0.3.6 API for Pauli generators. The open
transverse-field chain has dimension n (2n - 1) for n = 2..8. Generators are Pauli
strings only, not sums.

## IQP (`qumo.algorithms.iqp`)

`IqpModel` holds generators and shared weights, `append_iqp` the gates, and
`iqp_expval(model, weights, ops, samples, seed, gradient)` the Monte Carlo estimator
<Z_a> = E_z cos(sum_g 2 theta_g (a.g mod 2) (-1)^(z.g)), with no state vector.
PennyLane's 2-qubit demo gives its exact 0.17317819, a random 12-qubit model agrees
with the state vector within the reported errors, the gradient with a finite
difference, and a 2000-qubit model runs. Not compared with PennyLane's own sampler:
RNGs differ and PennyLane is not in `bench/.venv`.

## Sample-based quantum diagonalisation (`sqd.mojo`)

`subspace_ground_state(h, basis_states, num_qubits)` is the diagonalisation behind it:
restarted Lanczos on H projected on the listed basis states, for 1 to 48 qubits and up
to 2^21 states (QM-E807 above; QM-E802 for a state listed twice or outside
[0, 2^n)). Basis states are compared as whole integers, so the whole 48-qubit range
is usable (until 2026-11-25 a state with a bit at position 43 or higher
gave energy 0.0 or a false "listed twice").

`partition_subsample` (disjoint batches), `recover_configurations` (Robledo-Moreno
et al.'s modified ReLU), `sqd_iteration(..., policy)`. `policy="standard"` keeps the
best batch. `policy="trim"` is Trim SQD from qiskit-addon-sqd 0.14: batches only
screen, the heaviest strings of each go into one merged subspace, whose energy is
the result, at `num_batches + 1` diagonalisations; `trim_ratio`,
`max_strings_per_trim`, `carryover_*` have the addon's meaning. A 4-site Hubbard chain
reaches the exact sector energy. Not compared with the addon itself. Whether
screening helps depends on the system, as the addon says, so compare against
`num_batches=1`.

## T-REX (`mitigation.mojo`)

`trex_expectation(run, circuit, h, shots, seed, num_twirls)` takes a closure for the
device. A random X before each measurement with a classical flip turns any readout
channel, asymmetric too, into a rescaling of each Pauli, and calibrating on |0...0>
measures it. With p01 = 0.02 and p10 = 0.12 a value of 0.7925 reads 0.63 raw and
0.785 +- 0.006 mitigated. The standard error is that of the shared shot estimator
(`qumo/sim/qwc.mojo`), with each term weighted by 1 / its calibration factor, plus the
error of the calibration factors, which every term shares (delta method on the calibration
shots). Terminal measurements of the circuit are replaced by the setting's own, as in
`sampled_expectation`. Asymmetric readout cannot come from
`apply_noise_model`, which symmetrises it, so the tests use a classical channel. Not
compared with `qiskit_mitigation.TREX`, which needs `Executor`.

## Error codes (QM-E8xx)

Every error starts with a stable code and ends with a `Hint:` where a fix is known.

| Code | Raised by | Meaning |
|---|---|---|
| QM-E801 | `hardware_efficient_ansatz`, `append_entangler`, excitations, `modmul_permutation`, mitigation, `trotter_error` (unknown norm) | invalid option (unknown entanglement / rotation, wrong orbital ordering, gcd(a, N) != 1, folding scale < 1 or an unfoldable circuit, unknown folding / extrapolation method, data an exponential fit cannot take) |
| QM-E802 | builders, `h2_sto3g`, model Hamiltonians, permutation oracles, subspace projection, extrapolation | invalid size or index (n out of range, marked item outside search space, duplicate marked item, missing ancillas, perm not a permutation of 2^k entries, duplicate / out-of-range basis states, mismatched or too few extrapolation points) |
| QM-E803 | `PauliOperator`, `ExpectationEngine`, `append_pauli_rotation` | Hamiltonian / Pauli string acts on more qubits than the circuit/state |
| QM-E804 | `ExpectationEngine`, optimisers, sweeps | parameter vector length or parameter index mismatch |
| QM-E805 | `check_differentiable`, adjoint | circuit not differentiable (classical control, reset, noise, mid-circuit measurement) |
| QM-E806 | `minimize`, `grad_method_from_name` | unknown optimiser or gradient method |
| QM-E807 | `ground_state`, `dense_matrix`, `exact_spectrum`, `trotter_error(norm="exact")`, `Graph.max_cut`, `projected_hamiltonian`, `subspace_ground_energy` | problem too large for an exact / brute-force routine (subspaces: > 4096 basis states) |
| QM-E808 | `trotter`, `trotter_error` | steps < 1, order not 1 or even, unknown `scheme`, or `scheme="mo8_q21"` with order other than 8; `trotter_error` takes order 1 only |
| QM-E809 | `Graph` | self-loop, negative node, unparsable edge text |
| QM-E810 | `qpe` | n_eval outside 1..16, empty unitary, state_prep too wide |

## Where the ideas come from

* **CUDA-Q / Q#**: algorithms as functions returning IR; QPE built only from the
  generic `power()` and `controlled()` functors; `iqft` = Adjoint of `qft`.
* **PennyLane**: interchangeable `diff_method` (adjoint, parameter-shift incl. the
  four-term rule for controlled rotations, finite differences), templates with
  documented wires and parameters, UCC excitation gates.
* **Qiskit**: `EfficientSU2`, `QAOAAnsatz`, `QFT` (approximation degree), the H2
  tutorial Hamiltonian, SPSA calibration, `VQEResult`-style reporting, and
  PUB-style batched parameter sets (`batch_expectation`).
* **TKET**: Pauli-gadget synthesis (basis change + CX ladder + one rotation),
  single-RZZ special case for weight-2 strings.
* **Qualtran**: builders state their resource shape (qubits, ancillas, gate
  counts, executions per gradient via `shift_evaluations`).
* **Cirq / Braket / Qibo**: graph-based QAOA helpers and brute-force reference
  solutions next to the quantum result (approximation ratio, P(optimal)).
* **Mitiq / Braket**: unitary folding and extrapolation factories (ZNE).
* **Qiskit / CUDA-Q SKQD and SQD**: sampled bitstrings projected classically
  (`projected_hamiltonian`, `subspace_ground_energy`).
* **Shor implementations (Qiskit, Q#, Cirq, CUDA-Q)**: the generic
  controlled-permutation oracle replaces hand-made SWAP networks for N > 15.
* **Bärtschi and Eidenbenz, arXiv:1904.07358**: `dicke_state`, the deterministic Dicke-state
  circuit without ancillas. The newer construction of arXiv:2611.27640 (O(n) gates, O(log n)
  depth, no ancillas) is not implemented: it is a theory paper with no gate constants, its
  ancilla-free weight-phase circuit is not explicit: for n <= 31, and for the 31-qubit blocks it
  uses when n >= 32, the paper relies on generic exact synthesis, so no explicit circuit is given;
  and it is an unreviewed v1.
* **Maležič and Ostmeyer, arXiv:2611.27896**: the 21-step order-8 composition of Table 3
  (`trotter(..., 8, scheme="mo8_q21")`). Their 30-step generic scheme (Table 4) is not a product
  of Strang steps and is not implemented.

## Limitations

* Gradients are exact-expectation (state-vector) gradients; shot-noise-aware
  parameter-shift on samplers belongs to `qumo.exec` primitives.
* `sqd_iteration` and `recover_configurations` need bitstrings of 2 num_orbitals
  qubits, alpha low; the Hamiltonian comes from the caller.
* `qpe` repeats U 2^j times (no fast-forwarding of U^k); keep n_eval <= ~12.
* `uccsd_ansatz` is first-order Trotterised UCCSD with spin-conserving
  excitations under Jordan-Wigner, interleaved spin orbitals only; no
  integral/driver interface beyond the built-in H2 integrals. Its amplitudes
  are real; complex amplitudes are available gate by gate through
  `append_*_excitation_complex` (exact for one excitation; a product of them
  is still a disentangled, ordered UCC product).
* `ground_state` stores the full Krylov basis (n <= 20); `exact_spectrum` n <= 7.
* `append_pauli_rotation` with a symbolic angle drops identity terms (global phase).
* Permutation oracles cost O(transpositions x Hamming distance) multi-controlled X
  gates; they are exact but not optimised modular arithmetic (not built on the adders of
  `arithmetic.mojo`, no windowing): keep the work register <= ~6 bits for simulation.
* ZNE uses Pauli-channel noise models (trajectories); readout error is not folded
  (mitigate it separately with `ReadoutCalibration` / `mitigate_counts`).
* `dicke_state` keeps the CNOT that Bärtschi and Eidenbenz cancel in each doubly controlled
  rotation (6 CX per such gate instead of 5) and emits all-to-all gates; their
  linear-nearest-neighbour layout is left to the transpiler.

## Framework examples

The Qiskit, Braket, Q#, TKET, CUDA-Q, Cirq, Qibo and Classiq examples reproduce signature examples
of those SDKs with this module (QAOA, CHSH, Shor N = 15/21, SKQD, Simon, DJ/BV,
noise simulation, ZNE, Grover, QPE/IQPE, hidden shift, resource estimation). They live in
`examples/` by category (`algorithms/`, `foundations/`, `optimization/`, ...), and each header names
its origin and links the original. `examples/origins/<framework>/README.md` lists the original,
the URL and the checked reference numbers; `examples/CATALOG.md` indexes everything.
