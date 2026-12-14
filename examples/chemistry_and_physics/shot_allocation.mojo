"""Shot allocation over qubit-wise commuting settings, with a certificate of optimality.

Reproduces: Lu, Liu, Zhu - Joint Optimization of Shallow Clifford Measurements for Molecular Energy Estimation (Theorem 1, Eqs. 3-5, End Matter B Eq. B2; depth-0 product settings only)
Source: https://arxiv.org/abs/2612.17178
Framework: QUMO - https://github.com/ANFAIA/QUMO

The bound sigma = sum_P |c_P| / sqrt(N_P) of Theorem 1 holds for any state, where N_P is the
number of shots whose setting hits term P. Eq. B2 moves shot fractions between settings until the
score s_max is 1 (Theorem 2), and Eq. 5 brackets the best value any allocation over the same
settings can reach. Each term is read from every setting that measures it, not only from the
setting of its own group.

Here H2 / STO-3G on 4 qubits (`h2_sto3g(4)`, 15 terms, 5 QWC settings from `group_qwc`) on the
UCCSD state with the double-excitation angle 0.11177 (state-vector energy equal to FCI to 1e-11).
Its settings share no term, so the optimum has the closed form q_g proportional to L_g^(2/3). A
2-qubit operator with a term measured by two settings shows the pooled read-out against a
brute-force grid.

The comparison is with QUMO's own equal split (`qwc_estimate`, 2000 shots per setting), at 10000
shots in total. It is not a comparison with ShadowGrouping or with another SDK. The paper's large
savings come from entangling measurement circuits that QUMO does not implement. The integer
rounding is QUMO's rule, not the paper's. The bound is state-independent; the measured spread on
this state is printed, not claimed.

Checks:
- the state-vector energy of the bound ansatz equals the FCI energy;
- the fractions equal the closed form L_g^(2/3) / sum L^(2/3) and s_max = 1 (Theorem 2);
- lower (Eq. 5) <= the bound of the rounded plan, and that bound is below the equal split's;
- the pooled estimate is within 4 standard errors of the state-vector energy, the spread over 200
  seeds is under the bound and matches the reported standard error;
- on the overlapping operator the plan is no worse than a simplex grid and inside the Eq. 5 bracket.

Run: .venv/bin/mojo run -I . examples/chemistry_and_physics/shot_allocation.mojo

example-meta: {"framework": "qumo", "tier": "fast", "timeout": 180, "requires": [], "args": []}
"""

from std.math import sqrt
from qumo.ir.circuit import Circuit
from qumo.ir.pauli import PauliSum, parse_pauli_sum
from qumo.sim.runner import sample, expectation, SampleResult
from qumo.sim.qwc import qwc_estimate, allocate_shots, qwc_estimate_pooled, pooled_bound, term_shots
from qumo.algorithms.hamiltonians import h2_sto3g, H2_EXACT_ENERGY
from qumo.algorithms.library import h2_ansatz
from qumo.testing.checks import CheckLog


def _plain(c: Circuit, shots: Int, seed: UInt64) raises -> SampleResult:
    return sample(c, shots, seed)


def _f_overlap(q0: Float64, q1: Float64, q2: Float64) -> Float64:
    """Eq. 3 for 1.0 Z0 Z1 + 0.6 X0 + 0.8 X1 + 0.5 Z0 X1 with settings ZZ, XX, Z0 X1."""
    return 1.0 / sqrt(q0) + 0.6 / sqrt(q1) + 0.8 / sqrt(q1 + q2) + 0.5 / sqrt(q2)


def main() raises:
    var log = CheckLog("shot_allocation")

    # 1. H2 / STO-3G, UCCSD state at the FCI angle.
    var h = h2_sto3g(4)
    var groups = h.group_qwc()
    var p: List[Float64] = [0.0, 0.0, 0.11177]
    var c = h2_ansatz().bind(p)
    var exact = expectation(c, h)
    _ = log.close("state-vector energy vs FCI", exact, H2_EXACT_ENERGY, 1e-6)

    # 2. Allocation over the five settings and the closed-form optimum.
    var plan = allocate_shots(h, groups, 10000)
    print(plan)
    print("shots per setting:", plan.shots[0], plan.shots[1], plan.shots[2], plan.shots[3], plan.shots[4])
    var lg = List[Float64](length=len(groups), fill=0.0)
    var total = 0.0
    for g in range(len(groups)):
        for i in groups[g]:
            if (h.terms[i].x | h.terms[i].z) != 0:
                lg[g] += abs(h.terms[i].coeff)
        total += lg[g] ** (2.0 / 3.0)
    var maxdiff = 0.0
    for g in range(len(groups)):
        var d = abs(plan.fractions[g] - lg[g] ** (2.0 / 3.0) / total)
        maxdiff = max(maxdiff, d)
    _ = log.close("max |q - L^(2/3) closed form|", maxdiff, 0.0, 1e-9)
    _ = log.within("s_max - 1 (Theorem 2 certificate)", plan.s_max - 1.0, -1e-12, 1e-9)

    # 3. Bounds against the equal split (2000 shots per setting).
    var eq = List[Int](length=len(groups), fill=10000 // len(groups))
    var eq_bound = pooled_bound(h, groups, eq)
    print("bound, allocated:", plan.bound, " bound, equal split:", eq_bound, " lower (Eq. 5):", plan.lower)
    _ = log.check("lower <= bound of the rounded plan", plan.lower <= plan.bound)
    _ = log.within("bound ratio allocated / equal split", plan.bound / eq_bound, 0.60, 0.66)

    # 4. Unbiasedness and the reported standard error over 200 seeds.
    var runs = 200
    var a_s1 = 0.0
    var a_s2 = 0.0
    var a_sd = 0.0
    var e_s1 = 0.0
    var e_s2 = 0.0
    var e_sd = 0.0
    for k in range(runs):
        var seed = UInt64(1 + k)
        var ea = qwc_estimate_pooled(_plain, c, h, plan, seed)
        a_s1 += ea[0]
        a_s2 += ea[0] * ea[0]
        a_sd += ea[1]
        var ee = qwc_estimate(_plain, c, h, 2000, seed)
        e_s1 += ee[0]
        e_s2 += ee[0] * ee[0]
        e_sd += ee[1]
    var n = Float64(runs)
    var a_mean = a_s1 / n
    var a_spread = sqrt(max(0.0, a_s2 / n - a_mean * a_mean))
    var a_std = a_sd / n
    var e_mean = e_s1 / n
    var e_spread = sqrt(max(0.0, e_s2 / n - e_mean * e_mean))
    var e_std = e_sd / n
    print("allocated: mean", a_mean, " spread", a_spread, " reported std", a_std, "(state-dependent; not a claim)")
    print("equal split: mean", e_mean, " spread", e_spread, " reported std", e_std, "(state-dependent; not a claim)")
    print("exact", exact)
    _ = log.within("allocated |mean - exact| / (spread / sqrt(200))", abs(a_mean - exact) / (a_spread / sqrt(200.0)), 0.0, 4.0)
    _ = log.within("allocated spread / bound", a_spread / plan.bound, 0.0, 1.0)
    _ = log.within("allocated spread / reported std", a_spread / a_std, 0.75, 1.33)
    _ = log.within("equal split |mean - exact| / (spread / sqrt(200))", abs(e_mean - exact) / (e_spread / sqrt(200.0)), 0.0, 4.0)
    _ = log.within("equal split spread / bound", e_spread / eq_bound, 0.0, 1.0)
    _ = log.within("equal split spread / reported std", e_spread / e_std, 0.75, 1.33)

    # 5. Overlapping operator: X1 is read by two settings; plan against a simplex grid.
    var ov = parse_pauli_sum("1.0 * Z0 Z1 + 0.6 * X0 + 0.8 * X1 + 0.5 * Z0 X1")
    var og = ov.group_qwc()
    var oplan = allocate_shots(ov, og, 1000)
    var n_p = term_shots(ov, oplan.hits, oplan.shots)
    for i in range(len(n_p)):
        print("term", i, "is read by", n_p[i], "shots")
    _ = log.check("X1 pooled from two settings", n_p[2] == oplan.shots[1] + oplan.shots[2])
    var grid_n = 200
    var grid_min = 1e300
    for i in range(1, grid_n):
        for j in range(1, grid_n):
            var k = grid_n - i - j
            if k < 1:
                continue
            var v = _f_overlap(Float64(i) / Float64(grid_n), Float64(j) / Float64(grid_n), Float64(k) / Float64(grid_n))
            if v < grid_min:
                grid_min = v
    print("plan f:", oplan.f, " grid minimum:", grid_min)
    _ = log.check("plan f <= grid minimum", oplan.f <= grid_min + 1e-12)
    _ = log.check("Eq. 5 bracket holds", oplan.f / sqrt(oplan.s_max) <= grid_min)

    log.finish()
