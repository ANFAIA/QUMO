"""Tests for pooled read-out and shot allocation (qumo.sim.qwc, arXiv:2612.17178, Theorem 1,
Eqs. 3-5, End Matter B Eq. B2; depth-0 settings).

Oracles are independent of the module: the Lagrange closed form for disjoint settings, a
brute-force grid on the simplex, hand-derived hit lists and rounding, the raw shots of each
setting re-read here, and the state vector."""

from std.math import sqrt
from std.bit import pop_count
from std.testing import assert_true, assert_equal
from qumo.ir.circuit import Circuit
from qumo.ir.pauli import PauliSum, parse_pauli_sum
from qumo.sim.runner import sample, expectation, evolve, SampleResult
from qumo.sim.qwc import (
    qwc_hits,
    term_shots,
    pooled_bound,
    allocate_shots,
    qwc_estimate_pooled,
    qwc_estimate,
    qwc_setting,
    ShotPlan,
    MAX_ESTIMATOR_SHOTS,
    QWC_GROUP_SEED_STRIDE,
)
from qumo.algorithms.hamiltonians import h2_sto3g
from qumo.algorithms.library import h2_ansatz


def expect_code(code: String, err: Error) raises:
    assert_true(String(err).startswith(code), "expected " + code + ", got " + String(err))


def _plain(c: Circuit, shots: Int, seed: UInt64) raises -> SampleResult:
    return sample(c, shots, seed)


def _assert_ints(got: List[Int], want: List[Int]) raises:
    assert_equal(len(got), len(want))
    for k in range(len(want)):
        assert_equal(got[k], want[k])


def _overlap() raises -> PauliSum:
    return parse_pauli_sum("1.0 * Z0 Z1 + 0.6 * X0 + 0.8 * X1 + 0.5 * Z0 X1")


def _state() raises -> Circuit:
    var c = Circuit(2)
    c.ry(0.7, 0)
    c.cx(0, 1)
    c.ry(0.4, 1)
    return c^


def _bell() raises -> Circuit:
    var c = Circuit(2)
    c.h(0)
    c.cx(0, 1)
    return c^


def _f_overlap(q0: Float64, q1: Float64, q2: Float64) -> Float64:
    """Eq. 3 for the overlap operator, written by hand from its hit structure:
    ZZ in setting 0; X0 in setting 1; X1 in settings 1 and 2; Z0X1 in setting 2."""
    return 1.0 / sqrt(q0) + 0.6 / sqrt(q1) + 0.8 / sqrt(q1 + q2) + 0.5 / sqrt(q2)


def _grid_min(n: Int) -> Float64:
    """Brute-force minimum of _f_overlap over the simplex grid with step 1/n."""
    var best = 1e300
    for i in range(1, n):
        for j in range(1, n):
            var k = n - i - j
            if k < 1:
                continue
            var v = _f_overlap(Float64(i) / Float64(n), Float64(j) / Float64(n), Float64(k) / Float64(n))
            if v < best:
                best = v
    return best


def _scripted(c: Circuit, shots: Int, seed: UInt64) raises -> SampleResult:
    """Outcomes 0 and 1 in turn, whatever the setting: a hand-checkable sampler (m = 2 shots)."""
    var r = SampleResult(1, shots, String("scripted"))
    r.record(0)
    r.record(1)
    return r^


def _exact_std(c: Circuit, h: PauliSum, groups: List[List[Int]], hits: List[List[Int]], shots: List[Int], covariance: Bool) raises -> Float64:
    """Exact standard error of the pooled estimator, from the state vector alone.

    Setting j measures the basis (gx, gy) of its group; its per-shot value is
    v = sum_k w_k eig_k with w_k = c_k m_j / N_k and eig_k = (-1)^parity(outcome & support_k).
    eig_k eig_l = eig_(k xor l), and E[eig_S] = <B(S)>, where B(S) is the basis Pauli string
    on the qubits of S (read back through the setting's rotation). Var(v) = sum_kl w_k w_l
    (<B(S_k xor S_l)> - <B(S_k)><B(S_l)>); the estimator is the sum over settings of Var / m_j.
    With covariance=False only the diagonal terms (per-term variances) are kept."""
    var sv = evolve(c)
    var n_p = term_shots(h, hits, shots)
    var var_total = 0.0
    for j in range(len(groups)):
        var m = shots[j]
        if m == 0:
            continue
        var gx: UInt64 = 0
        var gy: UInt64 = 0
        for ti in groups[j]:
            gx |= h.terms[ti].x
            gy |= h.terms[ti].x & h.terms[ti].z
        var bz = gy | ~gx
        var sup = List[UInt64]()
        var w = List[Float64]()
        for i in hits[j]:
            var t = h.terms[i]
            sup.append(t.x | t.z)
            w.append(t.coeff * (Float64(m) / Float64(n_p[i])))
        var nk = len(sup)
        var e1 = List[Float64]()
        for k in range(nk):
            e1.append(sv.expectation_term(gx & sup[k], bz & sup[k]))
        var vj = 0.0
        for k in range(nk):
            if covariance:
                for l in range(nk):
                    var s = sup[k] ^ sup[l]
                    var e2 = sv.expectation_term(gx & s, bz & s)
                    vj += w[k] * w[l] * (e2 - e1[k] * e1[l])
            else:
                vj += w[k] * w[k] * (1.0 - e1[k] * e1[k])
        var_total += vj / Float64(m)
    return sqrt(var_total)


def _partition_bound(h: PauliSum, groups: List[List[Int]], shots: List[Int]) -> Float64:
    """sqrt(sum_g L_g^2 / m_g), L_g = sum |c| over the non-identity terms of group g: the
    bound behind `shots_for_precision` for a partition read-out (one setting per group)."""
    var total = 0.0
    for g in range(len(groups)):
        var lg = 0.0
        for i in groups[g]:
            if (h.terms[i].x | h.terms[i].z) != 0:
                lg += abs(h.terms[i].coeff)
        total += lg * lg / Float64(shots[g])
    return sqrt(total)


def test_hits() raises:
    var ov = _overlap()
    var g = ov.group_qwc()
    _assert_ints(g[0], [0])
    _assert_ints(g[1], [1, 2])
    _assert_ints(g[2], [3])
    var hits = qwc_hits(ov, g)
    # ZZ, XX and Z0 X1 bases: X1 is read by the XX setting and by the Z0 X1 setting
    _assert_ints(hits[0], [0])
    _assert_ints(hits[1], [1, 2])
    _assert_ints(hits[2], [2, 3])
    var h = h2_sto3g(4)
    var hg = h.group_qwc()
    var hh = qwc_hits(h, hg)
    assert_equal(len(hh), 5)
    _assert_ints(hh[0], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    _assert_ints(hh[1], [11])
    _assert_ints(hh[2], [12])
    _assert_ints(hh[3], [13])
    _assert_ints(hh[4], [14])


def test_disjoint_closed_form() raises:
    var h = h2_sto3g(4)
    var groups = h.group_qwc()
    var plan = allocate_shots(h, groups, 10000)
    var lg = List[Float64](length=len(groups), fill=0.0)
    var total = 0.0
    for g in range(len(groups)):
        for i in groups[g]:
            if (h.terms[i].x | h.terms[i].z) != 0:
                lg[g] += abs(h.terms[i].coeff)
        total += lg[g] ** (2.0 / 3.0)
    for g in range(len(groups)):
        var closed = lg[g] ** (2.0 / 3.0) / total
        assert_true(abs(plan.fractions[g] - closed) < 1e-9, "closed-form fraction")
    assert_true(abs(plan.f - total ** 1.5) < 1e-9, "closed-form objective")
    assert_true(abs(plan.f - 2.7016290875415474) < 1e-9)
    assert_true(plan.converged)
    assert_true(plan.s_max - 1.0 <= 1e-9)
    assert_true(plan.iterations <= 2)
    _assert_ints(plan.shots, [7380, 655, 655, 655, 655])
    assert_true(abs(plan.bound - 0.027016293292231736) < 1e-12)
    var eq: List[Int] = [2000, 2000, 2000, 2000, 2000]
    var eq_bound = pooled_bound(h, groups, eq)
    assert_true(abs(eq_bound - 0.04236215464558333) < 1e-12)
    assert_true(plan.bound < 0.65 * eq_bound)


def test_overlap_grid_and_bracket() raises:
    var ov = _overlap()
    var groups = ov.group_qwc()
    var plan = allocate_shots(ov, groups, 1000)
    var grid_min = _grid_min(300)
    assert_true(plan.f <= grid_min + 1e-12, "plan is no worse than the grid")
    assert_true(grid_min - plan.f < 1e-3, "grid is close to the plan")
    assert_true(plan.f / sqrt(plan.s_max) <= grid_min, "Eq. 5 bracket")
    assert_true(abs(plan.f - 4.608517684673785) < 1e-9)
    assert_true(abs(plan.fractions[0] - 0.36109862) < 1e-6)
    assert_true(abs(plan.fractions[1] - 0.33884107) < 1e-6)
    assert_true(abs(plan.fractions[2] - 0.30006031) < 1e-6)
    assert_true(plan.converged)
    assert_true(len(plan.objective) >= 2)
    for k in range(len(plan.objective) - 1):
        assert_true(plan.objective[k + 1] <= plan.objective[k] * (1.0 + 1e-12), "Theorem S3: f non-increasing")
    assert_true(plan.lower <= plan.continuous_bound)
    assert_true(plan.lower <= plan.bound)

    # No update: the bracket must hold at a non-optimal point.
    var flat = allocate_shots(ov, groups, 1000, max_iter=0)
    assert_equal(flat.iterations, 0)
    assert_true(not flat.converged)
    for j in range(3):
        assert_true(abs(flat.fractions[j] - 1.0 / 3.0) < 1e-15)
    assert_true(abs(flat.s_max - 1.1254141137291653) < 1e-9)
    assert_true(flat.f / sqrt(flat.s_max) <= grid_min, "bracket lower end at a non-optimal point")
    assert_true(grid_min <= flat.f, "bracket upper end at a non-optimal point")


def test_rounding_rule() raises:
    var ov = _overlap()
    var groups = ov.group_qwc()
    _assert_ints(allocate_shots(ov, groups, 3).shots, [1, 1, 1])
    _assert_ints(allocate_shots(ov, groups, 10).shots, [4, 3, 3])
    _assert_ints(allocate_shots(ov, groups, 1000).shots, [361, 339, 300])
    var totals: List[Int] = [3, 7, 10, 1000, 9999]
    for t in totals:
        var plan = allocate_shots(ov, groups, t)
        var sum = 0
        for m in plan.shots:
            assert_true(m >= 1, "every setting gets a shot")
            sum += m
        assert_equal(sum, t)


def test_pooled_reconstruction() raises:
    var ov = _overlap()
    var groups = ov.group_qwc()
    var c = _state()
    var plan = allocate_shots(ov, groups, 3000)
    var m0 = plan.shots[0]
    var m1 = plan.shots[1]
    var m2 = plan.shots[2]
    _assert_ints(term_shots(ov, plan.hits, plan.shots), [m0, m1, m1 + m2, m2])
    var e = qwc_estimate_pooled(_plain, c, ov, plan, 5)
    # Reference: raw shots of each setting, each term read from its hand-written hit lists.
    var hand: List[List[Int]] = [[0], [1, 2], [2, 3]]
    var sums = List[Float64](length=4, fill=0.0)
    var counts = List[Int](length=4, fill=0)
    for j in range(3):
        var base = 0
        var setting = qwc_setting(c, ov, groups[j], base)
        var res = sample(setting, plan.shots[j], 5 + UInt64(j) * QWC_GROUP_SEED_STRIDE)
        for i in hand[j]:
            var support = Int(ov.terms[i].x | ov.terms[i].z)
            counts[i] += plan.shots[j]
            for o in res.memory:
                var par = Int(pop_count(UInt64(o) & UInt64(support))) & 1
                sums[i] += -1.0 if par == 1 else 1.0
    var reference = 0.0
    for i in range(4):
        reference += ov.terms[i].coeff * sums[i] / Float64(counts[i])
    assert_true(abs(e[0] - reference) < 1e-12, "pooled estimate equals the raw-shot reconstruction")


def test_unbiased_and_std() raises:
    var ov = _overlap()
    var groups = ov.group_qwc()
    var c = _state()
    var plan = allocate_shots(ov, groups, 2000)
    var exact = expectation(c, ov)
    var runs = 200
    var s1 = 0.0
    var s2 = 0.0
    var sd = 0.0
    for k in range(runs):
        var e = qwc_estimate_pooled(_plain, c, ov, plan, UInt64(1000 + k))
        s1 += e[0]
        s2 += e[0] * e[0]
        sd += e[1]
    var mean = s1 / Float64(runs)
    var spread = sqrt(max(0.0, s2 / Float64(runs) - mean * mean))
    var mean_std = sd / Float64(runs)
    print("pooled <h> mean", mean, "exact", exact, "spread", spread, "reported std", mean_std, "bound", plan.bound)
    assert_true(abs(mean - exact) < 4.0 * spread / sqrt(Float64(runs)), "unbiased within 4 standard errors")
    var ratio = spread / mean_std
    assert_true(ratio > 0.75 and ratio < 1.33, "reported std matches the spread over seeds")
    assert_true(spread <= plan.bound, "spread under the Theorem 1 bound")


def test_disjoint_matches_qwc_estimate() raises:
    var h = parse_pauli_sum("X0 X1 + 0.5*Z0 - 0.25*Z1 + 0.3*Y0 Y1 + 0.7")
    var groups = h.group_qwc()
    var plan = allocate_shots(h, groups, 1200)
    _assert_ints(plan.hits[0], [0])
    _assert_ints(plan.hits[1], [1, 2])
    _assert_ints(plan.hits[2], [3])
    for j in range(3):
        plan.shots[j] = 400
    var bell = _bell()
    var pooled = qwc_estimate_pooled(_plain, bell, h, plan, 9)
    var part = qwc_estimate(_plain, bell, h, 400, 9)
    assert_true(abs(pooled[0] - part[0]) < 1e-12, "same value as the partition read-out")
    # The pooled variance uses the unbiased divisor m - 1 (qwc_estimate keeps the plug-in divisor m),
    # so the pooled variance is the partition variance times m / (m - 1) with m = 400.
    assert_true(abs(pooled[1] * pooled[1] * 399.0 / 400.0 - part[1] * part[1]) < 1e-12, "same variance as the partition read-out, up to m / (m - 1)")


def test_refusals() raises:
    var ov = _overlap()
    var groups = ov.group_qwc()
    try:
        _ = allocate_shots(ov, groups, 0)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    try:
        _ = allocate_shots(ov, groups, MAX_ESTIMATOR_SHOTS + 1)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    try:
        _ = allocate_shots(ov, groups, 100, tol=0.0)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    try:
        _ = allocate_shots(ov, groups, 100, max_iter=-1)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    var uncovered: List[List[Int]] = [[0]]
    try:
        _ = allocate_shots(ov, uncovered, 100)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    var out_of_range: List[List[Int]] = [[7]]
    try:
        _ = allocate_shots(ov, out_of_range, 100)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    try:
        _ = allocate_shots(ov, groups, 2)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    var hits = qwc_hits(ov, groups)
    var zero_n: List[Int] = [1, 0, 1]
    try:
        _ = pooled_bound(ov, hits, zero_n)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    var short: List[Int] = [1, 1]
    try:
        _ = pooled_bound(ov, hits, short)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    var plan = allocate_shots(ov, groups, 300)
    plan.shots = short.copy()
    try:
        _ = qwc_estimate_pooled(_plain, _state(), ov, plan, 1)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    var negative: List[Int] = [-5, 10, 10]
    try:
        _ = pooled_bound(ov, hits, negative)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    var plan2 = allocate_shots(ov, groups, 300)
    plan2.shots = negative.copy()
    try:
        _ = qwc_estimate_pooled(_plain, _state(), ov, plan2, 1)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    var plan3 = allocate_shots(ov, groups, 300)
    var bad_group: List[Int] = [7]
    plan3.groups[0] = bad_group^
    try:
        _ = qwc_estimate_pooled(_plain, _state(), ov, plan3, 1)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)


def test_identity_only() raises:
    var h = parse_pauli_sum("0.5")
    var groups = h.group_qwc()
    var plan = allocate_shots(h, groups, 100)
    # No setting carries weight, but the shots still sum to total_shots: all on setting 0.
    _assert_ints(plan.shots, [100])
    assert_equal(plan.total_shots, 100)
    assert_true(plan.converged)
    assert_true(plan.bound == 0.0)
    assert_true(plan.lower == 0.0)
    var e = qwc_estimate_pooled(_plain, _bell(), h, plan, 1)
    assert_true(abs(e[0] - 0.5) < 1e-12)
    assert_true(e[1] == 0.0)
    # Zero coefficients behave like the identity.
    var z = parse_pauli_sum("0.0 * Z0")
    var zplan = allocate_shots(z, z.group_qwc(), 7)
    _assert_ints(zplan.shots, [7])
    var sum = 0
    for m in zplan.shots:
        sum += m
    assert_equal(sum, 7)


def test_single_shot_settings_have_a_positive_std() raises:
    """[1, 1, 1] on the overlap operator: no sample variance, so each setting contributes the
    bound a_j^2. a_j = sum_P |c_P| m_j / N_P over the terms setting j hits, with N = (1, 2, 2, 1)
    for (ZZ, X0, X1, Z0X1): a_0 = 1, a_1 = 0.6 + 0.8 / 2 = 1, a_2 = 0.8 / 2 + 0.5 = 0.9."""
    var ov = _overlap()
    var groups = ov.group_qwc()
    var plan = allocate_shots(ov, groups, 3)
    _assert_ints(plan.shots, [1, 1, 1])
    var c = _state()
    var e = qwc_estimate_pooled(_plain, c, ov, plan, 5)
    var a0 = 1.0
    var a1 = 0.6 + 0.8 / 2.0
    var a2 = 0.8 / 2.0 + 0.5
    assert_true(e[1] > 0.0, "a single shot per setting still has an uncertainty")
    assert_true(abs(e[1] - sqrt(a0 * a0 + a1 * a1 + a2 * a2)) < 1e-12, "std = sqrt(sum_j a_j^2)")


def test_two_shot_variance_uses_m_minus_1() raises:
    """One setting, two shots, outcomes 0 and 1 (scripted), operator Z0. Per-shot values are
    +1 and -1: mean 0, sum of squares 2. Unbiased sample variance = 2 / (2 - 1) = 2, so the
    variance of the mean is 2 / 2 = 1 and the std is 1. The plug-in divisor would give 0.7071."""
    var h = parse_pauli_sum("1.0 * Z0")
    var plan = allocate_shots(h, h.group_qwc(), 2)
    _assert_ints(plan.shots, [2])
    var e = qwc_estimate_pooled(_scripted, Circuit(1), h, plan, 1)
    assert_true(abs(e[0]) < 1e-12, "mean of +1, -1 is 0")
    assert_true(abs(e[1] - 1.0) < 1e-12, "std uses the m - 1 divisor")


def test_exact_variance_overlap() raises:
    """The reported variance, against the exact variance of the pooled estimator (covariance
    between the terms read in one setting included), on the overlap operator at 2000 shots."""
    var ov = _overlap()
    var groups = ov.group_qwc()
    var c = _state()
    var plan = allocate_shots(ov, groups, 2000)
    var exact = _exact_std(c, ov, groups, plan.hits, plan.shots, True)
    var per_term = _exact_std(c, ov, groups, plan.hits, plan.shots, False)
    print("exact std with covariance", exact, " per-term only", per_term)
    # Independent oracle: a numpy brute force over the 4 outcomes of each rotated setting (state
    # vector from the same gates, shots [722, 678, 600] of the plan): 0.04901772911814441, and
    # 0.039380814890161736 without covariance. The reviewer's 0.049405 / 0.040061 do not reproduce
    # with this state and allocation (see the report).
    assert_true(abs(exact - 0.04901772911814441) <= 1e-6 * 0.04901772911814441, "exact std matches the numpy oracle")
    assert_true(abs(per_term - exact) > 0.05 * exact, "dropping the covariance changes the std by more than 5%")
    # Mean reported variance over the fixed seeds 1000 + k, against the exact variance.
    var runs = 200
    var s = 0.0
    for k in range(runs):
        var e = qwc_estimate_pooled(_plain, c, ov, plan, UInt64(1000 + k))
        s += e[1] * e[1]
    var mean_var = s / Float64(runs)
    print("mean reported variance", mean_var, " exact variance", exact * exact)
    assert_true(abs(mean_var - exact * exact) <= 0.10 * exact * exact, "mean reported variance within 10% of the exact one")


def test_exact_variance_h2() raises:
    """Same check on H2 / STO-3G at 10000 shots, UCCSD state at angle 0.11177 (the example's state)."""
    var h = h2_sto3g(4)
    var groups = h.group_qwc()
    var p: List[Float64] = [0.0, 0.0, 0.11177]
    var c = h2_ansatz().bind(p)
    var plan = allocate_shots(h, groups, 10000)
    var exact = _exact_std(c, h, groups, plan.hits, plan.shots, True)
    var per_term = _exact_std(c, h, groups, plan.hits, plan.shots, False)
    print("H2 exact std with covariance", exact, " per-term only", per_term)
    # Exact value of this reference at 10000 shots: 0.004012303232004682 (without covariance
    # 0.003599201472762098). The reviewer's 0.0040877 / 0.0048191 do not reproduce (see the report);
    # the 200-seed check below is the independent sampling check, and the example's measured
    # reported std (0.00401) agrees with this value.
    assert_true(abs(exact - 0.004012303232004682) <= 1e-6 * 0.004012303232004682, "exact std matches the reference value")
    assert_true(abs(per_term - exact) > 0.05 * exact, "dropping the covariance changes the std by more than 5%")
    var runs = 200
    var s = 0.0
    for k in range(runs):
        var e = qwc_estimate_pooled(_plain, c, h, plan, UInt64(1 + k))
        s += e[1] * e[1]
    var mean_var = s / Float64(runs)
    assert_true(abs(mean_var - exact * exact) <= 0.10 * exact * exact, "mean reported variance within 10% of the exact one")


def test_partition_bound_reference() raises:
    """The tighter partition bound sqrt(sum_g L_g^2 / m_g) (the one shots_for_precision uses),
    for H2 at 10000 shots. Allocated: 0.0203; equal split (2000 each): 0.0384; a split proportional
    to L_g gives sum L / sqrt(S) = 0.0189 (real-valued shots)."""
    var h = h2_sto3g(4)
    var groups = h.group_qwc()
    var plan = allocate_shots(h, groups, 10000)
    var eq: List[Int] = [2000, 2000, 2000, 2000, 2000]
    assert_true(abs(_partition_bound(h, groups, plan.shots) - 0.0203) < 5e-5, "allocated partition bound")
    assert_true(abs(_partition_bound(h, groups, eq) - 0.0384) < 5e-5, "equal-split partition bound")
    var sum_l = 0.0
    for g in range(len(groups)):
        for i in groups[g]:
            if (h.terms[i].x | h.terms[i].z) != 0:
                sum_l += abs(h.terms[i].coeff)
    assert_true(abs(sum_l / sqrt(10000.0) - 0.0189) < 5e-5, "proportional split bound")


def main() raises:
    test_hits()
    test_disjoint_closed_form()
    test_overlap_grid_and_bracket()
    test_rounding_rule()
    test_pooled_reconstruction()
    test_unbiased_and_std()
    test_disjoint_matches_qwc_estimate()
    test_refusals()
    test_identity_only()
    test_single_shot_settings_have_a_positive_std()
    test_two_shot_variance_uses_m_minus_1()
    test_exact_variance_overlap()
    test_exact_variance_h2()
    test_partition_bound_reference()
    print("test_shot_allocation: OK")
