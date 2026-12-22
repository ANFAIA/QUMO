"""Gap calibration (qumo.qec.gap_calibration) against closed forms and hand-solved likelihoods.

Checks:
  * fit_gap_slope: maximum-likelihood a solved by hand (one gap value: a = ln((n-k)/k)/g; two gap
    values chosen so that a = ln 2 solves the score equation, with its Fisher information 58/15);
    the overflow bin (g >= g_max excluded, g = g_max itself excluded, +inf always excluded, and
    the answer changes sign when the bin is included); zero gaps carry no information; a negative
    slope is returned; fractional failures equal to the logistic law give the law's a exactly;
    20000 shots sampled from the law recover a within 5 standard errors of the analytic
    expected information; a gap of 2000 nats does not overflow; every refusal (QM-E744);
  * residual_risk against a hand sum (N = all shots, g >= tau inclusive, +inf adds 0);
  * deferred_fraction_limit and residual_limit against 2 sinh(a tau / 2) and e^(-a tau / 2)
    (values computed independently in Python's math module) and the identity
    2 sinh(x) = e^x - e^(-x); overflow to +inf; refusals;
  * gate_threshold against (2/a) ln(r) and p_fast (r - 1/r) by hand, the paper's quoted ranges
    (tau* 3.6 to 4.2 for P_c/P_s 1.5 to 2 at eta 0.25; 7.4 to 9.9 for 20 to 69 at eta 0.5), the
    consistency residual_limit(tau*) p_fast = eta p_slow, the no-gate case r <= 1, refusals.
"""

from std.math import exp, inf, isinf, isnan, log, sqrt
from std.testing import assert_equal, assert_true

from qumo.core.rng import Rng
from qumo.qec.gap_calibration import (
    GapSlope,
    GateThreshold,
    fit_gap_slope,
    residual_risk,
    gate_threshold,
    deferred_fraction_limit,
    residual_limit,
)


def _close(x: Float64, ref_v: Float64, tol: Float64, msg: String) raises:
    assert_true(
        not isnan(x) and abs(x - ref_v) <= tol,
        msg + ": got " + String(x) + ", expected " + String(ref_v) + " (tol " + String(tol) + ")",
    )


def _two_gaps() -> Tuple[List[Float64], List[Float64]]:
    """3 shots at g = 1 with 1 failure, 5 shots at g = 2 with 1 failure. At a = ln 2,
    p(1) = 1/3 and p(2) = 1/5, so the score 3*1*(1/3) + 5*2*(1/5) - (1*1 + 2*1) = 0."""
    var g: List[Float64] = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    var y: List[Float64] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    return (g^, y^)


def _fit_refusal(gaps: List[Float64], fail: List[Float64], g_max: Float64 = 12.0) -> String:
    try:
        _ = fit_gap_slope(gaps, fail, g_max)
    except e:
        return String(e)
    return String()


def _risk_refusal(gaps: List[Float64], tau: Float64, a: Float64) -> String:
    try:
        _ = residual_risk(gaps, tau, a)
    except e:
        return String(e)
    return String()


def _gate_refusal(p_fast: Float64, p_slow: Float64, eta: Float64, a: Float64) -> String:
    try:
        _ = gate_threshold(p_fast, p_slow, eta, a)
    except e:
        return String(e)
    return String()


def _limit_refusal(tau: Float64, a: Float64, which: Int) -> String:
    try:
        if which == 0:
            _ = deferred_fraction_limit(tau, a)
        else:
            _ = residual_limit(tau, a)
    except e:
        return String(e)
    return String()


def test_fit_two_gaps() raises:
    var d = _two_gaps()
    var r = fit_gap_slope(d[0], d[1])
    _close(r.a, 0.6931471805599453, 1e-9, "two gaps: a = ln 2")
    _close(r.se, 0.5085476277156078, 1e-9, "two gaps: se = sqrt(15/58)")
    assert_equal(r.n_used, 8, "two gaps: n_used")
    assert_equal(r.n_excluded, 0, "two gaps: n_excluded")
    assert_true(r.iterations >= 1 and r.iterations <= 200, "two gaps: iterations " + String(r.iterations))


def test_fit_single_gap() raises:
    # one gap value g = 2, 1 failure in 4: p = 1/4 = 1/(1 + e^(2a)), a = ln(3)/2; information 4*4*(3/16) = 3
    var g: List[Float64] = [2.0, 2.0, 2.0, 2.0]
    var y: List[Float64] = [1.0, 0.0, 0.0, 0.0]
    var r = fit_gap_slope(g, y)
    _close(r.a, 0.5493061443340549, 1e-9, "single gap: a = ln(3)/2")
    _close(r.se, 0.5773502691896258, 1e-9, "single gap: se = 1/sqrt(3)")


def test_fit_negative_slope() raises:
    # g = 1, 3 failures in 4: p = 3/4, a = ln(1/3) < 0 (returned, not refused)
    var g: List[Float64] = [1.0, 1.0, 1.0, 1.0]
    var y: List[Float64] = [1.0, 1.0, 1.0, 0.0]
    var r = fit_gap_slope(g, y)
    _close(r.a, -1.0986122886681098, 1e-9, "negative slope: a = -ln 3")


def test_fit_overflow_bin() raises:
    var d = _two_gaps()
    var g = d[0].copy()
    var y = d[1].copy()
    g.append(12.0)
    y.append(1.0)
    g.append(30.0)
    y.append(1.0)
    g.append(inf[DType.float64]())
    y.append(1.0)
    var r = fit_gap_slope(g, y)
    _close(r.a, 0.6931471805599453, 1e-9, "overflow: g >= 12 excluded, a = ln 2")
    assert_equal(r.n_used, 8, "overflow: n_used")
    assert_equal(r.n_excluded, 3, "overflow: n_excluded (12, 30, +inf)")
    # g_max = 13 keeps the failure at g = 12: score 3 p(1) + 10 p(2) + 12 p(12) = 15, root found by
    # bisection in Python (independent): a = -0.0622549280509838
    var g2 = d[0].copy()
    var y2 = d[1].copy()
    g2.append(12.0)
    y2.append(1.0)
    var r2 = fit_gap_slope(g2, y2, 13.0)
    _close(r2.a, -0.0622549280509838, 1e-9, "overflow: g = 12 kept with g_max = 13")
    _close(r2.se, 0.16408917308977491, 1e-9, "overflow: se with g_max = 13")
    assert_equal(r2.n_used, 9, "overflow: n_used with g_max = 13")
    # g_max = +inf: finite gaps are all used, +inf is still excluded
    var g3 = d[0].copy()
    var y3 = d[1].copy()
    g3.append(inf[DType.float64]())
    y3.append(1.0)
    var r3 = fit_gap_slope(g3, y3, inf[DType.float64]())
    _close(r3.a, 0.6931471805599453, 1e-9, "g_max = +inf: +inf gap excluded")
    assert_equal(r3.n_excluded, 1, "g_max = +inf: n_excluded")


def test_fit_zero_gaps() raises:
    var d = _two_gaps()
    var g = d[0].copy()
    var y = d[1].copy()
    g.append(0.0)
    y.append(1.0)
    g.append(0.0)
    y.append(0.0)
    var r = fit_gap_slope(g, y)
    _close(r.a, 0.6931471805599453, 1e-9, "zero gaps: a unchanged")
    _close(r.se, 0.5085476277156078, 1e-9, "zero gaps: se unchanged")
    assert_equal(r.n_used, 10, "zero gaps: counted in n_used")


def test_fit_fractional_law() raises:
    # fail = 1/(1 + e^(a g)) exactly: the score vanishes at the law's a for any gaps
    var avals: List[Float64] = [0.3, 0.8, 2.5]
    for a_true in avals:
        var g = List[Float64]()
        var y = List[Float64]()
        for j in range(200):
            var x = 0.05 * Float64(j)
            g.append(x)
            y.append(1.0 / (1.0 + exp(a_true * x)))
        var r = fit_gap_slope(g, y)
        _close(r.a, a_true, 1e-9, "fractional law a = " + String(a_true))
        assert_equal(r.n_used, 200, "fractional law: n_used")


def test_fit_sampled() raises:
    # g uniform on [0, 8), fail ~ Bernoulli(1/(1 + e^(0.8 g))). Expected Fisher information per shot
    # E[g^2 p (1 - p)] = 0.3790081923 (midpoint rule, 2e5 points, Python), so se = 0.0114857855 at N = 20000.
    var rng = Rng(7)
    var g = List[Float64]()
    var y = List[Float64]()
    for _ in range(20000):
        var x = 8.0 * rng.uniform()
        g.append(x)
        y.append(1.0 if rng.uniform() < 1.0 / (1.0 + exp(0.8 * x)) else 0.0)
    var r = fit_gap_slope(g, y)
    var se_ref = 0.011485785553022083
    assert_true(abs(r.a - 0.8) <= 5.0 * se_ref, "sampled: a = " + String(r.a) + " not within 5 se of 0.8")
    assert_true(r.se >= 0.8 * se_ref and r.se <= 1.25 * se_ref, "sampled: se = " + String(r.se) + " vs " + String(se_ref))


def test_fit_large_gap_stable() raises:
    var d = _two_gaps()
    var g = d[0].copy()
    var y = d[1].copy()
    g.append(2000.0)
    y.append(0.0)
    var r = fit_gap_slope(g, y, inf[DType.float64]())
    _close(r.a, 0.6931471805599453, 1e-9, "g = 2000 success: a = ln 2")
    var g2 = d[0].copy()
    var y2 = d[1].copy()
    g2.append(2000.0)
    y2.append(1.0)
    var r2 = fit_gap_slope(g2, y2, inf[DType.float64]())
    # root of 3 p(1) + 10 p(2) + 2000 p(2000) = 2003, bisection in Python: a = -0.0031705917659619757
    _close(r2.a, -0.0031705917659619757, 1e-9, "g = 2000 failure: a")
    _close(r2.se, 0.01192689715851506, 1e-9, "g = 2000 failure: se")


def test_fit_refusals() raises:
    var e0 = List[Float64]()
    var m = _fit_refusal(e0, e0)
    assert_true("QM-E744" in m and "at least one shot" in m, "empty: " + m)
    var g2: List[Float64] = [1.0, 2.0]
    var y1: List[Float64] = [1.0]
    m = _fit_refusal(g2, y1)
    assert_true("QM-E744" in m and "at least one shot" in m, "unequal lengths: " + m)
    var gn: List[Float64] = [1.0, inf[DType.float64]() - inf[DType.float64]()]
    var y2: List[Float64] = [1.0, 0.0]
    m = _fit_refusal(gn, y2)
    assert_true("QM-E744" in m and "gap 1" in m, "NaN gap: " + m)
    var gneg: List[Float64] = [1.0, -0.5]
    m = _fit_refusal(gneg, y2)
    assert_true("QM-E744" in m and "gap 1" in m, "negative gap: " + m)
    var yb: List[Float64] = [1.0, 1.5]
    m = _fit_refusal(g2, yb)
    assert_true("QM-E744" in m and "failure value 1" in m, "failure 1.5: " + m)
    m = _fit_refusal(g2, y2, 0.0)
    assert_true("QM-E744" in m and "g_max" in m, "g_max 0: " + m)
    var nan = inf[DType.float64]() - inf[DType.float64]()
    m = _fit_refusal(g2, y2, nan)
    assert_true("QM-E744" in m and "g_max" in m, "g_max NaN: " + m)
    var gover: List[Float64] = [12.0, 15.0]
    m = _fit_refusal(gover, y2)
    assert_true("QM-E744" in m and "overflow bin" in m, "all in overflow bin: " + m)
    var g3: List[Float64] = [1.0, 2.0, 3.0]
    var y0: List[Float64] = [0.0, 0.0, 0.0]
    m = _fit_refusal(g3, y0)
    assert_true("QM-E744" in m and "no failure" in m, "no failures: " + m)
    var gz: List[Float64] = [0.0, 1.0, 2.0]
    var yz: List[Float64] = [1.0, 0.0, 0.0]
    m = _fit_refusal(gz, yz)
    assert_true("QM-E744" in m and "no failure" in m, "failure only at g = 0: " + m)
    var yall: List[Float64] = [1.0, 1.0]
    m = _fit_refusal(g2, yall)
    assert_true("QM-E744" in m and "every shot" in m, "all failed: " + m)


def test_residual_risk_hand() raises:
    # gaps 0, 1, 2, 4, +inf; N = 5. q(g) = 1/(1 + e^(a g)): q(1) = 0.2689414213699951,
    # q(2) = 0.11920292202211755, q(4) = 0.01798620996209156 (a = 1); values from Python's math module.
    var g: List[Float64] = [0.0, 1.0, 2.0, 4.0, inf[DType.float64]()]
    _close(residual_risk(g, 1.0, 1.0), 0.08122611067084085, 1e-12, "risk tau=1 a=1")
    _close(residual_risk(g, 2.0, 1.0), 0.02743782639684182, 1e-12, "risk tau=2 a=1")
    _close(residual_risk(g, 1.0, 2.0), 0.027504896422935115, 1e-12, "risk tau=1 a=2")
    _close(residual_risk(g, 0.0, 1.0), 0.18122611067084085, 1e-12, "risk tau=0 a=1 (g = 0 adds 1/2)")
    _close(residual_risk(g, 4.0, 1.0), 0.003597241992418312, 1e-12, "risk tau=4 (g = tau accepted)")
    assert_true(residual_risk(g, 5.0, 1.0) == 0.0, "risk tau=5: only +inf accepted, adds 0")
    _close(residual_risk(g, 1.0), 0.08122611067084085, 1e-12, "risk default a = 1")


def test_residual_risk_refusals() raises:
    var e0 = List[Float64]()
    var m = _risk_refusal(e0, 1.0, 1.0)
    assert_true("QM-E744" in m and "at least one shot" in m, "empty: " + m)
    var gneg: List[Float64] = [1.0, -1.0]
    m = _risk_refusal(gneg, 1.0, 1.0)
    assert_true("QM-E744" in m and "gap 1" in m, "negative gap: " + m)
    var nan = inf[DType.float64]() - inf[DType.float64]()
    var gnan: List[Float64] = [nan]
    m = _risk_refusal(gnan, 1.0, 1.0)
    assert_true("QM-E744" in m and "gap 0" in m, "NaN gap: " + m)
    var g: List[Float64] = [1.0]
    var bad_tau: List[Float64] = [-1.0, nan, inf[DType.float64]()]
    for t in bad_tau:
        m = _risk_refusal(g, t, 1.0)
        assert_true("QM-E744" in m and "tau" in m, "tau " + String(t) + ": " + m)
    var bad_a: List[Float64] = [0.0, -1.0, nan, inf[DType.float64]()]
    for a in bad_a:
        m = _risk_refusal(g, 1.0, a)
        assert_true("QM-E744" in m and "slope" in m, "a " + String(a) + ": " + m)


def test_limits() raises:
    # 2 sinh(a tau / 2) and e^(-a tau / 2), from Python's math module
    _close(deferred_fraction_limit(4.0, 1.0), 7.253720815694037, 1e-9, "U/Pc tau=4 a=1")
    _close(deferred_fraction_limit(4.0, 2.0), 54.579834394255506, 1e-8, "U/Pc tau=4 a=2")
    _close(deferred_fraction_limit(1.0, 1.0), 1.0421906109874948, 1e-12, "U/Pc tau=1 a=1")
    _close(deferred_fraction_limit(4.0), 7.253720815694037, 1e-9, "U/Pc default a")
    assert_true(deferred_fraction_limit(0.0, 1.0) == 0.0, "U/Pc tau=0")
    _close(residual_limit(4.0, 1.0), 0.1353352832366127, 1e-12, "Eres/Pc tau=4 a=1")
    _close(residual_limit(4.0, 0.5), 0.36787944117144233, 1e-12, "Eres/Pc tau=4 a=0.5")
    _close(residual_limit(4.0), 0.1353352832366127, 1e-12, "Eres/Pc default a")
    assert_true(residual_limit(0.0, 1.0) == 1.0, "Eres/Pc tau=0")
    # the paper's printed values at a = 1, tau = 4 (SM Sec. S1.3): 7.25 and 0.135
    _close(deferred_fraction_limit(4.0, 1.0), 7.25, 0.005, "paper: U(4)/Pc = 7.25")
    _close(residual_limit(4.0, 1.0), 0.135, 0.0005, "paper: Eres(4)/Pc = 0.135")
    # identity 2 sinh(x) = 1/e^(-x) - e^(-x)
    var taus: List[Float64] = [0.5, 4.0, 10.0]
    var slopes: List[Float64] = [0.7, 1.0, 1.3]
    for t in taus:
        for a in slopes:
            var u = deferred_fraction_limit(t, a)
            var e = residual_limit(t, a)
            assert_true(abs(u - (1.0 / e - e)) <= 1e-10 * max(1.0, u), "identity tau=" + String(t) + " a=" + String(a))
    assert_true(isinf(deferred_fraction_limit(2000.0, 1.0)), "U/Pc overflows to +inf")
    assert_true(residual_limit(2000.0, 1.0) == 0.0, "Eres/Pc underflows to 0")
    var nan = inf[DType.float64]() - inf[DType.float64]()
    for which in range(2):
        var bad_tau: List[Float64] = [-1.0, nan, inf[DType.float64]()]
        for t in bad_tau:
            var m = _limit_refusal(t, 1.0, which)
            assert_true("QM-E744" in m and "tau" in m, "limit " + String(which) + " tau " + String(t) + ": " + m)
        var bad_a: List[Float64] = [0.0, nan]
        for a in bad_a:
            var m = _limit_refusal(1.0, a, which)
            assert_true("QM-E744" in m and "slope" in m, "limit " + String(which) + " a " + String(a) + ": " + m)


def test_gate_threshold() raises:
    var r = gate_threshold(2e-3, 1e-3, 0.25, 1.0)
    _close(r.ratio, 8.0, 1e-12, "gate ratio")
    _close(r.tau, 4.1588830833596715, 1e-9, "gate tau = 2 ln 8")
    _close(r.deferred, 0.01575, 1e-12, "gate U = 2e-3 (8 - 1/8)")
    assert_true(r.needs_gate, "gate needed")
    var r2 = gate_threshold(2e-3, 1e-3, 0.25, 2.0)
    _close(r2.tau, 2.0794415416798357, 1e-9, "gate tau = ln 8 at a = 2")
    _close(r2.deferred, 0.01575, 1e-12, "gate U does not depend on a")
    # the paper's quoted ranges (SM Sec. S1.5): surface P_c/P_s 1.5 to 2, eta 0.25 -> 3.6 to 4.2;
    # color P_c/P_s 20 to 69, eta 0.5 -> 7.4 to 9.9
    _close(gate_threshold(1.5e-3, 1e-3, 0.25).tau, 3.58351893845611, 1e-9, "gate 2 ln 6")
    _close(gate_threshold(1.5e-3, 1e-3, 0.25).tau, 3.6, 0.05, "paper: 3.6")
    _close(gate_threshold(2e-3, 1e-3, 0.25).tau, 4.2, 0.05, "paper: 4.2")
    _close(gate_threshold(2e-2, 1e-3, 0.5).tau, 7.3777589082278725, 1e-9, "gate 2 ln 40")
    _close(gate_threshold(2e-2, 1e-3, 0.5).tau, 7.4, 0.05, "paper: 7.4")
    _close(gate_threshold(6.9e-2, 1e-3, 0.5).tau, 9.85450737031441, 1e-9, "gate 2 ln 138")
    _close(gate_threshold(6.9e-2, 1e-3, 0.5).tau, 9.9, 0.05, "paper: 9.9")
    # consistency with the limits: e^(-a tau*/2) p_fast = eta p_slow and p_fast 2 sinh(a tau*/2) = U(tau*)
    var slopes: List[Float64] = [0.8, 1.0, 1.2]
    for a in slopes:
        var g = gate_threshold(3e-3, 1e-3, 0.3, a)
        assert_true(abs(residual_limit(g.tau, a) * 3e-3 - 0.3 * 1e-3) <= 1e-12 * 3e-4, "risk budget met a=" + String(a))
        assert_true(abs(3e-3 * deferred_fraction_limit(g.tau, a) - g.deferred) <= 1e-12 * g.deferred, "U(tau*) a=" + String(a))
    # no gate needed: ratio <= 1
    var n1 = gate_threshold(1e-3, 1e-2, 0.5)
    _close(n1.ratio, 0.2, 1e-15, "no gate ratio")
    assert_true(n1.tau == 0.0 and n1.deferred == 0.0 and not n1.needs_gate, "no gate: r = 0.2")
    var n2 = gate_threshold(1e-3, 2e-3, 0.5)
    assert_true(n2.ratio == 1.0 and n2.tau == 0.0 and not n2.needs_gate, "no gate: r = 1")


def test_gate_refusals() raises:
    var nan = inf[DType.float64]() - inf[DType.float64]()
    var bad_p: List[Float64] = [0.0, -1e-3, 1.5, nan]
    for p in bad_p:
        var m = _gate_refusal(p, 1e-3, 0.25, 1.0)
        assert_true("QM-E744" in m and "error rates" in m, "p_fast " + String(p) + ": " + m)
        m = _gate_refusal(1e-3, p, 0.25, 1.0)
        assert_true("QM-E744" in m and "error rates" in m, "p_slow " + String(p) + ": " + m)
    var bad_eta: List[Float64] = [0.0, -0.5, nan, inf[DType.float64]()]
    for e in bad_eta:
        var m = _gate_refusal(2e-3, 1e-3, e, 1.0)
        assert_true("QM-E744" in m and "eta" in m, "eta " + String(e) + ": " + m)
    var m = _gate_refusal(2e-3, 1e-3, 0.25, 0.0)
    assert_true("QM-E744" in m and "slope" in m, "a = 0: " + m)
    m = _gate_refusal(1.0, 1e-300, 1e-10, 1.0)
    assert_true("QM-E744" in m and "overflows" in m, "ratio overflow: " + m)


def test_fit_huge_gap_information() raises:
    # a 1e200 gap has variance factor 0 at a = ln 2 (p = 0); g^2 overflows, and inf * 0 used to give
    # NaN, so se was inf. The shot contributes nothing: a = ln 2 and se = sqrt(15/58) as without it.
    var d = _two_gaps()
    var g = d[0].copy()
    var y = d[1].copy()
    g.append(1e200)
    y.append(0.0)
    var r = fit_gap_slope(g, y, inf[DType.float64]())
    _close(r.a, 0.6931471805599453, 1e-9, "huge gap: a = ln 2")
    _close(r.se, 0.50854762771560778, 1e-9, "huge gap: se = sqrt(15/58)")
    assert_equal(r.n_used, 9, "huge gap: n_used")


def test_fit_large_slope_bracket() raises:
    # every shot at g0 = ln(3)/7e5 with one failure in four: a g0 = ln 3, so a = 7e5 exactly.
    # 7e5 lies inside the documented |a| <= 1e6 limit; doubling from 1 used to jump over it to 2^20.
    var g0 = log(3.0) / 7.0e5
    var g: List[Float64] = [g0, g0, g0, g0]
    var y: List[Float64] = [1.0, 0.0, 0.0, 0.0]
    var r = fit_gap_slope(g, y)
    _close(r.a, 7.0e5, 1e-3, "large slope: a = 7e5")
    # mirror: three failures in four at g0 gives a = -7e5
    var y2: List[Float64] = [1.0, 1.0, 1.0, 0.0]
    var r2 = fit_gap_slope(g, y2)
    _close(r2.a, -7.0e5, 1e-3, "large negative slope: a = -7e5")
    # a = 2e6 is beyond the limit and is still refused
    var g3 = log(3.0) / 2.0e6
    var g4: List[Float64] = [g3, g3, g3, g3]
    var m = _fit_refusal(g4, y)
    assert_true("QM-E744" in m and "above" in m, "beyond limit: " + m)


def test_gate_tiny_slope_refused() raises:
    # 2 / a overflows to +inf for a = 1e-308: tau* must not be returned as inf
    var m = _gate_refusal(2e-3, 1e-3, 0.25, 1e-308)
    assert_true("QM-E744" in m and "not finite" in m, "tiny a: " + m)


def test_deferred_limit_near_overflow() raises:
    # 2 sinh(709.5) = 1.3549863193146328e+308 (Python math.sinh); still finite up to ln(largest double)
    var v = deferred_fraction_limit(1419.0, 1.0)
    assert_true(abs(v / 1.3549863193146328e+308 - 1.0) <= 1e-12, "2 sinh(709.5): got " + String(v))
    assert_true(isinf(deferred_fraction_limit(1420.0, 1.0)), "2 sinh(710) overflows to +inf")


def main() raises:
    test_fit_two_gaps()
    test_fit_single_gap()
    test_fit_negative_slope()
    test_fit_overflow_bin()
    test_fit_zero_gaps()
    test_fit_fractional_law()
    test_fit_sampled()
    test_fit_large_gap_stable()
    test_fit_refusals()
    test_residual_risk_hand()
    test_residual_risk_refusals()
    test_limits()
    test_gate_threshold()
    test_gate_refusals()
    test_fit_huge_gap_information()
    test_fit_large_slope_bracket()
    test_gate_tiny_slope_refused()
    test_deferred_limit_near_overflow()
    print("test_qec_gap_calibration OK")
