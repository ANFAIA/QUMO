"""Calibration of the complementary gap: slope fit, residual risk and gate threshold.

Pure functions on lists of gaps (nats) and failure outcomes; they run no decoder. The source is
T. Chen, Y. Deng, F. Chen, "Nishimori-Calibrated Decoding Cascades for Topological Quantum Codes",
arXiv:2612.20553 (v1, not peer reviewed), main text Eq. 1, 4, 5 and Supplemental Material
Eq. S3, S7, S8, S11:

* Calibration law (Eq. 1 / S3): Pr(fail | g) = 1 / (1 + e^(a g)). a = 1 is the Nishimori value
  (the gap behaves like the exact posterior log-odds); a < 1 means the gap overstates confidence,
  a > 1 that it understates it. For a matching gap the law is empirical, not exact.
* `fit_gap_slope(gaps, fail, g_max = 12)`: one-parameter logistic maximum likelihood for a.
  Shots with gap >= g_max are the overflow bin and are left out (the paper's Table S1 fits
  exclude g >= 12); +inf gaps (a class with no correction) are always in that bin. Zero gaps
  (ties) are kept and counted in `n_used`, but carry no information on a. `fail` holds 0/1
  outcomes or failure probabilities in [0, 1]. The fit refuses data whose maximum-likelihood a is
  infinite: no failure (or no success) at a positive gap below g_max. A negative a is returned,
  not refused. `se` is the Wald standard error 1/sqrt(Fisher information) for independent 0/1
  outcomes (the paper reports 95% profile-likelihood intervals instead).
* `residual_risk(gaps, tau, a = 1)` (Eq. S8): (1/N) sum over shots with g_i >= tau of
  1/(1 + e^(a g_i)), N = len(gaps) (every shot, deferred and overflow included). Under the
  calibration law its mean is the probability that a shot is accepted (g >= tau) and wrong.
* `gate_threshold(p_fast, p_slow, eta, a = 1)` (Eq. 5 / S11): the threshold that sets the
  committed fast-decoder error to eta * p_slow in the fixed-threshold limit,
  tau* = (2/a) ln(p_fast / (eta p_slow)), and the deferred fraction there,
  U(tau*) = p_fast (r - 1/r) with r = p_fast / (eta p_slow). When r <= 1 no gate is needed
  (tau = 0, deferred = 0, needs_gate = False). U(tau*) is not clamped to 1: the formula holds
  only where the deferred fraction is small.
* `deferred_fraction_limit(tau, a = 1)` = 2 sinh(a tau / 2) and `residual_limit(tau, a = 1)` =
  e^(-a tau / 2) (Eq. 4 / S7): the limits of U(tau) / P_c and E_res(tau) / P_c for a fixed tau as
  the variance of the gap distribution grows with d. They are asymptotic: at small d the measured
  ratios differ (the paper's Table S1 and S2).

Gaps are compared with tau and g_max in floating point (accepted means g >= tau). Error code
QM-E744 (bad input, unbounded slope, fit that does not converge).
"""

from std.math import exp, inf, log, sinh, sqrt, isnan, isinf

comptime _MAX_STEPS = 200  # safeguarded Newton steps in fit_gap_slope
comptime _A_LIMIT = 1.0e6  # |a| beyond which the slope is reported as unbounded


@fieldwise_init
struct GapSlope(ImplicitlyCopyable, Writable):
    """Maximum-likelihood calibration slope of a gap (see fit_gap_slope)."""

    var a: Float64  # fitted slope (1/nats); 1 = Nishimori-calibrated, < 1 overconfident, > 1 conservative
    var se: Float64  # Wald standard error 1/sqrt(Fisher information) at a (+inf if the information is 0)
    var n_used: Int  # shots with gap < g_max (zero gaps included)
    var n_excluded: Int  # shots in the overflow bin (gap >= g_max; +inf gaps are always here)
    var iterations: Int  # safeguarded Newton steps taken (0 if a = 1 solves the score equation exactly)

    def write_to(self, mut w: Some[Writer]):
        w.write(
            "GapSlope(a=", self.a, ", se=", self.se, ", n_used=", self.n_used,
            ", n_excluded=", self.n_excluded, ", iterations=", self.iterations, ")",
        )


@fieldwise_init
struct GateThreshold(ImplicitlyCopyable, Writable):
    """Risk-budget gate threshold in the fixed-threshold limit (see gate_threshold)."""

    var tau: Float64  # tau* = (2/a) ln(ratio) in nats; 0 when ratio <= 1
    var deferred: Float64  # U(tau*) = p_fast (ratio - 1/ratio): small-P formula value, NOT a clamped fraction (can exceed 1; meaningful only when << 1); 0 when ratio <= 1
    var ratio: Float64  # p_fast / (eta p_slow)
    var needs_gate: Bool  # ratio > 1

    def write_to(self, mut w: Some[Writer]):
        w.write(
            "GateThreshold(tau=", self.tau, ", deferred=", self.deferred, ", ratio=", self.ratio,
            ", needs_gate=", self.needs_gate, ")",
        )


def _fail_prob(x: Float64) -> Float64:
    """1 / (1 + e^x) without overflow (x = a g)."""
    if x >= 0.0:
        var t = exp(-x)
        return t / (1.0 + t)
    return 1.0 / (1.0 + exp(x))


def _fail_var(x: Float64) -> Float64:
    """p (1 - p) for p = 1 / (1 + e^x), without overflow."""
    var t = exp(-abs(x))
    return t / ((1.0 + t) * (1.0 + t))


def _score(g: List[Float64], y: List[Float64], a: Float64) -> Float64:
    """d(log-likelihood)/da = sum g (p - y); decreasing in a."""
    var s = 0.0
    for j in range(len(g)):
        s += g[j] * (_fail_prob(a * g[j]) - y[j])
    return s


def _info_term(g: Float64, v: Float64) -> Float64:
    """g^2 v for v = p (1 - p) >= 0, computed as (g sqrt(v))^2 so that g^2 cannot overflow
    and a zero variance factor contributes 0 even when g is huge (not inf * 0 = NaN)."""
    if v == 0.0:
        return 0.0
    var w = g * sqrt(v)
    return w * w


def _check_slope(a: Float64, who: String) raises:
    if isnan(a) or isinf(a) or a <= 0.0:
        raise Error(
            "QM-E744: " + who + ": slope a = " + String(a) + " must be finite and > 0."
            + " Hint: a is the local boundary slope near g = 0 (paper a_loc); fit_gap_slope gives the global slope, a stand-in. 1.0 is the Nishimori value."
        )


def _check_tau(tau: Float64, who: String) raises:
    if isnan(tau) or isinf(tau) or tau < 0.0:
        raise Error(
            "QM-E744: " + who + ": threshold tau = " + String(tau) + " must be finite and >= 0."
            + " Hint: tau is a gap in nats; a shot is accepted when its gap is >= tau."
        )


def fit_gap_slope(gaps: List[Float64], fail: List[Float64], g_max: Float64 = 12.0) raises -> GapSlope:
    """Maximum-likelihood a of Pr(fail | g) = 1 / (1 + e^(a g)) over the shots with gap < g_max.

    `gaps` are complementary gaps in nats (>= 0, +inf allowed), `fail` one value per gap: a 0/1
    outcome or a failure probability in [0, 1]. Shots with gap >= g_max (the overflow bin, +inf
    gaps included) are left out; g_max may be +inf. Safeguarded Newton on the score
    sum g (p(a g) - fail), which is decreasing in a, inside a bracket found by doubling from a = 1.
    Raises QM-E744 for empty or unequal lists, a NaN or negative gap, a failure value outside
    [0, 1], g_max NaN or <= 0, every shot in the overflow bin, no failure or no success at a
    positive gap below g_max (the maximum-likelihood a is +inf or -inf), |a| above 1e6, or no
    convergence in 200 steps. The iteration stops when the step or the bracket is at most
    1e-12 * max(1, |a|): an absolute 1e-12 for |a| < 1, relative to |a| above 1."""
    var n = len(gaps)
    if n == 0 or len(fail) != n:
        raise Error(
            "QM-E744: fit_gap_slope needs at least one shot and one failure value per gap (got "
            + String(n) + " gaps and " + String(len(fail)) + " failure values). Hint: pass lists of equal, nonzero length."
        )
    if isnan(g_max) or g_max <= 0.0:
        raise Error(
            "QM-E744: fit_gap_slope: g_max = " + String(g_max) + " must be > 0."
            + " Hint: 12.0 is the paper's overflow bin; +inf keeps every finite gap."
        )
    for i in range(n):
        if isnan(gaps[i]) or gaps[i] < 0.0:
            raise Error(
                "QM-E744: fit_gap_slope: gap " + String(i) + " is " + String(gaps[i]) + ", not >= 0."
                + " Hint: pass |W1 - W0| (GapResult.gap); +inf is allowed and falls in the overflow bin."
            )
        if isnan(fail[i]) or fail[i] < 0.0 or fail[i] > 1.0:
            raise Error(
                "QM-E744: fit_gap_slope: failure value " + String(i) + " is " + String(fail[i])
                + ", outside [0, 1]. Hint: pass 0/1 outcomes or failure probabilities."
            )
    var ug = List[Float64]()
    var uy = List[Float64]()
    var sp = 0.0  # sum g * fail over used shots
    var sn = 0.0  # sum g * (1 - fail) over used shots
    for i in range(n):
        if gaps[i] < g_max:
            ug.append(gaps[i])
            uy.append(fail[i])
            sp += gaps[i] * fail[i]
            sn += gaps[i] * (1.0 - fail[i])
    var m = len(ug)
    if m == 0:
        raise Error(
            "QM-E744: fit_gap_slope: all " + String(n) + " shots are in the overflow bin (gap >= g_max = "
            + String(g_max) + "). Hint: raise g_max, or collect shots with smaller gaps."
        )
    if sp == 0.0:
        raise Error(
            "QM-E744: fit_gap_slope: no failure at a positive gap below g_max among " + String(m)
            + " shots, so the likelihood grows without bound as a -> +inf. Hint: collect more shots (more failures)."
        )
    if sn == 0.0:
        raise Error(
            "QM-E744: fit_gap_slope: every shot with a positive gap below g_max failed (" + String(m)
            + " shots), so the likelihood grows without bound as a -> -inf. Hint: check the failure labels."
        )
    # bracket [lo, hi] with score(lo) >= 0 >= score(hi), starting from a = 1
    var lo = 1.0
    var hi = 1.0
    var s1 = _score(ug, uy, 1.0)
    if s1 > 0.0:
        hi = 2.0
        while _score(ug, uy, hi) > 0.0:
            lo = hi
            if lo >= _A_LIMIT:
                raise Error(
                    "QM-E744: fit_gap_slope: the slope is above " + String(_A_LIMIT)
                    + ". Hint: the gaps are far too small for their failure rate; check their units (nats)."
                )
            hi = min(2.0 * hi, _A_LIMIT)
    elif s1 < 0.0:
        lo = 0.0
        var width = 1.0
        while _score(ug, uy, lo) < 0.0:
            hi = lo
            if lo <= -_A_LIMIT:
                raise Error(
                    "QM-E744: fit_gap_slope: the slope is below " + String(-_A_LIMIT)
                    + ". Hint: failures grow with the gap; check the failure labels."
                )
            lo = max(lo - width, -_A_LIMIT)
            width = 2.0 * width
    var a = 1.0
    var iters = 0
    var converged = s1 == 0.0
    if not converged:
        a = 0.5 * (lo + hi)
    while not converged and iters < _MAX_STEPS:
        iters += 1
        var score = 0.0
        var info = 0.0
        for j in range(m):
            var x = a * ug[j]
            score += ug[j] * (_fail_prob(x) - uy[j])
            info += _info_term(ug[j], _fail_var(x))
        if score == 0.0:
            converged = True
            break
        if score > 0.0:
            lo = a
        else:
            hi = a
        var a_new = 0.5 * (lo + hi)
        if info > 0.0:
            var cand = a + score / info
            if cand > lo and cand < hi:
                a_new = cand
        var tol = 1e-12 * max(1.0, abs(a_new))
        if abs(a_new - a) <= tol or hi - lo <= tol:
            a = a_new
            converged = True
            break
        a = a_new
    if not converged:
        raise Error(
            "QM-E744: fit_gap_slope did not converge in " + String(_MAX_STEPS)
            + " steps. Hint: report the data; check for gaps that span many orders of magnitude."
        )
    var info_end = 0.0
    for j in range(m):
        info_end += _info_term(ug[j], _fail_var(a * ug[j]))
    var se = 1.0 / sqrt(info_end) if info_end > 0.0 else inf[DType.float64]()
    return GapSlope(a, se, m, n - m, iters)


def residual_risk(gaps: List[Float64], tau: Float64, a: Float64 = 1.0) raises -> Float64:
    """Eq. S8: (1/N) sum over shots with gap >= tau of 1 / (1 + e^(a gap)), N = len(gaps).
    +inf gaps count in N and add 0. Raises QM-E744 for no shots, a NaN or negative gap, tau NaN,
    infinite or < 0, or a NaN, infinite or non-positive a."""
    var n = len(gaps)
    if n == 0:
        raise Error("QM-E744: residual_risk needs at least one shot. Hint: pass the gaps of every decoded shot.")
    _check_tau(tau, "residual_risk")
    _check_slope(a, "residual_risk")
    var tot = 0.0
    for i in range(n):
        var g = gaps[i]
        if isnan(g) or g < 0.0:
            raise Error(
                "QM-E744: residual_risk: gap " + String(i) + " is " + String(g) + ", not >= 0."
                + " Hint: pass |W1 - W0| (GapResult.gap); +inf is allowed."
            )
        if g >= tau:
            tot += _fail_prob(a * g)
    return tot / Float64(n)


def gate_threshold(p_fast: Float64, p_slow: Float64, eta: Float64, a: Float64 = 1.0) raises -> GateThreshold:
    """Eq. 5 / S11: tau* = (2/a) ln(r) and U(tau*) = p_fast (r - 1/r), r = p_fast / (eta p_slow).
    r <= 1 gives tau = 0, deferred = 0, needs_gate = False. Raises QM-E744 for p_fast or p_slow
    outside (0, 1], eta NaN, infinite or <= 0, a NaN, infinite or <= 0, a ratio that overflows, or
    a tau* that is not finite (a so small that 2/a overflows).

    The paper's Eq. 5 uses the local boundary slope near g = 0 (a_loc, SM S1.2). QUMO fits only
    the global slope (fit_gap_slope); passing that global a is a stand-in, as the paper's Table S1
    "lin." column does.

    U(tau*) is the small-P formula value, not a fraction: it is not clamped and can exceed 1 (for
    example p_fast = 0.5, eta = 0.25, p_slow = 1e-3 gives about 1000). It is meaningful only when
    it is much less than 1."""
    if isnan(p_fast) or p_fast <= 0.0 or p_fast > 1.0 or isnan(p_slow) or p_slow <= 0.0 or p_slow > 1.0:
        raise Error(
            "QM-E744: gate_threshold: error rates p_fast = " + String(p_fast) + " and p_slow = " + String(p_slow)
            + " must be in (0, 1]. Hint: pass the logical error rates of the fast and the slow decoder."
        )
    if isnan(eta) or isinf(eta) or eta <= 0.0:
        raise Error(
            "QM-E744: gate_threshold: tolerance eta = " + String(eta) + " must be finite and > 0."
            + " Hint: eta is the committed fast error allowed, as a fraction of p_slow (the paper uses about 0.25)."
        )
    _check_slope(a, "gate_threshold")
    var ratio = p_fast / (eta * p_slow)
    if isinf(ratio) or isnan(ratio):
        raise Error(
            "QM-E744: gate_threshold: p_fast / (eta p_slow) overflows (eta p_slow = " + String(eta * p_slow)
            + "). Hint: eta and p_slow are too small to represent the ratio."
        )
    if ratio <= 1.0:
        return GateThreshold(0.0, 0.0, ratio, False)
    var tau_star = (2.0 / a) * log(ratio)
    if isinf(tau_star) or isnan(tau_star):
        raise Error(
            "QM-E744: gate_threshold: tau* = (2/a) ln(ratio) is not finite (a = " + String(a)
            + "). Hint: a is a slope in 1/nats; use a of order 1 (1.0 for a Nishimori-calibrated gap)."
        )
    return GateThreshold(tau_star, p_fast * (ratio - 1.0 / ratio), ratio, True)


def deferred_fraction_limit(tau: Float64, a: Float64 = 1.0) raises -> Float64:
    """Eq. 4 / S7: U(tau) / P_c -> 2 sinh(a tau / 2). a is the local boundary slope near g = 0
    (the paper's a_loc, SM S1.2); QUMO fits only the global slope (fit_gap_slope), and passing
    that global a is a stand-in, as the paper's Table S1 "lin." column does. +inf when the value
    overflows, i.e. a tau / 2 > ln(largest double) = 709.782712893384. Raises QM-E744 for tau NaN,
    infinite or < 0, or a bad a."""
    _check_tau(tau, "deferred_fraction_limit")
    _check_slope(a, "deferred_fraction_limit")
    var x = 0.5 * a * tau
    if x > 709.782712893384:
        return inf[DType.float64]()
    return 2.0 * sinh(x)


def residual_limit(tau: Float64, a: Float64 = 1.0) raises -> Float64:
    """Eq. 4 / S7: E_res(tau) / P_c -> e^(-a tau / 2). a is the local boundary slope near g = 0
    (the paper's a_loc, SM S1.2); QUMO fits only the global slope (fit_gap_slope), and passing
    that global a is a stand-in, as the paper's Table S1 "lin." column does. Raises QM-E744 for
    tau NaN, infinite or < 0, or a bad a."""
    _check_tau(tau, "residual_limit")
    _check_slope(a, "residual_limit")
    return exp(-0.5 * a * tau)
