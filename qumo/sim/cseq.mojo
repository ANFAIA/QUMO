"""Anytime-valid confidence sequences and adaptive stopping for shot estimates.

Source: O. Hart, C. Cirstoiu, "Efficient estimation and verification of quantum properties by
stopping early", arXiv:2612.06471 (https://arxiv.org/abs/2612.06471), Theorem 4 / Eq. (9) (the
empirical-Bernstein confidence sequence, which the paper takes from Waudby-Smith et al.,
Theorem 2), Eq. (20) (the accuracy-targeted plug-in), Sec. III.2 (the stopping rule) and
Eq. (4) (the fixed-shot Hoeffding count it is compared with).

For i.i.d. X_1, X_2, ... in [0, 1] with mean mu, a predictable lambda_i in (0, 1) and
u_0 = 0, u_t = mean(X_1..X_t):

    C_t = [ sum lambda_i X_i / sum lambda_i  +/-  (log(2/delta) + sum v_i psi(lambda_i)) / sum lambda_i ]
    v_i = (X_i - u_{i-1})^2,   psi(l) = -log(1 - l) - l

    P(mu in C_t for EVERY t >= 1) >= 1 - delta.

Because the guarantee holds for all t at once, it holds at any data-dependent stopping
time: stop at the first t with |C_t| <= 2 eps and the midpoint is within eps of mu with
probability >= 1 - delta. The running intersection of C_1..C_t (and [0, 1]) is also a
(1 - delta) sequence; `EBConfidenceSequence` reports that, so the width never grows.
lambda_t = min(c, eps / (eps + V_{t-1})), V_n = (1/4 + S_n) / (n + 1), S_n = sum (X_i - mean_n)^2
(Eq. 20, absolute accuracy; c = 1/2 by default, the paper uses 1/2 or 1/4).

Scope and limits:
  * The guarantee needs independent, identically distributed samples (a martingale
    condition in the source; i.i.d. shots of a fixed circuit satisfy it) bounded in the
    stated range. A sampler that returns shots in a sorted order breaks this; the
    observable estimator below shuffles every batch, which is exact for i.i.d. shots.
  * Only the absolute-accuracy plug-in of Eq. (20) is implemented. Relative accuracy,
    the Hoeffding/Bernstein mixture rule T_M and grouped energy estimation (Eq. 31) of
    the paper are not.
  * `adaptive_expectation` takes an observable whose terms all commute qubit-wise (one
    measurement setting); anything else is refused with QM-E913, not split silently.
  * If `max_shots` runs out first the run is reported as not stopped; the interval
    returned is still valid at level 1 - delta, it is just wider than 2 eps.

The module imports only `qumo.ir`, `qumo.core.rng` and `qumo.sim.qwc` / `runner`.
"""

from std.math import log, log1p, ceil, isnan, isinf

from qumo.core.rng import Rng
from qumo.ir.circuit import Circuit
from qumo.ir.pauli import PauliSum
from qumo.sim.runner import SampleResult
from qumo.sim.qwc import qwc_setting, pop_parity, MAX_ESTIMATOR_SHOTS


def _bad(name: String, value: Float64, want: String) raises:
    raise Error("QM-E913: argument '" + name + "' = " + String(value) + " is out of range. Hint: " + want + ".")


def eb_psi(lam: Float64) -> Float64:
    """psi(l) = -log(1 - l) - l of Eq. (9)."""
    return -log1p(-lam) - lam


def hoeffding_shots(eps: Float64, delta: Float64, value_range: Float64 = 1.0) raises -> Int:
    """Fixed-shot count of Eq. (4): n = ceil(R^2 log(2/delta) / (2 eps^2)), the number of
    shots for which the Hoeffding interval mean +/- eps has coverage >= 1 - delta."""
    if not (eps > 0.0) or isinf(eps):
        _bad("eps", eps, "pass a finite half-width > 0")
    if not (delta > 0.0 and delta < 1.0):
        _bad("delta", delta, "pass a miscoverage level in (0, 1)")
    if not (value_range > 0.0) or isinf(value_range):
        _bad("value_range", value_range, "pass the finite width b - a > 0 of the value range")
    return Int(ceil(value_range * value_range * log(2.0 / delta) / (2.0 * eps * eps)))


struct EBConfidenceSequence(Copyable, Movable):
    """Empirical-Bernstein confidence sequence for the mean of i.i.d. values in [0, 1]
    (arXiv:2612.06471 Eq. 9 with the plug-in of Eq. 20). `update(x)` adds one sample;
    `lower()` / `upper()` are the running intersection, valid simultaneously for every t."""

    var delta: Float64
    var eps: Float64
    var c: Float64
    var n: Int
    var sum_x: Float64
    var sum_x2: Float64
    var sum_l: Float64
    var sum_lx: Float64
    var sum_vpsi: Float64
    var lo: Float64
    var hi: Float64

    def __init__(out self, eps: Float64, delta: Float64, c: Float64 = 0.5) raises:
        """`eps` is the target half-width (on the [0, 1] scale), `delta` the miscoverage,
        `c` the cap on lambda (0 < c < 1)."""
        if not (eps > 0.0 and eps < 0.5):
            _bad("eps", eps, "pass a target half-width in (0, 0.5) on the [0, 1] scale")
        if not (delta > 0.0 and delta < 1.0):
            _bad("delta", delta, "pass a miscoverage level in (0, 1)")
        if not (c > 0.0 and c < 1.0):
            _bad("c", c, "pass a lambda cap in (0, 1); the paper uses 1/2 or 1/4")
        self.delta = delta
        self.eps = eps
        self.c = c
        self.n = 0
        self.sum_x = 0.0
        self.sum_x2 = 0.0
        self.sum_l = 0.0
        self.sum_lx = 0.0
        self.sum_vpsi = 0.0
        self.lo = 0.0
        self.hi = 1.0

    def next_lambda(self) -> Float64:
        """lambda_{n+1} = min(c, eps / (eps + V_n)): uses only the first n samples."""
        var nf = Float64(self.n)
        var s = 0.0
        if self.n > 0:
            s = max(0.0, self.sum_x2 - self.sum_x * self.sum_x / nf)
        var v = (0.25 + s) / (nf + 1.0)
        return min(self.c, self.eps / (self.eps + v))

    def mean(self) -> Float64:
        """u_n, the plain running mean (u_0 = 0)."""
        return self.sum_x / Float64(self.n) if self.n > 0 else 0.0

    def update(mut self, x: Float64) raises:
        if isnan(x) or x < 0.0 or x > 1.0:
            _bad("x", x, "samples must lie in [0, 1]; map a value y in [a, b] to (y - a) / (b - a)")
        var lam = self.next_lambda()
        var u_prev = self.mean()
        var d = x - u_prev
        self.sum_vpsi += d * d * eb_psi(lam)
        self.sum_l += lam
        self.sum_lx += lam * x
        self.n += 1
        self.sum_x += x
        self.sum_x2 += x * x
        var centre = self.sum_lx / self.sum_l
        var rad = (log(2.0 / self.delta) + self.sum_vpsi) / self.sum_l
        self.lo = max(self.lo, centre - rad)
        self.hi = min(self.hi, centre + rad)
        if self.lo > self.hi:  # possible only on the delta-probability miss event
            var m = 0.5 * (self.lo + self.hi)
            self.lo = m
            self.hi = m

    def raw_interval(self) -> Tuple[Float64, Float64]:
        """C_n of Eq. (9) itself, without the running intersection."""
        var centre = self.sum_lx / self.sum_l
        var rad = (log(2.0 / self.delta) + self.sum_vpsi) / self.sum_l
        return (centre - rad, centre + rad)

    def lower(self) -> Float64:
        return self.lo

    def upper(self) -> Float64:
        return self.hi

    def width(self) -> Float64:
        return self.hi - self.lo

    def midpoint(self) -> Float64:
        return 0.5 * (self.lo + self.hi)

    def reached(self) -> Bool:
        """Stopping rule of Sec. III.2: |C_t| <= 2 eps."""
        return self.n > 0 and self.width() <= 2.0 * self.eps


@fieldwise_init
struct AdaptiveEstimate(Copyable, Movable, Writable):
    var value: Float64  # midpoint, observable units
    var lower: Float64
    var upper: Float64
    var shots_used: Int  # shots fed to the sequence (the stopping time)
    var shots_sampled: Int  # shots drawn from the sampler (>= used: whole batches)
    var stopped: Bool  # False: max_shots reached first

    def write_to(self, mut w: Some[Writer]):
        w.write("AdaptiveEstimate(value=", self.value, ", [", self.lower, ", ", self.upper, "], shots_used=",
                self.shots_used, ", stopped=", self.stopped, ")")


def adaptive_expectation[S: def(Circuit, Int, UInt64) raises -> SampleResult](
    run: S, circuit: Circuit, h: PauliSum, eps: Float64, delta: Float64,
    batch: Int = 256, max_shots: Int = 1_000_000, seed: UInt64 = 1234, c: Float64 = 0.5,
) raises -> AdaptiveEstimate:
    """<h> to within +/- eps with probability >= 1 - delta, stopping as soon as the
    empirical-Bernstein sequence is 2 eps wide (arXiv:2612.06471). Every term of `h` must
    commute qubit-wise (one setting). The per-shot value sum_k c_k (+/-1) lies in
    [id - L, id + L], L = sum |c_k| over non-identity terms, and is mapped to [0, 1].
    Shots come from `run(setting, batch, seed + k)` (the caller's sampler: noise, device)
    and each batch is shuffled before it is fed one shot at a time."""
    if batch < 1 or batch > MAX_ESTIMATOR_SHOTS:
        _bad("batch", Float64(batch), "pass 1 <= batch <= " + String(MAX_ESTIMATOR_SHOTS))
    if max_shots < 1 or max_shots > MAX_ESTIMATOR_SHOTS:
        _bad("max_shots", Float64(max_shots), "pass 1 <= max_shots <= " + String(MAX_ESTIMATOR_SHOTS))
    var groups = h.group_qwc()
    var supports = List[Int]()
    var weights = List[Float64]()
    var ident = 0.0
    var l1 = 0.0
    for t in h.terms:
        var sup = Int(t.x | t.z)
        if sup == 0:
            ident += t.coeff
        else:
            supports.append(sup)
            weights.append(t.coeff)
            l1 += abs(t.coeff)
    if l1 == 0.0:
        return AdaptiveEstimate(ident, ident, ident, 0, 0, True)
    var ngroups = 0
    var gsel = 0
    for gi in range(len(groups)):
        var has = False
        for ti in groups[gi]:
            if (h.terms[ti].x | h.terms[ti].z) != 0:
                has = True
        if has:
            ngroups += 1
            gsel = gi
    if ngroups != 1:
        raise Error("QM-E913: adaptive_expectation needs an observable measured in one setting; this one has " + String(ngroups) + " qubit-wise commuting groups. Hint: estimate each group with its own call and split delta between them (union bound), or use qwc_estimate.")
    var range_ = 2.0 * l1
    var cs = EBConfidenceSequence(eps / range_, delta, c)
    var base = 0
    var setting = qwc_setting(circuit, h, groups[gsel], base)
    var rng = Rng(seed ^ 0x9E3779B97F4A7C15)
    var sampled = 0
    var k = 0
    while sampled < max_shots and not cs.reached():
        var take = min(batch, max_shots - sampled)
        var res = run(setting, take, seed + UInt64(k) * 1000003)
        k += 1
        sampled += take
        var mem = res.memory.copy()
        for i in range(len(mem) - 1, 0, -1):  # Fisher-Yates: samplers may sort shots
            var j = rng.below(i + 1)
            var tmp = mem[i]
            mem[i] = mem[j]
            mem[j] = tmp
        for o in mem:
            var bits = o >> base
            var v = 0.0
            for q in range(len(supports)):
                v += -weights[q] if pop_parity(bits & supports[q]) else weights[q]
            cs.update(min(1.0, max(0.0, (v + l1) / range_)))
            if cs.reached():
                break
    var lo = ident - l1 + range_ * cs.lower()
    var hi = ident - l1 + range_ * cs.upper()
    return AdaptiveEstimate(0.5 * (lo + hi), lo, hi, cs.n, sampled, cs.reached())
