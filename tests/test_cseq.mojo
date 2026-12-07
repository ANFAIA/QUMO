"""Tests for qumo.sim.cseq (empirical-Bernstein confidence sequence, arXiv:2612.06471).

Oracles are independent of the module: known means of the simulated distributions, a
direct O(t^2) re-evaluation of Eq. (9) written here, and a density matrix for <h>."""

from std.math import log, log1p, sqrt
from std.testing import assert_true, assert_equal
from qumo.core.rng import Rng
from qumo.ir.circuit import Circuit
from qumo.ir.pauli import PauliSum, parse_pauli_sum
from qumo.sim.runner import SampleResult
from qumo.sim.density import density_evolve, sample_density
from qumo.sim.cseq import EBConfidenceSequence, adaptive_expectation, hoeffding_shots


def expect_code(code: String, err: Error) raises:
    assert_true(String(err).startswith(code), "expected " + code + ", got " + String(err))


def slack(delta: Float64, runs: Int) -> Float64:
    """Three binomial standard deviations of a miss rate at the nominal level."""
    return 3.0 * sqrt(delta * (1.0 - delta) / Float64(runs))


def test_formula_matches_direct_evaluation() raises:
    # Re-evaluate Eq. (9) + Eq. (20) from the raw samples at every t.
    var rng = Rng(11)
    var eps = 0.05
    var delta = 0.1
    var cs = EBConfidenceSequence(eps, delta, 0.5)
    var xs = List[Float64]()
    for t in range(1, 60):
        var x = rng.uniform() ** 2
        cs.update(x)
        xs.append(x)
        var sl = 0.0
        var slx = 0.0
        var svp = 0.0
        for i in range(t):
            # predictable quantities from xs[0..i-1]
            var m = 0.0
            for j in range(i):
                m += xs[j]
            var u = m / Float64(i) if i > 0 else 0.0
            var s = 0.0
            for j in range(i):
                s += (xs[j] - u) ** 2
            var v_hat = (0.25 + s) / Float64(i + 1)
            var lam = min(0.5, eps / (eps + v_hat))
            sl += lam
            slx += lam * xs[i]
            svp += (xs[i] - u) ** 2 * (-log(1.0 - lam) - lam)
        var lo = slx / sl - (log(2.0 / delta) + svp) / sl
        var hi = slx / sl + (log(2.0 / delta) + svp) / sl
        var r = cs.raw_interval()
        assert_true(abs(r[0] - lo) < 1e-10 and abs(r[1] - hi) < 1e-10, "Eq. 9 mismatch at t=" + String(t))


def test_monotone_shrinking() raises:
    var rng = Rng(3)
    var cs = EBConfidenceSequence(0.02, 0.05)
    var plo = 0.0
    var phi = 1.0
    for _ in range(5000):
        cs.update(1.0 if rng.uniform() < 0.3 else 0.0)
        assert_true(cs.lower() >= plo and cs.upper() <= phi, "interval grew")
        assert_true(cs.lower() <= cs.upper())
        plo = cs.lower()
        phi = cs.upper()
    assert_true(cs.width() < 0.1, "did not shrink: " + String(cs.width()))


def test_coverage_width_stopping() raises:
    # Stop at |C_t| <= 2 eps; the stopped interval must contain the true mean.
    var delta = 0.1
    var runs = 1000
    var eps = 0.05
    var ps: List[Float64] = [0.5, 0.1]
    for kind in range(3):
        var misses = 0
        var total_t = 0
        var mu = ps[kind] if kind < 2 else 1.0 / 3.0  # kind 2: U^2, U uniform
        for r in range(runs):
            var rng = Rng(UInt64(1000 * kind + r + 1))
            var cs = EBConfidenceSequence(eps, delta)
            while not cs.reached():
                var x: Float64
                if kind < 2:
                    x = 1.0 if rng.uniform() < mu else 0.0
                else:
                    x = rng.uniform() ** 2
                cs.update(x)
            total_t += cs.n
            if mu < cs.lower() or mu > cs.upper() or abs(cs.midpoint() - mu) > eps:
                misses += 1
        var rate = Float64(misses) / Float64(runs)
        print("width stop kind", kind, "miss rate", rate, "mean T", Float64(total_t) / Float64(runs),
              "Hoeffding n", hoeffding_shots(eps, delta))
        assert_true(rate <= delta + slack(delta, runs), "under-coverage " + String(rate))
        assert_true(Float64(total_t) / Float64(runs) < Float64(hoeffding_shots(eps, delta)))


def test_optional_stopping_naive_fails_cs_holds() raises:
    # Adversarial optional stopping: keep sampling (t <= N) until the interval excludes
    # the true mean. A fixed-n normal interval re-checked after every shot stops there
    # far more often than delta; the confidence sequence must not.
    var delta = 0.1
    var z = 1.6448536269514722  # two-sided 90% normal quantile
    var runs = 400
    var nmax = 2000
    var p = 0.5
    var naive_miss = 0
    var cs_miss = 0
    for r in range(runs):
        var rng = Rng(UInt64(77 + r))
        var cs = EBConfidenceSequence(0.01, delta)
        var s = 0.0
        var naive_hit = False
        var cs_hit = False
        for t in range(1, nmax + 1):
            var x = 1.0 if rng.uniform() < p else 0.0
            s += x
            cs.update(x)
            if t >= 10 and not naive_hit:
                var m = s / Float64(t)
                var half = z * sqrt(max(m * (1.0 - m), 1e-12) / Float64(t))
                if p < m - half or p > m + half:
                    naive_hit = True
            if not cs_hit and (p < cs.lower() or p > cs.upper()):
                cs_hit = True
        if naive_hit:
            naive_miss += 1
        if cs_hit:
            cs_miss += 1
    var nr = Float64(naive_miss) / Float64(runs)
    var cr = Float64(cs_miss) / Float64(runs)
    print("optional stopping: naive miss", nr, "CS miss", cr)
    assert_true(cr <= delta + slack(delta, runs), "CS under-covers " + String(cr))
    assert_true(nr > delta + slack(delta, runs), "naive interval should under-cover, got " + String(nr))


def run_density(c: Circuit, shots: Int, seed: UInt64) raises -> SampleResult:
    return sample_density(c, shots, seed)


def test_adaptive_expectation_noisy() raises:
    var c = Circuit(2)
    c.ry(0.4, 0)
    c.cx(0, 1)
    c.depolarize2(0.05, 0, 1)
    var h = parse_pauli_sum("0.5 * Z0 Z1 + 0.25 * Z0 + 0.1")
    var exact = density_evolve(c).expectation(h)
    var eps = 0.03
    var delta = 0.1
    var runs = 150
    var misses = 0
    for r in range(runs):
        var est = adaptive_expectation(run_density, c, h, eps, delta, seed=UInt64(r * 7 + 1))
        assert_true(est.stopped)
        assert_true(est.upper - est.lower <= 2.0 * eps + 1e-12)
        if abs(est.value - exact) > eps:
            misses += 1
    var rate = Float64(misses) / Float64(runs)
    print("adaptive <h> miss rate", rate)
    assert_true(rate <= delta + slack(delta, runs))


def test_refusals() raises:
    try:
        _ = EBConfidenceSequence(0.0, 0.05)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    try:
        _ = EBConfidenceSequence(0.05, 1.0)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    try:
        _ = EBConfidenceSequence(0.05, 0.05, 1.0)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    var cs = EBConfidenceSequence(0.05, 0.05)
    try:
        cs.update(1.5)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    try:
        _ = hoeffding_shots(0.0, 0.05)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    var c = Circuit(2)
    c.h(0)
    var h = parse_pauli_sum("Z0 + X0")  # two settings
    try:
        _ = adaptive_expectation(run_density, c, h, 0.05, 0.05)
        assert_true(False)
    except e:
        expect_code("QM-E913", e)
    assert_equal(hoeffding_shots(0.05, 0.05, 2.0), 2952)  # 4 ln 40 / 0.005 = 2951.1


def main() raises:
    test_formula_matches_direct_evaluation()
    test_monotone_shrinking()
    test_coverage_width_stopping()
    test_optional_stopping_naive_fails_cs_holds()
    test_adaptive_expectation_noisy()
    test_refusals()
    print("test_cseq: OK")
