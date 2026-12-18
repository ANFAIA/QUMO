"""Calibration of the complementary gap: logistic slope, residual risk and gate threshold, checked on an exact model.

Reproduces: Chen, Deng, Chen - Nishimori calibration slope of the gap (Eq. 1, S3), residual-risk estimate (S8), fixed-threshold limits (Eq. 4, S7) and risk-budget gate threshold (Eq. 5, S11)
Source: https://arxiv.org/abs/2612.20553
Framework: QUMO - https://github.com/ANFAIA/QUMO

A matching decoder's complementary gap g (nats) is calibrated when Pr(fail | g) = 1 / (1 + e^(a g))
with a = 1, the Nishimori value. qumo.qec.gap_calibration fits a by maximum likelihood
(overflow bin g >= 12 left out), estimates the residual risk E_res(tau) of committing every shot
with g >= tau from the gaps alone, and gives the paper's fixed-threshold limits and gate threshold.

Reference model: the d = 7 repetition code under independent bit flips (capacity noise) with
unequal p_q = 0.08 + 0.02 q. Each syndrome has exactly two error patterns, one per logical class,
so the exact log-likelihood ratio of the two classes is the gap and the law holds with a = 1
exactly. The class probabilities Z0(s), Z1(s) come from enumerating all 2^7 errors in this file;
nothing of the library computes them. GapDecoder is used once (part C) and is checked against
that enumeration, not the other way round.

What this example does not reproduce: any number of the paper. The paper fits a on surface codes
(a = 0.94 to 1.03 at d <= 9 for its shared-graph correlated gap, 0.81 to 0.90 for plain matching, Table S1),
measures U(tau)/P_c and E_res(tau)/P_c, and times a gap-gated cascade with a boundary cap and a
hypergraph slow decoder. QUMO has no correlated gap, no boundary cap, no cascade and no slow
decoder, so none of the accuracy, threshold or timing numbers is reproduced. The limits of
Eq. 4 / S7 are asymptotic (large variance of the gap distribution); the exact d = 7 ratios are
printed beside them and are not checked against them.

Checks:
- part A, exact: the class posterior of every syndrome equals 1/(1 + e^g) (the Nishimori law of this model);
- part A: fit_gap_slope on 20000 sampled shots with exact failure probabilities gives a = 1 to 1e-9 (the score equation is solved by a = 1);
- part A: fit_gap_slope on the same shots with 0/1 failures is within 5 standard errors of 1 (standard error from the exact Fisher information), and its own standard error agrees with it;
- part A: n_used equals the number of shots with g < 12 counted here;
- part B: residual_risk(tau) equals (1/N) times the sum of the exact posterior failure probabilities of the shots with g >= tau (tau = 2, 4), and is within 5 standard errors of the exact E_res(tau) from enumeration;
- part C: GapDecoder's gap equals the exact log-likelihood ratio on every sampled shot, and the slope fitted to its gaps equals the slope fitted to the exact gaps;
- part D: deferred_fraction_limit(4) = 2 sinh(2), residual_limit(4) = e^-2 and the paper's printed 7.25 and 0.135; gate_threshold reproduces the paper's quoted ranges tau* = 3.6 to 4.2 and 7.4 to 9.9.

Run: .venv/bin/mojo run -I . examples/error_correction/gap_calibration.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 180, "requires": [], "args": []}
"""

from std.math import exp, log, sqrt

from qumo.core.rng import Rng
from qumo.qec.dem import DetectorErrorModel, DemError
from qumo.qec.gap import GapDecoder
from qumo.qec.gap_calibration import (
    fit_gap_slope,
    residual_risk,
    gate_threshold,
    deferred_fraction_limit,
    residual_limit,
)
from qumo.testing.checks import CheckLog

comptime D = 7  # repetition code distance (data qubits)
comptime NS = 64  # syndromes, 2^(D-1)
comptime N_SHOTS = 20000


def _rep_capacity(ps: List[Float64]) -> DetectorErrorModel:
    """Repetition-code capacity: qubit q flips detectors q-1 and q (those in range); obs 0 is the qubit-0 logical."""
    var dem = DetectorErrorModel(D - 1, 1)
    for q in range(D):
        var dets = List[Int]()
        if q >= 1:
            dets.append(q - 1)
        if q <= D - 2:
            dets.append(q)
        var obs: UInt64 = 0
        if q == 0:
            obs = 1
        dem.errors.append(DemError(ps[q], dets^, obs))
    return dem^


def _syndrome(e: Int) -> Int:
    var s = 0
    for i in range(D - 1):
        s = s | ((((e >> i) & 1) ^ ((e >> (i + 1)) & 1)) << i)
    return s


def main() raises:
    var chk = CheckLog("error_correction/gap_calibration")
    var ps = List[Float64]()
    for q in range(D):
        ps.append(0.08 + 0.02 * Float64(q))

    # exact class probabilities Z[2 s + c] by enumeration of all 2^D errors
    var Z = List[Float64](length=2 * NS, fill=0.0)
    for e in range(1 << D):
        var pr = 1.0
        for q in range(D):
            if ((e >> q) & 1) == 1:
                pr *= ps[q]
            else:
                pr *= 1.0 - ps[q]
        Z[2 * _syndrome(e) + (e & 1)] += pr
    var gex = List[Float64](length=NS, fill=0.0)  # exact gap |ln(Z0 / Z1)|
    var qex = List[Float64](length=NS, fill=0.0)  # exact posterior failure probability of the ML class
    var ml = List[Int](length=NS, fill=0)  # ML class (0 on a tie, as GapDecoder)
    var p_c = 0.0
    var law = 0.0
    for s in range(NS):
        var z0 = Z[2 * s]
        var z1 = Z[2 * s + 1]
        gex[s] = abs(log(z0) - log(z1))
        qex[s] = min(z0, z1) / (z0 + z1)
        ml[s] = 0 if z0 >= z1 else 1
        p_c += min(z0, z1)
        law = max(law, abs(qex[s] - 1.0 / (1.0 + exp(gex[s]))))
    _ = chk.close("A exact posterior equals 1/(1+e^g) on every syndrome (max abs diff)", law, 0.0, 1e-12)

    # sampled shots
    var rng = Rng(2026)
    var syn = List[Int](capacity=N_SHOTS)
    var gaps = List[Float64](capacity=N_SHOTS)
    var fail_bin = List[Float64](capacity=N_SHOTS)
    var fail_prob = List[Float64](capacity=N_SHOTS)
    var n_below = 0
    var info_ref = 0.0  # Fisher information at a = 1 from the exact posteriors
    for _ in range(N_SHOTS):
        var e = 0
        for q in range(D):
            if rng.uniform() < ps[q]:
                e = e | (1 << q)
        var s = _syndrome(e)
        syn.append(s)
        gaps.append(gex[s])
        fail_bin.append(1.0 if (e & 1) != ml[s] else 0.0)
        fail_prob.append(qex[s])
        if gex[s] < 12.0:
            n_below += 1
            info_ref += gex[s] * gex[s] * qex[s] * (1.0 - qex[s])
    var se_ref = 1.0 / sqrt(info_ref)

    var fp = fit_gap_slope(gaps, fail_prob)
    _ = chk.close("A slope on exact failure probabilities", fp.a, 1.0, 1e-9)
    _ = chk.check("A n_used is the number of shots with g below 12", fp.n_used == n_below, "n_used=" + String(fp.n_used) + " counted=" + String(n_below))
    var fb = fit_gap_slope(gaps, fail_bin)
    _ = chk.within("A slope on 0/1 failures within 5 standard errors of 1", fb.a, 1.0 - 5.0 * se_ref, 1.0 + 5.0 * se_ref)
    _ = chk.within("A standard error vs exact Fisher information (ratio)", fb.se / se_ref, 0.8, 1.25)
    print("part A: N=" + String(N_SHOTS) + " used=" + String(fb.n_used) + " a=" + String(fb.a) + " se=" + String(fb.se) + " (exact-information se " + String(se_ref) + ")")

    # part B: residual risk
    var taus: List[Float64] = [2.0, 4.0]
    for tau in taus:
        var est = residual_risk(gaps, tau, 1.0)
        var direct = 0.0
        for i in range(N_SHOTS):
            if gaps[i] >= tau:
                direct += fail_prob[i]
        direct = direct / Float64(N_SHOTS)
        var e_res = 0.0
        var e2 = 0.0
        var u = 0.0
        for s in range(NS):
            var pr_s = Z[2 * s] + Z[2 * s + 1]
            if gex[s] >= tau:
                e_res += pr_s * qex[s]
                e2 += pr_s * qex[s] * qex[s]
            else:
                u += pr_s
        var sd = sqrt((e2 - e_res * e_res) / Float64(N_SHOTS))
        _ = chk.close("B residual_risk tau=" + String(tau) + " vs sum of exact posteriors", est, direct, 1e-12)
        _ = chk.within("B residual_risk tau=" + String(tau) + " within 5 sd of exact E_res", est, e_res - 5.0 * sd, e_res + 5.0 * sd)
        print(
            "part B: tau=" + String(tau) + " E_res estimate=" + String(est) + " exact=" + String(e_res)
            + " | exact d=7 ratios U/Pc=" + String(u / p_c) + " E_res/Pc=" + String(e_res / p_c)
            + " | large-variance limits " + String(deferred_fraction_limit(tau)) + ", " + String(residual_limit(tau)) + " (not checked)"
        )

    # part C: GapDecoder on the same syndromes
    var gd = GapDecoder(_rep_capacity(ps), 0)
    var gdec = List[Float64](capacity=N_SHOTS)
    var maxdiff = 0.0
    for i in range(N_SHOTS):
        var fired = List[Int]()
        for j in range(D - 1):
            if ((syn[i] >> j) & 1) == 1:
                fired.append(j)
        var r = gd.decode_gap(fired)
        gdec.append(r.gap)
        maxdiff = max(maxdiff, abs(r.gap - gaps[i]))
    _ = chk.close("C GapDecoder gap vs exact log-likelihood ratio (max abs diff)", maxdiff, 0.0, 1e-5)
    var fc = fit_gap_slope(gdec, fail_bin)
    _ = chk.close("C slope on GapDecoder gaps vs slope on exact gaps", fc.a, fb.a, 1e-4)

    # part D: limits and gate threshold (closed forms; the paper's printed values)
    _ = chk.close("D deferred_fraction_limit(4) = 2 sinh 2", deferred_fraction_limit(4.0), 7.253720815694037, 1e-9)
    _ = chk.close("D residual_limit(4) = e^-2", residual_limit(4.0), 0.1353352832366127, 1e-12)
    _ = chk.close("D paper U(4)/Pc = 7.25", deferred_fraction_limit(4.0), 7.25, 0.005)
    _ = chk.close("D paper E_res(4)/Pc = 0.135", residual_limit(4.0), 0.135, 0.0005)
    _ = chk.close("D gate tau* at Pc/Ps=1.5 eta=0.25 (paper 3.6)", gate_threshold(1.5e-3, 1e-3, 0.25).tau, 3.6, 0.05)
    _ = chk.close("D gate tau* at Pc/Ps=2 eta=0.25 (paper 4.2)", gate_threshold(2e-3, 1e-3, 0.25).tau, 4.2, 0.05)
    _ = chk.close("D gate tau* at Pc/Ps=20 eta=0.5 (paper 7.4)", gate_threshold(2e-2, 1e-3, 0.5).tau, 7.4, 0.05)
    _ = chk.close("D gate tau* at Pc/Ps=69 eta=0.5 (paper 9.9)", gate_threshold(6.9e-2, 1e-3, 0.5).tau, 9.9, 0.05)
    var gt = gate_threshold(2e-3, 1e-3, 0.25)
    print("part D: Pc=2e-3 Ps=1e-3 eta=0.25 -> tau*=" + String(gt.tau) + " U(tau*)=" + String(gt.deferred))
    chk.finish()
