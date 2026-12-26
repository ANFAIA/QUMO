"""Complementary-gap soft output of matching and a post-selection curve, checked by enumeration.

Reproduces: Pandey - per-observable complementary-gap construction cited by Pandey (checks the building block only; rule B and the paper's depolarizing code-capacity numbers are not reproduced)
Source: https://arxiv.org/abs/2611.35323
Source: https://arxiv.org/abs/2312.04522
See also: https://arxiv.org/abs/2405.07433
Framework: QUMO - https://github.com/ANFAIA/QUMO

For a logical observable k, W_c is the smallest weight of a matching-graph edge set with the
syndrome whose observable parity is c; the matching decoder predicts argmin_c W_c. The gap
G = |W1 - W0| (nats, weights log((1-p)/p)) is the soft output: a second matching on the graph with
an extra detector D* on every edge that flips k gives W_c with D* forced to c. Rule B of Pandey
takes the minimum over the X and Z parts; this example computes one observable's gap, and does
not run the minimum (QUMO has no code-capacity depolarizing model to run it on).
The post-selection curve keeps the shots with the largest gap and averages their failures.

What this example does not reproduce: the paper's numbers. Pandey compares the gap ranking with
the optimal (maximum-likelihood) ranking for the rotated surface code under depolarizing
code-capacity noise and reports that the gap ranking is far from optimal there (d = 11, p = 0.05,
alpha = 0.5: about 1300 times the optimal accepted failure rate; single-author preprint v1, no
code). QUMO has no depolarizing code-capacity model and no exact class posterior for the
surface code, so part B below uses independent X errors on a d = 3 code, where the paper
reports a much smaller loss (ln ratio about 1 at d = 11).

Checks:
- repetition code capacity d = 7, unequal p: W0 and W1 equal brute force over all 2^7 errors on all 64 syndromes;
- same model: the gap equals the exact log-likelihood ratio of the two classes (each class has one error);
- same model: the matching class is the maximum-likelihood class on every syndrome with a nonzero gap;
- d = 3 rotated surface code, X errors p = 0.1: post-selection curve of the gap equals a threshold-count reference;
- same model: the maximum-likelihood ranking (exact class sums over all 2^9 errors) is never worse than the gap ranking (Chow);
- same model: alpha = 1 equals the unselected mean failure;
- surface Z memory d = 3, rounds 3, p = 0.005 (circuit noise): min(W0, W1) is the sparse-blossom matching weight and the class is its prediction on every shot with a nonzero gap;
- same shots: post-selection curve equals the threshold-count reference.

Run: .venv/bin/mojo run -I . examples/error_correction/gap_postselection.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 180, "requires": [], "args": []}
"""

from std.math import log

from qumo.core.rng import Rng
from qumo.qec.codes import NoiseParams, surface_code_memory
from qumo.qec.dem import DetectorErrorModel, DemError, detector_error_model
from qumo.qec.decoders import MatchingGraph
from qumo.qec.gap import GapDecoder, GapResult, postselection_curve
from qumo.qec.sparse_blossom import SparseBlossomDecoder
from qumo.sim.frame import FrameSimulator
from qumo.testing.checks import CheckLog


def _rep_capacity(d: Int, ps: List[Float64]) -> DetectorErrorModel:
    """Repetition-code capacity: qubit q flips detectors q-1 and q (those in range); obs 0 is the qubit-0 logical."""
    var dem = DetectorErrorModel(d - 1, 1)
    for q in range(d):
        var dets = List[Int]()
        if q >= 1:
            dets.append(q - 1)
        if q <= d - 2:
            dets.append(q)
        var obs: UInt64 = 0
        if q == 0:
            obs = 1
        dem.errors.append(DemError(ps[q], dets^, obs))
    return dem^


def _distinct_sorted(scores: List[Float64]) -> List[Float64]:
    var s = scores.copy()
    sort(s)
    var out = List[Float64]()
    for v in s:
        if len(out) == 0 or out[len(out) - 1] != v:
            out.append(v)
    return out^


def _reference_curve(
    scores: List[Float64], fail: List[Float64], distinct: List[Float64], alpha: Float64
) -> Float64:
    """Threshold-count reference: the cut value t is the one with n_gt < m <= n_gt + n_eq, where
    m = alpha * n; ties at t are accepted fractionally. `distinct` holds the score values."""
    var n = len(scores)
    var m = alpha * Float64(n)
    for t in distinct:
        var n_gt = 0
        var n_eq = 0
        var f_gt = 0.0
        var f_eq = 0.0
        for j in range(n):
            if scores[j] > t:
                n_gt += 1
                f_gt += fail[j]
            elif scores[j] == t:
                n_eq += 1
                f_eq += fail[j]
        if Float64(n_gt) < m and m <= Float64(n_gt + n_eq):
            return (f_gt + (m - Float64(n_gt)) * f_eq / Float64(n_eq)) / m
    return -1.0


def _part_a(mut chk: CheckLog) raises:
    var d = 7
    var ps = List[Float64]()
    for q in range(d):
        ps.append(0.03 + 0.02 * Float64(q))
    var dem = _rep_capacity(d, ps)
    var gd = GapDecoder(dem, 0)
    # Each (syndrome, class) has exactly one error pattern: the syndrome bit i is e_i XOR e_(i+1),
    # the class is e_0. W is its weight and Z its probability.
    var nS = 1 << (d - 1)
    var W = List[Float64](length=2 * nS, fill=0.0)
    var Z = List[Float64](length=2 * nS, fill=0.0)
    for e in range(1 << d):
        var s = 0
        for i in range(d - 1):
            var bi = ((e >> i) & 1) ^ ((e >> (i + 1)) & 1)
            s = s | (bi << i)
        var c = e & 1
        var w = 0.0
        var pr = 1.0
        for q in range(d):
            if ((e >> q) & 1) == 1:
                w += log((1.0 - ps[q]) / ps[q])
                pr *= ps[q]
            else:
                pr *= 1.0 - ps[q]
        W[2 * s + c] = w
        Z[2 * s + c] = pr

    var maxdiff = 0.0
    var maxgap = 0.0
    var mismatch = 0
    var checked = 0
    for s in range(nS):
        var fired = List[Int]()
        for i in range(d - 1):
            if ((s >> i) & 1) == 1:
                fired.append(i)
        var r = gd.decode_gap(fired)
        maxdiff = max(maxdiff, max(abs(r.w0 - W[2 * s]), abs(r.w1 - W[2 * s + 1])))
        var llr = abs(log(Z[2 * s] / Z[2 * s + 1]))
        maxgap = max(maxgap, abs(r.gap - llr))
        if r.iw0 != r.iw1:
            checked += 1
            var ml = 0 if Z[2 * s] > Z[2 * s + 1] else 1
            if Int(r.obs & UInt64(1)) != ml:
                mismatch += 1
    _ = chk.close("A W0 and W1 vs brute force max abs diff", maxdiff, 0.0, 1e-5)
    _ = chk.close("A gap vs exact log-likelihood ratio max abs diff", maxgap, 0.0, 1e-5)
    _ = chk.check(
        "A matching class is the ML class",
        mismatch == 0,
        "syndromes with nonzero gap=" + String(checked) + " mismatches=" + String(mismatch),
    )


def _part_b(mut chk: CheckLog, alphas: List[Float64]) raises:
    # d = 3 rotated surface code, X errors only. Z checks: Z0 = {0,1,3,4}, Z1 = {4,5,7,8},
    # Z2 = {3,6}, Z3 = {2,5}; detector i = Z check i. Observable L0 = Z on the top row {0,1,2}, so
    # an X error on qubit q flips L0 iff q is in {0,1,2}.
    var qmask: List[Int] = [1, 1, 8, 5, 3, 10, 4, 2, 2]
    var pB = 0.1
    var dem = DetectorErrorModel(4, 1)
    for q in range(9):
        var dets = List[Int]()
        for i in range(4):
            if ((qmask[q] >> i) & 1) == 1:
                dets.append(i)
        var obs: UInt64 = 0
        if q <= 2:
            obs = 1
        dem.errors.append(DemError(pB, dets^, obs))
    var gd = GapDecoder(dem, 0)

    # exact class sums over all 2^9 errors
    var Z = List[Float64](length=32, fill=0.0)
    for e in range(512):
        var s = 0
        var c = 0
        var pr = 1.0
        for q in range(9):
            if ((e >> q) & 1) == 1:
                s = s ^ qmask[q]
                if q <= 2:
                    c = c ^ 1
                pr *= pB
            else:
                pr *= 1.0 - pB
        Z[2 * s + c] += pr

    var gapS = List[Float64](length=16, fill=0.0)
    var qBs = List[Float64](length=16, fill=0.0)
    var qAs = List[Float64](length=16, fill=0.0)
    var pAs = List[Float64](length=16, fill=0.0)
    for s in range(16):
        var fired = List[Int]()
        for i in range(4):
            if ((s >> i) & 1) == 1:
                fired.append(i)
        var r = gd.decode_gap(fired)
        var z0 = Z[2 * s]
        var z1 = Z[2 * s + 1]
        var tot = z0 + z1
        var cB = Int(r.obs & UInt64(1))
        gapS[s] = r.gap
        qBs[s] = Z[2 * s + (1 - cB)] / tot
        qAs[s] = min(z0, z1) / tot
        pAs[s] = 1.0 - qAs[s]

    var rng = Rng(2026)
    var N = 20000
    var scoreB = List[Float64](capacity=N)
    var failB = List[Float64](capacity=N)
    var scoreA = List[Float64](capacity=N)
    var failA = List[Float64](capacity=N)
    for _ in range(N):
        var s = 0
        for q in range(9):
            if rng.uniform() < 0.1:
                s = s ^ qmask[q]
        scoreB.append(gapS[s])
        failB.append(qBs[s])
        scoreA.append(pAs[s])
        failA.append(qAs[s])

    var LB = postselection_curve(scoreB, failB, alphas)
    var LA = postselection_curve(scoreA, failA, alphas)
    var distinct = _distinct_sorted(scoreB)
    var meanB = 0.0
    for f in failB:
        meanB += f
    meanB = meanB / Float64(N)
    for i in range(len(alphas)):
        var refv = _reference_curve(scoreB, failB, distinct, alphas[i])
        _ = chk.close("B gap curve alpha=" + String(alphas[i]) + " vs reference", LB[i], refv, 1e-12)
    var chow = True
    for i in range(len(alphas)):
        if LA[i] > LB[i] + 1e-12:
            chow = False
    _ = chk.check("B ML ranking never worse than gap ranking", chow, "shots=" + String(N))
    _ = chk.close("B alpha=1 is the unselected mean failure", LB[0], meanB, 1e-12)

    print("part B, d=3 surface code, X noise p=0.1 (N=" + String(N) + "):")
    for i in range(len(alphas)):
        print(
            "  alpha " + String(alphas[i]) + "  LA " + String(LA[i]) + "  LB " + String(LB[i])
            + "  LB/LA " + String(LB[i] / LA[i])
        )


def _part_c(mut chk: CheckLog, alphas: List[Float64]) raises:
    var cc = surface_code_memory(3, 3, NoiseParams.uniform(0.005), "Z")
    var dem = detector_error_model(cc.circuit)
    var gd = GapDecoder(dem, 0)
    var base = SparseBlossomDecoder(MatchingGraph(dem))
    var ds = FrameSimulator(cc.circuit).sample_detectors(5000, 2026)
    var N = ds.shots
    var wmis = 0
    var cmis = 0
    var nfail = 0
    var scores = List[Float64](capacity=N)
    var fails = List[Float64](capacity=N)
    for s in range(N):
        var fired = ds.fired(s)
        var r = gd.decode_gap(fired)
        var ob = base.decode(fired)
        var bw = base.last_weight()
        if min(r.iw0, r.iw1) != bw:
            wmis += 1
        if r.gap > 0.0 and (r.obs & UInt64(1)) != (ob & UInt64(1)):
            cmis += 1
        var f = 0.0
        if (r.obs & UInt64(1)) != (ds.observables_mask(s) & UInt64(1)):
            f = 1.0
            nfail += 1
        scores.append(r.gap)
        fails.append(f)
    _ = chk.check("C min(W0, W1) equals the matching weight on every shot", wmis == 0, "shots=" + String(N) + " mismatches=" + String(wmis))
    _ = chk.check("C class equals the decoder prediction when the gap is nonzero", cmis == 0, "mismatches=" + String(cmis))

    var L = postselection_curve(scores, fails, alphas)
    var distinct = _distinct_sorted(scores)
    for i in range(len(alphas)):
        var refv = _reference_curve(scores, fails, distinct, alphas[i])
        _ = chk.close("C gap curve alpha=" + String(alphas[i]) + " vs reference", L[i], refv, 1e-12)
    print("part C, surface Z memory d=3 rounds=3, circuit noise p=0.005 (N=" + String(N) + ", failures=" + String(nfail) + "):")
    for i in range(len(alphas)):
        print("  alpha " + String(alphas[i]) + "  L " + String(L[i]))


def main() raises:
    var chk = CheckLog("error_correction/gap_postselection")
    var alphas: List[Float64] = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02]
    _part_a(chk)
    _part_b(chk, alphas)
    _part_c(chk, alphas)
    chk.finish()
