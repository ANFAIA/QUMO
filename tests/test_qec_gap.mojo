"""Complementary gap (qumo.qec.gap) against brute force, the matching decoder and a threshold reference.

Checks:
  * W0 and W1 (exact integers and nats) equal an enumeration of every subset of the matching-graph
    edges, on every syndrome, for repetition codes (capacity d = 3, 5, 7 and unequal p), a
    phenomenological repetition model (d = 3, 3 rounds) and 40 seeded random graphs; the brute
    force recomputes the weights from p, it does not call the library's weight code;
  * min(W0, W1) equals the decoder's matching weight (sparse blossom, and MatchingOracle), and
    the class equals the decoder's prediction when the two weights differ;
  * hand values (ln 9 per mechanism at p = 0.1), infeasible classes and syndromes, refusals
    (QM-E742) for observables flipped by internal edges, decompose=False circuits,
    observables no mechanism flips and conflicting parallel edges;
  * the tie rule (W0 == W1 gives class 0) on a repetition model with an even number of data
    qubits, and repeated detector ids decoded as the id once (not XORed);
  * the gap on sampled shots of surface and repetition memories: min(W0, W1) equals the
    matching weight, the class equals the prediction, and decode_samples matches decode_gap;
  * postselection_curve against hand values, refusals, and a threshold-counting reference
    (no sort) on 50 seeded cases.
"""

from std.math import inf, log, isinf, isnan
from std.testing import assert_equal, assert_true

from qumo.core.rng import Rng
from qumo.qec.codes import NoiseParams, generate_code, surface_code_memory
from qumo.qec.dem import DetectorErrorModel, DemError, detector_error_model
from qumo.qec.decoders import MatchingGraph, decode_samples
from qumo.qec.sparse_blossom import SparseBlossomDecoder, MatchingOracle
from qumo.qec.gap import GapResult, GapDecoder, gap_dem, postselection_curve
from qumo.sim.frame import FrameSimulator


struct _Brute(Movable):
    var best: List[Int]  # index (syndrome << 1) | parity -> min integer weight, -1 if none
    var bestf: List[Float64]  # same, real-valued nats (1e300 if none)

    def __init__(out self, var best: List[Int], var bestf: List[Float64]):
        self.best = best^
        self.bestf = bestf^


def _brute(dem: DetectorErrorModel, k: Int) raises -> _Brute:
    """Every subset of the mechanisms (<= 16, each <= 2 detectors, no parallel edges,
    0 < p < 0.5). Integer weights recomputed here: w = log((1-p)/p), c = (2^24 - 1) / max w,
    wi = 2 * Int(w * c + 0.5)."""
    var n = len(dem.errors)
    var D = dem.num_detectors
    assert_true(n <= 16, "brute force needs at most 16 mechanisms, got " + String(n))
    assert_true(D <= 12, "brute force needs at most 12 detectors, got " + String(D))
    var syn = List[Int](length=n, fill=0)
    var par = List[Int](length=n, fill=0)
    var w = List[Float64](length=n, fill=0.0)
    var key = List[Int](length=n, fill=0)
    var wmax = 0.0
    for j in range(n):
        var nd = len(dem.errors[j].dets)
        assert_true(nd == 1 or nd == 2, "brute force: mechanism " + String(j) + " has " + String(nd) + " detectors")
        var pj = dem.errors[j].p
        assert_true(pj > 0.0 and pj < 0.5, "brute force: p outside (0, 0.5)")
        var a = dem.errors[j].dets[0]
        var b = D
        var s = 1 << a
        if nd == 2:
            b = dem.errors[j].dets[1]
            s = s | (1 << b)
        var lo = min(a, b)
        var hi = max(a, b)
        key[j] = lo * (D + 1) + hi
        syn[j] = s
        par[j] = Int((dem.errors[j].obs >> UInt64(k)) & 1)
        w[j] = log((1.0 - pj) / pj)
        if w[j] > wmax:
            wmax = w[j]
    for i in range(n):
        for j in range(i + 1, n):
            assert_true(key[i] != key[j], "brute force: mechanisms " + String(i) + " and " + String(j) + " share a detector pair")
    var c = Float64((1 << 24) - 1) / wmax
    var wi = List[Int](length=n, fill=0)
    for j in range(n):
        wi[j] = 2 * Int(w[j] * c + 0.5)
    var best = List[Int](length=2 << D, fill=-1)
    var bestf = List[Float64](length=2 << D, fill=1e300)
    for mask in range(1 << n):
        var s = 0
        var p = 0
        var iw = 0
        var fw = 0.0
        for j in range(n):
            if ((mask >> j) & 1) == 1:
                s = s ^ syn[j]
                p = p ^ par[j]
                iw += wi[j]
                fw += w[j]
        var idx = (s << 1) | p
        if best[idx] < 0 or iw < best[idx]:
            best[idx] = iw
        if fw < bestf[idx]:
            bestf[idx] = fw
    return _Brute(best^, bestf^)


def _uniform(n: Int, p: Float64) -> List[Float64]:
    return List[Float64](length=n, fill=p)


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


def _rep_phenomenological(d: Int, rounds: Int, p_data: Float64, p_meas: Float64) -> DetectorErrorModel:
    """Detector t * (d - 1) + i. Data error on qubit q at round t flips checks q-1 and q of that
    round (obs 0 is the qubit-0 logical); measurement error on check i at round t < rounds - 1
    flips detectors (t, i) and (t + 1, i)."""
    var nchk = d - 1
    var dem = DetectorErrorModel(rounds * nchk, 1)
    for t in range(rounds):
        for q in range(d):
            var dets = List[Int]()
            if q >= 1:
                dets.append(t * nchk + q - 1)
            if q <= d - 2:
                dets.append(t * nchk + q)
            var obs: UInt64 = 0
            if q == 0:
                obs = 1
            dem.errors.append(DemError(p_data, dets^, obs))
    for t in range(rounds - 1):
        for i in range(nchk):
            var dets = List[Int]()
            dets.append(t * nchk + i)
            dets.append((t + 1) * nchk + i)
            dem.errors.append(DemError(p_meas, dets^, UInt64(0)))
    return dem^


def _random_model(mut rng: Rng) -> Tuple[DetectorErrorModel, Int]:
    """A random graph-like model with 3..7 detectors, 1..2 observables and the observable k
    flipped only by boundary edges (never by an internal edge) at least once."""
    var D = 3 + rng.below(5)
    var nobs = 1 + rng.below(2)
    var k = rng.below(nobs)
    var other = 1 - k
    var dem = DetectorErrorModel(D, nobs)
    var n_int = 0
    for u in range(D):
        for v in range(u + 1, D):
            if n_int < 12 and len(dem.errors) < 16 and rng.uniform() < 0.35:
                var dets = List[Int]()
                dets.append(u)
                dets.append(v)
                var obs: UInt64 = 0
                if nobs == 2 and rng.uniform() < 0.5:
                    obs = UInt64(1) << UInt64(other)
                dem.errors.append(DemError(0.01 + 0.29 * rng.uniform(), dets^, obs))
                n_int += 1
    for d in range(D):
        if len(dem.errors) < 16 and rng.uniform() < 0.5:
            var dets = List[Int]()
            dets.append(d)
            var obs: UInt64 = 0
            if rng.uniform() < 0.5:
                obs = obs | (UInt64(1) << UInt64(k))
            if nobs == 2 and rng.uniform() < 0.5:
                obs = obs | (UInt64(1) << UInt64(other))
            dem.errors.append(DemError(0.01 + 0.29 * rng.uniform(), dets^, obs))
    var has_k = False
    var first_b = -1
    for j in range(len(dem.errors)):
        if ((dem.errors[j].obs >> UInt64(k)) & 1) == 1:
            has_k = True
        if first_b < 0 and len(dem.errors[j].dets) == 1:
            first_b = j
    if not has_k:
        if first_b >= 0:
            dem.errors[first_b].obs = dem.errors[first_b].obs | (UInt64(1) << UInt64(k))
        else:
            var dets = List[Int]()
            dets.append(0)
            dem.errors.append(DemError(0.1, dets^, UInt64(1) << UInt64(k)))
    return (dem^, k)


def _check_all_syndromes(dem: DetectorErrorModel, k: Int, label: String) raises:
    var gd = GapDecoder(dem, k)
    var base = SparseBlossomDecoder(MatchingGraph(dem))
    var orc = MatchingOracle(MatchingGraph(dem))
    var b = _brute(dem, k)
    assert_equal(gd.weight_scale(), base.weight_scale(), label + " weight scale")
    var D = dem.num_detectors
    var kb = UInt64(k)
    for syn in range(1 << D):
        var fired = List[Int]()
        for d in range(D):
            if ((syn >> d) & 1) == 1:
                fired.append(d)
        var r = gd.decode_gap(fired)
        var i0 = syn << 1
        var i1 = (syn << 1) | 1
        var msg = label + " syndrome " + String(syn)
        assert_equal(r.iw0, b.best[i0], msg + " iw0")
        assert_equal(r.iw1, b.best[i1], msg + " iw1")
        var f0 = b.best[i0] >= 0
        var f1 = b.best[i1] >= 0
        if f0:
            assert_true(abs(r.w0 - b.bestf[i0]) <= 1e-5, msg + " w0 nats")
        else:
            assert_true(isinf(r.w0), msg + " w0 should be +inf")
        if f1:
            assert_true(abs(r.w1 - b.bestf[i1]) <= 1e-5, msg + " w1 nats")
        else:
            assert_true(isinf(r.w1), msg + " w1 should be +inf")
        if f0 and f1:
            assert_true(abs(r.gap - abs(r.w1 - r.w0)) <= 1e-12, msg + " gap")
            var argmin = 0 if r.iw0 <= r.iw1 else 1
            assert_equal(Int((r.obs >> kb) & 1), argmin, msg + " class bit")
        elif f0 or f1:
            assert_true(isinf(r.gap), msg + " gap should be +inf")
            var fc = 0 if f0 else 1
            assert_equal(Int((r.obs >> kb) & 1), fc, msg + " class bit (one feasible class)")
        else:
            assert_true(r.gap == 0.0, msg + " gap should be 0")
            assert_equal(r.obs, UInt64(0), msg + " obs with no feasible class")
        var fb = base.failures
        var ob = base.decode(fired)
        var wb = base.last_weight()
        if base.failures == fb:
            assert_true(f0 or f1, msg + " base matchable but no feasible class")
            var fmin = min(r.iw0, r.iw1) if (f0 and f1) else (r.iw0 if f0 else r.iw1)
            assert_equal(fmin, wb, msg + " min class weight vs base decoder")
            assert_equal(fmin, orc.optimal_weight(fired), msg + " min class weight vs MatchingOracle")
            if f0 and f1 and r.iw0 != r.iw1:
                var argmin = 0 if r.iw0 < r.iw1 else 1
                assert_equal(Int((ob >> kb) & 1), argmin, msg + " base prediction class")
        else:
            assert_equal(r.iw0, -1, msg + " base failed: iw0")
            assert_equal(r.iw1, -1, msg + " base failed: iw1")


def _gap_refusal(dem: DetectorErrorModel, k: Int) -> String:
    try:
        _ = gap_dem(dem, k)
    except e:
        return String(e)
    return String()


def _ctor_refusal(dem: DetectorErrorModel, k: Int) -> String:
    try:
        _ = GapDecoder(dem, k)
    except e:
        return String(e)
    return String()


def _curve_refusal(scores: List[Float64], fail: List[Float64], alphas: List[Float64]) -> String:
    try:
        _ = postselection_curve(scores, fail, alphas)
    except e:
        return String(e)
    return String()


def _reference_curve(scores: List[Float64], fail: List[Float64], alpha: Float64) -> Float64:
    var n = len(scores)
    var m = alpha * Float64(n)
    for i in range(n):  # try each shot's score as the cut value
        var t = scores[i]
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


def test_hand_values() raises:
    var dem = _rep_capacity(3, _uniform(3, 0.1))
    var gd = GapDecoder(dem, 0)
    var s0: List[Int] = [0]
    var r = gd.decode_gap(s0)
    var ln9 = log(9.0)
    assert_true(abs(r.w1 - ln9) <= 1e-6, "syndrome [0]: W1 = ln 9")
    assert_true(abs(r.w0 - 2.0 * ln9) <= 1e-6, "syndrome [0]: W0 = 2 ln 9")
    assert_true(abs(r.gap - ln9) <= 1e-6, "syndrome [0]: gap = ln 9")
    assert_equal(r.obs, UInt64(1), "syndrome [0]: class 1")
    var empty = List[Int]()
    var re = gd.decode_gap(empty)
    assert_equal(re.iw0, 0, "empty syndrome: iw0 = 0")
    assert_true(re.w0 == 0.0, "empty syndrome: W0 = 0")
    assert_true(abs(re.w1 - 3.0 * ln9) <= 1e-6, "empty syndrome: W1 = 3 ln 9")
    assert_equal(re.obs, UInt64(0), "empty syndrome: class 0")


def test_brute_repetition() raises:
    for d in [3, 5, 7]:
        _check_all_syndromes(_rep_capacity(d, _uniform(d, 0.1)), 0, "rep capacity d=" + String(d))
    var ps = List[Float64]()
    for q in range(7):
        ps.append(0.03 + 0.02 * Float64(q))
    _check_all_syndromes(_rep_capacity(7, ps), 0, "rep capacity d=7 unequal p")


def test_brute_phenomenological() raises:
    _check_all_syndromes(_rep_phenomenological(3, 3, 0.05, 0.08), 0, "rep phenomenological d=3 rounds=3")


def test_brute_random() raises:
    var rng = Rng(2026)
    for m in range(40):
        var model = _random_model(rng)
        _check_all_syndromes(model[0], model[1], "random model " + String(m))


def test_infeasible() raises:
    var dem = DetectorErrorModel(2, 1)
    var a: List[Int] = [0]
    dem.errors.append(DemError(0.1, a^, UInt64(1)))
    var b: List[Int] = [0, 1]
    dem.errors.append(DemError(0.1, b^, UInt64(0)))
    var gd = GapDecoder(dem, 0)
    var e0 = List[Int]()
    var r0 = gd.decode_gap(e0)
    assert_equal(r0.iw0, 0, "[] iw0")
    assert_equal(r0.iw1, -1, "[] iw1")
    assert_true(isinf(r0.w1), "[] w1 inf")
    assert_true(isinf(r0.gap), "[] gap inf")
    assert_equal(r0.obs, UInt64(0), "[] obs")
    var s1: List[Int] = [1]
    var r1 = gd.decode_gap(s1)
    assert_equal(r1.iw0, -1, "[1] iw0")
    assert_true(r1.iw1 > 0, "[1] iw1 > 0")
    assert_equal(r1.obs & UInt64(1), UInt64(1), "[1] class 1")
    assert_true(isinf(r1.gap), "[1] gap inf")
    var s0: List[Int] = [0]
    var r2 = gd.decode_gap(s0)
    assert_equal(r2.iw0, -1, "[0] iw0")
    assert_true(abs(r2.w1 - log(9.0)) <= 1e-6, "[0] w1 = ln 9")
    var s01: List[Int] = [0, 1]
    var r3 = gd.decode_gap(s01)
    assert_true(abs(r3.w0 - log(9.0)) <= 1e-6, "[0, 1] w0 = ln 9")
    assert_equal(r3.iw1, -1, "[0, 1] iw1")

    var dem2 = DetectorErrorModel(4, 1)
    var a2: List[Int] = [0]
    dem2.errors.append(DemError(0.1, a2^, UInt64(1)))
    var b2: List[Int] = [0, 1]
    dem2.errors.append(DemError(0.1, b2^, UInt64(0)))
    var c2: List[Int] = [2, 3]
    dem2.errors.append(DemError(0.1, c2^, UInt64(0)))
    var gd2 = GapDecoder(dem2, 0)
    var s2: List[Int] = [2]
    var r4 = gd2.decode_gap(s2)
    assert_equal(r4.iw0, -1, "isolated [2] iw0")
    assert_equal(r4.iw1, -1, "isolated [2] iw1")
    assert_true(r4.gap == 0.0, "isolated [2] gap 0")
    assert_equal(r4.obs, UInt64(0), "isolated [2] obs")


def test_circuit_memory() raises:
    var kinds: List[String] = ["surface_z", "surface_z", "surface_x", "repetition"]
    var dists: List[Int] = [3, 5, 3, 5]
    for c in range(4):
        var label = kinds[c] + " d=" + String(dists[c])
        var cc = generate_code(kinds[c], dists[c], dists[c], NoiseParams.uniform(0.005))
        var dem = detector_error_model(cc.circuit)
        var gd = GapDecoder(dem, 0)
        var base = SparseBlossomDecoder(MatchingGraph(dem))
        var plain = SparseBlossomDecoder(MatchingGraph(gap_dem(dem, 0)))
        var ds = FrameSimulator(cc.circuit).sample_detectors(2000, 31)
        var D = dem.num_detectors
        var wmis = 0
        var cmis = 0
        var pmis = 0
        for s in range(2000):
            var fired = ds.fired(s)
            var r = gd.decode_gap(fired)
            var ob = base.decode(fired)
            var bw = base.last_weight()
            if min(r.iw0, r.iw1) != bw:
                wmis += 1
            if r.iw0 != r.iw1 and (r.obs & UInt64(1)) != (ob & UInt64(1)):
                cmis += 1
            assert_true(r.gap >= 0.0, label + " gap nonnegative")
            if s < 200:
                var f1 = fired.copy()
                f1.append(D)
                if (plain.decode(fired) & UInt64(1)) != UInt64(0):
                    pmis += 1
                if (plain.decode(f1) & UInt64(1)) != UInt64(1):
                    pmis += 1
        assert_equal(wmis, 0, label + " min(W0, W1) vs matching weight mismatches")
        assert_equal(cmis, 0, label + " class vs prediction mismatches")
        assert_equal(pmis, 0, label + " class parity on the gap graph mismatches")


def test_decode_samples() raises:
    var cc = generate_code("surface_z", 3, 3, NoiseParams.uniform(0.005))
    var dem = detector_error_model(cc.circuit)
    var gd = GapDecoder(dem, 0)
    var ds = FrameSimulator(cc.circuit).sample_detectors(2000, 31)
    var out = decode_samples(gd, ds)
    for s in range(2000):
        var want = gd.decode_gap(ds.fired(s)).obs
        assert_equal(out[s], want, "decode_samples shot " + String(s))


def test_ignored_ids() raises:
    var dem = _rep_capacity(3, _uniform(3, 0.1))
    var gd = GapDecoder(dem, 0)
    var a: List[Int] = [0, 2]
    var b: List[Int] = [0]
    var ra = gd.decode_gap(a)
    var rb = gd.decode_gap(b)
    assert_equal(ra.obs, rb.obs, "ignored id: obs")
    assert_true(ra.w0 == rb.w0, "ignored id: w0")
    assert_true(ra.w1 == rb.w1, "ignored id: w1")
    assert_true(ra.gap == rb.gap, "ignored id: gap")
    assert_equal(ra.iw0, rb.iw0, "ignored id: iw0")
    assert_equal(ra.iw1, rb.iw1, "ignored id: iw1")
    assert_equal(gd.ignored, 1, "ignored counter")


def test_refusals() raises:
    var dem1 = _rep_capacity(3, _uniform(3, 0.1))
    var m1 = _gap_refusal(dem1, 1)
    assert_true("QM-E742" in m1, "observable 1 out of range: " + m1)
    var m1n = _gap_refusal(dem1, -1)
    assert_true("QM-E742" in m1n, "observable -1: " + m1n)

    var hand = DetectorErrorModel(2, 1)
    var hd: List[Int] = [0, 1]
    hand.errors.append(DemError(0.1, hd^, UInt64(1)))
    var hb: List[Int] = [0]
    hand.errors.append(DemError(0.1, hb^, UInt64(0)))
    var m2 = _gap_refusal(hand, 0)
    assert_true("QM-E742" in m2, "internal edge flipping L0: " + m2)
    assert_true("D0 D1" in m2, "internal edge message names D0 D1: " + m2)

    var cc = surface_code_memory(3, 3, NoiseParams.uniform(0.001), "Z")
    var dem_nd = detector_error_model(cc.circuit, decompose=False)
    var m3 = _gap_refusal(dem_nd, 0)
    assert_true("QM-E742" in m3, "decompose=False surface memory refused: " + m3)
    var dem_d = detector_error_model(cc.circuit, decompose=True)
    var m3d = _gap_refusal(dem_d, 0)
    assert_equal(m3d, "", "decompose=True surface memory accepted")

    var two = DetectorErrorModel(2, 2)
    var t0: List[Int] = [0]
    two.errors.append(DemError(0.1, t0^, UInt64(1)))
    var t01: List[Int] = [0, 1]
    two.errors.append(DemError(0.1, t01^, UInt64(1)))
    var t1: List[Int] = [1]
    two.errors.append(DemError(0.1, t1^, UInt64(0)))
    var m4 = _gap_refusal(two, 1)
    assert_true("QM-E742" in m4, "observable 1 flipped by nothing: " + m4)

    var m5 = _ctor_refusal(dem1, 1)
    assert_true("QM-E742" in m5, "GapDecoder constructor path: " + m5)


def test_conflicting_parallel_edges() raises:
    # Two parallel D0 edges with different observable masks: MatchingGraph keeps only the p = 0.1
    # one (num_conflicts = 1), so both the function and the constructor must refuse.
    var dem = DetectorErrorModel(2, 1)
    var a: List[Int] = [0]
    dem.errors.append(DemError(0.1, a^, UInt64(1)))
    var b: List[Int] = [0]
    dem.errors.append(DemError(0.05, b^, UInt64(0)))
    var c: List[Int] = [0, 1]
    dem.errors.append(DemError(0.01, c^, UInt64(0)))
    var d: List[Int] = [1]
    dem.errors.append(DemError(0.01, d^, UInt64(0)))
    var m1 = _gap_refusal(dem, 0)
    assert_true("QM-E742" in m1, "conflicting parallel edges: gap_dem refused: " + m1)
    assert_true("parallel" in m1, "conflicting parallel edges: message names them: " + m1)
    var m2 = _ctor_refusal(dem, 0)
    assert_true("QM-E742" in m2, "conflicting parallel edges: GapDecoder refused: " + m2)


def test_tie_class_zero() raises:
    # Uniform p, 4 data qubits, syndrome [1] (middle detector): the cheapest error sets are
    # {q0, q1} (class 1) and {q2, q3} (class 0), both of 2 edges, so W0 == W1 exactly.
    var dem = _rep_capacity(4, _uniform(4, 0.1))
    var syn = 1 << 1
    var b = _brute(dem, 0)
    assert_true(b.best[syn << 1] >= 0, "tie: brute W0 feasible")
    assert_equal(b.best[syn << 1], b.best[(syn << 1) | 1], "tie: brute integer W0 == W1")
    assert_true(abs(b.bestf[syn << 1] - b.bestf[(syn << 1) | 1]) <= 1e-12, "tie: brute nats W0 == W1")
    var gd = GapDecoder(dem, 0)
    var s: List[Int] = [1]
    var r = gd.decode_gap(s)
    assert_equal(r.iw0, r.iw1, "tie: iw0 == iw1")
    assert_true(r.gap == 0.0, "tie: gap = 0")
    assert_equal(r.obs & UInt64(1), UInt64(0), "tie: class 0 by the documented rule")


def test_repeated_ids() raises:
    var dem = _rep_capacity(3, _uniform(3, 0.1))
    var gd = GapDecoder(dem, 0)
    var rep: List[Int] = [0, 0]
    var one: List[Int] = [0]
    var rr = gd.decode_gap(rep)
    var ro = gd.decode_gap(one)
    assert_equal(rr.iw0, ro.iw0, "repeated id [0, 0]: iw0 = that of [0]")
    assert_equal(rr.iw1, ro.iw1, "repeated id [0, 0]: iw1 = that of [0]")
    assert_equal(rr.obs, ro.obs, "repeated id [0, 0]: obs = that of [0]")
    assert_equal(gd.ignored, 0, "repeated ids are not counted in ignored")


def test_curve_hand() raises:
    var tol = 1e-12
    var s1: List[Float64] = [3.0, 2.0, 2.0, 1.0]
    var f1: List[Float64] = [0.0, 1.0, 0.0, 1.0]
    var a1: List[Float64] = [0.25, 0.5, 0.75, 1.0]
    var c1 = postselection_curve(s1, f1, a1)
    var e1: List[Float64] = [0.0, 0.25, 1.0 / 3.0, 0.5]
    for i in range(4):
        assert_true(abs(c1[i] - e1[i]) <= tol, "curve hand 1 alpha " + String(a1[i]))

    var s2: List[Float64] = [4.0, 3.0, 2.0, 1.0]
    var f2: List[Float64] = [0.1, 0.2, 0.3, 0.4]
    var a2: List[Float64] = [0.5, 0.375]
    var c2 = postselection_curve(s2, f2, a2)
    assert_true(abs(c2[0] - 0.15) <= tol, "curve hand 2 alpha 0.5")
    assert_true(abs(c2[1] - 0.2 / 1.5) <= tol, "curve hand 2 alpha 0.375")

    var inf_v = inf[DType.float64]()
    var s3: List[Float64] = [inf_v, inf_v, 0.0]
    var f3: List[Float64] = [1.0, 0.0, 0.0]
    var a3: List[Float64] = [1.0 / 3.0]
    var c3 = postselection_curve(s3, f3, a3)
    assert_true(abs(c3[0] - 0.5) <= tol, "curve hand 3 (+inf scores)")

    var empty = List[Float64]()
    var one: List[Float64] = [1.0]
    var two: List[Float64] = [1.0, 0.0]
    var three: List[Float64] = [1.0, 0.0, 0.0]
    var al: List[Float64] = [0.5]
    assert_true("QM-E742" in _curve_refusal(empty, empty, al), "empty lists refused")
    assert_true("QM-E742" in _curve_refusal(one, two, al), "lengths 1 and 2 refused")
    assert_true("QM-E742" in _curve_refusal(two, three, al), "lengths 2 and 3 refused")
    var a0: List[Float64] = [0.0]
    assert_true("QM-E742" in _curve_refusal(two, two, a0), "alpha 0 refused")
    var a15: List[Float64] = [1.5]
    assert_true("QM-E742" in _curve_refusal(two, two, a15), "alpha 1.5 refused")
    var zero = 0.0
    var nan_v = zero / zero
    var sn: List[Float64] = [nan_v, 1.0]
    assert_true("QM-E742" in _curve_refusal(sn, two, al), "NaN score refused")
    var f2bad: List[Float64] = [2.0, 0.0]
    assert_true("QM-E742" in _curve_refusal(two, f2bad, al), "failure 2.0 refused")


def test_curve_random() raises:
    var rng = Rng(77)
    var alphas: List[Float64] = [0.05, 0.2, 0.5, 0.9, 1.0]
    var vals = List[Float64]()
    vals.append(0.0)
    vals.append(1.0)
    vals.append(2.0)
    vals.append(3.0)
    vals.append(inf[DType.float64]())
    for ci in range(50):
        var n = 1 + rng.below(60)
        var scores = List[Float64](capacity=n)
        var fail = List[Float64](capacity=n)
        var binary = rng.below(2) == 0
        for _ in range(n):
            scores.append(vals[rng.below(5)])
            if binary:
                fail.append(1.0 if rng.uniform() < 0.5 else 0.0)
            else:
                fail.append(rng.uniform())
        var lib = postselection_curve(scores, fail, alphas)
        for i in range(len(alphas)):
            var ref_v = _reference_curve(scores, fail, alphas[i])
            assert_true(
                abs(lib[i] - ref_v) <= 1e-12,
                "random curve case " + String(ci) + " alpha " + String(alphas[i]) + " lib=" + String(lib[i]) + " ref=" + String(ref_v),
            )


def main() raises:
    test_hand_values()
    test_brute_repetition()
    test_brute_phenomenological()
    test_brute_random()
    test_infeasible()
    test_circuit_memory()
    test_decode_samples()
    test_ignored_ids()
    test_refusals()
    test_conflicting_parallel_edges()
    test_tie_class_zero()
    test_repeated_ids()
    test_curve_hand()
    test_curve_random()
    print("test_qec_gap OK")
