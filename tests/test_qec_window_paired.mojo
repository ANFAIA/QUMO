"""Paired-shot comparison of decoders (`count_disagreements`) and the sliding window's window-vs-full Delta-b
(analogous to the paper's Delta-b, which also counts exact fusion).

References that are not a previous QUMO output: predictions worked out by hand on a
two-detector chain, and `MatchingOracle` (integer Dijkstra on every node plus the dense exact
matcher) for the plain decoder's weight. Delta-b at buffer 2d is checked against the observed value
(zero on these shots), not as a law: arXiv:2612.16049 (Table 1) is not zero in general.
"""

from std.testing import assert_equal, assert_true
from qumo.qec.codes import NoiseParams, generate_code
from qumo.qec.dem import DetectorErrorModel, detector_error_model
from qumo.qec.decoders import MatchingGraph, count_logical_errors, count_disagreements, decode_samples
from qumo.qec.sparse_blossom import SparseBlossomDecoder, MatchingOracle
from qumo.qec.stim_text import parse_dem
from qumo.qec.window import plan_windows, detector_rounds, SlidingWindowDecoder
from qumo.sim.frame import FrameSimulator, DetectorSamples, FW


def _window(dem: DetectorErrorModel, window: Int, step: Int) raises -> SlidingWindowDecoder[SparseBlossomDecoder]:
    var plan = plan_windows(dem, detector_rounds(dem), window, step)
    var inner = List[SparseBlossomDecoder]()
    for sub in plan.dems:
        inner.append(SparseBlossomDecoder(MatchingGraph(sub)))
    return SlidingWindowDecoder[SparseBlossomDecoder](plan^, inner^)


def test_crafted_chain() raises:
    # boundary - D0 - D1 - boundary, every edge p = 0.1 (equal weights).
    # A puts L0 on the D0-boundary edge, B puts it on the D1-boundary edge.
    var a = SparseBlossomDecoder(MatchingGraph(parse_dem("error(0.1) D0 L0\nerror(0.1) D0 D1\nerror(0.1) D1")))
    var b = SparseBlossomDecoder(MatchingGraph(parse_dem("error(0.1) D0\nerror(0.1) D0 D1\nerror(0.1) D1 L0")))
    # shot 0: {}, shot 1: {D0, D1}, shot 2: {D0}, shot 3: {D1}; layout dets[(batch * D + d) * FW + word]
    var s = DetectorSamples(4, 2, 1)
    s.dets[0 * FW] |= UInt64(1) << 1
    s.dets[1 * FW] |= UInt64(1) << 1
    s.dets[0 * FW] |= UInt64(1) << 2
    s.dets[1 * FW] |= UInt64(1) << 3
    # by hand: a single event goes to the boundary through its own edge (weight w, against 2w the
    # other way), so {D0}: A 1, B 0 and {D1}: A 0, B 1; {D0, D1} pairs over the D0-D1 edge (w
    # against 2w): both 0; {}: both 0. Two disagreements, on shots 2 and 3: the last shot is one of
    # them, so a loop that stops one shot early counts one.
    var pa = decode_samples(a, s)
    var pb = decode_samples(b, s)
    assert_equal(pa[0], UInt64(0), "A {}")
    assert_equal(pa[1], UInt64(0), "A {D0, D1}")
    assert_equal(pa[2], UInt64(1), "A {D0}")
    assert_equal(pa[3], UInt64(0), "A {D1}")
    assert_equal(pb[0], UInt64(0), "B {}")
    assert_equal(pb[1], UInt64(0), "B {D0, D1}")
    assert_equal(pb[2], UInt64(0), "B {D0}")
    assert_equal(pb[3], UInt64(1), "B {D1}")
    assert_equal(count_disagreements(a, b, s), 2, "A against B")
    assert_equal(count_disagreements(b, a, s), 2, "symmetric")
    assert_equal(count_disagreements(a, a, s), 0, "A against itself")
    assert_equal(count_disagreements(b, b, s), 0, "B against itself")
    print("  crafted chain: 2 disagreements by hand, 0 against itself")


def test_full_window_is_plain() raises:
    var cc = generate_code("surface_z", 5, 5, NoiseParams.uniform(0.005))
    var dem = detector_error_model(cc.circuit)
    dem.detector_coords = cc.detector_coords.copy()
    var s = FrameSimulator(cc.circuit).sample_detectors(20000, 3)
    var plain = SparseBlossomDecoder(MatchingGraph(dem))
    assert_equal(count_disagreements(_window(dem, 100, 100), plain, s), 0, "window >= rounds is plain matching")
    print("  window >= rounds: 0 disagreements with plain matching")


def test_buffer_order() raises:
    # d = 3, rounds 17 (the plan sees 18 = 6d rounds), block = d = 3 rounds:
    # buffer 0 (window 3, step 3), buffer d (6, 3; the paper's schedule), buffer 2d (9, 3)
    var cc = generate_code("surface_z", 3, 17, NoiseParams.uniform(0.005))
    var dem = detector_error_model(cc.circuit)
    dem.detector_coords = cc.detector_coords.copy()
    var s = FrameSimulator(cc.circuit).sample_detectors(200000, 7)
    var plain = SparseBlossomDecoder(MatchingGraph(dem))
    var w = _window(dem, 6, 3)
    var b0 = count_disagreements(_window(dem, 3, 3), plain, s)
    var b1 = count_disagreements(w, plain, s)
    var b2 = count_disagreements(_window(dem, 9, 3), plain, s)
    var fp = count_logical_errors(plain, s)
    var fw = count_logical_errors(w, s)
    print("  d=3 p=0.005 200000 shots: plain", fp, "window 6/3", fw, "Delta-b buffer 0 / 3 / 6:", b0, b1, b2)
    assert_true(b0 >= b1 and b1 >= b2, "Delta-b does not grow with the buffer on these shots")
    # seed 7 gives 65; a property of these shots, not a law (the paper sees 0 at p = 0.001, d >= 13)
    assert_true(b1 > 0, "the window 2d differs from full matching on some shots")
    assert_true(abs(fw - fp) <= b1, "failure difference bounded by Delta-b")
    # observed on these shots (seed 7): Delta-b 14037 / 65 / 0 at buffer 0 / d / 2d, window 17390 against 17381
    assert_equal(b2, 0, "Delta-b at buffer 2d is zero on these shots")
    assert_true(b1 <= 2 * 65, "Delta-b at buffer d within twice the observed 65")
    assert_true(b1 * 1000 <= 200000, "Delta-b at buffer d at most 0.1% of shots")
    assert_true(abs(fw - fp) * 100 <= fp, "window failures within 1% of full matching")


def test_plain_weight_is_optimal() raises:
    # independent oracle for the plain side of Delta-b: same integer weights, other algorithm
    var cc = generate_code("surface_z", 3, 17, NoiseParams.uniform(0.005))
    var dem = detector_error_model(cc.circuit)
    var g = MatchingGraph(dem)
    var sb = SparseBlossomDecoder(g)
    var orc = MatchingOracle(g)
    var s = FrameSimulator(cc.circuit).sample_detectors(2000, 7)
    var checked = 0
    for shot in range(2000):
        var f = s.fired(shot)
        var before = sb.failures
        _ = sb.decode(f)
        if sb.failures != before:
            continue
        assert_equal(sb.last_weight(), orc.optimal_weight(f), "shot " + String(shot) + " weight against MatchingOracle")
        checked += 1
    assert_true(checked >= 1900, "most shots checked")
    print("  plain sparse blossom weight equals MatchingOracle on", checked, "of 2000 shots")


def main() raises:
    test_crafted_chain()
    test_full_window_is_plain()
    test_buffer_order()
    test_plain_weight_is_optimal()
    print("test_qec_window_paired OK")
