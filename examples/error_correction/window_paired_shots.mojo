"""Paired-shot check of the sliding-window decoder against full matching (Delta-b).

Reproduces: Li - Practical Streaming Decoding of Surface Codes on a Single CPU, Table 1 (partly: the analogous window-vs-full Delta-b, not the paper's Delta-b, which also counts exact fusion), at d = 3 and 5
Source: https://arxiv.org/abs/2612.16049
See also: https://arxiv.org/abs/quant-ph/0110143
Framework: QUMO - https://github.com/ANFAIA/QUMO

The sliding window decodes a block of d rounds together with the next d rounds (the buffer),
keeps the corrections of the first block and moves on (`plan_windows(dem, rounds, 2d, d)`,
`SlidingWindowDecoder`). It is an approximation of matching the whole record. Counting failures
hides how often the two differ: a failure lost on one shot and gained on another cancel. Delta-b
counts the shots on which the two predictions differ (`count_disagreements`), on the same samples.

Li reports Delta-b = 0 on 10^8 trajectories at p = 0.1% (d = 13 to 17, 10,000 rounds), and
303 / 76 / 13 of 10^6 at p = 0.3% (d = 13 / 15 / 17). There Delta-b counts trajectories on which any
two of full matching, exact fusion and the window differ, and the setting is a rotated surface code
X-memory with Stim 1.16.0 circuit noise (depolarising after Clifford gates and on data qubits,
independent reset and measurement flips, all four equal to p). Here the memory is surface_z with
QUMO's uniform circuit noise, d = 3 and 5, rounds 6d - 1, so the numbers are not comparable; only
the trend is checked: the window-vs-full Delta-b rises with p, does not grow with the buffer, and is
not zero in general (2 shots at d = 3, p = 0.001; 0 at d = 5, p = 0.001).

The full-matching side has an outside reference: PyMatching 2.4.0 decoding the same shots on the
graph-like detector error model QUMO exports gives the failure counts committed below
(`examples/error_correction/window_paired_shots_ref.py` regenerates them and compares shot by shot).
The plain decoder's weight is checked against `MatchingOracle` (exact dense matching on the same
integer weights) at d = 3.

What this example does not do: the paper's sizes, its ragged last block, the window's committed
weight (Delta-W), the far-boundary flag, or exact fusion.

Checks:
- per (d, p): QUMO's full-matching failures equal PyMatching 2.4.0's on the same shots (tolerance 5 failures for equal-weight ties);
- per (d, p): Delta-b with no buffer >= with a buffer of d rounds >= with 2d rounds;
- per (d, p): the failure counts of the window and of full matching differ by at most Delta-b;
- per (d, p): the window's failures are within 1% of full matching's;
- per (d, p): Delta-b at buffer 2d is zero, and at buffer d is at most twice the observed value and 0.1% of shots;
- per d: a window of all rounds has Delta-b = 0 (p = 0.005);
- per d: Delta-b at buffer d rises from p = 0.001 to p = 0.005;
- d = 3, p = 0.005: the plain decoder's weight equals MatchingOracle's optimum on 2000 shots.

Run: .venv/bin/mojo run -I . examples/error_correction/window_paired_shots.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 300, "requires": [], "args": []}
"""

from qumo.qec.codes import NoiseParams, generate_code
from qumo.qec.dem import DetectorErrorModel, detector_error_model
from qumo.qec.decoders import MatchingGraph, count_logical_errors, count_disagreements
from qumo.qec.sparse_blossom import SparseBlossomDecoder, MatchingOracle
from qumo.qec.window import plan_windows, detector_rounds, SlidingWindowDecoder
from qumo.sim.frame import FrameSimulator
from qumo.testing.checks import CheckLog


def _window(dem: DetectorErrorModel, window: Int, step: Int) raises -> SlidingWindowDecoder[SparseBlossomDecoder]:
    var plan = plan_windows(dem, detector_rounds(dem), window, step)
    var inner = List[SparseBlossomDecoder]()
    for sub in plan.dems:
        inner.append(SparseBlossomDecoder(MatchingGraph(sub)))
    return SlidingWindowDecoder[SparseBlossomDecoder](plan^, inner^)


def main() raises:
    var log = CheckLog("error_correction/window_paired_shots")
    var ps: List[Float64] = [0.001, 0.002, 0.003, 0.005]
    # PyMatching 2.4.0 failures on the same shots (window_paired_shots_ref.py), index = position in ps
    var pm3: List[Int] = [830, 3216, 7059, 17381]
    var pm5: List[Int] = [162, 1298, 4052, 16437]
    # regression guard: buffer-d Delta-b recorded from an earlier QUMO run (not an independent oracle)
    var obs_b1_d3: List[Int] = [2, 7, 22, 65]
    var obs_b1_d5: List[Int] = [0, 3, 9, 84]
    var shots = 200000
    print("surface_z memory, rounds 6d - 1, uniform circuit noise p,", shots, "shots, seed 7, block d rounds")
    print("d p full pymatching window_2d_fails Db_buffer_0 Db_buffer_d Db_buffer_2d")
    for d in [3, 5]:
        var rounds = 6 * d - 1
        var low = 0
        var high = 0
        for i in range(len(ps)):
            var p = ps[i]
            var cc = generate_code("surface_z", d, rounds, NoiseParams.uniform(p))
            var dem = detector_error_model(cc.circuit)
            dem.detector_coords = cc.detector_coords.copy()
            var s = FrameSimulator(cc.circuit).sample_detectors(shots, 7)
            var plain = SparseBlossomDecoder(MatchingGraph(dem))
            var w = _window(dem, 2 * d, d)
            var full = count_logical_errors(plain, s)
            var fw = count_logical_errors(w, s)
            var b0 = count_disagreements(_window(dem, d, d), plain, s)
            var b1 = count_disagreements(w, plain, s)
            var b2 = count_disagreements(_window(dem, 3 * d, d), plain, s)
            var pm = pm3[i] if d == 3 else pm5[i]
            print(d, p, full, pm, fw, b0, b1, b2)
            var tag = "d=" + String(d) + " p=" + String(p)
            # equal-weight ties may be broken differently by the two matchers; the run saw exact agreement, so 5 failures is the allowance
            _ = log.close(tag + " full matching failures vs PyMatching 2.4.0", Float64(full), Float64(pm), 5.0)
            var order_detail = "buffer 0 / d / 2d = " + String(b0) + " / " + String(b1) + " / " + String(b2)
            _ = log.check(tag + " Delta-b does not grow with the buffer", b0 >= b1 and b1 >= b2, order_detail)
            var gap_detail = "window " + String(fw) + " full " + String(full) + " Delta-b " + String(b1)
            _ = log.check(tag + " sanity invariant: |window - full| <= Delta-b", abs(fw - full) <= b1, gap_detail)
            _ = log.check(tag + " window failures within 1% of full matching", abs(fw - full) * 100 <= full, gap_detail)
            var obs_b1 = obs_b1_d3[i] if d == 3 else obs_b1_d5[i]
            _ = log.check(tag + " buffer 2d Delta-b is zero", b2 == 0, "Delta-b 2d = " + String(b2))
            _ = log.check(tag + " regression guard: buffer d Delta-b <= 2x recorded baseline", b1 <= 2 * obs_b1, "Delta-b d = " + String(b1) + " bound " + String(2 * obs_b1))
            _ = log.check(tag + " buffer d Delta-b at most 0.1 % of shots", b1 * 1000 <= shots, "Delta-b d = " + String(b1))
            if i == 0:
                low = b1
            if i == len(ps) - 1:
                high = b1
                var all_rounds = count_disagreements(_window(dem, 1000, 1000), plain, s)
                _ = log.close("d=" + String(d) + " window of all rounds Delta-b", Float64(all_rounds), 0.0, 0.0)
        _ = log.check("d=" + String(d) + " Delta-b rises from p=0.001 to p=0.005", high > low,
                      String(low) + " -> " + String(high))

    # independent oracle for the plain side (same loop as test_plain_weight_is_optimal)
    var cc = generate_code("surface_z", 3, 17, NoiseParams.uniform(0.005))
    var dem = detector_error_model(cc.circuit)
    var g = MatchingGraph(dem)
    var sb = SparseBlossomDecoder(g)
    var orc = MatchingOracle(g)
    var s = FrameSimulator(cc.circuit).sample_detectors(2000, 7)
    var wrong = 0
    var checked = 0
    for shot in range(2000):
        var f = s.fired(shot)
        var before = sb.failures
        _ = sb.decode(f)
        if sb.failures != before:
            continue
        checked += 1
        if sb.last_weight() != orc.optimal_weight(f):
            wrong += 1
    print("d=3 p=0.005: plain weight checked against MatchingOracle on", checked, "shots")
    _ = log.close("d=3 p=0.005 plain weight differs from MatchingOracle", Float64(wrong), 0.0, 0.0)
    log.finish()
