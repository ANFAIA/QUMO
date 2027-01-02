"""Tests for Stim text import, DEM parsing and sampling, the detector lint and windows."""

from std.testing import assert_equal, assert_true
from qumo.ir.circuit import Circuit
from qumo.ir.gates import Op
from qumo.ir.program import MAX_NESTING
from qumo.qec.codes import NoiseParams, generate_code, to_stim
from qumo.qec.dem import detector_error_model
from qumo.qec.decoders import MatchingGraph, count_logical_errors, UnionFindDecoder, graphlike_dem
from qumo.qec.sparse_blossom import SparseBlossomDecoder
from qumo.qec.correlated import CorrelatedMatchingDecoder
from qumo.qec.stim_text import from_stim, parse_dem, sample_dem, _Parser, _Builder, _run_block, _count_unrolled
from qumo.qec.lint import missing_detectors, count_determined_measurements
from qumo.qec.window import plan_windows, detector_rounds, SlidingWindowDecoder
from qumo.sim.frame import FrameSimulator
from qumo.sim.stabilizer import sample_stabilizer


def test_round_trip_generated() raises:
    var cc = generate_code("surface_z", 3, 3, NoiseParams.uniform(0.002))
    var text = to_stim(cc.circuit)
    var back = from_stim(text)
    assert_equal(back.circuit.num_detectors, cc.circuit.num_detectors, "detectors")
    assert_equal(back.circuit.num_measurements, cc.circuit.num_measurements, "records")
    assert_equal(to_stim(back.circuit), text, "text round trip")
    assert_equal(detector_error_model(back.circuit).to_text(), detector_error_model(cc.circuit).to_text(), "same DEM")
    print("  generated circuit survives to_stim -> from_stim")


def test_syntax() raises:
    var text = String("""# comment
QUBIT_COORDS(1, 2) 0
QUBIT_COORDS(3, 4) 1
R 0 1
REPEAT 3 {
    H 0
    CX 0 1
    TICK
    MR 1  # trailing comment
    DETECTOR(1, 0) rec[-1]
    SHIFT_COORDS(0, 1)
}
M 0
OBSERVABLE_INCLUDE(0) rec[-1]
""")
    var cc = from_stim(text)
    assert_equal(cc.circuit.num_detectors, 3, "REPEAT unrolled")
    assert_equal(cc.circuit.num_measurements, 4, "records")
    assert_equal(cc.detector_coords[3 * 2 + 1], 2.0, "SHIFT_COORDS")
    assert_equal(cc.qubit_coords[2], 3.0, "QUBIT_COORDS")
    var hit = 0
    for bad in ["FOO 0", "CX 0 1 2", "H sweep[0]", "CX rec[-1] 0", "DETECTOR rec[-1]", "REPEAT 2 {\nH 0"]:
        try:
            _ = from_stim(bad)
        except e:
            if String(e).startswith("QM-E734"):
                hit += 1
    assert_equal(hit, 6, "QM-E734 on unsupported input")
    print("  syntax, REPEAT, coordinates, errors")


def test_mpp_and_friends() raises:
    # Bell pair: XX and ZZ are +1, deterministically, with inversions
    var c = from_stim("H 0\nCX 0 1\nMPP X0*X1 Z0*Z1 !Y0*Y1\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]").circuit.copy()
    var fs = FrameSimulator(c)
    var s = fs.sample_detectors(4096, 1)
    for shot in range(4096):
        assert_equal(len(s.fired(shot)), 0, "Pauli products deterministic")
    assert_equal(c.count(Op.MEASURE), 3, "one record per product")
    var mx = sample_stabilizer(from_stim("RX 0\nMX 0\nRY 1\nMY 1\nMR 2\nMRX 3").circuit.copy(), 16, 2)
    assert_equal(len(mx.counts), 2, "MX, MY of their own eigenstates are fixed, MRX is random")
    # M(p) flips the record, not the qubit: two reads in a row disagree at rate 2p(1-p)
    var flip = from_stim("R 0\nM(0.2) 0\nM 0\nDETECTOR rec[-1] rec[-2]").circuit.copy()
    var fl = FrameSimulator(flip).sample_detectors(100000, 3)
    var count = 0
    for shot in range(100000):
        count += len(fl.fired(shot))
    assert_true(abs(Float64(count) / 100000.0 - 0.2) < 0.01, "record flip only: " + String(count))
    print("  MPP, MX, MY, RX, RY, MR, M(p)")


def test_pauli_channel_2_and_e() raises:
    # PAULI_CHANNEL_2 with only XZ: X on 0 and Z on 1
    var pc = String("PAULI_CHANNEL_2(0, 0, 0, 0, 0, 0, 0.3, 0, 0, 0, 0, 0, 0, 0, 0) 0 1\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]")
    var c = from_stim(pc).circuit.copy()
    var s = FrameSimulator(c).sample_detectors(100000, 5)
    var d0 = 0
    var d1 = 0
    for shot in range(100000):
        d0 += 1 if s.get(shot, 0) else 0
        d1 += 1 if s.get(shot, 1) else 0
    assert_true(abs(Float64(d0) / 100000.0 - 0.3) < 0.01, "X on qubit 0")
    assert_equal(d1, 0, "Z on qubit 1 is invisible to M")
    assert_true("PAULI_CHANNEL_2(" in to_stim(c), "export")
    var dem = detector_error_model(c)
    assert_equal(dem.num_errors(), 1, "one mechanism")
    # E: correlated X0 X1, ELSE: X2
    var e = from_stim("E(0.25) X0 X1\nELSE_CORRELATED_ERROR(0.5) X2\nM 0 1 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]").circuit.copy()
    var se = FrameSimulator(e).sample_detectors(100000, 7)
    var both = 0
    var third = 0
    var clash = 0
    for shot in range(100000):
        var a = se.get(shot, 0)
        var b = se.get(shot, 1)
        var t = se.get(shot, 2)
        assert_true(a == b, "correlated")
        both += 1 if a else 0
        third += 1 if t else 0
        clash += 1 if a and t else 0
    assert_true(abs(Float64(both) / 100000.0 - 0.25) < 0.01, "E rate")
    assert_true(abs(Float64(third) / 100000.0 - 0.375) < 0.01, "ELSE rate 0.75 * 0.5")
    assert_equal(clash, 0, "ELSE never fires after E")
    var tab = sample_stabilizer(from_stim("E(1) X0 Z1\nM 0 1").circuit.copy(), 8, 1)
    assert_equal(len(tab.counts), 1, "tableau takes E")
    assert_true("E(0.5) X0 Y2 Z3" in to_stim(from_stim("E(0.5) X0 Y2 Z3").circuit.copy()), "E export")
    print("  PAULI_CHANNEL_2, E, ELSE_CORRELATED_ERROR")


def test_correlated_p0_p1_chain() raises:
    # E(0) never fires and must not disturb the chain; E(1) always fires
    var n = 100000
    var zero = FrameSimulator(from_stim("E(0) X0\nM 0\nDETECTOR rec[-1]").circuit.copy()).sample_detectors(n, 21)
    var fired0 = 0
    for shot in range(n):
        fired0 += len(zero.fired(shot))
    assert_equal(fired0, 0, "E(0) never fires")
    var one = FrameSimulator(from_stim("E(1) X0\nM 0\nDETECTOR rec[-1]").circuit.copy()).sample_detectors(n, 22)
    var fired1 = 0
    for shot in range(n):
        fired1 += len(one.fired(shot))
    assert_equal(fired1, n, "E(1) always fires")
    # E(0) then ELSE(0.5): the ELSE fires on about half the shots, E's chain never blocks it
    var ez = FrameSimulator(from_stim("E(0) X0\nELSE_CORRELATED_ERROR(0.5) X1\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]").circuit.copy()).sample_detectors(n, 23)
    var else_hits = 0
    var e_hits = 0
    for shot in range(n):
        e_hits += 1 if ez.get(shot, 0) else 0
        else_hits += 1 if ez.get(shot, 1) else 0
    assert_equal(e_hits, 0, "E(0) never fires before ELSE")
    assert_true(abs(Float64(else_hits) / Float64(n) - 0.5) < 0.01, "ELSE(0.5) after E(0): " + String(else_hits))
    # E(1) then ELSE(1): the chain is set by E, so ELSE never fires
    var eo = FrameSimulator(from_stim("E(1) X0\nELSE_CORRELATED_ERROR(1) X1\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]").circuit.copy()).sample_detectors(n, 24)
    var first = 0
    var second = 0
    for shot in range(n):
        first += 1 if eo.get(shot, 0) else 0
        second += 1 if eo.get(shot, 1) else 0
    assert_equal(first, n, "E(1) fires on every shot")
    assert_equal(second, 0, "ELSE(1) never fires after E(1)")
    print("  E(0), E(1), E(0)+ELSE(0.5), E(1)+ELSE(1)")


def test_dem_text() raises:
    var cc = generate_code("surface_z", 5, 5, NoiseParams.uniform(0.003))
    var dem = detector_error_model(cc.circuit)
    var text = dem.to_text()
    var back = parse_dem(text)
    assert_equal(back.num_detectors, dem.num_detectors, "detectors")
    assert_equal(back.num_observables, dem.num_observables, "observables")
    assert_equal(back.num_errors(), dem.num_errors(), "errors")
    for i in range(dem.num_errors()):
        assert_equal(back.errors[i].dets, dem.errors[i].dets, "symptom")
        assert_equal(back.errors[i].obs, dem.errors[i].obs, "observables")
        assert_equal(len(back.errors[i].comp_dets), len(dem.errors[i].comp_dets), "decomposition")
    var rep = parse_dem("detector D0\nlogical_observable L0\nrepeat 3 {\n  error(0.5) D0 ^ D1 L0\n  shift_detectors 2\n}\nerror(0.25) D0")
    assert_equal(rep.num_errors(), 4, "repeat expanded")
    assert_equal(rep.errors[3].dets[0], 6, "shift accumulates")
    assert_equal(rep.errors[1].dets, [2, 3], "XOR of the pieces")
    var hit = False
    try:
        _ = parse_dem("error(0.1) Q3")
    except e:
        hit = String(e).startswith("QM-E735")
    assert_true(hit, "QM-E735")
    print("  parse_dem round trip, repeat, shift_detectors")


def test_dem_sampler() raises:
    var cc = generate_code("surface_z", 3, 3, NoiseParams.uniform(0.01))
    var dem = detector_error_model(cc.circuit)
    var shots = 500000
    var a = sample_dem(dem, shots, 11)
    var b = FrameSimulator(cc.circuit).sample_detectors(shots, 13)
    var worst = 0.0
    for d in range(dem.num_detectors):
        var ca = 0
        var cb = 0
        for s in range(shots):
            ca += 1 if a.get(s, d) else 0
            cb += 1 if b.get(s, d) else 0
        worst = max(worst, abs(Float64(ca - cb)) / Float64(shots))
    assert_true(worst < 0.004, "detector marginals agree with the frames: " + String(worst))
    print("  sample_dem marginals vs frames: worst", worst)


def test_missing_detectors() raises:
    var cc = generate_code("surface_z", 3, 3, NoiseParams.noiseless())
    var full = cc.circuit.copy()
    assert_equal(len(missing_detectors(full)), 0, "a complete circuit misses nothing")
    # drop one detector
    var dropped = full.empty_like()
    dropped.records = full.records.copy()
    dropped.num_measurements = full.num_measurements
    dropped.num_observables = full.num_observables
    var skipped = False
    var count = 0
    for g in full.ops:
        if g.kind == Op.DETECTOR and not skipped and count == 4:
            skipped = True
            continue
        if g.kind == Op.DETECTOR:
            count += 1
            var h = g.copy()
            h.q2 = dropped.num_detectors
            dropped.num_detectors += 1
            dropped.append(h)
            continue
        dropped.append(g)
    var miss = missing_detectors(dropped)
    assert_equal(len(miss), 1, "the deleted detector is found")
    assert_true(count_determined_measurements(full) >= full.num_detectors, "determined measurements")
    print("  missing_detectors finds a deleted detector:", len(miss), "of", full.num_detectors)


def test_window_equals_plain_at_full_size() raises:
    var cc = generate_code("surface_z", 5, 5, NoiseParams.uniform(0.005))
    var dem = detector_error_model(cc.circuit)
    dem.detector_coords = cc.detector_coords.copy()
    var rounds = detector_rounds(dem)
    var plan = plan_windows(dem, rounds, 100, 100)
    assert_equal(len(plan.dems), 1, "one window")
    var inner = List[SparseBlossomDecoder]()
    inner.append(SparseBlossomDecoder(MatchingGraph(plan.dems[0])))
    var w = SlidingWindowDecoder[SparseBlossomDecoder](plan^, inner^)
    var s = FrameSimulator(cc.circuit).sample_detectors(20000, 3)
    var plain = SparseBlossomDecoder(MatchingGraph(dem))
    for shot in range(20000):
        var f = s.fired(shot)
        assert_equal(w.decode(f), plain.decode(f), "window = rounds is the plain decoder")
    print("  window >= rounds equals plain matching")


def window_errors(d: Int, rounds: Int, p: Float64, window: Int, step: Int, shots: Int) raises -> Tuple[Int, Int, Int]:
    var cc = generate_code("surface_z", d, rounds, NoiseParams.uniform(p))
    var dem = detector_error_model(cc.circuit)
    dem.detector_coords = cc.detector_coords.copy()
    var plan = plan_windows(dem, detector_rounds(dem), window, step)
    var inner = List[SparseBlossomDecoder]()
    for sub in plan.dems:
        inner.append(SparseBlossomDecoder(MatchingGraph(sub)))
    var chunks = len(inner)
    var w = SlidingWindowDecoder[SparseBlossomDecoder](plan^, inner^)
    var s = FrameSimulator(cc.circuit).sample_detectors(shots, 9)
    var plain = count_logical_errors(SparseBlossomDecoder(MatchingGraph(dem)), s)
    return (count_logical_errors(w, s), plain, chunks)


def test_window_approaches_plain() raises:
    var d = 5
    var rounds = 24
    var shots = 40000
    var narrow = window_errors(d, rounds, 0.004, 5, 5, shots)
    var mid = window_errors(d, rounds, 0.004, 7, 2, shots)
    var wide = window_errors(d, rounds, 0.004, 13, 4, shots)
    print("  d=5, 24 rounds: plain", narrow[1], "window 5/5", narrow[0], "7/2", mid[0], "13/4", wide[0], "decoders", wide[2])
    assert_true(narrow[0] > mid[0], "committing at the window edge is worse")
    assert_true(Float64(wide[0]) < 1.25 * Float64(wide[1]) + 20, "a wide window is close to plain")
    var hit = False
    try:
        var cc = generate_code("surface_z", 3, 3, NoiseParams.uniform(0.01))
        _ = plan_windows(detector_error_model(cc.circuit), List[Int](), 3, 1)
    except e:
        hit = String(e).startswith("QM-E736")
    assert_true(hit, "QM-E736")
    print("  wide windows approach plain matching")


def _fired(*ids: Int) -> List[Int]:
    var out = List[Int]()
    for i in ids:
        out.append(i)
    return out^


def test_dem_piece_without_detectors() raises:
    # "D0 ^ L0": the second piece only carries an observable; it folds into the D0 piece
    var dem = parse_dem("error(0.1) D0 ^ L0\nerror(0.1) D0 D1\nerror(0.1) D1")
    var g = MatchingGraph(dem)
    assert_equal(g.num_edges(), 3, "edges")
    var mw = SparseBlossomDecoder(g)
    assert_equal(mw.decode(_fired(0)), UInt64(1), "mwpm: {D0} flips L0")
    var uf = UnionFindDecoder(g.copy())
    assert_equal(uf.decode(_fired(0)), UInt64(1), "union-find: {D0} flips L0")
    var cm = CorrelatedMatchingDecoder(dem)
    assert_equal(cm.decode(_fired(0)), UInt64(1), "correlated: {D0} flips L0")
    # leading empty piece, and an empty piece between two real ones
    var dem2 = parse_dem("error(0.1) L0 ^ D0\nerror(0.1) D0 ^ L0 ^ D1")
    var g2 = MatchingGraph(dem2)
    assert_equal(g2.num_edges(), 2, "edges 2")
    # no detector at all: undetectable, skipped
    var dem3 = parse_dem("error(0.1) L0\nerror(0.1) ^ L0\nerror(0.2) D0")
    var g3 = MatchingGraph(dem3)
    assert_equal(g3.num_edges(), 1, "undetectable mechanisms add no edge")
    assert_equal(g3.num_undetectable, 2, "counted")
    var mw3 = SparseBlossomDecoder(g3)
    assert_equal(mw3.decode(_fired(0)), UInt64(0), "no flip")
    var cm3 = CorrelatedMatchingDecoder(dem3)
    assert_equal(cm3.decode(_fired(0)), UInt64(0), "correlated no flip")
    # the exported graph-like text agrees with the graph
    var gl = graphlike_dem(dem)
    assert_equal(MatchingGraph(gl).num_edges(), 3, "graphlike_dem keeps the edges")
    assert_equal(len(gl.errors[0].comp_dets), 0, "graphlike_dem: folded piece is a plain error")
    assert_equal(gl.errors[0].obs, UInt64(1), "observable kept")
    print("  DEM pieces without detectors fold into a neighbour or are skipped")


def test_dem_piece_with_three_detectors() raises:
    # a piece with 3 detectors is decomposed against existing edges like an undecomposed hyperedge
    var text = "error(0.1) D0 D1\nerror(0.1) D2\nerror(0.01) D0 D1 D2 ^ D3\nerror(0.1) D3"
    var dem = parse_dem(text)
    var g = MatchingGraph(dem)
    assert_equal(g.num_hyperedges, 1, "counted once")
    assert_equal(g.num_dropped, 0, "decomposed, not dropped")
    assert_equal(g.num_edges(), 3, "no new edges")
    assert_true(g.ep[g.edge_between(2, g.boundary)] > 0.1, "D2 edge got the 3-detector piece's probability")
    assert_true(g.ep[g.edge_between(3, g.boundary)] > 0.1, "D3 edge got the second piece")
    var gl = graphlike_dem(dem)
    for c in gl.errors[2].comp_dets:
        assert_true(len(c) <= 2, "exported pieces are graph-like")
    assert_equal(MatchingGraph(gl).num_dropped, 0, "re-import is stable")
    var cm = CorrelatedMatchingDecoder(dem)
    assert_equal(cm.decode(_fired(2, 3)), UInt64(0), "correlated runs")
    # a piece that cannot be decomposed is dropped and counted, not lost silently
    var g2 = MatchingGraph(parse_dem("error(0.1) D0\nerror(0.1) D0 D1 D2 ^ D3\nerror(0.1) D3"))
    assert_equal(g2.num_dropped, 1, "undecomposable piece is counted as dropped")
    print("  DEM pieces with 3 detectors follow the hyperedge rule")


def _nest(open_line: String, body: String, depth: Int) -> String:
    """`open_line {` repeated `depth` times around `body`."""
    var text = String("")
    for _ in range(depth):
        text += open_line + " {\n"
    text += body
    for _ in range(depth):
        text += "}\n"
    return text^


def _circuit_error(text: String) -> String:
    try:
        _ = from_stim(text)
    except e:
        return String(e)
    return ""


def _dem_error_of(text: String) -> String:
    try:
        _ = parse_dem(text)
    except e:
        return String(e)
    return ""


def _over(line: Int) -> String:
    return "QM-E734: Stim circuit line " + String(line) + ": more than 50000000 instructions after unrolling. Hint: lower the REPEAT counts."


def _unrolled(text: String, budget: Int, mut total: Int) raises -> Int:
    """`_count_unrolled` over all of `text`: 0, the line at which it passes `budget`, or -1."""
    var p = _Parser(text, False)
    total = 0
    return _count_unrolled(p, 0, len(p.lines), 0, total, budget)


def _run_count(text: String) raises -> Int:
    """What `_run_block` charges for `text`, which must import, read from its builder."""
    var p = _Parser(text, False)
    var b = _Builder(4)
    _run_block(p, 0, len(p.lines), b, 0)
    return b.count


def test_unrolled_count() raises:
    """`from_stim` counts the unrolled lines before it builds any. The count is the one
    _run_block charges: each line it runs (a REPEAT line too) and each pass of a REPEAT;
    the closing } is not run, nor is the body of a REPEAT 0."""
    var texts: List[String] = [
        "H 0\n",
        "REPEAT 0 {\n  H 0\n}\n",
        "REPEAT 3 {\n}\n",
        "REPEAT 3 {\n  H 0\n}\n",
        "REPEAT 2 {\n  REPEAT 3 {\n    H 0\n    X 0\n  }\n}\nM 0\n",
        "REPEAT 2 {\n  REPEAT 0 {\n    FOO 0\n  }\n}\n",
        "repeat 0002 {\n  H 0\n}\n",
        "R 0 1\nREPEAT 3 {\n  H 0\n  CX 0 1\n  TICK\n  MR 1\n  DETECTOR(1, 0) rec[-1]\n  SHIFT_COORDS(0, 1)\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
        _nest("REPEAT 1", "H 0\n", MAX_NESTING),
    ]
    var want: List[Int] = [1, 1, 4, 7, 24, 5, 5, 25, 2 * MAX_NESTING + 1]
    var total = 0
    for k in range(len(texts)):
        assert_equal(_unrolled(texts[k], 50_000_000, total), 0, texts[k])
        assert_equal(total, want[k], "count of " + texts[k])
        assert_equal(_run_count(texts[k]), want[k], "_run_block charges the same for " + texts[k])
    # every budget below the size: the line of the charge that passes it, in _run_block's order
    var nested = String("REPEAT 2 {\n  REPEAT 2 {\n  }\n  H 0\n}\n")
    var order: List[Int] = [1, 1, 2, 2, 2, 4, 1, 2, 2, 2, 4]
    for k in range(len(order)):
        assert_equal(_unrolled(nested, k, total), order[k], "line of charge " + String(k + 1))
    assert_equal(_unrolled(nested, len(order), total), 0, "fits at exactly its size")
    assert_equal(total, len(order))
    assert_equal(_run_count(nested), len(order))
    # past the budget: exact while it fits in the given budget, refused without overflow beyond
    assert_equal(_unrolled(_nest("REPEAT 2", "H 0\n", 25), 999_999_999_999_999_999, total), 0)
    assert_equal(total, 4 * (1 << 25) - 3, "25 nested REPEAT 2: 4 * 2^25 - 3")
    assert_true(_unrolled(_nest("REPEAT 999999999999999999", "H 0\n", MAX_NESTING), 999_999_999_999_999_999, total) > 0, "saturates")
    # a structural error that comes first is left to _run_block (-1), one that comes later is not reached
    assert_equal(_unrolled("REPEAT 2 {\nH 0\n", 50_000_000, total), -1, "unclosed")
    assert_equal(_unrolled("H 0\n}\n", 50_000_000, total), -1, "stray }")
    assert_equal(_unrolled("REPEAT x {\nH 0\n}\n", 50_000_000, total), -1, "bad count")
    assert_equal(_unrolled(_nest("REPEAT 1", "H 0\n", MAX_NESTING + 1), 50_000_000, total), -1, "too deep")
    assert_equal(_unrolled("REPEAT 3 {\nH 0\n}\n}\n", 4, total), 2, "the budget is passed before the stray }")
    print("  unrolled size counted as _run_block charges it")


def test_nesting_and_budget() raises:
    # nesting: MAX_NESTING levels parse, one more is QM-E734 / QM-E735
    var c = from_stim(_nest("REPEAT 1", "H 0\n", MAX_NESTING)).circuit.copy()
    assert_equal(c.count(Op.H), 1, "innermost body once per level")
    assert_equal(_circuit_error(_nest("REPEAT 1", "H 0\n", MAX_NESTING)), "", "circuit at the limit parses")
    var over = _circuit_error(_nest("REPEAT 1", "H 0\n", MAX_NESTING + 1))
    assert_true(over.startswith("QM-E734") and String(MAX_NESTING) in over, "circuit one past the limit: " + over)
    assert_equal(_dem_error_of(_nest("repeat 1", "error(0.1) D0\n", MAX_NESTING)), "", "DEM at the limit parses")
    var dem_over = _dem_error_of(_nest("repeat 1", "error(0.1) D0\n", 3000))
    assert_true(dem_over.startswith("QM-E735") and String(MAX_NESTING) in dem_over, "DEM far past the limit: " + dem_over)
    # budget: a DEM repeat that expands past the budget is refused before it fills memory
    var big = _dem_error_of("repeat 1000000000 {\nerror(0.1) D0\n}\n")
    assert_true(big.startswith("QM-E735") and "instructions after unrolling" in big, "DEM budget: " + big)
    var empty = _circuit_error("REPEAT 1000000000 {\n}\nH 0\n")
    assert_equal(empty, _over(1), "empty REPEAT bodies are charged too")
    # the unrolled size is counted before a line runs: each body below fails on its first run,
    # so only the count can give the budget error (main ran it and gave the X_ERROR error)
    assert_equal(_circuit_error("REPEAT 1000000000 {\nX_ERROR(2) 0\n}\n"), _over(2), "counted before it runs")
    assert_equal(_circuit_error(_nest("REPEAT 2", "X_ERROR(2) 0\n", 25)), _over(26), "nested, counted before it runs")
    assert_equal(_circuit_error("X_ERROR(2) 0\nREPEAT 1000000000 {\nH 0\n}\n"), _over(2), "the size comes before errors of lines that run")
    # the name rule of _split_instruction: arguments and any case make a REPEAT, a tag does not;
    # a line named } that is not exactly } closes nothing and is a stray }
    assert_equal(_circuit_error("REPEAT(1) 1000000000 {\nX_ERROR(2) 0\n}\n"), _over(2), "a REPEAT with arguments is counted")
    assert_equal(_circuit_error("Repeat 1000000000 {\nX_ERROR(2) 0\n}\n"), _over(2), "a REPEAT in any case is counted")
    assert_true("line 1: '{' is not a qubit target" in _circuit_error("REPEAT[t] 1000000000 {\nH 0\n}\n"), "a tagged REPEAT is not a REPEAT")
    assert_true("line 2: unexpected '}'" in _circuit_error("H 0\n} 3\nREPEAT 1000000000 {\nH 0\n}\n"), "} 3 is a stray }")
    # the same message and line as when the counter crossed while building (seconds and gigabytes each on main)
    assert_equal(_circuit_error("REPEAT 1000000000 {\nH 0\n}\n"), _over(2), "REPEAT 1000000000 { H 0 }")
    assert_equal(_circuit_error("REPEAT 25000000 {\nH 0\n}\n"), _over(2), "one past the budget")
    assert_equal(_circuit_error(_nest("REPEAT 2", "H 0\n", 25)), _over(26), "25 nested REPEAT 2")
    assert_equal(_circuit_error(_nest("REPEAT 2", "H 0\n", 24)), _over(23), "24 nested REPEAT 2")
    assert_equal(_circuit_error(_nest("REPEAT 999999999999999999", "H 0\n", MAX_NESTING)), _over(MAX_NESTING + 1), "counts multiply past Int")
    assert_equal(_circuit_error("REPEAT 999999999999999999 {\nREPEAT 999999999999999999 {\nH 0\n}\n}\n"), _over(3), "two huge counts")
    assert_equal(_circuit_error("REPEAT 1000000000 {\nH 0\n}\n}\n"), _over(2), "the budget is passed before the stray }")
    # a structural error that comes before the budget is passed keeps its message
    var deep = _circuit_error(_nest("REPEAT 1000000000", "H 0\n", MAX_NESTING + 1))
    assert_true(deep.startswith("QM-E734: Stim circuit line " + String(MAX_NESTING + 1) + ": REPEAT nested deeper"), deep)
    assert_true("line 2: unexpected '}'" in _circuit_error("H 0\n}\nREPEAT 1000000000 {\nH 0\n}\n"), "stray } first")
    assert_true("line 2: REPEAT block is not closed" in _circuit_error("REPEAT 1000000000 {\nREPEAT 3\n}\n"), "unclosed inner block first")
    # at the budget: empty bodies build nothing, so these run in _run_block too (about 0.2 s each)
    assert_equal(_circuit_error("REPEAT 49999999 {\n}\n"), "", "exactly 50000000 lines import")
    assert_equal(_circuit_error("REPEAT 50000000 {\n}\n"), _over(1), "50000001 lines do not")
    assert_equal(_circuit_error("REPEAT 2 {\nREPEAT 24999997 {\n}\n}\n"), "", "49999999 lines, nested, import")
    assert_equal(_circuit_error("REPEAT 2 {\nREPEAT 24999998 {\n}\n}\n"), _over(2), "50000001 lines, nested, do not")
    # normal repeated circuits are unaffected
    var rep = from_stim("H 0\nREPEAT 2000 {\n  X 0\n  TICK\n}\nH 0\n").circuit.copy()
    assert_equal(rep.count(Op.X), 2000, "REPEAT 2000 unrolled")
    print("  nesting limit, repeat budget, normal repeats")


def test_tags_and_bad_arguments_are_coded() raises:
    """A `(` inside a tag used to split the instruction name, and a non-number argument
    raised an uncoded "String is not convertible to float"."""
    for src in ["I[R_Z(theta=0.25*pi)] 0\nM 0\n", "H[mine] 0\n", "X_ERROR[a b](0.1) 0\n",
                "X_ERROR(abc) 0\n", "I[unterminated(1) 0\n"]:
        var message = String()
        try:
            _ = from_stim(src)
        except e:
            message = String(e)
        assert_true(message.startswith("QM-E734: Stim circuit line 1: "), src + " -> " + message)
    var tagged = String()
    try:
        _ = from_stim("I[R_Z(theta=0.25*pi)] 0\n")
    except e:
        tagged = String(e)
    assert_true("I[R_Z(theta=0.25*pi)]" in tagged, "the message names the whole instruction: " + tagged)
    print("  tags and bad arguments give QM-E734")


def _with_byte_80(s: String) -> String:
    """`s` with each `~` replaced by the byte 0x80, which starts no UTF-8 character. Raw bytes
    reach `qumo_stim_import` unchanged through the MCP reader and the JSON parser."""
    var out = List[UInt8]()
    for b in s.as_bytes():
        out.append(UInt8(0x80) if Int(b) == ord("~") else b)
    return String(unsafe_from_utf8=Span(out))


def _coded(text: String, dem: Bool, line: Int) raises -> String:
    """The error of `text`, checked to be QUMO's own code on `line`."""
    var e = _dem_error_of(text) if dem else _circuit_error(text)
    var head = String("QM-E735: detector error model line ") if dem else String("QM-E734: Stim circuit line ")
    assert_true(e.startswith(head + String(line) + ": "), repr(text) + " -> " + e)
    return e


def test_non_ascii_and_bad_numbers_are_coded() raises:
    """The parsers cut lines by bytes: a cut inside a non-ASCII character stopped the process
    (SIGILL), a number that was not plain digits raised the standard library's uncoded error
    (QM-E999), and a missing count or an odd number of pair targets read past the target list."""
    # non-ASCII outside a comment: the line and the character, by code point
    assert_true("'\u00e9' (U+00E9)" in _coded("MPP \u00e90\n", False, 1), "names the character")
    _ = _coded("E(0.1) \u00e90\n", False, 1)
    _ = _coded("H \u00e9\n", False, 1)
    _ = _coded("\u00e9 0\n", False, 1)
    _ = _coded("M 0\nDETECTOR rec[-\u00e9]\n", False, 2)
    assert_true("'\\u00a0' (U+00A0)" in _coded("H 0\nH\u00a00\n", False, 2), "an invisible character is escaped")
    assert_true("(U+2212)" in _coded("M 0\nDETECTOR rec[\u22121]\n", False, 2), "a look-alike minus")
    _ = _coded("detector \u00e90\n", True, 1)
    _ = _coded("logical_observable \u00e9\n", True, 1)
    _ = _coded("error(0.1) D\u00e9\n", True, 1)
    # bytes that are not UTF-8, also on a line that starts inside a character and has a comment
    assert_true("'\\x80'" in _coded(_with_byte_80("~# x\n"), False, 1), "the byte is escaped")
    _ = _coded(_with_byte_80("H 0\n~#\n"), False, 2)
    _ = _coded(_with_byte_80("MPP ~0\n"), False, 1)
    _ = _coded(_with_byte_80("~# x\n"), True, 1)
    assert_equal(from_stim(_with_byte_80("H 0  # ~\n")).circuit.num_qubits, 1, "a comment may hold any byte")
    # numbers: plain decimal digits; record lookbacks from 1; qubit targets up to 2^24 - 1, as in Stim
    for bad in ["M 0\nDETECTOR rec[-]\n", "M 0\nDETECTOR rec[-0]\n", "M 0\nDETECTOR rec[--1]\n",
                "M 0\nDETECTOR rec[-+1]\n", "M 0\nDETECTOR rec[-99999999999999999999]\n",
                "M 0\nOBSERVABLE_INCLUDE(-1) rec[-1]\n", "M 0\nOBSERVABLE_INCLUDE(0.5) rec[-1]\n",
                "M 0\nOBSERVABLE_INCLUDE(nan) rec[-1]\n"]:
        _ = _coded(bad, False, 2)
    for bad in ["H !\n", "H 99999999999999999999\n", "H 16777216\n", "REPEAT {\nH 0\n}\n", "REPEAT\nH 0\n}\n",
                "REPEAT -2 {\nH 0\n}\n", "DEPOLARIZE2(0.1) 0\n", "MXX 0\n", "MZZ 0 1 2\n",
                "PAULI_CHANNEL_2(0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01) 0 1 2\n"]:
        _ = _coded(bad, False, 1)
    for bad in ["detector D\n", "detector X5\n", "repeat {\nerror(0.1) D0\n}\n", "repeat\nerror(0.1) D0\n}\n",
                "shift_detectors x\n", "shift_detectors -3\n", "error(0.1) D-1\n", "error(0.1) L-1\n", "error(0.1) L\n",
                "error(0.1) D+1\n", "error(0.1) D1_0\n", "error(0.1) D99999999999999999999\n"]:
        _ = _coded(bad, True, 1)
    # main read `detector L0` as D0 and `logical_observable D0` as L0; the hint names the prefix that was expected
    assert_true("Hint: targets look like D3," in _coded("detector L0\n", True, 1), "detector takes D")
    assert_true("Hint: targets look like L3," in _coded("logical_observable D0\n", True, 1), "logical_observable takes L")
    # shifts that add up past 999999999999999999 are refused, though each one alone is in range
    _ = _coded("shift_detectors 999999999999999999\nshift_detectors 1\n", True, 2)
    # a number of 19 or more digits after leading zeros is refused, and the message gives the range
    assert_true("from 0 to 999999999999999999" in _coded("REPEAT 1000000000000000000 {\nH 0\n}\n", False, 1), "REPEAT range")
    assert_true("up to 999999999999999999" in _coded("error(0.1) D1000000000000000000\n", True, 1), "id range")
    # valid text is read as before: non-ASCII in comments, leading zeros, REPEAT 0, lower-case DEM ids
    var c = from_stim("H 0  # caf\u00e9\nREPEAT 2 {  # \u00e9\n  M 00\n}\nREPEAT 0 {\n  H 1\n}\nOBSERVABLE_INCLUDE(3) rec[-1]\n").circuit.copy()
    assert_equal(c.num_measurements, 2, "comments may hold non-ASCII text")
    assert_equal(c.num_observables, 4, "OBSERVABLE_INCLUDE(3)")
    assert_equal(c.num_qubits, 2, "qubits named inside REPEAT 0 still count")
    var z = from_stim("H 0000000000000000000001\nREPEAT 0000000000000000000002 {\n  M 0\n}\nDETECTOR rec[-0000000000000000000001]\n").circuit.copy()
    assert_equal(z.num_qubits, 2, "leading zeros do not count against the 18 digits")
    assert_equal(z.num_measurements, 2, "REPEAT 000...2")
    assert_equal(z.num_detectors, 1, "rec[-000...1]")
    assert_equal(parse_dem("error(0.1) D0000000000000000000001\n").num_detectors, 2, "D000...1")
    assert_equal(parse_dem("detector d0\n").num_detectors, 1, "Stim takes d0")
    assert_equal(parse_dem("logical_observable l0\n").num_observables, 1, "Stim takes l0")
    var d = parse_dem("shift_detectors(0, 0, 1) 4\ndetector(1, 0, 0) D0\nerror(0.1) D0 L0  # caf\u00e9\n")
    assert_equal(d.num_detectors, 5, "shift_detectors with coordinates")
    assert_equal(d.num_observables, 1, "L0")
    assert_equal(d.errors[0].dets, [4], "D0 after the shift")
    print("  non-ASCII text, bad numbers and odd pairs give QM-E734 / QM-E735")


def test_safety_regressions() raises:
    from qumo.qec.dem import DetectorErrorModel, DemError
    # 1. Inverted noisy measurement M(p) !0 must keep the inversion.
    var inv_c = from_stim("M(0.01) !0\n").circuit.copy()
    var ms = FrameSimulator(inv_c).sample_measurements(20000, 42)
    var f1 = ms.fraction_one(0)
    assert_true(f1 > 0.97 and f1 < 0.998, "M(0.01) !0 fraction_one expected ~0.99, got " + String(f1))

    # 2. Stray unmatched '}' raises QM-E734 / QM-E735.
    _ = _coded("H 0\n}\n", False, 2)
    _ = _coded("error(0.1) D0\n}\n", True, 2)

    # 3. logical_observable L64 rejected with QM-E735.
    _ = _coded("logical_observable L64\n", True, 1)

    # 4. Lowercase d/l targets and repeated detectors in one component (XOR-cancelled).
    var d_low = parse_dem("error(0.1) d0 d0 d1 l0\n")
    assert_equal(d_low.num_detectors, 2)
    assert_equal(d_low.num_observables, 1)
    assert_equal(d_low.errors[0].dets, [1], "D0 D0 cancels in parse_dem")
    assert_equal(d_low.errors[0].obs, UInt64(1), "l0 parsed")

    # 5. Invalid probabilities rejected in from_stim, parse_dem, and sample_dem.
    for bad in ["X_ERROR(-0.1) 0\n", "X_ERROR(1.5) 0\n", "X_ERROR(nan) 0\n",
                "DEPOLARIZE1(nan) 0\n", "PAULI_CHANNEL_1(0.5, 0.5, 0.5) 0\n",
                "PAULI_CHANNEL_2(0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1) 0 1\n",
                "M(-0.1) 0\n", "M(nan) 0\n", "MPP(1.2) Z0\n"]:
        _ = _coded(bad, False, 1)
    for bad in ["error(-0.1) D0\n", "error(1.5) D0\n", "error(nan) D0\n"]:
        _ = _coded(bad, True, 1)

    # 6. sample_dem handles tiny p=1e-300, p=1.0, shots=0, and rejects shots<0 / NaN p.
    var d_tiny = parse_dem("error(1e-300) D0 L0\n")
    var s_tiny = sample_dem(d_tiny, 1000, 7)
    assert_equal(s_tiny.num_detection_events(), 0, "p=1e-300 no OOB / no events")
    var d_one = parse_dem("error(1.0) D0 L0\n")
    var s_one = sample_dem(d_one, 128, 7)
    assert_equal(s_one.num_detection_events(), 128, "p=1.0 fires on all 128 shots")
    assert_equal(s_one.observable_flip_count(0), 128)
    var s_zero = sample_dem(d_one, 0, 7)
    assert_equal(s_zero.shots, 0)

    var neg_shots = False
    try:
        _ = sample_dem(d_one, -1, 7)
    except e:
        neg_shots = True
        assert_true(String(e).startswith("QM-E913"), "negative shots: " + String(e))
    assert_true(neg_shots, "sample_dem shots=-1 must raise QM-E913")

    var d_nan = DetectorErrorModel(1, 1)
    d_nan.errors.append(DemError(Float64(0.0) / Float64(0.0), [0], UInt64(1)))
    var nan_raised = False
    try:
        _ = sample_dem(d_nan, 10, 7)
    except e:
        nan_raised = True
        assert_true(String(e).startswith("QM-E735"), "NaN sample_dem: " + String(e))
    assert_true(nan_raised, "sample_dem NaN p must raise QM-E735")
    print("  safety regressions (M(p) !q, stray }, L64, lowercase/dup DEM, tiny/NaN p) OK")


def main() raises:
    test_round_trip_generated()
    test_syntax()
    test_mpp_and_friends()
    test_pauli_channel_2_and_e()
    test_correlated_p0_p1_chain()
    test_dem_text()
    test_dem_sampler()
    test_missing_detectors()
    test_window_equals_plain_at_full_size()
    test_window_approaches_plain()
    test_dem_piece_without_detectors()
    test_dem_piece_with_three_detectors()
    test_unrolled_count()
    test_nesting_and_budget()
    test_tags_and_bad_arguments_are_coded()
    test_non_ascii_and_bad_numbers_are_coded()
    test_safety_regressions()
    print("test_stim_interop OK")
