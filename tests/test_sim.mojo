from qumo.ir.circuit import Circuit
from qumo.ir.gates import Op, matrix_1q
from qumo.ir.pauli import parse_pauli_sum, PauliSum
from qumo.sim.statevector import StateVector
from qumo.sim.runner import (
    evolve, sample, sample_split, expectation, terminal_measure_map, SampleResult, bitstring, apply_instruction, build_plan,
    execute_plan, PLAN_CHUNK_OPS, KernelKind,
)
from qumo.sim.stabilizer import sample_stabilizer
from qumo.core.rng import Rng
from std.testing import assert_equal, assert_true, assert_almost_equal
from std.math import pi, sqrt


def _only(c: Circuit, key: String, method: String) raises:
    """Every shot of sample() must give `key` via `method`."""
    var r = sample(c, 64, seed=3)
    assert_equal(r.method, method)
    assert_equal(r.counts.get(key, 0), 64, "expected only " + key + " via " + method + ", got " + String(r))


def _key(creg: Int, width: Int) -> String:
    var s = String()
    var b = width - 1
    while b >= 0:
        s += "1" if (creg >> b) & 1 == 1 else "0"
        b -= 1
    return s


def test_repeated_clbit_last_write_wins() raises:
    """Regression: a clbit written by several terminal MEASUREs keeps the LAST
    one (Qiskit-Aer semantics) on the static fast path, exactly like the
    per-shot trajectory path and the stabilizer sampler. The static path used
    to OR bits in (an earlier 1 survived a later 0)."""
    # reported case: x q0; m q0->c1; m q1->c1; m q0->c0  ==> '01' (Aer: 01)
    var c1 = Circuit(2, 2)
    c1.x(0)
    c1.measure(0, 1)
    c1.measure(1, 1)
    c1.measure(0, 0)
    _only(c1, "01", "statevector:static")
    var t1 = c1.copy()
    t1.x(0)  # gate after a measurement -> per-shot trajectories
    t1.x(0)
    _only(t1, "01", "statevector:trajectories")
    assert_equal(sample_stabilizer(c1, 32, seed=1).counts.get("01", 0), 32)
    # without the third measurement ==> '00' (Aer: 00)
    var c2 = Circuit(2, 2)
    c2.x(0)
    c2.measure(0, 1)
    c2.measure(1, 1)
    _only(c2, "00", "statevector:static")
    # a later 0 overwrites an earlier 1 on clbit 0 ==> '00'
    var c3 = Circuit(2, 2)
    c3.x(1)
    c3.measure(1, 0)
    c3.measure(0, 0)
    _only(c3, "00", "statevector:static")
    # non-Clifford state, overwritten value never leaks
    var c4 = Circuit(2, 2)
    c4.ry(1.1, 0)
    c4.t(0)
    c4.measure(0, 1)
    c4.measure(1, 1)
    _only(c4, "00", "statevector:static")
    # same qubit into two clbits: perfectly correlated
    var c5 = Circuit(1, 2)
    c5.h(0)
    c5.measure(0, 0)
    c5.measure(0, 1)
    var r5 = sample(c5, 400, seed=5)
    assert_equal(r5.counts.get("01", 0) + r5.counts.get("10", 0), 0)
    assert_true(r5.counts.get("00", 0) > 100 and r5.counts.get("11", 0) > 100)
    # the map itself: one source per clbit, identity fast path for measure_all
    var mm = terminal_measure_map(c1)
    assert_equal(len(mm.clbits), 2)
    assert_equal(mm.qubits[0], 0)  # c0 <- q0 (last write)
    assert_equal(mm.qubits[1], 1)  # c1 <- q1 (last write)
    assert_equal(mm.pack(0b01), 0b01)
    var ma = Circuit(3)
    ma.measure_all()
    var mi = terminal_measure_map(ma)
    assert_equal(mi.mask, 0b111)
    assert_equal(mi.pack(0b101), 0b101)
    var mr = Circuit(3, 4)
    mr.measure(2, 0)
    mr.measure(0, 3)
    var mp = terminal_measure_map(mr)
    assert_equal(mp.mask, -1)
    assert_equal(mp.pack(0b100), 0b0001)
    assert_equal(mp.pack(0b001), 0b1000)
    assert_equal(mp.pack(0b111), 0b1001)

    # randomized basis-state circuits: static == trajectories == stabilizer ==
    # last-write-wins reference
    var rng = Rng(77)
    for trial in range(150):
        var n = 1 + rng.below(5)
        var nc = 1 + rng.below(5)
        var c = Circuit(n, nc)
        var state = 0
        for q in range(n):
            if rng.below(2) == 1:
                c.x(q)
                state |= 1 << q
        var expect = 0
        var nm = 1 + rng.below(8)
        for _ in range(nm):
            var q = rng.below(n)
            var cb = rng.below(nc)
            c.measure(q, cb)
            if (state >> q) & 1 == 1:
                expect |= 1 << cb
            else:
                expect &= ~(1 << cb)
        var key = _key(expect, nc)
        _only(c, key, "statevector:static")
        var s = sample_stabilizer(c, 16, seed=1)
        assert_equal(s.counts.get(key, 0), 16, "stabilizer trial " + String(trial))
        var meas_q0 = False
        for g in c.ops:
            if g.kind == Op.MEASURE and g.q0 == 0:
                meas_q0 = True
        if meas_q0:
            var dyn = c.copy()
            dyn.x(0)
            dyn.x(0)
            _only(dyn, key, "statevector:trajectories")


def _raises_e416(c: Circuit, z: PauliSum) raises:
    var got = String("")
    try:
        _ = expectation(c, z)
    except e:
        got = String(e)
    assert_true(got.startswith("QM-E416"), "expected QM-E416, got: " + got)
    var got2 = String("")
    try:
        _ = evolve(c)
    except e:
        got2 = String(e)
    assert_true(got2.startswith("QM-E416"), "evolve: expected QM-E416, got: " + got2)


def test_evolve_refuses_non_unitary() raises:
    """Regression: evolve/expectation silently dropped reset, noise and
    mid-circuit measurement (x; reset gave Z = -1, true +1)."""
    var z = parse_pauli_sum("Z0")
    var r = Circuit(1)
    r.x(0)
    r.reset(0)
    _raises_e416(r, z)
    var ne = Circuit(1)
    ne.x_error(1.0, 0)
    _raises_e416(ne, z)
    var dp = Circuit(1)
    dp.depolarize1(0.1, 0)
    _raises_e416(dp, z)
    var mm = Circuit(1, 2)
    mm.h(0)
    mm.measure(0, 0)
    mm.x(0)
    _raises_e416(mm, z)
    # dropping the noise is explicit: without_noise() gives the ideal circuit
    assert_almost_equal(expectation(ne.without_noise(), z), 1.0)
    # terminal measurements, barriers and ticks are still ignored
    var ok = Circuit(2, 2)
    ok.x(0)
    ok.barrier()
    ok.measure(0, 0)
    ok.measure(1, 1)
    assert_almost_equal(expectation(ok, parse_pauli_sum("Z0")), -1.0)
    assert_almost_equal(expectation(ok, parse_pauli_sum("Z1")), 1.0)
    # measuring a qubit and then only gates on OTHER qubits is not mid-circuit
    var other = Circuit(2, 1)
    other.measure(0, 0)
    other.x(1)
    assert_almost_equal(expectation(other, parse_pauli_sum("Z1")), -1.0)


def _same_counts(a: SampleResult, b: SampleResult, what: String) raises:
    assert_equal(a.shots, b.shots, what + ": shots")
    assert_equal(a.method, b.method, what + ": method")
    assert_equal(len(a.counts), len(b.counts), what + ": number of outcomes")
    for kv in a.counts.items():
        assert_equal(b.counts.get(kv.key, -1), kv.value, what + ": count of " + kv.key)


def _split_refuses(batches: List[Int]) -> Bool:
    """sample_split must refuse `batches` with QM-E913 and a hint."""
    var c = Circuit(1)
    c.h(0)
    c.measure(0, 0)
    try:
        _ = sample_split(c, batches, 5)
    except e:
        var msg = String(e)
        return msg.startswith("QM-E913") and msg.find("Hint:") >= 0
    return False


def test_record_all_matches_record() raises:
    """SampleResult.record_all and record_count give what one record() per shot gives: same
    counts, same key order, same memory."""
    var cregs: List[Int] = [5, 0, 5, 7, 0, 5, 2, 7, 5, 1 << 40]
    var one = SampleResult(41, len(cregs), "t")
    for c in cregs:
        one.record(c)
    var all = SampleResult(41, len(cregs), "t")
    all.record_all(cregs)
    assert_equal(len(all.memory), len(one.memory))
    for i in range(len(cregs)):
        assert_equal(all.memory[i], one.memory[i])
    var ka = List[String]()
    for k in all.counts.keys():
        ka.append(k)
    var ko = List[String]()
    for k in one.counts.keys():
        ko.append(k)
    assert_equal(len(ka), len(ko))
    for i in range(len(ko)):
        assert_equal(ka[i], ko[i])
        assert_equal(all.counts.get(ka[i], 0), one.counts.get(ko[i], -1))
    all.record_all(cregs)  # accumulates over calls
    all.record_count(5, 3)
    all.record_count(9, 0)
    assert_equal(all.counts.get(bitstring(5, 41), 0), 11)
    assert_equal(all.counts.get(bitstring(9, 41), 0), 0)
    assert_equal(len(all.memory), 23)
    print("ok record_all matches record")


def test_sample_split() raises:
    """Batch i of sample_split is sample(circuit, batches[i], seed + i), for a static circuit (one
    evolution shared by the batches) and for a dynamic one (trajectories)."""
    var c = Circuit(5)
    for q in range(5):
        c.ry(0.3 + 0.4 * Float64(q), q)
    for q in range(4):
        c.cx(q, q + 1)
    for q in range(5):
        c.rx(0.7 - 0.1 * Float64(q), q)
    c.measure_all()
    var batches: List[Int] = [300, 0, 200, 524]
    var parts = sample_split(c, batches, 11)
    assert_equal(len(parts), 4)
    var total = 0
    for i in range(4):
        _same_counts(parts[i], sample(c, batches[i], 11 + UInt64(i)), "static batch " + String(i))
        for kv in parts[i].counts.items():
            total += kv.value
    assert_equal(total, 1024, "shots are conserved")
    assert_equal(len(parts[1].counts), 0, "a zero-shot batch is empty")
    # parametric circuit
    var pc = Circuit(2)
    pc.ry(pc.parameter("t"), 0)
    pc.cx(0, 1)
    pc.measure_all()
    var pv: List[Float64] = [1.1]
    var pb: List[Int] = [100, 150]
    var pp = sample_split(pc, pb, 3, pv)
    for i in range(2):
        _same_counts(pp[i], sample(pc, pb[i], 3 + UInt64(i), pv), "parametric batch " + String(i))
    # dynamic circuit: measurement, then a conditioned gate
    var d = Circuit(2)
    d.h(0)
    d.measure(0, 0)
    d.x(1)
    d.c_if(0, 1)
    d.measure(1, 1)
    var db: List[Int] = [40, 60]
    var dp = sample_split(d, db, 9)
    for i in range(2):
        _same_counts(dp[i], sample(d, db[i], 9 + UInt64(i)), "dynamic batch " + String(i))
        assert_equal(dp[i].method, "statevector:trajectories")
    assert_true(_split_refuses(List[Int]()), "no batch: QM-E913")
    var neg: List[Int] = [10, -1]
    assert_true(_split_refuses(neg), "negative batch: QM-E913")


def _long_circuit(n: Int, ops: Int) -> Circuit:
    """`ops` gates: runs of 1q rotations that straddle the plan chunks, CX, CZ, RZZ and a dense 2q gate."""
    var c = Circuit(n)
    var i = 0
    while len(c.ops) < ops:
        var q = i % n
        var r = (i * 7 + 3) % n
        c.ry(0.11 + 0.001 * Float64(i % 97), q)
        c.rz(0.07 * Float64((i % 13) + 1), r)
        if i % 3 == 0 and q != r:
            c.cx(q, r)
        elif i % 3 == 1 and q != r:
            c.rzz(0.05 * Float64((i % 5) + 1), q, r)
        elif q != r:
            c.cz(q, r)
        if i % 11 == 0:
            c.h((q + 1) % n)
        i += 1
    return c^


def test_long_circuit_is_planned_in_chunks() raises:
    """A circuit longer than PLAN_CHUNK_OPS runs through evolve() in several plans. It must give the
    state of one whole plan (same ops, same order: equal amplitudes) and of gate-by-gate application
    without any plan (an independent path)."""
    var n = 6
    var c = _long_circuit(n, 2 * PLAN_CHUNK_OPS + 1234)
    assert_true(len(c.ops) > 2 * PLAN_CHUNK_OPS, "the circuit spans three chunks")
    var sv = evolve(c)
    var whole = StateVector(n)
    var plan = build_plan(c, List[Float64]())
    execute_plan(whole, plan)
    var gates = StateVector(n)
    for g in c.ops:
        apply_instruction(gates, g, List[Float64]())
    for i in range(sv.size()):
        assert_equal(sv.re[i], whole.re[i], "chunked plan = whole plan, re " + String(i))
        assert_equal(sv.im[i], whole.im[i], "chunked plan = whole plan, im " + String(i))
    assert_almost_equal(gates.fidelity(sv), 1.0, atol=1e-9)
    assert_almost_equal(sv.norm_sq(), 1.0, atol=1e-9)


def _mixed_circuit(n: Int, layers: Int, seed: UInt64) -> Circuit:
    """Every 2q kernel kind in both operand orders, 1q gates before, between and after, a 3q gate."""
    var rng = Rng(seed)
    var c = Circuit(n)
    for _ in range(layers):
        for q in range(n):
            var w = rng.below(4)
            if w == 0:
                c.u(3.0 * rng.uniform(), 3.0 * rng.uniform(), 3.0 * rng.uniform(), q)
            elif w == 1:
                c.rz(3.0 * rng.uniform(), q)
            elif w == 2:
                c.h(q)
        for _ in range(n):
            var a = rng.below(n)
            var b = rng.below(n)
            if a == b:
                continue
            var kind = rng.below(10)
            var t = 3.0 * rng.uniform()
            if kind == 0:
                c.cx(a, b)
            elif kind == 1:
                c.cz(a, b)
            elif kind == 2:
                c.cp(t, a, b)
            elif kind == 3:
                c.rzz(t, a, b)
            elif kind == 4:
                c.swap(a, b)
            elif kind == 5:
                c.cry(t, a, b)
            elif kind == 6:
                c.crz(t, a, b)
            elif kind == 7:
                c.ecr(a, b)
            elif kind == 8:
                c.cx(a, b)
                c.rz(t, b)
                c.cx(a, b)
            else:
                var d = rng.below(n)
                if d != a and d != b:
                    c.ccx(a, b, d)
            if rng.below(3) == 0:
                c.ry(t, a)
    return c^


def test_two_qubit_fusion() raises:
    """A fused plan (build_plan with fuse2q) holds dense 4x4 ops for gates on a pair of wires. Its state must be the one of
    gate-by-gate application (no plan at all), on every wire position: the SIMD lane bits 0..2, the
    wires above them, and the cache-blocked executor from 19 qubits."""
    var widths: List[Int] = [2, 3, 5, 9, 12]
    for n in widths:
        for seed in range(4):
            var c = _mixed_circuit(n, 6, UInt64(100 * n + seed))
            var sv = StateVector(n)
            var fused = build_plan(c, List[Float64](), True)
            execute_plan(sv, fused)
            var gates = StateVector(n)
            for g in c.ops:
                apply_instruction(gates, g, List[Float64]())
            assert_almost_equal(gates.fidelity(sv), 1.0, atol=1e-10, msg="fused plan = gate by gate, n=" + String(n) + " seed=" + String(seed))
            assert_almost_equal(sv.norm_sq(), 1.0, atol=1e-10)
            # the amplitudes, not only the overlap: a fused op must not lose a global phase
            for i in range(sv.size()):
                assert_almost_equal(sv.re[i], gates.re[i], atol=1e-10)
                assert_almost_equal(sv.im[i], gates.im[i], atol=1e-10)
    var big = _mixed_circuit(19, 3, 7)
    var bs = StateVector(19)
    var bplan = build_plan(big, List[Float64](), True)
    execute_plan(bs, bplan)
    var bg = StateVector(19)
    for g in big.ops:
        apply_instruction(bg, g, List[Float64]())
    assert_almost_equal(bg.fidelity(bs), 1.0, atol=1e-10, msg="fused plan on the cache-blocked executor")
    # what is fused: u3 u3 cx and cx rz cx on wires above the lane bits become one dense op each; the
    # same cx rz cx on wires 0 and 1 does not; a CP after an H stays diagonal
    var f = Circuit(8)
    f.u(0.1, 0.2, 0.3, 4)
    f.u(0.4, 0.5, 0.6, 6)
    f.cx(4, 6)
    f.cx(3, 7)
    f.rz(0.7, 7)
    f.cx(3, 7)
    f.cx(0, 1)
    f.rz(0.7, 1)
    f.cx(0, 1)
    f.h(5)
    f.cp(0.3, 2, 5)
    var plan = build_plan(f, List[Float64](), True)
    var dense = 0
    var cx = 0
    var cphase = 0
    for op in plan:
        if op.kind == KernelKind.TWO:
            dense += 1
        elif op.kind == KernelKind.CX:
            cx += 1
        elif op.kind == KernelKind.CPHASE:
            cphase += 1
    assert_equal(dense, 2, "the two components on wires above the lane bits are fused")
    assert_equal(cx, 2, "cx rz cx on wires 0 and 1 (SIMD lane bits) is left as it is")
    assert_equal(cphase, 1, "the CP stays diagonal")
    assert_equal(len(plan), 7, "11 gates in 7 kernel ops (2 dense, CX RZ CX, H, CP)")
    assert_equal(len(build_plan(f, List[Float64]())), 11, "the default plan, which evolve and the GPU path take, is not fused")


def main() raises:
    # Bell state
    var c = Circuit(2)
    c.h(0)
    c.cx(0, 1)
    var sv = evolve(c)
    assert_almost_equal(sv.re[0], 1 / sqrt(2.0))
    assert_almost_equal(sv.re[3], 1 / sqrt(2.0))
    assert_almost_equal(sv.expectation(parse_pauli_sum("Z0 Z1")), 1.0)
    assert_almost_equal(sv.expectation(parse_pauli_sum("X0 X1")), 1.0)
    assert_almost_equal(sv.expectation(parse_pauli_sum("Y0 Y1")), -1.0)
    assert_almost_equal(sv.expectation(parse_pauli_sum("0.5*ZI + 2*XX")), 2.0)
    c.measure_all()
    var r = sample(c, 2000, seed=7)
    print(r, r.method)
    assert_true(r.counts.get("01", 0) == 0 and r.counts.get("10", 0) == 0)
    assert_true(abs(r.probability("00") - 0.5) < 0.05)

    # GHZ-20 with SIMD + parallel path
    var n = 20
    var g = Circuit(n)
    g.h(0)
    for q in range(n - 1):
        g.cx(q, q + 1)
    var s2 = evolve(g)
    assert_almost_equal(s2.re[0], 1 / sqrt(2.0))
    assert_almost_equal(s2.re[(1 << n) - 1], 1 / sqrt(2.0))
    assert_almost_equal(s2.norm_sq(), 1.0)

    # every gate: U U^dagger = I on random-ish state, on high and low qubits
    var kinds = List[Int]()
    for k in range(Op.CCZ + 1):
        kinds.append(k)
    for k in kinds:
        var t = Circuit(12)
        for q in range(12):
            t.ry(0.1 * Float64(q + 1), q)
            t.rz(0.37 * Float64(q), q)
        for q in range(11):
            t.cx(q, q + 1)
        var a = 0
        var b = 11
        var cc = 5
        var probe = Circuit(12)
        probe.add(k, a, b, cc, 0.7, -0.3, 1.1)
        probe.add(k, b, cc, a, 0.2, 0.5, -0.9)
        var full = t.copy()
        full.compose(probe)
        full.compose(probe.inverse())
        var ref_ = evolve(t)
        var out = evolve(full)
        var f = ref_.fidelity(out)
        if abs(f - 1.0) > 1e-9:
            raise Error("gate inverse failed for opcode " + String(k) + " fidelity=" + String(f))
    # mid-circuit measurement + feed-forward teleportation
    var tp = Circuit(3)
    tp.ry(1.234, 0)
    tp.h(1)
    tp.cx(1, 2)
    tp.cx(0, 1)
    tp.h(0)
    tp.measure(0, 0)
    tp.measure(1, 1)
    tp.x(2)
    tp.c_if(1, 1)
    tp.z(2)
    tp.c_if(0, 1)
    tp.ry(-1.234, 2)
    tp.measure(2, 2)
    var tr = sample(tp, 500, seed=3)
    print("teleport", tr, tr.method)
    for k in tr.counts.keys():
        assert_true(k.startswith("0"), "teleported qubit must return to |0>")
    # noise: x_error p=1 flips deterministically
    var nz = Circuit(1)
    nz.x_error(1.0, 0)
    nz.measure(0, 0)
    assert_equal(sample(nz, 10).counts.get("1", 0), 10)
    test_repeated_clbit_last_write_wins()
    test_evolve_refuses_non_unitary()
    test_record_all_matches_record()
    test_sample_split()
    test_long_circuit_is_planned_in_chunks()
    test_two_qubit_fusion()
    print("test_sim OK")
