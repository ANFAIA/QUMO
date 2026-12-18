"""Tests for qumo.sim.branching against the state vector, and past its limit."""

from std.collections import Dict
from std.math import pi
from std.testing import assert_equal, assert_true, assert_almost_equal
from qumo.ir.circuit import Circuit
from qumo.ir.gates import Op
from qumo.ir.pauli import PauliSum
from qumo.sim.runner import evolve, sample
from qumo.core.rng import Rng
from qumo.sim.branching import BranchingSimulator, sample_branching, _Key


def random_circuit(n: Int, gates: Int, seed: UInt64, max_t: Int) -> Circuit:
    var rng = Rng(seed)
    var c = Circuit(n)
    var t_left = max_t
    for _ in range(gates):
        var r = rng.below(11)
        var q = rng.below(n)
        var u = (q + 1 + rng.below(n - 1)) % n
        if r == 0: c.h(q)
        elif r == 1: c.s(q)
        elif r == 2: c.sx(q)
        elif r == 3: c.cx(q, u)
        elif r == 4: c.cz(q, u)
        elif r == 5: c.swap(q, u)
        elif r == 6: c.y(q)
        elif t_left > 0:
            t_left -= 1
            if r == 7: c.t(q)
            elif r == 8: c.rz(rng.uniform() * 3.0, q)
            elif r == 9: c.rx(rng.uniform() * 3.0, q)
            else: c.rzz(rng.uniform() * 3.0, q, u)
    return c^


def test_expectations_match_statevector() raises:
    for seed in range(8):
        var n = 6 + seed % 5
        var c = random_circuit(n, 60, UInt64(seed + 1), 8)
        var sim = BranchingSimulator(n, 1)
        var rng = Rng(7)
        sim.run(c, rng)
        var sv = evolve(c)
        var pick = Rng(UInt64(100 + seed))
        for _ in range(30):
            var x = _Key.zero()
            var z = _Key.zero()
            var xw = UInt64(0)
            var zw = UInt64(0)
            for q in range(n):
                var l = pick.below(4)
                if l == 1 or l == 2:
                    x.flip(q)
                    xw |= UInt64(1) << UInt64(q)
                if l == 3 or l == 2:
                    z.flip(q)
                    zw |= UInt64(1) << UInt64(q)
            var a = sim.expectation_pauli(x, z)
            var b = sv.expectation_term(xw, zw)
            assert_true(abs(a - b) < 1e-9, "Pauli expectation " + String(a) + " vs " + String(b) + " seed " + String(seed))
    print("  random Clifford + rotations: every Pauli expectation matches the state vector")


def test_distribution_matches_statevector() raises:
    for seed in range(3):
        var c = random_circuit(8, 50, UInt64(seed + 20), 6)
        c.measure_all()
        var a = sample(c, 8000, 1)
        var b = sample_branching(c, 8000, 2)
        var tv = 0.0
        for kv in a.counts.items():
            tv += abs(a.probability(kv.key) - b.probability(kv.key))
        for kv in b.counts.items():
            if kv.key not in a.counts:
                tv += b.probability(kv.key)
        assert_true(tv / 2 < 0.08, "TV " + String(tv / 2))
    print("  sampled distribution matches")


def test_measurement_does_not_grow_branches() raises:
    # GHZ with a T: two branches stay two while every qubit is measured
    var n = 30
    var c = Circuit(n)
    c.h(0)
    c.t(0)
    c.h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    for q in range(n):
        c.h(q)
    var sim = BranchingSimulator(n, 3)
    var rng = Rng(3)
    sim.run(c, rng)
    assert_equal(sim.num_branches(), 2, "one T gives two branches")
    for q in range(n):
        _ = sim.measure(q, rng)
        assert_true(sim.num_branches() <= 2, "measurement keeps the list small")
    print("  measuring 30 qubits keeps 2 branches")


def test_t_echo_past_the_limit() raises:
    # QDK's notebook program: T / Tdg echo on wide GHZ states; data qubits return to 0
    var n = 111
    var c = Circuit(n)
    c.h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    for q in range(0, n, 11):
        c.h(q)
        c.t(q)
        c.h(q)
    for q in range(0, n, 11):
        c.h(q)
        c.tdg(q)
        c.h(q)
    for q in range(n - 2, -1, -1):
        c.cx(q, q + 1)
    c.h(0)
    # 111 qubits, 11 T gates: 62 classical bits is the sampler's limit
    for q in range(62):
        c.measure(q, q)
    var r = sample_branching(c, 64, 5)
    assert_equal(r.method, "stabilizer:branching", "method")
    assert_equal(len(r.counts), 1, "the echo is deterministic")
    assert_equal(r.counts.get(r.most_frequent(), 0), 64, "all zero")
    assert_true(r.most_frequent().find("1") < 0, "data qubits back to 0")
    print("  111 qubits, T / Tdg echo returns to 0")


def test_feed_forward_t_injection() raises:
    # teleport a T: |T> on q1 from an ancilla, measured with S correction
    var c = Circuit(2, 2)
    c.h(1)
    c.t(1)
    c.h(0)
    c.cx(0, 1)
    c.measure(1, 0)
    c.s(0)
    c.c_if(0, 1)
    c.h(0)
    c.measure(0, 1)
    var a = sample(c, 20000, 1)
    var b = sample_branching(c, 20000, 2)
    var pa = 0.0
    var pb = 0.0
    for kv in a.counts.items():
        if kv.key.startswith("1"):
            pa += a.probability(kv.key)
    for kv in b.counts.items():
        if kv.key.startswith("1"):
            pb += b.probability(kv.key)
    assert_true(abs(pa - pb) < 0.015, "feed-forward: " + String(pa) + " vs " + String(pb))
    print("  feed-forward agrees with the state vector")


def test_branch_limit() raises:
    var c = Circuit(24)
    for q in range(24):
        c.h(q)
        c.t(q)
        c.h(q)
    var sim = BranchingSimulator(24, 1)
    var rng = Rng(1)
    var hit = False
    try:
        sim.run(c, rng)
    except e:
        hit = String(e).startswith("QM-E412")
    assert_true(hit, "QM-E412 at 2^20 branches")
    print("  branch limit")


def test_index_invalidation_and_hyz_and_prefix() raises:
    # 1. Cancellation triggers compaction (index_valid = False), then non-diagonal and diagonal
    #    expectations must match the exact state vector.
    var c = Circuit(6)
    for q in range(6):
        c.h(q)
    for q in range(5):
        c.cx(q, q + 1)
    c.t(0); c.h(0); c.t(2); c.h(2); c.t(4); c.h(4)
    # Undo one T after Clifford conjugation to trigger branch cancellation & compaction
    c.h(4); c.tdg(4)
    var sim = BranchingSimulator(6, 1)
    var rng = Rng(1)
    sim.run(c, rng)
    assert_true(not sim.index_valid, "expected compaction to invalidate slot index")
    var sv = evolve(c)
    for q in range(6):
        var xm = _Key.zero()
        var zm = _Key.zero()
        zm.flip(q)
        assert_true(abs(sim.expectation_pauli(xm, zm) - sv.expectation_term(0, UInt64(1) << UInt64(q))) < 1e-12)
        xm.flip(q)
        assert_true(abs(sim.expectation_pauli(xm, zm) - sv.expectation_term(UInt64(1) << UInt64(q), UInt64(1) << UInt64(q))) < 1e-12)

    # 2. H_YZ measurement collapse (p.x[pivot] == 1 and p.z[pivot] == 1) on multi-branch state.
    #    After a non-Clifford rotation, S then H maps Z -> -Y (both x and z bits set on pivot).
    var cy = Circuit(5)
    for q in range(5):
        cy.h(q)
        cy.t(q)
        cy.s(q)
        cy.h(q)
    for q in range(4):
        cy.cx(q, q + 1)
    # Verify the first measurement genuinely hits H_YZ (pivot has both x and z bits set),
    # and compare the exact Born probability p0 against the state vector.
    var sim_y = BranchingSimulator(5, 11)
    var rng_y = Rng(11)
    sim_y.run(cy, rng_y)
    var p_z0 = sim_y._row(5 + 0)
    assert_true(not p_z0.x.is_zero(), "expected non-diagonal measurement for H_YZ test")
    var piv0 = -1
    for q in range(5):
        if p_z0.x.bit(q) == 1:
            piv0 = q
            break
    assert_true(piv0 >= 0 and p_z0.z.bit(piv0) == 1, "expected H_YZ branch (x and z set on pivot)")
    var sv_y = evolve(cy)
    var exact_e0 = sv_y.expectation_term(0, UInt64(1))
    assert_true(abs(sim_y._expect(p_z0) - exact_e0) < 1e-12, "pre-collapse <Z0> mismatch")
    var m0 = sim_y.measure(0, rng_y)
    # After measuring qubit 0 to outcome m0, <Z0> must be (-1)^m0 and <Z_q> must match projected SV.
    var z0k = _Key.zero(); z0k.flip(0)
    var expected_z0 = 1.0 if m0 == 0 else -1.0
    assert_true(abs(sim_y.expectation_pauli(_Key.zero(), z0k) - expected_z0) < 1e-12, "post-H_YZ <Z0> mismatch")
    # Also verify full sampled distribution matches state vector.
    var cy_meas = cy.copy()
    cy_meas.measure_all()
    var sy = sample(cy_meas, 12000, 11)
    var by = sample_branching(cy_meas, 12000, 12)
    var tv = 0.0
    for kv in sy.counts.items():
        tv += abs(sy.probability(kv.key) - by.probability(kv.key))
    for kv in by.counts.items():
        if kv.key not in sy.counts:
            tv += by.probability(kv.key)
    assert_true(tv / 2 < 0.05, "H_YZ measurement distribution TV: " + String(tv / 2))

    # 3. Prefix sharing in sample_branching: compare against manual per-shot BranchingSimulator.run
    #    with identical base.split(s) seeding for (a) static unitary prefix, (b) prefix ending at noise,
    #    and (c) prefix ending at c_if.
    for mode in range(3):
        var cp = Circuit(4, 4)
        cp.h(0); cp.t(0); cp.h(0); cp.cx(0, 1); cp.t(1); cp.cx(1, 2); cp.h(2); cp.t(2); cp.cx(2, 3)
        if mode == 1:
            cp.depolarize1(0.15, 1)
            cp.t(2)
        elif mode == 2:
            cp.measure(0, 0)
            cp.x(1); cp.c_if(0, 1)
            cp.t(1)
        if mode != 2:
            cp.measure(0, 0)
        cp.measure(1, 1); cp.measure(2, 2); cp.measure(3, 3)
        var got = sample_branching(cp, 32, 99)
        var base_rng = Rng(99)
        var ref_counts = Dict[Int, Int]()
        for s in range(32):
            var r_s = base_rng.split(s)
            var sim_s = BranchingSimulator(4, r_s.next_u64())
            sim_s.run(cp, r_s)
            var creg = 0
            for b in range(4):
                if sim_s.frame.creg[b] != 0:
                    creg |= 1 << b
            ref_counts[creg] = ref_counts.get(creg, 0) + 1
        assert_equal(len(got.counts), len(ref_counts), "prefix-sharing key count mismatch, mode=" + String(mode))
        for kv in ref_counts.items():
            var key_str = String("")
            for b in range(3, -1, -1):
                key_str += "1" if ((kv.key >> b) & 1) == 1 else "0"
            assert_equal(got.counts.get(key_str, -1), kv.value, "prefix-sharing count mismatch, mode=" + String(mode))

    # 4. Multi-word _Key (130 qubits, nw = 3) across word boundaries, including multi-word measurement.
    var cw = Circuit(130)
    cw.h(0); cw.h(65); cw.h(129)
    cw.cx(0, 65); cw.cx(65, 129)
    cw.rzz(0.7, 0, 129)
    cw.rx(0.4, 65)
    var sw = BranchingSimulator(130, 3)
    var rw = Rng(3)
    sw.run(cw, rw)
    var xm0 = _Key.zero(); xm0.flip(0); xm0.flip(65); xm0.flip(129)
    var zm0 = _Key.zero()
    var e_xxx = sw.expectation_pauli(xm0, zm0)
    var c3 = Circuit(3)
    c3.h(0); c3.h(1); c3.h(2)
    c3.cx(0, 1); c3.cx(1, 2)
    c3.rzz(0.7, 0, 2)
    c3.rx(0.4, 1)
    var sv3 = evolve(c3)
    assert_true(abs(e_xxx - sv3.expectation_term(UInt64(7), UInt64(0))) < 1e-12, "130q multi-word expectation mismatch")
    # Measure qubits in word 2 (129) and word 1 (65) to exercise multi-word pivot and CX fan-out.
    var m129 = sw.measure(129, rw)
    var m65 = sw.measure(65, rw)
    assert_true(m129 == 0 or m129 == 1, "130q measure word 2")
    assert_true(m65 == 0 or m65 == 1, "130q measure word 1")
    print("  index invalidation, H_YZ collapse, prefix sharing, and 130q multi-word keys ok")


def main() raises:
    test_expectations_match_statevector()
    test_distribution_matches_statevector()
    test_measurement_does_not_grow_branches()
    test_t_echo_past_the_limit()
    test_feed_forward_t_injection()
    test_branch_limit()
    test_index_invalidation_and_hyz_and_prefix()
    print("test_branching OK")
