"""Tests for the reversible adders and the compute-act-uncompute helper.

Oracles: integer addition (every input at small sizes, random inputs on 32 bits
through a classical bit simulator written here), and exact amplitudes.
"""

from std.testing import assert_equal, assert_true
from qumo.algorithms.arithmetic import append_cuccaro_adder, append_gidney_adder, cuccaro_adder, gidney_adder
from qumo.algorithms.library import qft
from qumo.compiler.resources import estimate_resources
from qumo.core.rng import Rng
from qumo.ir.circuit import Circuit
from qumo.ir.gates import Op
from qumo.ir.mc import conjugate, controlled_by, controlled_conjugate
from qumo.sim.runner import evolve, sample
from std.math import pi


def count_kind(c: Circuit, kind: Int) -> Int:
    var n = 0
    for g in c.ops:
        if g.kind == kind:
            n += 1
    return n


def with_input(c: Circuit, x: Int) raises -> Circuit:
    var out = Circuit(c.num_qubits, c.num_clbits)
    for q in range(c.num_qubits):
        if (x >> q) & 1:
            out.x(q)
    out.compose(c)
    return out^


def assert_maps(c: Circuit, x: Int, y: Int, label: String) raises:
    """|x> -> |y> with amplitude exactly 1, so a wrong phase fails too."""
    var s = evolve(with_input(c, x))
    if abs(s.re[y] - 1.0) > 1e-10 or abs(s.im[y]) > 1e-10:
        raise Error(label + ": input " + String(x) + " does not map to " + String(y) + " with amplitude 1")


def test_cuccaro_exhaustive() raises:
    for n in range(1, 5):
        var mask = (1 << n) - 1
        for co in range(2):
            var c = cuccaro_adder(n, co == 1)
            for a in range(1 << n):
                for b in range(1 << n):
                    for cin in range(2):
                        for z in range(1 + co):  # carry_out is XORed, whatever it held
                            var s = a + b + cin
                            var x = a | (b << n) | (cin << (2 * n)) | (z << (2 * n + 1))
                            var y = a | ((s & mask) << n) | (cin << (2 * n)) | (((z ^ (s >> n)) & co) << (2 * n + 1))
                            assert_maps(c, x, y, "cuccaro n=" + String(n))


def test_gidney_unitary_exhaustive() raises:
    for n in range(1, 4):
        var mask = (1 << n) - 1
        for co in range(2):
            var c = gidney_adder(n, measured=False, carry_out=co == 1)
            for a in range(1 << n):
                for b in range(1 << n):
                    var s = a + b
                    var y = a | ((s & mask) << n) | (((s >> n) & co) << (3 * n - 1))
                    assert_maps(c, a | (b << n), y, "gidney n=" + String(n))


def test_gidney_measured_exhaustive() raises:
    for n in range(2, 4):
        var mask = (1 << n) - 1
        for co in range(2):
            var adder = gidney_adder(n, carry_out=co == 1)
            for a in range(1 << n):
                for b in range(1 << n):
                    var c = with_input(adder, a | (b << n))
                    var nq = c.num_qubits
                    for q in range(nq):
                        c.measure(q, 1 + q)
                    var s = a + b
                    var y = a | ((s & mask) << n) | (((s >> n) & co) << (3 * n - 1))
                    var r = sample(c, 8, 7)
                    for m in r.memory:
                        assert_equal(m >> 1, y)


def test_gidney_measured_is_coherent() raises:
    """On a superposition of all inputs, subtracting again must give it back.

    Without the conditioned CZ the outcomes 1 leave signs (-1)^(a b), which the
    final Hadamards turn into nonzero bits; the mutated circuit shows it.
    """
    var n = 3
    for broken in range(2):
        var c = Circuit(3 * n, 1)
        for q in range(2 * n):
            c.h(q)
        var adder = gidney_adder(n)
        if broken == 1:
            var cut = adder.empty_like()
            for g in adder.ops:
                if g.kind != Op.CZ:
                    cut.append(g)
            c.compose_mapped(cut, [0, 1, 2, 3, 4, 5, 6, 7])
        else:
            c.compose(adder)
        c.compose(cuccaro_adder(n).inverse())
        for q in range(2 * n):
            c.h(q)
        for q in range(3 * n):
            c.measure(q, 1 + q)
        var nonzero = 0
        for m in sample(c, 200, 11).memory:
            if m >> 1 != 0:
                nonzero += 1
        if broken == 1:
            assert_true(nonzero > 50, "removing the CZ must be visible")
        else:
            assert_equal(nonzero, 0)


def run_bits(c: Circuit, mut bits: List[Int]) raises:
    """Classical simulation of X, CX and CCX, independent of QUMO's simulators."""
    for g in c.ops:
        if g.kind == Op.CX:
            bits[g.q1] ^= bits[g.q0]
        elif g.kind == Op.CCX:
            bits[g.q2] ^= bits[g.q0] & bits[g.q1]
        else:
            raise Error("unexpected gate in a Cuccaro adder")


def test_cuccaro_32_bits_random() raises:
    var n = 32
    var c = cuccaro_adder(n, carry_out=True)
    var rng = Rng(2024)
    for trial in range(300):
        var a = Int(rng.uniform() * 4294967296.0)
        var b = Int(rng.uniform() * 4294967296.0)
        if trial == 0:  # the longest carry chain
            a = 4294967295
            b = 1
        var cin = trial & 1
        var bits = List[Int](length=c.num_qubits, fill=0)
        for i in range(n):
            bits[i] = (a >> i) & 1
            bits[n + i] = (b >> i) & 1
        bits[2 * n] = cin
        run_bits(c, bits)
        var a_out = 0
        var s_out = bits[2 * n + 1] << n
        for i in range(n):
            a_out |= bits[i] << i
            s_out |= bits[n + i] << i
        assert_equal(a_out, a)
        assert_equal(s_out, a + b + cin)
        assert_equal(bits[2 * n], cin)


def test_gidney_6_bits_random() raises:
    var n = 6
    var c = gidney_adder(n, measured=False)
    var rng = Rng(5)
    for trial in range(12):
        var a = 63 if trial == 0 else Int(rng.uniform() * 64.0)
        var b = 1 if trial == 0 else Int(rng.uniform() * 64.0)
        assert_maps(c, a | (b << n), a | (((a + b) & 63) << n), "gidney 6 bits")


def test_counts() raises:
    for n in range(1, 12):
        assert_equal(count_kind(cuccaro_adder(n), Op.CCX), 2 * (n - 1))
        assert_equal(count_kind(cuccaro_adder(n, True), Op.CCX), 2 * n)
        assert_equal(estimate_resources(gidney_adder(n)).t_count, 4 * (n - 1))
        assert_equal(estimate_resources(gidney_adder(n, measured=False)).t_count, 8 * (n - 1))
        assert_equal(estimate_resources(gidney_adder(n, carry_out=True)).t_count, 4 * n)


def test_scattered_registers() raises:
    var c = Circuit(8)
    append_cuccaro_adder(c, [6, 1], [0, 4], 3, 7)
    for a in range(4):
        for b in range(4):
            var s = a + b
            var keep = ((a & 1) << 6) | ((a >> 1) << 1)
            assert_maps(c, keep | ((b & 1) << 0) | ((b >> 1) << 4),
                        keep | ((s & 1) << 0) | (((s >> 1) & 1) << 4) | ((s >> 2) << 7), "scattered")


def expect_error(which: Int, code: String) raises:
    var failed = False
    try:
        var c = Circuit(6, 1)
        if which == 0:
            append_cuccaro_adder(c, [0, 1], [2], 3)
        elif which == 1:
            append_cuccaro_adder(c, [0, 1], [1, 2], 3)
        elif which == 2:
            append_gidney_adder(c, [0, 1, 2], [3, 4, 5], [6])
        elif which == 3:
            _ = cuccaro_adder(0)
        elif which == 4:
            append_cuccaro_adder(c, [0, -1], [1, 2], 3)
        elif which == 5:
            append_gidney_adder(c, [0], [1], List[Int](), -2)
        elif which == 6:
            var u = Circuit(1)
            u.h(0)
            _ = controlled_conjugate(u, Circuit(1), [0])
        elif which == 7:
            var u = Circuit(1)
            u.rx(u.parameter("t"), 0)
            _ = conjugate(u, Circuit(1))
        elif which == 8:
            var u = Circuit(1, 1)
            u.x(0)
            u.c_if(0, 1)
            _ = conjugate(u, Circuit(1))
        else:
            append_cuccaro_adder(c, [0, 1], [2, 3], 4, -5)
    except e:
        failed = True
        assert_true(code in String(e), "case " + String(which) + ": " + String(e))
    assert_true(failed, "case " + String(which) + " must raise")


def test_errors() raises:
    for w in [0, 1, 2, 3, 4, 5, 9]:
        expect_error(w, "QM-E802")
    expect_error(6, "QM-E203")
    expect_error(7, "QM-E202")
    expect_error(8, "QM-E202")


def draper_phases(n: Int, k: Int) -> Circuit:
    var c = Circuit(n)
    for q in range(n):
        c.p(2.0 * pi * Float64(k * (1 << q)) / Float64(1 << n), q)
    return c^


def test_conjugate_is_draper_adder() raises:
    """QFT, phases, inverse QFT adds the constant k: an integer oracle for conjugate()."""
    var n = 4
    for k in [1, 5, 11]:
        var plain = conjugate(qft(n), draper_phases(n, k))
        var ctrl = controlled_conjugate(qft(n), draper_phases(n, k), [n])
        for x in range(1 << n):
            assert_maps(plain, x, (x + k) & 15, "draper")
            assert_maps(ctrl, x, x, "control off")
            assert_maps(ctrl, x | 16, ((x + k) & 15) | 16, "control on")


def test_controlled_conjugate_matches_controlled_by() raises:
    var u = Circuit(3)
    u.h(0)
    u.t(0)
    u.cx(0, 1)
    u.ry(0.7, 2)
    u.cx(1, 2)
    u.global_phase = 0.4
    var v = Circuit(3)
    v.rz(0.9, 2)
    v.sx(1)
    v.global_phase = -0.3
    var whole = controlled_by(conjugate(u, v), [3, 4])
    var cheap = controlled_conjugate(u, v, [3, 4])
    var worst = 0.0
    for x in range(32):
        var s = evolve(with_input(whole, x))
        var t = evolve(with_input(cheap, x))
        for i in range(32):
            worst = max(worst, abs(s.re[i] - t.re[i]), abs(s.im[i] - t.im[i]))
    assert_true(worst < 1e-10, "differs by " + String(worst))
    assert_true(len(cheap.ops) < len(whole.ops))


def test_conjugate_keeps_action_parameters_and_measurements() raises:
    var u = Circuit(1)
    u.h(0)
    var v = Circuit(1)
    v.rz(v.parameter("t"), 0)
    var c = conjugate(u, v)  # H RZ(t) H = RX(t)
    assert_equal(c.num_params(), 1)
    var s = evolve(c, [pi])
    assert_true(abs(s.im[1] + 1.0) < 1e-10)
    var m = Circuit(1, 1)
    m.measure(0, 0)
    assert_equal(conjugate(u, m).num_measurements, 1)


def main() raises:
    test_cuccaro_exhaustive()
    test_gidney_unitary_exhaustive()
    test_gidney_measured_exhaustive()
    test_gidney_measured_is_coherent()
    test_cuccaro_32_bits_random()
    test_gidney_6_bits_random()
    test_counts()
    test_scattered_registers()
    test_errors()
    test_conjugate_is_draper_adder()
    test_controlled_conjugate_matches_controlled_by()
    test_conjugate_keeps_action_parameters_and_measurements()
    print("test_arithmetic: all tests passed")
