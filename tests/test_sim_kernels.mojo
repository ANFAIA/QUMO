"""Every state-vector kernel (SIMD high-qubit, SIMD low-qubit lane-shuffle and
scalar paths) against a naive dense reference, on every qubit (pair)."""

from std.math import cos, sin
from std.bit import pop_count
from qumo.ir.gates import Op, M2, M4, matrix_1q, matrix_2q
from qumo.ir.pauli import PauliSum
from qumo.sim.statevector import StateVector
from qumo.core.rng import Rng
from std.testing import assert_true


def random_state(n: Int, mut rng: Rng) -> StateVector:
    var sv = StateVector(n)
    for i in range(sv.size()):
        sv.re[i] = rng.uniform() - 0.5
        sv.im[i] = rng.uniform() - 0.5
    return sv^


def ref_m4(mut sv: StateVector, m: M4, q0: Int, q1: Int):
    """Naive dense 4x4 on (q0, q1); matrix index = b(q0) + 2 b(q1)."""
    var b0 = 1 << q0
    var b1 = 1 << q1
    for base in range(sv.size()):
        if (base & b0) != 0 or (base & b1) != 0:
            continue
        var idx: List[Int] = [base, base | b0, base | b1, base | b0 | b1]
        var ar = List[Float64]()
        var ai = List[Float64]()
        for k in range(4):
            ar.append(sv.re[idx[k]])
            ai.append(sv.im[idx[k]])
        for r in range(4):
            var sr = 0.0
            var si = 0.0
            for c in range(4):
                sr += m.re[r * 4 + c] * ar[c] - m.im[r * 4 + c] * ai[c]
                si += m.re[r * 4 + c] * ai[c] + m.im[r * 4 + c] * ar[c]
            sv.re[idx[r]] = sr
            sv.im[idx[r]] = si


def ref_m2(mut sv: StateVector, m: M2, t: Int):
    var s = 1 << t
    for i in range(sv.size()):
        if (i & s) != 0:
            continue
        var ar = sv.re[i]
        var ai = sv.im[i]
        var br = sv.re[i | s]
        var bi = sv.im[i | s]
        sv.re[i] = m.re[0] * ar - m.im[0] * ai + m.re[1] * br - m.im[1] * bi
        sv.im[i] = m.re[0] * ai + m.im[0] * ar + m.re[1] * bi + m.im[1] * br
        sv.re[i | s] = m.re[2] * ar - m.im[2] * ai + m.re[3] * br - m.im[3] * bi
        sv.im[i | s] = m.re[2] * ai + m.im[2] * ar + m.re[3] * bi + m.im[3] * br


def max_diff(a: StateVector, b: StateVector) -> Float64:
    var d = 0.0
    for i in range(a.size()):
        d = max(d, abs(a.re[i] - b.re[i]) + abs(a.im[i] - b.im[i]))
    return d


def check(a: StateVector, b: StateVector, what: String) raises:
    var d = max_diff(a, b)
    if d > 1e-12:
        raise Error("kernel mismatch: " + what + " diff=" + String(d))


def controlled(m: M2) -> M4:
    """Control = q0 (bit 0 of the matrix index), target = q1."""
    var out = M4()
    out.set(0, 0, 1)
    out.set(2, 2, 1)
    out.set(1, 1, m.re[0], m.im[0])
    out.set(1, 3, m.re[1], m.im[1])
    out.set(3, 1, m.re[2], m.im[2])
    out.set(3, 3, m.re[3], m.im[3])
    return out^


def main() raises:
    var rng = Rng(11)
    for n in [5, 7, 10, 14]:
        var psi = random_state(n, rng)
        var u = matrix_1q(Op.U, 0.7, -1.2, 0.4)
        var d = matrix_1q(Op.P, 0.9)
        d.re[0] = cos(0.3)
        d.im[0] = -sin(0.3)
        for t in range(n):
            var a = psi.copy()
            var b = psi.copy()
            a.apply_1q(u, t)
            ref_m2(b, u, t)
            check(a, b, "1q t=" + String(t))
            a = psi.copy()
            b = psi.copy()
            a.apply_1q(d, t)
            ref_m2(b, d, t)
            check(a, b, "diag t=" + String(t))
            a = psi.copy()
            b = psi.copy()
            a.apply_x(t)
            ref_m2(b, matrix_1q(Op.X), t)
            check(a, b, "x t=" + String(t))
            a = psi.copy()
            b = psi.copy()
            a.apply_scale(0.6, -0.8)
            var sc = M2.identity()
            sc.re[0] = 0.6
            sc.im[0] = -0.8
            sc.re[3] = 0.6
            sc.im[3] = -0.8
            ref_m2(b, sc, t)
            check(a, b, "scale")
        var r4 = M4()
        for k in range(16):
            r4.re[k] = rng.uniform() - 0.5
            r4.im[k] = rng.uniform() - 0.5
        var ph = M4.identity()
        ph.set(3, 3, cos(1.1), sin(1.1))
        var rzz = M4()
        rzz.set(0, 0, cos(0.35), -sin(0.35))
        rzz.set(1, 1, cos(0.35), sin(0.35))
        rzz.set(2, 2, cos(0.35), sin(0.35))
        rzz.set(3, 3, cos(0.35), -sin(0.35))
        for q0 in range(n):
            for q1 in range(n):
                if q0 == q1:
                    continue
                var tag = " (" + String(q0) + "," + String(q1) + ") n=" + String(n)
                var a = psi.copy()
                var b = psi.copy()
                a.apply_cx(q0, q1)
                ref_m4(b, matrix_2q(Op.CX), q0, q1)
                check(a, b, "cx" + tag)
                a = psi.copy()
                b = psi.copy()
                a.apply_cphase(cos(1.1), sin(1.1), q0, q1)
                ref_m4(b, ph, q0, q1)
                check(a, b, "cphase" + tag)
                a = psi.copy()
                b = psi.copy()
                a.apply_controlled_1q(u, q0, q1)
                ref_m4(b, controlled(u), q0, q1)
                check(a, b, "c1" + tag)
                a = psi.copy()
                b = psi.copy()
                a.apply_controlled_1q(d, q0, q1)
                ref_m4(b, controlled(d), q0, q1)
                check(a, b, "c1diag" + tag)
                a = psi.copy()
                b = psi.copy()
                a.apply_rzz(0.7, q0, q1)
                ref_m4(b, rzz, q0, q1)
                check(a, b, "rzz" + tag)
                a = psi.copy()
                b = psi.copy()
                a.apply_swap(q0, q1)
                ref_m4(b, matrix_2q(Op.SWAP), q0, q1)
                check(a, b, "swap" + tag)
                a = psi.copy()
                b = psi.copy()
                a.apply_2q(r4, q0, q1)
                ref_m4(b, r4, q0, q1)
                check(a, b, "2q" + tag)
        # multi-SWAP layer == product of the individual SWAPs: hand-picked
        # layers (n >= 10) mixing in-vector pairs (both bits < 3), lane x
        # vector pairs and run pairs, then random pairings
        var fa: List[Int] = [0, 2, 1, 1, 0, 0, 1, 2, 0, 1, 2, 6, 2, 0, 3, 4, 8, 9, 1]
        var fb: List[Int] = [1, 0, 4, 2, 3, 9, 8, 7, 3, 4, 5, 9, 1, 5, 7, 8, 3, 4, 7]
        var fk: List[Int] = [1, 2, 2, 3, 4, 4, 2, 1]  # pairs per layer, in order
        var off = 0
        for li in range(len(fk)):
            var qa = List[Int]()
            var qb = List[Int]()
            for i in range(fk[li]):
                qa.append(fa[off + i])
                qb.append(fb[off + i])
            off += fk[li]
            if n < 10:
                continue
            var a = psi.copy()
            var b = psi.copy()
            a.apply_swap_layer(qa, qb)
            for i in range(len(qa)):
                ref_m4(b, matrix_2q(Op.SWAP), qa[i], qb[i])
            check(a, b, "swap_layer fixed " + String(li) + " n=" + String(n))
        for trial in range(40):
            var perm = List[Int]()
            for q in range(n):
                perm.append(q)
            for i in range(n - 1, 0, -1):
                var j = rng.below(i + 1)
                var tmp = perm[i]
                perm[i] = perm[j]
                perm[j] = tmp
            var k = 1 + rng.below(n // 2)
            var qa = List[Int]()
            var qb = List[Int]()
            for i in range(k):
                qa.append(perm[2 * i])
                qb.append(perm[2 * i + 1])
            var a = psi.copy()
            var b = psi.copy()
            a.apply_swap_layer(qa, qb)
            for i in range(k):
                ref_m4(b, matrix_2q(Op.SWAP), qa[i], qb[i])
            check(a, b, "swap_layer trial " + String(trial) + " n=" + String(n))
    # large state: parallel paths of the swap layer (lane pass, run pass with
    # short / long runs, work items cut out of runs longer than 2^12)
    var big = random_state(20, rng)
    var la: List[Int] = [0, 3, 17, 0, 1, 6, 0, 1, 2, 10, 18, 3, 14]
    var lb: List[Int] = [19, 12, 5, 2, 9, 18, 19, 4, 13, 11, 19, 7, 15]
    var lk: List[Int] = [3, 3, 4, 1, 1, 1]
    var o2 = 0
    for li in range(len(lk)):
        var qa = List[Int]()
        var qb = List[Int]()
        for i in range(lk[li]):
            qa.append(la[o2 + i])
            qb.append(lb[o2 + i])
        o2 += lk[li]
        var a = big.copy()
        var b = big.copy()
        a.apply_swap_layer(qa, qb)
        for i in range(len(qa)):
            b.apply_swap(qa[i], qb[i])
        check(a, b, "swap_layer n=20 layer " + String(li))

    # --- readout, inner, apply_ccz, and Pauli expectation (scalar, SIMD, and parallel paths) ---
    def ref_expect_term(sv: StateVector, x: UInt64, z: UInt64) -> Float64:
        var xi = Int(x)
        var zi = Int(z)
        var ny = Int(pop_count(x & z)) & 3
        var sr = 0.0
        var si = 0.0
        for i in range(sv.size()):
            var j = i ^ xi
            var pr = sv.re[j] * sv.re[i] + sv.im[j] * sv.im[i]
            var pim = sv.re[j] * sv.im[i] - sv.im[j] * sv.re[i]
            if (pop_count(i & zi) & 1) == 1:
                sr -= pr
                si -= pim
            else:
                sr += pr
                si += pim
        if ny == 0: return sr
        if ny == 1: return -si
        if ny == 2: return -sr
        return si

    var test_ns: List[Int] = [1, 2, 5, 17]
    for n in test_ns:
        var s1 = random_state(n, rng)
        var s2 = random_state(n, rng)
        # norm_sq & probabilities
        var ref_n = 0.0
        var ps = s1.probabilities()
        for i in range(s1.size()):
            var p = s1.re[i] * s1.re[i] + s1.im[i] * s1.im[i]
            ref_n += p
            assert_true(abs(ps[i] - p) < 1e-12, "probabilities n=" + String(n))
        assert_true(abs(s1.norm_sq() - ref_n) < 1e-10 * max(1.0, ref_n), "norm_sq n=" + String(n))
        # inner
        var ip = s1.inner(s2)
        var rr = 0.0
        var ri = 0.0
        for i in range(s1.size()):
            rr += s1.re[i] * s2.re[i] + s1.im[i] * s2.im[i]
            ri += s1.re[i] * s2.im[i] - s1.im[i] * s2.re[i]
        var itol = 1e-10 * max(1.0, ref_n)
        assert_true(abs(ip[0] - rr) < itol and abs(ip[1] - ri) < itol, "inner n=" + String(n))
        # Pauli expectations: diagonal, low-qubit X/Y, high-qubit X/Y, mixed, all ny in 0..3
        var h_mix = PauliSum()
        var mask_all = (UInt64(1) << UInt64(n)) - 1
        var x_cases: List[UInt64] = [
            UInt64(0),
            UInt64(1) & mask_all,
            UInt64(5) & mask_all,
            UInt64(8) & mask_all,
            UInt64(0x19) & mask_all,
            (UInt64(1) << UInt64(n - 1)),
        ]
        var z_cases: List[UInt64] = [
            UInt64(0),
            UInt64(1) & mask_all,
            UInt64(7) & mask_all,
            UInt64(0x15) & mask_all,
            mask_all,
        ]
        var expected_sum = 0.0
        var cidx = 0
        for xc in x_cases:
            for zc in z_cases:
                var got = s1.expectation_term(xc, zc)
                var ref_v = ref_expect_term(s1, xc, zc)
                assert_true(abs(got - ref_v) < itol, "expectation_term n=" + String(n))
                var coeff = 0.13 * Float64((cidx % 5) - 2) + 0.07
                h_mix.add(coeff, xc, zc)
                expected_sum += coeff * ref_v
                cidx += 1
        assert_true(abs(s1.expectation(h_mix) - expected_sum) < 1e-9 * max(1.0, ref_n),
                    "expectation batched n=" + String(n))
        # apply_ccz (low-bit and high-bit triples)
        if n >= 5:
            var ccz_a = s1.copy()
            var ccz_b = s1.copy()
            ccz_a.apply_ccz(4, 0, 2)
            var m_lo = (1 << 4) | (1 << 0) | (1 << 2)
            for i in range(ccz_b.size()):
                if (i & m_lo) == m_lo:
                    ccz_b.re[i] = -ccz_b.re[i]
                    ccz_b.im[i] = -ccz_b.im[i]
            check(ccz_a, ccz_b, "ccz low-bit n=" + String(n))
            # every operand order (descending needs all three swaps of the sort)
            var orders: List[List[Int]] = [[4, 2, 0], [2, 4, 0], [2, 0, 4], [0, 4, 2], [0, 2, 4]]
            for o in orders:
                var ccz_o = s1.copy()
                ccz_o.apply_ccz(o[0], o[1], o[2])
                check(ccz_o, ccz_b, "ccz operand order n=" + String(n))
        if n >= 6:
            var ccz_a = s1.copy()
            var ccz_b = s1.copy()
            ccz_a.apply_ccz(5, 3, 4)
            var m_hi = (1 << 5) | (1 << 3) | (1 << 4)
            for i in range(ccz_b.size()):
                if (i & m_hi) == m_hi:
                    ccz_b.re[i] = -ccz_b.re[i]
                    ccz_b.im[i] = -ccz_b.im[i]
            check(ccz_a, ccz_b, "ccz high-bit n=" + String(n))
            # repeated qubits: CCZ(q, q, r) == CZ(q, r), CCZ(q, q, q) == Z(q)
            var ccz_rep1 = s1.copy()
            var ccz_ref1 = s1.copy()
            ccz_rep1.apply_ccz(2, 2, 5)
            ccz_ref1.apply_cphase(-1.0, 0.0, 2, 5)
            check(ccz_rep1, ccz_ref1, "ccz repeated (2,2,5) n=" + String(n))
            var ccz_rep2 = s1.copy()
            ccz_rep2.apply_ccz(5, 2, 5)
            check(ccz_rep2, ccz_ref1, "ccz repeated (5,2,5) n=" + String(n))
            var ccz_rep3 = s1.copy()
            var ccz_ref3 = s1.copy()
            ccz_rep3.apply_ccz(2, 2, 2)
            ccz_ref3.apply_diag_1q(1.0, 0.0, -1.0, 0.0, 2)
            check(ccz_rep3, ccz_ref3, "ccz repeated (2,2,2) n=" + String(n))

    print("test_sim_kernels OK")
