"""Complex-parameter fermionic excitations (Harada et al., arXiv:2612.03554).

Oracle: the Jordan-Wigner operator A (a+_q a_p, or a+_s a+_r a_q a_p) is built
here as a dense matrix from ladder operators acting on basis states (a_j picks
up (-1)^(occupied orbitals below j); |1> = occupied, qubit j = bit j), the
generator tau A - conj(tau) A^dag is exponentiated by scaling-and-squaring
Taylor series, and compared with the circuit unitary column by column
(evolve on each basis state). No QUMO gate code is used for the reference.
Covers every p < q (single) and p < q < r < s (double) on 4, 5 and 6 qubits,
tau = 0, pure real, pure imaginary and random complex, symbolic and constant
parameters, and the real case against the existing gates. Prints
`test_complex_excitations OK`.
"""

from std.math import pi, cos, sin, sqrt
from std.testing import assert_true

from qumo.ir.circuit import Circuit
from qumo.ir.param import Param
from qumo.sim.statevector import StateVector
from qumo.sim.runner import evolve_into
from qumo.core.rng import Rng
from qumo.algorithms.library import (
    append_single_excitation, append_double_excitation,
    append_single_excitation_complex, append_double_excitation_complex,
)


# ---------------------------------------------------------------- dense helpers
def _ladder(x: Int, j: Int, create: Bool, mut sign: Int) -> Int:
    """Apply a_j (or a+_j) to basis |x>; return new index or -1 (zero)."""
    var occ = (x >> j) & 1
    if create and occ == 1:
        return -1
    if not create and occ == 0:
        return -1
    var below = x & ((1 << j) - 1)
    var cnt = 0
    while below != 0:
        cnt += below & 1
        below >>= 1
    if cnt % 2 == 1:
        sign = -sign
    return x ^ (1 << j)


def _op_matrix(n: Int, orbs: List[Int], creates: List[Bool]) -> List[Float64]:
    """Real dense matrix of the product orbs[0] orbs[1] ... (rightmost acts first)."""
    var d = 1 << n
    var m = List[Float64](length=d * d, fill=0.0)
    for x in range(d):
        var y = x
        var sign = 1
        var k = len(orbs) - 1
        while k >= 0 and y >= 0:
            y = _ladder(y, orbs[k], creates[k], sign)
            k -= 1
        if y >= 0:
            m[y * d + x] = Float64(sign)
    return m^


def _matmul(d: Int, ar: List[Float64], ai: List[Float64], br: List[Float64], bi: List[Float64],
            mut cr: List[Float64], mut ci: List[Float64]):
    for i in range(d):
        for j in range(d):
            var sr = 0.0
            var si = 0.0
            for k in range(d):
                var xr = ar[i * d + k]
                var xi = ai[i * d + k]
                var yr = br[k * d + j]
                var yi = bi[k * d + j]
                sr += xr * yr - xi * yi
                si += xr * yi + xi * yr
            cr[i * d + j] = sr
            ci[i * d + j] = si


def _expm(d: Int, gr: List[Float64], gi: List[Float64], mut er: List[Float64], mut ei: List[Float64]):
    """exp(G) by scaling and squaring with a 24-term Taylor series."""
    var norm = 0.0
    for i in range(d * d):
        norm += gr[i] * gr[i] + gi[i] * gi[i]
    norm = sqrt(norm)
    var s = 0
    var scale = 1.0
    while norm * scale > 0.25:
        scale *= 0.5
        s += 1
    var ar = List[Float64](length=d * d, fill=0.0)
    var ai = List[Float64](length=d * d, fill=0.0)
    for i in range(d * d):
        ar[i] = gr[i] * scale
        ai[i] = gi[i] * scale
    # term = I; sum = I
    var tr = List[Float64](length=d * d, fill=0.0)
    var ti = List[Float64](length=d * d, fill=0.0)
    for i in range(d):
        tr[i * d + i] = 1.0
    for i in range(d * d):
        er[i] = tr[i]
        ei[i] = 0.0
    var nr = List[Float64](length=d * d, fill=0.0)
    var ni = List[Float64](length=d * d, fill=0.0)
    for k in range(1, 25):
        _matmul(d, tr, ti, ar, ai, nr, ni)
        for i in range(d * d):
            tr[i] = nr[i] / Float64(k)
            ti[i] = ni[i] / Float64(k)
            er[i] += tr[i]
            ei[i] += ti[i]
    for _ in range(s):
        _matmul(d, er, ei, er, ei, nr, ni)
        for i in range(d * d):
            er[i] = nr[i]
            ei[i] = ni[i]


def _exact(n: Int, a: List[Float64], theta: Float64, phi: Float64,
           mut er: List[Float64], mut ei: List[Float64]):
    """exp(tau A - conj(tau) A^T), tau = theta e^{i phi}, A real."""
    var d = 1 << n
    var tr = theta * cos(phi)
    var ti = theta * sin(phi)
    var gr = List[Float64](length=d * d, fill=0.0)
    var gi = List[Float64](length=d * d, fill=0.0)
    for i in range(d):
        for j in range(d):
            # tau A[i,j] - conj(tau) A[j,i]
            gr[i * d + j] = tr * a[i * d + j] - tr * a[j * d + i]
            gi[i * d + j] = ti * a[i * d + j] + ti * a[j * d + i]
    _expm(d, gr, gi, er, ei)


def _circuit_dist(c: Circuit, params: List[Float64], er: List[Float64], ei: List[Float64]) raises -> Float64:
    """max |U_circuit - E| entrywise (no global phase freedom)."""
    var d = 1 << c.num_qubits
    var worst = 0.0
    for x in range(d):
        var sv = StateVector.basis(c.num_qubits, x)
        evolve_into(sv, c, params)
        for y in range(d):
            var dr = sv.re[y] - er[y * d + x]
            var di = sv.im[y] - ei[y * d + x]
            var e = sqrt(dr * dr + di * di)
            if e > worst:
                worst = e
    return worst


def _taus(mut rng: Rng) -> List[Tuple[Float64, Float64]]:
    var out = List[Tuple[Float64, Float64]]()
    out.append((0.0, 0.0))                # tau = 0
    out.append((0.0, 1.3))                # tau = 0 with a phase
    out.append((0.7, 0.0))                # real
    out.append((-0.4, 0.0))               # negative real
    out.append((0.9, pi / 2))             # pure imaginary
    out.append((0.5, -pi / 2))            # pure imaginary, negative
    for _ in range(2):
        out.append((3.0 * (rng.uniform() - 0.5), 2.0 * pi * rng.uniform()))
    return out^


# ------------------------------------------------------------------------ tests
def test_single() raises:
    var rng = Rng(2612)
    var cases = 0
    for n in range(4, 7):
        for p in range(n):
            for q in range(p + 1, n):
                var a = _op_matrix(n, [q, p], [True, False])
                var taus = _taus(rng)
                for t in taus:
                    var th = t[0]
                    var ph = t[1]
                    var d = 1 << n
                    var er = List[Float64](length=d * d, fill=0.0)
                    var ei = List[Float64](length=d * d, fill=0.0)
                    _exact(n, a, th, ph, er, ei)
                    # symbolic theta and phi
                    var c = Circuit(n)
                    var pt = c.parameter("theta")
                    var pp = c.parameter("phi")
                    append_single_excitation_complex(c, pt, pp, p, q)
                    var err = _circuit_dist(c, [th, ph], er, ei)
                    assert_true(err < 1e-12, "single " + String(n) + " " + String(p) + "," + String(q) + " err " + String(err))
                    # constant parameters
                    var c2 = Circuit(n)
                    append_single_excitation_complex(c2, th, ph, p, q)
                    err = _circuit_dist(c2, List[Float64](), er, ei)
                    assert_true(err < 1e-12, "single const err " + String(err))
                    if ph == 0.0:
                        # real case: the existing gate gives the same unitary
                        var c3 = Circuit(n)
                        append_single_excitation(c3, th, p, q)
                        err = _circuit_dist(c3, List[Float64](), er, ei)
                        assert_true(err < 1e-12, "real single err " + String(err))
                    cases += 1
    print("  single excitations:", cases, "cases")


def test_double() raises:
    var rng = Rng(3554)
    var cases = 0
    for n in range(4, 7):
        for p in range(n):
            for q in range(p + 1, n):
                for r in range(q + 1, n):
                    for s in range(r + 1, n):
                        var a = _op_matrix(n, [s, r, q, p], [True, True, False, False])
                        var taus = _taus(rng)
                        for t in taus:
                            var th = t[0]
                            var ph = t[1]
                            var d = 1 << n
                            var er = List[Float64](length=d * d, fill=0.0)
                            var ei = List[Float64](length=d * d, fill=0.0)
                            _exact(n, a, th, ph, er, ei)
                            var c = Circuit(n)
                            var pt = c.parameter("theta")
                            var pp = c.parameter("phi")
                            append_double_excitation_complex(c, pt, pp, p, q, r, s)
                            var err = _circuit_dist(c, [th, ph], er, ei)
                            assert_true(err < 1e-12, "double " + String(n) + " err " + String(err))
                            if ph == 0.0:
                                var c3 = Circuit(n)
                                append_double_excitation(c3, th, p, q, r, s)
                                err = _circuit_dist(c3, List[Float64](), er, ei)
                                assert_true(err < 1e-12, "real double err " + String(err))
                            cases += 1
    print("  double excitations:", cases, "cases")


def test_oracle_sanity() raises:
    """The oracle is not trivially equal to the identity / a real rotation:
    with phi != 0 the real gate alone must disagree."""
    var n = 4
    var d = 1 << n
    var a = _op_matrix(n, [2, 0], [True, False])
    var er = List[Float64](length=d * d, fill=0.0)
    var ei = List[Float64](length=d * d, fill=0.0)
    _exact(n, a, 0.8, 1.1, er, ei)
    var c = Circuit(n)
    append_single_excitation(c, 0.8, 0, 2)
    assert_true(_circuit_dist(c, List[Float64](), er, ei) > 0.1)
    # wrong sandwich order (phases swapped) must also disagree
    var c2 = Circuit(n)
    c2.rz(1.1, 2)
    append_single_excitation(c2, 0.8, 0, 2)
    c2.rz(-1.1, 2)
    assert_true(_circuit_dist(c2, List[Float64](), er, ei) > 0.1)


def _err_code(msg: String) -> String:
    var b = msg.as_bytes()
    if len(b) >= 7:
        return String(msg[byte=0:7])
    return msg


def test_errors() raises:
    var c = Circuit(4)
    try:
        append_single_excitation_complex(c, 0.1, 0.2, 2, 1)
        assert_true(False, "expected QM-E801")
    except e:
        assert_true(_err_code(String(e)) == "QM-E801")
    try:
        append_double_excitation_complex(c, 0.1, 0.2, 0, 2, 1, 3)
        assert_true(False, "expected QM-E801")
    except e:
        assert_true(_err_code(String(e)) == "QM-E801")
    assert_true(len(c.ops) == 0, "rejected call must not append gates")


def main() raises:
    test_oracle_sanity()
    test_single()
    test_double()
    test_errors()
    print("test_complex_excitations OK")
