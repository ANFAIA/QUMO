"""Complex-amplitude UCC excitations by the polar construction.

Reproduces: Harada, Lang, Hayashi, Tellgren and Sato - exact circuits for complex-parameterized fermionic excitations (Eqs. 15 and 17)
Source: https://arxiv.org/abs/2612.03554
Framework: QUMO - https://github.com/ANFAIA/QUMO

With a magnetic field (or any complex Hamiltonian) UCC amplitudes become
complex: exp(tau A - conj(tau) A^dag), tau = theta e^{i phi}. If N is Hermitian
with [N, A] = A, then e^{i phi N} A e^{-i phi N} = e^{i phi} A, so the complex
excitation is the real one conjugated by e^{i phi N}. For A = a+_q a_p, N = n_q;
for A = a+_s a+_r a_q a_p, N = n_s. Under Jordan-Wigner n = (I - Z)/2, so the
conjugation is RZ(-phi) before and RZ(+phi) after the real gate, on one qubit:
no extra CNOT and no Trotter split. QUMO's `append_single_excitation_complex`
and `append_double_excitation_complex` build exactly that.

This example uses 4 spin orbitals (interleaved, Hartree-Fock |0011>), applies
two complex singles and one complex double, and compares the result with a
dense matrix exponential of each Jordan-Wigner generator built here from
ladder operators (no QUMO gate code in the reference). It also compares with the
two-step split exp(theta cos(phi) (A - A^dag)) exp(i theta sin(phi) (A + A^dag))
that the paper calls the Trotter route, which is not exact.

Checks:
- double excitation on |0011>: amplitudes cos(theta) on |0011> and
  -e^{i phi} sin(theta) on |1100> (closed form, 1e-12);
- the full complex UCC state equals the product of dense matrix exponentials
  (1e-12), for tau including a pure imaginary one;
- the complex gate uses exactly as many 2-qubit gates as the real gate;
- the Trotter split differs from the exact gate (> 1e-3) at phi = pi/4.

Run: .venv/bin/mojo run -I . examples/chemistry_and_physics/complex_ucc_excitations.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 60, "requires": [], "args": []}
"""

from std.math import pi, cos, sin, sqrt
from qumo.ir.circuit import Circuit
from qumo.ir.param import Param
from qumo.sim.statevector import StateVector
from qumo.sim.runner import evolve
from qumo.algorithms.library import (
    append_double_excitation, append_double_excitation_complex, append_single_excitation_complex,
)
from qumo.testing.checks import CheckLog

comptime N = 4
comptime D = 16


def _apply_ladder(x: Int, j: Int, create: Bool, mut sign: Int) -> Int:
    var occ = (x >> j) & 1
    if (create and occ == 1) or (not create and occ == 0):
        return -1
    var below = x & ((1 << j) - 1)
    while below != 0:
        if (below & 1) == 1:
            sign = -sign
        below >>= 1
    return x ^ (1 << j)


def _op(orbs: List[Int], creates: List[Bool]) -> List[Float64]:
    var m = List[Float64](length=D * D, fill=0.0)
    for x in range(D):
        var y = x
        var sign = 1
        var k = len(orbs) - 1
        while k >= 0 and y >= 0:
            y = _apply_ladder(y, orbs[k], creates[k], sign)
            k -= 1
        if y >= 0:
            m[y * D + x] = Float64(sign)
    return m^


def _apply_exp(a: List[Float64], gr_s: Float64, gi_s: Float64, gr_h: Float64, gi_h: Float64,
               mut vr: List[Float64], mut vi: List[Float64]):
    """v <- exp(G) v, G = (gr_s + i gi_s) A + (gr_h + i gi_h) A^T, by Taylor series
    with 2^8 substeps (enough for |G| < 4 to 1e-15)."""
    var steps = 256
    for _ in range(steps):
        var tr = vr.copy()
        var ti = vi.copy()
        for k in range(1, 20):
            var nr = List[Float64](length=D, fill=0.0)
            var ni = List[Float64](length=D, fill=0.0)
            for i in range(D):
                for j in range(D):
                    var cr = (gr_s * a[i * D + j] + gr_h * a[j * D + i]) / Float64(steps)
                    var ci = (gi_s * a[i * D + j] + gi_h * a[j * D + i]) / Float64(steps)
                    nr[i] += cr * tr[j] - ci * ti[j]
                    ni[i] += cr * ti[j] + ci * tr[j]
            for i in range(D):
                tr[i] = nr[i] / Float64(k)
                ti[i] = ni[i] / Float64(k)
                vr[i] += tr[i]
                vi[i] += ti[i]


def _apply_exact(a: List[Float64], theta: Float64, phi: Float64, mut vr: List[Float64], mut vi: List[Float64]):
    """v <- exp(tau A - conj(tau) A^dag) v."""
    var t_r = theta * cos(phi)
    var t_i = theta * sin(phi)
    _apply_exp(a, t_r, t_i, -t_r, t_i, vr, vi)


def _dist(sv: StateVector, vr: List[Float64], vi: List[Float64]) -> Float64:
    var s = 0.0
    for i in range(D):
        s += (sv.re[i] - vr[i]) ** 2 + (sv.im[i] - vi[i]) ** 2
    return sqrt(s)


def main() raises:
    var log = CheckLog("qumo/complex_ucc_excitations")
    var a02 = _op([2, 0], [True, False])
    var a13 = _op([3, 1], [True, False])
    var d0123 = _op([3, 2, 1, 0], [True, True, False, False])

    # 1. complex double on Hartree-Fock: closed form
    var th = 0.37
    var ph = 1.1
    var c = Circuit(N)
    c.x(0)
    c.x(1)
    append_double_excitation_complex(c, th, ph, 0, 1, 2, 3)
    var sv = evolve(c)
    var e1 = sqrt((sv.re[3] - cos(th)) ** 2 + sv.im[3] ** 2)
    var e2 = sqrt((sv.re[12] + cos(ph) * sin(th)) ** 2 + (sv.im[12] + sin(ph) * sin(th)) ** 2)
    print("double on |0011>: amp(0011) =", sv.re[3], sv.im[3], " amp(1100) =", sv.re[12], sv.im[12])
    _ = log.within("double excitation matches cos(theta), -e^{i phi} sin(theta)", e1 + e2, 0.0, 1e-12)

    # 2. complex UCC state: singles (0->2, 1->3) then double, one pure imaginary tau
    var u = Circuit(N)
    var names: List[String] = ["s02_theta", "s02_phi", "s13_theta", "s13_phi", "d_theta", "d_phi"]
    var ps = List[Param]()
    for n in names:
        ps.append(u.parameter(n))
    u.x(0)
    u.x(1)
    append_single_excitation_complex(u, ps[0], ps[1], 0, 2)
    append_single_excitation_complex(u, ps[2], ps[3], 1, 3)
    append_double_excitation_complex(u, ps[4], ps[5], 0, 1, 2, 3)
    var x: List[Float64] = [0.21, 0.6, 0.15, pi / 2, 0.42, -2.3]
    var su = evolve(u, x)
    var vr = List[Float64](length=D, fill=0.0)
    var vi = List[Float64](length=D, fill=0.0)
    vr[3] = 1.0
    _apply_exact(a02, x[0], x[1], vr, vi)
    _apply_exact(a13, x[2], x[3], vr, vi)
    _apply_exact(d0123, x[4], x[5], vr, vi)
    var err = _dist(su, vr, vi)
    print("complex UCC state vs dense exponentials: |diff| =", err)
    _ = log.within("complex UCC state equals the exact product", err, 0.0, 1e-12)

    # 3. no extra 2-qubit gates
    var cr = Circuit(N)
    append_double_excitation(cr, 0.3, 0, 1, 2, 3)
    var cc = Circuit(N)
    append_double_excitation_complex(cc, 0.3, 0.8, 0, 1, 2, 3)
    print("2-qubit gates: real", cr.num_2q_gates(), " complex", cc.num_2q_gates())
    _ = log.check("complex double uses the real gate's 2-qubit count", cr.num_2q_gates() == cc.num_2q_gates())

    # 4. the two-step (Trotter) route is not exact at phi = pi/4
    var t = 0.9
    var p = pi / 4
    var er = List[Float64](length=D, fill=0.0)
    var ei = List[Float64](length=D, fill=0.0)
    er[3] = 1.0
    _apply_exact(d0123, t, p, er, ei)
    var tr = List[Float64](length=D, fill=0.0)
    var ti = List[Float64](length=D, fill=0.0)
    tr[3] = 1.0
    # exp(i theta2 (A + A^dag)) first, then exp(theta1 (A - A^dag)) (paper Eq. 12 order)
    _apply_exp(d0123, 0.0, t * sin(p), 0.0, t * sin(p), tr, ti)
    _apply_exp(d0123, t * cos(p), 0.0, -t * cos(p), 0.0, tr, ti)
    var gap = 0.0
    for i in range(D):
        gap += (er[i] - tr[i]) ** 2 + (ei[i] - ti[i]) ** 2
    gap = sqrt(gap)
    print("Trotter split vs exact at theta = 0.9, phi = pi/4: |diff| =", gap)
    _ = log.check("Trotter split is not exact", gap > 1e-3, String(gap))
    log.finish()

