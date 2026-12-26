"""Late-time OTOCs of U(1) charge-conserving random circuits against their closed form.

Reproduces: Gharibyan et al. - Heuristic Quantum Advantage from the Butterfly Effect: OTOCs of Charge-Conserving Circuits on a Trapped-Ion Processor (Section 2 Eq. (4) and Eq. (8), Section 3 circuit model)
Source: https://arxiv.org/abs/2612.10163
Framework: QUMO - https://github.com/ANFAIA/QUMO

Model (paper, Section 3). One cycle applies a random Rz to every qubit, then on every edge of
the matching L_(t mod 5) the two-qubit gate diag(e^{ia}, e^{ib} V, e^{ic}), with a, b, c uniform
on [0, 2pi) and V Haar in U(2) on the charge-1 subspace {01, 10}. Every gate conserves
Q = sum_i n_i, n_i = (1 - Z_i)/2, so U is block diagonal over the sectors of charge q.
The OTOC is C2 = <psi| W Z_M W Z_M |psi> with W = U^dag X_B U and |psi> a computational basis
state of charge q, an eigenstate of Z_M with eigenvalue z (Eq. 1-3).

Claim under test (paper, Section 2, Eq. 4; it replaces U by independent Haar blocks per sector
and says deep U(1) random circuits approach that ensemble):
    E[C2] = z * mu_q * (1 - 2/N),   mu_q = 1 - 2q/N,
exact in N and q, depending on the bit string only through z. For the fourth-order OTOC, Eq. (8)
is the large-N limit E[C4] -> mu^2 + z mu (1 - mu^2), printed for comparison; the measured C4 is
checked within 0.05 against the leading finite-N Haar-block expression
(1 - 2/N)^2 * (mu^2 + z mu (1 - mu^2)) (z = +1).

How this differs from the paper:
- Graph: here five independent random perfect matchings per seed, cycled as L_(t mod 5), so
  the union is a 5-regular multigraph (an edge may repeat). The paper uses a random simple
  5-regular graph properly edge-coloured into five matchings.
- Size: N = 12 and 14 (several seeds, depth 40) instead of N = 34 (depth up to 50) and the
  64-qubit hardware run, which is not reproduced. No noise, no twirling, no RZZ compilation.
- B and M: M = qubit 0, B = qubit N-1, the initial charges on qubits N-q..N-1 (z = +1); one
  z = -1 case puts a charge on M. The paper puts B and M at the ends of a graph diameter.
- Average: over circuit seeds of the real circuit, not over the Haar-block ensemble; the
  finite-size spread per seed is O(D_q^(-1/2)), D_q = C(N, q), hence the 0.03 tolerance.

Checks:
- brute force (N = 4, depth 6): a dense 16x16 U built in this file from the gate list, with
  no simulator call, gives the same C2 and C4 as the state vector to 1e-10, is unitary, and
  has no matrix element between different charges (charge conservation, entry by entry);
- on the state vector at N = 12: U|psi> and W|psi> carry no weight outside charge q and
  q +- 1 respectively (charge conservation, explicitly);
- seed-averaged C2 at depth 40 equals Eq. (4) within 0.03 for N = 12, q in {3, 4, 6, 8, 9}
  and N = 14, q in {4, 7, 10}, plus one z = -1 case (sign flip of Eq. 4);
- early time differs from late time: at depth 1, C2 is still near 1 (the butterfly has not
  reached M), a physical limit, not a paper number.

Run: .venv/bin/mojo run -I . examples/chemistry_and_physics/otoc_charge_conserving.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 300, "requires": [], "args": []}
"""

from std.math import pi, cos, sin, sqrt
from std.bit import pop_count
from qumo.core.rng import Rng
from qumo.ir.gates import M4
from qumo.sim.statevector import StateVector
from qumo.testing.checks import CheckLog


# ------------------------------------------------------------------ the circuit as a gate list
struct Gates(Movable):
    """Gate list. Kind 0: Rz(theta) on a; kind 1: 4x4 `m` on (a, b), index = b(a) + 2 b(b)."""

    var kind: List[Int]
    var a: List[Int]
    var b: List[Int]
    var theta: List[Float64]
    var m: List[M4]

    def __init__(out self):
        self.kind = List[Int]()
        self.a = List[Int]()
        self.b = List[Int]()
        self.theta = List[Float64]()
        self.m = List[M4]()

    def add_rz(mut self, q: Int, th: Float64):
        self.kind.append(0); self.a.append(q); self.b.append(-1); self.theta.append(th); self.m.append(M4())

    def add_2q(mut self, q0: Int, q1: Int, g: M4):
        self.kind.append(1); self.a.append(q0); self.b.append(q1); self.theta.append(0.0); self.m.append(g)


def dagger(g: M4) -> M4:
    var o = M4()
    for r in range(4):
        for c in range(4):
            o.set(r, c, g.re[c * 4 + r], -g.im[c * 4 + r])
    return o


def haar_u2(mut rng: Rng) -> List[Float64]:
    """Haar U(2) as [re00, im00, re01, im01, re10, im10, re11, im11]: Gram-Schmidt of a
    complex Ginibre matrix (columns), which is Haar distributed (Mezzadri 2007)."""
    var ar = rng.normal(); var ai = rng.normal(); var br = rng.normal(); var bi = rng.normal()
    var n0 = sqrt(ar * ar + ai * ai + br * br + bi * bi)
    ar /= n0; ai /= n0; br /= n0; bi /= n0
    var cr = rng.normal(); var ci = rng.normal(); var dr = rng.normal(); var di = rng.normal()
    # project out column 0: <col0, col1> = conj(a) c + conj(b) d
    var pr = ar * cr + ai * ci + br * dr + bi * di
    var pi_ = ar * ci - ai * cr + br * di - bi * dr
    cr -= pr * ar - pi_ * ai; ci -= pr * ai + pi_ * ar
    dr -= pr * br - pi_ * bi; di -= pr * bi + pi_ * br
    var n1 = sqrt(cr * cr + ci * ci + dr * dr + di * di)
    cr /= n1; ci /= n1; dr /= n1; di /= n1
    return [ar, ai, cr, ci, br, bi, dr, di]


def charge_gate(mut rng: Rng) -> M4:
    """Gate diag(e^{ia}, e^{ib} V, e^{ic}) in the basis 00, 10, 01, 11 (index b(q0) + 2 b(q1))."""
    var a = 2.0 * pi * rng.uniform(); var b = 2.0 * pi * rng.uniform(); var c = 2.0 * pi * rng.uniform()
    var v = haar_u2(rng)
    var g = M4()
    g.set(0, 0, cos(a), sin(a))
    g.set(3, 3, cos(c), sin(c))
    var er = cos(b); var ei = sin(b)
    for r in range(2):
        for k in range(2):
            var vr = v[(r * 2 + k) * 2]; var vi = v[(r * 2 + k) * 2 + 1]
            g.set(1 + r, 1 + k, er * vr - ei * vi, er * vi + ei * vr)
    return g


def random_matching(n: Int, mut rng: Rng) -> List[Int]:
    var p = List[Int]()
    for i in range(n):
        p.append(i)
    for i in range(n - 1, 0, -1):
        var j = rng.below(i + 1)
        var t = p[i]; p[i] = p[j]; p[j] = t
    return p^  # pairs (p[0], p[1]), (p[2], p[3]), ...


def build_circuit(n: Int, depth: Int, seed: UInt64) -> Gates:
    var rng = Rng(seed)
    var layers = List[List[Int]]()
    for _ in range(5):
        layers.append(random_matching(n, rng))
    var g = Gates()
    for t in range(depth):
        for q in range(n):
            g.add_rz(q, 2.0 * pi * rng.uniform())
        ref lay = layers[t % 5]
        for e in range(n // 2):
            g.add_2q(lay[2 * e], lay[2 * e + 1], charge_gate(rng))
    return g^


# ------------------------------------------------------------------ state-vector evaluation
def apply_u(mut sv: StateVector, g: Gates, inverse: Bool):
    var count = len(g.kind)
    for s in range(count):
        var k = count - 1 - s if inverse else s
        if g.kind[k] == 0:
            var th = -g.theta[k] if inverse else g.theta[k]
            sv.apply_diag_1q(cos(th / 2), -sin(th / 2), cos(th / 2), sin(th / 2), g.a[k])
        else:
            sv.apply_2q(dagger(g.m[k]) if inverse else g.m[k], g.a[k], g.b[k])


def apply_w(mut sv: StateVector, g: Gates, qb: Int):
    apply_u(sv, g, False)
    sv.apply_x(qb)
    apply_u(sv, g, True)


def apply_zm(mut sv: StateVector, qm: Int):
    sv.apply_diag_1q(1.0, 0.0, -1.0, 0.0, qm)


def otocs(n: Int, g: Gates, start: Int, qb: Int, qm: Int) -> Tuple[Float64, Float64]:
    """(C2, C4) = z <phi_k| Z_M |phi_k>, phi_1 = W psi, phi_2 = W Z_M W psi (Eqs. 2-3)."""
    var z = -1.0 if (start >> qm) & 1 == 1 else 1.0
    var sv = StateVector.basis(n, start)
    apply_w(sv, g, qb)
    var c2 = z * sv.expectation_term(0, UInt64(1) << UInt64(qm))
    apply_zm(sv, qm)
    apply_w(sv, g, qb)
    var c4 = z * sv.expectation_term(0, UInt64(1) << UInt64(qm))
    return (c2, c4)


def weight_outside(sv: StateVector, keep0: Int, keep1: Int) -> Float64:
    var w = 0.0
    for i in range(sv.size()):
        var c = Int(pop_count(i))
        if c != keep0 and c != keep1:
            w += sv.re[i] * sv.re[i] + sv.im[i] * sv.im[i]
    return w


def start_state(n: Int, q: Int) -> Int:
    """Charges on qubits n-q .. n-1 (far from M = 0), so z = +1 for q < n."""
    var s = 0
    for i in range(n - q, n):
        s |= 1 << i
    return s


# ------------------------------------------------------------------ dense brute force (no simulator)
struct Dense(Movable):
    var d: Int
    var re: List[Float64]
    var im: List[Float64]

    def __init__(out self, d: Int):
        self.d = d
        self.re = List[Float64](length=d * d, fill=0.0)
        self.im = List[Float64](length=d * d, fill=0.0)


def dense_left_mul(mut u: Dense, g: Gates, k: Int):
    """Set u <- G_k u, G_k the full 2^n matrix of gate k, applied to every column."""
    var d = u.d
    for col in range(d):
        var nr = List[Float64](length=d, fill=0.0)
        var ni = List[Float64](length=d, fill=0.0)
        for row in range(d):
            var xr = u.re[row * d + col]; var xi = u.im[row * d + col]
            if g.kind[k] == 0:
                var th = g.theta[k] * (0.5 if (row >> g.a[k]) & 1 == 1 else -0.5)
                nr[row] += cos(th) * xr - sin(th) * xi
                ni[row] += cos(th) * xi + sin(th) * xr
            else:
                var qa = g.a[k]; var qb = g.b[k]
                var cin = ((row >> qa) & 1) + 2 * ((row >> qb) & 1)
                var base = row & ~((1 << qa) | (1 << qb))
                for r in range(4):
                    var out = base | ((r & 1) << qa) | ((r >> 1) << qb)
                    var mr = g.m[k].re[r * 4 + cin]; var mi = g.m[k].im[r * 4 + cin]
                    nr[out] += mr * xr - mi * xi
                    ni[out] += mr * xi + mi * xr
        for row in range(d):
            u.re[row * d + col] = nr[row]; u.im[row * d + col] = ni[row]


def dense_vec(u: Dense, vr: List[Float64], vi: List[Float64], adjoint: Bool) -> Tuple[List[Float64], List[Float64]]:
    var d = u.d
    var orr = List[Float64](length=d, fill=0.0)
    var oi = List[Float64](length=d, fill=0.0)
    for r in range(d):
        for c in range(d):
            var ar: Float64; var ai: Float64
            if adjoint:
                ar = u.re[c * d + r]; ai = -u.im[c * d + r]
            else:
                ar = u.re[r * d + c]; ai = u.im[r * d + c]
            orr[r] += ar * vr[c] - ai * vi[c]
            oi[r] += ar * vi[c] + ai * vr[c]
    return (orr^, oi^)


def dense_w(u: Dense, vr: List[Float64], vi: List[Float64], qb: Int) -> Tuple[List[Float64], List[Float64]]:
    var t = dense_vec(u, vr, vi, False)
    var xr = List[Float64](length=u.d, fill=0.0)
    var xi = List[Float64](length=u.d, fill=0.0)
    for i in range(u.d):
        xr[i ^ (1 << qb)] = t[0][i]; xi[i ^ (1 << qb)] = t[1][i]
    return dense_vec(u, xr, xi, True)


def dense_zexp(vr: List[Float64], vi: List[Float64], qm: Int) -> Float64:
    var s = 0.0
    for i in range(len(vr)):
        var p = vr[i] * vr[i] + vi[i] * vi[i]
        s += -p if (i >> qm) & 1 == 1 else p
    return s


def main() raises:
    var log = CheckLog("otoc_charge_conserving")

    # ---- 1. brute force at N = 4
    var nb = 4
    var gb = build_circuit(nb, 6, 7)
    var u = Dense(1 << nb)
    for i in range(u.d):
        u.re[i * u.d + i] = 1.0
    for k in range(len(gb.kind)):
        dense_left_mul(u, gb, k)
    var leak = 0.0
    var unit_err = 0.0
    for r in range(u.d):
        for c in range(u.d):
            if pop_count(r) != pop_count(c):
                leak = max(leak, abs(u.re[r * u.d + c]) + abs(u.im[r * u.d + c]))
            var sr = 0.0; var si = 0.0
            for k in range(u.d):
                sr += u.re[k * u.d + r] * u.re[k * u.d + c] + u.im[k * u.d + r] * u.im[k * u.d + c]
                si += u.re[k * u.d + r] * u.im[k * u.d + c] - u.im[k * u.d + r] * u.re[k * u.d + c]
            unit_err = max(unit_err, abs(sr - (1.0 if r == c else 0.0)) + abs(si))
    _ = log.within("N=4 dense U: no element between different charges", leak, 0.0, 1e-12)
    _ = log.within("N=4 dense U is unitary", unit_err, 0.0, 1e-10)
    var worst = 0.0
    for q in range(1, nb):
        var st = start_state(nb, q)
        var vr = List[Float64](length=u.d, fill=0.0)
        var vi = List[Float64](length=u.d, fill=0.0)
        vr[st] = 1.0
        var p1 = dense_w(u, vr, vi, nb - 1)
        var c2d = dense_zexp(p1[0], p1[1], 0)
        var zr = p1[0].copy(); var zi = p1[1].copy()
        for i in range(u.d):
            if i & 1 == 1:
                zr[i] = -zr[i]; zi[i] = -zi[i]
        var p2 = dense_w(u, zr, zi, nb - 1)
        var c4d = dense_zexp(p2[0], p2[1], 0)
        var sim = otocs(nb, gb, st, nb - 1, 0)
        print("N=4 q=", q, " C2 dense", c2d, " sv", sim[0], " C4 dense", c4d, " sv", sim[1])
        worst = max(worst, max(abs(c2d - sim[0]), abs(c4d - sim[1])))
    _ = log.within("N=4 state-vector C2, C4 equal the dense brute force", worst, 0.0, 1e-10)

    # ---- 2. charge conservation on the state vector, N = 12
    var n = 12
    var g12 = build_circuit(n, 40, 101)
    var st12 = start_state(n, 5)
    var sv = StateVector.basis(n, st12)
    apply_u(sv, g12, False)
    _ = log.within("N=12 q=5: U|psi> weight outside charge 5", weight_outside(sv, 5, 5), 0.0, 1e-12)
    sv.apply_x(n - 1)
    apply_u(sv, g12, True)
    _ = log.within("N=12 q=5: W|psi> weight outside charge 4, 6", weight_outside(sv, 4, 6), 0.0, 1e-12)

    # ---- 3. Eq. (4) at late time
    var seeds = 8
    var depth = 40
    var sizes: List[Int] = [12, 12, 12, 12, 12, 14, 14, 14]
    var charges: List[Int] = [3, 4, 6, 8, 9, 4, 7, 10]
    print("\n  N   q   mu_q*(1-2/N)  <C2> (t=40)   <C4> (t=40)  finite-N C4   Eq.8 large-N C4")
    for k in range(len(sizes)):
        var nn = sizes[k]; var q = charges[k]
        var mu = 1.0 - 2.0 * Float64(q) / Float64(nn)
        var c2 = 0.0; var c4 = 0.0
        for s in range(seeds):
            var g = build_circuit(nn, depth, UInt64(1000 * nn + 31 * q + s))
            var r = otocs(nn, g, start_state(nn, q), nn - 1, 0)
            c2 += r[0]; c4 += r[1]
        c2 /= Float64(seeds); c4 /= Float64(seeds)
        var pred = mu * (1.0 - 2.0 / Float64(nn))
        var eq8 = mu * mu + mu * (1.0 - mu * mu)
        var c4_pred = (1.0 - 2.0 / Float64(nn)) ** 2 * eq8
        print(" ", nn, " ", q, "  ", pred, "  ", c2, "  ", c4, "  ", c4_pred, "  ", eq8)
        _ = log.close("Eq.4 N=" + String(nn) + " q=" + String(q), c2, pred, 0.03)
        _ = log.close("finite-N C4 N=" + String(nn) + " q=" + String(q), c4, c4_pred, 0.05)

    # z = -1: a charge on M (qubit 0) plus q-1 charges far away
    var nz = 12; var qz = 4
    var stz = start_state(nz, qz - 1) | 1
    var c2z = 0.0
    for s in range(seeds):
        var g = build_circuit(nz, depth, UInt64(777 + s))
        c2z += otocs(nz, g, stz, nz - 1, 0)[0]
    c2z /= Float64(seeds)
    var muz = 1.0 - 2.0 * Float64(qz) / Float64(nz)
    _ = log.close("Eq.4 z=-1 N=12 q=4 (sign flips)", c2z, -muz * (1.0 - 2.0 / Float64(nz)), 0.03)

    # ---- 4. early time: depth 1, the operator has not spread to M
    var c2e = 0.0
    for s in range(seeds):
        var g = build_circuit(12, 1, UInt64(55 + s))
        c2e += otocs(12, g, start_state(12, 6), 11, 0)[0]
    c2e /= Float64(seeds)
    _ = log.within("depth 1: C2 near 1 (no scrambling yet)", c2e, 0.75, 1.0 + 1e-12)

    log.finish()
