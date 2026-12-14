"""QUOPS benchmark circuits, process polarization, mirror-circuit fidelity estimation and score Q.

Reproduces: Proctor et al. - Benchmarking the computational power of quantum computers (QUOPS circuits SI II, size Eqs. 9-10, polarization Eq. 1, MCFE Eqs. 37-41, score Q)
Source: https://arxiv.org/abs/2609.12146
Framework: QUMO - https://github.com/ANFAIA/QUMO

Model (paper, SI II.1-II.2). A QUOPS circuit of width w, even depth d and final-layer filling
fraction zeta has d/2 - 1 bulk layer pairs, each a random CNOT pairing of the w qubits (one
idle if w is odd) followed by R_P(theta) = exp(-i theta P / 2) on every qubit, P iid in
{X, Y, Z}, theta iid uniform on [0, 2 pi) (Eq. 8). The final pair acts the same way on a random
subset of zeta*w qubits. Size counts a rotation once and a CNOT twice:
    s_bulk = (2 floor(w/2) + w)(d/2 - 1),  s_final = 2 floor(zeta w / 2) + zeta w   (Eqs. 9-10)
and a shape (w, s) is admissible when w^2 <= s <= w^3.

Process polarization (Eq. 1): gamma = (4^n F - 1) / (4^n - 1) with F = Tr[U^-1 Lambda] / 4^n.
The paper prints Tr[U^-1 Lambda] with no division by 4^n; dividing by 4^n (so F is the process
fidelity and the identity channel gives F = 1) is our reading, the only one under which Eq. 1
gives gamma = 1 at zero noise. Here F is computed exactly by sending all 4^n Pauli operators through the ideal and
the noisy circuit as dense 2^n x 2^n matrices (n = 2..4).

Depolarizing conventions. SI I.2 writes D_p[rho] = p rho + (1 - p) I/2^n, so gamma(D_p U) = p:
p is the polarization. SI IV.2.3 writes a single-qubit (1 - p) rho + p (X rho X + Y rho Y +
Z rho Z)/3 with p the error probability (its depolarizing parameter is 4p/3). These are two
parameterisations of one channel, not a conflict. This file uses the SI I.2 form throughout:
a gate g with size weight s_g is followed by depolarizing with polarization f_g = (1 - eps)^s_g,
either "global" (on all n qubits) or "local" (on the gate's own qubits only).

MCFE (Eqs. 34-41): mirror circuit M1 = L' c^dag c L with L a layer of uniformly random
single-qubit Cliffords (all 24, enumerated here) and L' = Q L^-1 for a uniformly random Pauli
layer Q; its ideal output is the bit string x with x_q = 1 where Q_q is X or Y. From the exact
output distribution, h_k = Pr[Hamming distance k from x] and
    lambda = 4^n/(4^n - 1) * sum_k (-1/2)^k h_k - 1/(4^n - 1)          (Eq. 37)
    gamma_MCFE = sqrt(E[lambda(M1)]) / sqrt(E[lambda(M3)]),  M3 = L' L    (Eq. 41, g_ref = g)
Here the Clifford layers are noiseless (so E[lambda(M3)] = 1) and the inverse half c^dag
carries the same noise model as c.

Score Q (Methods): one sequence of admissible shapes (w_i, s_i) with strictly increasing size
is tested in order; the test stops at the first shape with gamma < alpha = 1/sqrt(e) and Q is
the size of the last passing shape. Our sequence: every admissible shape of widths 2..4, sorted
by size; when several widths reach the same size, the smallest width is kept (tie rule; the
paper does not fix the ordering). Each noise model walks the sequence with its own stop. The
main-text results section says physical-qubit devices reach about 1/(2 eps) QUOPS (derived in
SI III.3); under the global model gamma = (1 - eps)^s exactly, so the predicted Q
is the largest grid size with s <= ln(e^(1/2)) / -ln(1 - eps).

Checks:
- size: Eqs. 9-10 equal the counted gates (rotations + 2 x CNOT) for 200 random circuits;
- the dense density-matrix gate kernels in this file give the same noiseless output
  probabilities as QUMO's state-vector simulator (an independent code path), to 1e-12;
- Eq. 1 at eps = 0 gives gamma = 1; under global depolarizing gamma equals the closed form
  prod_g f_g = (1 - eps)^s (it commutes through U, SI I.2) to 1e-10, for n = 2, 3, 4;
- one local depolarizing channel on k of n qubits gives the closed form
  gamma = (4^(n-k)(1 + (4^k - 1) f) - 1)/(4^n - 1) (derived from the Pauli transfer matrix);
- MCFE gives 1 at zero noise, equals the exact Eq. 1 gamma to 1e-10 under global depolarizing
  (lambda of a globally depolarized definite-outcome state is exactly the polarization), and
  agrees with it within 0.02 under local depolarizing (the paper's "approximately");
- the shape list equals a brute-force enumeration: sizes counted on generated circuits over
  all (d, zeta w), kept when w^2 <= s <= w^3;
- the stop rule on a hand-made non-monotone gamma sequence (pass, fail, pass) gives the
  hand-computed Q;
- gated test: Q from exact Eq. 1 gamma (global model) equals the closed-form prediction, and
  Q from MCFE (local model) equals Q from exact gamma under the same local model.

Not reproduced: every hardware number (Table 1, the device scores and QUOPS rates Eq. 2),
capability regions measured on real devices, the wall-clock and kappa factors of Eq. 2,
error-mitigated or fault-tolerant results, finite-sample confidence bounds (gamma_lower,0.95:
exact distributions are used, no shots), compilation g(c) to native gates, and stochastic
Pauli / coherent noise (Eq. 49 is printed as a comparison only). Widths are 2-4 qubits.

Run: .venv/bin/mojo run -I . examples/noise_and_mitigation/quops_polarization_score.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 300, "requires": [], "args": []}
"""

from std.math import pi, cos, sin, sqrt, exp, log
from qumo.core.rng import Rng
from qumo.ir.gates import M2
from qumo.sim.statevector import StateVector
from qumo.testing.checks import CheckLog


# ------------------------------------------------------------------ QUOPS circuits
struct Circ(Movable):
    """Gate list. kind 0: R_P(theta) on a (pauli 1 X, 2 Y, 3 Z); kind 1: CNOT control a, target b."""

    var n: Int
    var kind: List[Int]
    var a: List[Int]
    var b: List[Int]
    var pauli: List[Int]
    var theta: List[Float64]

    def __init__(out self, n: Int):
        self.n = n
        self.kind = List[Int](); self.a = List[Int](); self.b = List[Int]()
        self.pauli = List[Int](); self.theta = List[Float64]()

    def add_rot(mut self, q: Int, p: Int, th: Float64):
        self.kind.append(0); self.a.append(q); self.b.append(-1); self.pauli.append(p); self.theta.append(th)

    def add_cx(mut self, c: Int, t: Int):
        self.kind.append(1); self.a.append(c); self.b.append(t); self.pauli.append(0); self.theta.append(0.0)

    def size(self) -> Int:
        var s = 0
        for i in range(len(self.kind)):
            s += 1 if self.kind[i] == 0 else 2
        return s


def shuffled(n: Int, mut rng: Rng) -> List[Int]:
    var p = List[Int]()
    for i in range(n):
        p.append(i)
    for i in range(n - 1, 0, -1):
        var j = rng.below(i + 1)
        var t = p[i]; p[i] = p[j]; p[j] = t
    return p^


def layer_pair(mut c: Circ, qubits: List[Int], mut rng: Rng):
    """Random CNOT pairing of `qubits` (one idle if odd), then R_P(theta) on each of them."""
    var m = len(qubits)
    var p = shuffled(m, rng)
    for e in range(m // 2):
        c.add_cx(qubits[p[2 * e]], qubits[p[2 * e + 1]])
    for i in range(m):
        c.add_rot(qubits[i], 1 + rng.below(3), 2.0 * pi * rng.uniform())


def quops_circuit(w: Int, d: Int, m_final: Int, seed: UInt64) -> Circ:
    """Width w, even depth d, final layer on m_final = zeta*w qubits."""
    var rng = Rng(seed)
    var c = Circ(w)
    var all_q = List[Int]()
    for q in range(w):
        all_q.append(q)
    for _ in range(d // 2 - 1):
        layer_pair(c, all_q, rng)
    var p = shuffled(w, rng)
    var sub = List[Int]()
    for i in range(m_final):
        sub.append(p[i])
    layer_pair(c, sub, rng)
    return c^


def size_formula(w: Int, d: Int, m_final: Int) -> Int:
    return (2 * (w // 2) + w) * (d // 2 - 1) + 2 * (m_final // 2) + m_final  # Eqs. 9-10


# ------------------------------------------------------------------ dense operators (2^n x 2^n)
struct Op(Copyable, Movable):
    var dim: Int
    var re: List[Float64]
    var im: List[Float64]

    def __init__(out self, dim: Int):
        self.dim = dim
        self.re = List[Float64](length=dim * dim, fill=0.0)
        self.im = List[Float64](length=dim * dim, fill=0.0)

    def scale_add(mut self, a: Float64, o: Op, b: Float64):
        """Set self = a self + b o."""
        for i in range(self.dim * self.dim):
            self.re[i] = a * self.re[i] + b * o.re[i]
            self.im[i] = a * self.im[i] + b * o.im[i]

    def trace_re(self) -> Float64:
        var t = 0.0
        for i in range(self.dim):
            t += self.re[i * self.dim + i]
        return t


def rot_matrix(p: Int, th: Float64) -> M2:
    """Rotation exp(-i th P / 2) = cos(th/2) I - i sin(th/2) P."""
    var c = cos(th / 2.0); var s = sin(th / 2.0)
    if p == 1:
        return M2(SIMD[DType.float64, 4](c, 0, 0, c), SIMD[DType.float64, 4](0, -s, -s, 0))
    if p == 2:
        return M2(SIMD[DType.float64, 4](c, -s, s, c), SIMD[DType.float64, 4](0, 0, 0, 0))
    return M2(SIMD[DType.float64, 4](c, 0, 0, c), SIMD[DType.float64, 4](-s, 0, 0, s))


def pauli_matrix(p: Int) -> M2:
    if p == 1:
        return M2(SIMD[DType.float64, 4](0, 1, 1, 0), SIMD[DType.float64, 4](0))
    if p == 2:
        return M2(SIMD[DType.float64, 4](0), SIMD[DType.float64, 4](0, -1, 1, 0))
    if p == 3:
        return M2(SIMD[DType.float64, 4](1, 0, 0, -1), SIMD[DType.float64, 4](0))
    return M2.identity()


def left_1q(mut x: Op, m: M2, q: Int):
    """Left multiply: x <- (m on qubit q) x."""
    var d = x.dim; var bit = 1 << q
    for i0 in range(d):
        if i0 & bit:
            continue
        var i1 = i0 | bit
        for c in range(d):
            var ar = x.re[i0 * d + c]; var ai = x.im[i0 * d + c]
            var br = x.re[i1 * d + c]; var bi = x.im[i1 * d + c]
            x.re[i0 * d + c] = m.re[0] * ar - m.im[0] * ai + m.re[1] * br - m.im[1] * bi
            x.im[i0 * d + c] = m.re[0] * ai + m.im[0] * ar + m.re[1] * bi + m.im[1] * br
            x.re[i1 * d + c] = m.re[2] * ar - m.im[2] * ai + m.re[3] * br - m.im[3] * bi
            x.im[i1 * d + c] = m.re[2] * ai + m.im[2] * ar + m.re[3] * bi + m.im[3] * br


def right_1q_dag(mut x: Op, m: M2, q: Int):
    """Right multiply: x <- x (m on qubit q)^dag:  new[r, j] = sum_k x[r, k] conj(m[j, k])."""
    var d = x.dim; var bit = 1 << q
    for r in range(d):
        for j0 in range(d):
            if j0 & bit:
                continue
            var j1 = j0 | bit
            var ar = x.re[r * d + j0]; var ai = x.im[r * d + j0]
            var br = x.re[r * d + j1]; var bi = x.im[r * d + j1]
            x.re[r * d + j0] = ar * m.re[0] + ai * m.im[0] + br * m.re[1] + bi * m.im[1]
            x.im[r * d + j0] = ai * m.re[0] - ar * m.im[0] + bi * m.re[1] - br * m.im[1]
            x.re[r * d + j1] = ar * m.re[2] + ai * m.im[2] + br * m.re[3] + bi * m.im[3]
            x.im[r * d + j1] = ai * m.re[2] - ar * m.im[2] + bi * m.re[3] - br * m.im[3]


def conj_1q(mut x: Op, m: M2, q: Int):
    left_1q(x, m, q); right_1q_dag(x, m, q)


def conj_cx(mut x: Op, c: Int, t: Int):
    """Conjugate: x <- CX x CX (a permutation of rows and columns)."""
    var d = x.dim
    var y = x.copy()
    for r in range(d):
        var pr = r ^ (1 << t) if (r >> c) & 1 else r
        for k in range(d):
            var pk = k ^ (1 << t) if (k >> c) & 1 else k
            x.re[r * d + k] = y.re[pr * d + pk]; x.im[r * d + k] = y.im[pr * d + pk]


def depolarize_local(mut x: Op, qs: List[Int], f: Float64):
    """Local depolarizing: x <- f x + (1 - f) 4^-k sum_P P x P over Paulis P on the k qubits qs (SI I.2 form)."""
    var k = len(qs)
    var acc = Op(x.dim)
    for code in range(1 << (2 * k)):
        var y = x.copy()
        for i in range(k):
            var p = (code >> (2 * i)) & 3
            if p != 0:
                conj_1q(y, pauli_matrix(p), qs[i])
        acc.scale_add(1.0, y, 1.0)
    x.scale_add(f, acc, (1.0 - f) / Float64(1 << (2 * k)))


def depolarize_global(mut x: Op, f: Float64):
    """Global depolarizing: x <- f x + (1 - f) Tr(x) I / 2^n."""
    var tr_re = x.trace_re()
    var tr_im = 0.0
    for i in range(x.dim):
        tr_im += x.im[i * x.dim + i]
    for i in range(x.dim * x.dim):
        x.re[i] *= f; x.im[i] *= f
    for i in range(x.dim):
        x.re[i * x.dim + i] += (1.0 - f) * tr_re / Float64(x.dim)
        x.im[i * x.dim + i] += (1.0 - f) * tr_im / Float64(x.dim)


comptime NOISE_NONE = 0
comptime NOISE_GLOBAL = 1
comptime NOISE_LOCAL = 2


def apply_gate(mut x: Op, c: Circ, i: Int, inverse: Bool, noise: Int, eps: Float64):
    var qs = List[Int]()
    qs.append(c.a[i])
    var weight = 1
    if c.kind[i] == 0:
        var th = -c.theta[i] if inverse else c.theta[i]
        conj_1q(x, rot_matrix(c.pauli[i], th), c.a[i])
    else:
        conj_cx(x, c.a[i], c.b[i])
        qs.append(c.b[i]); weight = 2
    var f = (1.0 - eps) ** weight
    if noise == NOISE_GLOBAL:
        depolarize_global(x, f)
    elif noise == NOISE_LOCAL:
        depolarize_local(x, qs, f)


def run_circuit(mut x: Op, c: Circ, noise: Int, eps: Float64):
    for i in range(len(c.kind)):
        apply_gate(x, c, i, False, noise, eps)


def run_inverse(mut x: Op, c: Circ, noise: Int, eps: Float64):
    for i in range(len(c.kind) - 1, -1, -1):
        apply_gate(x, c, i, True, noise, eps)


def pauli_op(n: Int, code: Int) -> Op:
    var x = Op(1 << n)
    for i in range(1 << n):
        x.re[i * (1 << n) + i] = 1.0
    for q in range(n):
        var p = (code >> (2 * q)) & 3
        if p != 0:
            left_1q(x, pauli_matrix(p), q)
    return x^


def polarization_exact(c: Circ, noise: Int, eps: Float64) -> Float64:
    """Eq. 1 with F = (1 / (2^n 4^n)) sum_P Tr[U P U^dag Lambda(P)]."""
    var n = c.n; var d = 1 << n; var d2 = d * d
    var acc = 0.0
    for code in range(d2):
        var ideal = pauli_op(n, code)
        var noisy = ideal.copy()
        run_circuit(ideal, c, NOISE_NONE, 0.0)
        run_circuit(noisy, c, noise, eps)
        for i in range(d):
            for j in range(d):
                acc += ideal.re[i * d + j] * noisy.re[j * d + i] - ideal.im[i * d + j] * noisy.im[j * d + i]
    var f = acc / Float64(d * d2)
    return (Float64(d2) * f - 1.0) / Float64(d2 - 1)


# ------------------------------------------------------------------ MCFE (Eqs. 34-41)
def same_up_to_phase(u: M2, v: M2) -> Bool:
    var tr = 0.0; var ti = 0.0  # Tr(u^dag v)
    for k in range(4):
        tr += u.re[k] * v.re[k] + u.im[k] * v.im[k]
        ti += u.re[k] * v.im[k] - u.im[k] * v.re[k]
    return abs(sqrt(tr * tr + ti * ti) - 2.0) < 1e-9


def clifford_group() -> List[M2]:
    """All 24 single-qubit Cliffords modulo phase, by closure of {H, S} from the identity."""
    var s2 = 1.0 / sqrt(2.0)
    var h = M2(SIMD[DType.float64, 4](s2, s2, s2, -s2), SIMD[DType.float64, 4](0))
    var s = M2(SIMD[DType.float64, 4](1, 0, 0, 0), SIMD[DType.float64, 4](0, 0, 0, 1))
    var group = List[M2]()
    group.append(M2.identity())
    var head = 0
    while head < len(group):
        var g = group[head]
        head += 1
        for gen in [h, s]:
            var cand = gen @ g
            var seen = False
            for e in group:
                if same_up_to_phase(e, cand):
                    seen = True
            if not seen:
                group.append(cand)
    return group^


def dagger2(m: M2) -> M2:
    return M2(SIMD[DType.float64, 4](m.re[0], m.re[2], m.re[1], m.re[3]),
              SIMD[DType.float64, 4](-m.im[0], -m.im[2], -m.im[1], -m.im[3]))


def lambda_eq37(x: Op, target: Int, n: Int) -> Float64:
    var d = 1 << n
    var sum = 0.0
    for y in range(d):
        var k = 0
        var diff = y ^ target
        for q in range(n):
            k += (diff >> q) & 1
        sum += x.re[y * d + y] * ((-0.5) ** k)
    var d2 = Float64(d * d)
    return d2 / (d2 - 1.0) * sum - 1.0 / (d2 - 1.0)


def mcfe(c: Circ, noise: Int, eps: Float64, samples: Int, seed: UInt64, cliff: List[M2]) -> Float64:
    var n = c.n; var d = 1 << n
    var rng = Rng(seed)
    var l1 = 0.0; var l3 = 0.0
    for _ in range(samples):
        var ls = List[Int](); var qs = List[Int]()
        var target = 0
        for q in range(n):
            ls.append(rng.below(24)); qs.append(rng.below(4))
            if qs[q] == 1 or qs[q] == 2:
                target |= 1 << q
        for which in range(2):  # 0: M1 = L' c^dag c L, 1: M3 = L' L
            var x = Op(d)
            x.re[0] = 1.0
            for q in range(n):
                conj_1q(x, cliff[ls[q]], q)
            if which == 0:
                run_circuit(x, c, noise, eps)
                run_inverse(x, c, noise, eps)
            for q in range(n):
                conj_1q(x, pauli_matrix(qs[q]) @ dagger2(cliff[ls[q]]), q)
            var lam = lambda_eq37(x, target, n)
            if which == 0:
                l1 += lam
            else:
                l3 += lam
    return sqrt(l1 / Float64(samples)) / sqrt(l3 / Float64(samples))


def eq49_product(c: Circ, eps: Float64) -> Float64:
    """Product of per-gate n-qubit process polarizations of the local channels (Eq. 49 form)."""
    var n = c.n
    var d2 = Float64(4 ** n)
    var g = 1.0
    for i in range(len(c.kind)):
        var k = 1 if c.kind[i] == 0 else 2
        var f = (1.0 - eps) ** k
        g *= (Float64(4 ** (n - k)) * (1.0 + Float64(4 ** k - 1) * f) - 1.0) / (d2 - 1.0)
    return g


# ------------------------------------------------------------------ admissible shapes
struct Shape(Copyable, Movable):
    var w: Int
    var d: Int
    var m: Int
    var s: Int

    def __init__(out self, w: Int, d: Int, m: Int, s: Int):
        self.w = w; self.d = d; self.m = m; self.s = s


def shapes_for_width(w: Int) -> List[Shape]:
    """Admissible shapes (w^2 <= s <= w^3) of one width, sorted by size (one per distinct s)."""
    var out = List[Shape]()
    var d = 2
    while size_formula(w, d, 1) <= w * w * w:
        for m in range(1, w + 1):
            var s = size_formula(w, d, m)
            if s >= w * w and s <= w * w * w:
                var dup = False
                for e in out:
                    if e.s == s:
                        dup = True
                if not dup:
                    out.append(Shape(w, d, m, s))
        d += 2
    for i in range(1, len(out)):  # insertion sort by s
        var j = i
        while j > 0 and out[j - 1].s > out[j].s:
            var t = out[j].copy(); out[j] = out[j - 1].copy(); out[j - 1] = t^
            j -= 1
    return out^


def global_sequence(w_lo: Int, w_hi: Int) -> List[Shape]:
    """All admissible shapes of widths w_lo..w_hi with strictly increasing size; on equal size
    the smallest width is kept."""
    var all_s = List[Shape]()
    for w in range(w_lo, w_hi + 1):
        for e in shapes_for_width(w):
            var dup = False
            for o in all_s:
                if o.s == e.s:
                    dup = True
            if not dup:
                all_s.append(e.copy())
    for i in range(1, len(all_s)):
        var j = i
        while j > 0 and all_s[j - 1].s > all_s[j].s:
            var t = all_s[j].copy(); all_s[j] = all_s[j - 1].copy(); all_s[j - 1] = t^
            j -= 1
    return all_s^


def gated_score(sizes: List[Int], gammas: List[Float64], alpha: Float64) -> Int:
    """Q = size of the last shape before the first gamma < alpha (0 if the first fails)."""
    var q = 0
    for i in range(len(sizes)):
        if gammas[i] < alpha:
            break
        q = sizes[i]
    return q


def main() raises:
    var checks = CheckLog("quops_polarization_score")
    var cliff = clifford_group()
    _ = checks.check("closure of {H, S} gives the 24 single-qubit Cliffords", len(cliff) == 24, String(len(cliff)))

    # (1) size formula, Eqs. 9-10
    var rng = Rng(2609)
    var bad = 0
    for t in range(200):
        var w = 2 + rng.below(7)
        var d = 2 * (1 + rng.below(6))
        var m = 1 + rng.below(w)
        var c = quops_circuit(w, d, m, UInt64(1000 + t))
        if c.size() != size_formula(w, d, m):
            bad += 1
    _ = checks.within("Eqs. 9-10 size = counted gates (200 random circuits, mismatches)", Float64(bad), 0.0, 0.0)

    # dense kernels vs QUMO state vector (noiseless output probabilities)
    var worst_sv = 0.0
    for w in range(2, 5):
        var c = quops_circuit(w, 6, w, UInt64(77 + w))
        var x = Op(1 << w)
        x.re[0] = 1.0
        run_circuit(x, c, NOISE_NONE, 0.0)
        var sv = StateVector(w)
        for i in range(len(c.kind)):
            if c.kind[i] == 0:
                sv.apply_1q(rot_matrix(c.pauli[i], c.theta[i]), c.a[i])
            else:
                sv.apply_cx(c.a[i], c.b[i])
        var pr = sv.probabilities()
        for y in range(1 << w):
            worst_sv = max(worst_sv, abs(pr[y] - x.re[y * (1 << w) + y]))
    _ = checks.within("density-matrix kernels = state-vector probabilities (w = 2..4)", worst_sv, 0.0, 1e-12)

    # (2) Eq. 1 against closed forms
    var eps = 0.01
    print("\n  w  d  zeta*w  s    gamma Eq.1 global  (1-eps)^s     gamma Eq.1 local  Eq.49 product")
    var worst_glob = 0.0; var worst_zero = 0.0
    for w in range(2, 5):
        var c = quops_circuit(w, 4 if w < 4 else 6, w - 1, UInt64(300 + w))
        var g0 = polarization_exact(c, NOISE_NONE, 0.0)
        var gg = polarization_exact(c, NOISE_GLOBAL, eps)
        var gl = polarization_exact(c, NOISE_LOCAL, eps)
        var pred = (1.0 - eps) ** c.size()
        worst_zero = max(worst_zero, abs(g0 - 1.0))
        worst_glob = max(worst_glob, abs(gg - pred))
        print(" ", w, " ", 4 if w < 4 else 6, " ", w - 1, "     ", c.size(), "  ", gg, "  ", pred, "  ", gl, "  ", eq49_product(c, eps))
    _ = checks.within("Eq. 1 at eps = 0 gives gamma = 1", worst_zero, 0.0, 1e-10)
    _ = checks.within("Eq. 1 global depolarizing = prod f_g = (1-eps)^s (SI I.2)", worst_glob, 0.0, 1e-10)

    # one local channel on k of n qubits: closed form from the Pauli transfer matrix
    var worst_loc = 0.0
    for n in range(2, 5):
        for k in range(1, 3):
            var c = Circ(n)
            if k == 1:
                c.add_rot(0, 1, 0.7)
            else:
                c.add_cx(0, 1)
            var f = (1.0 - 0.2) ** k
            var pred = (Float64(4 ** (n - k)) * (1.0 + Float64(4 ** k - 1) * f) - 1.0) / Float64(4 ** n - 1)
            worst_loc = max(worst_loc, abs(polarization_exact(c, NOISE_LOCAL, 0.2) - pred))
    _ = checks.within("Eq. 1 for one local channel on k of n qubits = PTM closed form", worst_loc, 0.0, 1e-12)

    # (3) MCFE vs Eq. 1
    var worst_m0 = 0.0; var worst_mg = 0.0; var worst_ml = 0.0
    print("\n  w  s    gamma Eq.1 local   gamma MCFE local   gamma Eq.1 global  gamma MCFE global")
    for w in range(2, 5):
        for rep in range(2):
            var c = quops_circuit(w, 4 + 2 * rep, w, UInt64(500 + 10 * w + rep))
            var m0 = mcfe(c, NOISE_NONE, 0.0, 8, UInt64(9 + w), cliff)
            var eg = polarization_exact(c, NOISE_GLOBAL, eps)
            var mg = mcfe(c, NOISE_GLOBAL, eps, 8, UInt64(19 + w), cliff)
            var el = polarization_exact(c, NOISE_LOCAL, eps)
            var ml = mcfe(c, NOISE_LOCAL, eps, 48, UInt64(29 + w + rep), cliff)
            worst_m0 = max(worst_m0, abs(m0 - 1.0))
            worst_mg = max(worst_mg, abs(mg - eg))
            worst_ml = max(worst_ml, abs(ml - el))
            print(" ", w, " ", c.size(), "  ", el, "  ", ml, "  ", eg, "  ", mg)
    _ = checks.within("MCFE (Eqs. 37-41) noiseless gives 1", worst_m0, 0.0, 1e-10)
    _ = checks.within("MCFE = Eq. 1 gamma under global depolarizing", worst_mg, 0.0, 1e-10)
    _ = checks.within("MCFE ~ Eq. 1 gamma under local depolarizing (|diff|)", worst_ml, 0.0, 0.02)

    # shape list against brute force: sizes counted on generated circuits, filtered by the cone
    var shape_bad = 0
    for w in range(2, 5):
        var listed = shapes_for_width(w)
        var brute = List[Int]()
        for d in range(2, 2 * w * w + 4, 2):
            for m in range(1, w + 1):
                var s = quops_circuit(w, d, m, UInt64(31 * d + m)).size()
                if s >= w * w and s <= w * w * w and not (s in brute):
                    brute.append(s)
        if len(brute) != len(listed):
            shape_bad += 1
        for e in listed:
            if not (e.s in brute):
                shape_bad += 1
    _ = checks.within("admissible shapes = brute-force cone enumeration (mismatches)", Float64(shape_bad), 0.0, 0.0)

    # stop rule on a hand-made non-monotone sequence: sizes 10, 20, 30 with gamma 0.9 (pass),
    # 0.5 (fail), 0.9 (pass). The test stops at s = 20, so Q = 10 (max over passes would be 30).
    _ = checks.within("gated stop rule on pass/fail/pass sequence gives Q = 10",
        Float64(gated_score([10, 20, 30], [0.9, 0.5, 0.9], exp(-0.5))), 10.0, 10.0)

    # (4) score Q by the gated test on one global sequence, alpha = 1/sqrt(e)
    var alpha = exp(-0.5)
    var eps_q = 0.014
    var s_star = 0.5 / -log(1.0 - eps_q)
    var seq = global_sequence(2, 4)
    var sizes = List[Int](); var g_glob = List[Float64](); var g_le = List[Float64](); var g_lm = List[Float64]()
    var q_pred = 0
    print("\n  gated test, eps =", eps_q, " alpha = 1/sqrt(e) =", alpha, " (one sequence, increasing s)")
    print("  w  s    gamma global   gamma local Eq.1   gamma local MCFE")
    for i in range(len(seq)):
        ref sh = seq[i]
        var c = quops_circuit(sh.w, sh.d, sh.m, UInt64(7000 + i))
        sizes.append(sh.s)
        g_glob.append(polarization_exact(c, NOISE_GLOBAL, eps_q))
        g_le.append(polarization_exact(c, NOISE_LOCAL, eps_q))
        g_lm.append(mcfe(c, NOISE_LOCAL, eps_q, 48, UInt64(8000 + i), cliff))
        print(" ", sh.w, " ", sh.s, "  ", g_glob[i], "  ", g_le[i], "  ", g_lm[i])
    # prediction: (1-eps)^s is monotone, so Q is the last sequence size with s <= s*
    for i in range(len(seq)):
        if Float64(seq[i].s) <= s_star:
            q_pred = seq[i].s
    var q_glob = gated_score(sizes, g_glob, alpha)
    var q_loc_exact = gated_score(sizes, g_le, alpha)
    var q_loc_mcfe = gated_score(sizes, g_lm, alpha)
    print("  Q global (Eq. 1) =", q_glob, " predicted from (1-eps)^s >= e^-1/2:", q_pred,
          " (s* =", s_star, ", 1/(2 eps) =", 0.5 / eps_q, ")")
    print("  Q local: Eq. 1 =", q_loc_exact, ", MCFE =", q_loc_mcfe)
    _ = checks.within("Q (global model) = closed-form prediction", Float64(q_glob - q_pred), 0.0, 0.0)
    _ = checks.within("Q from MCFE = Q from exact Eq. 1 (local model)", Float64(q_loc_mcfe - q_loc_exact), 0.0, 0.0)
    checks.finish()
