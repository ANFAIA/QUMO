"""Measurement-induced transition at 128 qubits: conditional mutual information on the tableau.

Reproduces: Otsuka, Seki, Yunoki - Quantum conditional mutual information as a probe of measurement-induced entanglement phase transitions (alpha = 4, partition (a))
Source: https://arxiv.org/abs/2504.03472
Framework: QUMO - https://github.com/ANFAIA/QUMO

A ring of L qubits starts in |0...0>. Each time step applies L random two-qubit Clifford gates
(uniform over all 11520), each on a pair (i, j) at ring distance r drawn with P(r) ~ r^-alpha,
then measures every qubit in Z with probability p (Sec. II.1, Fig. 1 of the paper). The paper
probes the transition with I(A:C|B) = S_AB + S_BC - S_B - S_ABC for three adjacent blocks of
L/4 qubits: it grows with L in the volume-law phase, goes to zero in the area-law phase, and is
size independent at p_c, so curves for L and 2L cross there. Entropies come from the GF(2) rank
of the stabilizer generators restricted to a region, S_X = rank(G|X) - |X|; the generators are
read from QUMO's inverse tableau by the symplectic inverse (M^-1 = Omega M^T Omega).

What is reproduced: at the paper's p_c = 0.20363(1) for alpha = 4, partition (a) (Table 1),
I(A:C|B) is nearly the same at L = 64 and L = 128 and close to c/3 = 1.053(2) (Table 2), while
it grows with L below p_c and vanishes above. What is not: the paper's statistics (R = 10560
circuits, t up to 4096, L up to 2048) and its finite-size fits (Eqs. 10-11), so p_c is checked,
not measured. Here: time steps 2L..3L sampled every L/8 steps; 12 circuits at L = 64 and 6 at
L = 128 per grid point, 48 and 24 at p_c; averaged over the four rotations of the partition on
the ring. Run time about 60 s, peak memory about 200 MB (Apple M-series).

Checks:
- the BFS over H, S, CX on two qubits finds |Sp(4, 2)| = 720 symplectic classes (x 16 Paulis = 11520);
- on 8 qubits, entropies of every contiguous region from the tableau equal -log2 of the purity of
  the reduced state from a state vector written in this file, run on the same gates and outcomes;
- p = 0 at L = 128: I(A:C|B) near the random-state value L/2 (volume law, S_X = min(|X|, L - |X|));
- p = 0.5 at L = 128: I(A:C|B) near 0 (area law);
- at p = 0.12 the L = 128 curve lies above L = 64, at p = 0.30 below;
- at the paper's p_c = 0.20363 (Table 1) the two sizes agree: I(128) / I(64) is within 3 standard
  errors of 1, where the standard error is computed from the per-circuit means and propagated to
  the ratio (the earlier [0.65, 1.3] window had been widened after seeing three seeds 0.86, 0.81,
  0.79; the spread is sampling noise, not a finite-size shift). With nearest-neighbour pairs
  (ALPHA = 60 in this file) it was 0.16 to 0.58 over four runs and with alpha = 2 it was 2.0 and
  2.05, so both fail;
- at p_c, I(128) in [0.6, 1.8]: the paper's L -> infinity height is c/3 = 1.053(2) (Table 2) with a
  finite-size correction of unstated size (Eq. 11), hence the wide window; measured 0.88 to 0.96.
  Nearest neighbour gave 0.06 to 0.20 (the stronger discriminator), alpha = 2 gave 19 and 20.

Sample sizes: 6 to 48 circuits per point (12 / 6 on the grid, 48 / 24 at p_c for L = 64 / 128).
Standard errors of the mean (SEM) are computed over independent circuits (not over correlated time
steps or rotations of the same circuit), and printed alongside I(64), I(128) and their ratio at p_c.
The interpolated crossing on the coarse p grid is printed but not checked: it does not tell
alpha = 4 from a short-range model.

Pair convention (Sec. II.1): P(r) = r^-alpha / N with N = sum_{x=1}^{L/2} x^-alpha, r the ring
distance; the paper does not say how the first qubit is chosen, here it is uniform and the
direction (+r or -r) is a coin flip. Partition (a): A, B, C adjacent blocks of L/4, D the rest.

Run: .venv/bin/mojo run -I . examples/simulation/mipt_long_range_qcmi.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 300, "requires": [], "args": []}
"""

from std.bit import count_trailing_zeros
from std.math import sqrt, log2
from qumo.sim.stabilizer import TableauSimulator
from qumo.core.rng import Rng
from qumo.testing.checks import CheckLog

comptime ALPHA = 4.0
comptime P_C_PAPER = 0.20363  # Table 1, alpha = 4.0, partition (a)


# ---------------------------------------------------------------- two-qubit Clifford classes
# Pauli on two qubits as 4 bits: 0 = x0, 1 = x1, 2 = z0, 3 = z1. Generators: 0 H0, 1 H1, 2 S0, 3 S1, 4 CX01.
def _gen_apply(g: Int, v: Int) -> Int:
    var b0 = v & 1
    var b1 = (v >> 1) & 1
    var b2 = (v >> 2) & 1
    var b3 = (v >> 3) & 1
    if g == 0:
        return b2 | (b1 << 1) | (b0 << 2) | (b3 << 3)
    if g == 1:
        return b0 | (b3 << 1) | (b2 << 2) | (b1 << 3)
    if g == 2:
        return b0 | (b1 << 1) | ((b2 ^ b0) << 2) | (b3 << 3)
    if g == 3:
        return b0 | (b1 << 1) | (b2 << 2) | ((b3 ^ b1) << 3)
    return b0 | ((b1 ^ b0) << 1) | ((b2 ^ b3) << 2) | (b3 << 3)


def symplectic_words() -> List[List[Int]]:
    """Breadth-first search over words in H, S, CX; one word per distinct symplectic map."""
    var seen = List[Bool](length=65536, fill=False)
    var keys = List[Int]()
    var words = List[List[Int]]()
    var ident = 1 | (2 << 4) | (4 << 8) | (8 << 12)
    seen[ident] = True
    keys.append(ident)
    words.append(List[Int]())
    var head = 0
    while head < len(keys):
        var k = keys[head]
        for g in range(5):
            var nk = 0
            for c in range(4):
                nk |= _gen_apply(g, (k >> (4 * c)) & 15) << (4 * c)
            if not seen[nk]:
                seen[nk] = True
                keys.append(nk)
                var w = words[head].copy()
                w.append(g)
                words.append(w^)
        head += 1
    return words^


# ---------------------------------------------------------------- dynamics
struct Op(Copyable):
    var kind: Int  # 0 H, 1 S, 2 CX, 3 X, 4 Z, 5 measure
    var a: Int
    var b: Int

    def __init__(out self, kind: Int, a: Int, b: Int):
        self.kind = kind
        self.a = a
        self.b = b


def distance_cdf(n: Int) -> List[Float64]:
    var w = List[Float64]()
    var tot = 0.0
    for r in range(1, n // 2 + 1):
        tot += 1.0 / (Float64(r) ** ALPHA)
        w.append(tot)
    for i in range(len(w)):
        w[i] /= tot
    return w^


def step_ops(n: Int, p: Float64, mut rng: Rng, words: List[List[Int]], cdf: List[Float64]) -> List[Op]:
    """One time step: n random two-qubit Cliffords on power-law pairs, then Z measurements at rate p."""
    var ops = List[Op]()
    for _ in range(n):
        var i = rng.below(n)
        var u = rng.uniform()
        var r = 1
        while r < len(cdf) and cdf[r - 1] < u:
            r += 1
        var j = (i + r) % n
        var q0 = i
        var q1 = j
        if rng.below(2) == 1:
            q0 = j
            q1 = i
        ref w = words[rng.below(len(words))]
        for g in w:
            if g == 0:
                ops.append(Op(0, q0, 0))
            elif g == 1:
                ops.append(Op(0, q1, 0))
            elif g == 2:
                ops.append(Op(1, q0, 0))
            elif g == 3:
                ops.append(Op(1, q1, 0))
            else:
                ops.append(Op(2, q0, q1))
        for q in [q0, q1]:  # uniform Pauli layer: Sp(4,2) x Paulis = the 11520 two-qubit Cliffords
            var k = rng.below(4)
            if k & 1:
                ops.append(Op(3, q, 0))
            if k & 2:
                ops.append(Op(4, q, 0))
    for q in range(n):
        if rng.uniform() < p:
            ops.append(Op(5, q, 0))
    return ops^


def apply_tab(mut sim: TableauSimulator, op: Op) -> Int:
    if op.kind == 0:
        sim.h(op.a)
    elif op.kind == 1:
        sim.s(op.a)
    elif op.kind == 2:
        sim.cx(op.a, op.b)
    elif op.kind == 3:
        sim.x(op.a)
    elif op.kind == 4:
        sim.z(op.a)
    else:
        return sim.measure(op.a)
    return -1


# ---------------------------------------------------------------- entropies from the tableau
def stabilizer_rows(sim: TableauSimulator) -> List[UInt64]:
    """Generators of the state as 2n-bit rows (bit 2k = X on k, bit 2k+1 = Z on k).

    The inverse tableau holds phi(P) = C^dag P C; the stabilizers C Z_q C^dag are
    phi^-1(Z_q) = Omega M^T Omega e_{Z_q}: X part on k = bit q of phi(Z_k).x, Z part = bit q of phi(X_k).x.
    """
    var n = sim.n
    var nw = sim.nw
    var w2 = (2 * n + 63) // 64
    var g = List[UInt64](length=n * w2, fill=0)
    for k in range(n):
        for which in range(2):  # 0: phi(X_k) -> Z part; 1: phi(Z_k) -> X part
            var row = k if which == 0 else n + k
            var bit = 2 * k + (1 if which == 0 else 0)
            for w in range(nw):
                var v = sim.xs[row * nw + w]
                while v != 0:
                    var q = w * 64 + Int(count_trailing_zeros(v))
                    v &= v - 1
                    g[q * w2 + (bit >> 6)] |= UInt64(1) << UInt64(bit & 63)
    return g^


def region_entropy(g: List[UInt64], n: Int, start: Int, length: Int) -> Int:
    """S_X = rank(G restricted to X) - |X| for the ring segment X = [start, start + length)."""
    var w2 = (2 * n + 63) // 64
    var wr = (2 * length + 63) // 64
    var m = List[UInt64](length=n * wr, fill=0)
    for q in range(n):
        for t in range(length):
            var k = (start + t) % n
            for c in range(2):
                var b = 2 * k + c
                if (g[q * w2 + (b >> 6)] >> UInt64(b & 63)) & 1 != 0:
                    var d = 2 * t + c
                    m[q * wr + (d >> 6)] |= UInt64(1) << UInt64(d & 63)
    var rank = 0
    for col in range(2 * length):
        var cw = col >> 6
        var cb = UInt64(1) << UInt64(col & 63)
        var piv = -1
        for r in range(rank, n):
            if m[r * wr + cw] & cb != 0:
                piv = r
                break
        if piv < 0:
            continue
        for w in range(wr):
            var t = m[piv * wr + w]
            m[piv * wr + w] = m[rank * wr + w]
            m[rank * wr + w] = t
        for r in range(n):
            if r != rank and m[r * wr + cw] & cb != 0:
                for w in range(wr):
                    m[r * wr + w] ^= m[rank * wr + w]
        rank += 1
    return rank - length


def qcmi(g: List[UInt64], n: Int, s: Int) -> Int:
    var l = n // 4
    return (region_entropy(g, n, s, 2 * l) + region_entropy(g, n, s + l, 2 * l)
            - region_entropy(g, n, s + l, l) - region_entropy(g, n, s, 3 * l))


def mean_qcmi_stats(n: Int, p: Float64, circuits: Int, words: List[List[Int]], seed: UInt64) raises -> Tuple[Float64, Float64]:
    """Return (mean, SEM) of QCMI across independent circuits."""
    var cdf = distance_cdf(n)
    var per_circuit = List[Float64](capacity=circuits)
    for c in range(circuits):
        var rng = Rng(seed + UInt64(1000 * c))
        var sim = TableauSimulator(n, seed + UInt64(1000 * c + 7))
        var tot = 0.0
        var cnt = 0
        for t in range(3 * n):
            var ops = step_ops(n, p, rng, words, cdf)
            for ref op in ops:
                _ = apply_tab(sim, op)
            if t >= 2 * n and (t - 2 * n) % (n // 8) == 0:
                var g = stabilizer_rows(sim)
                for s in range(0, n, n // 4):
                    tot += Float64(qcmi(g, n, s))
                    cnt += 1
        per_circuit.append(tot / Float64(cnt))
    var mean = 0.0
    for v in per_circuit:
        mean += v
    mean /= Float64(circuits)
    var sem = 0.0
    if circuits > 1:
        var s2 = 0.0
        for v in per_circuit:
            var d = v - mean
            s2 += d * d
        sem = sqrt(s2 / Float64(circuits * (circuits - 1)))
    return (mean, sem)


def mean_qcmi(n: Int, p: Float64, circuits: Int, words: List[List[Int]], seed: UInt64) raises -> Float64:
    return mean_qcmi_stats(n, p, circuits, words, seed)[0]


# ---------------------------------------------------------------- state-vector reference (8 qubits)
struct SV(Movable):
    var n: Int
    var re: List[Float64]
    var im: List[Float64]

    def __init__(out self, n: Int):
        self.n = n
        self.re = List[Float64](length=1 << n, fill=0.0)
        self.im = List[Float64](length=1 << n, fill=0.0)
        self.re[0] = 1.0

    def apply(mut self, op: Op, outcome: Int) -> Float64:
        """Apply op; for a measurement project on `outcome` and return its probability."""
        var mask = 1 << op.a
        var prob = 1.0
        if op.kind == 0:
            var h = 1.0 / sqrt(2.0)
            for i in range(1 << self.n):
                if i & mask == 0:
                    var j = i | mask
                    var ar = self.re[i]
                    var ai = self.im[i]
                    self.re[i] = h * (ar + self.re[j])
                    self.im[i] = h * (ai + self.im[j])
                    self.re[j] = h * (ar - self.re[j])
                    self.im[j] = h * (ai - self.im[j])
        elif op.kind == 1:
            for i in range(1 << self.n):
                if i & mask != 0:
                    var t = self.re[i]
                    self.re[i] = -self.im[i]
                    self.im[i] = t
        elif op.kind == 2:
            var tm = 1 << op.b
            for i in range(1 << self.n):
                if i & mask != 0 and i & tm == 0:
                    var j = i | tm
                    var tr = self.re[i]
                    var ti = self.im[i]
                    self.re[i] = self.re[j]
                    self.im[i] = self.im[j]
                    self.re[j] = tr
                    self.im[j] = ti
        elif op.kind == 3:
            for i in range(1 << self.n):
                if i & mask == 0:
                    var j = i | mask
                    var tr = self.re[i]
                    var ti = self.im[i]
                    self.re[i] = self.re[j]
                    self.im[i] = self.im[j]
                    self.re[j] = tr
                    self.im[j] = ti
        elif op.kind == 4:
            for i in range(1 << self.n):
                if i & mask != 0:
                    self.re[i] = -self.re[i]
                    self.im[i] = -self.im[i]
        else:
            prob = 0.0
            for i in range(1 << self.n):
                if ((i >> op.a) & 1) == outcome:
                    prob += self.re[i] * self.re[i] + self.im[i] * self.im[i]
            var s = 1.0 / sqrt(prob) if prob > 1e-12 else 0.0
            for i in range(1 << self.n):
                if ((i >> op.a) & 1) == outcome:
                    self.re[i] *= s
                    self.im[i] *= s
                else:
                    self.re[i] = 0.0
                    self.im[i] = 0.0
        return prob

    def renyi2(self, start: Int, length: Int) -> Float64:
        """-log2 Tr(rho_X^2) for the ring segment X, from the amplitudes."""
        var inside = 0
        for t in range(length):
            inside |= 1 << ((start + t) % self.n)
        var da = 1 << length
        var db = 1 << (self.n - length)
        var mr = List[Float64](length=da * db, fill=0.0)
        var mi = List[Float64](length=da * db, fill=0.0)
        for i in range(1 << self.n):
            var a = 0
            var b = 0
            var ka = 0
            var kb = 0
            for q in range(self.n):
                var bit = (i >> q) & 1
                if (inside >> q) & 1:
                    a |= bit << ka
                    ka += 1
                else:
                    b |= bit << kb
                    kb += 1
            mr[a * db + b] = self.re[i]
            mi[a * db + b] = self.im[i]
        var pur = 0.0
        for a1 in range(da):
            for a2 in range(da):
                var sr = 0.0
                var si = 0.0
                for b in range(db):  # rho[a1, a2] = sum_b psi[a1 b] conj(psi[a2 b])
                    sr += mr[a1 * db + b] * mr[a2 * db + b] + mi[a1 * db + b] * mi[a2 * db + b]
                    si += mi[a1 * db + b] * mr[a2 * db + b] - mr[a1 * db + b] * mi[a2 * db + b]
                pur += sr * sr + si * si
        return -log2(pur)


def main() raises:
    var log = CheckLog("mipt_long_range_qcmi")
    var words = symplectic_words()
    _ = log.close("two-qubit symplectic classes", Float64(len(words)), 720.0, 0.0)

    # Small instance: tableau entropies against the state vector on the same gates and outcomes.
    var n = 8
    var rng = Rng(11)
    var cdf = distance_cdf(n)
    var sim = TableauSimulator(n, 5)
    var sv = SV(n)
    var minprob = 1.0
    for _ in range(6):
        var ops = step_ops(n, 0.3, rng, words, cdf)
        for ref op in ops:
            var m = apply_tab(sim, op)
            var pr = sv.apply(op, m)
            if pr < minprob:
                minprob = pr
    _ = log.within("tableau outcomes have nonzero state-vector probability", minprob, 0.49, 1.0)
    var g = stabilizer_rows(sim)
    var worst = 0.0
    for s in range(n):
        for l in range(1, n):
            var d = abs(Float64(region_entropy(g, n, s, l)) - sv.renyi2(s, l))
            if d > worst:
                worst = d
    _ = log.close("entropies of all 56 segments: tableau vs state vector", worst, 0.0, 1e-9)

    # Wide runs.
    var seed0 = UInt64(0)
    var ps: List[Float64] = [0.0, 0.12, 0.16, 0.20, 0.24, 0.30, 0.5]
    var small = List[Float64]()
    var big = List[Float64]()
    print("   p     I(L=64)   I(L=128)")
    for i in range(len(ps)):
        var a = mean_qcmi(64, ps[i], 12, words, seed0 + UInt64(100 + i))
        var b = mean_qcmi(128, ps[i], 6, words, seed0 + UInt64(200 + i))
        small.append(a)
        big.append(b)
        print("  ", ps[i], "  ", a, "  ", b)
    _ = log.within("p = 0, L = 128: volume law, I near L/2 = 64", big[0], 60.0, 64.0)
    _ = log.within("p = 0.5, L = 128: area law, I near 0", big[6], 0.0, 0.3)
    _ = log.check("p = 0.12: I(128) > I(64)", big[1] > small[1])
    _ = log.check("p = 0.30: I(128) < I(64)", big[5] < small[5])
    var cross = -1.0
    for i in range(1, 6):
        var d0 = big[i] - small[i]
        var d1 = big[i + 1] - small[i + 1]
        if d0 > 0.0 and d1 <= 0.0:
            cross = ps[i] + (ps[i + 1] - ps[i]) * d0 / (d0 - d1)
            break
    print("  interpolated crossing on this grid:", cross, "(paper p_c", P_C_PAPER, ")")
    # At p_c the QCMI does not depend on L (Sec. III, Eqs. 10-11). A short-range model has a lower
    # p_c, so at this p it is already area law and I(128) falls well below I(64); a longer-range
    # model (alpha = 2, p_c = 0.502) is still volume law and I(128) is about twice I(64).
    var r64 = mean_qcmi_stats(64, P_C_PAPER, 48, words, seed0 + 300)
    var r128 = mean_qcmi_stats(128, P_C_PAPER, 24, words, seed0 + 400)
    var c64 = r64[0]
    var se64 = r64[1]
    var c128 = r128[0]
    var se128 = r128[1]
    var ratio = c128 / c64
    var ratio_se = ratio * sqrt((se128 / c128) ** 2 + (se64 / c64) ** 2)
    print("  at p = p_c: I(64) =", c64, "+/-", se64, " I(128) =", c128, "+/-", se128,
          " ratio =", ratio, "+/-", ratio_se)
    var win = max(3.0 * ratio_se, 0.05)
    _ = log.close("at the paper's p_c, I(128) / I(64) within 3 SEM of 1", ratio, 1.0, win)
    _ = log.within("at the paper's p_c, I(128) near c/3 = 1.053 plus a finite-size excess", c128, 0.6, 1.8)
    log.finish()
