"""Stabilizer 2-Renyi entropy (magic) by the 4^n Pauli sum, and diagonal Clifford-hierarchy levels.

Reproduces: Lu, Kuo - Identifying Diagonal Clifford-Hierarchy Levels from Stabilizer Renyi Entropy (Lemma 3.2, Prop. 4.6)
Source: https://arxiv.org/abs/2612.10212
Source: https://arxiv.org/abs/2106.12587 (Leone, Oliviero, Hamma, "Stabilizer Renyi entropy", PRL 128, 050402 (2022))
Source: https://arxiv.org/abs/2612.16497 (Liu, Haug, Cai, Aolita, Roth; context only, see below)
Framework: QUMO - https://github.com/ANFAIA/QUMO

Definition (Leone, Oliviero, Hamma, Eq. (1); Lu-Kuo Eq. (28)): with d = 2^n and
a_P = <psi|P|psi> over the 4^n Hermitian Paulis {I,X,Y,Z}^n,
    M2(psi) = -log2( sum_P a_P^4 / d ) = log2 d - log2 F2(psi).
Leone-Oliviero-Hamma list (text after their Eq. (2)): M = 0 iff the pure state is a
stabilizer state, Clifford invariance, additivity on products. Their worked example gives
M_alpha(|H>^n) = (1-alpha)^-1 (n log(2^(1-alpha)+1) - n), i.e. M2 = n (1 - log2(3/2)) =
0.41504 n for |H> = |T> = (|0> + e^{i pi/4}|1>)/sqrt2 (Pauli expectations 1, 1/sqrt2, 1/sqrt2, 0).

The example computes F2 on QUMO's state vector with `StateVector.expectation_term`, cross-checked
by a brute-force <P> written here and, for stabilizer states, by the `TableauSimulator`.

Checks:
  1. brute-force <P> agrees with `expectation_term` on all 4^n Paulis of a random state;
  2. M2(|T>^k) = k (1 - log2(3/2)) for k = 1..7 (Leone-Oliviero-Hamma, closed form);
  3. M2 = 0 on random Clifford states, and every <P> equals the tableau's +-1/0;
  4. Clifford invariance: M2(C psi) = M2(psi) for random Cliffords C and T-doped psi;
  5. additivity on a product of two random (non-stabilizer) states;
  6. Lu-Kuo Sec. 3.1, Eq. (50)-(55): U_A = i^{f_A}, U_B = i^{f_B} on |+>^4 have
     intrinsic levels 3 and 4 (Eq. (53)), yet the same multiset of squared expectations
     "{1^{x1}, (1/4)^{x28}, (1/16)^{x128}, 0^{x99}}" (Eq. (54)), F2 = 13/4 for both:
     one fixed probe does not see the level. Levels are recomputed here by brute force
     from the hierarchy recursion (Eq. (19)), not taken from Eq. (22).
  7. Lu-Kuo Prop. 4.6, Eq. (82): for n = 4, U = (-1)^{b1 b2 b3} (CCZ, level 3) and
     V = (-1)^{b1 b2 b3 b4} (level 4) give F2 = 2^n on every affine line and plane
     probe (all enumerated here), while on the cube B = {(b1,b2,b3,0)}
     F2(U|B>) = (11/32) 2^n and F2(V|B>) = 2^n: support dimension 3 is needed.
     M2(U|B>) = log2(32/11) follows from it (derived, not printed in the paper).

Not reproduced: Lu-Kuo's general theorems (Thm. 3.1 for all n >= 4 and all probes; Thm. 4.4 and
Thm. C/5.1 that lines, planes and cubes fix every non-Clifford level) are shown only on the
explicit n = 4 instances above, with uniform affine probes (no phased stabilizer probes).
Random-unitary averages are not checked: Leone-Oliviero-Hamma bound the Haar-averaged stabilizing
power of a unitary (after their Eq. 10), not M2 of one state, so there is no value to compare with.
Liu et al. (2612.16497) use stabilizer nullity, not M2, and give no M2 values or diagonal-hierarchy
theorem; it is cited as context only. Cost is 4^n expectation values of 2^n amplitudes: n <= 7.

Run: .venv/bin/mojo run -I . examples/simulation/stabilizer_renyi_magic.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 300, "requires": [], "args": []}
"""

from std.math import cos, log, pi, sin, sqrt
from qumo.ir.circuit import Circuit
from qumo.sim.statevector import StateVector
from qumo.sim.runner import evolve
from qumo.sim.stabilizer import TableauSimulator
from qumo.core.rng import Rng
from qumo.testing.checks import CheckLog


def log2f(x: Float64) -> Float64:
    return log(x) / log(2.0)


def popc(v: Int) -> Int:
    var c = 0
    var x = v
    while x != 0:
        c += x & 1
        x >>= 1
    return c


def f2_moment(sv: StateVector) -> Float64:
    """F2 = sum_P <P>^4 over all 4^n Paulis, via QUMO's expectation_term."""
    var d = 1 << sv.num_qubits
    var s = 0.0
    for x in range(d):
        for z in range(d):
            var a = sv.expectation_term(UInt64(x), UInt64(z))
            s += a * a * a * a
    return s


def m2(sv: StateVector) -> Float64:
    return Float64(sv.num_qubits) - log2f(f2_moment(sv))


def brute_pauli(sv: StateVector, x: Int, z: Int) -> Float64:
    """<psi| i^{|x&z|} X^x Z^z |psi>, written from the amplitudes (independent of expectation_term)."""
    var d = 1 << sv.num_qubits
    var sr = 0.0
    var si = 0.0
    for b in range(d):
        var sg = -1.0 if (popc(z & b) & 1) == 1 else 1.0
        var c = b ^ x
        # conj(psi[c]) * psi[b]
        sr += sg * (sv.re[c] * sv.re[b] + sv.im[c] * sv.im[b])
        si += sg * (sv.re[c] * sv.im[b] - sv.im[c] * sv.re[b])
    var ny = popc(x & z) & 3
    if ny == 0:
        return sr
    if ny == 1:
        return -si
    if ny == 2:
        return -sr
    return si


def diag_state(n: Int, phase: List[Int], den: Int, support_mask: Int, support_val: Int) -> StateVector:
    """U_theta |A> with theta(b) = phase[b]/den and |A> uniform on {b : b & mask == val}."""
    var sv = StateVector(n)
    var d = 1 << n
    var cnt = 0
    for b in range(d):
        if (b & support_mask) == support_val:
            cnt += 1
    var amp = 1.0 / sqrt(Float64(cnt))
    for b in range(d):
        sv.re[b] = 0.0
        sv.im[b] = 0.0
        if (b & support_mask) == support_val:
            var ang = 2.0 * pi * Float64(phase[b]) / Float64(den)
            sv.re[b] = amp * cos(ang)
            sv.im[b] = amp * sin(ang)
    return sv^


def hierarchy_level(n: Int, theta: List[Int], den: Int) -> Int:
    """Brute-force level of the diagonal U_theta from Eq. (19): U X_j U^dag = X_j D_j with
    D_j(b) = theta(b ^ e_j) - theta(b); level 0 for a scalar, else 1 + max_j level(D_j)."""
    var d = 1 << n
    var const = True
    for b in range(d):
        if (theta[b] - theta[0]) % den != 0:
            const = False
    if const:
        return 0
    var best = 0
    for j in range(n):
        var dj = List[Int]()
        for b in range(d):
            dj.append(((theta[b ^ (1 << j)] - theta[b]) % den + den) % den)
        var l = hierarchy_level(n, dj, den)
        if l > best:
            best = l
    return 1 + best


def bit(b: Int, i: Int) -> Int:
    """Bit b_i in the paper's 1-based labels -> qubit i-1."""
    return (b >> (i - 1)) & 1


def random_clifford(n: Int, depth: Int, mut rng: Rng) -> Circuit:
    var c = Circuit(n)
    for _ in range(depth):
        var r = rng.below(3)
        var q = rng.below(n)
        if r == 0:
            c.h(q)
        elif r == 1:
            c.s(q)
        elif n > 1:
            var t = rng.below(n - 1)
            if t >= q:
                t += 1
            c.cx(q, t)
    return c^


def main() raises:
    var log_ = CheckLog("stabilizer_renyi_magic")
    var rng = Rng(20261211)
    var m2_t = 1.0 - log2f(1.5)

    # 1. brute-force <P> vs expectation_term on a random 3-qubit state
    var rc = Circuit(3)
    for q in range(3):
        rc.ry(rng.uniform() * 3.0, q)
        rc.rz(rng.uniform() * 3.0, q)
    rc.cx(0, 1)
    rc.cx(1, 2)
    rc.rx(0.7, 2)
    var rs = evolve(rc)
    var worst = 0.0
    for x in range(8):
        for z in range(8):
            var e = abs(rs.expectation_term(UInt64(x), UInt64(z)) - brute_pauli(rs, x, z))
            if e > worst:
                worst = e
    _ = log_.check("brute-force <P> == expectation_term (64 Paulis)", worst < 1e-12, "max diff " + String(worst))

    # 2. M2(|T>^k) closed form, additivity over k = 1..7
    print("k  M2(|T>^k)   k(1-log2(3/2))")
    for k in range(1, 8):
        var c = Circuit(k)
        for q in range(k):
            c.h(q)
            c.t(q)
        var v = m2(evolve(c))
        print(k, " ", v, " ", Float64(k) * m2_t)
        _ = log_.close("M2(|T>^" + String(k) + ")", v, Float64(k) * m2_t, 1e-10)

    # 3. stabilizer states: M2 = 0 and every <P> equals the tableau value
    for trial in range(3):
        var n = 4 + trial  # 4, 5, 6
        var c = random_clifford(n, 80, rng)
        var sv = evolve(c)
        var tab = TableauSimulator(n)
        for i in range(len(c.ops)):
            tab.apply_gate(c.ops[i])
        var d = 1 << n
        var mism = 0
        for x in range(d):
            for z in range(d):
                var qs = List[Int]()
                var ps = List[Int]()
                for q in range(n):
                    var hx = ((x >> q) & 1) == 1
                    var hz = ((z >> q) & 1) == 1
                    if hx or hz:
                        qs.append(q)
                        ps.append(2 if (hx and hz) else (1 if hx else 3))
                var tv = Float64(tab.expectation_sparse(qs, ps))
                if abs(sv.expectation_term(UInt64(x), UInt64(z)) - tv) > 1e-9:
                    mism += 1
        _ = log_.check("n=" + String(n) + " Clifford state: all 4^n <P> match tableau", mism == 0, String(mism) + " mismatches")
        _ = log_.close("n=" + String(n) + " Clifford state: M2", m2(sv), 0.0, 1e-10)

    # 4. Clifford invariance on T-doped states (n = 5, 3 T gates)
    for trial in range(3):
        var n = 5
        var base = random_clifford(n, 40, rng)
        for q in range(3):
            base.t(q)
        base.compose(random_clifford(n, 40, rng))
        var m_base = m2(evolve(base))
        var full = base.copy()
        full.compose(random_clifford(n, 120, rng))
        var m_full = m2(evolve(full))
        print("T-doped n=5: M2(psi) =", m_base, " M2(C psi) =", m_full)
        _ = log_.close("Clifford invariance, trial " + String(trial), m_full, m_base, 1e-9)
        _ = log_.check("T-doped state is non-stabilizer, trial " + String(trial), m_base > 1e-3, String(m_base))

    # 5. additivity on a product of two random states (3 + 3 qubits)
    var ca = Circuit(3)
    var cb = Circuit(3)
    for q in range(3):
        ca.ry(rng.uniform() * 3.0, q)
        ca.rz(rng.uniform() * 3.0, q)
        cb.rx(rng.uniform() * 3.0, q)
        cb.rz(rng.uniform() * 3.0, q)
    ca.cx(0, 1)
    ca.t(1)
    ca.cx(1, 2)
    cb.cx(2, 0)
    cb.ry(0.3, 0)
    var cab = Circuit(6)
    cab.compose(ca, 0)
    cab.compose(cb, 3)
    var ma = m2(evolve(ca))
    var mb = m2(evolve(cb))
    var mab = m2(evolve(cab))
    print("additivity: M2(a) =", ma, " M2(b) =", mb, " M2(a x b) =", mab)
    _ = log_.close("additivity M2(a x b) = M2(a) + M2(b)", mab, ma + mb, 1e-9)

    # 6. Lu-Kuo Lemma 3.2: same global moments, levels 3 and 4
    var n4 = 4
    var fa = List[Int]()
    var fb = List[Int]()
    for b in range(16):
        var b1 = bit(b, 1)
        var b2 = bit(b, 2)
        var b3 = bit(b, 3)
        var b4 = bit(b, 4)
        fa.append((b1 + b1 * b2 + b1 * b3 + b1 * b4) % 4)
        fb.append((b1 + b1 * b4 + b2 * b4 + b3 * b4 + b1 * b2 * b3) % 4)
    _ = log_.check("k(U_A) = 3 (Eq. 53, brute force)", hierarchy_level(n4, fa, 4) == 3, String(hierarchy_level(n4, fa, 4)))
    _ = log_.check("k(U_B) = 4 (Eq. 53, brute force)", hierarchy_level(n4, fb, 4) == 4, String(hierarchy_level(n4, fb, 4)))
    for which in range(2):
        var sv = diag_state(n4, fa if which == 0 else fb, 4, 0, 0)
        var c1 = 0
        var c4 = 0
        var c16 = 0
        var c0 = 0
        var other = 0
        for x in range(16):
            for z in range(16):
                var a = sv.expectation_term(UInt64(x), UInt64(z))
                var a2 = a * a
                if abs(a2 - 1.0) < 1e-9:
                    c1 += 1
                elif abs(a2 - 0.25) < 1e-9:
                    c4 += 1
                elif abs(a2 - 0.0625) < 1e-9:
                    c16 += 1
                elif a2 < 1e-9:
                    c0 += 1
                else:
                    other += 1
        var name = "U_A" if which == 0 else "U_B"
        print(name, "|+>^4 squared-expectation counts (1, 1/4, 1/16, 0):", c1, c4, c16, c0)
        _ = log_.check(name + " multiset {1:1, 1/4:28, 1/16:128, 0:99} (Eq. 54)",
                       c1 == 1 and c4 == 28 and c16 == 128 and c0 == 99 and other == 0)
        _ = log_.close(name + " F2 = 13/4 (Eq. 55)", f2_moment(sv), 13.0 / 4.0, 1e-10)
        _ = log_.close(name + " M2 = log2(64/13)", m2(sv), log2f(64.0 / 13.0), 1e-10)

    # 7. Lu-Kuo Prop. 4.6: dimension 3 is necessary
    var pu = List[Int]()
    var pv = List[Int]()
    for b in range(16):
        pu.append(bit(b, 1) * bit(b, 2) * bit(b, 3))
        pv.append(bit(b, 1) * bit(b, 2) * bit(b, 3) * bit(b, 4))
    _ = log_.check("k(U) = 3, k(V) = 4 (brute force)",
                   hierarchy_level(n4, pu, 2) == 3 and hierarchy_level(n4, pv, 2) == 4)
    var worst_low = 0.0
    var probes = 0
    # Canonical affine subspaces in F_2^4:
    #   line a + {0, v1}: unique representative has a < (a ^ v1)
    #   plane a + span(v1, v2): unique representative has a as the smallest of its 4 points
    #     and v1, v2 ordered with v1 < v2 < (v1 ^ v2)
    # This gives exactly 120 distinct lines + 140 distinct planes = 260 distinct subspaces per unitary.
    for which in range(2):
        var ph = pu.copy() if which == 0 else pv.copy()
        for a in range(16):
            for v1 in range(1, 16):
                var a1 = a ^ v1
                if a >= a1:
                    continue
                # line a + {0, v1}
                var lsv = _affine(n4, ph, a, v1, 0)
                worst_low = max(worst_low, abs(f2_moment(lsv) - 16.0))
                probes += 1
                for v2 in range(v1 + 1, 16):  # distinct nonzero v1, v2 are independent over GF(2)
                    var a2 = a ^ v2
                    var a3 = a ^ v1 ^ v2
                    if a < a2 and a < a3 and v2 < (v1 ^ v2):
                        var psv = _affine(n4, ph, a, v1, v2)
                        worst_low = max(worst_low, abs(f2_moment(psv) - 16.0))
                        probes += 1
    _ = log_.check("U, V: F2 = 2^n on every distinct affine line and plane probe",
                   probes == 520 and worst_low < 1e-9,
                   String(probes) + " distinct probes (260 x 2 unitaries), max |F2-16| = " + String(worst_low))
    # cube B = {(b1,b2,b3,0)}: U via QUMO's CCZ gate, V by its phase table
    var cu = Circuit(4)
    cu.h(0)
    cu.h(1)
    cu.h(2)
    cu.ccz(0, 1, 2)
    var su = evolve(cu)
    var svb = diag_state(n4, pv, 2, 8, 0)
    var fu = f2_moment(su)
    var fv = f2_moment(svb)
    print("cube B: F2(U|B>) =", fu, " F2(V|B>) =", fv, " M2(U|B>) =", m2(su))
    _ = log_.close("F2(U|B>) = (11/32) 2^n (Eq. 82)", fu, 11.0 / 32.0 * 16.0, 1e-10)
    _ = log_.close("F2(V|B>) = 2^n (Eq. 82)", fv, 16.0, 1e-10)
    _ = log_.close("M2(CCZ|+++>) = log2(32/11)", m2(su), log2f(32.0 / 11.0), 1e-10)

    print(log_.summary())
    if not log_.all_passed():
        raise Error("stabilizer_renyi_magic: checks failed")


def _affine(n: Int, phase: List[Int], a: Int, v1: Int, v2: Int) -> StateVector:
    """U_theta applied to the uniform superposition on a + span(v1, v2) (v2 = 0: a line)."""
    var pts = List[Int]()
    pts.append(a)
    pts.append(a ^ v1)
    if v2 != 0:
        pts.append(a ^ v2)
        pts.append(a ^ v1 ^ v2)
    var sv = StateVector(n)
    sv.re[0] = 0.0
    var amp = 1.0 / sqrt(Float64(len(pts)))
    for p in pts:
        var s = 1.0 if phase[p] == 0 else -1.0
        sv.re[p] = amp * s
    return sv^
