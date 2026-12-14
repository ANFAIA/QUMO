"""Verifying graph and GHZ states with nonadaptive Pauli measurements: test operators, spectral gaps, passing rates.

Reproduces: C. Li, Y. Wu, Z. Li, H. Zhu, "Optimal Verification of Graph States with Minimal Measurement Settings" (2026)
Source: https://arxiv.org/abs/2612.17315
Framework: QUMO - https://github.com/ANFAIA/QUMO

A verification strategy picks a Pauli measurement setting mu in {X, Y, Z}^n with probability p_mu and accepts when every
stabilizer element measurable in that setting reads +1. The paper's canonical test projector (End Matter Eq. (B1)) is
Pi_mu = 2^-r_mu sum_{x in K_mu} K^x, the average over the stabilizer elements compatible with mu, the verification operator is
Omega = sum_mu p_mu Pi_mu and the spectral gap is nu = 1 - lambda_2(Omega) (Eq. (1)). A state of fidelity F with the target passes
one test with probability Tr(Omega rho) <= 1 - nu (1 - F) (stated in the text after Eq. (1)), which is what makes nu the figure
of merit; Eq. (2) turns it into the copy count.

The example builds Omega for each strategy below by brute force: it multiplies the stabilizer generators into all 2^n group elements
(with their signs), keeps those whose Pauli on every qubit is I or the setting's Pauli, and sums the projectors as a PauliSum.
Then it checks:
- the gap from exact diagonalisation of Omega (`exact_spectrum`, n <= 7) against the paper's stated values, and against the
  paper's combinatorial formula Eq. (3), nu = 1 - max_{w != 0} sum_{mu : w in K_mu^perp} p_mu, evaluated in the example;
  for the 8-qubit cube (beyond `exact_spectrum`) the gap comes from the spectrum in the stabilizer eigenbasis (each joint
  syndrome s gives eigenvalue sum_mu p_mu [s in K_mu^perp]), which the n <= 7 cases cross-check against exact diagonalisation;
- Omega has eigenvalue 1 exactly once (the target always passes and nothing else does);
- the strategies and the paper's numbers:
    GHZ_3, GHZ_4, all-X and all-Z with weight 1/2: gap 1/2 (Letter, "Optimality can be costly": GHZ is verified with gap 1/2
      by all-X and all-Z);
    GHZ_3, GHZ_4, all-Z with weight 1/3 and the 2^(n-1) X/Y settings with an even number of Y, sharing 2/3 (End Matter App. D):
      gap 2/3 = nu_max (Theorem 1, Eq. (4)) with 2^(n-1) + 1 settings, the upper bound of Theorem 2, Eq. (5);
    Bell pair (2-vertex graph state), XZ, ZX, YY: gap 2/3 with 3 settings (the lower bound of Eq. (5));
    ring C_6 and the cube, the two X/Z settings of a proper 2-colouring: gap 1/2 (Letter: a k-colouring gives gap 1/k);
    the 8-qubit cube, the two X/Z checkerboards and all-Y with equal weights: gap 2/3 with 3 settings (Fig. 2 and App. C;
      the cube's biadjacency matrix B satisfies B B^T = I mod 2, the criterion of Prop. 4, Eq. (C1), also checked here);
    ring C_6, uniform over all 3^6 settings: not a strategy from the paper; its gap (0.2126) is printed and checked only against
      the separable bound nu <= 2/3 of Theorem 1;
- the operational meaning, by sampling: GHZ_4 and the cube are prepared, then rotated by RZ(0.6) on qubit 0 (a partial phase flip, Z error on qubit 0), so F < 1 (F from the
  QUMO statevector overlap). Each setting is measured with QUMO's `sample` after the basis change (H for X, Sdg then H for Y); a
  shot passes when every compatible stabilizer element evaluates to +1 on the outcome bits. The weighted passing frequency must lie
  within 5 standard errors of <psi|Omega|psi> (QUMO `expectation`), and that exact passing probability must not exceed
  1 - nu (1 - F), and must equal it to 1e-9: the Z error on qubit 0 reaches a single syndrome whose eigenvalue is lambda_2 for
  all four strategies, so the passing rate is exactly 1 - nu (1 - F) and the check fails if nu were wrong (a rotation that
  leaves the error undetected by no setting, e.g. RY on GHZ with all-X/all-Z, gives Tr(Omega rho) = F and tests nothing).

Not reproduced: the setting-count lower bounds themselves (that GHZ needs 2^(n-1) + 1 settings, Prop. 5 / Eq. (D2), and that no
graph state has s(G) = 4) are optimisation statements over all strategies; the example only shows that the paper's strategies reach
the stated gaps with the stated counts. The 6-setting open-chain protocol of Fig. 2 is not built (the figure's settings are not
given in text form), nor the asymptotic counts of Table 1, qudit results, or adaptive and entangled measurements. The sampled states
are pure rotations, not noisy mixed states. Sizes: n = 2 to 8.

Run: .venv/bin/mojo run -I . examples/algorithms/graph_state_verification.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 120, "requires": [], "args": []}
"""

from std.bit import pop_count
from std.math import sqrt
from qumo.ir.circuit import Circuit
from qumo.ir.pauli import PauliSum
from qumo.algorithms.hamiltonians import exact_spectrum
from qumo.algorithms.library import ghz
from qumo.sim.runner import evolve, expectation, sample
from qumo.testing.checks import CheckLog

comptime PX = 1
comptime PY = 2
comptime PZ = 3


@fieldwise_init
struct Elem(ImplicitlyCopyable):
    """A signed Hermitian Pauli string sign * P(x, z) (Y where both bits are set) and its group label."""
    var sign: Float64
    var x: UInt64
    var z: UInt64
    var label: Int


def ny(x: UInt64, z: UInt64) -> Int:
    return Int(pop_count(x & z))


def product(gens: List[Elem], lab: Int) raises -> Elem:
    """Product of gens[i]^lab_i in increasing i, with its sign. Raw form i^k X^x Z^z; Hermitian P(x, z) = i^ny X^x Z^z."""
    var k = 0
    var x: UInt64 = 0
    var z: UInt64 = 0
    for i in range(len(gens)):
        if (lab >> i) & 1 == 1:
            var g = gens[i]
            var kg = ny(g.x, g.z) + (2 if g.sign < 0 else 0)
            k += kg + 2 * Int(pop_count(z & g.x))
            x ^= g.x
            z ^= g.z
    var r = (k - ny(x, z)) & 3
    if r == 1 or r == 3:
        raise Error("non-Hermitian product: generators do not commute")
    return Elem(1.0 if r == 0 else -1.0, x, z, lab)


def pauli_at(e: Elem, q: Int) -> Int:
    var bx = (e.x >> UInt64(q)) & 1
    var bz = (e.z >> UInt64(q)) & 1
    if bx == 1 and bz == 1: return PY
    if bx == 1: return PX
    if bz == 1: return PZ
    return 0


def compatible(gens: List[Elem], setting: List[Int]) raises -> List[Elem]:
    """All stabilizer elements whose Pauli on each qubit is I or the setting's Pauli (the group K_mu)."""
    var n = len(setting)
    var out = List[Elem]()
    for lab in range(1 << len(gens)):
        var e = product(gens, lab)
        var ok = True
        for q in range(n):
            var p = pauli_at(e, q)
            if p != 0 and p != setting[q]:
                ok = False
                break
        if ok:
            out.append(e)
    return out^


def omega(gens: List[Elem], settings: List[List[Int]], probs: List[Float64]) raises -> PauliSum:
    var o = PauliSum()
    for m in range(len(settings)):
        var grp = compatible(gens, settings[m])
        var w = probs[m] / Float64(len(grp))
        for e in grp:
            o.add(w * e.sign, e.x, e.z)
    return o^


def syndrome_spectrum(gens: List[Elem], settings: List[List[Int]], probs: List[Float64]) raises -> List[Float64]:
    """Eigenvalue of Omega on the joint eigenvector with syndrome s: sum_mu p_mu [s . x = 0 for all x in K_mu].

    This is the paper's Eq. (3) written over all s (s = 0 is the target)."""
    var n = len(gens)
    var groups = List[List[Elem]]()
    for m in range(len(settings)):
        groups.append(compatible(gens, settings[m]))
    var ev = List[Float64]()
    for s in range(1 << n):
        var v = 0.0
        for m in range(len(settings)):
            var inperp = True
            for e in groups[m]:
                if pop_count(s & e.label) & 1 == 1:
                    inperp = False
                    break
            if inperp:
                v += probs[m]
        ev.append(v)
    return ev^


def gap_of(ev: List[Float64]) -> Tuple[Float64, Int]:
    """(1 - second largest eigenvalue, multiplicity of eigenvalue 1)."""
    var ones = 0
    var second = -1.0
    for v in ev:
        if abs(v - 1.0) < 1e-9:
            ones += 1
        elif v > second:
            second = v
    return (1.0 - second, ones)


def graph_gens(n: Int, edges: List[Tuple[Int, Int]]) -> List[Elem]:
    """K_i = X_i prod_{j ~ i} Z_j."""
    var g = List[Elem]()
    for i in range(n):
        var z: UInt64 = 0
        for e in edges:
            if e[0] == i: z |= UInt64(1) << UInt64(e[1])
            if e[1] == i: z |= UInt64(1) << UInt64(e[0])
        g.append(Elem(1.0, UInt64(1) << UInt64(i), z, 1 << i))
    return g^


def ghz_gens(n: Int) -> List[Elem]:
    """Z_i Z_{i+1} and X^n, the stabilizer of (|0..0> + |1..1>)/sqrt 2."""
    var g = List[Elem]()
    for i in range(n - 1):
        g.append(Elem(1.0, 0, (UInt64(3) << UInt64(i)), 1 << i))
    g.append(Elem(1.0, (UInt64(1) << UInt64(n)) - 1, 0, 1 << (n - 1)))
    return g^


def uniform(k: Int) -> List[Float64]:
    return List[Float64](length=k, fill=1.0 / Float64(k))


def ghz_two(n: Int) -> List[List[Int]]:
    var s = List[List[Int]]()
    s.append(List[Int](length=n, fill=PX))
    s.append(List[Int](length=n, fill=PZ))
    return s^


def ghz_optimal(n: Int, mut probs: List[Float64]) -> List[List[Int]]:
    """All-Z (weight 1/3) and every X/Y setting with an even number of Y (sharing 2/3), End Matter App. D."""
    var s = List[List[Int]]()
    s.append(List[Int](length=n, fill=PZ))
    probs.append(1.0 / 3.0)
    var k = 1 << (n - 1)
    for m in range(1 << n):
        if pop_count(m) & 1 == 0:
            var st = List[Int]()
            for q in range(n):
                st.append(PY if (m >> q) & 1 == 1 else PX)
            s.append(st^)
            probs.append((2.0 / 3.0) / Float64(k))
    return s^


def colouring(n: Int, colour: List[Int]) -> List[List[Int]]:
    """Two settings: X on colour 0 and Z on colour 1, then the reverse."""
    var s = List[List[Int]]()
    var a = List[Int]()
    var b = List[Int]()
    for q in range(n):
        a.append(PX if colour[q] == 0 else PZ)
        b.append(PZ if colour[q] == 0 else PX)
    s.append(a^)
    s.append(b^)
    return s^


def run_gap(mut log: CheckLog, name: String, gens: List[Elem], settings: List[List[Int]], probs: List[Float64],
            expected: Float64, has_paper: Bool) raises -> Float64:
    var n = len(gens)
    var spec = syndrome_spectrum(gens, settings, probs)
    var g3 = gap_of(spec)
    var gap = g3[0]
    if n <= 7:
        var ev = exact_spectrum(omega(gens, settings, probs), n)
        var ged = gap_of(ev)
        print(name, ": settings", len(settings), " gap (exact diagonalisation)", ged[0], " gap (Eq. 3)", gap)
        _ = log.close(name + " gap, exact diagonalisation vs Eq. (3)", ged[0], gap, 1e-9)
        _ = log.check(name + " eigenvalue 1 is nondegenerate (ED)", ged[1] == 1, String(ged[1]))
        gap = ged[0]
    else:
        print(name, ": settings", len(settings), " gap (syndrome spectrum, Eq. 3)", gap)
        _ = log.check(name + " eigenvalue 1 is nondegenerate", g3[1] == 1, String(g3[1]))
    if has_paper:
        _ = log.close(name + " gap vs paper", gap, expected, 1e-9)
    return gap


def basis_change(mut c: Circuit, settings: List[Int]):
    for q in range(len(settings)):
        if settings[q] == PX:
            c.h(q)
        elif settings[q] == PY:
            c.sdg(q)
            c.h(q)


def fidelity(a: Circuit, b: Circuit) raises -> Float64:
    var sa = evolve(a)
    var sb = evolve(b)
    var re = 0.0
    var im = 0.0
    for i in range(len(sa.re)):
        re += sa.re[i] * sb.re[i] + sa.im[i] * sb.im[i]
        im += sa.re[i] * sb.im[i] - sa.im[i] * sb.re[i]
    return re * re + im * im


def run_sampling(mut log: CheckLog, name: String, target: Circuit, gens: List[Elem], settings: List[List[Int]],
                 probs: List[Float64], gap: Float64, shots: Int) raises:
    var n = len(gens)
    var prep = target.copy()
    prep.rz(0.6, 0)
    var f = fidelity(target, prep)
    var exact = expectation(prep, omega(gens, settings, probs))
    var est = 0.0
    var var_ = 0.0
    for m in range(len(settings)):
        var grp = compatible(gens, settings[m])
        var c = Circuit(n, n, "verify")
        for op in prep.ops:
            c.ops.append(op)
        basis_change(c, settings[m])
        for q in range(n):
            c.measure(q, q)
        var res = sample(c, shots, seed=UInt64(1000 + m))
        var npass = 0
        for b in res.memory:
            var ok = True
            for e in grp:
                var supp = e.x | e.z
                var v = e.sign
                if pop_count(UInt64(b) & supp) & 1 == 1:
                    v = -v
                if v < 0:
                    ok = False
                    break
            if ok:
                npass += 1
        var q = Float64(npass) / Float64(shots)
        est += probs[m] * q
        var qe = max(q, 1.0 / Float64(shots))
        var_ += probs[m] * probs[m] * qe * (1.0 - qe) / Float64(shots)
    var se = sqrt(var_)
    var bound = 1.0 - gap * (1.0 - f)
    print(name, ": F =", f, " pass (sampled)", est, "+/-", se, " pass (exact)", exact, " bound 1 - nu(1 - F)", bound)
    _ = log.within(name + " sampled passing rate within 5 SE of Tr(Omega rho)", est, exact - 5.0 * se, exact + 5.0 * se)
    _ = log.check(name + " Tr(Omega rho) <= 1 - nu (1 - F)", exact <= bound + 1e-12,
                  String(exact) + " <= " + String(bound))
    _ = log.close(name + " Tr(Omega rho) at the bound (Z error hits a lambda_2 syndrome)", exact, bound, 1e-9)
    _ = log.check(name + " bound is not trivial (Tr(Omega rho) > F)", exact > f + 1e-6,
                  String(exact) + " > " + String(f))


def main() raises:
    var log = CheckLog("graph_state_verification")

    # GHZ: two settings (gap 1/2) and the optimal 2^(n-1) + 1 settings (gap 2/3).
    var g4opt_settings = List[List[Int]]()
    var g4opt_probs = List[Float64]()
    var g4two_gap = 0.0
    var g4opt_gap = 0.0
    for n in range(3, 5):
        var gens = ghz_gens(n)
        var two = ghz_two(n)
        var gt = run_gap(log, "GHZ_" + String(n) + " all-X/all-Z", gens, two, uniform(2), 0.5, True)
        var probs = List[Float64]()
        var opt = ghz_optimal(n, probs)
        _ = log.check("GHZ_" + String(n) + " optimal strategy has 2^(n-1) + 1 settings", len(opt) == (1 << (n - 1)) + 1,
                      String(len(opt)))
        var go = run_gap(log, "GHZ_" + String(n) + " App. D strategy", gens, opt, probs, 2.0 / 3.0, True)
        if n == 4:
            g4opt_settings = opt.copy()
            g4opt_probs = probs.copy()
            g4two_gap = gt
            g4opt_gap = go

    # Bell pair as the 2-vertex graph state (stabilizers XZ, ZX, YY): settings XZ, ZX, YY.
    var bell_edges: List[Tuple[Int, Int]] = [(0, 1)]
    var bell = graph_gens(2, bell_edges)
    var bc: List[Int] = [0, 1]
    var bs = colouring(2, bc)
    bs.append(List[Int](length=2, fill=PY))
    _ = run_gap(log, "Bell XZ/ZX/YY", bell, bs, uniform(3), 2.0 / 3.0, True)

    # Ring C_6: 2-colouring (gap 1/2), and uniform over all 3^6 settings (bounded by 2/3 only).
    var ring_edges = List[Tuple[Int, Int]]()
    for i in range(6):
        ring_edges.append((i, (i + 1) % 6))
    var ring = graph_gens(6, ring_edges)
    var rc = List[Int]()
    for q in range(6):
        rc.append(q % 2)
    _ = run_gap(log, "ring C6 2-colouring", ring, colouring(6, rc), uniform(2), 0.5, True)
    var all_s = List[List[Int]]()
    var t = 1
    for _ in range(6):
        t *= 3
    for m in range(t):
        var st = List[Int]()
        var r = m
        for _ in range(6):
            st.append(1 + r % 3)
            r //= 3
        all_s.append(st^)
    var gu = run_gap(log, "ring C6 uniform over 3^6 settings", ring, all_s, uniform(t), 0.0, False)
    _ = log.check("ring C6 uniform gap <= 2/3 (Theorem 1)", gu <= 2.0 / 3.0 + 1e-12, String(gu))

    # Cube: vertices are 3-bit labels, edges join labels at Hamming distance 1.
    var cube_edges = List[Tuple[Int, Int]]()
    for a in range(8):
        for b in range(a + 1, 8):
            if pop_count(a ^ b) == 1:
                cube_edges.append((a, b))
    var cube = graph_gens(8, cube_edges)
    var cc = List[Int]()
    for q in range(8):
        cc.append(Int(pop_count(q) & 1))
    # Prop. 4: biadjacency B (even-parity rows, odd-parity columns) with B B^T = I mod 2.
    var even = List[Int]()
    var odd = List[Int]()
    for q in range(8):
        if cc[q] == 0: even.append(q)
        else: odd.append(q)
    var self_dual = len(even) == len(odd)
    for i in range(len(even)):
        for j in range(len(even)):
            var dot = 0
            for k in range(len(odd)):
                var a1 = 1 if pop_count(even[i] ^ odd[k]) == 1 else 0
                var a2 = 1 if pop_count(even[j] ^ odd[k]) == 1 else 0
                dot += a1 * a2
            if dot % 2 != (1 if i == j else 0):
                self_dual = False
    _ = log.check("cube biadjacency B B^T = I mod 2 (Prop. 4, Eq. C1)", self_dual)
    var cube2 = colouring(8, cc)
    var cube2_gap = run_gap(log, "cube 2-colouring", cube, cube2, uniform(2), 0.5, True)
    var cube3 = cube2.copy()
    cube3.append(List[Int](length=8, fill=PY))
    var cube3_gap = run_gap(log, "cube checkerboards + all-Y", cube, cube3, uniform(3), 2.0 / 3.0, True)

    # Sampling with QUMO's sampler on rotated states.
    var shots = 4000
    var g4 = ghz(4)
    run_sampling(log, "GHZ_4 all-X/all-Z", g4, ghz_gens(4), ghz_two(4), uniform(2), g4two_gap, shots)
    run_sampling(log, "GHZ_4 App. D strategy", g4, ghz_gens(4), g4opt_settings, g4opt_probs, g4opt_gap, shots)
    var cprep = Circuit(8, 0, "cube")
    for q in range(8):
        cprep.h(q)
    for e in cube_edges:
        cprep.cz(e[0], e[1])
    run_sampling(log, "cube 2-colouring", cprep, cube, cube2, uniform(2), cube2_gap, shots)
    run_sampling(log, "cube checkerboards + all-Y", cprep, cube, cube3, uniform(3), cube3_gap, shots)

    log.finish()
