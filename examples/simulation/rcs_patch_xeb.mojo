"""Random-circuit sampling on a square grid: patch XEB, anticoncentration and the Eq. (3) cost model.

Reproduces: Sedrakyan et al. - Quantum computational advantage in random-circuit sampling on IBM superconducting quantum computers (Sec. II circuits, Eqs. 1-3, Table 1)
Source: https://arxiv.org/abs/2609.28657
Framework: QUMO - https://github.com/ANFAIA/QUMO

Circuit model (paper, Sec. II). One cycle applies a Haar-random SU(2) to every qubit, written as
RZ(phi) RX(theta) RZ(lambda) with phi, lambda ~ U[0, 2pi) and cos(theta) ~ U[-1, 1], then CZ on one
matching of the square-grid coupling graph; the matchings A (horizontal, even column), B
(horizontal, odd column), C (vertical, even row), D (vertical, odd row) repeat in the fixed order
ABCD. Here the grid is 5 x 4 = 20 qubits (state vector) instead of the paper's 78-qubit 9 x 9
subgrid of a 120-qubit device.

Patch XEB (Eqs. 1-2). The qubits are split into K patches and the CZs that cross a patch boundary
are removed; each patch r is simulated exactly and scored with
    F_r = [ (2^n_r / S) sum_s p_r(x_r^(s)) - 1 ] / [ 2^n_r sum_x p_r(x)^2 - 1 ],
and the circuit estimate is F = prod_r F_r. The denominator is the noiseless value of the numerator,
so the estimator is unbiased for a depolarised patch even before the patch anticoncentrates.

What is reproduced: the circuit family; the estimator recovering a fidelity known by construction
(samples drawn from F_r p_r + (1 - F_r) / 2^n_r per patch, for K = 2 and K = 4); anticoncentration
of the 20-qubit output (collision ratio near Porter-Thomas at depth 20, far from it at depth 1-2);
mirror circuits returning the input; and Eq. (3) with the paper's fit F_XEB(d) = 0.566 * 10^(-0.0875 d)
(the Fig. 2 exponential fit, 0.818 per cycle; it reproduces the F_XEB values Sec. III quotes at 32, 36
and 40 cycles) reproducing the t_samp column of Table 1.
What is not reproduced: the 78-qubit hardware run and its measured fidelities (no hardware is used,
noise here is synthetic global depolarisation per patch); the tensor-network contraction costs
C_amp (log10 values are copied from Table 1, not computed); the quantum-advantage claim itself.

Checks:
- Haar single-qubit gate: over 20000 draws E|U00|^2 = 1/2 and E|U00|^4 = 1/3 (Haar moments of SU(2),
  closed form), and every gate is unitary;
- cutting the boundary CZs factorises the 20-qubit output: p(x) = p_1(x_1) p_2(x_2) between the full
  20-qubit cut circuit and the two 10-qubit patch circuits simulated separately (max error < 1e-12);
- mirror: U then U^dagger on |0...0> returns P(0...0) = 1 within 1e-10 at depth 20 (both halves use the
  same gates, so this checks inverse ordering and unitarity, not the gates themselves);
- anticoncentration, 2^n sum p^2 at n = 20: within 3% of Porter-Thomas 2 * 2^n / (2^n + 1) at
  depth 20; above 10 at depth 1 (a product of one-qubit states), so the check can fail;
- patch XEB, K = 2 (depth 12): each F_r within 0.015 of the set value and the product within 0.015;
  K = 4 (depth 12) likewise; shallow (K = 2, depth 3): Eq. 1 still within 0.015 while the plain linear
  XEB (denominator 1) is off by more than 0.05 (the bias the normalisation removes, Sec. II);
- 2q-gate column of Table 1 equals 33.25 * cycles for every row (arithmetic on the paper's 33/33/33/34
  matching sizes; the 78-qubit grid itself is not built here);
- Eq. (3), W = 8 kappa N_s F C_amp, t = W / (eta P), kappa = 10, N_s = 1e6, eta = 0.20,
  P = 2.056e18 FLOPS, with F from the fit and log10 C_amp from Table 1: every t_samp row (8 to 40
  cycles) within 6% of the printed value. Every row agrees within 1% except 24 cycles: 1.36 yr
  against the printed 1.3 yr (4.4%).

Run: .venv/bin/mojo run -I . examples/simulation/rcs_patch_xeb.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 300, "requires": [], "args": []}
"""

from std.math import pi, cos, sin, sqrt, acos
from qumo.core.rng import Rng
from qumo.ir.gates import M2
from qumo.sim.statevector import StateVector
from qumo.testing.checks import CheckLog

comptime GW = 5  # grid columns
comptime GH = 4  # grid rows
comptime NQ = GW * GH


# ---------------------------------------------------------------- circuit
def haar_m2(phi: Float64, theta: Float64, lam: Float64) -> M2:
    """RZ(phi) RX(theta) RZ(lam) as a row-major 2x2 matrix, RZ(a) = diag(e^{-ia/2}, e^{ia/2})."""
    var c = cos(theta / 2)
    var s = sin(theta / 2)
    # RX = [[c, -i s], [-i s, c]]; M[j][k] = e^{i sj phi/2} RX[j][k] e^{i sk lam/2}, s0 = -1, s1 = +1
    var re = SIMD[DType.float64, 4](0)
    var im = SIMD[DType.float64, 4](0)
    for j in range(2):
        for k in range(2):
            var ang = (Float64(2 * j - 1) * phi + Float64(2 * k - 1) * lam) / 2
            var xr = c if j == k else 0.0
            var xi = 0.0 if j == k else -s
            re[2 * j + k] = xr * cos(ang) - xi * sin(ang)
            im[2 * j + k] = xr * sin(ang) + xi * cos(ang)
    return M2(re, im)


def draw_angles(mut rng: Rng, depth: Int) -> List[Float64]:
    var a = List[Float64](capacity=depth * NQ * 3)
    for _ in range(depth * NQ):
        a.append(2.0 * pi * rng.uniform())
        a.append(acos(2.0 * rng.uniform() - 1.0))
        a.append(2.0 * pi * rng.uniform())
    return a^


def layer_edges(layer: Int) -> List[Tuple[Int, Int]]:
    """Matching A, B, C, D (layer 0..3) of the GW x GH grid, qubit = row * GW + col."""
    var e = List[Tuple[Int, Int]]()
    if layer < 2:
        for r in range(GH):
            for c in range(layer, GW - 1, 2):
                e.append((r * GW + c, r * GW + c + 1))
    else:
        for r in range(layer - 2, GH - 1, 2):
            for c in range(GW):
                e.append((r * GW + c, (r + 1) * GW + c))
    return e^


def run_circuit(mut sv: StateVector, ang: List[Float64], depth: Int, qmap: List[Int],
                label: List[Int], inverse: Bool = False):
    """Apply the circuit restricted to qubits with qmap[g] >= 0; CZs across labels are cut."""
    var order = List[Int]()
    for t in range(depth):
        order.append(depth - 1 - t if inverse else t)
    for t in order:
        if inverse:
            for (a, b) in layer_edges(t % 4):
                if qmap[a] >= 0 and qmap[b] >= 0 and label[a] == label[b]:
                    sv.apply_cphase(-1.0, 0.0, qmap[a], qmap[b])
        for q in range(NQ):
            if qmap[q] < 0:
                continue
            var k = (t * NQ + q) * 3
            var m = haar_m2(ang[k], ang[k + 1], ang[k + 2])
            sv.apply_1q(m.dagger() if inverse else m, qmap[q])
        if not inverse:
            for (a, b) in layer_edges(t % 4):
                if qmap[a] >= 0 and qmap[b] >= 0 and label[a] == label[b]:
                    sv.apply_cphase(-1.0, 0.0, qmap[a], qmap[b])


def patch_map(label: List[Int], r: Int) -> List[Int]:
    var m = List[Int](length=NQ, fill=-1)
    var k = 0
    for q in range(NQ):
        if label[q] == r:
            m[q] = k
            k += 1
    return m^


def collision(p: List[Float64]) -> Float64:
    var s = 0.0
    for x in p:
        s += x * x
    return Float64(len(p)) * s


# ---------------------------------------------------------------- sampling (written here, not QUMO's sampler)
def cdf_of(p: List[Float64]) -> List[Float64]:
    var c = List[Float64](capacity=len(p))
    var acc = 0.0
    for x in p:
        acc += x
        c.append(acc)
    return c^


def draw(cdf: List[Float64], u: Float64) -> Int:
    var lo = 0
    var hi = len(cdf) - 1
    var target = u * cdf[len(cdf) - 1]
    while lo < hi:
        var mid = (lo + hi) // 2
        if cdf[mid] > target:
            hi = mid
        else:
            lo = mid + 1
    return lo


struct PatchResult(Copyable):
    var f_eq1: List[Float64]
    var f_lin: List[Float64]

    def __init__(out self):
        self.f_eq1 = List[Float64]()
        self.f_lin = List[Float64]()


def patch_xeb(ang: List[Float64], depth: Int, label: List[Int], k: Int, fid: List[Float64],
              shots: Int, mut rng: Rng) -> PatchResult:
    """Simulate each patch, draw full bitstrings from the per-patch depolarised mixture,
    then score every patch on its substring with Eq. (1) and with plain linear XEB."""
    var probs = List[List[Float64]]()
    var cdfs = List[List[Float64]]()
    var maps = List[List[Int]]()
    for r in range(k):
        var m = patch_map(label, r)
        var nr = 0
        for q in range(NQ):
            if m[q] >= 0:
                nr += 1
        var sv = StateVector(nr)
        run_circuit(sv, ang, depth, m, label)
        var p = sv.probabilities()
        cdfs.append(cdf_of(p))
        probs.append(p^)
        maps.append(m^)
    # full bitstrings: bit q of x is bit maps[label[q]][q] of patch r's sample
    var sums = List[Float64](length=k, fill=0.0)
    for _ in range(shots):
        var x = 0
        for r in range(k):
            var dim = len(probs[r])
            var y = draw(cdfs[r], rng.uniform()) if rng.uniform() < fid[r] else rng.below(dim)
            for q in range(NQ):
                if maps[r][q] >= 0 and ((y >> maps[r][q]) & 1) == 1:
                    x |= 1 << q
        for r in range(k):  # extract the substring x_r and score it
            var y = 0
            for q in range(NQ):
                if maps[r][q] >= 0 and ((x >> q) & 1) == 1:
                    y |= 1 << maps[r][q]
            sums[r] += probs[r][y]
    var out = PatchResult()
    for r in range(k):
        var dim = Float64(len(probs[r]))
        var num = dim * sums[r] / Float64(shots) - 1.0
        out.f_eq1.append(num / (collision(probs[r]) - 1.0))
        out.f_lin.append(num)
    return out^


def product(xs: List[Float64]) -> Float64:
    var p = 1.0
    for x in xs:
        p *= x
    return p


def main() raises:
    var log = CheckLog("rcs_patch_xeb")
    var rng = Rng(20260928657)
    var all_on = List[Int](length=NQ, fill=0)
    var ident = List[Int]()
    for q in range(NQ):
        ident.append(q)

    # 1. Haar moments of the single-qubit gate
    var m2 = 0.0
    var m4 = 0.0
    var unit_err = 0.0
    var ndraw = 20000
    for _ in range(ndraw):
        var a = draw_angles(rng, 1)
        var u = haar_m2(a[0], a[1], a[2])
        var p00 = u.re[0] * u.re[0] + u.im[0] * u.im[0]
        m2 += p00
        m4 += p00 * p00
        var uu = u.dagger() @ u
        unit_err = max(unit_err, abs(uu.re[0] - 1) + abs(uu.re[3] - 1) + abs(uu.re[1]) + abs(uu.im[1]))
    m2 /= Float64(ndraw)
    m4 /= Float64(ndraw)
    print("Haar SU(2): E|U00|^2 =", m2, " E|U00|^4 =", m4)
    _ = log.close("Haar E|U00|^2 = 1/2", m2, 0.5, 0.01)
    _ = log.close("Haar E|U00|^4 = 1/3", m4, 1.0 / 3.0, 0.01)
    _ = log.within("every one-qubit gate unitary", unit_err, 0.0, 1e-12)

    # 2. cutting the boundary CZs factorises the output (K = 2, rows 0-1 and rows 2-3)
    var label2 = List[Int]()
    for q in range(NQ):
        label2.append(0 if q < NQ // 2 else 1)  # rows 0-1 | rows 2-3
    var ang12 = draw_angles(rng, 12)
    var full_cut = StateVector(NQ)
    run_circuit(full_cut, ang12, 12, ident, label2)
    var pf = full_cut.probabilities()
    var pp = List[List[Float64]]()
    for r in range(2):
        var sv = StateVector(NQ // 2)
        run_circuit(sv, ang12, 12, patch_map(label2, r), label2)
        pp.append(sv.probabilities())
    var fact_err = 0.0
    var half = 1 << (NQ // 2)
    for x in range(len(pf)):
        fact_err = max(fact_err, abs(pf[x] - pp[0][x % half] * pp[1][x // half]))
    _ = log.within("cut circuit factorises, max |p - p1 p2|", fact_err, 0.0, 1e-12)

    # 3. mirror U U^dagger at depth 20
    var ang20 = draw_angles(rng, 20)
    var sv = StateVector(NQ)
    run_circuit(sv, ang20, 20, ident, all_on)
    var pc20 = collision(sv.probabilities())
    run_circuit(sv, ang20, 20, ident, all_on, inverse=True)
    var p0 = sv.re[0] * sv.re[0] + sv.im[0] * sv.im[0]
    _ = log.close("mirror depth 20: P(0...0) = 1", p0, 1.0, 1e-10)

    # 4. anticoncentration
    var dimf = Float64(1 << NQ)
    var pt = 2.0 * dimf / (dimf + 1.0)
    var shallow = List[Float64]()
    for d in [1, 2, 4, 8]:
        var s = StateVector(NQ)
        run_circuit(s, draw_angles(rng, d), d, ident, all_on)
        shallow.append(collision(s.probabilities()))
        print("depth", d, " 2^n sum p^2 =", shallow[len(shallow) - 1])
    print("depth 20  2^n sum p^2 =", pc20, " (Porter-Thomas", pt, ")")
    _ = log.close("depth 20 collision ratio near Porter-Thomas (3%)", pc20, pt, 0.03 * pt)
    _ = log.within("depth 1 collision ratio far from Porter-Thomas", shallow[0], 10.0, 1e30)
    _ = log.within("depth 2 collision ratio above Porter-Thomas", shallow[1], 1.2 * pt, 1e30)

    # 5. patch XEB with fidelity known by construction
    var shots = 200000
    var fid2: List[Float64] = [0.6, 0.4]
    var res2 = patch_xeb(ang12, 12, label2, 2, fid2, shots, rng)
    for r in range(2):
        print("K=2 depth 12 patch", r, " F_r =", res2.f_eq1[r], " set", fid2[r])
        _ = log.close("K=2 patch " + String(r) + " Eq.1", res2.f_eq1[r], fid2[r], 0.015)
    _ = log.close("K=2 Eq.2 product", product(res2.f_eq1), product(fid2), 0.015)

    var label4 = List[Int]()
    for q in range(NQ):
        label4.append(q // GW)  # one row of 5 per patch
    var fid4: List[Float64] = [0.8, 0.7, 0.6, 0.5]
    var res4 = patch_xeb(ang12, 12, label4, 4, fid4, shots, rng)
    for r in range(4):
        print("K=4 depth 12 patch", r, " F_r =", res4.f_eq1[r], " set", fid4[r])
        _ = log.close("K=4 patch " + String(r) + " Eq.1", res4.f_eq1[r], fid4[r], 0.015)
    _ = log.close("K=4 Eq.2 product", product(res4.f_eq1), product(fid4), 0.015)

    var ang3 = draw_angles(rng, 3)
    var res3 = patch_xeb(ang3, 3, label2, 2, fid2, shots, rng)
    var worst_lin = 0.0
    for r in range(2):
        print("K=2 depth 3 patch", r, " Eq.1 =", res3.f_eq1[r], " linear XEB =", res3.f_lin[r], " set", fid2[r])
        _ = log.close("shallow K=2 patch " + String(r) + " Eq.1", res3.f_eq1[r], fid2[r], 0.015)
        worst_lin = max(worst_lin, abs(res3.f_lin[r] - fid2[r]))
    _ = log.within("shallow: plain linear XEB biased by > 0.05", worst_lin, 0.05, 1e30)

    # 6. Table 1 arithmetic
    var cycles: List[Int] = [8, 12, 16, 20, 24, 28, 32, 36, 40]
    var gates2q: List[Int] = [266, 399, 532, 665, 798, 931, 1064, 1197, 1330]
    var log_camp: List[Float64] = [5.59, 9.26, 12.70, 16.52, 19.69, 23.14, 25.70, 27.23, 27.39]
    var yr = 365.25 * 86400.0
    var t_tab: List[Float64] = [8.5e-6, 18e-3, 22.0, 18.0 * 3600.0, 1.3 * yr, 1.7e3 * yr,
                                2.8e5 * yr, 4.2e6 * yr, 2.7e6 * yr]
    var gates_ok = True
    var worst_rel = 0.0
    for i in range(len(cycles)):
        var d = Float64(cycles[i])
        if Int(33.25 * d + 0.5) != gates2q[i]:
            gates_ok = False
        var f = 0.566 * 10.0 ** (-0.0875 * d)
        var w = 8.0 * 10.0 * 1e6 * f * 10.0 ** log_camp[i]
        var t = w / (0.20 * 2.056e18)
        var rel = abs(t / t_tab[i] - 1.0)
        worst_rel = max(worst_rel, rel)
        print("cycles", cycles[i], " F =", f, " t =", t, "s  Table 1:", t_tab[i], "s  rel", rel)
    _ = log.check("Table 1 2q gates = 33.25 * cycles", gates_ok)
    _ = log.within("Eq.3 t_samp vs Table 1, worst relative error", worst_rel, 0.0, 0.06)
    log.finish()
