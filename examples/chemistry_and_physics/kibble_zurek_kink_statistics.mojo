"""Kibble-Zurek kink statistics of a 24-qubit Ising ramp: full counting statistics against free fermions.

Reproduces: Grabarits, Carr, del Campo - Universal dynamics of quantum phase transitions with fractional long-range interactions (short-range limit: cumulant ratios 0.586 and 0.134, Kibble-Zurek exponent 1/2)
Source: https://arxiv.org/abs/2611.05273 (Grabarits, Carr, del Campo, "Universal dynamics of quantum
phase transitions with fractional long-range interactions", Nov 2026; Sec. IV.2, Eq. 35, with
S2(w) = 1 - 2^-w, S3(w) = 1 - 3 2^-w + 2 3^-w and q* = 1 for q > 1; Kibble-Zurek exponent
nu/(1 + z nu) = 1/2 for z = nu = 1, Sec. III)
Framework: QUMO - https://github.com/ANFAIA/QUMO

Ramp an Ising chain from the paramagnet into the ferromagnet in a finite time tau_Q and it cannot
follow its ground state through the critical point: it freezes out domains, separated by kinks.
Kibble and Zurek predict the mean kink density falls as tau_Q^-1/2; del Campo and co-workers showed
that the whole distribution of the kink number is universal too, and the 2026 paper gives the
cumulant ratios for the fractional long-range chain, whose short-range limit (q > 1) is checked here.

The chain is H(t) = -g(t) sum Z_i - (1 - g(t)) sum X_i X_{i+1}, g(t) = 1 - t/tau_Q, ring of L = 24
spins (the paper: Eq. 1 with q = 2, open chain of L = 150 by TDVP). The example runs it in the
Hadamard frame (-g sum X - (1 - g) sum Z_i Z_{i+1}, start |+>^L) so that kinks are domain walls of
the computational-basis bitstring, and the full kink distribution P(n) is read off the 2^24
probabilities. The ramp is a first-order Trotter product with step dt (midpoint g).

Independent reference, written in this file: Jordan-Wigner maps the ring (even parity sector) to
L/2 decoupled two-level systems at k = pi (2m - 1)/L. Every Trotter factor is quadratic, so the same
Trotterised ramp is a product of 2x2 matrices per k, exact with no approximation; each excited pair
adds 2 kinks with probability p_k, so P(n) is a Poisson-binomial law and
kappa1 = 2 sum p_k, kappa2 = 4 sum p_k (1 - p_k), kappa3 = 8 sum p_k (1 - p_k)(1 - 2 p_k).
The 2^24-amplitude state vector and this 12-mode computation share no code.

Checks:
- state vector and free fermions agree on P(n) for every n (total variation < 1e-9) and on the first
  three cumulants (1e-8): the 24-qubit run is exact for the Trotterised circuit (not continuous time);
- the kink number is always even on a ring (probability on odd n < 1e-12);
- free fermions at L = 2000 and slow ramps: kappa2/kappa1 and kappa3/kappa1 match the paper's
  0.586 and 0.134 (Eq. 35) to 0.002, and the slope of log kappa1 against log tau_Q is -1/2 to 0.005 (Sec. III);
- the paper's free-fermion bounds kappa2 < 2 kappa1 and |kappa3| <= 2 kappa2 (Sec. IV.2 and Appendix F) hold at L = 24.
  For the pair law used here they reduce to identities, so they only guard the cumulant code.

Not reproduced: the fractional long-range couplings (q < 2), TDVP at L = 150, open boundaries. The
L = 24 ramp (tau_Q = 4, dt = 0.1) is far from the slow-ramp scaling regime, and the first-order
Trotter step dt = 0.1 also shifts its cumulant ratios (at L = 24, tau_Q = 4: kappa2/kappa1 is
0.5716 at dt = 0.1 vs 0.5747 at dt = 0.001, and kappa3/kappa1 is 0.1134 vs 0.1204, ~6% low due to
Trotter error); the same ramp gives the same ratios at L = 2000, so the gap to (0.586, 0.134) is
ramp speed and Trotter step, not finite size. The universal values are checked on the free-fermion
side at tau_Q = 128, dt = 0.02.
Cost (Apple silicon, 64 GB, CPU only; varies between runs): the 24-qubit ramp takes about 8 to 11 s,
the whole run about 10 to 13 s with compilation; peak memory 0.6 to 0.8 GB resident (/usr/bin/time -l:
2^24 amplitudes x 16 bytes = 0.27 GB, plus the probability vector and the toolchain).

Run: .venv/bin/mojo run -I . examples/chemistry_and_physics/kibble_zurek_kink_statistics.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 120, "requires": [], "args": []}
"""

from std.math import cos, sin, sqrt, log, pi
from std.time import perf_counter_ns

from qumo.ir.gates import M2
from qumo.sim.statevector import StateVector
from qumo.testing.checks import CheckLog

comptime L = 24
comptime TAU_Q: Float64 = 4.0
comptime DT: Float64 = 0.1


def g_at(step: Int, dt: Float64, tau: Float64) -> Float64:
    return 1.0 - (Float64(step) + 0.5) * dt / tau


def popcount(x: Int) -> Int:
    var c = 0
    var y = x
    while y != 0:
        y &= y - 1
        c += 1
    return c


def ring_kinks(b: Int, n: Int) -> Int:
    """Domain walls of bitstring b on a ring of n sites."""
    var rot = ((b >> 1) | ((b & 1) << (n - 1)))
    return popcount(b ^ rot)


def state_vector_distribution(n: Int, tau: Float64, dt: Float64) raises -> List[Float64]:
    """Trotterised ramp on 2^n amplitudes; returns P(number of kinks)."""
    var sv = StateVector(n)
    var h = 1.0 / sqrt(2.0)
    var had = M2(SIMD[DType.float64, 4](h, h, h, -h), SIMD[DType.float64, 4](0))
    for q in range(n):
        sv.apply_1q(had, q)
    var steps = Int(tau / dt + 0.5)
    for s in range(steps):
        var g = g_at(s, dt, tau)
        var j = 1.0 - g
        # exp(+i dt g X) = Rx(-2 dt g)
        var c = cos(dt * g)
        var si = sin(dt * g)
        var rx = M2(SIMD[DType.float64, 4](c, 0, 0, c), SIMD[DType.float64, 4](0, si, si, 0))
        for q in range(n):
            sv.apply_1q(rx, q)
        # exp(+i dt J Z Z) = Rzz(-2 dt J)
        for q in range(n):
            sv.apply_rzz(-2.0 * dt * j, q, (q + 1) % n)
    var probs = sv.probabilities()
    var dist = List[Float64](length=n + 1, fill=0.0)
    for b in range(len(probs)):
        dist[ring_kinks(b, n)] += probs[b]
    return dist^


def excitation_probs(n: Int, tau: Float64, dt: Float64) -> List[Float64]:
    """Free-fermion reference: p_k for the L/2 pairs, same Trotter factors, basis (vacuum, pair).

    Per k: Z part 2 g tz, XX part 2 J (-cos k tz + sin k tx), tz = diag(-1, 1)."""
    var steps = Int(tau / dt + 0.5)
    var out = List[Float64](capacity=n // 2)
    for m in range(1, n // 2 + 1):
        var k = pi * Float64(2 * m - 1) / Float64(n)
        var ck = cos(k)
        var sk = sin(k)
        var ar = 1.0  # vacuum amplitude
        var ai = 0.0
        var br = 0.0  # pair amplitude
        var bi = 0.0
        for s in range(steps):
            var g = g_at(s, dt, tau)
            var j = 1.0 - g
            # exp(-i dt 2 g tz): vacuum gets e^{+i 2 g dt}, pair e^{-i 2 g dt}
            var ph = 2.0 * g * dt
            var c0 = cos(ph)
            var s0 = sin(ph)
            var nar = ar * c0 - ai * s0
            var nai = ar * s0 + ai * c0
            var nbr = br * c0 + bi * s0
            var nbi = bi * c0 - br * s0
            # exp(-i th (nz tz + nx tx)) with th = 2 J dt, (nz, nx) = (-cos k, sin k)
            var th = 2.0 * j * dt
            var ct = cos(th)
            var st = sin(th)
            var nz = -ck
            var nx = sk
            # U = ct I - i st (nz tz + nx tx); tz = diag(-1, 1)
            # row 0: (ct + i st nz) a - i st nx b ; row 1: -i st nx a + (ct - i st nz) b
            ar = ct * nar - st * nz * nai + st * nx * nbi
            ai = ct * nai + st * nz * nar - st * nx * nbr
            br = ct * nbr + st * nz * nbi + st * nx * nai
            bi = ct * nbi - st * nz * nbr - st * nx * nar
        # excited population of h = -cos k tz + sin k tx: (1 + <h>) / 2
        var tz = br * br + bi * bi - (ar * ar + ai * ai)
        var tx = 2.0 * (ar * br + ai * bi)
        out.append(0.5 * (1.0 + (-ck * tz + sk * tx)))
    return out^


def cumulants_from_p(p: List[Float64]) -> Tuple[Float64, Float64, Float64]:
    var k1 = 0.0
    var k2 = 0.0
    var k3 = 0.0
    for x in p:
        k1 += 2.0 * x
        k2 += 4.0 * x * (1.0 - x)
        k3 += 8.0 * x * (1.0 - x) * (1.0 - 2.0 * x)
    return (k1, k2, k3)


def cumulants_from_dist(d: List[Float64]) -> Tuple[Float64, Float64, Float64]:
    var m = 0.0
    for i in range(len(d)):
        m += Float64(i) * d[i]
    var c2 = 0.0
    var c3 = 0.0
    for i in range(len(d)):
        var x = Float64(i) - m
        c2 += x * x * d[i]
        c3 += x * x * x * d[i]
    return (m, c2, c3)


def poisson_binomial_pairs(p: List[Float64], n: Int) -> List[Float64]:
    """P(kinks = n), each pair contributing 2 kinks with probability p_k."""
    var d = List[Float64](length=n + 1, fill=0.0)
    d[0] = 1.0
    var top = 0
    for x in p:
        var nd = List[Float64](length=n + 1, fill=0.0)
        for i in range(top + 1):
            nd[i] += d[i] * (1.0 - x)
            if i + 2 <= n:
                nd[i + 2] += d[i] * x
        top += 2
        d = nd^
    return d^


def main() raises:
    var log_ = CheckLog("kibble_zurek_kink_statistics")
    print("Ising ramp on a ring of", L, "qubits, tau_Q =", TAU_Q, ", dt =", DT,
          "(" + String(Int(TAU_Q / DT + 0.5)) + " Trotter steps)")

    var t0 = perf_counter_ns()
    var sv_dist = state_vector_distribution(L, TAU_Q, DT)
    var secs = Float64(perf_counter_ns() - t0) * 1e-9
    print("state vector (2^" + String(L) + " amplitudes):", secs, "s")

    var p = excitation_probs(L, TAU_Q, DT)
    var ff_dist = poisson_binomial_pairs(p, L)
    print(" n   P_statevector     P_free_fermion")
    var tv = 0.0
    var odd = 0.0
    for i in range(L + 1):
        tv += 0.5 * abs(sv_dist[i] - ff_dist[i])
        if i % 2 == 1:
            odd += sv_dist[i]
        elif sv_dist[i] > 1e-6:
            print(" " + String(i), "  ", sv_dist[i], "  ", ff_dist[i])
    _ = log_.within("total variation, state vector vs free fermions", tv, 0.0, 1e-9)
    _ = log_.within("probability of an odd kink number on the ring", odd, 0.0, 1e-12)

    var sc = cumulants_from_dist(sv_dist)
    var fc = cumulants_from_p(p)
    print("cumulants (state vector):", sc[0], sc[1], sc[2])
    print("cumulants (free fermions):", fc[0], fc[1], fc[2])
    _ = log_.close("kappa1 at L = 24", sc[0], fc[0], 1e-8)
    _ = log_.close("kappa2 at L = 24", sc[1], fc[1], 1e-8)
    _ = log_.close("kappa3 at L = 24", sc[2], fc[2], 1e-8)
    print("fast-ramp ratios at L = 24: kappa2/kappa1 =", sc[1] / sc[0], " kappa3/kappa1 =", sc[2] / sc[0])
    _ = log_.check("free-fermion bound kappa2 < 2 kappa1 (paper, Appendix F)", sc[1] < 2.0 * sc[0])
    _ = log_.check("free-fermion bound |kappa3| <= 2 kappa2 (paper, Appendix F)", abs(sc[2]) <= 2.0 * sc[1])

    # Thermodynamic side, free fermions only: universal ratios and the Kibble-Zurek exponent.
    var big = 2000
    var r2_paper = 2.0 * (1.0 - 2.0 ** -0.5)
    var r3_paper = 4.0 * (1.0 - 3.0 * 2.0 ** -0.5 + 2.0 * 3.0 ** -0.5)
    var taus: List[Float64] = [32.0, 128.0]
    var k1s = List[Float64]()
    for tau in taus:
        var pb = excitation_probs(big, tau, 0.02)
        var c = cumulants_from_p(pb)
        k1s.append(c[0])
        print("L =", big, " tau_Q =", tau, ": kappa1 =", c[0], " kappa2/kappa1 =", c[1] / c[0],
              " kappa3/kappa1 =", c[2] / c[0])
        if tau == 128.0:
            _ = log_.close("kappa2/kappa1 -> 2 S2(1/2) (paper Eq. 35)", c[1] / c[0], r2_paper, 0.002)
            _ = log_.close("kappa3/kappa1 -> 4 S3(1/2) (paper Eq. 35)", c[2] / c[0], r3_paper, 0.002)
    var slope = (log(k1s[1]) - log(k1s[0])) / (log(taus[1]) - log(taus[0]))
    print("Kibble-Zurek slope d log kappa1 / d log tau_Q =", slope)
    _ = log_.close("Kibble-Zurek exponent -1/2 (paper Sec. III)", slope, -0.5, 0.005)
    log_.finish()
