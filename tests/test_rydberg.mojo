"""The analog Rydberg program model (qumo.ir.analog) and its simulator (qumo.sim.rydberg).

The simulator is checked against references that share no code with it:

* closed forms: resonant and detuned Rabi oscillation of one atom, the sqrt(2) collective
  frequency of two blockaded atoms, independent atoms far apart;
* a dense propagator written here from the Hamiltonian of the module docstring,

      H = sum_i Omega/2 (cos(phi) X_i - sin(phi) Y_i) - delta sum_i n_i + sum_{i<j} C6/r_ij^6 n_i n_j,

  integrated as a product of Taylor-series exponentials of the full matrix (no splitting),
  for phases, detunings, interactions and time-dependent waveforms together.
"""

from std.math import cos, pi, sin, sqrt
from std.testing import assert_almost_equal, assert_equal, assert_raises, assert_true

from qumo.ir.analog import (
    AnalogProgram, AnalogPulse, Waveform, adiabatic_sweep, blockade_radius, c6_for_level,
)
from qumo.sim.rydberg import MAX_ATOMS, bitstring_of, sample_analog, simulate_analog

comptime C6 = 865723.02  # rad um^6 / us
comptime TWO_PI = 2.0 * pi


# ---------------------------------------------------------------------------
# Reference: dense propagation of the documented Hamiltonian
# ---------------------------------------------------------------------------
def _hamiltonian(prog: AnalogProgram, c6: Float64, omega: Float64, delta: Float64, phi: Float64) -> Tuple[List[Float64], List[Float64]]:
    """(real, imaginary) parts of H, row-major, basis bit i = atom i in |r>."""
    var n = prog.num_atoms()
    var dim = 1 << n
    var hr = List[Float64](length=dim * dim, fill=0.0)
    var hi = List[Float64](length=dim * dim, fill=0.0)
    for b in range(dim):
        var e = 0.0
        for i in range(n):
            if (b >> i) & 1 == 1:
                e -= delta
                for j in range(i + 1, n):
                    if (b >> j) & 1 == 1:
                        var dx = prog.xs[i] - prog.xs[j]
                        var dy = prog.ys[i] - prog.ys[j]
                        e += c6 / (dx * dx + dy * dy) ** 3
        hr[b * dim + b] = e
        for i in range(n):
            # cos(phi) X - sin(phi) Y = [[0, e^{i phi}], [e^{-i phi}, 0]] in (|g>, |r>)
            if (b >> i) & 1 == 1:  # column |r>, row |g>
                var g = b ^ (1 << i)
                hr[g * dim + b] += omega / 2.0 * cos(phi)
                hi[g * dim + b] += omega / 2.0 * sin(phi)
                hr[b * dim + g] += omega / 2.0 * cos(phi)
                hi[b * dim + g] -= omega / 2.0 * sin(phi)
    return (hr^, hi^)


def _apply_exp(hr: List[Float64], hi: List[Float64], dim: Int, dt: Float64, mut sr: List[Float64], mut si: List[Float64]):
    """state <- exp(-i H dt) state by the Taylor series (dt is small: 24 terms are exact to rounding)."""
    var tr = sr.copy()
    var ti = si.copy()
    for k in range(1, 25):
        var nr = List[Float64](length=dim, fill=0.0)
        var ni = List[Float64](length=dim, fill=0.0)
        for a in range(dim):
            var xr = 0.0
            var xi = 0.0
            for b in range(dim):
                var mr = hr[a * dim + b]
                var mi = hi[a * dim + b]
                xr += mr * tr[b] - mi * ti[b]
                xi += mr * ti[b] + mi * tr[b]
            # multiply by -i dt / k
            nr[a] = xi * dt / Float64(k)
            ni[a] = -xr * dt / Float64(k)
        tr = nr^
        ti = ni^
        for a in range(dim):
            sr[a] += tr[a]
            si[a] += ti[a]


def reference(prog: AnalogProgram, c6: Float64, slices_per_ns: Int = 20) -> List[Float64]:
    var dim = 1 << prog.num_atoms()
    var sr = List[Float64](length=dim, fill=0.0)
    var si = List[Float64](length=dim, fill=0.0)
    sr[0] = 1.0
    for p in prog.pulses:
        var steps = p.duration() * slices_per_ns
        var h = Float64(p.duration()) / Float64(steps)
        for k in range(steps):
            var t = (Float64(k) + 0.5) * h
            var m = _hamiltonian(prog, c6, p.amplitude.at(t), p.detuning.at(t), p.phase)
            _apply_exp(m[0], m[1], dim, h / 1000.0, sr, si)
    var out = List[Float64]()
    for a in range(dim):
        out.append(sr[a] * sr[a] + si[a] * si[a])
    return out^


def _max_diff(a: List[Float64], b: List[Float64]) -> Float64:
    var m = 0.0
    for i in range(len(a)):
        m = max(m, abs(a[i] - b[i]))
    return m


def _atoms(xs: List[Float64]) -> AnalogProgram:
    var prog = AnalogProgram("test")
    for x in xs:
        prog.add_atom(x, 0.0)
    return prog^


def _square(duration: Int, omega: Float64, delta: Float64, phase: Float64 = 0.0) -> AnalogPulse:
    return AnalogPulse(Waveform.constant(duration, omega), Waveform.constant(duration, delta), phase)


# ---------------------------------------------------------------------------
# Program model
# ---------------------------------------------------------------------------
def test_waveforms() raises:
    var c = Waveform.constant(100, 3.0)
    assert_equal(c.at(0.0), 3.0)
    assert_equal(c.at(100.0), 3.0)
    assert_equal(c.mean(), 3.0)
    var r = Waveform.ramp(200, -2.0, 6.0)
    assert_almost_equal(r.at(0.0), -2.0)
    assert_almost_equal(r.at(50.0), 0.0)
    assert_almost_equal(r.at(200.0), 6.0)
    assert_almost_equal(r.at(500.0), 6.0)  # clamped past the end
    assert_almost_equal(r.at(-5.0), -2.0)
    assert_almost_equal(r.mean(), 2.0)
    assert_almost_equal(r.max_abs(), 6.0)
    var i = Waveform.interpolated(300, [0.0, 4.0, 1.0, -3.0])
    assert_almost_equal(i.at(0.0), 0.0)
    assert_almost_equal(i.at(50.0), 2.0)  # halfway along the first of three segments
    assert_almost_equal(i.at(100.0), 4.0)
    assert_almost_equal(i.at(250.0), -1.0)
    assert_almost_equal(i.at(300.0), -3.0)
    assert_almost_equal(i.mean(), (2.0 + 2.5 - 1.0) / 3.0)
    assert_almost_equal(i.max_abs(), 4.0)
    assert_almost_equal(Waveform.interpolated(10, [7.0]).at(3.0), 7.0)


def test_program_model() raises:
    var prog = _atoms([0.0, 5.0, 10.0])
    assert_equal(prog.num_atoms(), 3)
    assert_equal(prog.duration(), 0)
    prog.add_pulse(_square(120, 1.0, 0.0))
    adiabatic_sweep(prog, TWO_PI, -3.0, 3.0, 100, 400, 50)
    assert_equal(len(prog.pulses), 4)
    assert_equal(prog.duration(), 120 + 100 + 400 + 50)
    # the sweep: Omega up at the first detuning, detuning swept, Omega down at the last
    assert_almost_equal(prog.pulses[1].amplitude.at(0.0), 0.0)
    assert_almost_equal(prog.pulses[1].detuning.at(50.0), -3.0)
    assert_almost_equal(prog.pulses[2].amplitude.at(200.0), TWO_PI)
    assert_almost_equal(prog.pulses[2].detuning.at(200.0), 0.0)
    assert_almost_equal(prog.pulses[3].amplitude.at(50.0), 0.0)
    assert_almost_equal(prog.pulses[3].detuning.at(0.0), 3.0)
    with assert_raises(contains="QM-E955"):
        prog.add_pulse(AnalogPulse(Waveform.constant(10, 1.0), Waveform.constant(11, 0.0)))
    assert_equal(len(prog.pulses), 4)


def test_interaction_constants() raises:
    assert_almost_equal(c6_for_level(60), C6)
    assert_true(c6_for_level(70) > c6_for_level(60))
    with assert_raises(contains="QM-E955"):
        _ = c6_for_level(61)
    # at the blockade radius the interaction equals the drive: C6 / r_b^6 = Omega
    var rb = blockade_radius(C6, TWO_PI)
    assert_almost_equal(C6 / rb**6, TWO_PI, rtol=1e-12)
    assert_true(rb > 7.0 and rb < 7.3, String(rb))


# ---------------------------------------------------------------------------
# One atom: closed forms
# ---------------------------------------------------------------------------
def test_resonant_rabi_oscillation() raises:
    # P(r) = sin^2(Omega t / 2); without detuning or neighbours a step is an exact rotation
    for t_ns in [125, 250, 500, 750, 1000]:
        var prog = _atoms([0.0])
        prog.add_pulse(_square(t_ns, TWO_PI, 0.0))
        var p = simulate_analog(prog, C6)
        var want = sin(TWO_PI * Float64(t_ns) / 1000.0 / 2.0) ** 2
        assert_almost_equal(p[1], want, atol=1e-12)
        assert_almost_equal(p[0] + p[1], 1.0, atol=1e-12)


def test_detuned_rabi_oscillation() raises:
    # P(r) = Omega^2 / W^2 sin^2(W t / 2), W = sqrt(Omega^2 + delta^2), either sign of delta
    var omega = TWO_PI
    for delta in [3.0, -3.0, 9.5]:
        var w = sqrt(omega * omega + delta * delta)
        for t_ns in [137, 400, 911]:
            var prog = _atoms([0.0])
            prog.add_pulse(_square(t_ns, omega, delta))
            var want = omega * omega / (w * w) * sin(w * Float64(t_ns) / 1000.0 / 2.0) ** 2
            assert_almost_equal(simulate_analog(prog, C6, 0.25)[1], want, atol=2e-6)


def test_the_splitting_is_second_order() raises:
    # halving the step divides the error by four (2nd-order Trotter, midpoint in time)
    var omega = TWO_PI
    var delta = 9.5
    var w = sqrt(omega * omega + delta * delta)
    var want = omega * omega / (w * w) * sin(w * 0.8 / 2.0) ** 2
    var prog = _atoms([0.0])
    prog.add_pulse(_square(800, omega, delta))
    var e8 = abs(simulate_analog(prog, C6, 8.0)[1] - want)
    var e4 = abs(simulate_analog(prog, C6, 4.0)[1] - want)
    var e2 = abs(simulate_analog(prog, C6, 2.0)[1] - want)
    assert_true(e8 > 1e-6, "the coarse step should show an error: " + String(e8))
    assert_true(e8 / e4 > 3.5 and e8 / e4 < 4.5, String(e8 / e4))
    assert_true(e4 / e2 > 3.5 and e4 / e2 < 4.5, String(e4 / e2))


def test_pulse_phase() raises:
    # two quarter turns: the same axis adds up to a half turn, opposite axes cancel,
    # perpendicular axes leave the atom on the equator
    for pair in [(0.0, 1.0), (pi, 0.0), (pi / 2.0, 0.5), (-pi / 2.0, 0.5)]:
        var prog = _atoms([0.0])
        prog.add_pulse(_square(250, TWO_PI, 0.0, 0.3))
        prog.add_pulse(_square(250, TWO_PI, 0.0, 0.3 + pair[0]))
        assert_almost_equal(simulate_analog(prog, C6)[1], pair[1], atol=1e-12)


def test_the_sign_of_the_phase_and_of_the_detuning() raises:
    # Ramsey: quarter turn, free precession under delta for a time tau, quarter turn about an
    # axis turned by phi. From the Hamiltonian above, P(r) = cos^2((delta tau + phi) / 2),
    # which tells phi from -phi and delta from -delta.
    var tau_ns = 100
    for delta in [4.0, -4.0]:
        for phi in [0.7, -0.7, 2.1]:
            var prog = _atoms([0.0])
            prog.add_pulse(_square(250, TWO_PI, 0.0))
            prog.add_pulse(_square(tau_ns, 0.0, delta))
            prog.add_pulse(_square(250, TWO_PI, 0.0, phi))
            var want = cos((delta * Float64(tau_ns) / 1000.0 + phi) / 2.0) ** 2
            assert_almost_equal(simulate_analog(prog, C6)[1], want, atol=1e-12)
            assert_almost_equal(reference(prog, C6)[1], want, atol=1e-9)  # the reference agrees with the algebra


# ---------------------------------------------------------------------------
# Two atoms: blockade
# ---------------------------------------------------------------------------
def test_rydberg_blockade() raises:
    # 4 um apart, V = C6 / r^6 = 211 rad/us >> Omega: |gg> couples to (|gr> + |rg>) / sqrt(2)
    # at sqrt(2) Omega and |rr> stays empty, up to O((Omega / V)^2)
    var prog = _atoms([0.0, 4.0])
    var t_ns = 300
    prog.add_pulse(_square(t_ns, TWO_PI, 0.0))
    var p = simulate_analog(prog, C6, 0.05)
    var one = sin(sqrt(2.0) * TWO_PI * Float64(t_ns) / 1000.0 / 2.0) ** 2
    assert_almost_equal(p[1] + p[2], one, atol=5e-3)
    assert_almost_equal(p[1], p[2], atol=1e-12)  # the two atoms are equivalent
    assert_true(p[3] < 2e-3, "P(rr) = " + String(p[3]))
    # the collective pi pulse, t = pi / (sqrt(2) Omega), shares one excitation
    var half = _atoms([0.0, 4.0])
    half.add_pulse(_square(354, TWO_PI, 0.0))
    var q = simulate_analog(half, C6, 0.05)
    assert_true(q[1] + q[2] > 0.995, String(q[1] + q[2]))


def test_far_atoms_are_independent() raises:
    # 60 um apart, V = 2e-5 rad/us: each atom does its own Rabi oscillation
    var prog = _atoms([0.0, 60.0])
    prog.add_pulse(_square(300, TWO_PI, 0.0))
    var p = simulate_analog(prog, C6)
    var s = sin(TWO_PI * 0.3 / 2.0) ** 2
    assert_almost_equal(p[3], s * s, atol=1e-6)
    assert_almost_equal(p[1], s * (1.0 - s), atol=1e-6)
    assert_almost_equal(p[0], (1.0 - s) * (1.0 - s), atol=1e-6)


# ---------------------------------------------------------------------------
# Against the dense propagator
# ---------------------------------------------------------------------------
def test_against_the_dense_propagator() raises:
    # interaction comparable to the drive, detuning, phases and three unequal atoms
    var prog = AnalogProgram("mixed")
    prog.add_atom(0.0, 0.0)
    prog.add_atom(7.0, 0.0)
    prog.add_atom(3.0, 6.5)
    prog.add_pulse(_square(180, 5.0, -2.0, 0.4))
    prog.add_pulse(_square(90, 0.0, 6.0))
    prog.add_pulse(_square(210, 8.0, 3.5, -1.1))
    var ref_p = reference(prog, C6)
    var total = 0.0
    for x in ref_p:
        total += x
    assert_almost_equal(total, 1.0, atol=1e-10)  # the reference is unitary
    var diff = _max_diff(simulate_analog(prog, C6, 0.02), ref_p)
    assert_true(diff < 1e-6, String(diff))
    # every outcome is populated here, so a swapped bit order or a missing term shows
    for x in ref_p:
        assert_true(x > 1e-4)
    # the atoms are not equivalent: swapping two of them moves the answer by far more than the tolerance
    assert_true(abs(ref_p[1] - ref_p[2]) > 1e-3 and abs(ref_p[2] - ref_p[4]) > 1e-3)


def test_time_dependent_waveforms_against_the_dense_propagator() raises:
    var prog = _atoms([0.0, 6.5])
    adiabatic_sweep(prog, TWO_PI, -8.0, 8.0, 150, 500, 150)
    prog.add_pulse(AnalogPulse(Waveform.interpolated(200, [0.0, 6.0, 2.0, 0.0]), Waveform.interpolated(200, [1.0, -4.0, 3.0]), 0.6))
    var ref_p = reference(prog, C6)
    var d1 = _max_diff(simulate_analog(prog, C6, 1.0), ref_p)
    var d025 = _max_diff(simulate_analog(prog, C6, 0.25), ref_p)
    assert_true(d1 < 2e-3, String(d1))
    assert_true(d025 < 2e-4, String(d025))
    assert_true(d025 < d1 / 8.0, "a finer step should be closer: " + String(d1) + " -> " + String(d025))


# ---------------------------------------------------------------------------
# Limits, bit order, sampling
# ---------------------------------------------------------------------------
def test_limits() raises:
    var empty = AnalogProgram("empty")
    with assert_raises(contains="QM-E956"):
        _ = simulate_analog(empty, C6)
    var wide = AnalogProgram("wide")
    for i in range(MAX_ATOMS + 1):
        wide.add_atom(10.0 * Float64(i), 0.0)
    with assert_raises(contains="QM-E956"):
        _ = simulate_analog(wide, C6)
    # no pulse: every atom stays in |g>
    var idle = _atoms([0.0, 5.0])
    var p = simulate_analog(idle, C6)
    assert_equal(p[0], 1.0)
    assert_equal(len(p), 4)


def test_bit_order() raises:
    assert_equal(bitstring_of(0, 3), "000")
    assert_equal(bitstring_of(1, 3), "100")  # atom 0 is the leftmost character
    assert_equal(bitstring_of(4, 3), "001")
    assert_equal(bitstring_of(6, 3), "011")
    # a half turn of one atom: every sample reads "1"
    var prog = _atoms([0.0])
    prog.add_pulse(_square(500, TWO_PI, 0.0))
    var counts = sample_analog(simulate_analog(prog, C6), 1, 50, 3)
    assert_equal(len(counts), 1)
    assert_equal(counts["1"], 50)


def test_sampling() raises:
    var probs: List[Float64] = [0.1, 0.2, 0.3, 0.4]
    var shots = 40000
    var a = sample_analog(probs, 2, shots, 11)
    var total = 0
    for kv in a.items():
        total += kv.value
    assert_equal(total, shots)
    # same seed, same counts; another seed, other counts
    var b = sample_analog(probs, 2, shots, 11)
    var c = sample_analog(probs, 2, shots, 12)
    var differs = False
    for i in range(4):
        var key = bitstring_of(i, 2)
        assert_equal(a[key], b[key])
        if a[key] != c[key]:
            differs = True
        # within five standard deviations of the binomial
        var sigma = sqrt(Float64(shots) * probs[i] * (1.0 - probs[i]))
        assert_true(abs(Float64(a[key]) - Float64(shots) * probs[i]) < 5.0 * sigma, key + ": " + String(a[key]))
    assert_true(differs)
    # an outcome of probability zero is never drawn, wherever it sits
    var edge: List[Float64] = [0.0, 0.5, 0.0, 0.5]
    var e = sample_analog(edge, 2, 2000, 5)
    assert_equal(e.get("00", 0), 0)
    assert_equal(e.get("01", 0), 0)
    assert_equal(e.get("10", 0) + e.get("11", 0), 2000)


def test_multi_pulse_varying_dt_and_single_step() raises:
    # Exercises single-step pulses, omega==0 / delta==0 segments, and cached_dt invalidation
    var prog = AnalogProgram("varying_dt")
    prog.add_atom(0.0, 0.0)
    prog.add_atom(6.5, 0.0)
    prog.add_atom(3.2, 5.8)
    prog.add_pulse(_square(1, 7.0, -3.0, 0.2))       # steps == 1 at step_ns = 1.0
    prog.add_pulse(_square(43, 6.0, 0.0, 0.5))       # delta == 0, dt_us != 0.001 when step_ns = 2.0
    prog.add_pulse(_square(27, 0.0, 5.5))            # omega == 0, different dt_us
    prog.add_pulse(_square(60, 5.0, -2.5, -0.8))     # dt_us == 0.002 at step_ns = 2.0
    var ref_p = reference(prog, C6)
    var d_fine = _max_diff(simulate_analog(prog, C6, 0.05), ref_p)
    assert_true(d_fine < 1e-6, "fine step diff: " + String(d_fine))
    # Also run with step_ns = 2.0 so duration=1 hits steps==1 and 43/27/60 have distinct dt_us
    var p_coarse = simulate_analog(prog, C6, 2.0)
    var total = 0.0
    for x in p_coarse:
        total += x
    assert_almost_equal(total, 1.0, atol=1e-12)
    assert_true(_max_diff(p_coarse, ref_p) < 5e-4, "coarse diff: " + String(_max_diff(p_coarse, ref_p)))


def test_large_register_blocked_and_parallel() raises:
    # Exercises block boundary (n=11 low-only, n=12 first high qubit), parallel fused blocks
    # (n=14), and parallel high-qubit / direct / precompute passes (n=17) with non-zero C6.
    # Atoms 0 and n-1 sit 6.0 um apart (V = C6/6^6 ~ 18.55 rad/us), while atoms 1..n-2 sit far
    # apart (x = 200*i, V < 2e-8). Independent oracles: 2-atom dense propagator for the (0, n-1)
    # marginal and closed-form detuned Rabi for an isolated middle atom.
    var omega = TWO_PI
    var delta = 4.2
    var phi = 0.65
    var t_ns = 120
    var w = sqrt(omega * omega + delta * delta)
    var want_mid = omega * omega / (w * w) * sin(w * Float64(t_ns) / 1000.0 / 2.0) ** 2

    var pair_prog = _atoms([0.0, 6.0])
    pair_prog.add_pulse(_square(t_ns, omega, delta, phi))
    var ref_pair = reference(pair_prog, C6)

    for pair in [(11, 4.0), (12, 4.0), (14, 10.0), (17, 20.0)]:
        var n = pair[0]
        var step_ns = pair[1]
        var prog = AnalogProgram("large_" + String(n))
        prog.add_atom(0.0, 0.0)
        for i in range(1, n - 1):
            prog.add_atom(200.0 * Float64(i), 0.0)
        prog.add_atom(6.0, 0.0)  # atom n-1 paired with atom 0 (exercises upper DP & high qubit)
        prog.add_pulse(_square(t_ns, omega, delta, phi))

        var probs = simulate_analog(prog, C6, step_ns)
        var dim = 1 << n
        var hi_bit = 1 << (n - 1)
        var mid_bit = 1 << (n // 2)
        var m00 = 0.0
        var m10 = 0.0
        var m01 = 0.0
        var m11 = 0.0
        var p_mid = 0.0
        var total = 0.0
        for b in range(dim):
            var p = probs[b]
            total += p
            if (b & mid_bit) != 0:
                p_mid += p
            var a0 = b & 1
            var an = 1 if (b & hi_bit) != 0 else 0
            var idx = a0 | (an << 1)
            if idx == 0:
                m00 += p
            elif idx == 1:
                m10 += p
            elif idx == 2:
                m01 += p
            else:
                m11 += p
        assert_almost_equal(total, 1.0, atol=1e-11)
        var tol = 5e-4 if step_ns <= 10.0 else 2e-3
        assert_almost_equal(p_mid, want_mid, atol=tol)
        assert_almost_equal(m00, ref_pair[0], atol=tol)
        assert_almost_equal(m10, ref_pair[1], atol=tol)
        assert_almost_equal(m01, ref_pair[2], atol=tol)
        assert_almost_equal(m11, ref_pair[3], atol=tol)


def main() raises:
    test_waveforms()
    test_program_model()
    test_interaction_constants()
    test_resonant_rabi_oscillation()
    test_detuned_rabi_oscillation()
    test_the_splitting_is_second_order()
    test_pulse_phase()
    test_the_sign_of_the_phase_and_of_the_detuning()
    test_rydberg_blockade()
    test_far_atoms_are_independent()
    test_against_the_dense_propagator()
    test_time_dependent_waveforms_against_the_dense_propagator()
    test_limits()
    test_bit_order()
    test_sampling()
    test_multi_pulse_varying_dt_and_single_step()
    test_large_register_blocked_and_parallel()
    print("test_rydberg OK")
