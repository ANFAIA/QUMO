"""NaN and infinite gate angles and Kraus entries are refused, not run.

A NaN or infinite angle used to be simulated: the state vector came out NaN, `sample`
returned plausible counts ({'1': 16} for rx(nan)), `expectation` NaN, the density matrix
NaN probabilities. A Kraus channel with a NaN entry passed the trace check (a comparison
with NaN is false) and gave NaN probabilities and wrong counts. Found by probing the
Python package with edge-case inputs.

Each simulator, the estimator primitive and the gradient and VQE entry points now refuse a gate angle that is not finite once `params` are bound (an
overflow of coeff * value too) and a global phase that is not, with QM-E482, as the MPS
simulator already did (`Circuit.check_finite_angles`). The gradient and VQE entry points
also refuse a value that is not finite, as `sample` and `evolve` did. The exporters keep
their own codes (QIR QM-E591, tests/test_qir_export.mojo), and a Program reports such an
angle at the gate that reads it, with its line (tests/test_program_regressions_semantics.mojo).
"""

from std.math import cos, sin, inf, nan
from std.testing import assert_equal, assert_true, assert_almost_equal

from qumo.algorithms.gradients import batch_expectation, batch_value_and_gradient, expectation_value, gradient, value_and_gradient
from qumo.algorithms.gradients_device import value_and_gradient_on
from qumo.algorithms.optimizers import NelderMead
from qumo.algorithms.variational import vqe, vqe_with
from qumo.core.json import parse_json
from qumo.exec.primitives import EstimatorPub, run_estimator
from qumo.gpu.dispatch import sample_auto
from qumo.ir.circuit import Circuit
from qumo.ir.json import circuit_from_json, circuit_to_json
from qumo.ir.kraus import KrausChannel, amplitude_damping, phase_damping, thermal_relaxation
from qumo.ir.pauli import parse_pauli_sum
from qumo.ir.qasm import parse_qasm_program
from qumo.sim.branching import sample_branching
from qumo.sim.density import density_evolve
from qumo.sim.mps import mps_evolve
from qumo.sim.pauli_prop import propagate_pauli
from qumo.sim.program_runner import sample_program
from qumo.sim.ptsbe import sample_ptsbe
from qumo.sim.runner import evolve, expectation, sample, sample_split


def _said(code: String, msg: String, what: String) raises:
    assert_true(msg.startswith(code + ":") and " Hint: " in msg, what + ": expected " + code + ", got: " + msg)


def _bad(which: Int) -> Circuit:
    """Circuit `which` of the refused cases; 5 and 6 are symbolic, bound to [1e300]."""
    var c = Circuit(2)
    c.h(0)
    var t = c.parameter("t")  # every case takes params = [1e300]
    if which == 0:
        c.rx(nan[DType.float64](), 1)
    elif which == 1:
        c.u(0.1, inf[DType.float64](), 0.2, 0)
    elif which == 2:
        c.rzz(-inf[DType.float64](), 0, 1)
    elif which == 3:
        c.crx(nan[DType.float64](), 0, 1)
    elif which == 4:
        c.global_phase = nan[DType.float64]()
    elif which == 5:
        c.ry(t * 1e300, 1)  # finite coefficient; bound to 1e300 the angle overflows to inf
    else:
        c.rz(t + nan[DType.float64](), 1)  # a symbolic angle with a NaN offset
    return c^


comptime ENTRY_POINTS = 17  # the GPU state vector: tests/test_gpu_non_finite.mojo


def _run(entry: Int, c: Circuit, m: Circuit, params: List[Float64]) raises:
    """Entry point `entry` on `c` (no measurements) or `m` (measured), bound to `params`."""
    var z = parse_pauli_sum("Z0")
    if entry == 0:
        _ = evolve(c, params)
    elif entry == 1:
        _ = expectation(c, z, params)
    elif entry == 2:
        _ = density_evolve(c, params)
    elif entry == 3:
        _ = mps_evolve(c, params=params)
    elif entry == 4:
        _ = sample(m, 16, 1, params)
    elif entry == 5:
        _ = sample_split(m, [8, 8], 1, params)
    elif entry == 6:
        _ = sample_auto(m, 16, 1, params)
    elif entry == 7:
        _ = sample_ptsbe(m, 16, 1, params=params)
    elif entry == 8:
        _ = sample_branching(m, 16, 1)  # takes no params: a symbolic angle is QM-E413
    elif entry == 9:
        _ = run_estimator(EstimatorPub(c, [z.copy()], [params.copy()]))
    elif entry == 10:
        _ = expectation_value(c, z, params)
    elif entry == 11:
        var note = String()
        _ = value_and_gradient_on(c, z, params, "cpu", note)
    elif entry == 12:
        _ = batch_value_and_gradient(c, z, [[0.5], params.copy()])
    elif entry == 13:
        _ = vqe(c, z, "nelder-mead", params, 5)
    elif entry == 14:
        _ = vqe(c, z, "nelder-mead", List[Float64](), 5)  # the seeded default start point
    elif entry == 15:
        _ = vqe(c, z, "nelder-mead", List[Float64](), 5, alpha=0.5)  # CVaR, default start
    else:
        _ = propagate_pauli(c, z, params=params)


def test_simulators_refuse_non_finite_angles() raises:
    for which in range(7):
        var params: List[Float64] = [1e300]
        var c = _bad(which)
        var m = c.copy()
        m.measure_all()
        for entry in range(ENTRY_POINTS):
            var msg: String
            try:
                _run(entry, c, m, params)
                msg = "ran"
            except e:
                msg = String(e)
            var what = "case " + String(which) + ", entry point " + String(entry)
            if (entry == 14 or entry == 15) and which == 5:
                assert_equal(msg, "ran", what)  # ry(t * 1e300) at the seeded start is a finite angle
                continue
            var code = "QM-E413" if entry == 8 and which >= 5 else "QM-E482"
            _said(code, msg, what)
    # the message names the gate and the value, or the global phase
    var msg = String("ran")
    try:
        _ = evolve(_bad(5), [1e300])
    except e:
        msg = String(e)
    assert_true("gate 'ry' (instruction #1) has angle inf" in msg, msg)
    try:
        _ = evolve(_bad(4), [1e300])
    except e:
        msg = String(e)
    assert_true("global phase is nan" in msg, msg)
    # noise channels in trajectories: the angle is still checked
    var noisy = _bad(0)
    noisy.depolarize1(0.01, 0)
    noisy.measure_all()
    try:
        _ = sample(noisy, 16, 1, [1e300])
        msg = "ran"
    except e:
        msg = String(e)
    _said("QM-E482", msg, "trajectories")
    print("  simulators refuse NaN and infinite angles (QM-E482)")


def test_the_other_entry_points_refuse_a_nan_angle() raises:
    # the call sites the loop above does not reach: removing any of them fails here
    var z = parse_pauli_sum("Z0")
    var c = _bad(0)
    var params: List[Float64] = [0.3]
    for entry in range(5):
        var msg: String
        try:
            if entry == 0:
                _ = gradient(c, z, params)
            elif entry == 1:
                var g = List[Float64](length=1, fill=0.0)
                _ = value_and_gradient(c, z, params, g)
            elif entry == 2:
                _ = batch_expectation(c, z, [params.copy()])
            elif entry == 3:
                _ = vqe_with(c, z, NelderMead(5))  # the seeded default start point
            else:
                var free = Circuit(1)  # no parameters, so the PUB has no parameter sets
                free.rx(nan[DType.float64](), 0)
                _ = run_estimator(EstimatorPub(free, [z.copy()]))
            msg = "ran"
        except e:
            msg = String(e)
        _said("QM-E482", msg, "other entry point " + String(entry))
        assert_true("has angle nan" in msg, msg)
    print("  gradient, value_and_gradient, batch_expectation, vqe_with, estimator without sets")


def test_a_program_checks_an_input_angle_at_the_gate() raises:
    # with run-time control flow a Program checked only the angles that read a classical
    # variable: rx(t * 1e300) bound to 1e300 sampled {0: 16}
    var text = String("OPENQASM 3.0;\ninput float t;\nqubit[1] q;\nbit[1] c;\nint i = 0;\n")
    text += "while (i < 1) { rx(t * 1e300) q[0]; i += 1; }\nc[0] = measure q[0];\n"
    var msg: String
    try:
        _ = sample_program(parse_qasm_program(text), 16, 1, [1e300])
        msg = "ran"
    except e:
        msg = String(e)
    _said("QM-E482", msg, "program input angle")
    assert_true("(line 6)" in msg, msg)
    # a finite value still runs
    var r = sample_program(parse_qasm_program(text), 16, 1, [1e-300])
    assert_equal(r.sample.shots, 16)
    print("  a Program refuses an input angle that overflows, at the gate (QM-E482)")


def test_finite_angles_still_run() raises:
    # by hand: ry(a)|0> = cos(a/2)|0> + sin(a/2)|1>; 1e300 * 1e-300 is 1 to rounding
    var c = Circuit(1)
    var t = c.parameter("t")
    c.ry(t * 1e300, 0)
    var sv = evolve(c, [1e-300])
    assert_almost_equal(sv.re[0], cos(0.5), atol=1e-12)
    assert_almost_equal(sv.re[1], sin(0.5), atol=1e-12)
    # a huge finite angle is an angle: it runs and the state stays normalized
    var big = Circuit(1)
    big.rx(1e300, 0)
    var s2 = evolve(big)
    assert_almost_equal(s2.re[0] * s2.re[0] + s2.im[0] * s2.im[0] + s2.re[1] * s2.re[1] + s2.im[1] * s2.im[1], 1.0, atol=1e-12)
    # the gradient and VQE entry points too, and the branching sampler on a finite T gate
    var note = String()
    var r = value_and_gradient_on(c, parse_pauli_sum("Z0"), [1e-300], "cpu", note)
    assert_almost_equal(r.value, cos(1.0), atol=1e-12)  # <Z> = cos(a)
    var tc = Circuit(1)
    tc.h(0)
    tc.t(0)
    tc.measure_all()
    assert_equal(sample_branching(tc, 16, 1).shots, 16)
    print("  finite angles, huge ones and bound products included, run as before")


def test_json_round_trip_is_refused_when_run() raises:
    # circuit JSON writes a NaN offset of a symbolic angle as "nan" and reads it back;
    # the simulator refuses it when it runs
    var back = circuit_from_json(parse_json(circuit_to_json(_bad(6))))
    var msg: String
    try:
        _ = evolve(back, [0.5])
        msg = "ran"
    except e:
        msg = String(e)
    _said("QM-E482", msg, "from JSON")
    print("  a NaN read back from circuit JSON is refused by the simulator")


def test_gradients_refuse_non_finite_values() raises:
    # sample and evolve refused a NaN value; the gradient and VQE entry points ran it
    var c = Circuit(1)
    var t = c.parameter("t")
    c.ry(t, 0)
    var z = parse_pauli_sum("Z0")
    for entry in range(10, 14):  # the entry points that take the values
        var msg: String
        try:
            _run(entry, c, c, [nan[DType.float64]()])
            msg = "ran"
        except e:
            msg = String(e)
        _said("QM-E482", msg, "NaN value, entry point " + String(entry))
        assert_true("input value" in msg, msg)
    # a wrong count is still the engine's QM-E804
    var msg: String
    try:
        var note = String()
        _ = value_and_gradient_on(c, z, [0.1, 0.2], "cpu", note)
        msg = "ran"
    except e:
        msg = String(e)
    assert_true(msg.startswith("QM-E804:"), "count: " + msg)
    print("  gradient and VQE entry points refuse NaN values (QM-E482)")


def _kraus_said(mut ch: KrausChannel, code: String, fragment: String, what: String) raises:
    var msg: String
    try:
        var c = Circuit(1)
        c.apply_channel(ch, 0)
        msg = "accepted"
    except e:
        msg = String(e)
    _said(code, msg, what)
    assert_true(fragment in msg, what + ": " + msg)


def test_kraus_non_finite_entries() raises:
    var n = nan[DType.float64]()
    var i = inf[DType.float64]()
    var a = KrausChannel("k", 1)
    a.add_real([n, 0.0, 0.0, 1.0])  # passed the trace check: abs(NaN - 1) > 1e-9 is false
    _kraus_said(a, "QM-E414", "NaN or infinite entry in row 0, column 0", "NaN entry")
    var b = KrausChannel("k", 1)
    b.add_real([1.0, 0.0, 0.0, i])
    _kraus_said(b, "QM-E414", "NaN or infinite entry in row 1, column 1", "infinite entry")
    var c = KrausChannel("k", 1)
    c.add([1.0, 0.0, 0.0, 1.0], [0.0, n, 0.0, 0.0])
    _kraus_said(c, "QM-E414", "row 0, column 1", "NaN imaginary part")
    var d = KrausChannel("k", 2)
    var re = List[Float64](length=16, fill=0.0)
    re[0] = 1.0
    re[5] = 1.0
    re[10] = 1.0
    re[15] = 1.0
    re[7] = n
    d.add_real(re^)
    _kraus_said(d, "QM-E414", "row 1, column 3", "two-qubit")
    # finite entries whose products overflow: an imaginary part of the sum is inf - inf = NaN,
    # which the comparison lets through, but a diagonal entry is then +inf
    var e = KrausChannel("k", 1)
    e.add([1e200, 0.0, 0.0, 1.0], [1e200, 0.0, 0.0, 0.0])
    _kraus_said(e, "QM-E414", "not trace preserving", "overflow")
    # the constructors' ranges: a NaN is outside them
    for which in range(5):
        var msg: String
        try:
            if which == 0:
                _ = amplitude_damping(n)
            elif which == 1:
                _ = phase_damping(n)
            elif which == 2:
                _ = thermal_relaxation(n, 1.0, 1.0)
            elif which == 3:
                _ = thermal_relaxation(1.0, n, 1.0)
            else:
                _ = thermal_relaxation(1.0, 1.0, n)
            msg = "accepted"
        except err:
            msg = String(err)
        _said("QM-E414", msg, "constructor " + String(which))
    # valid channels are unchanged
    var ok = Circuit(1)
    ok.apply_channel(amplitude_damping(0.3), 0)
    ok.apply_channel(thermal_relaxation(1.0, 50.0, 70.0), 0)
    assert_equal(len(ok.kraus), 2)
    print("  Kraus channels: NaN and infinite entries refused (QM-E414)")


def main() raises:
    test_simulators_refuse_non_finite_angles()
    test_the_other_entry_points_refuse_a_nan_angle()
    test_a_program_checks_an_input_angle_at_the_gate()
    test_finite_angles_still_run()
    test_json_round_trip_is_refused_when_run()
    test_gradients_refuse_non_finite_values()
    test_kraus_non_finite_entries()
    print("test_non_finite OK")
