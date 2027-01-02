"""Defects found by the second audit: fault tolerance, algorithms, calibrated targets.

Each test failed before its fix, with a wrong number, a stopped process or an invalid file.
"""

from std.math import cos, pi, sin
from std.testing import assert_equal, assert_true, assert_almost_equal
from qumo.algorithms.hamiltonians import (
    Graph, exact_spectrum, ground_energy, maxcut, subspace_ground_energy, transverse_field_ising,
)
from qumo.algorithms.iqp import IqpModel
from qumo.algorithms.mpf import mpf_coefficients
from qumo.algorithms.optimizers import Objective, minimize
from qumo.algorithms.qkernels import svc_fit
from qumo.algorithms.sqd import recover_configurations, subspace_ground_state
from qumo.algorithms.variational import CVaRObjective, parameter_sweep, landscape_2d, qaoa_maxcut, vqe
from qumo.compiler.pbc import to_pbc
from qumo.core.json import parse_json
from qumo.core.rng import Rng
from qumo.device.target import Target
from qumo.exec.orchestrator import Device, Workflow
from qumo.ft.arch import SteaneBuilder
from qumo.ft.encode import encode
from qumo.ft.emulate import error_rate_point, reference_counts, run_encoded
from qumo.ft.logical import LogicalProgram
from qumo.ir.circuit import Circuit
from qumo.ir.json import circuit_from_json, circuit_to_json
from qumo.ir.kraus import amplitude_damping
from qumo.ir.pauli import PauliSum
from qumo.ir.qasm import parse_qasm, to_qasm
from qumo.noise.emulate import emulate
from qumo.sim.branching import sample_branching
from qumo.sim.ptsbe import sample_ptsbe
from qumo.sim.runner import sample
from qumo.sim.stabilizer import sample_stabilizer


def expect_code(code: String, err: String) raises:
    assert_true(err.startswith(code), "expected " + code + ", got '" + err + "'")


# ---------------------------------------------------------------------------
# Algorithms
# ---------------------------------------------------------------------------
def test_mpf_with_a_zero_coefficient() raises:
    """The optimum often drops a formula; only sign patterns without zeros were tried, so a
    reachable bound was refused or a worse answer returned."""
    # with L1 norm 1 every x_j >= 0, and the largest step count alone is best
    for k in [3, 4]:
        var steps = List[Int]()
        for i in range(k):
            steps.append(i + 1)
        var x = mpf_coefficients(steps, method="approx", max_l1=1.0)
        for i in range(k):
            assert_almost_equal(x[i], 1.0 if i == k - 1 else 0.0, atol=1e-9)
    # reference: scipy.optimize (SLSQP, split variables) on the same least squares
    var y = mpf_coefficients([1, 2, 3, 4], method="approx", max_l1=1.5)
    var want: List[Float64] = [0.0, -0.25, 0.0, 1.25]
    for i in range(4):
        assert_almost_equal(y[i], want[i], atol=1e-9)
    # a bound that is not active gives the exact solution
    var e = mpf_coefficients([1, 2, 3])
    var a = mpf_coefficients([1, 2, 3], method="approx", max_l1=10.0)
    for i in range(3):
        assert_almost_equal(a[i], e[i], atol=1e-7)
    var err = String()
    try:
        _ = mpf_coefficients([1, 2], method="approx", max_l1=0.9)
    except e2:
        err = String(e2)
    expect_code("QM-E817", err)


def test_ground_state_in_small_units() raises:
    """Lanczos stopped at once when the whole Hamiltonian was below its absolute tolerances."""
    var h = transverse_field_ising(4)
    var exact = exact_spectrum(h, 4)[0]
    var states = List[Int]()
    for i in range(16):
        states.append(i)
    for s in [1e-20, 1e-12, 1e-6, 1.0, 1e6]:
        var g = h.scaled(s)
        assert_almost_equal(ground_energy(g, 4) / s, exact, atol=1e-9)
        assert_almost_equal(subspace_ground_energy(g, states, 4) / s, exact, atol=1e-9)
        var r = subspace_ground_state(g, states, 4)
        assert_almost_equal(r.energy / s, exact, atol=1e-8)
        assert_true(r.converged)
    # and the imaginary part of a small Hamiltonian counts
    var y = PauliSum()
    y.add(1e-17, 1, 1)
    assert_almost_equal(exact_spectrum(y, 1)[0] * 1e17, -1.0, atol=1e-12)
    assert_equal(ground_energy(PauliSum(), 2), 0.0)


def test_recovery_checks_its_sector() raises:
    """More electrons than orbitals stopped the process."""
    var rng = Rng(5)
    for n in [3, -1]:
        var err = String()
        try:
            _ = recover_configurations([3], 2, n, 1, [0.5, 0.5, 0.5, 0.5], rng)
        except e:
            err = String(e)
        expect_code("QM-E802", err)
    var err = String()
    try:
        _ = recover_configurations([16], 2, 1, 1, [0.5, 0.5, 0.5, 0.5], rng)
    except e:
        err = String(e)
    expect_code("QM-E802", err)


def test_qaoa_with_negative_weights() raises:
    """The best sampled cut started at -1, so lower cuts left it empty."""
    for seed in range(4):
        var g = Graph(6)
        for i in range(5):
            g.add_edge(i, i + 1, -5.0)
        var r = qaoa_maxcut(g, 1, shots=1, seed=UInt64(seed), restarts=1, maxiter=1)
        assert_equal(r.best_bitstring.byte_length(), 6)
        assert_equal(r.best_bitstring, r.most_frequent)
        var bits = 0
        for c in r.best_bitstring.codepoint_slices():
            bits = 2 * bits + (1 if c == "1" else 0)
        assert_equal(r.best_cut, g.cut_value(bits))
        assert_equal(r.max_cut, 0.0)
        assert_equal(r.sampled_ratio, 1.0 if r.best_cut == 0.0 else 0.0)
        assert_true(r.expected_cut < -1e-3 and r.approx_ratio == 0.0)


def test_svm_needs_two_classes() raises:
    """One class gave the intercept 5e299."""
    for v in [1.0, -1.0]:
        var err = String()
        try:
            _ = svc_fit([1.0, 0.0, 0.0, 1.0], [v, v])
        except e:
            err = String(e)
        expect_code("QM-E831", err)


def test_maxcut_past_64_nodes() raises:
    """Node 68 became node 4."""
    var g = Graph(70)
    g.add_edge(1, 68)
    var err = String()
    try:
        _ = maxcut(g)
    except e:
        err = String(e)
    expect_code("QM-E802", err)


def test_iqp_generator_with_a_repeated_qubit() raises:
    """[0, 0] made an empty generator, and building the circuit stopped the process."""
    var m = IqpModel(2)
    var err = String()
    try:
        m.add_generator([0, 0])
    except e:
        err = String(e)
    expect_code("QM-E818", err)


def test_cvar_does_not_depend_on_the_last_call() raises:
    """The state was not reset, so every call after the first continued from the last one: each
    CVaR optimisation, `vqe(alpha=)` and `qaoa_maxcut(alpha=)` followed wrong values."""
    var c = Circuit(1)
    var a = c.parameter("a")
    c.ry(a, 0)
    var h = PauliSum.from_list([(1.0, "Z")])
    for alpha in [0.25, 1.0]:
        var o = CVaRObjective(c, h, alpha)
        for t in [0.7, 2.0, 0.7, -1.1, 0.3]:
            var p = sin(t / 2) ** 2  # weight of the lower energy, -1
            var want = -1.0 if p >= alpha else (alpha - 2.0 * p) / alpha
            assert_almost_equal(o.value([t]), want, atol=1e-12)
    var r = vqe(c, h, "nelder-mead", maxiter=200, x0=[0.4], alpha=0.5)
    assert_almost_equal(r.energy, -1.0, atol=1e-6)
    assert_true(1.0 - cos(r.params[0]) >= 1.0 - 1e-3, String(r.params[0]))


struct FlatStart(Objective, Movable):
    """The slope at 0 is below the rounding error of the value."""

    def __init__(out self):
        pass

    def num_params(self) -> Int:
        return 1

    def value(mut self, x: List[Float64]) raises -> Float64:
        return 1.0 + 1e-15 * x[0] + 0.5 * x[0] ** 4

    def value_and_gradient(mut self, x: List[Float64], mut grad: List[Float64]) raises -> Float64:
        return self.value(x)


def test_spsa_from_a_flat_start() raises:
    """The step was divided by the sampled slope, 1e-15 here, and the run ended at 1e163."""
    for seed in range(4):
        var o = FlatStart()
        var r = minimize(o, [0.0], "spsa", 60, seed=UInt64(seed))
        assert_true(abs(r.x[0]) < 1.0, String(r.x[0]))
        assert_true(r.fun < 1.5, String(r.fun))


def test_parameter_lists_are_checked() raises:
    var c = Circuit(1)
    var a = c.parameter("a")
    var b = c.parameter("b")
    c.ry(a, 0)
    c.rz(b, 0)
    var h = PauliSum.from_list([(1.0, "Z")])
    var err = String()
    try:
        _ = parameter_sweep(c, h, 1, [0.1], [0.2])
    except e:
        err = String(e)
    expect_code("QM-E804", err)
    err = String()
    try:
        _ = landscape_2d(c, h, 0, 1, [0.1], [0.1], List[Float64]())
    except e:
        err = String(e)
    expect_code("QM-E804", err)
    var o = CVaRObjective(c, h, 1.0)
    var grad = List[Float64]()  # as the other objectives, it sizes the gradient itself
    _ = o.value_and_gradient([pi / 2, 0.0], grad)
    assert_equal(len(grad), 2)
    assert_almost_equal(grad[0], -1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Calibrated targets
# ---------------------------------------------------------------------------
def test_calibration_without_durations() raises:
    """Duration 0 means a gate done in software; a target built from edges has no durations, and
    all its gates were taken as free: no 1q error in the fidelity, no gate noise in emulate."""
    var t = Target.line(2)
    t.set_calibration([0.1, 0.2], [0.3], [0.0, 0.0])
    var c = Circuit(2)
    c.x(0)
    c.rz(0.3, 0)
    c.cx(0, 1)
    c.measure_all()
    assert_almost_equal(t.estimate_fidelity(c), 0.9 * 0.7, atol=1e-12)
    var shots = 20000
    var right = 0
    for v in emulate(c, t, shots, 3).memory:
        if v == 3:
            right += 1
    # X error 0.1: depolarize1(0.15), 2/3 flips; CX error 0.3: depolarize2(0.375), 12 of 15
    # Paulis flip a bit. Both wrong and cancelled: 1 - 0.1 and 1 - 0.3, and P(11) below.
    var p = 0.9 * 0.7 + 0.1 * 0.1
    assert_true(abs(Float64(right) / Float64(shots) - p) < 0.02, String(right))


def test_calibration_values_are_checked() raises:
    var full = Target.all_to_all(3)
    var err = String()
    try:
        full.set_calibration(List[Float64](), [0.1, 0.2, 0.3], List[Float64]())
    except e:
        err = String(e)
    expect_code("QM-E621", err)
    for v in [-0.1, 1.5]:
        var t = Target.line(2)
        err = String()
        try:
            t.set_calibration([v, 0.0], [0.0], [0.0, 0.0])
        except e:
            err = String(e)
        expect_code("QM-E621", err)


def test_impossible_noise_probabilities() raises:
    """The density matrix, the Pauli frame and Pauli propagation refused them; these samplers took
    any sum above 1 as certain and a negative one as never."""
    for kind in range(4):
        var c = Circuit(2, 2)
        if kind == 0:
            c.x_error(1.5, 0)
        elif kind == 1:
            c.depolarize2(-0.5, 0, 1)
        elif kind == 2:
            c.pauli_channel_1(0.9, 0.9, 0.0, 0)
        else:
            c.pauli_channel_2(List[Float64](length=15, fill=0.1), 0, 1)
        c.measure_all()
        for method in range(4):
            var err = String()
            try:
                if method == 0:
                    _ = sample(c, 10)
                elif method == 1:
                    _ = sample_stabilizer(c, 10)
                elif method == 2:
                    _ = sample_branching(c, 10)
                else:
                    _ = sample_ptsbe(c, 10)
            except e:
                err = String(e)
            expect_code("QM-E414", err)


# ---------------------------------------------------------------------------
# Fault tolerance
# ---------------------------------------------------------------------------
def test_error_rate_when_a_bit_is_reused() raises:
    """The private copy of a clbit was part of the outcome, so every shot counted as an error."""
    var b = Circuit(2, 2)
    b.x(0)
    b.measure(0, 0)
    b.measure(1, 0)
    b.h(0)
    b.h(0)
    b.measure(0, 1)
    var arch = SteaneBuilder().build(3)
    assert_equal(len(encode(arch, b).outputs), 2)
    assert_equal(error_rate_point(arch, b, 1e-7, 200).logical_error, 0.0)


def test_encode_a_record_only_measurement() raises:
    """A measurement with clbit -1 stopped the process."""
    var c = Circuit(2, 2)
    c.x(0)
    c.measure(0, -1)
    c.h(0)
    c.h(0)
    c.measure(0, 0)
    c.measure(1, 1)
    c.x(1)
    c.measure(1, -1)
    var r = run_encoded(encode(SteaneBuilder().build(3), c), 50)
    assert_equal(r.probability("01"), 1.0)


def test_kraus_noise_next_to_a_t_gate() raises:
    """The state-vector path skipped Kraus channels without a word."""
    for with_t in [True, False]:
        var c = Circuit(1, 1)
        c.h(0)
        if with_t:
            c.t(0)
        c.apply_channel(amplitude_damping(1.0), 0)
        c.measure(0, 0)
        assert_equal(reference_counts(c, 200).probability("0"), 1.0)


def test_conditioned_injection_is_refused() raises:
    """`logical_to_circuit` dropped the condition."""
    var lp = LogicalProgram("p")
    var q = lp.alloc()
    lp.num_clbits = 1
    var m = lp.prep_t()
    lp.inject_t(q, m)
    lp.c_if(0, 1)
    var err = String()
    try:
        lp.validate()
    except e:
        err = String(e)
    expect_code("QM-E726", err)


# ---------------------------------------------------------------------------
# Record-only measurements (clbit -1) in the exchange formats
# ---------------------------------------------------------------------------
def test_record_only_measurement_is_exported() raises:
    """OpenQASM had `c[-1] = measure`, JSON could not be read back, Pauli-based form made it a rotation."""
    var c = Circuit(2, 1)
    c.x(0)
    c.measure(0, -1)
    c.measure(1, 0)
    var text = to_qasm(c)
    assert_true("-1" not in text, text)
    assert_equal(parse_qasm(text).num_measurements, 2)
    var back = circuit_from_json(parse_json(circuit_to_json(c)))
    assert_equal(back.ops[1].clbit, -1)
    assert_equal(back.num_clbits, 1)
    var err = String()
    try:
        _ = to_pbc(c)
    except e:
        err = String(e)
    expect_code("QM-E623", err)


def test_estimate_on_the_stabilizer_device() raises:
    """The plan put a 50-qubit Clifford estimate there, and the state vector then refused it."""
    var c = Circuit(50)
    c.h(0)
    for q in range(49):
        c.cx(q, q + 1)
    var h = PauliSum()
    h.add(2.0, 0, (UInt64(1) << 49) | 1)
    h.add(1.0, (UInt64(1) << 50) - 1, 0)
    h.add(1.0, 0, 1)
    var w = Workflow()
    _ = w.add_estimate("ghz", c, h)
    var r = w.run([Device.cpu(), Device.stabilizer()])
    assert_true(r[0].ok, r[0].error)
    assert_almost_equal(r[0].expectation, 3.0, atol=1e-12)


def main() raises:
    test_mpf_with_a_zero_coefficient()
    test_ground_state_in_small_units()
    test_recovery_checks_its_sector()
    test_qaoa_with_negative_weights()
    test_svm_needs_two_classes()
    test_maxcut_past_64_nodes()
    test_iqp_generator_with_a_repeated_qubit()
    test_cvar_does_not_depend_on_the_last_call()
    test_spsa_from_a_flat_start()
    test_parameter_lists_are_checked()
    test_calibration_without_durations()
    test_calibration_values_are_checked()
    test_impossible_noise_probabilities()
    test_error_rate_when_a_bit_is_reused()
    test_encode_a_record_only_measurement()
    test_kraus_noise_next_to_a_t_gate()
    test_conditioned_injection_is_refused()
    test_record_only_measurement_is_exported()
    test_estimate_on_the_stabilizer_device()
    print("test_defect_regressions_2: OK")
