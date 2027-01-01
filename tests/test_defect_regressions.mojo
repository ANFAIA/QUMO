"""Defects found by comparing QUMO with independent references (bench/crosscheck/fuzz.py).

Each test failed before its fix. They cover cases that returned a wrong number
without an error, which the tests of each module did not reach.
"""

from std.math import pi, exp
from std.collections import Dict
from std.testing import assert_equal, assert_true, assert_almost_equal
from qumo.ir.circuit import Circuit, Instruction
from qumo.ir.gates import Op, op_arity, op_num_params, op_name
from qumo.ir.mc import append_mcx, controlled_by
from qumo.ir.qasm_parser import parse_qasm
from qumo.device.target import Target
from qumo.sim.runner import evolve, sample
from qumo.algorithms.library import qpe
from qumo.noise.characterization import (
    NoiseModel, ReadoutCalibration, apply_noise_model, mitigate_counts, thermal_pauli_channel,
)
from qumo.noise.emulate import active_qubits, emulate
from qumo.noise.mthree import mitigate_counts_m3


def expect_code(code: String, err: String) raises:
    assert_true(err.startswith(code), "expected " + code + ", got '" + err + "'")


def validate_error(c: Circuit) -> String:
    try:
        c.validate()
    except e:
        return String(e)
    return "no error"


# ---------------------------------------------------------------------------
# Circuit.validate
# ---------------------------------------------------------------------------
def test_unknown_opcodes_are_refused() raises:
    """They were skipped by every simulator, so the circuit ran as if the gate were not there."""
    for k in [-1, 34, 39, 43, 49, Op.NUM_OPS, 1000]:
        var c = Circuit(2, 2)
        c.append(Instruction.make(k, 0))
        expect_code("QM-E006", validate_error(c))
    for k in range(Op.NUM_OPS):
        if op_name(k) == "unknown":
            var c = Circuit(1)
            c.append(Instruction.make(k, 0))
            expect_code("QM-E006", validate_error(c))


def test_measurement_clbit_is_checked() raises:
    """A clbit past the register gave the counts of another register."""
    for b in [5, -2]:
        var c = Circuit(1, 1)
        c.x(0)
        var g = Instruction.make(Op.MEASURE, 0, 0)
        g.clbit = b
        c.append(g)
        c.num_measurements = 1
        expect_code("QM-E003", validate_error(c))
        try:
            _ = sample(c, 10, 1)
            raise Error("sampled")
        except e:
            expect_code("QM-E003", String(e))


def test_record_only_measurement_survives_compose() raises:
    """clbit -1 keeps the outcome in the record; compose with an offset moved it into a clbit."""
    var sub = Circuit(1)
    sub.measure(0, -1)
    var c = Circuit(1, 2)
    c.compose(sub, 0, 1)
    assert_equal(c.ops[0].clbit, -1)
    c.validate()


def test_side_table_indices_are_checked() raises:
    var kinds: List[Int] = [Op.KRAUS1, Op.KRAUS2, Op.PAULI_CHANNEL_2]
    for k in kinds:
        var c = Circuit(2)
        c.add(k, 0, 1, p0=Float64(3))
        expect_code("QM-E006", validate_error(c))
    var e = Circuit(2)
    e.add(Op.CORRELATED_ERROR, 4, 2, 0, p0=0.1)
    expect_code("QM-E006", validate_error(e))
    var cond = Circuit(1, 1)
    cond.x(0)
    cond.c_if_register([0], [1])
    cond.ops[0].cond_reg = 7
    expect_code("QM-E006", validate_error(cond))
    var second = Circuit(1, 2)
    second.x(0)
    second.c_if_register([0, 1], [1, 1])
    second.num_clbits = 1
    expect_code("QM-E003", validate_error(second))
    var other = Circuit(1)
    var th = other.parameter("t")
    var sym = Circuit(1)
    sym.rx(th, 0)
    expect_code("QM-E006", validate_error(sym))
    var empty = Circuit(1, 1)
    try:
        empty.c_if_register([0], [1])
        raise Error("accepted")
    except e2:
        expect_code("QM-E004", String(e2))


# ---------------------------------------------------------------------------
# Controlled gates
# ---------------------------------------------------------------------------
def test_clean_mode_needs_clean_ancillas() raises:
    """`clean = False` was ignored: with the ancilla in |1> the target was not flipped."""
    var cs: List[Int] = [0, 1, 2, 3]
    var c = Circuit(6)
    try:
        append_mcx(c, cs, 4, [5], "clean")
        raise Error("accepted")
    except e:
        expect_code("QM-E206", String(e))
    append_mcx(c, cs, 4, [5], "clean", True)
    assert_true(len(c.ops) > 0)


def check_controlled(sub: Circuit, cc: Circuit, label: String) raises:
    """`cc` is `sub` with qubit n as control: exact, with the global phase."""
    var n = sub.num_qubits
    var size = 1 << n
    for on in range(2):
        var pre = Circuit(n + 1)
        for q in range(n):
            pre.u(0.5 + 0.3 * Float64(q), 0.2, 0.9 * Float64(q), q)
        var want_c = pre.copy()
        if on == 1:
            pre.x(n)
            want_c.x(n)
            want_c.compose(sub)
        pre.compose(cc)
        var got = evolve(pre)
        var want = evolve(want_c)
        for i in range(2 * size):
            assert_true(abs(got.re[i] - want.re[i]) + abs(got.im[i] - want.im[i]) < 1e-12, label)


def test_every_gate_can_be_controlled() raises:
    """qpe refused 12 of the 34 gates; here both functors, exact for each gate they take."""
    for k in range(Op.CCZ + 1):
        var n = op_arity(k)
        var c = Circuit(3)
        c.add(k, 0, 1 if n > 1 else -1, 2 if n > 2 else -1, 0.7, 0.4, 1.3)
        c.global_phase = 0.3
        check_controlled(c, controlled_by(c, [3]), "controlled_by " + op_name(k))
        try:
            check_controlled(c, c.controlled(3), "controlled " + op_name(k))
        except e:
            expect_code("QM-E202", String(e))


def two_qubit_gates(c: Circuit) -> Int:
    var n = 0
    for g in c.ops:
        if g.kind >= Op.CX and g.kind <= Op.RZZ:
            n += 1
    return n


def test_controlled_gate_cost() raises:
    var crz = Circuit(2)
    crz.crz(0.7, 0, 1)
    assert_equal(two_qubit_gates(crz.controlled(2)), 4)
    assert_equal(two_qubit_gates(controlled_by(crz, [2])), 4)
    var cp = Circuit(2)
    cp.cp(0.7, 0, 1)
    assert_equal(two_qubit_gates(cp.controlled(2)), 6)
    var u = Circuit(1)
    u.u(0.7, 0.4, 1.3, 0)
    assert_equal(two_qubit_gates(controlled_by(u, [1])), 2)


def test_qpe_of_an_iswap() raises:
    """(|01> + |10>)/sqrt2 is an eigenstate of iswap with eigenvalue i: phase 1/4."""
    var u = Circuit(2)
    u.iswap(0, 1)
    var prep = Circuit(2)
    prep.h(0)
    prep.cx(0, 1)
    prep.x(1)
    var r = sample(qpe(u, 3, prep^, True), 100, 3)
    assert_equal(r.counts["010"], 100)


# ---------------------------------------------------------------------------
# Noise model
# ---------------------------------------------------------------------------
def relaxation_model() raises -> NoiseModel:
    """T1 = T2 = 100, measurement 10, gates of zero duration, no other error."""
    return NoiseModel.uniform(2, 100.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0)


def channels_on(c: Circuit, q: Int) -> Float64:
    """Total X + Y + Z probability of the channels on qubit q."""
    var t = 0.0
    for g in c.ops:
        if g.kind == Op.PAULI_CHANNEL_1 and g.q0 == q:
            t += g.p0.value() + g.p1.value() + g.p2.value()
    return t


def test_idle_noise_at_a_barrier() raises:
    """Qubit 0 waits at the barrier while qubit 1 is measured."""
    var c = Circuit(2, 2)
    c.h(0)
    c.measure(1, 1)
    c.barrier()
    c.h(0)
    var m = relaxation_model()
    assert_almost_equal(channels_on(apply_noise_model(c, m), 0), thermal_pauli_channel(10.0, 100.0, 100.0).total(), atol=1e-15)
    m.idle_noise = False
    assert_equal(channels_on(apply_noise_model(c, m), 0), 0.0)


def test_idle_noise_before_feed_forward() raises:
    """The conditioned gate waits for the measurement, alone or through a register."""
    var want = thermal_pauli_channel(10.0, 100.0, 100.0).total()
    for register in [False, True]:
        var c = Circuit(2, 2)
        c.h(0)
        c.measure(1, 1)
        c.x(0)
        if register:
            c.c_if_register([0, 1], [0, 1])
        else:
            c.c_if(1, 1)
        assert_almost_equal(channels_on(apply_noise_model(c, relaxation_model()), 0), want, atol=1e-15)


def test_ground_state_does_not_relax() raises:
    """A qubit in |0> stays there: no channel before its first gate or after a reset."""
    var c = Circuit(2, 2)
    c.measure(1, 1)
    c.barrier()
    c.h(0)
    c.reset(0)
    c.measure(1, 1)
    c.barrier()
    c.h(0)
    assert_equal(channels_on(apply_noise_model(c, relaxation_model()), 0), 0.0)


def test_duration_includes_feed_forward() raises:
    var t = Target.superconducting_grid(1, 2)
    var c = Circuit(2, 1)
    c.measure(1, 0)
    c.x(0)
    var parallel = t.estimate_duration_ns(c)
    c.c_if(0, 1)
    assert_almost_equal(t.estimate_duration_ns(c), parallel + t.duration_ns[Op.X], atol=1e-9)


def test_emulate_with_a_correlated_error() raises:
    """It failed with "uses qubit -1" when nothing else used the qubit."""
    var c = Circuit(3, 1)
    c.correlated_error(1.0, [0, 2], [1, 1])
    c.measure(0, 0)
    var used = active_qubits(c)
    assert_equal(len(used), 2)
    assert_equal(used[1], 2)
    var r = emulate(c, Target.superconducting_grid(1, 3), 200, 5)
    assert_true(r.counts["1"] > 150)


# ---------------------------------------------------------------------------
# Readout mitigation
# ---------------------------------------------------------------------------
def test_readout_mitigation_refuses_bad_rates() raises:
    """M3 returned NaN for a singular matrix and accepted rates such as -0.2 and 2."""
    var counts = Dict[String, Int]()
    counts["0"] = 60
    counts["1"] = 40
    for p in [(0.5, 0.5), (-0.2, 0.1), (0.1, 2.0), (1.0, 0.0), (Float64.MAX * 10.0 * 0.0, 0.1)]:
        var cal = ReadoutCalibration(1)
        cal.p01[0] = p[0]
        cal.p10[0] = p[1]
        for dense in [False, True]:
            try:
                _ = mitigate_counts(counts, cal) if dense else mitigate_counts_m3(counts, cal)
                raise Error("accepted " + String(p[0]))
            except e:
                expect_code("QM-E709", String(e))


def test_m3_with_zero_diagonal() raises:
    """Readout that always flips (p01 = p10 = 1) is invertible; the diagonal of A is 0."""
    var counts = Dict[String, Int]()
    counts["00"] = 10
    counts["01"] = 20
    counts["10"] = 30
    counts["11"] = 40
    var rates: List[Float64] = [1.0, 0.97]
    for r in rates:
        var cal = ReadoutCalibration(2)
        for q in range(2):
            cal.p01[q] = r
            cal.p10[q] = 1.0
        var a = mitigate_counts(counts, cal)
        var b = mitigate_counts_m3(counts, cal)
        for kv in a.items():
            assert_almost_equal(b[kv.key], kv.value, atol=1e-10)


# ---------------------------------------------------------------------------
# OpenQASM
# ---------------------------------------------------------------------------
def test_ceiling() raises:
    """The OpenQASM 3 name; only `ceil` was known."""
    for name in ["ceiling", "ceil"]:
        var c = parse_qasm("OPENQASM 3.0; include \"stdgates.inc\"; qubit q; rz(" + name + "(1.2)) q;")
        assert_equal(c.ops[0].p0.value(), 2.0)


def main() raises:
    test_unknown_opcodes_are_refused()
    test_measurement_clbit_is_checked()
    test_record_only_measurement_survives_compose()
    test_side_table_indices_are_checked()
    test_clean_mode_needs_clean_ancillas()
    test_every_gate_can_be_controlled()
    test_controlled_gate_cost()
    test_qpe_of_an_iswap()
    test_idle_noise_at_a_barrier()
    test_idle_noise_before_feed_forward()
    test_ground_state_does_not_relax()
    test_duration_includes_feed_forward()
    test_emulate_with_a_correlated_error()
    test_readout_mitigation_refuses_bad_rates()
    test_m3_with_zero_diagonal()
    test_ceiling()
    print("test_defect_regressions: OK")
