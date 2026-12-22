"""Tests for qumo.ir.qasm: OpenQASM 2/3 parsing, emission, round trips, errors."""

from std.math import pi, sqrt, cos, sin
from std.time import perf_counter_ns
from std.testing import assert_equal, assert_true, assert_false, assert_almost_equal

from qumo.ir.circuit import Circuit
from qumo.ir.gates import Op, op_name, op_num_params, op_arity
from qumo.ir.param import Param
from qumo.ir.kraus import amplitude_damping
from qumo.ir.qasm2 import qasm2_gate_definition, qasm2_gate_name
from qumo.ir.qasm import parse_qasm, parse_qasm_program, parse_qasm_with_warnings, to_qasm, format_angle, tokenize_qasm
from qumo.sim.statevector import StateVector
from qumo.sim.runner import evolve, sample


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sv_max_diff(a: StateVector, b: StateVector) -> Float64:
    if a.num_qubits != b.num_qubits:
        return 1e9
    var m = 0.0
    for i in range(a.size()):
        m = max(m, abs(a.re[i] - b.re[i]))
        m = max(m, abs(a.im[i] - b.im[i]))
    return m


def assert_same_state(a: Circuit, b: Circuit, tol: Float64 = 1e-10, params: List[Float64] = List[Float64]()) raises:
    var sa = evolve(a, params)
    var sb = evolve(b, params)
    var d = sv_max_diff(sa, sb)
    if d > tol:
        print("--- A ---")
        print(a)
        print("--- B ---")
        print(b)
        raise Error("statevectors differ by " + String(d))


def assert_same_up_to_phase(a: Circuit, b: Circuit) raises:
    var sa = evolve(a)
    var sb = evolve(b)
    assert_almost_equal(sa.fidelity(sb), 1.0, atol=1e-10)


def prep(n: Int) -> String:
    """QASM snippet preparing a generic entangled state on q[0..n-1]."""
    var s = String()
    for q in range(n):
        s += "ry(" + String(0.3 + 0.41 * Float64(q)) + ") q[" + String(q) + "];\n"
        s += "rz(" + String(0.7 - 0.23 * Float64(q)) + ") q[" + String(q) + "];\n"
    for q in range(n - 1):
        s += "cx q[" + String(q) + "], q[" + String(q + 1) + "];\n"
    for q in range(n):
        s += "rx(" + String(0.11 * Float64(q + 1)) + ") q[" + String(q) + "];\n"
    return s^


def head(n: Int) -> String:
    return "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[" + String(n) + "] q;\n" + prep(n)


def expect_error(src: String, code: String, loc: String = "") raises:
    try:
        _ = parse_qasm(src)
    except e:
        var s = String(e)
        if not s.startswith(code):
            raise Error("expected " + code + " got:\n" + s)
        if loc.byte_length() > 0 and s.find(loc) < 0:
            raise Error("expected location '" + loc + "' in:\n" + s)
        if s.find("Hint: ") < 0:
            raise Error("missing hint in:\n" + s)
        return
    raise Error("expected error " + code + " for:\n" + src)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def test_bell_qasm2_qasm3() raises:
    var q3 = parse_qasm("""
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
""")
    var q2 = parse_qasm("""
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
CX q[0],q[1];
measure q -> c;
""")
    assert_equal(q3.num_qubits, 2)
    assert_equal(q3.num_clbits, 2)
    assert_equal(q3.num_measurements, 2)
    assert_equal(q2.num_measurements, 2)
    assert_same_state(q3, q2)
    var sv = evolve(q3)
    assert_almost_equal(sv.re[0], 1 / sqrt(2.0))
    assert_almost_equal(sv.re[3], 1 / sqrt(2.0))
    var r = sample(q2, 1000, seed=3)
    assert_equal(r.counts.get("01", 0) + r.counts.get("10", 0), 0)
    # c[i] = measure q[j] form and measure -> form agree on clbits
    var m = parse_qasm("qubit[2] q; bit[2] c; x q[1]; c[0] = measure q[1]; measure q[0] -> c[1];")
    var rm = sample(m, 10, seed=1)
    assert_equal(rm.counts.get("01", 0), 10)


def test_registers_and_broadcast() raises:
    var c = parse_qasm("""
OPENQASM 2.0;
include "qelib1.inc";
qreg a[2];
qreg b[3];
creg ca[2];
creg cb[3];
h a;            // broadcast
cx a[1], b[0];  /* flattened: 1 -> 2 */
cx a[0], b;     // single control, register target
x b[0:1];
measure a -> ca;
measure b -> cb;
""")
    assert_equal(c.num_qubits, 5)
    assert_equal(c.num_clbits, 5)
    assert_equal(c.count(Op.H), 2)
    assert_equal(c.count(Op.CX), 4)
    assert_equal(c.ops[2].q0, 1)
    assert_equal(c.ops[2].q1, 2)
    assert_equal(c.ops[3].q0, 0)
    assert_equal(c.ops[5].q1, 4)
    assert_equal(c.count(Op.X), 2)
    assert_equal(c.ops[len(c.ops) - 1].clbit, 4)
    # negative index and index sets
    var d = parse_qasm("qubit[4] q; x q[-1]; h q[{0, 2}];")
    assert_equal(d.ops[0].q0, 3)
    assert_equal(d.ops[2].q0, 2)
    # hardware qubits
    var hw = parse_qasm("OPENQASM 3; h $0; cx $0, $2;")
    assert_equal(hw.num_qubits, 3)


def test_slice_bounds() raises:
    # negative bounds count from the end, both ends inclusive
    var a = parse_qasm("qubit[4] q; h q[0:-1];")
    assert_equal(a.count(Op.H), 4, "q[0:-1] is the whole register")
    for k in range(4):
        assert_equal(a.ops[k].q0, k)
    var b = parse_qasm("qubit[4] q; x q[-3:-1];")
    assert_equal(b.count(Op.X), 3)
    assert_equal(b.ops[0].q0, 1)
    assert_equal(b.ops[2].q0, 3)
    var c = parse_qasm("qubit[6] q; x q[0:2:5];")  # step 2: 0, 2, 4
    assert_equal(c.count(Op.X), 3)
    assert_equal(c.ops[2].q0, 4)
    var d = parse_qasm("qubit[4] q; x q[3:-1:0];")  # negative step counts down
    assert_equal(d.count(Op.X), 4)
    assert_equal(d.ops[0].q0, 3)
    assert_equal(d.ops[3].q0, 0)
    # a range that selects nothing is an error, not a crash
    expect_error("qubit[4] q; h q[2:1];", "QM-E521", "1:")
    expect_error("qubit[4] q; cx q[2:1], q[0];", "QM-E521")
    expect_error("qubit[4] q; bit[4] c; measure q[2:1] -> c[0];", "QM-E521")
    expect_error("qubit[4] q; bit[4] c; measure q[0] -> c[3:2];", "QM-E521")
    expect_error("qubit[4] q; reset q[2:1];", "QM-E521")
    expect_error("qubit[4] q; barrier q[2:1];", "QM-E521")
    expect_error("qubit[4] q; h q[0:4];", "QM-E521")
    print("  slice bounds")


def test_aliases_and_params() raises:
    var src = head(3) + """
cnot q[0], q[1];
toffoli q[0], q[1], q[2];
phase(pi/4) q[0];
cphase(-pi/8) q[0], q[2];
cu1(0.25) q[1], q[2];
u1(τ/8) q[1];
u3(0.1, 0.2, 0.3) q[0];
u2(0.4, 0.5) q[1];
U(1, 2, 3) q[2];
id q[0];
i q[1];
sx q[2];
sxdg q[2];
rzz(2*pi/3) q[0], q[2];
fredkin q[2], q[0], q[1];
cu3(0.3, 0.2, 0.1) q[0], q[1];
csx q[1], q[2];
cu(0.3, 0.2, 0.1, 0.4) q[2], q[0];
rx(π) q[0];
ry(euler) q[1];
rz(sin(0.5) + cos(pi) * sqrt(2) - 3 ** 2 / 4 + (1 - 2)) q[2];
"""
    var c = parse_qasm(src)
    var want = parse_qasm(head(3))
    want.cx(0, 1)
    want.ccx(0, 1, 2)
    want.p(pi / 4, 0)
    want.cp(-pi / 8, 0, 2)
    want.cp(0.25, 1, 2)
    want.p(2 * pi / 8, 1)
    want.u(0.1, 0.2, 0.3, 0)
    want.u(pi / 2, 0.4, 0.5, 1)
    want.u(1.0, 2.0, 3.0, 2)
    want.id(0)
    want.id(1)
    want.sx(2)
    want.sxdg(2)
    want.rzz(2 * pi / 3, 0, 2)
    want.cswap(2, 0, 1)
    var cu3 = Circuit(3)
    cu3.u(0.3, 0.2, 0.1, 1)
    want.compose(cu3.controlled(0))
    var csx = Circuit(3)
    csx.sx(2)
    want.compose(csx.controlled(1))
    want.p(0.4, 2)
    var cu = Circuit(3)
    cu.u(0.3, 0.2, 0.1, 0)
    want.compose(cu.controlled(2))
    want.rx(pi, 0)
    want.ry(2.718281828459045, 1)
    want.rz(sin(0.5) + cos(pi) * sqrt(2.0) - 9.0 / 4.0 - 1.0, 2)
    assert_same_state(c, want)


def test_input_params() raises:
    var src = """
OPENQASM 3.0;
include "stdgates.inc";
input float theta;
input angle[32] phi;
const float half = 0.5;
qubit[2] q;
rx(theta) q[0];
ry(2*theta + pi/2) q[1];
rz(-theta/2 - half) q[0];
cp(phi * 3) q[0], q[1];
rzz(-(phi - 1)) q[0], q[1];
"""
    var c = parse_qasm(src)
    assert_equal(c.num_params(), 2)
    assert_equal(c.param_names[0], "theta")
    assert_equal(c.param_names[1], "phi")
    assert_true(c.ops[1].p0 == Param(pi / 2, 0, 2.0))
    assert_true(c.ops[2].p0 == Param(-0.5, 0, -0.5))
    assert_true(c.ops[3].p0 == Param(0.0, 1, 3.0))
    assert_true(c.ops[4].p0 == Param(1.0, 1, -1.0))
    var vals: List[Float64] = [0.37, -1.21]
    var want = Circuit(2)
    want.rx(0.37, 0)
    want.ry(2 * 0.37 + pi / 2, 1)
    want.rz(-0.37 / 2 - 0.5, 0)
    want.cp(-1.21 * 3, 0, 1)
    want.rzz(-(-1.21 - 1), 0, 1)
    var bound = c.bind(vals)
    assert_same_state(bound, want, 1e-12)
    # symbolic params survive emission
    var text = to_qasm(c)
    assert_true(text.find("input float[64] theta;") >= 0)
    assert_true(text.find("ry(2*theta + pi/2) q[1];") >= 0, text)
    var back = parse_qasm(text)
    assert_same_state(back, c, 0.0, vals)


def test_gate_defs_and_modifiers() raises:
    var src = head(3) + """
gate rot(a, b) t { rz(a) t; ry(b/2) t; }
gate ent(th) x, y { h x; cx x, y; rot(th, 2*th) y; }
ent(0.3) q[0], q[2];
inv @ ent(0.3) q[1], q[0];
ctrl @ x q[0], q[1];
ctrl @ ctrl @ x q[0], q[1], q[2];
ctrl(2) @ x q[2], q[1], q[0];
inv @ s q[1];
pow(2) @ s q[2];
pow(-1) @ t q[2];
negctrl @ x q[0], q[1];
ctrl @ rz(0.4) q[2], q[0];
ctrl @ rot(0.2, 0.6) q[1], q[2];
inv @ ctrl @ U(0.5, 0.1, -0.2) q[0], q[2];
ctrl @ gphase(0.7) q[1];
"""
    var c = parse_qasm(src)
    var want = parse_qasm(head(3))
    # ent(0.3) q0,q2
    var ent = Circuit(3)
    ent.h(0)
    ent.cx(0, 2)
    ent.rz(0.3, 2)
    ent.ry(0.3, 2)
    want.compose(ent)
    var ent2 = Circuit(3)
    ent2.h(1)
    ent2.cx(1, 0)
    ent2.rz(0.3, 0)
    ent2.ry(0.3, 0)
    want.compose(ent2.inverse())
    want.cx(0, 1)
    want.ccx(0, 1, 2)
    want.ccx(2, 1, 0)
    want.sdg(1)
    want.z(2)
    want.tdg(2)
    want.x(0)
    want.cx(0, 1)
    want.x(0)
    want.crz(0.4, 2, 0)
    var rot = Circuit(3)
    rot.rz(0.2, 2)
    rot.ry(0.3, 2)
    want.compose(rot.controlled(1))
    var cu = Circuit(3)
    cu.u(0.5, 0.1, -0.2, 2)
    want.compose(cu.controlled(0).inverse())
    want.p(0.7, 1)
    assert_same_state(c, want, 1e-10)
    # definition of a native gate is a declaration (exact native semantics)
    var d = parse_qasm("qubit[2] q; gate rzz(t) a, b { cx a, b; rz(t) b; cx a, b; } rzz(0.3) q[0], q[1];")
    assert_equal(len(d.ops), 1)
    assert_equal(d.ops[0].kind, Op.RZZ)
    # user gate with symbolic parameter
    var e = parse_qasm("input float t; qubit[1] q; gate g(a) x { rx(a/2) x; rz(-a) x; } g(2*t + 1) q[0];")
    assert_true(e.ops[0].p0 == Param(0.5, 0, 1.0))
    assert_true(e.ops[1].p0 == Param(-1.0, 0, -2.0))


def test_for_loops_and_consts() raises:
    var c = parse_qasm("""
OPENQASM 3.0;
include "stdgates.inc";
const int n = 5;
qubit[n] q;
bit[n] c;
h q[0];
for uint i in [0:n-2] {
    cx q[i], q[i+1];
}
for i in {4, 2} x q[i];
for int k in [3:-1:1] { rz(k * pi / 8) q[k]; }
for uint j in [1:0] { h q[0]; }  // empty
c = measure q;
""")
    assert_equal(c.num_qubits, 5)
    assert_equal(c.count(Op.CX), 4)
    assert_equal(c.ops[4].q0, 3)
    assert_equal(c.ops[4].q1, 4)
    assert_equal(c.count(Op.X), 2)
    assert_equal(c.ops[5].q0, 4)
    assert_equal(c.count(Op.RZ), 3)
    assert_equal(c.ops[7].q0, 3)
    assert_equal(c.ops[7].p0.value(), 3 * pi / 8)
    assert_equal(c.count(Op.H), 1)


def test_feed_forward() raises:
    var tele3 = parse_qasm("""
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;
ry(1.1) q[0];
h q[1];
cx q[1], q[2];
cx q[0], q[1];
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];
if (c[1] == 1) x q[2];
if (c[0]) { z q[2]; }
c[2] = measure q[2];
""")
    var tele2 = parse_qasm("""
OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c0[1];
creg c1[1];
creg c2[1];
ry(1.1) q[0];
h q[1];
cx q[1],q[2];
cx q[0],q[1];
h q[0];
measure q[0] -> c0[0];
measure q[1] -> c1[0];
if(c1==1) x q[2];
if(c0==1) z q[2];
measure q[2] -> c2[0];
""")
    assert_true(tele3.is_dynamic())
    assert_equal(tele3.ops[7].cond, 1)
    assert_equal(tele3.ops[8].cond, 0)
    assert_equal(tele2.ops[7].cond, 1)
    var shots = 4000
    var r3 = sample(tele3, shots, seed=11)
    var r2 = sample(tele2, shots, seed=11)
    # P(q2 = 1) = sin^2(1.1/2)
    var p1 = sin(0.55) * sin(0.55)
    var n3 = 0
    var n2 = 0
    for kv in r3.counts.items():
        if Int(kv.key.as_bytes()[0]) == ord("1"):
            n3 += kv.value
    for kv in r2.counts.items():
        if Int(kv.key.as_bytes()[0]) == ord("1"):
            n2 += kv.value
    assert_true(abs(Float64(n3) / Float64(shots) - p1) < 0.03)
    assert_equal(n2, n3)  # same seed, same trajectories
    # else branch and negation
    var e = parse_qasm("qubit[2] q; bit[1] c; c[0] = measure q[0]; if (!c[0]) { x q[1]; } else { h q[1]; }")
    assert_equal(e.ops[1].cond_val, 0)
    assert_equal(e.ops[2].cond_val, 1)
    var t = to_qasm(tele3)
    assert_true(t.find("if (c[1] == 1) x q[2];") >= 0)
    assert_equal(len(parse_qasm(t).ops), len(tele3.ops))


def test_pragmas_roundtrip() raises:
    var c = Circuit(3)
    c.h(0)
    c.depolarize1(0.01, 0)
    c.cx(0, 1)
    c.depolarize2(0.02, 0, 1)
    c.x_error(0.1, 2)
    c.pauli_channel_1(0.01, 0.02, 0.03, 1)
    c.tick()
    c.measure(0, 0)
    c.measure(1, 1)
    c.measure(2, 2)
    var recs: List[Int] = [0, 1]
    c.detector(recs)
    var o: List[Int] = [2]
    c.observable(0, o)
    c.reset(2)
    c.barrier()
    var text = to_qasm(c)
    assert_true(text.find("#pragma qumo depolarize1(0.01) q[0];") >= 0, text)
    assert_true(text.find("#pragma qumo detector 0, 1") >= 0, text)
    assert_true(text.find("#pragma qumo observable(0) 2") >= 0, text)
    var back = parse_qasm(text)
    assert_equal(len(back.ops), len(c.ops))
    for i in range(len(c.ops)):
        assert_equal(back.ops[i].kind, c.ops[i].kind)
    assert_equal(back.num_detectors, 1)
    assert_equal(back.num_observables, 1)
    assert_equal(back.records[0], 0)
    assert_equal(back.records[2], 2)
    assert_equal(to_qasm(back), text)
    # `pragma` without '#', non-qumo pragmas and annotations ignored
    var p = parse_qasm("qubit[1] q;\npragma qumo x_error(0.5) q[0];\n#pragma braket noise\n@reversible\nh q[0];\n")
    assert_equal(len(p.ops), 2)
    assert_equal(p.ops[0].kind, Op.X_ERROR)


def random_circuit(n: Int, depth: Int, seed: Int) -> Circuit:
    var c = Circuit(n)
    var th = c.parameter("theta[0]")
    var ph = c.parameter("phi")
    var s = seed
    for _ in range(depth):
        for k in range(Op.CCZ + 1):
            s = (s * 1103515245 + 12345) % 2147483648
            var a = s % n
            var b = (a + 1 + (s // 7) % (n - 1)) % n
            var d = 0
            for cand in range(n):
                if cand != a and cand != b:
                    d = cand
                    break
            var ang = Float64(s % 1000) / 137.0 - 3.0
            var p0 = Param(ang)
            if k % 5 == 0:
                p0 = th * 0.5 + ang
            elif k % 7 == 0:
                p0 = -ph
            c.add(k, a, b if op_arity(k) >= 2 else -1, d if op_arity(k) >= 3 else -1, p0, Param(ang * 0.3), Param(-ang))
    c.global_phase = 0.125
    return c^


def test_roundtrip_all_gates() raises:
    var c = random_circuit(4, 3, 42)
    var vals: List[Float64] = [0.77, -0.31]
    var text = to_qasm(c)
    var back = parse_qasm(text)
    assert_equal(back.param_names[0], "theta[0]")  # restored via #pragma qumo param
    assert_equal(len(back.ops), len(c.ops))
    assert_same_state(back, c, 0.0, vals)  # bit-exact
    assert_equal(to_qasm(back), text)  # canonical form is a fixed point
    # parameter values identical
    for i in range(len(c.ops)):
        assert_true(back.ops[i].p0 == c.ops[i].p0 or op_num_params(c.ops[i].kind) == 0)
    # pretty angles
    assert_equal(format_angle(pi / 2), "pi/2")
    assert_equal(format_angle(-3 * pi / 4), "-3*pi/4")
    assert_equal(format_angle(2 * pi), "2*pi")
    assert_equal(format_angle(0.1), "0.1")
    assert_equal(format_angle(1e300), "1e+300")
    assert_equal(format_angle(-7.0), "-7")
    assert_equal(format_angle(Float64(0.0) / Float64(0.0)), "nan")


def test_emitted_definitions_are_exact() raises:
    """The `gate xyz {...}` blocks written for non-stdgates natives must equal
    the native unitaries exactly (other toolchains will use them)."""
    var natives: List[Int] = [Op.SXDG, Op.ISWAP, Op.ISWAPDG, Op.ECR, Op.RXX, Op.RYY, Op.RZZ, Op.CCZ]
    for k in natives:
        var c = Circuit(3)
        var nq = op_arity(k)
        if op_num_params(k) == 1:
            c.add(k, 0, 1 if nq > 1 else -1, 2 if nq > 2 else -1, Param(0.731))
        else:
            c.add(k, 0, 1 if nq > 1 else -1, 2 if nq > 2 else -1)
        var text = to_qasm(c)
        var name = op_name(k)
        # rename the definition and the call so the body is really used
        var renamed = text.replace("gate " + name + " ", "gate my_" + name + " ").replace("gate " + name + "(", "gate my_" + name + "(")
        renamed = renamed.replace("\n" + name + " ", "\nmy_" + name + " ").replace("\n" + name + "(", "\nmy_" + name + "(")
        if k == Op.ISWAPDG:
            renamed = renamed.replace("gate iswap ", "gate my_iswap ")
        var prep_c = parse_qasm(head(3))
        var lhs = prep_c.copy()
        lhs.compose(parse_qasm(renamed))
        var rhs = prep_c.copy()
        rhs.compose(c)
        var used_body = False
        var pc = parse_qasm(renamed)
        for g in pc.ops:
            if g.kind != k:
                used_body = True
        assert_true(used_body or k == Op.SXDG, "definition body not used for " + name)
        assert_same_state(lhs, rhs, 1e-12)


def _warned(w: List[String], code: String) -> Bool:
    for x in w:
        if x.find(code) >= 0:
            return True
    return False


def _call_text(k: Int, name: String) -> String:
    var s = name
    if op_num_params(k) == 1:
        s += "(0.731)"
    var args = String()
    for i in range(op_arity(k)):
        args += (", " if i > 0 else " ") + "q[" + String(i) + "]"
    return s + args + ";\n"


def test_native_shadow_definition() raises:
    """A `gate` definition named like a native gate is the native gate only when
    its body has that unitary; otherwise the definition is used, with QM-W056."""
    # a wrong body: the definition runs, not the native `h`
    var w = List[String]()
    var c = parse_qasm_with_warnings("OPENQASM 3.0;\nqubit[1] q;\ngate h a { x a; }\nh q[0];\n", w)
    assert_equal(len(c.ops), 1)
    assert_equal(c.ops[0].kind, Op.X, "wrong redefinition of h is inlined")
    assert_true(_warned(w, "QM-W056"), "wrong redefinition warns")
    # a wrong parametrised body
    w = List[String]()
    c = parse_qasm_with_warnings("OPENQASM 3.0;\nqubit[2] q;\ngate rzz(t) a, b { cx a, b; rz(2 * t) b; cx a, b; }\nrzz(0.5) q[0], q[1];\n", w)
    assert_equal(len(c.ops), 3)
    assert_equal(c.ops[0].kind, Op.CX, "wrong rzz is inlined")
    assert_true(_warned(w, "QM-W056"), "wrong rzz warns")
    # an earlier user gate in the body is part of the comparison: a correct y
    w = List[String]()
    c = parse_qasm_with_warnings("OPENQASM 3.0;\nqubit[1] q;\ngate foo a { y a; }\ngate y a { foo a; }\ny q[0];\n", w)
    assert_equal(c.ops[0].kind, Op.Y, "y through foo")
    assert_false(_warned(w, "QM-W056"), "y through foo is the native y")
    # a native that is not a unitary (noise) cannot be compared: the definition is used
    w = List[String]()
    c = parse_qasm_with_warnings("OPENQASM 3.0;\nqubit[1] q;\ngate depolarize1(p) a { rx(p) a; }\ndepolarize1(0.1) q[0];\n", w)
    assert_equal(c.ops[0].kind, Op.RX, "definition of a noise gate name is inlined")
    assert_true(_warned(w, "QM-W056"), "uncomparable definition warns")
    # equal up to global phase is still the native gate, silently
    w = List[String]()
    c = parse_qasm_with_warnings("OPENQASM 3.0;\nqubit[1] q;\ngate z a { rz(pi) a; }\nz q[0];\n", w)
    assert_equal(c.ops[0].kind, Op.Z, "rz(pi) is z up to phase")
    assert_false(_warned(w, "QM-W056"))
    # other gates defined in the file are not an excuse to skip the check
    w = List[String]()
    c = parse_qasm_with_warnings("OPENQASM 3.0;\nqubit[1] q;\ngate h a { h a; }\nh q[0];\n", w)
    assert_equal(c.ops[0].kind, Op.H, "gate h { h } is the native h")
    assert_false(_warned(w, "QM-W056"))

    # every definition QUMO writes maps back to its native opcode, silently
    var natives: List[Int] = [Op.SXDG, Op.ISWAP, Op.ISWAPDG, Op.ECR, Op.RXX, Op.RYY, Op.RZZ, Op.CCZ]
    for k in natives:
        var src = Circuit(3)
        var nq = op_arity(k)
        if op_num_params(k) == 1:
            src.add(k, 0, 1 if nq > 1 else -1, 2 if nq > 2 else -1, Param(0.731))
        else:
            src.add(k, 0, 1 if nq > 1 else -1, 2 if nq > 2 else -1)
        var text = to_qasm(src)
        assert_true(text.find("gate " + op_name(k)) >= 0, "definition emitted for " + op_name(k))
        w = List[String]()
        var back = parse_qasm_with_warnings(text, w)
        assert_equal(len(back.ops), 1, "one op back for " + op_name(k))
        assert_equal(back.ops[0].kind, k, "native opcode back for " + op_name(k))
        assert_false(_warned(w, "QM-W05"), "no warning for emitted " + op_name(k) + ": " + (w[0] if len(w) > 0 else ""))
        assert_equal(to_qasm(back), text, "round trip of " + op_name(k))

    # ... and every definition of the OpenQASM 2 exporter
    var checked = 0
    for k in range(Op.CCZ + 1):
        var d = qasm2_gate_definition(k)
        if d == "":
            continue
        var name = qasm2_gate_name(k)
        var src2 = "OPENQASM 2.0;\nqreg q[3];\n" + d + "\n" + _call_text(k, name)
        w = List[String]()
        var b2 = parse_qasm_with_warnings(src2, w)
        assert_equal(len(b2.ops), 1, "one op back for qasm2 " + name)
        assert_equal(b2.ops[0].kind, k, "native opcode back for qasm2 " + name)
        assert_false(_warned(w, "QM-W05"), "no warning for qasm2 " + name + ": " + (w[0] if len(w) > 0 else ""))
        checked += 1
    assert_true(checked >= 10, "the OpenQASM 2 definitions were checked")

    # a circuit with every gate the emitter defines round-trips unchanged
    var all = Circuit(3)
    for k in natives:
        var nq = op_arity(k)
        if op_num_params(k) == 1:
            all.add(k, 0, 1 if nq > 1 else -1, 2 if nq > 2 else -1, Param(0.731))
        else:
            all.add(k, 0, 1 if nq > 1 else -1, 2 if nq > 2 else -1)
    var all_text = to_qasm(all)
    var all_back = parse_qasm(all_text)
    assert_equal(len(all_back.ops), len(natives))
    for i in range(len(natives)):
        assert_equal(all_back.ops[i].kind, natives[i])
    assert_equal(to_qasm(all_back), all_text, "round trip with every emitted definition")
    print("  native-gate shadowing")


def test_unicode_and_comments() raises:
    var c = parse_qasm("""
// leading comment
OPENQASM 3.0; /* block
comment */ include "stdgates.inc";
input float θ;
qubit[1] q;
gate rr(φ, λ) a { rz(φ) a; rx(λ) a; }
rr(θ/2, π/4) q[0];   // trailing
""")
    assert_equal(c.param_names[0], "θ")
    assert_true(c.ops[0].p0 == Param(0.0, 0, 0.5))
    assert_equal(c.ops[1].p0.value(), pi / 4)
    var t = to_qasm(c)
    assert_true(t.find("input float[64] p;") >= 0 or t.find("#pragma qumo param") >= 0, t)
    var back = parse_qasm(t)
    assert_equal(back.param_names[0], "θ")


def test_real_world_dialects() raises:
    """Shapes emitted by Qiskit (qasm2/qasm3 exporters), Braket and LLMs."""
    var qk3 = parse_qasm("""
OPENQASM 3.0;
include "stdgates.inc";
input float[64] theta;
gate rzx_140(_gate_p_0) _gate_q_0, _gate_q_1 {
  h _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  rz(_gate_p_0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  h _gate_q_1;
}
bit[2] c;
qubit[2] q;
h q[0];
rzx_140(theta) q[0], q[1];
barrier q[0], q[1];
c[0] = measure q[0];
c[1] = measure q[1];
""")
    assert_equal(qk3.num_params(), 1)
    assert_equal(qk3.count(Op.CX), 2)
    assert_true(qk3.ops[3].p0 == Param.symbol(0))
    var qk2 = parse_qasm("""
OPENQASM 2.0;
include "qelib1.inc";
gate rzx(param0) q0,q1 { h q1; cx q0,q1; rz(param0) q1; cx q0,q1; h q1; }
gate ecr q0,q1 { rzx(pi/4) q0,q1; x q0; rzx(-pi/4) q0,q1; }
qreg q[2];
creg meas[2];
u(pi/2,0,pi) q[0];
ecr q[0],q[1];
measure q[0] -> meas[0];
measure q[1] -> meas[1];
""")
    assert_equal(qk2.count(Op.ECR), 1)  # native definition -> exact native gate
    var hw = parse_qasm("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nbit[2] c;\nrz(pi/2) $0;\nsx $0;\ncx $0, $1;\nc[0] = measure $0;\nc[1] = measure $1;\n")
    assert_equal(hw.num_qubits, 2)
    var bk = parse_qasm("OPENQASM 3.0;\n#pragma braket verbatim\nqubit[2] q;\nbit[2] b;\nh q[0];\ncnot q[0], q[1];\nb = measure q;\n")
    assert_equal(bk.num_measurements, 2)
    var llm = parse_qasm("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[3] q;\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\nbit[3] c = measure q;\n")
    assert_equal(llm.num_clbits, 3)
    assert_equal(llm.num_measurements, 3)
    assert_equal(llm.ops[5].clbit, 2)
    var singles = parse_qasm("qubit a; qubit b; bit m; h a; cx a, b; m = measure b;")
    assert_equal(singles.num_qubits, 2)
    assert_equal(singles.ops[2].q0, 1)


def test_errors() raises:
    expect_error("OPENQASM 3.0;\nqubit[2] q;\nhx q[0];\n", "QM-E510", "(line 3, col 1)")
    expect_error("qubit[2] q;\nrz q[0];", "QM-E511", "(line 2, col 1)")
    expect_error("qubit[2] q;\ncx q[0];", "QM-E512")
    expect_error("qubit[2] q;\n  cx q[0], q[0];", "QM-E513", "(line 2, col 3)")
    expect_error("qubit[2] a; qubit[3] b;\ncx a, b;", "QM-E514")
    expect_error("qubit[2] q;\nh r[0];", "QM-E520", "(line 2, col 3)")
    expect_error("qubit[2] q;\nh q[5];", "QM-E521")
    expect_error("qubit[2] q;\nqubit[3] q;", "QM-E522")
    expect_error("qubit[0] q;", "QM-E523")
    expect_error("input float t; qubit[2] q; h q[t];", "QM-E530")
    expect_error("input float a; input float b; qubit[1] q; rz(a*b) q[0];", "QM-E531")
    expect_error("input float a; input float b; qubit[1] q; rz(a+b) q[0];", "QM-E532")
    expect_error("qubit[1] q; rz(1/0) q[0];", "QM-E533")
    expect_error("qubit[1] q; rz(sinh(1)) q[0];", "QM-E534")
    expect_error("qubit[1] q; while (true) { h q[0]; }", "QM-E504")
    expect_error("def f() { }", "QM-E504")
    expect_error("qubit[2] q; bit[1] c; measure q -> c[0];", "QM-E540")
    expect_error("qubit[1] q; pow(0.5) @ x q[0];", "QM-E550")
    expect_error("qubit[1] q; gate g a { g a; } g q[0];", "QM-E551")
    expect_error("qubit[1] q;\n#pragma qumo detector 5\n", "QM-E560", "(line 2")
    expect_error("qubit[1] q; for uint i in [0:0:3] { h q[0]; }", "QM-E570")
    expect_error("qubit[1] q; h q[0]; ?", "QM-E501")
    expect_error("qubit[1] q; /* never closed", "QM-E502")
    expect_error("OPENQASM 4.0;", "QM-E503")
    expect_error("qubit[2] q;\nh q[0]\nx q[1];", "QM-E500", "(line 2, col 7)")
    # one symbolic angle has an affine phase and synthesises (see qumo.ir.mc);
    # two distinct symbols in phi + lambda do not
    expect_error("input float s; input float t; qubit[2] q;\nctrl @ U(0, s, t) q[0], q[1];", "QM-E202", "(line 2")
    var cu = parse_qasm("input float t; qubit[2] q; ry(0.4) q[0]; ctrl @ U(t, 0, 0) q[0], q[1];")
    var cry_ref = parse_qasm("input float t; qubit[2] q; ry(0.4) q[0]; cry(t) q[0], q[1];")
    var t_val: List[Float64] = [0.7]
    assert_same_state(cu, cry_ref, 1e-10, t_val)
    expect_error("qubit[1] q; gate g a { h a; }\ng(0.1) q[0];", "QM-E511")
    # caret snippet rendering
    try:
        _ = parse_qasm("qubit[2] q;\ncx q[0], q[7];")
    except e:
        var s = String(e)
        assert_true(s.find("(line 2, col 12)") >= 0 and s.find("\n 2 | cx q[0], q[7];\n   |            ^") >= 0, s)
    # the source line in a snippet is input: control and invisible characters are written as escapes,
    # and the caret is padded by their width so it still points at the token
    var raw = List[Byte]()
    for b in "qubit[2] q;\n/* ".as_bytes():
        raw.append(b)
    raw.append(Byte(0xFF))  # an invalid UTF-8 byte
    for b in ("\x1b" + chr(0x202E) + chr(0xE0041) + "\t*/ cx q[0], q[7];").as_bytes():
        raw.append(b)
    try:
        _ = parse_qasm(String(unsafe_from_utf8=Span(raw)))
        raise Error("expected an error")
    except e:
        var s = String(e)
        var lines = s.split("\n")
        assert_equal(len(lines), 3, s)
        var la = String(lines[1])
        var lb = String(lines[2])
        assert_true(la.startswith(" 2 | /* \\xff\\x1b\\u202e\\U000e0041\t*/ cx q[0], q[7];"), la)
        assert_true(la.find("\x1b") < 0 and la.find(chr(0x202E)) < 0 and la.find(chr(0xE0041)) < 0, la)
        assert_equal(lb.find("^"), la.find("q[7]") + 2, s)
        assert_true(lb.find("\t") > 0, lb)  # a tab stays a tab, so the caret lines up in a terminal too
    # a NUL byte is refused anywhere, comments included (CPython ends an error text at the first NUL)
    expect_error("qubit[1] q;\nx q[0]; // a\x00b\n", "QM-E501", "(line 2, col 13)")
    try:
        _ = parse_qasm("qubit[1] q;\nx q[0]; // a\x00b\n")
    except e:
        var s = String(e)
        assert_true(s.find("NUL byte in the source") >= 0 and s.find("\x00") < 0, s)
        assert_true(s.endswith(" 2 | x q[0]; // a\\x00b\n   |             ^~~~"), s)
    expect_error("qubit[1] q;\n#pragma qumo param t \"a\x00. Hint: FORGED\"\n", "QM-E501")
    # suggestions
    try:
        _ = parse_qasm("qubit[2] q; cnto q[0], q[1];")
    except e:
        assert_true(String(e).find("did you mean 'cnot'") >= 0, String(e))
    try:
        _ = parse_qasm("input float theta; qubit[1] q; rx(thetta) q[0];")
    except e:
        assert_true(String(e).find("did you mean 'theta'") >= 0, String(e))
    # warnings
    var w = List[String]()
    _ = parse_qasm_with_warnings("qubit[1] q; delay[100ns] q[0]; h q[0];", w)
    assert_equal(len(w), 1)
    assert_true(w[0].startswith("QM-W051"))


def test_speed() raises:
    var n = 20
    var src = String("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[20] q;\nbit[20] c;\n")
    var lines = 0
    for i in range(20000):
        var a = i % n
        var b = (i * 7 + 3) % n
        if a == b:
            b = (b + 1) % n
        src += "h q[" + String(a) + "];\n"
        src += "rz(0.123456789) q[" + String(b) + "];\n"
        src += "cx q[" + String(a) + "], q[" + String(b) + "];\n"
        src += "u3(pi/2, -pi/4, 0.5) q[" + String(a) + "];\n"
        src += "cp(-0.75) q[" + String(b) + "], q[" + String(a) + "];\n"
        lines += 5
    src += "c = measure q;\n"
    var t0 = perf_counter_ns()
    var c = parse_qasm(src)
    var t1 = perf_counter_ns()
    var text = to_qasm(c)
    var t2 = perf_counter_ns()
    assert_equal(len(c.ops), lines + 20)
    var mb = Float64(src.byte_length()) / 1e6
    var ps = Float64(t1 - t0) / 1e9
    print("  parse:", lines, "gates,", mb, "MB in", ps * 1e3, "ms ->", Float64(lines) / ps / 1e6, "Mgates/s;  emit:", Float64(t2 - t1) / 1e6, "ms,", text.byte_length(), "bytes")


def run_bits(src: String) raises -> String:
    """The single outcome of a deterministic program."""
    var r = sample(parse_qasm(src), 16, 3)
    assert_equal(len(r.counts), 1, "deterministic program")
    for kv in r.counts.items():
        return kv.key
    return ""


def switch_program(value: Int, form: String) -> String:
    """Set the 2-bit register c to `value`, then branch on it into bits r."""
    var s = String("OPENQASM 3.0; include \"stdgates.inc\"; bit[2] c; bit[3] r; int d; qubit[5] q;\n")
    if value & 1 == 1:
        s += "x q[0];\n"
    if value & 2 == 2:
        s += "x q[1];\n"
    s += "c[0] = measure q[0]; c[1] = measure q[1];\n"
    if form == "direct":
        s += "switch (c) { case 0 { x q[2]; } case 1, 2 { x q[3]; } default { x q[4]; } }\n"
    elif form == "cast":
        s += "switch (int(c)) { case 0 { x q[2]; } case 1, 2 { x q[3]; } default { x q[4]; } }\n"
    elif form == "qiskit":
        s += "d = c;\nswitch (d) {\n  case 0 {\n    x q[2];\n  }\n  case 1, 2 {\n    x q[3];\n  }\n  default {\n    x q[4];\n  }\n}\n"
    else:  # Qiskit SWITCH_CASE_V1
        s += "d = c;\nswitch (d) {\n  case 0: {\n    x q[2];\n  }\n  break;\n  case 1:\n  case 2: {\n    x q[3];\n  }\n  break;\n  default: {\n    x q[4];\n  }\n  break;\n}\n"
    s += "r[0] = measure q[2]; r[1] = measure q[3]; r[2] = measure q[4];\n"
    return s^


def test_switch() raises:
    for form in ["direct", "cast", "qiskit", "v1"]:
        for v in range(4):
            var bits = run_bits(switch_program(v, form))
            # leftmost = highest clbit: r2 r1 r0 c1 c0
            var want = String("001") if v == 0 else (String("010") if v < 3 else String("100"))
            want += "1" if v & 2 == 2 else "0"
            want += "1" if v & 1 == 1 else "0"
            assert_equal(bits, want, form + " value " + String(v))
    # constant target: only the matching body, unconditional
    var k = parse_qasm("OPENQASM 3.0; include \"stdgates.inc\"; const int n = 2; qubit[2] q; switch (n) { case 1 { x q[0]; } case 2 { h q[1]; } default { z q[0]; } }")
    assert_equal(len(k), 1, "constant switch keeps one body")
    assert_equal(k.ops[0].kind, Op.H, "constant switch picks case 2")
    assert_true(k.ops[0].cond < 0, "constant switch is unconditional")
    # default of a wide register stays small: complement as partial-bit conditions
    var wide = parse_qasm("OPENQASM 3.0; include \"stdgates.inc\"; bit[30] c; qubit[1] q; switch (c) { case 5 { x q[0]; } default { z q[0]; } }")
    assert_equal(len(wide), 31, "1 case + 30 partial-bit conditions")
    expect_error("bit[2] c; qubit[1] q; switch (c) { case 0 { c[0] = measure q[0]; } }", "QM-E541")
    expect_error("bit[2] c; qubit[1] q; switch (c) { case 0, 0 { x q[0]; } }", "QM-E541")
    expect_error("bit[2] c; qubit[1] q; switch (c) { case 7 { x q[0]; } }", "QM-E541")
    expect_error("bit[2] c; qubit[1] q; switch (c) { x q[0]; }", "QM-E500")
    expect_error("int d; qubit[1] q; switch (d) { case 0 { x q[0]; } }", "QM-E541")
    print("  switch (case lists, default, Qiskit dump forms, constant target)")


def test_side_table_noise_roundtrip() raises:
    var probs = List[Float64]()
    for i in range(15):
        probs.append(0.001 * Float64(i + 1))
    var c = Circuit(3)
    c.pauli_channel_2(probs, 0, 2)
    c.correlated_error(0.25, [0, 2], [1, 3])
    c.correlated_error(0.5, [1], [2], else_branch=True)
    c.apply_channel(amplitude_damping(0.3), 1)
    var text = to_qasm(c)
    var back = parse_qasm(text)
    assert_equal(to_qasm(back), text, "noise pragmas round trip")
    assert_equal(len(back.noise_table), 15)
    for i in range(15):
        assert_equal(back.noise_table[i], probs[i], "probability survives")
    assert_equal(len(back.pauli_table), len(c.pauli_table))
    for i in range(len(c.pauli_table)):
        assert_equal(back.pauli_table[i], c.pauli_table[i], "Pauli product survives")
    assert_equal(back.ops[2].q2, 1, "else branch survives")
    assert_equal(back.kraus[0].name, c.kraus[0].name)
    assert_equal(back.kraus[0].count(), c.kraus[0].count())
    for k in range(c.kraus[0].count()):
        for j in range(4):
            assert_equal(back.kraus[0].re[k][j], c.kraus[0].re[k][j], "Kraus matrix survives")
    expect_error("qubit[2] q;\n#pragma qumo pauli_channel_2(0.1) q[0], q[1];\n", "QM-E560", "(line 2")
    expect_error("qubit[2] q;\n#pragma qumo correlated_error(0.1) w q[0];\n", "QM-E560", "(line 2")
    expect_error("qubit[1] q;\n#pragma qumo kraus1 \"k\" (1, 0, 0) q[0];\n", "QM-E560", "(line 2")
    print("  PAULI_CHANNEL_2, E, Kraus pragmas round trip")


def test_box_and_annotations() raises:
    var c = parse_qasm("OPENQASM 3.0; include \"stdgates.inc\"; qubit[2] q; h q[0]; box { cx q[0], q[1]; t q[1]; } h q[1];")
    assert_equal(c.count(Op.BARRIER), 2, "box = barrier on each side")
    assert_equal(c.ops[1].kind, Op.BARRIER, "barrier before the box")
    assert_equal(c.ops[4].kind, Op.BARRIER, "barrier after the box")
    # Qiskit annotated box, modifier '@' on the next line is untouched
    var w = List[String]()
    var a = parse_qasm_with_warnings("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[3] q;\n@qumo.demo 3 $ weird payload ^\n@other\nbox[100ns] {\n  ctrl @ x q[0], q[1];\n}\n", w)
    assert_equal(a.count(Op.CX), 1, "annotated box body")
    var joined = String("")
    for x in w:
        joined += x + "\n"
    assert_true(joined.find("QM-W052") >= 0 and joined.find("QM-W053") >= 0, "annotation and duration warnings: " + joined)
    expect_error("qubit[1] q; box h q[0];", "QM-E500")
    expect_error("gate g a { box { h a; } } qubit[1] q; g q[0];", "QM-E504")
    print("  box, box[dur], annotations")


def test_safety_regressions() raises:
    # prescan OOB on leading ']' followed by assignment
    try:
        _ = parse_qasm_program("] x = 1;")
        raise Error("expected QM-E500")
    except e:
        assert_true(String(e).startswith("QM-E500"), String(e))
    # wide switch default: iterative + budgeted (must hit QM-E506, not stack overflow / OOM)
    var sw = String("OPENQASM 3.0; qubit q; bit[4096] c; switch (c) { ")
    for k in range(300):
        sw += "case " + String(k) + " { h q; } "
    sw += "default { x q; } }"
    expect_error(sw, "QM-E506")
    # slice step Int64 overflow must not wrap negative into another register
    var sl = parse_qasm("OPENQASM 3.0; qubit[1] a; qubit[3] b; h b[1:9223372036854775807:2];")
    assert_equal(len(sl.ops), 1)
    assert_equal(sl.ops[0].q0, 2, "only b[1] (qubit 2), never a[0]")
    # huge integer literal in q[INT] fast path -> QM-E580
    expect_error("OPENQASM 3.0; qubit[4] q; h q[99999999999999999999999999999];", "QM-E580")
    # non-finite float -> int cast and version -> QM-E533 / QM-E503
    expect_error("OPENQASM 3.0; qubit q; rz(int(arcsin(2))) q;", "QM-E533")
    expect_error("OPENQASM 1e309; qubit q; h q;", "QM-E503")
    # non-finite offset or coeff in symbolic Param and pragma constants -> QM-E533
    expect_error("OPENQASM 3.0; input float theta; qubit q; rz(theta + arcsin(2)) q;", "QM-E533")
    expect_error("OPENQASM 3.0; input float theta; qubit q; rz(theta * exp(1000)) q;", "QM-E533")
    expect_error("OPENQASM 3.0; qubit q; #pragma qumo depolarize1(exp(1000)) q;", "QM-E533")
    # multi-line gate modifier '@' is not lexed as an annotation
    var ml = parse_qasm("OPENQASM 3.0; include \"stdgates.inc\"; qubit q; inv\n@ s q;")
    assert_equal(len(ml.ops), 1)
    assert_equal(ml.ops[0].kind, Op.SDG)
    # switch parenthesis matching
    expect_error("OPENQASM 3.0; qubit q; bit[1] c; switch (c { case 0 { h q; } }", "QM-E500")
    expect_error("OPENQASM 3.0; qubit q; bit[1] c; switch (c))) { case 0 { h q; } }", "QM-E500")
    # duplicate parameter or qubit names in gate definitions
    expect_error("OPENQASM 3.0; gate f(a, a) q { rz(a) q; } qubit q; f(0.1, 0.2) q;", "QM-E522")
    expect_error("OPENQASM 3.0; gate g a, a { x a; } qubit[2] q; g q[0], q[1];", "QM-E522")
    # pragma operand validation with line info
    expect_error("qubit[1] q; bit[1] c; c[0] = measure q[0];\n#pragma qumo observable(-1) 0\n", "QM-E560", "(line 2")
    expect_error("qubit[2] q;\n#pragma qumo pauli_channel_2(0.01,0,0,0,0,0,0,0,0,0,0,0,0,0,0) q[0], q[0];\n", "QM-E560", "(line 2")
    expect_error("qubit[2] q;\n#pragma qumo correlated_error(0.1) x q[0], z q[0];\n", "QM-E560", "(line 2")
    # Kraus channel name and param name pragma injection prevention
    var kc = Circuit(1)
    var ch = amplitude_damping(0.2)
    ch.name = "bad\"\nx q[0];//"
    kc.apply_channel(ch, 0)
    var kt = to_qasm(kc)
    assert_true(kt.find("\nx q[0];") < 0, "Kraus name must not inject QASM lines:\n" + kt)
    # 3-bit sparse switch with default verified across all 8 values 0..7 (iterative cover oracle)
    for v in range(8):
        var s3 = String("OPENQASM 3.0; include \"stdgates.inc\"; bit[3] c; bit[1] r; qubit[4] q;\n")
        if (v & 1) != 0:
            s3 += "x q[0];\n"
        if (v & 2) != 0:
            s3 += "x q[1];\n"
        if (v & 4) != 0:
            s3 += "x q[2];\n"
        s3 += "c[0] = measure q[0]; c[1] = measure q[1]; c[2] = measure q[2];\n"
        s3 += "switch (c) { case 1, 5 { } case 6 { } default { x q[3]; } }\n"
        s3 += "r[0] = measure q[3];\n"
        var bits3 = run_bits(s3)
        var expect_def = "0" if (v == 1 or v == 5 or v == 6) else "1"
        assert_equal(String(bits3[byte=0:1]), expect_def, "3-bit switch default for v=" + String(v))
    # int(1e17) is within 64-bit signed range and must be accepted
    var big_i = parse_qasm("OPENQASM 3.0; include \"stdgates.inc\"; qubit q; rz(int(1e17)) q;")
    assert_equal(len(big_i.ops), 1)
    # new reserved words (popcount, rotl, rotr, sizeof, durationof) are sanitized on emit
    var rc = Circuit(1)
    var pp = rc.parameter("popcount")
    rc.rx(pp, 0)
    var rt = to_qasm(rc)
    assert_true(rt.find("input float[64] popcount_1;") >= 0, rt)
    print("  safety regressions ok")


def main() raises:
    test_bell_qasm2_qasm3()
    test_registers_and_broadcast()
    test_slice_bounds()
    test_aliases_and_params()
    test_input_params()
    test_gate_defs_and_modifiers()
    test_for_loops_and_consts()
    test_feed_forward()
    test_pragmas_roundtrip()
    test_roundtrip_all_gates()
    test_emitted_definitions_are_exact()
    test_native_shadow_definition()
    test_unicode_and_comments()
    test_real_world_dialects()
    test_switch()
    test_box_and_annotations()
    test_side_table_noise_roundtrip()
    test_errors()
    test_safety_regressions()
    test_speed()
    print("test_qasm OK")
