"""Whole-number angles are written with a decimal point (issue #115).

OpenQASM 3 casts a float to an angle but has no cast from int to angle, and the
QDK (`qdk.openqasm.compile`, qdk 1.34) rejects `rx(1)`, `cp(2)`, `U(1, 0, 3)` and
`gphase(1)` with "cannot cast expression of type const int to type angle". It reads
OpenQASM 2 the same way. It accepts `rx(1.0)`, `rx(0)` and `rx(pi/2)`.

So where to_qasm and to_qasm2 write an angle literal (a gate argument or the global
phase) a whole number other than 0 gets `.0`. Unchanged: 0, multiples and fractions
of pi, other decimals, symbolic parameters (`2*theta + 1` is a float expression),
noise probabilities in `#pragma qumo` lines and circuit JSON.
"""

from std.math import pi
from std.testing import assert_equal, assert_true

from qumo.ir.circuit import Circuit
from qumo.ir.gates import Op, op_arity, op_is_unitary, op_name, op_num_params
from qumo.ir.json import circuit_to_json
from qumo.ir.qasm import parse_qasm, parse_qasm_program, to_qasm
from qumo.ir.qasm2 import qasm2_real, to_qasm2

comptime HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'


def _has(text: String, part: String) raises:
    assert_true(part in text, "missing '" + part + "' in:\n" + text)


def _is_ident_byte(c: Int) -> Bool:
    return (c >= ord("a") and c <= ord("z")) or (c >= ord("A") and c <= ord("Z")) or (c >= ord("0") and c <= ord("9")) or c == ord("_")


def _is_int_text(s: String) -> Bool:
    """`s` is a bare integer such as `1` or `-2`: no '.', exponent or pi."""
    var bs = s.as_bytes()
    var i = 0
    if len(bs) > 0 and Int(bs[0]) == ord("-"):
        i = 1
    if i >= len(bs):
        return False
    for j in range(i, len(bs)):
        if Int(bs[j]) < ord("0") or Int(bs[j]) > ord("9"):
            return False
    return True


def _bare_integer_angles(text: String) -> List[String]:
    """Lines of OpenQASM 3 or 2 output that call a gate with an argument that is
    a bare integer other than 0, such as `rx(1) q[0];`: the form the QDK rejects.
    Gate definitions, pragmas and comments are skipped."""
    var gates: List[String] = [
        "rx", "ry", "rz", "p", "U", "u3", "u1", "cp", "cu1", "crx", "cry", "crz", "rxx", "ryy", "rzz", "gphase",
    ]
    var bad = List[String]()
    for part in text.split("\n"):
        var line = String(part)
        if line.startswith("gate ") or line.startswith("#") or line.startswith("//"):
            continue
        var bs = line.as_bytes()
        for i in range(len(bs)):
            if Int(bs[i]) != ord("("):
                continue
            var a = i
            while a > 0 and _is_ident_byte(Int(bs[a - 1])):
                a -= 1
            var name = String(line[byte=a:i])
            var known = False
            for g in gates:
                if g == name:
                    known = True
            if not known:
                continue
            var e = line.find(")", i).or_else(-1)
            for arg in String(line[byte=i + 1:e]).split(","):
                var s = String(String(arg).strip())
                if s != "0" and _is_int_text(s):
                    bad.append(line)
    return bad^


def test_issue_example() raises:
    """The forms of #115: `rx(1)`, `cp(2)`, a negative whole angle, `cry(1)`."""
    var src = HEAD + "qubit[2] q;\nrx(1) q[0];\ncp(2) q[0], q[1];\nrz(-3) q[1];\ncry(1.0) q[0], q[1];\n"
    var text = to_qasm(parse_qasm(src))
    _has(text, "\nrx(1.0) q[0];\n")
    _has(text, "\ncp(2.0) q[0], q[1];\n")
    _has(text, "\nrz(-3.0) q[1];\n")
    _has(text, "\ncry(1.0) q[0], q[1];\n")
    assert_equal(len(_bare_integer_angles(text)), 0, text)
    print("  rx(1), cp(2), rz(-3), cry(1)")


def test_global_phase_and_u() raises:
    var src = HEAD + "qubit[2] q;\ngphase(1);\nU(1, 0, 3) q[0];\nu3(1.0, 0.0, 0.0) q[1];\np(-2.0) q[0];\n"
    var text = to_qasm(parse_qasm(src))
    _has(text, "\ngphase(1.0);\n")
    _has(text, "\nU(1.0, 0, 3.0) q[0];\n")
    _has(text, "\nU(1.0, 0, 0) q[1];\n")
    _has(text, "\np(-2.0) q[0];\n")
    var c = Circuit(1)
    c.global_phase = -1.0
    c.rx(1.0, 0)
    _has(to_qasm(c), "\ngphase(-1.0);\nrx(1.0) q[0];\n")
    print("  gphase(1), U(1, 0, 3), u3(1, 0, 0), p(-2)")


def _every_angle_gate() -> Circuit:
    """Every parametrised gate at whole-number angles, 1e6 (the last value written
    without an exponent or a '.') and -1e6 included."""
    var vals: List[Float64] = [1.0, -1.0, 2.0, -3.0, 7.0, 1e6, -1e6]
    var c = Circuit(2)
    for k in range(Op.NUM_OPS):
        if not op_is_unitary(k) or op_num_params(k) == 0:
            continue
        for v in vals:
            c.add(k, 0, 1 if op_arity(k) > 1 else -1, p0=v, p1=v, p2=v)
    return c^


def test_every_gate_qasm3() raises:
    var c = _every_angle_gate()
    var text = to_qasm(c)
    var bad = _bare_integer_angles(text)
    assert_equal(len(bad), 0, "bare integer angles:\n" + "\n".join(bad))
    _has(text, "\nrxx(1000000.0) q[0], q[1];\n")
    _has(text, "\nU(-1000000.0, -1000000.0, -1000000.0) q[0];\n")
    # the values come back bit for bit, and the text is a fixed point
    var back = parse_qasm(text)
    assert_equal(len(back.ops), len(c.ops))
    for i in range(len(c.ops)):
        assert_equal(back.ops[i].kind, c.ops[i].kind)
        for j in range(op_num_params(c.ops[i].kind)):
            assert_true(back.ops[i].param(j).value() == c.ops[i].param(j).value(), op_name(c.ops[i].kind))
    assert_equal(to_qasm(back), text)
    print("  every parametrised gate, OpenQASM 3: no bare integer angle, exact round trip")


def test_every_gate_qasm2() raises:
    var c = _every_angle_gate()
    var text = to_qasm2(c)
    var bad = _bare_integer_angles(text)
    assert_equal(len(bad), 0, "bare integer angles:\n" + "\n".join(bad))
    _has(text, "\nu3(1.0,1.0,1.0) q[0];\n")
    _has(text, "\ncu1(-3.0) q[0],q[1];\n")
    assert_equal(to_qasm2(parse_qasm(text)), text)
    print("  every parametrised gate, OpenQASM 2: no bare integer angle, fixed point")


def test_qasm2_output() raises:
    var c = Circuit(2)
    c.global_phase = 1.0
    c.rx(1.0, 0)
    c.cp(2.0, 0, 1)
    c.rz(-3.0, 1)
    c.u(1.0, 0.0, 0.0, 1)
    c.rx(0.0, 0)
    c.rx(pi / 2, 0)
    c.rz(1e-7, 1)
    var text = to_qasm2(c)
    _has(text, "\nrx(1.0) q[0];\ncu1(2.0) q[0],q[1];\nrz(-3.0) q[1];\nu3(1.0,0,0) q[1];\nrx(0) q[0];\nrx(pi/2) q[0];\nrz(1.0e-07) q[1];\n")
    _has(text, "\n// global phase 1.0 (not expressible in OpenQASM 2)\n")
    assert_equal(qasm2_real(2.0), "2.0")
    assert_equal(qasm2_real(-1.0), "-1.0")
    assert_equal(qasm2_real(0.0), "0")
    assert_equal(qasm2_real(pi), "pi")
    print("  OpenQASM 2: rx(1.0), cu1(2.0), rz(-3.0), u3(1.0,0,0)")


def test_unchanged_forms() raises:
    """Zero, pi forms, decimals and exponents are written as before."""
    var src = HEAD + "qubit[1] q;\ngphase(0);\nrx(0) q[0];\nrx(0.0) q[0];\nrx(-0.0) q[0];\nU(pi, 0, pi) q[0];\nrx(pi/2) q[0];\nry(-3*pi/4) q[0];\nrz(2*pi) q[0];\nrx(0.5) q[0];\nrx(1.5) q[0];\nrx(2000000.0) q[0];\nrx(1e-07) q[0];\nrx(1e16) q[0];\n"
    var want = HEAD + "qubit[1] q;\nrx(0) q[0];\nrx(0) q[0];\nrx(0) q[0];\nU(pi, 0, pi) q[0];\nrx(pi/2) q[0];\nry(-3*pi/4) q[0];\nrz(2*pi) q[0];\nrx(0.5) q[0];\nrx(1.5) q[0];\nrx(2000000.0) q[0];\nrx(1e-07) q[0];\nrx(1e+16) q[0];\n"
    assert_equal(to_qasm(parse_qasm(src)), want)
    # a value with no literal keeps its text: no `inf.0`
    var inf = Float64(1e308) * 10.0
    var c = Circuit(1)
    c.rx(inf, 0)
    c.rz(-inf, 0)
    _has(to_qasm(c), "\nrx(inf) q[0];\nrz(-inf) q[0];\n")
    print("  0, pi forms, decimals, exponents and inf unchanged")


def test_symbolic_noise_and_json_unchanged() raises:
    """Coefficients and offsets of a parameter are float expressions, which the QDK
    casts to angle; noise probabilities are not angles. Both keep their text."""
    var src = HEAD + "input float[64] theta;\nqubit[2] q;\nrx(2*theta + 1) q[0];\nrz(theta - 1) q[1];\nrx(-theta) q[0];\n#pragma qumo x_error(1) q[0]\n#pragma qumo pauli_channel_1(1, 0, 0) q[1]\n#pragma qumo correlated_error(1) x q[0], z q[1]\n"
    var c = parse_qasm(src)
    var text = to_qasm(c)
    _has(text, "\nrx(2*theta + 1) q[0];\nrz(theta - 1) q[1];\nrx(-theta) q[0];\n")
    _has(text, "\n#pragma qumo x_error(1) q[0];\n#pragma qumo pauli_channel_1(1, 0, 0) q[1];\n#pragma qumo correlated_error(1) x q[0], z q[1];\n")
    assert_equal(to_qasm(parse_qasm(text)), text)
    _has(circuit_to_json(c), "2*theta + 1\"")
    print("  symbolic parameters, noise pragmas and JSON unchanged")


def test_program() raises:
    """The program writer: gphase, gates inside a loop, an unrolled for."""
    var src = HEAD + "qubit[1] q;\nbit[1] c;\ngphase(1.0);\nrx(1) q[0];\nc[0] = measure q[0];\nwhile (c[0] == 1) { rz(-2) q[0]; c[0] = measure q[0]; }\nfor int i in [0:2] { ry(i) q[0]; }\n"
    var text = to_qasm(parse_qasm_program(src))
    _has(text, "\nwhile (c[0] == 1) {\n")
    _has(text, "\ngphase(1.0);\n")
    _has(text, "\nrx(1.0) q[0];\n")
    _has(text, "\n  rz(-2.0) q[0];\n")
    _has(text, "\nry(0) q[0];\nry(1.0) q[0];\nry(2.0) q[0];\n")
    assert_equal(len(_bare_integer_angles(text)), 0, text)
    assert_equal(to_qasm(parse_qasm_program(text)), text)
    print("  program: gphase(1.0), rz(-2.0) in a loop, unrolled ry(1.0)")


def main() raises:
    test_issue_example()
    test_global_phase_and_u()
    test_every_gate_qasm3()
    test_every_gate_qasm2()
    test_qasm2_output()
    test_unchanged_forms()
    test_symbolic_noise_and_json_unchanged()
    test_program()
    print("test_qasm_angle_literals OK")
