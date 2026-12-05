"""Tests for the QIR exporter (qumo.ir.qir): QIR 1.0 Base Profile as LLVM text.

Every check compares the exporter with something it did not compute:
  * the lowering of each opcode, against QUMO's state-vector simulator, global
    phase included;
  * every module, against a scanner written here from the Base Profile rules of
    the spec (blocks, instructions, declarations, attributes, flags, ids);
  * read-back: the calls parsed back from the text, simulated, against the
    original circuit (state vector, phase from the module's comment);
  * angle literals, against an exact big-integer comparison of the decimal text
    with the double (Mojo's float parser is not trusted here), and hex digits
    read back bit by bit;
  * the example module of the issue, byte for byte.
The external cross-check (pyqir, llvm-as, qir-runner, QDK) is bench/crosscheck/qir.py.
"""

from std.testing import assert_true, assert_equal, assert_false
from std.math import pi, sqrt, cos, sin
from std.memory import bitcast

from qumo.ir.circuit import Circuit, Instruction
from qumo.ir.gates import Op, op_name, op_arity, op_num_params, op_is_unitary
from qumo.ir.kraus import KrausChannel
from qumo.ir.qir import to_qir, qir_gate_set, qir_lower_gate, qir_double
from qumo.ir.qir import export_qir
from qumo.core.rng import Rng
from qumo.sim.runner import evolve, evolve_into
from qumo.sim.statevector import StateVector

comptime LIMIT = 1048576  # 2^20


# ---------------------------------------------------------------------------
# The QIS table, written from the spec (not imported from qumo.ir.qir)
# ---------------------------------------------------------------------------
def qis_names() -> List[String]:
    """Callees a Base Profile module of QUMO may use, in declaration order."""
    var n: List[String] = [
        "__quantum__rt__initialize",
        "__quantum__qis__x__body", "__quantum__qis__y__body", "__quantum__qis__z__body",
        "__quantum__qis__h__body", "__quantum__qis__s__body", "__quantum__qis__s__adj",
        "__quantum__qis__t__body", "__quantum__qis__t__adj",
        "__quantum__qis__cx__body", "__quantum__qis__cz__body", "__quantum__qis__swap__body",
        "__quantum__qis__ccx__body",
        "__quantum__qis__rx__body", "__quantum__qis__ry__body", "__quantum__qis__rz__body",
        "__quantum__qis__mz__body",
        "__quantum__rt__array_record_output", "__quantum__rt__result_record_output",
    ]
    return n^


comptime QIS_INIT = 0
comptime QIS_MZ = 16
comptime QIS_ARRAY = 17
comptime QIS_RESULT = 18
comptime QIS_COUNT = 19


def qis_signature(i: Int) -> String:
    if i == QIS_INIT:
        return "i8*"
    if i <= 8:
        return "%Qubit*"
    if i <= 11:
        return "%Qubit*, %Qubit*"
    if i == 12:
        return "%Qubit*, %Qubit*, %Qubit*"
    if i <= 15:
        return "double, %Qubit*"
    if i == QIS_MZ:
        return "%Qubit*, %Result* writeonly"
    if i == QIS_ARRAY:
        return "i64, i8*"
    return "%Result*, i8*"


def qis_op(i: Int) -> Int:
    """QUMO opcode of a gate callee, -1 for the others."""
    var ops: List[Int] = [-1, Op.X, Op.Y, Op.Z, Op.H, Op.S, Op.SDG, Op.T, Op.TDG, Op.CX, Op.CZ, Op.SWAP, Op.CCX, Op.RX, Op.RY, Op.RZ]
    if i >= 0 and i < len(ops):
        return ops[i]
    return -1


def qis_index(name: String) -> Int:
    var names = qis_names()
    for i in range(len(names)):
        if names[i] == name:
            return i
    return -1


def spec_calls(k: Int) -> Int:
    """Calls per opcode, from the issue's table (which leaves out `id`, no call, and `p`,
    one rz)."""
    if k == Op.I:
        return 0
    if k == Op.P:
        return 1
    var natives: List[Int] = [Op.X, Op.Y, Op.Z, Op.H, Op.S, Op.SDG, Op.T, Op.TDG, Op.RX, Op.RY, Op.RZ, Op.CX, Op.CZ, Op.SWAP, Op.CCX]
    for n in natives:
        if n == k:
            return 1
    if k == Op.SX or k == Op.SXDG or k == Op.U or k == Op.CY or k == Op.RZZ or k == Op.CSWAP:
        return 3
    if k == Op.CRY or k == Op.CRZ:
        return 4
    if k == Op.CP:
        return 5
    if k == Op.ISWAP or k == Op.ISWAPDG or k == Op.ECR or k == Op.CRX:
        return 6
    if k == Op.CH or k == Op.RXX or k == Op.RYY:
        return 7
    if k == Op.CCZ:
        return 13
    return -1


# ---------------------------------------------------------------------------
# Exact decimal -> double check (big integers, base 2^32 limbs)
# ---------------------------------------------------------------------------
def _big_trim(mut a: List[UInt64]):
    while len(a) > 1 and a[len(a) - 1] == 0:
        _ = a.pop()


def _big_mul_small(mut a: List[UInt64], m: UInt64):
    var carry: UInt64 = 0
    for i in range(len(a)):
        var t = a[i] * m + carry
        a[i] = t & 0xFFFFFFFF
        carry = t >> 32
    while carry > 0:
        a.append(carry & 0xFFFFFFFF)
        carry >>= 32


def _big_mul_pow10(mut a: List[UInt64], e: Int):
    var k = e
    while k >= 9:
        _big_mul_small(a, 1000000000)
        k -= 9
    var r: UInt64 = 1
    for _ in range(k):
        r *= 10
    _big_mul_small(a, r)


def _big_shl(mut a: List[UInt64], bits: Int):
    var words = bits // 32
    var rem = bits % 32
    if rem > 0:
        _big_mul_small(a, UInt64(1) << UInt64(rem))
    if words > 0:
        var out = List[UInt64](length=words, fill=0)
        for x in a:
            out.append(x)
        a = out^


def _big_cmp(a: List[UInt64], b: List[UInt64]) -> Int:
    if len(a) != len(b):
        return 1 if len(a) > len(b) else -1
    var i = len(a) - 1
    while i >= 0:
        if a[i] != b[i]:
            return 1 if a[i] > b[i] else -1
        i -= 1
    return 0


def _big_from(v: UInt64) -> List[UInt64]:
    var a: List[UInt64] = [v & 0xFFFFFFFF, v >> 32]
    _big_trim(a)
    return a^


def _cmp_dec_bin(m10: List[UInt64], e10: Int, n2: UInt64, e2: Int) -> Int:
    """Sign of (m10 * 10^e10) - (n2 * 2^e2), exactly."""
    var l = m10.copy()
    var r = _big_from(n2)
    if e10 >= 0:
        _big_mul_pow10(l, e10)
    else:
        _big_mul_pow10(r, -e10)
    if e2 >= 0:
        _big_shl(r, e2)
    else:
        _big_shl(l, -e2)
    _big_trim(l)
    _big_trim(r)
    return _big_cmp(l, r)


def is_llvm_decimal(s: String) -> Bool:
    """-?[0-9]+.[0-9]+(e[+-][0-9]+)? : a decimal LLVM reads as a double."""
    var bs = s.as_bytes()
    var i = 0
    var n = len(bs)
    if i < n and Int(bs[i]) == ord("-"):
        i += 1
    var d0 = i
    while i < n and Int(bs[i]) >= ord("0") and Int(bs[i]) <= ord("9"):
        i += 1
    if i == d0 or i >= n or Int(bs[i]) != ord("."):
        return False
    i += 1
    var f0 = i
    while i < n and Int(bs[i]) >= ord("0") and Int(bs[i]) <= ord("9"):
        i += 1
    if i == f0:
        return False
    if i == n:
        return True
    if Int(bs[i]) != ord("e"):
        return False
    i += 1
    if i >= n or (Int(bs[i]) != ord("+") and Int(bs[i]) != ord("-")):
        return False
    i += 1
    var x0 = i
    while i < n and Int(bs[i]) >= ord("0") and Int(bs[i]) <= ord("9"):
        i += 1
    return i == n and i > x0


def decimal_denotes(s: String, bits: UInt64) raises -> Bool:
    """True when round-to-nearest-even of the decimal `s` is the double with
    these bits. Exact rational arithmetic; no float parsing."""
    if not is_llvm_decimal(s):
        return False
    var bs = s.as_bytes()
    var i = 0
    var neg = Int(bs[0]) == ord("-")
    if neg:
        i = 1
    var m10 = _big_from(0)
    var frac_digits = 0
    var seen_dot = False
    var all_zero = True
    while i < len(bs) and Int(bs[i]) != ord("e"):
        var ch = Int(bs[i])
        if ch == ord("."):
            seen_dot = True
        else:
            _big_mul_small(m10, 10)
            m10[0] += UInt64(ch - ord("0"))
            _big_mul_small(m10, 1)  # normalise the carry
            if ch != ord("0"):
                all_zero = False
            if seen_dot:
                frac_digits += 1
        i += 1
    var e10 = 0
    if i < len(bs):
        var xneg = Int(bs[i + 1]) == ord("-")
        e10 = Int(String(s[byte=i + 2:]))
        if xneg:
            e10 = -e10
    e10 -= frac_digits
    var sign_bit = (bits >> 63) == 1
    if neg != sign_bit:
        return False
    var mag = bits & 0x7FFFFFFFFFFFFFFF
    if all_zero:
        return mag == 0
    if mag == 0:
        return False
    var be = Int((mag >> 52) & 0x7FF)
    var fr = mag & 0xFFFFFFFFFFFFF
    if be == 0x7FF:
        return False
    var m: UInt64
    var e: Int
    if be == 0:
        m = fr
        e = -1074
    else:
        m = fr | (UInt64(1) << 52)
        e = be - 1075
    var even = (m & 1) == 0
    var c_hi = _cmp_dec_bin(m10, e10, 2 * m + 1, e - 1)
    var c_lo: Int
    if be > 1 and fr == 0:
        c_lo = _cmp_dec_bin(m10, e10, 4 * m - 1, e - 2)
    else:
        c_lo = _cmp_dec_bin(m10, e10, 2 * m - 1, e - 1)
    var above_lo = c_lo > 0 or (even and c_lo == 0)
    var below_hi = c_hi < 0 or (even and c_hi == 0)
    return above_lo and below_hi


def hex_bits(s: String) raises -> UInt64:
    """Bits of an LLVM hex double `0xHHHHHHHHHHHHHHHH` (16 upper-case digits)."""
    assert_true(s.startswith("0x") and s.byte_length() == 18, "hex double: " + s)
    var bs = s.as_bytes()
    var v: UInt64 = 0
    for i in range(2, 18):
        var ch = Int(bs[i])
        var d: Int
        if ch >= ord("0") and ch <= ord("9"):
            d = ch - ord("0")
        elif ch >= ord("A") and ch <= ord("F"):
            d = ch - ord("A") + 10
        else:
            raise Error("bad hex digit in " + s)
        v = (v << 4) | UInt64(d)
    return v


def literal_value(s: String) raises -> Float64:
    """The double a literal of the module denotes, checked exactly."""
    if s.startswith("0x"):
        return bitcast[DType.float64](hex_bits(s))
    var v = Float64(s)
    assert_true(decimal_denotes(s, bitcast[DType.uint64](v)), "literal does not denote " + String(v) + ": " + s)
    return v


def string_fix(v: Float64) -> String:
    """The spec's decimal form: String(v) with `.0` before `e` or at the end."""
    var s = String(v)
    if s.find(".") >= 0:
        return s^
    var e = s.find("e")
    if e >= 0:
        return String(s[byte=0:e]) + ".0" + String(s[byte=e:])
    return s + ".0"


# ---------------------------------------------------------------------------
# A scanner for the modules (Base Profile rules, written from the spec)
# ---------------------------------------------------------------------------
@fieldwise_init
struct QirCall(Copyable):
    var op: Int
    var qubits: List[Int]
    var angles: List[Float64]


struct QirModule(Movable):
    var num_qubits: Int  # "required_num_qubits"
    var num_results: Int  # "required_num_results"
    var gates: List[QirCall]  # body calls, in order
    var meas_qubits: List[Int]  # result k -> measured qubit
    var records: List[Int]  # clbit b -> recorded result
    var phase: Float64
    var has_phase: Bool
    var noise_comments: Int

    def __init__(out self):
        self.num_qubits = -1
        self.num_results = -1
        self.gates = List[QirCall]()
        self.meas_qubits = List[Int]()
        self.records = List[Int]()
        self.phase = 0.0
        self.has_phase = False
        self.noise_comments = 0


def split_args(s: String) -> List[String]:
    """Split call arguments at top-level `, ` (constant expressions hold commas)."""
    var out = List[String]()
    var bs = s.as_bytes()
    var depth = 0
    var start = 0
    var i = 0
    while i < len(bs):
        var ch = Int(bs[i])
        if ch == ord("(") or ch == ord("["):
            depth += 1
        elif ch == ord(")") or ch == ord("]"):
            depth -= 1
        elif ch == ord(",") and depth == 0:
            out.append(String(s[byte=start:i]))
            start = i + 2  # ", "
        i += 1
    if len(bs) > 0:
        out.append(String(s[byte=start:]))
    return out^


def plain_int(s: String) raises -> Int:
    """A decimal integer without sign or leading zeros."""
    var bs = s.as_bytes()
    assert_true(len(bs) > 0 and len(bs) <= 9, "integer: '" + s + "'")
    for i in range(len(bs)):
        assert_true(Int(bs[i]) >= ord("0") and Int(bs[i]) <= ord("9"), "integer: '" + s + "'")
    assert_true(len(bs) == 1 or Int(bs[0]) != ord("0"), "leading zero: '" + s + "'")
    return Int(s)


def id_arg(a: String, ty: String, base: String) raises -> Int:
    """`TY null` -> 0, `TY inttoptr (i64 N to BASE*)` -> N (N >= 1)."""
    if a == ty + " null":
        return 0
    var pre = ty + " inttoptr (i64 "
    var post = " to " + base + ")"
    assert_true(a.startswith(pre) and a.endswith(post), "id argument: '" + a + "'")
    var n = plain_int(String(a[byte=pre.byte_length():a.byte_length() - post.byte_length()]))
    assert_true(n >= 1, "id 0 must be written null: " + a)
    return n


def gep_arg(a: String, labels: List[String]) raises -> Int:
    """`i8* getelementptr inbounds ([L x i8], [L x i8]* @K, i64 0, i64 0)` -> K."""
    var pre = "i8* getelementptr inbounds (["
    assert_true(a.startswith(pre) and a.endswith(", i64 0, i64 0)"), "label argument: " + a)
    var rest = String(a[byte=pre.byte_length():])
    var x = rest.find(" x i8], [")
    var l = plain_int(String(rest[byte=0:x]))
    var at = rest.find("]* @")
    assert_equal(String(rest[byte=x + 9:at]), String(l) + " x i8")
    var comma = rest.find(",", at)
    var k = plain_int(String(rest[byte=at + 4:comma]))
    assert_true(k < len(labels), "label @" + String(k) + " is not defined")
    assert_equal(l, labels[k].byte_length() + 1)
    return k


def parse_call(line: String, mut name: String, mut args: List[String]) raises:
    var pre = "  call void @"
    assert_true(line.startswith(pre) and line.endswith(")"), "not a call: '" + line + "'")
    var lp = line.find("(")
    name = String(line[byte=pre.byte_length():lp])
    args = split_args(String(line[byte=lp + 1:line.byte_length() - 1]))


def attr_value(line: String, key: String) raises -> Int:
    var k = "\"" + key + "\"=\""
    var at = line.find(k)
    assert_true(at >= 0, key + " missing: " + line)
    var start = at + k.byte_length()
    var end = line.find("\"", start)
    return plain_int(String(line[byte=start:end]))


def scan_module(text: String) raises -> QirModule:
    """Check one module against the Base Profile rules; return what it says."""
    var m = QirModule()
    var bs = text.as_bytes()
    for i in range(len(bs)):
        var b = Int(bs[i])
        assert_true(b == 10 or (b >= 32 and b <= 126), "byte " + String(b) + " at offset " + String(i) + " is not printable ASCII")
    assert_true(text.endswith("\n"), "a module ends with a newline")
    var raw = text.split("\n")
    var lines = List[String]()
    for r in raw:
        lines.append(String(r))
    var n = len(lines) - 1  # the text after the last newline is empty
    assert_equal(lines[0], "%Qubit = type opaque")
    assert_equal(lines[1], "%Result = type opaque")
    var i = 2
    # output labels: @0 = "c", @(b+1) = "c<b>", each once
    var labels = List[String]()
    while i < n and lines[i].startswith("@"):
        var l = lines[i]
        var pre = "@" + String(len(labels)) + " = internal constant ["
        assert_true(l.startswith(pre), "label line: " + l)
        var rest = String(l[byte=pre.byte_length():])
        var q = rest.find(" x i8] c\"")
        var size = plain_int(String(rest[byte=0:q]))
        var body = String(rest[byte=q + 9:])
        assert_true(body.endswith("\\00\""), "label must end with \\00: " + l)
        var txt = String(body[byte=0:body.byte_length() - 4])
        assert_equal(size, txt.byte_length() + 1)
        for other in labels:
            assert_true(other != txt, "label '" + txt + "' twice")
        labels.append(txt)
        i += 1
    assert_true(len(labels) >= 1, "no array label")
    assert_equal(labels[0], "c")
    for b in range(1, len(labels)):
        assert_equal(labels[b], "c" + String(b - 1))
    assert_equal(lines[i], "")
    assert_equal(lines[i + 1], "define i64 @ENTRYPOINT__main() #0 {")
    assert_equal(lines[i + 2], "entry:")
    assert_equal(lines[i + 3], "  call void @__quantum__rt__initialize(i8* null)")
    assert_equal(lines[i + 4], "  br label %body")
    assert_equal(lines[i + 5], "body:")
    i += 6
    var called = List[Bool](length=QIS_COUNT, fill=False)
    called[QIS_INIT] = True
    var max_qubit = -1
    var name = String()
    var args = List[String]()
    # body: gate calls and comments only
    while lines[i] != "  br label %measurements":
        var l = lines[i]
        i += 1
        if l.startswith("  ; "):
            if l.startswith("  ; global phase "):
                assert_false(m.has_phase, "two phase comments")
                assert_equal(lines[i], "  br label %measurements")  # last line of the body
                var t = String(l[byte=17:])
                var sp = t.find(" ")
                assert_equal(String(t[byte=sp:]), " (not expressible in QIR)")
                m.phase = literal_value(String(t[byte=0:sp]))
                assert_true(m.phase != 0.0, "a zero phase gets no comment")
                m.has_phase = True
            else:
                assert_true(l.startswith("  ; noise channel not exported: "), "unknown comment: " + l)
                m.noise_comments += 1
            continue
        parse_call(l, name, args)
        var idx = qis_index(name)
        assert_true(idx >= 1 and idx <= 15, "not a gate of the QIS table in the body: " + l)
        called[idx] = True
        var sig_text = qis_signature(idx)
        var sig = sig_text.split(", ")
        assert_equal(len(args), len(sig), l)
        var qs = List[Int]()
        var angles = List[Float64]()
        for j in range(len(args)):
            if String(sig[j]) == "double":
                assert_true(args[j].startswith("double "), l)
                angles.append(literal_value(String(args[j][byte=7:])))
            else:
                var q = id_arg(args[j], "%Qubit*", "%Qubit*")
                for p in qs:
                    assert_true(p != q, "repeated qubit: " + l)
                qs.append(q)
                max_qubit = max(max_qubit, q)
        m.gates.append(QirCall(qis_op(idx), qs^, angles^))
    assert_equal(lines[i + 1], "measurements:")
    i += 2
    # measurements: mz only, results 0, 1, 2, ... each written once, each qubit at most once
    while lines[i] != "  br label %output":
        parse_call(lines[i], name, args)
        assert_equal(name, "__quantum__qis__mz__body")
        called[QIS_MZ] = True
        assert_equal(len(args), 2)
        var q = id_arg(args[0], "%Qubit*", "%Qubit*")
        var r = id_arg(args[1], "%Result* writeonly", "%Result*")
        assert_equal(r, len(m.meas_qubits), "results are written once, in order")
        for p in m.meas_qubits:
            assert_true(p != q, "qubit measured twice")
        m.meas_qubits.append(q)
        max_qubit = max(max_qubit, q)
        i += 1
    assert_equal(lines[i + 1], "output:")
    i += 2
    # output: one array record, then one result record per clbit
    parse_call(lines[i], name, args)
    assert_equal(name, "__quantum__rt__array_record_output")
    called[QIS_ARRAY] = True
    assert_true(args[0].startswith("i64 "), lines[i])
    var num_array = plain_int(String(args[0][byte=4:]))
    assert_equal(gep_arg(args[1], labels), 0)
    assert_equal(num_array, len(labels) - 1)
    i += 1
    for b in range(num_array):
        parse_call(lines[i], name, args)
        assert_equal(name, "__quantum__rt__result_record_output")
        called[QIS_RESULT] = True
        var r = id_arg(args[0], "%Result*", "%Result*")
        assert_equal(gep_arg(args[1], labels), b + 1)
        m.records.append(r)
        i += 1
    assert_equal(lines[i], "  ret i64 0")
    assert_equal(lines[i + 1], "}")
    assert_equal(lines[i + 2], "")
    i += 3
    # declarations: each callee once, in table order, with its signature; declared iff called
    var declared = List[Bool](length=QIS_COUNT, fill=False)
    var last = -1
    while lines[i] != "":
        var l = lines[i]
        assert_true(l.startswith("declare void @"), "not a declaration: " + l)
        var lp = l.find("(")
        var rp = l.find(")")
        var idx = qis_index(String(l[byte=14:lp]))
        assert_true(idx > last, "declaration out of table order or repeated: " + l)
        last = idx
        assert_equal(String(l[byte=lp + 1:rp]), qis_signature(idx))
        assert_equal(String(l[byte=rp + 1:]), " #1" if idx == QIS_MZ else "")
        declared[idx] = True
        i += 1
    for k in range(QIS_COUNT):
        assert_true(declared[k] == called[k], qis_names()[k] + ": declared iff called")
    i += 1
    # attributes and module flags, as in the issue's example
    var a0 = lines[i]
    m.num_qubits = attr_value(a0, "required_num_qubits")
    m.num_results = attr_value(a0, "required_num_results")
    assert_equal(a0, "attributes #0 = { \"entry_point\" \"output_labeling_schema\"=\"qumo_v1\" \"qir_profiles\"=\"base_profile\" \"required_num_qubits\"=\"" + String(m.num_qubits) + "\" \"required_num_results\"=\"" + String(m.num_results) + "\" }")
    i += 1
    if called[QIS_MZ]:
        assert_equal(lines[i], "attributes #1 = { \"irreversible\" }")
        i += 1
    assert_equal(lines[i], "")
    assert_equal(lines[i + 1], "!llvm.module.flags = !{!0, !1, !2, !3}")
    assert_equal(lines[i + 2], "!0 = !{i32 1, !\"qir_major_version\", i32 1}")
    assert_equal(lines[i + 3], "!1 = !{i32 7, !\"qir_minor_version\", i32 0}")
    assert_equal(lines[i + 4], "!2 = !{i32 1, !\"dynamic_qubit_management\", i1 false}")
    assert_equal(lines[i + 5], "!3 = !{i32 1, !\"dynamic_result_management\", i1 false}")
    assert_equal(i + 6, n, "nothing after the module flags")
    # ids below the required counts
    assert_true(max_qubit < m.num_qubits, "qubit id " + String(max_qubit) + " >= required_num_qubits")
    assert_equal(len(m.meas_qubits), m.num_results)
    for r in m.records:
        assert_true(r >= 0 and r < m.num_results, "recorded result " + String(r) + " was never written")
    return m^


def readback(m: QirModule) -> Circuit:
    """The circuit the module's body calls describe (phase from its comment)."""
    var c = Circuit(m.num_qubits)
    for g in m.gates:
        var q1 = g.qubits[1] if len(g.qubits) > 1 else -1
        var q2 = g.qubits[2] if len(g.qubits) > 2 else -1
        var a = g.angles[0] if len(g.angles) > 0 else 0.0
        c.add(g.op, g.qubits[0], q1, q2, a)
    c.global_phase = m.phase
    return c^


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------
def max_diff(a: StateVector, b: StateVector) -> Float64:
    var d = 0.0
    for i in range(len(a.re)):
        d = max(d, abs(a.re[i] - b.re[i]) + abs(a.im[i] - b.im[i]))
    return d


def max_diff_up_to_phase(a: StateVector, b: StateVector) -> Float64:
    var k = 0
    for i in range(len(b.re)):
        if b.re[i] * b.re[i] + b.im[i] * b.im[i] > b.re[k] * b.re[k] + b.im[k] * b.im[k]:
            k = i
    # phase = a[k] / b[k], normalised
    var nb = b.re[k] * b.re[k] + b.im[k] * b.im[k]
    var pr = (a.re[k] * b.re[k] + a.im[k] * b.im[k]) / nb
    var pi_ = (a.im[k] * b.re[k] - a.re[k] * b.im[k]) / nb
    var nrm = sqrt(pr * pr + pi_ * pi_)
    pr /= nrm
    pi_ /= nrm
    var d = 0.0
    for i in range(len(a.re)):
        var br = pr * b.re[i] - pi_ * b.im[i]
        var bi = pr * b.im[i] + pi_ * b.re[i]
        d = max(d, abs(a.re[i] - br) + abs(a.im[i] - bi))
    return d


def generic_prep(n: Int) -> Circuit:
    """A generic (entangled, complex) input state on n qubits."""
    var c = Circuit(n)
    var a: List[Float64] = [0.7, -1.3, 2.1, 0.4, 1.2, 2.9, -0.6, 1.7]
    for q in range(n):
        c.ry(a[(2 * q) % 8], q)
        c.rz(a[(2 * q + 1) % 8], q)
    for q in range(n - 1):
        c.cx(q, q + 1)
    c.rx(0.8, n - 1)
    return c^


def qir_error(c: Circuit) -> String:
    try:
        _ = to_qir(c)
    except e:
        return String(e)
    return String("no error")


def expect_error(c: Circuit, code: String, part: String = "") raises -> String:
    var msg = qir_error(c)
    assert_true(msg.startswith(code + ":"), "expected " + code + ", got: " + msg)
    assert_true(msg.find(" Hint: ") > 0, "no hint: " + msg)
    if part.byte_length() > 0:
        assert_true(msg.find(part) >= 0, "message lacks '" + part + "': " + msg)
    return msg^


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_layering() raises:
    """The file qumo/ir/qir.mojo imports only qumo.ir (docs/ARCHITECTURE.md)."""
    var text: String
    with open("qumo/ir/qir.mojo", "r") as f:
        text = f.read()
    var n = 0
    for raw in text.split("\n"):
        var l = String(raw)
        if l.startswith("from qumo") or l.startswith("import qumo"):
            assert_true(l.startswith("from qumo.ir."), "layering: " + l)
            n += 1
    assert_true(n > 0)


def test_gate_set_and_lowering() raises:
    """Opcodes 0..33, two layouts: only qir_gate_set() gates, exact with phase."""
    var gs = qir_gate_set()
    var natives: List[Int] = [Op.X, Op.Y, Op.Z, Op.H, Op.S, Op.SDG, Op.T, Op.TDG, Op.RX, Op.RY, Op.RZ, Op.CX, Op.CZ, Op.SWAP, Op.CCX]
    for k in range(Op.CCZ + 1):
        var native = False
        for x in natives:
            if x == k:
                native = True
        assert_equal(gs.has(k), native, op_name(k))
    var worst = 0.0
    for k in range(Op.CCZ + 1):
        var a = op_arity(k)
        for layout in range(2):
            var q0 = 0 if layout == 0 else 2
            var q1 = -1
            var q2 = -1
            if a > 1:
                q1 = 1 if layout == 0 else 0
            if a > 2:
                q2 = 2 if layout == 0 else 1
            var g = Instruction.make(k, q0, q1, q2, 0.37, -2.1, 1.9)
            var c = generic_prep(3)
            var low = c.copy()
            c.append(g)
            var out = List[Instruction]()
            out.append(Instruction.make(Op.H, 0))  # qir_lower_gate appends
            var ph = qir_lower_gate(g, out)
            assert_equal(out[0].kind, Op.H)
            assert_equal(len(out) - 1, spec_calls(k), op_name(k) + ": calls")
            for j in range(1, len(out)):
                var x = out[j]
                assert_true(gs.has(x.kind) and op_is_unitary(x.kind), op_name(k) + " lowers to " + op_name(x.kind))
                assert_true(x.cond < 0, "lowered gates are unconditional")
                low.append(x)
            low.global_phase += ph
            var d = max_diff(evolve(c), evolve(low))
            worst = max(worst, d)
            assert_true(d < 1e-12, op_name(k) + " layout " + String(layout) + ": " + String(d))
    print("  lowering of 34 opcodes x 2 layouts: worst difference with phase", worst)
    # a non-unitary instruction has no lowering
    var out2 = List[Instruction]()
    var msg = String()
    try:
        _ = qir_lower_gate(Instruction.make(Op.MEASURE, 0), out2)
    except e:
        msg = String(e)
    assert_true(msg.startswith("QM-E591:") and msg.find("Hint:") > 0, msg)


def expected_example() -> String:
    var l: List[String] = [
        "%Qubit = type opaque",
        "%Result = type opaque",
        "@0 = internal constant [2 x i8] c\"c\\00\"",
        "@1 = internal constant [3 x i8] c\"c0\\00\"",
        "@2 = internal constant [3 x i8] c\"c1\\00\"",
        "",
        "define i64 @ENTRYPOINT__main() #0 {",
        "entry:",
        "  call void @__quantum__rt__initialize(i8* null)",
        "  br label %body",
        "body:",
        "  call void @__quantum__qis__h__body(%Qubit* null)",
        "  call void @__quantum__qis__cx__body(%Qubit* null, %Qubit* inttoptr (i64 1 to %Qubit*))",
        "  call void @__quantum__qis__rz__body(double 0.7853981633974483, %Qubit* inttoptr (i64 1 to %Qubit*))",
        "  br label %measurements",
        "measurements:",
        "  call void @__quantum__qis__mz__body(%Qubit* null, %Result* writeonly null)",
        "  call void @__quantum__qis__mz__body(%Qubit* inttoptr (i64 1 to %Qubit*), %Result* writeonly inttoptr (i64 1 to %Result*))",
        "  br label %output",
        "output:",
        "  call void @__quantum__rt__array_record_output(i64 2, i8* getelementptr inbounds ([2 x i8], [2 x i8]* @0, i64 0, i64 0))",
        "  call void @__quantum__rt__result_record_output(%Result* null, i8* getelementptr inbounds ([3 x i8], [3 x i8]* @1, i64 0, i64 0))",
        "  call void @__quantum__rt__result_record_output(%Result* inttoptr (i64 1 to %Result*), i8* getelementptr inbounds ([3 x i8], [3 x i8]* @2, i64 0, i64 0))",
        "  ret i64 0",
        "}",
        "",
        "declare void @__quantum__rt__initialize(i8*)",
        "declare void @__quantum__qis__h__body(%Qubit*)",
        "declare void @__quantum__qis__cx__body(%Qubit*, %Qubit*)",
        "declare void @__quantum__qis__rz__body(double, %Qubit*)",
        "declare void @__quantum__qis__mz__body(%Qubit*, %Result* writeonly) #1",
        "declare void @__quantum__rt__array_record_output(i64, i8*)",
        "declare void @__quantum__rt__result_record_output(%Result*, i8*)",
        "",
        "attributes #0 = { \"entry_point\" \"output_labeling_schema\"=\"qumo_v1\" \"qir_profiles\"=\"base_profile\" \"required_num_qubits\"=\"2\" \"required_num_results\"=\"2\" }",
        "attributes #1 = { \"irreversible\" }",
        "",
        "!llvm.module.flags = !{!0, !1, !2, !3}",
        "!0 = !{i32 1, !\"qir_major_version\", i32 1}",
        "!1 = !{i32 7, !\"qir_minor_version\", i32 0}",
        "!2 = !{i32 1, !\"dynamic_qubit_management\", i1 false}",
        "!3 = !{i32 1, !\"dynamic_result_management\", i1 false}",
    ]
    var s = String()
    for x in l:
        s += x + "\n"
    return s^


def test_example_byte_for_byte() raises:
    var c = Circuit(2, 2)
    c.h(0)
    c.cx(0, 1)
    c.rz(pi / 4, 1)
    c.measure(0, 0)
    c.measure(1, 1)
    var text = to_qir(c)
    assert_equal(text, expected_example())
    var m = scan_module(text)
    assert_equal(m.num_qubits, 2)
    assert_equal(m.num_results, 2)
    assert_equal(len(m.gates), 3)


def test_readback_all_opcodes() raises:
    """Every opcode twice (two operand orders), parsed back and simulated."""
    var c = generic_prep(3)
    for k in range(Op.CCZ + 1):
        c.add(k, 0, 1, 2, 0.37, -2.1, 1.9)
        c.add(k, 2, 0, 1, -0.2, 0.4, 0.9)
    c.global_phase = 0.3
    var text = to_qir(c)
    var m = scan_module(text)
    assert_equal(m.num_qubits, 3)
    assert_equal(m.num_results, 0)
    assert_true(m.has_phase)
    var rb = readback(m)
    var a = evolve(c)
    var b = evolve(rb)
    var d = max_diff(a, b)
    var dp = max_diff_up_to_phase(a, b)
    print("  read-back of every opcode:", len(m.gates), "calls, difference with phase", d, "up to phase", dp)
    assert_true(dp < 1e-12 and d < 1e-12, String(d))
    # the number of body calls is the sum of the per-opcode counts
    var expect = 9  # generic_prep(3): 6 rotations, 2 cx, 1 rx
    for k in range(Op.CCZ + 1):
        expect += 2 * spec_calls(k)
    assert_equal(len(m.gates), expect)


def random_circuit(mut rng: Rng, t: Int) -> Circuit:
    """Random gates over all 34 opcodes; qubits are measured (and retired) along the way."""
    var nq = 3 + t % 3
    var c = Circuit(nq, nq)
    var live = List[Int]()
    for q in range(nq):
        live.append(q)
    # a random permutation of the clbits
    var perm = List[Int]()
    for q in range(nq):
        perm.append(q)
    for q in range(nq - 1, 0, -1):
        var j = rng.below(q + 1)
        var tmp = perm[q]
        perm[q] = perm[j]
        perm[j] = tmp
    var next_bit = 0
    var ng = 25 + rng.below(30)
    for step in range(ng):
        if t % 2 == 1 and len(live) > 3 and rng.below(12) == 0:
            # measure a live qubit now; later gates act on the others only
            var at = rng.below(len(live))
            c.measure(live[at], perm[next_bit])
            next_bit += 1
            _ = live.pop(at)
            continue
        var k = rng.below(Op.CCZ + 1)
        var a = op_arity(k)
        var pick = List[Int]()
        while len(pick) < a:
            var q = live[rng.below(len(live))]
            var dup = False
            for p in pick:
                if p == q:
                    dup = True
            if not dup:
                pick.append(q)
        var ang = List[Float64]()
        for _ in range(3):
            var r = rng.below(8)
            if r == 0:
                ang.append(pi / 2)
            elif r == 1:
                ang.append(-pi)
            elif r == 2:
                ang.append(0.0)
            else:
                ang.append((rng.uniform() - 0.5) * 8.0)
        c.add(k, pick[0], pick[1] if a > 1 else -1, pick[2] if a > 2 else -1, ang[0], ang[1], ang[2])
        if rng.below(10) == 0:
            c.barrier()
        _ = step
    # measure what is left, in a random order
    while len(live) > 0:
        var at = rng.below(len(live))
        c.measure(live[at], perm[next_bit])
        next_bit += 1
        _ = live.pop(at)
    if t % 3 == 0:
        c.global_phase = (rng.uniform() - 0.5) * 4.0
    return c^


def test_readback_random_circuits() raises:
    var rng = Rng(20261205)
    var worst = 0.0
    for t in range(20):
        var c = random_circuit(rng, t)
        var text = to_qir(c)
        var m = scan_module(text)
        assert_equal(m.num_qubits, c.num_qubits)
        # measurements: in program order, results 0, 1, ...; records = last writer per clbit
        var mq = List[Int]()
        var last = List[Int](length=c.num_clbits, fill=-1)
        for g in c.ops:
            if g.kind == Op.MEASURE:
                last[g.clbit] = len(mq)
                mq.append(g.q0)
        assert_equal(len(m.meas_qubits), len(mq))
        for j in range(len(mq)):
            assert_equal(m.meas_qubits[j], mq[j])
        assert_equal(len(m.records), c.num_clbits)
        for b in range(c.num_clbits):
            assert_equal(m.records[b], last[b])
        var a = evolve(c)
        var b = evolve(readback(m))
        var d = max_diff(a, b)
        assert_true(max_diff_up_to_phase(a, b) < 1e-12, "random circuit " + String(t) + " up to phase")
        assert_true(d < 1e-12, "random circuit " + String(t) + ": " + String(d))
        worst = max(worst, d)
    print("  read-back of 20 random circuits: worst difference with phase", worst)


def test_result_mapping() raises:
    # the issue's case: results [1, 2, 0]
    var c = Circuit(3, 3)
    c.x(0)
    c.x(1)
    c.measure(0, 2)
    c.measure(1, 0)
    c.measure(2, 1)
    var m = scan_module(to_qir(c))
    assert_equal(len(m.records), 3)
    assert_equal(m.records[0], 1)
    assert_equal(m.records[1], 2)
    assert_equal(m.records[2], 0)
    assert_equal(m.meas_qubits[0], 0)
    assert_equal(m.meas_qubits[2], 2)
    # a clbit written twice records its last writer
    var d = Circuit(3, 2)
    d.x(1)
    d.measure(0, 0)
    d.measure(1, 0)
    d.measure(2, 1)
    var md = scan_module(to_qir(d))
    assert_equal(md.num_results, 3)
    assert_equal(md.records[0], 1)
    assert_equal(md.records[1], 2)
    # a measured qubit ends its timeline; gates on other qubits may follow
    var e = Circuit(2, 2)
    e.h(0)
    e.measure(0, 1)
    e.ry(1.1, 1)
    e.measure(1, 0)
    var me = scan_module(to_qir(e))
    assert_equal(len(me.gates), 2)
    assert_equal(me.records[0], 1)
    assert_equal(me.records[1], 0)


def test_angle_literals() raises:
    assert_equal(qir_double(3.0), "3.0")
    assert_equal(qir_double(1e-7), "1.0e-07")
    assert_equal(qir_double(5e-324), "5.0e-324")
    assert_equal(qir_double(-0.0), "-0.0")
    assert_equal(qir_double(0.0), "0.0")
    assert_equal(qir_double(1e16), "1.0e+16")
    assert_equal(qir_double(pi / 4), "0.7853981633974483")
    assert_equal(qir_double(-2.5), "-2.5")
    # the longest literal, 24 characters (_LITERAL_MAX in qumo/ir/qir.mojo, which sizes the text)
    assert_equal(qir_double(-2.2250738585072014e-308), "-2.2250738585072014e-308")
    var lossy = bitcast[DType.float64](UInt64(0x43663152CB82A09D))  # 4.9973449272394984e+16
    assert_equal(qir_double(lossy), "0x43663152CB82A09D")
    assert_false(decimal_denotes(string_fix(lossy), UInt64(0x43663152CB82A09D)))  # why the hex form exists
    assert_true(decimal_denotes("4.9973449272394984e+16", UInt64(0x43663152CB82A09D)))
    # the exact checker itself
    assert_true(decimal_denotes("0.1", UInt64(0x3FB999999999999A)))
    assert_false(decimal_denotes("0.1", UInt64(0x3FB9999999999999)))
    assert_true(decimal_denotes("5.0e-324", UInt64(1)))
    assert_true(decimal_denotes("2.4703282292062328e-324", UInt64(1)))  # just above half of the smallest subnormal
    assert_true(decimal_denotes("1.7976931348623157e+308", UInt64(0x7FEFFFFFFFFFFFFF)))
    assert_true(decimal_denotes("-0.0", UInt64(0x8000000000000000)))
    assert_false(decimal_denotes("1e-07", bitcast[DType.uint64](1e-7)))  # LLVM needs the '.'
    # non-finite values have no literal
    var inf = bitcast[DType.float64](UInt64(0x7FF0000000000000))
    var nan = bitcast[DType.float64](UInt64(0x7FF8000000000000))
    for v in [inf, -inf, nan]:
        var msg = String()
        try:
            _ = qir_double(v)
        except e:
            msg = String(e)
        assert_true(msg.startswith("QM-E591:") and msg.find(" Hint: ") > 0, msg)
    # edge values and 100,000 seeded bit patterns: each literal denotes the same bits
    var edge: List[UInt64] = [0, 1, 2, 0xFFFFFFFFFFFFF, 0x10000000000000, 0x7FEFFFFFFFFFFFFF, 0x3FF0000000000000, 0x3FEFFFFFFFFFFFFF, 0x4340000000000000, 0x4341C37937E08000]
    var rng = Rng(7)
    var checked = 0
    var hexes = 0
    var j = 0
    while checked < 100000 + len(edge):
        var bits: UInt64
        if j < len(edge):
            bits = edge[j]
        else:
            bits = rng.next_u64()
        j += 1
        if ((bits >> 52) & 0x7FF) == 0x7FF:
            continue  # NaN or infinite
        var v = bitcast[DType.float64](bits)
        var s = qir_double(v)
        assert_true(s.byte_length() <= 24, s)
        if s.startswith("0x"):
            assert_equal(hex_bits(s), bits)
            assert_false(decimal_denotes(string_fix(v), bits), "hex used without need: " + s)
            hexes += 1
        else:
            assert_equal(s, string_fix(v))
            assert_true(decimal_denotes(s, bits), "decimal literal " + s + " does not denote bits " + String(bits))
        checked += 1
    print("  angle literals:", checked, "bit patterns exact,", hexes, "written in hex")
    # 10,000 bit patterns between 2^53 and 2^70 (9.0e15 to 1.2e21), uniform in the exponent:
    # the decade where String(Float64) drops a digit, so the hex form is needed often there
    var drng = Rng(16)
    var dhex = 0
    for _ in range(10000):
        var e = UInt64(1023 + 53 + drng.below(17))
        var sign = UInt64(drng.below(2)) << 63
        var bits = sign | (e << 52) | (drng.next_u64() & 0xFFFFFFFFFFFFF)
        var v = bitcast[DType.float64](bits)
        var s = qir_double(v)
        assert_true(s.byte_length() <= 24, s)
        if s.startswith("0x"):
            assert_equal(hex_bits(s), bits)
            assert_false(decimal_denotes(string_fix(v), bits), "hex used without need: " + s)
            dhex += 1
        else:
            assert_equal(s, string_fix(v))
            assert_true(decimal_denotes(s, bits), "decimal literal " + s + " does not denote bits " + String(bits))
    assert_true(dhex > 100, "the 1e16..1e21 decade needs the hex form: " + String(dhex))
    print("  angle literals in 2^53..2^70: 10000 bit patterns exact,", dhex, "written in hex")


def test_errors() raises:
    """Each error row raises its code with a hint; the first failing check wins."""
    # validate(): QM-E001, E002, E003
    var c1 = Circuit(1)
    c1.add(Op.X, 1)
    _ = expect_error(c1, "QM-E001")
    var c2 = Circuit(2)
    c2.add(Op.CX, 0, 0)
    _ = expect_error(c2, "QM-E002")
    var c3 = Circuit(1, 1)
    c3.x(0)
    c3.c_if(3, 1)
    _ = expect_error(c3, "QM-E003")
    # unbound parameter
    var p = Circuit(1)
    var t = p.parameter("t")
    p.rx(t, 0)
    _ = expect_error(p, "QM-E102")
    # limits
    _ = expect_error(Circuit(LIMIT + 1), "QM-E592", "1048577")
    _ = expect_error(Circuit(1, LIMIT), "QM-E592")
    # Base Profile: operation after measurement, second measurement, reset after use, conditions
    var g = Circuit(1, 1)
    g.measure(0, 0)
    g.x(0)
    _ = expect_error(g, "QM-E590", "#1 'x'")
    var mm = Circuit(1, 2)
    mm.measure(0, 0)
    mm.measure(0, 1)
    _ = expect_error(mm, "QM-E590", "#1 'measure'")
    var r = Circuit(1)
    r.x(0)
    r.reset(0)
    _ = expect_error(r, "QM-E590", "#1 'reset'")
    var r2 = Circuit(1, 1)
    r2.measure(0, 0)
    r2.reset(0)
    _ = expect_error(r2, "QM-E590", "#1 'reset'")
    var cd = Circuit(2, 1)
    cd.measure(0, 0)
    cd.x(1)
    cd.c_if(0, 1)
    _ = expect_error(cd, "QM-E590", "#1 'x' is classically conditioned (on clbit 0)")
    var cr = Circuit(2, 2)
    cr.measure(0, 0)
    cr.measure(1, 1)
    cr.barrier()
    var bits: List[Int] = [0, 1]
    var vals: List[Int] = [1, 0]
    cr.c_if_register(bits, vals)
    _ = expect_error(cr, "QM-E590", "#2 'barrier' is classically conditioned (on a register condition)")
    var hc = Circuit(1, 1)  # a register condition built by hand, with no clbit in `cond`
    hc.x(0)
    hc.ops[0].cond_reg = 0
    hc.measure(0, 0)
    var mh = expect_error(hc, "QM-E590", "#0 'x' is classically conditioned (on a register condition)")
    assert_true(mh.find("clbit -1") < 0, mh)
    var nz = Circuit(1, 1)
    nz.depolarize1(0.1, 0)
    nz.c_if(0, 1)
    nz.measure(0, 0)
    _ = expect_error(nz, "QM-E590", "#0")
    # QM-E591: unwritten clbit, measurement outside the register, non-finite angle, no QIR form
    var u = Circuit(2, 3)
    u.measure(0, 0)
    u.measure(1, 2)
    _ = expect_error(u, "QM-E591", "clbit 1")
    var o = Circuit(1, 1)
    o.measure(0, 0)
    o.ops[0].clbit = 5
    _ = expect_error(o, "QM-E591", "clbit 5")
    var o2 = Circuit(1, 1)
    o2.measure(0, 0)
    o2.ops[0].clbit = -1
    _ = expect_error(o2, "QM-E591", "clbit -1")
    var inf = bitcast[DType.float64](UInt64(0x7FF0000000000000))
    var nan = bitcast[DType.float64](UInt64(0x7FF8000000000000))
    var na = Circuit(1)
    na.rx(nan, 0)
    _ = expect_error(na, "QM-E591", "#0 'rx'")
    var ia = Circuit(1)
    ia.x(0)
    ia.u(0.1, 0.2, -inf, 0)
    _ = expect_error(ia, "QM-E591", "#1 'u'")
    for kind in [34, 39, 43, 63, 99, -1, -7]:
        var bad = Circuit(1)
        bad.add(kind, 0)
        _ = expect_error(bad, "QM-E591", "opcode " + String(kind))
    # first failing check wins
    var w1 = Circuit(1)
    var tw = w1.parameter("t")
    w1.rx(tw, 0)
    w1.add(Op.X, 4)
    _ = expect_error(w1, "QM-E001")  # validate() before QM-E102
    var w2 = Circuit(LIMIT + 1)
    var tw2 = w2.parameter("t")
    w2.rx(tw2, 0)
    _ = expect_error(w2, "QM-E102")  # parameters before register sizes
    var w3 = Circuit(LIMIT + 1, 1)
    w3.measure(0, 0)
    w3.x(0)
    _ = expect_error(w3, "QM-E592")  # register sizes before instructions
    var w4 = Circuit(2, 2)
    w4.rx(nan, 0)
    w4.measure(1, 0)
    w4.x(1)
    _ = expect_error(w4, "QM-E591", "#0")  # program order
    var w5 = Circuit(2, 3)
    w5.measure(1, 0)
    w5.x(1)
    w5.rz(nan, 0)
    _ = expect_error(w5, "QM-E590", "#1")  # program order, and before unwritten clbits


def test_dropped_and_comments() raises:
    """Reset before first use, barriers and annotations are dropped; noise and phase become comments."""
    var c = Circuit(2, 1)
    c.reset(0)
    c.reset(0)
    c.h(0)
    c.depolarize1(0.01, 0)
    c.barrier()
    c.tick()
    c.p(0.5, 1)
    c.depolarize2(0.02, 1, 0)
    c.measure(0, 0)
    c.x_error(0.1, 0)
    c.barrier()
    var recs: List[Int] = [0]
    c.detector(recs)
    c.global_phase = 0.125
    var text = to_qir(c)
    var m = scan_module(text)
    assert_equal(len(m.gates), 2)
    assert_equal(m.gates[0].op, Op.H)
    assert_equal(m.gates[1].op, Op.RZ)
    assert_equal(m.noise_comments, 3)
    assert_true(m.has_phase)
    assert_equal(m.phase, 0.375)  # 0.125 + 0.5 / 2 from p(0.5) = e^{i 0.25} rz(0.5)
    assert_true(text.find("  ; noise channel not exported: depolarize1(0.01) q[0]\n") >= 0, text)
    assert_true(text.find("  ; noise channel not exported: depolarize2(0.02) q[1],q[0]\n") >= 0, text)  # every operand, in order
    assert_true(text.find("  ; noise channel not exported: x_error(0.1) q[0]\n") >= 0, text)
    assert_true(text.find("  ; global phase 0.375 (not expressible in QIR)\n  br label %measurements\n") >= 0, text)
    # the same circuit without what is dropped gives the same module, comments aside
    var d = Circuit(2, 1)
    d.h(0)
    d.p(0.5, 1)
    d.measure(0, 0)
    d.global_phase = 0.125
    var plain = to_qir(d)
    var stripped = String()
    for raw in text.split("\n"):
        var l = String(raw)
        if not l.startswith("  ; noise"):
            stripped += l + "\n"
    assert_equal(String(stripped[byte=0:stripped.byte_length() - 1]), plain)
    # no measurement: zero results, an empty array, no mz
    var nm = Circuit(2)
    nm.h(0)
    var tn = to_qir(nm)
    var mn = scan_module(tn)
    assert_equal(mn.num_results, 0)
    assert_equal(len(mn.records), 0)
    assert_true(tn.find("mz") < 0 and tn.find("attributes #1") < 0, tn)
    assert_true(tn.find("array_record_output(i64 0, ") >= 0, tn)
    # a zero phase gets no comment
    var zp = Circuit(1)
    zp.p(0.5, 0)
    zp.global_phase = -0.25
    assert_true(to_qir(zp).find("global phase") < 0)
    # an empty circuit
    var e = scan_module(to_qir(Circuit(0)))
    assert_equal(e.num_qubits, 0)
    assert_equal(len(e.gates), 0)


def bit_flip(name: String) raises -> KrausChannel:
    var k = KrausChannel(name, 1)
    var s0 = sqrt(0.9)
    var s1 = sqrt(0.1)
    var k0: List[Float64] = [s0, 0.0, 0.0, s0]
    var k1: List[Float64] = [0.0, s1, s1, 0.0]
    k.add_real(k0^)
    k.add_real(k1^)
    return k^


def test_determinism_and_hostile_names() raises:
    var hostile = "x\"\n}\n@evil"
    var a = Circuit(2, 2)
    a.h(0)
    a.apply_channel(bit_flip("flip"), 1)
    a.crx(0.3, 0, 1)
    a.measure(0, 0)
    a.measure(1, 1)
    var b = Circuit(2, 2, hostile)
    b.h(0)
    b.apply_channel(bit_flip(hostile), 1)
    b.crx(0.3, 0, 1)
    b.measure(0, 0)
    b.measure(1, 1)
    var ta = to_qir(a)
    assert_equal(to_qir(a), ta)  # two runs, same bytes
    assert_equal(to_qir(b), ta)  # names change nothing
    assert_true(ta.find("evil") < 0 and ta.find("flip") < 0)
    assert_true(ta.find("  ; noise channel not exported: kraus1 q[1]\n") >= 0, ta)
    _ = scan_module(ta)  # printable ASCII and newlines only


def test_limits() raises:
    """2^20 calls (records included) and 2^20 qubits at most."""
    var c = Circuit(1)
    for _ in range(LIMIT - 2):  # + initialize + array record = 2^20 calls
        c.x(0)
    var text = to_qir(c)
    assert_true(text.endswith("!3 = !{i32 1, !\"dynamic_result_management\", i1 false}\n"))
    assert_equal(text.count("  call void @__quantum__qis__x__body(%Qubit* null)\n"), LIMIT - 2)
    c.x(0)
    var mx = expect_error(c, "QM-E592", "#1048574 'x'")
    assert_true(mx.find("noise") < 0, mx)  # no noise: the hint does not suggest dropping it
    var wide = to_qir(Circuit(LIMIT))
    assert_true(wide.find("\"required_num_qubits\"=\"1048576\"") >= 0)
    var mq = expect_error(Circuit(LIMIT + 1), "QM-E592")
    assert_true(mq.find("noise") < 0, mq)  # register sizes: dropping noise cannot help
    # records count: 2^20 - 2 clbits fit with no other call; each must be written
    var mc = expect_error(Circuit(1, LIMIT - 1), "QM-E592")
    assert_true(mc.find("noise") < 0, mc)
    _ = expect_error(Circuit(1, LIMIT - 2), "QM-E591", "clbit 0")
    var neg = Circuit(-1)
    _ = expect_error(neg, "QM-E592")
    var negc = Circuit(1, -3)
    _ = expect_error(negc, "QM-E592")
    # a lowered gate counts its calls: 2 + 13 n <= 2^20 for ccz
    var n = (LIMIT - 2) // 13
    var z = Circuit(3)
    for _ in range(n):
        z.ccz(0, 1, 2)
    var tz = to_qir(z)
    assert_equal(tz.count("\n  call void @"), 2 + 13 * n)
    z.ccz(0, 1, 2)
    _ = expect_error(z, "QM-E592", "#" + String(n) + " 'ccz'")
    # measurements and records count: 4 qubits measured into 4 clbits after the x gates
    var mm = Circuit(4, 4)
    for _ in range(LIMIT - 2 - 4 - 4):
        mm.x(0)
    for q in range(4):
        mm.measure(q, q)
    assert_equal(to_qir(mm).count("\n  call void @"), LIMIT)
    mm.ops.insert(0, Instruction.make(Op.X, 0))
    _ = expect_error(mm, "QM-E592", "#" + String(len(mm.ops) - 1) + " 'measure'")
    # noise comments count
    var nz = Circuit(1)
    for _ in range(LIMIT - 2):
        nz.depolarize1(0.01, 0)
    assert_equal(to_qir(nz).count("  ; noise channel not exported: depolarize1(0.01) q[0]\n"), LIMIT - 2)
    nz.depolarize1(0.01, 0)
    var mn = expect_error(nz, "QM-E592", "#1048574 'depolarize1'")
    assert_true(mn.find("remove its noise channels (1048575 of the lines are noise comments") >= 0, mn)
    # the phase comment counts
    var ph = Circuit(1)
    for _ in range(LIMIT - 3):
        ph.x(0)
    ph.global_phase = 0.5
    assert_true(to_qir(ph).find("  ; global phase 0.5 (not expressible in QIR)\n") >= 0)
    ph.x(0)
    var mp = expect_error(ph, "QM-E592", "the global phase comment")
    assert_true(mp.find("noise") < 0, mp)


def test_worst_case_size() raises:
    """At the limit, each line kind at its longest stays below the documented 2^20 * 220 + 4096
    bytes and within the size export_qir reserves before writing (else QM-E593): ccx, mz and
    record pairs, noise comments, rotations (native and lowered) with 24-character angles and
    the phase comment, and mz calls with 7-digit results."""
    var bound = LIMIT * 220 + 4096
    var top = LIMIT - 1
    # ccx on three 7-digit ids
    var a = Circuit(LIMIT)
    for _ in range(LIMIT - 2):
        a.ccx(top, top - 1, top - 2)
    var ta = to_qir(a)
    print("  worst case, ccx on 7-digit ids:", ta.byte_length(), "bytes,", Float64(ta.byte_length()) / Float64(LIMIT), "per line")
    assert_true(ta.byte_length() <= bound, String(ta.byte_length()))
    # measurement and record pairs: 7-digit qubits, 6-digit results and labels
    var k = (LIMIT - 2) // 2
    var b = Circuit(LIMIT, k)
    for j in range(k):
        b.measure(top - j, j)
    var tb = to_qir(b)
    print("  worst case, mz and record pairs:", tb.byte_length(), "bytes,", Float64(tb.byte_length()) / Float64(LIMIT), "per line")
    assert_true(tb.byte_length() <= bound, String(tb.byte_length()))
    # noise comments with three 24-character numbers
    var w = -2.2250738585072014e-308
    var c = Circuit(LIMIT)
    for _ in range(LIMIT - 2):
        c.pauli_channel_1(w, w, w, top)
    var tc = to_qir(c)
    print("  worst case, noise comments:", tc.byte_length(), "bytes,", Float64(tc.byte_length()) / Float64(LIMIT), "per line")
    assert_true(tc.byte_length() <= bound, String(tc.byte_length()))
    assert_true(tc.find("  ; noise channel not exported: pauli_channel_1(-2.2250738585072014e-308,-2.2250738585072014e-308,-2.2250738585072014e-308) q[1048575]\n") >= 0)
    # rotations with a 24-character angle on 7-digit ids, and the phase comment: exactly 2^20 lines
    var r = Circuit(LIMIT)
    for i in range(LIMIT - 3):
        if i % 3 == 0:
            r.rx(w, top)
        elif i % 3 == 1:
            r.ry(w, top - 1)
        else:
            r.rz(w, top - 2)
    r.global_phase = w
    var tr = to_qir(r)
    print("  worst case, rotations with 24-character angles:", tr.byte_length(), "bytes,", Float64(tr.byte_length()) / Float64(LIMIT), "per line")
    assert_true(tr.byte_length() <= bound, String(tr.byte_length()))
    assert_true(tr.find("  call void @__quantum__qis__ry__body(double -2.2250738585072014e-308, %Qubit* inttoptr (i64 1048574 to %Qubit*))\n") >= 0)
    assert_true(tr.find("  ; global phase -2.2250738585072014e-308 (not expressible in QIR)\n") >= 0)
    # u lowered to rz ry rz, each with a 24-character angle, and the phase comment
    var nu = (LIMIT - 3) // 3
    var u = Circuit(LIMIT)
    for _ in range(nu):
        u.u(w, w, w, top)
    var tu = to_qir(u)
    print("  worst case, u lowered with 24-character angles:", tu.byte_length(), "bytes,", Float64(tu.byte_length()) / Float64(LIMIT), "per line")
    assert_true(tu.byte_length() <= bound, String(tu.byte_length()))
    assert_equal(tu.count("  call void @__quantum__qis__rz__body(double -2.2250738585072014e-308, %Qubit* inttoptr (i64 1048575 to %Qubit*))\n"), 2 * nu)
    assert_equal(tu.count("  call void @__quantum__qis__ry__body(double -2.2250738585072014e-308, %Qubit* inttoptr (i64 1048575 to %Qubit*))\n"), nu)
    assert_true(tu.find("  ; global phase ") >= 0)
    # measurements of 7-digit qubits with results up to 7 digits, all into clbit 0
    var mz = Circuit(LIMIT, 1)
    for j in range(LIMIT - 3):  # + initialize, array record, one record = 2^20 lines
        mz.measure(top - j, 0)
    var tm = to_qir(mz)
    print("  worst case, mz with 7-digit results:", tm.byte_length(), "bytes,", Float64(tm.byte_length()) / Float64(LIMIT), "per line")
    assert_true(tm.byte_length() <= bound, String(tm.byte_length()))
    assert_true(tm.find("  call void @__quantum__qis__mz__body(%Qubit* inttoptr (i64 48575 to %Qubit*), %Result* writeonly inttoptr (i64 1000000 to %Result*))\n") >= 0)
    assert_true(tm.find("  call void @__quantum__rt__result_record_output(%Result* inttoptr (i64 1048572 to %Result*), ") >= 0)


def test_reserved_size_fixed_part() raises:
    """The lines written once at their longest: every callee declared, 7-digit qubit ids,
    24-character angles and the phase comment. Only the result count, results 0 and 1 and the
    label index are shorter than their bound: 68 bytes to spare with one measurement, 50 with two
    into one clbit. So a part of more than 50 bytes missing from the reserved size (the phase
    comment, the module flags) fails here with QM-E593."""
    var w = -2.2250738585072014e-308
    var top = LIMIT - 1
    for m in range(1, 3):
        var c = Circuit(LIMIT, 1)
        for i in range(1, 16):  # each gate callee of the table once
            c.add(qis_op(i), top, top - 1, top - 2, w)
        for j in range(m):
            c.measure(top - j, 0)
        c.global_phase = w
        var t = to_qir(c)
        print("  every callee and the phase,", m, "measurement(s) into one clbit:", t.byte_length(), "bytes")
        _ = scan_module(t)
        assert_equal(t.count("\ndeclare void @"), QIS_COUNT)
        assert_true(t.find("  ; global phase -2.2250738585072014e-308 (not expressible in QIR)\n") >= 0)


# ---------------------------------------------------------------------------
# The meaning of each QIS call, from the Q# standard library (not from QUMO)
# ---------------------------------------------------------------------------
def qsharp_column(i: Int, theta: Float64, j: Int, mut re: List[Float64], mut im: List[Float64]) raises:
    """Column j of the matrix of QIS callee i (index into qis_names()), in QUMO's basis order:
    operand o of the call is qubit o, basis index = sum_o bit(o) * 2^o.

    Written from the Q# standard library of QDK 1.34.0,
    https://github.com/microsoft/qdk/blob/v1.34.0/library/std/src/Std/Intrinsic.qs, where each
    operation's documentation gives its matrix and its body calls the QIR function:
    X/Y/Z/H call x/y/z/h__body; S, Adjoint S call s__body, s__adj (S = diag(1, i)); T, Adjoint T
    call t__body, t__adj (T = diag(1, e^{i pi/4})); Rx/Ry/Rz(theta, q) call rx/ry/rz__body(theta,
    q) with R_a(theta) = e^{-i theta sigma_a / 2}; CNOT(control, target) calls cx__body(control,
    target) (= Controlled X([control], target)); Controlled Z([c], q) calls cz__body(c, q);
    SWAP(q1, q2) calls swap__body(q1, q2); CCNOT(control1, control2, target) calls
    ccx__body(control1, control2, target)."""
    var d = 2
    if i >= 9 and i <= 11:
        d = 4
    elif i == 12:
        d = 8
    re.clear()
    im.clear()
    for _ in range(d):
        re.append(0.0)
        im.append(0.0)
    var b0 = j & 1
    var b1 = (j >> 1) & 1
    var c2 = cos(theta / 2)
    var s2 = sin(theta / 2)
    var r = 1.0 / sqrt(2.0)
    if i == 1:  # X = [[0, 1], [1, 0]]
        re[1 - j] = 1.0
    elif i == 2:  # Y = [[0, -i], [i, 0]]
        im[1 - j] = 1.0 if j == 0 else -1.0
    elif i == 3:  # Z = diag(1, -1)
        re[j] = 1.0 if j == 0 else -1.0
    elif i == 4:  # H = [[1, 1], [1, -1]] / sqrt 2
        re[0] = r
        re[1] = r if j == 0 else -r
    elif i == 5 or i == 6:  # S = diag(1, i); its adjoint diag(1, -i)
        if j == 0:
            re[0] = 1.0
        else:
            im[1] = 1.0 if i == 5 else -1.0
    elif i == 7 or i == 8:  # T = diag(1, e^{i pi/4}); its adjoint diag(1, e^{-i pi/4})
        if j == 0:
            re[0] = 1.0
        else:
            re[1] = r
            im[1] = r if i == 7 else -r
    elif i == 9:  # CNOT: target (operand 1) flips when control (operand 0) is 1
        re[b0 + 2 * (b1 ^ b0)] = 1.0
    elif i == 10:  # Controlled Z: -1 on |11>
        re[j] = -1.0 if (b0 == 1 and b1 == 1) else 1.0
    elif i == 11:  # SWAP
        re[b1 + 2 * b0] = 1.0
    elif i == 12:  # CCNOT: target (operand 2) flips when both controls are 1
        re[j ^ (4 if (b0 == 1 and b1 == 1) else 0)] = 1.0
    elif i == 13:  # Rx = [[c, -i s], [-i s, c]]
        re[j] = c2
        im[1 - j] = -s2
    elif i == 14:  # Ry = [[c, -s], [s, c]]
        re[j] = c2
        re[1 - j] = s2 if j == 0 else -s2
    elif i == 15:  # Rz = diag(e^{-i theta/2}, e^{i theta/2})
        re[j] = c2
        im[j] = -s2 if j == 0 else s2
    else:
        raise Error("no gate callee " + String(i))


def test_gate_meanings_from_qsharp() raises:
    """Each gate callee, read back by the scanner as the QUMO opcode qis_op(i), has the matrix
    the Q# standard library gives it, exactly, global phase included."""
    var thetas: List[Float64] = [0.37, -2.1, 3.0]
    var re = List[Float64]()
    var im = List[Float64]()
    var worst = 0.0
    var no_params = List[Float64]()
    for i in range(1, 16):
        var k = qis_op(i)
        var n = op_arity(k)
        assert_equal(len(qis_signature(i).split("%Qubit*")) - 1, n, qis_names()[i])
        for t in range(3 if i >= 13 else 1):
            var theta = thetas[t]
            for j in range(1 << n):
                qsharp_column(i, theta, j, re, im)
                var c = Circuit(n)
                c.add(k, 0, 1 if n > 1 else -1, 2 if n > 2 else -1, theta)
                var sv = StateVector.basis(n, j)
                evolve_into(sv, c, no_params)
                for r in range(1 << n):
                    var e = abs(sv.re[r] - re[r]) + abs(sv.im[r] - im[r])
                    worst = max(worst, e)
                    assert_true(e < 1e-15, qis_names()[i] + " theta " + String(theta) + " column " + String(j) + " row " + String(r) + ": QUMO " + String(sv.re[r]) + "+" + String(sv.im[r]) + "i, Q# " + String(re[r]) + "+" + String(im[r]) + "i")
    print("  15 QIS gates against the Q# definitions: worst entry difference", worst)


# ---------------------------------------------------------------------------
# Base Profile rule through every operand
# ---------------------------------------------------------------------------
def test_operands_after_measurement() raises:
    """QM-E590 whichever operand of a gate holds a measured qubit, native or lowered; reset
    after a use through any operand; `id` is a gate (it emits no call)."""
    for pos in range(2):  # cx: control, then target
        var c = Circuit(2, 1)
        c.measure(pos, 0)
        c.cx(0, 1)
        _ = expect_error(c, "QM-E590", "#1 'cx' acts on qubit " + String(pos) + " ")
    var three: List[Int] = [Op.CCX, Op.CSWAP, Op.CCZ]
    for k in three:
        for pos in range(3):
            var c = Circuit(3, 1)
            c.measure(pos, 0)
            c.add(k, 0, 1, 2)
            _ = expect_error(c, "QM-E590", "#1 '" + op_name(k) + "' acts on qubit " + String(pos) + " ")
    var lowered: List[Int] = [Op.CP, Op.CRZ, Op.ISWAP, Op.RZZ, Op.CY, Op.ECR]
    for k in lowered:
        for pos in range(2):
            var c = Circuit(2, 1)
            c.measure(pos, 0)
            c.add(k, 0, 1, -1, 0.3)
            _ = expect_error(c, "QM-E590", "#1 '" + op_name(k) + "' acts on qubit " + String(pos) + " ")
    # the qubit measured is the one named, not another operand
    var g = Circuit(3, 1)
    g.h(2)
    g.measure(2, 0)
    g.ccx(0, 1, 2)
    _ = expect_error(g, "QM-E590", "#2 'ccx' acts on qubit 2 ")
    # reset after a use as the 2nd or 3rd operand
    var two: List[Int] = [Op.CX, Op.SWAP, Op.CP]
    for k in two:
        var c = Circuit(2)
        c.add(k, 0, 1, -1, 0.3)
        c.reset(1)
        _ = expect_error(c, "QM-E590", "#1 'reset' resets qubit 1 ")
    for k in three:
        for pos in range(1, 3):
            var c = Circuit(3)
            c.add(k, 0, 1, 2)
            c.reset(pos)
            _ = expect_error(c, "QM-E590", "#1 'reset' resets qubit " + String(pos) + " ")
    # `id` counts as a use and as a gate after a measurement, though it writes no call
    var i1 = Circuit(1, 1)
    i1.measure(0, 0)
    i1.id(0)
    _ = expect_error(i1, "QM-E590", "#1 'id' acts on qubit 0 ")
    var i2 = Circuit(1)
    i2.id(0)
    i2.reset(0)
    _ = expect_error(i2, "QM-E590", "#1 'reset' resets qubit 0 ")
    var i3 = Circuit(1)
    i3.id(0)
    assert_equal(len(scan_module(to_qir(i3)).gates), 0)
    # randomized: random gates, one measurement, gates on the other qubits, then a gate with
    # the measured qubit at a random operand; and a reset of a random operand after a gate
    var rng = Rng(590)
    var hit = List[Int](length=3, fill=0)
    var hit_reset = List[Int](length=3, fill=0)
    for t in range(90):
        var nq = 4 + t % 3
        var c = Circuit(nq, 1)
        for _ in range(rng.below(8)):
            var k = rng.below(Op.CCZ + 1)
            var pick = List[Int]()
            while len(pick) < op_arity(k):
                var q = rng.below(nq)
                if q not in pick:
                    pick.append(q)
            c.add(k, pick[0], pick[1] if len(pick) > 1 else -1, pick[2] if len(pick) > 2 else -1, 0.3, -0.7, 1.1)
        var m = rng.below(nq)
        c.measure(m, 0)
        for _ in range(rng.below(4)):  # allowed: gates on the other qubits
            var q = (m + 1 + rng.below(nq - 1)) % nq
            c.rx(0.2, q)
        var k = rng.below(Op.CCZ + 1)
        if t % 3 == 0:
            k = Op.CCX + rng.below(3)  # ccx cswap ccz: three operands
        var a = op_arity(k)
        var pos = rng.below(a)
        var operands = List[Int]()
        while len(operands) < a:
            if len(operands) == pos:
                operands.append(m)
                continue
            var q = rng.below(nq)
            if q != m and q not in operands:
                operands.append(q)
        var at = len(c.ops)
        c.add(k, operands[0], operands[1] if a > 1 else -1, operands[2] if a > 2 else -1, 0.3, -0.7, 1.1)
        c.measure((m + 1) % nq, 0)  # after it: the first failing instruction wins
        _ = expect_error(c, "QM-E590", "#" + String(at) + " '" + op_name(k) + "' acts on qubit " + String(m) + " ")
        hit[pos] += 1
        # reset after a use through operand `rpos` of a gate
        var kr = Op.CX + rng.below(Op.CCZ - Op.CX + 1)  # 2 or 3 qubits
        if t % 3 == 0:
            kr = Op.CCX + rng.below(3)
        var ar = op_arity(kr)
        var r = Circuit(nq)
        var ops2 = List[Int]()
        while len(ops2) < ar:
            var q = rng.below(nq)
            if q not in ops2:
                ops2.append(q)
        r.add(kr, ops2[0], ops2[1], ops2[2] if ar > 2 else -1, 0.4)
        var rpos = rng.below(ar)
        r.reset(ops2[rpos])
        _ = expect_error(r, "QM-E590", "#1 'reset' resets qubit " + String(ops2[rpos]) + " ")
        hit_reset[rpos] += 1
    for p in range(3):
        assert_true(hit[p] > 0 and hit_reset[p] > 0, "operand position " + String(p) + " not covered")
    print("  measured qubit at operand 0/1/2:", hit[0], hit[1], hit[2], "; reset after use via operand 0/1/2:", hit_reset[0], hit_reset[1], hit_reset[2])


def test_wide_register_labels() raises:
    """120 clbits: output labels of 1, 2 and 3 digits, records in a permuted order."""
    var n = 120
    var c = Circuit(n, n)
    for q in range(n):
        if q % 3 == 0:
            c.x(q)
    for q in range(n):
        c.measure(q, (q * 7) % n)  # 7 and 120 are coprime: a permutation
    var text = to_qir(c)
    var m = scan_module(text)  # label sizes, label texts, records
    assert_equal(m.num_results, n)
    assert_equal(len(m.records), n)
    for q in range(n):
        assert_equal(m.records[(q * 7) % n], q)  # clbit (7q mod n) records result q
    assert_true(text.find("@1 = internal constant [3 x i8] c\"c0\\00\"\n") >= 0)
    assert_true(text.find("@11 = internal constant [4 x i8] c\"c10\\00\"\n") >= 0)
    assert_true(text.find("@101 = internal constant [5 x i8] c\"c100\\00\"\n") >= 0)
    assert_true(text.find("i8* getelementptr inbounds ([5 x i8], [5 x i8]* @120, i64 0, i64 0))\n") >= 0)


def test_global_phase_and_large_angles() raises:
    """A non-finite global phase is QM-E591; u's phase f/2 + l/2 stays finite."""
    var inf = bitcast[DType.float64](UInt64(0x7FF0000000000000))
    var nan = bitcast[DType.float64](UInt64(0x7FF8000000000000))
    for v in [nan, inf, -inf]:
        var c = Circuit(1)
        c.x(0)
        c.global_phase = v
        _ = expect_error(c, "QM-E591", "global phase")
    var u = Circuit(1)
    u.u(0.5, 1e308, 1e308, 0)
    var t = to_qir(u)
    var m = scan_module(t)
    assert_true(m.has_phase)
    assert_equal(m.phase, 1e308)
    # a sum of finite phases past the largest double reads inf (comment only; the module is valid)
    var u2 = Circuit(1)
    u2.u(0.5, 1.5e308, 1.5e308, 0)
    u2.u(0.5, 1.5e308, 1.5e308, 0)
    assert_true(to_qir(u2).find("  ; global phase inf (not expressible in QIR)\n") >= 0)


def test_lower_gate_refuses_conditions() raises:
    """The gates of qir_lower_gate carry no condition, so a conditioned input is QM-E590."""
    var c = Circuit(2, 2)
    c.sx(0)
    c.c_if(0, 1)
    c.cx(0, 1)
    var bits: List[Int] = [0, 1]
    var vals: List[Int] = [1, 1]
    c.c_if_register(bits, vals)
    for i in range(2):
        var out = List[Instruction]()
        var msg = String()
        try:
            _ = qir_lower_gate(c.ops[i], out)
        except e:
            msg = String(e)
        assert_true(msg.startswith("QM-E590:") and msg.find(" Hint: ") > 0, msg)
        assert_equal(len(out), 0)


def test_symbolic_angle_of_another_circuit() raises:
    """A parameter of another circuit: num_params() is 0, the instruction is still symbolic."""
    var other = Circuit(1)
    var t = other.parameter("t")
    var c = Circuit(1)
    c.rx(t, 0)
    assert_equal(c.num_params(), 0)
    _ = expect_error(c, "QM-E102", "#0 'rx' has a symbolic angle")


def test_export_counts() raises:
    """The result of export_qir: the text of to_qir and the counts of its two attributes (one
    source for the MCP tool); with an overwritten clbit, results (3) differ from clbits (2)."""
    var d = Circuit(3, 2)
    d.x(1)
    d.measure(0, 0)
    d.measure(1, 0)
    d.measure(2, 1)
    var e = export_qir(d)
    assert_equal(e.text, to_qir(d))
    var m = scan_module(e.text)
    assert_equal(e.num_qubits, m.num_qubits)
    assert_equal(e.num_results, m.num_results)
    assert_equal(e.num_results, 3)
    assert_equal(e.num_qubits, 3)


def test_clbit_count_overflow() raises:
    """A clbit count near Int.MAX is QM-E592, not an overflow (no addition on it)."""
    var ns: List[Int] = [Int.MAX, Int.MAX - 1, Int.MAX - 2, LIMIT - 1]
    for n in ns:
        _ = expect_error(Circuit(1, n), "QM-E592", "clbits")


def main() raises:
    test_layering()
    test_gate_set_and_lowering()
    test_example_byte_for_byte()
    test_readback_all_opcodes()
    test_readback_random_circuits()
    test_result_mapping()
    test_angle_literals()
    test_errors()
    test_dropped_and_comments()
    test_determinism_and_hostile_names()
    test_limits()
    test_gate_meanings_from_qsharp()
    test_operands_after_measurement()
    test_wide_register_labels()
    test_global_phase_and_large_angles()
    test_lower_gate_refuses_conditions()
    test_symbolic_angle_of_another_circuit()
    test_export_counts()
    test_clbit_count_overflow()
    test_worst_case_size()
    test_reserved_size_fixed_part()
    print("test_qir_export OK")
