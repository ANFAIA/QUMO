"""Numbers that must read back: `float_text` (qumo.core.json) and the writers that use it.

Mojo 1.2.0's `String(Float64)` gets some whole numbers wrong: for |v| from 2^54 to below
2^129 with an odd significand m it can return the midpoint (2m +- 1) * 2^(e-1) between v and
a neighbour, which a correctly rounded reader takes to the even neighbour. So `to_qasm`,
`to_qasm2` and circuit and program JSON changed such a value by one ulp
(`rx(4.9973449272394984e16)` was written `rx(4.997344927239498e+16)`). `float_text` keeps
`String(v)` where it is right and otherwise writes the shortest decimal that reads back.

Oracles, neither of them Mojo's float printer or parser:
  * the expected texts in `REPR_TABLE` and the end-to-end checks are what Python's `repr`
    writes for these doubles (shortest round trip, the nearest among equals);
  * `number_denotes` (qumo.testing.exact_decimal) decides in big-integer arithmetic whether a
    decimal text rounds to the double with given bits.
"""

from std.math import pi
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true

from qumo.core.json import float_text, json_number, parse_json, JsonWriter
from qumo.core.rng import Rng
from qumo.ir.json import circuit_from_json, circuit_to_json, program_to_json, program_from_json
from qumo.ir.qasm import parse_qasm, parse_qasm_program, to_qasm
from qumo.ir.qasm2 import to_qasm2
from qumo.testing.exact_decimal import number_denotes

comptime HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
comptime PRINTER_FIXED = " (if Mojo's String(Float64) is now right here, the fallback of float_text can go)"


def _bits(v: Float64) -> UInt64:
    return bitcast[DType.uint64](v)


def _f(bits: UInt64) -> Float64:
    return bitcast[DType.float64](bits)


def _sig_digits(s: String) -> Int:
    """Significant digits of a decimal text (`-4.997e+16` -> 4)."""
    var bs = s.as_bytes()
    var digits = String()
    for i in range(len(bs)):
        var c = Int(bs[i])
        if c == ord("e") or c == ord("E"):
            break
        if c >= ord("0") and c <= ord("9"):
            digits += String(unsafe_from_utf8=bs[i:i + 1])
    var db = digits.as_bytes()
    var a = 0
    while a < len(db) and Int(db[a]) == ord("0"):
        a += 1
    var b = len(db)
    while b > a and Int(db[b - 1]) == ord("0"):
        b -= 1
    return b - a


def _cut_one_digit(t: String, up: Bool) raises -> String:
    """`t` (`-d.ddde+X`, two or more significant digits) cut to one digit fewer: towards
    zero, or away from zero when `up`. If no text with fewer digits denotes v, neither of
    these does (any shorter decimal near `t` lies outside them or is one of them), so
    together they test that `t` is the shortest."""
    var neg = t.startswith("-")
    var bs = t.as_bytes()
    var e = t.find("e")
    var digits = List[Int]()
    for i in range(1 if neg else 0, e):
        var c = Int(bs[i])
        if c != ord("."):
            digits.append(c - ord("0"))
    var x = Int(String(t[byte=e + 2:]))
    if Int(bs[e + 1]) == ord("-"):
        x = -x
    _ = digits.pop()
    if up:
        var i = len(digits) - 1
        while i >= 0 and digits[i] == 9:
            digits[i] = 0
            i -= 1
        if i >= 0:
            digits[i] += 1
        else:
            digits.insert(0, 1)
            _ = digits.pop()
            x += 1
    var s = String("-") if neg else String()
    s += String(digits[0])
    if len(digits) > 1:
        s += "."
        for i in range(1, len(digits)):
            s += String(digits[i])
    return s + ("e+" if x >= 0 else "e-") + String(abs(x))


def _assert_shortest(t: String, bits: UInt64) raises:
    if _sig_digits(t) < 2:
        return
    assert_false(number_denotes(_cut_one_digit(t, False), bits), "shorter text " + _cut_one_digit(t, False) + " also denotes " + t)
    assert_false(number_denotes(_cut_one_digit(t, True), bits), "shorter text " + _cut_one_digit(t, True) + " also denotes " + t)


def _has(text: String, part: String) raises:
    assert_true(text.find(part) >= 0, "missing '" + part + "' in:\n" + text)


def _hex(bits: UInt64) -> String:
    return hex(bits)


# Doubles that String(Float64) gets wrong, with Python's repr of each: the issue's value,
# the first failure of each binary exponent 54..73 in a scan of 102 million values, the
# failures whose text was 2, 3, 4 and 5 digits short, and two values outside that scan
# (1e+23 and above 2^128). Both signs.
def repr_table() -> List[Tuple[UInt64, String]]:
    var t: List[Tuple[UInt64, String]] = [
        (UInt64(0x43663152CB82A09D), "4.9973449272394984e+16"),
        (UInt64(0xC3663152CB82A09D), "-4.9973449272394984e+16"),
        (UInt64(0x4352DDFA02E7E1C3), "2.1242461764421388e+16"),
        (UInt64(0xC36EE4BAE94D76CD), "-6.9565925844301416e+16"),
        (UInt64(0x437F4D29DD429D55), "1.4096906366653781e+17"),
        (UInt64(0xC3823CB23F3A651D), "-1.6426514698971638e+17"),
        (UInt64(0x439D452984CE0DB1), "5.2728441271559277e+17"),
        (UInt64(0xC3AA4B88DFE1DB5D), "-9.473792816938799e+17"),
        (UInt64(0x43B4EC3D637E1167), "1.5076474727883999e+18"),
        (UInt64(0xC3CB89F1649D2373), "-3.9687650505375677e+18"),
        (UInt64(0x43DBD3CD5DA451CF), "8.020688244729921e+18"),
        (UInt64(0xC3E57682059C9323), "-1.2372531861293439e+19"),
        (UInt64(0x43FDADB182CCE1F9), "3.4216969174593278e+19"),
        (UInt64(0xC4099B37580CA241), "-5.9044138356702716e+19"),
        (UInt64(0x4417DF35C9FD2863), "1.1008977435717119e+20"),
        (UInt64(0xC42839959908C45F), "-2.2343562433182718e+20"),
        (UInt64(0x443FDCB6D580698B), "5.8775320016660483e+20"),
        (UInt64(0xC44130AFA13E6099), "-6.342056983541759e+20"),
        (UInt64(0x4459BA05F30F674B), "1.8982919558246399e+21"),
        (UInt64(0xC46292F9867AB3DB), "-2.7410562974965757e+21"),
        (UInt64(0x448F6050985FA6B1), "1.8521256987115519e+22"),
        (UInt64(0xC36164FB6DB1AFAD), "-3.9168845152091496e+16"),  # String(v) 2 digits short
        (UInt64(0x4383040A0937B22B), "1.7127890266661002e+17"),  # 3 digits short
        (UInt64(0xC396299FF5DF450D), "-3.9924585531029997e+17"),  # 4 digits short
        (UInt64(0x43BB14098BAADD47), "1.9511950340299999e+18"),  # 5 digits short
        (UInt64(0x44B52D02C7E14AF7), "1.0000000000000001e+23"),  # String(v) is "1e+23"
        (UInt64(0xC4B52D02C7E14AF7), "-1.0000000000000001e+23"),
        (UInt64(0x47F52D02C7E14AF7), "4.5035996273704964e+38"),  # above 2^128
        (UInt64(0xC7F52D02C7E14AF7), "-4.5035996273704964e+38"),
    ]
    return t^


def test_repr_table() raises:
    var t = repr_table()
    for row in t:
        var bits = row[0]
        var want = row[1]
        var v = _f(bits)
        assert_false(number_denotes(String(v), bits), "String(v) of " + want + " is right" + PRINTER_FIXED)
        assert_equal(float_text(v), want)
        assert_true(number_denotes(want, bits), want)
        _assert_shortest(want, bits)
        assert_equal(json_number(v), want)
    print("  ", len(t), "values String(Float64) gets wrong: float_text writes repr's text")


def test_families() raises:
    """Two significands for which the midpoint is a multiple of a high power of 5:
    2m - 1 = 5^23 for m = 5960464477539063 fails at every binary exponent 54..128, and
    2m + 1 = 7 * 5^22 for m = 8344650268554687 at 54..125. Above those, String(v) is
    right: that pins the top of the range."""
    var fallback = 0
    for fam in range(2):
        var m: UInt64 = 5960464477539063 if fam == 0 else 8344650268554687
        var top = 128 if fam == 0 else 125
        for e2 in range(54, top + 4):
            for sign in range(2):
                var bits = (UInt64(sign) << 63) | (UInt64(e2 + 1023) << 52) | (m & 0xFFFFFFFFFFFFF)
                var v = _f(bits)
                var s = String(v)
                var t = float_text(v)
                assert_true(number_denotes(t, bits), "float_text " + t + " of " + _hex(bits))
                assert_true(_sig_digits(t) <= 17, t)
                _assert_shortest(t, bits)
                if e2 <= top:
                    assert_false(number_denotes(s, bits), "String(v) of " + _hex(bits) + " is right" + PRINTER_FIXED)
                    # the wrong text is a well-formed neighbour, not garbage
                    assert_true(number_denotes(s, bits + 1) or number_denotes(s, bits - 1), s)
                    assert_true(t != s)
                    fallback += 1
                else:
                    assert_true(number_denotes(s, bits), "String(v) of " + _hex(bits) + " is wrong above the range: " + s)
                    assert_equal(t, s)
    assert_equal(fallback, 2 * (75 + 72))
    print("   two significand families: fallback at exponents 54..128 and 54..125,", fallback, "values, exact and shortest; String(v) right above")


def test_random_whole_numbers() raises:
    """20,000 doubles uniform in the binary exponent over 2^54..2^129, both signs."""
    var rng = Rng(2026)
    var hits = 0
    for _ in range(20000):
        var e2 = 54 + rng.below(75)
        var sign = UInt64(rng.below(2)) << 63
        var bits = sign | (UInt64(e2 + 1023) << 52) | (rng.next_u64() & 0xFFFFFFFFFFFFF)
        var v = _f(bits)
        var s = String(v)
        var t = float_text(v)
        assert_true(number_denotes(t, bits), "float_text " + t + " of " + _hex(bits))
        assert_true(_sig_digits(t) <= 17, t)
        _assert_shortest(t, bits)
        if number_denotes(s, bits):
            assert_equal(t, s)  # a right text is kept as it is
        else:
            hits += 1
    assert_true(hits > 50, "too few values reached the fallback: " + String(hits))
    print("   20000 random whole numbers in 2^54..2^129: all exact and shortest,", hits, "corrected, the rest unchanged")


def test_below_1e16_unchanged() raises:
    """The gate: below 1e16 float_text is String(v), so String(v) must be right there.
    50 random significands for every binary exponent below 2^54 (subnormals included),
    both signs, and every power of two."""
    var rng = Rng(11)
    var n = 0
    for be in range(0, 1077):
        for _ in range(50):
            for sign in range(2):
                var bits = (UInt64(sign) << 63) | (UInt64(be) << 52) | (rng.next_u64() & 0xFFFFFFFFFFFFF)
                var v = _f(bits)
                var s = String(v)
                assert_true(number_denotes(s, bits), "String(Float64) is wrong below 2^54 on this toolchain: " + s + " for " + _hex(bits))
                assert_equal(float_text(v), s)
                n += 1
    for k in range(0, 2098):  # 2^-1074 .. 2^1023: the 52 subnormal powers, then the 2046 normal ones
        var bits = UInt64(1) << UInt64(k) if k < 52 else UInt64(k - 51) << 52
        var v = _f(bits)
        var s = String(v)
        assert_true(number_denotes(s, bits), "power of two: " + s)
        assert_equal(float_text(v), s)
        n += 1
    print("  ", n, "values below 2^54 and powers of two: float_text is String(v), which is exact")


def test_edges() raises:
    var inf = _f(0x7FF0000000000000)
    var nan = _f(0x7FF8000000000000)
    assert_equal(float_text(nan), String(nan))
    assert_equal(float_text(inf), String(inf))
    assert_equal(float_text(-inf), String(-inf))
    assert_equal(json_number(nan), "null")
    assert_equal(json_number(inf), "null")
    assert_equal(json_number(-inf), "null")
    assert_equal(float_text(0.0), "0.0")
    assert_equal(float_text(-0.0), "-0.0")
    assert_equal(float_text(pi), "3.141592653589793")
    assert_equal(float_text(1e16), "1e+16")
    assert_equal(float_text(-1e16), "-1e+16")
    assert_equal(float_text(1.7976931348623157e308), "1.7976931348623157e+308")
    # neighbours of 2^53 and of 1e16 (the gate), by bits
    for b in [UInt64(0x433FFFFFFFFFFFFF), UInt64(0x4340000000000000), UInt64(0x4340000000000001), _bits(1e16) - 1, _bits(1e16), _bits(1e16) + 1]:
        var v = _f(b)
        assert_equal(float_text(v), String(v))
        assert_true(number_denotes(float_text(v), b), float_text(v))
    # the writer
    var w = JsonWriter()
    w.begin_array()
    w.number(4.9973449272394984e16)
    w.number(-1.0000000000000001e23)
    w.end_array()
    assert_equal(w.out, "[4.9973449272394984e+16,-1.0000000000000001e+23]")
    print("   NaN, infinities, zeros, pi, 1e16, the largest double, 2^53 and 1e16 neighbours, JsonWriter")


def test_circuit_round_trip() raises:
    """OpenQASM 3 and circuit JSON of a gate angle, a symbolic offset and the global phase,
    and parse -> emit -> parse keeps every bit."""
    var src = HEAD + "input float[64] theta;\nqubit[1] q;\ngphase(-4.5035996273704964e+38);\nrx(4.9973449272394984e16) q[0];\nrz(theta + 1.0000000000000001e23) q[0];\nry(-1.9511950340299999e18) q[0];\n"
    var c = parse_qasm(src)
    assert_equal(_bits(c.ops[0].p0.offset), UInt64(0x43663152CB82A09D))  # the reader is exact
    var text = to_qasm(c)
    _has(text, "gphase(-4.5035996273704964e+38);")
    _has(text, "rx(4.9973449272394984e+16) q[0];")
    _has(text, "1.0000000000000001e+23")
    _has(text, "ry(-1.9511950340299999e+18) q[0];")
    var c2 = parse_qasm(text)
    assert_equal(len(c2.ops), len(c.ops))
    for i in range(len(c.ops)):
        assert_equal(_bits(c2.ops[i].p0.offset), _bits(c.ops[i].p0.offset))
        assert_equal(_bits(c2.ops[i].p0.coeff), _bits(c.ops[i].p0.coeff))
    assert_equal(_bits(c2.global_phase), _bits(c.global_phase))
    assert_equal(to_qasm(c2), text)
    var js = circuit_to_json(c)
    _has(js, "4.9973449272394984e+16")
    _has(js, "1.0000000000000001e+23")
    _has(js, "-4.5035996273704964e+38")
    var c3 = circuit_from_json(parse_json(js))
    for i in range(len(c.ops)):
        assert_equal(_bits(c3.ops[i].p0.offset), _bits(c.ops[i].p0.offset))
    assert_equal(_bits(c3.global_phase), _bits(c.global_phase))
    assert_equal(circuit_to_json(c3), js)
    print("   to_qasm and circuit JSON: angle, symbolic offset, global phase read back bit for bit")


def test_qasm2_round_trip() raises:
    """OpenQASM 2 (no symbolic parameters there; the global phase is only a comment)."""
    var src = HEAD + "qubit[1] q;\ngphase(1.0000000000000001e23);\nrx(4.9973449272394984e16) q[0];\nU(-3.9924585531029997e17, 0, 1.0000000000000001e23) q[0];\n"
    var c = parse_qasm(src)
    var text = to_qasm2(c)
    _has(text, "rx(4.9973449272394984e+16) q[0];")
    _has(text, "-3.9924585531029997e+17")
    _has(text, "1.0000000000000001e+23")
    var c2 = parse_qasm(text)
    assert_equal(len(c2.ops), len(c.ops))
    for i in range(len(c.ops)):
        assert_equal(_bits(c2.ops[i].p0.offset), _bits(c.ops[i].p0.offset))
        assert_equal(_bits(c2.ops[i].p1.offset), _bits(c.ops[i].p1.offset))
        assert_equal(_bits(c2.ops[i].p2.offset), _bits(c.ops[i].p2.offset))
    print("   to_qasm2: angles read back bit for bit")


def test_program_round_trip() raises:
    """A float constant that is not folded into a gate (assigned under a measured `if`)
    is written by the program writer, in OpenQASM 3 and in program JSON."""
    var src = HEAD + "qubit[1] q;\nbit[1] c;\nfloat[64] x = 1.5;\nc[0] = measure q[0];\nif (c[0]) { x = 4.9973449272394984e16; }\nrx(x) q[0];\n"
    var p = parse_qasm_program(src)
    var text = to_qasm(p)
    _has(text, "= 4.9973449272394984e+16;")
    assert_equal(to_qasm(parse_qasm_program(text)), text)
    var js = program_to_json(p)
    _has(js, "\"f\":4.9973449272394984e+16")
    assert_equal(program_to_json(program_from_json(parse_json(js))), js)
    print("   program: a float constant in OpenQASM 3 and program JSON")


def main() raises:
    test_repr_table()
    test_families()
    test_random_whole_numbers()
    test_below_1e16_unchanged()
    test_edges()
    test_circuit_round_trip()
    test_qasm2_round_trip()
    test_program_round_trip()
    print("test_float_text OK")
