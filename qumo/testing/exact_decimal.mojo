"""Exact check that a decimal text denotes a given double, with no float parsing.

`decimal_denotes(s, bits)` compares the decimal `s` with the rounding interval of the
double that has these bits, in big-integer arithmetic (base 2^32 limbs): true when
round-to-nearest-even of `s` is that double. It takes LLVM's decimal form
(`-?d+.d+(e[+-]d+)?`, `is_llvm_decimal`), as the QIR tests need. `number_denotes`
takes the number text of OpenQASM and JSON, where the `.` is optional (`1e+23`,
`5e-324`, `123`). Used by tests/test_qir_export.mojo and tests/test_float_text.mojo as
an oracle that does not depend on Mojo's own float parser or printer.

Imports nothing from QUMO.
"""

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


def number_denotes(s: String, bits: UInt64) raises -> Bool:
    """`decimal_denotes` for OpenQASM / JSON number text, where the `.` is optional:
    `1e+23` is read as `1.0e+23`, `123` as `123.0`. `nan`, `inf` and `null` give False."""
    if "." in s:
        return decimal_denotes(s, bits)
    var e = s.find("e").or_else(-1)
    if e >= 0:
        return decimal_denotes(String(s[byte=0:e]) + ".0" + String(s[byte=e:]), bits)
    return decimal_denotes(s + ".0", bits)
