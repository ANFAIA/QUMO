"""Tests for qumo.testing.exact_decimal, the exact decimal -> double oracle of the tests.

Known answers, each fixed by hand from the binary64 format (no QUMO or Mojo float code):
0.1 is 0x3FB999999999999A; 5e-324 is the smallest subnormal (bits 1); half of it,
2.4703282292062327e-324, rounds to even (0), and anything above it to bits 1;
4.9973449272394984e16 is 0x43663152CB82A09D, and the midpoint 4.997344927239498e16
below it rounds to the even neighbour 0x43663152CB82A09C.
"""

from std.memory import bitcast
from std.testing import assert_true, assert_false

from qumo.testing.exact_decimal import decimal_denotes, is_llvm_decimal, number_denotes


def test_decimal_denotes() raises:
    assert_true(decimal_denotes("0.1", UInt64(0x3FB999999999999A)))
    assert_false(decimal_denotes("0.1", UInt64(0x3FB9999999999999)))
    assert_true(decimal_denotes("5.0e-324", UInt64(1)))
    assert_true(decimal_denotes("2.4703282292062328e-324", UInt64(1)))  # just above half of the smallest subnormal
    assert_false(decimal_denotes("2.4703282292062327e-324", UInt64(1)))  # below half: rounds to 0
    assert_true(decimal_denotes("1.7976931348623157e+308", UInt64(0x7FEFFFFFFFFFFFFF)))
    assert_true(decimal_denotes("-0.0", UInt64(0x8000000000000000)))
    assert_false(decimal_denotes("0.0", UInt64(0x8000000000000000)))  # the sign counts
    assert_true(decimal_denotes("4.9973449272394984e+16", UInt64(0x43663152CB82A09D)))
    assert_false(decimal_denotes("4.997344927239498e+16", UInt64(0x43663152CB82A09D)))
    assert_true(decimal_denotes("4.997344927239498e+16", UInt64(0x43663152CB82A09C)))  # midpoint, to even
    # LLVM's form only: a '.' with digits on both sides
    assert_false(is_llvm_decimal("1e-07"))
    assert_false(is_llvm_decimal("1.e5"))
    assert_true(is_llvm_decimal("-1.0e-07"))
    print("  decimal_denotes: known answers")


def test_number_denotes() raises:
    """OpenQASM and JSON number text: the '.' is optional."""
    assert_true(number_denotes("5e-324", UInt64(1)))
    assert_true(number_denotes("123", bitcast[DType.uint64](123.0)))
    assert_true(number_denotes("-0.0", UInt64(0x8000000000000000)))
    assert_true(number_denotes("0.1", UInt64(0x3FB999999999999A)))
    # 1e23 lies between two doubles; it is nearer to the one below, 0x44B52D02C7E14AF6
    assert_true(number_denotes("1e+23", UInt64(0x44B52D02C7E14AF6)))
    assert_false(number_denotes("1e+23", UInt64(0x44B52D02C7E14AF7)))
    assert_true(number_denotes("1.0000000000000001e+23", UInt64(0x44B52D02C7E14AF7)))
    for s in ["nan", "inf", "-inf", "null"]:
        assert_false(number_denotes(s, UInt64(0x7FF0000000000000)))
        assert_false(number_denotes(s, UInt64(0x7FF8000000000000)))
    print("  number_denotes: optional '.', non-finite text rejected")


def main() raises:
    test_decimal_denotes()
    test_number_denotes()
    print("test_exact_decimal OK")
