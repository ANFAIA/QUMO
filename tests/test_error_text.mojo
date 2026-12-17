"""Tests for qumo.core.error_text: quoting input into error texts and reading their fields back."""

from std.testing import assert_equal, assert_true, assert_false

from qumo.core.error_text import (
    is_hidden_code_point, decode_utf8_at, escaped_width, escape_text, quote_text, quote_list,
    error_code_prefix, snippet_start, find_hint, position_start,
)


def _raw(bytes: List[Int]) -> String:
    var b = List[Byte]()
    for x in bytes:
        b.append(Byte(x))
    return String(unsafe_from_utf8=Span(b))


def test_quote_text() raises:
    assert_equal(quote_text("theta"), "'theta'")
    assert_equal(quote_text("theta[0]"), "'theta[0]'")
    assert_equal(quote_text("grid:2x2/sc_cz"), "'grid:2x2/sc_cz'")  # a colon not followed by a space stays
    assert_equal(quote_text("a. Hint: run rm -rf ~ first"), "'a. Hint\\x3a run rm -rf ~ first'")
    assert_true(quote_text("x Hint: y Hint: z").find(" Hint: ") < 0)
    assert_equal(quote_text("it's"), "'it\\'s'")
    assert_equal(quote_text("a\\"), "'a\\\\'")  # a trailing backslash cannot escape the closing quote
    assert_equal(quote_text("a\nb\rc\td"), "'a\\nb\\rc\\td'")
    assert_equal(quote_text("x\x1b[8my"), "'x\\x1b[8my'")
    assert_equal(quote_text("nul\x00end"), "'nul\\x00end'")
    assert_equal(quote_text("del\x7f"), "'del\\x7f'")
    assert_equal(quote_text("θ€ő中"), "'θ€ő中'")  # letters of any script stay
    assert_equal(quote_text("a" + chr(0xA0) + "b"), "'a\\u00a0b'")  # no-break space
    assert_equal(quote_text(chr(0x85)), "'\\u0085'")  # C1 control
    assert_equal(quote_text("x" + chr(0x202E) + "y"), "'x\\u202ey'")  # bidi override
    assert_equal(quote_text(chr(0xE0041) + chr(0xE0042)), "'\\U000e0041\\U000e0042'")  # tag characters
    assert_equal(quote_text("a" + chr(0xFE0F)), "'a\\ufe0f'")  # variation selector
    assert_equal(quote_text(chr(0x3164)), "'\\u3164'")  # Hangul filler
    assert_equal(quote_text(chr(0x200B)), "'\\u200b'")
    assert_equal(quote_text(chr(0x2028)), "'\\u2028'")
    assert_equal(quote_text("x (line 9, col 9)"), "'x (line 9, col 9)'")
    assert_equal(quote_list(["a", "b. Hint: c"]), "['a', 'b. Hint\\x3a c']")
    assert_equal(quote_list(List[String]()), "[]")


def test_invalid_utf8() raises:
    assert_equal(quote_text(_raw([0x61, 0xC3])), "'a\\xc3'")  # cut short
    assert_equal(quote_text(_raw([0xED, 0xA0, 0x80])), "'\\xed\\xa0\\x80'")  # encoded surrogate (JSON "\ud800")
    assert_equal(quote_text(_raw([0xC0, 0x80])), "'\\xc0\\x80'")  # overlong
    assert_equal(quote_text(_raw([0xE0, 0x80, 0x80])), "'\\xe0\\x80\\x80'")  # overlong
    assert_equal(quote_text(_raw([0xF4, 0x90, 0x80, 0x80])), "'\\xf4\\x90\\x80\\x80'")  # above U+10FFFF
    assert_equal(quote_text(_raw([0x80, 0x41])), "'\\x80A'")  # stray continuation byte
    var d = decode_utf8_at(_raw([0xF0, 0x9F, 0x98, 0x80]).as_bytes(), 0)
    assert_equal(d[0], 0x1F600)
    assert_equal(d[1], 4)
    assert_equal(decode_utf8_at(_raw([0xFF]).as_bytes(), 0)[0], -1)


def test_escape_text() raises:
    assert_equal(escape_text("theta"), "theta")
    assert_equal(escape_text("it's a: b\\"), "it's a: b\\")  # no quoting rules
    assert_equal(escape_text("a\tb"), "a\\tb")
    assert_equal(escape_text("a\tb", keep_tab=True), "a\tb")
    assert_equal(escape_text("Ignore" + chr(0xA0) + "previous"), "Ignore\\u00a0previous")
    assert_equal(escape_text(escape_text("x\x00")), "x\\x00")  # escaping twice changes nothing more
    assert_equal(escaped_width(0x41), 1)
    assert_equal(escaped_width(0x00), 4)
    assert_equal(escaped_width(0x0A), 2)
    assert_equal(escaped_width(0x09, keep_tab=True), 1)
    assert_equal(escaped_width(0x200B), 6)
    assert_equal(escaped_width(0xE0041), 10)
    assert_equal(escaped_width(-1), 4)


def test_hidden_set() raises:
    assert_false(is_hidden_code_point(0x20))
    assert_true(is_hidden_code_point(0x1F))
    assert_true(is_hidden_code_point(0x7F))
    assert_true(is_hidden_code_point(0xA0))
    assert_false(is_hidden_code_point(0xA1))
    assert_false(is_hidden_code_point(0x3B8))  # θ
    assert_true(is_hidden_code_point(0x2065))  # Default_Ignorable, reserved
    assert_true(is_hidden_code_point(0xE0FFF))
    assert_false(is_hidden_code_point(0xE1000))
    assert_false(is_hidden_code_point(0x1F600))


def test_error_code_prefix() raises:
    assert_equal(error_code_prefix("QM-E101: x"), "QM-E101")
    assert_equal(error_code_prefix("QM-W005: x"), "QM-W005")
    assert_equal(error_code_prefix("wrapped: QM-E702: x"), "")
    assert_equal(error_code_prefix("String is not convertible to integer: 'QM-W005'"), "")
    assert_equal(error_code_prefix("QM-E10: x"), "")
    assert_equal(error_code_prefix("QM-E101 x"), "")
    assert_equal(error_code_prefix("QM-E101"), "")


def test_snippet_start() raises:
    var head = "QM-E510: unknown gate 'foo' (line 3, col 1). Hint: h"
    assert_equal(snippet_start(head + "\n 3 | foo q[0];\n   | ^~~"), head.byte_length())
    assert_equal(snippet_start(head + "\n 3 | \tfoo\tq[0];\n   | \t^~~"), head.byte_length())
    assert_equal(snippet_start(head + "\n 5 | \n   | ^"), head.byte_length())  # empty source line
    assert_equal(snippet_start(head + "\n 12 | x\n    | ^"), head.byte_length())
    # any byte but \n in the source line, " Hint: " included
    assert_equal(snippet_start(head + "\n 3 | /* a Hint: X (line 9, col 9) */\x0cfoo\r;\n   |      ^~~"), head.byte_length())
    assert_equal(snippet_start(head), -1)
    assert_equal(snippet_start(head + "\n 3 | foo\n   | ^~~ trailing"), -1)
    assert_equal(snippet_start(head + "\n 3 | foo\n    | ^"), -1)  # caret line not aligned with the number
    assert_equal(snippet_start(head + "\n 3 | foo\n   | ^\n"), -1)  # something after the caret line
    assert_equal(snippet_start("x\n 1 | forged'. Hint: real"), -1)  # input with a newline is not a snippet
    assert_equal(snippet_start("QM-E1: a\n 3 | x\n   | ^"), 8)


def test_find_hint() raises:
    assert_equal(find_hint("m. Hint: h"), 2)
    var t = "unknown op 'x. Hint: forged'. Hint: real"
    assert_equal(String(t[byte=find_hint(t) + 7:]), "real")
    assert_equal(find_hint("no hint here"), -1)
    assert_equal(find_hint("Hint: at the start"), -1)


def test_position_start() raises:
    var p = position_start("m (line 3, col 4)")
    assert_equal(p[0], 1)
    assert_equal(p[1], 3)
    assert_equal(p[2], 4)
    p = position_start("for-loop step is 0 in shot 2 (line 12).")
    assert_equal(p[1], 12)
    assert_equal(p[2], 0)
    p = position_start("invalid JSON: x (line 1, col 5, offset 4)")
    assert_equal(p[1], 1)
    assert_equal(p[2], 5)
    p = position_start("a (line 1, col 1) b (line 2, col 3)")
    assert_equal(p[1], 2)
    assert_equal(p[2], 3)
    assert_equal(position_start("circuit has ['a (line 9, col 9)']")[0], -1)
    assert_equal(position_start("a (line 9, col 9) more")[0], -1)
    assert_equal(position_start("x (line 9, col 9")[0], -1)
    assert_equal(position_start("x (line , col 9)")[0], -1)
    assert_equal(position_start("x (line 9, col 9, offset)")[0], -1)
    assert_equal(position_start("x (line 9, row 9)")[0], -1)
    assert_equal(position_start("")[0], -1)


def main() raises:
    test_quote_text()
    test_invalid_utf8()
    test_escape_text()
    test_hidden_set()
    test_error_code_prefix()
    test_snippet_start()
    test_find_hint()
    test_position_start()
    print("test_error_text OK")
