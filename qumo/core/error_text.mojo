"""How QUMO writes input into an error text, and how the fields of that text are read back.

Every QUMO error is text: `QM-Exxx: <message> [(line L[, col C[, offset P]])]. [Hint: <fix>]`,
and an OpenQASM parse error adds two snippet lines (`\\n L | <source line>\\n   | ^~~`).
`qumo.ai.diagnostics.diagnostic_from_error` turns it into structured fields (code, message,
hint, line, col, snippet), which agents are told to act on. Messages echo input (parameter
names, op names, argument values), so the fields are read in a way that input cannot steer:

* the code only at the start of the text (`error_code_prefix`);
* the snippet only as the last two lines, in the exact form `format_qasm_error` writes
  (`snippet_start`);
* the hint after the LAST " Hint: " before the snippet (`find_hint`);
* a position only where it ends the message (`position_start`).

Input that sits before QUMO's own hint and position therefore cannot set them, whatever it
contains. Where input comes after QUMO's last hint, or in a message without one, it is written
with `quote_text` (free text: names from JSON, argument values, OpenQASM string literals) or
`escape_text` (OpenQASM identifiers inside a code example of a hint). Both write the code
points of `is_hidden_code_point` as escapes (`\\n`, `\\x1b`, `\\u200b`, `\\U000e0041`) and an
invalid UTF-8 byte as `\\xHH` (always 80 or above), so the result holds no line break and
nothing invisible; `quote_text` also writes `\\`, `'` and the colon of ": " as escapes, so a
quoted value cannot contain " Hint: ", and it always ends with a quote, so it cannot be read as
a position. Hints that are commands to run use placeholders (`<file>`), never input.
"""


comptime _HEX = "0123456789abcdef"


def is_hidden_code_point(cp: Int) -> Bool:
    """True for a code point that does not show as itself: the Unicode 15.1 general categories
    Cc, Cf, Zs (except U+0020), Zl and Zp, and Default_Ignorable_Code_Point (tag characters,
    variation selectors, bidi controls, Hangul fillers, ...). The ranges below are their union;
    python/tests/test_errors.py checks them against Python's `unicodedata`."""
    if cp < 0x7F:
        return cp < 0x20
    if cp <= 0xA0:
        return True
    if cp < 0x2000:
        return (
            cp == 0xAD or cp == 0x34F or (cp >= 0x600 and cp <= 0x605) or cp == 0x61C or cp == 0x6DD
            or cp == 0x70F or (cp >= 0x890 and cp <= 0x891) or cp == 0x8E2 or (cp >= 0x115F and cp <= 0x1160)
            or cp == 0x1680 or (cp >= 0x17B4 and cp <= 0x17B5) or (cp >= 0x180B and cp <= 0x180F)
        )
    if cp <= 0xFFFF:
        return (
            cp <= 0x200F or (cp >= 0x2028 and cp <= 0x202F) or (cp >= 0x205F and cp <= 0x206F) or cp == 0x3000
            or cp == 0x3164 or (cp >= 0xFE00 and cp <= 0xFE0F) or cp == 0xFEFF or cp == 0xFFA0
            or (cp >= 0xFFF0 and cp <= 0xFFFB)
        )
    return (
        cp == 0x110BD or cp == 0x110CD or (cp >= 0x13430 and cp <= 0x1343F) or (cp >= 0x1BCA0 and cp <= 0x1BCA3)
        or (cp >= 0x1D173 and cp <= 0x1D17A) or (cp >= 0xE0000 and cp <= 0xE0FFF)
    )


def _cont(bs: Span[Byte, _], i: Int) -> Bool:
    return i < len(bs) and (Int(bs[i]) & 0xC0) == 0x80


def decode_utf8_at(bs: Span[Byte, _], i: Int) -> Tuple[Int, Int]:
    """(code point, byte length) of the UTF-8 sequence at `i`. A byte that does not start a
    well-formed sequence (stray continuation, overlong form, encoded surrogate, above U+10FFFF,
    cut short) gives (-1, 1): the caller writes that one byte as `\\xHH`."""
    var b0 = Int(bs[i])
    if b0 < 0x80:
        return (b0, 1)
    if b0 >= 0xC2 and b0 <= 0xDF:
        if _cont(bs, i + 1):
            return (((b0 & 0x1F) << 6) | (Int(bs[i + 1]) & 0x3F), 2)
        return (-1, 1)
    if b0 >= 0xE0 and b0 <= 0xEF:
        if not (_cont(bs, i + 1) and _cont(bs, i + 2)):
            return (-1, 1)
        var b1 = Int(bs[i + 1])
        if (b0 == 0xE0 and b1 < 0xA0) or (b0 == 0xED and b1 > 0x9F):
            return (-1, 1)
        return (((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (Int(bs[i + 2]) & 0x3F), 3)
    if b0 >= 0xF0 and b0 <= 0xF4:
        if not (_cont(bs, i + 1) and _cont(bs, i + 2) and _cont(bs, i + 3)):
            return (-1, 1)
        var b1 = Int(bs[i + 1])
        if (b0 == 0xF0 and b1 < 0x90) or (b0 == 0xF4 and b1 > 0x8F):
            return (-1, 1)
        return (((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((Int(bs[i + 2]) & 0x3F) << 6) | (Int(bs[i + 3]) & 0x3F), 4)
    return (-1, 1)


def _hex_into(mut out: String, v: Int, digits: Int):
    var hexb = _HEX.as_bytes()
    var k = digits - 1
    while k >= 0:
        var d = (v >> (4 * k)) & 15
        out.write_string(StringSlice(unsafe_from_utf8=hexb[d:d + 1]))
        k -= 1


def _escape_cp_into(mut out: String, cp: Int):
    """`cp` (hidden, or -1 for an invalid byte already written by the caller) as an escape."""
    if cp == 0x0A:
        out += "\\n"
    elif cp == 0x0D:
        out += "\\r"
    elif cp == 0x09:
        out += "\\t"
    elif cp < 0x80:
        out += "\\x"
        _hex_into(out, cp, 2)
    elif cp <= 0xFFFF:
        out += "\\u"
        _hex_into(out, cp, 4)
    else:
        out += "\\U"
        _hex_into(out, cp, 8)


def escaped_width(cp: Int, keep_tab: Bool = False) -> Int:
    """Columns that `escape_text` uses for code point `cp` (-1 = an invalid byte)."""
    if cp < 0:
        return 4
    if cp == 0x09 and keep_tab:
        return 1
    if not is_hidden_code_point(cp):
        return 1
    if cp == 0x0A or cp == 0x0D or cp == 0x09:
        return 2
    if cp < 0x80:
        return 4
    return 6 if cp <= 0xFFFF else 10


def _escape_into(mut out: String, s: StringSlice, quoted: Bool, keep_tab: Bool):
    var bs = s.as_bytes()
    var n = len(bs)
    var run = 0
    var i = 0
    while i < n:
        var b = Int(bs[i])
        if b >= 0x20 and b < 0x7F and not (quoted and (b == 0x5C or b == 0x27 or (b == 0x3A and i + 1 < n and Int(bs[i + 1]) == 0x20))):
            i += 1
            continue
        var d = decode_utf8_at(bs, i)
        var cp = d[0]
        var ln = d[1]
        var plain = cp >= 0x80 and not is_hidden_code_point(cp)
        if plain or (cp == 0x09 and keep_tab):
            i += ln
            continue
        if i > run:
            out.write_string(StringSlice(unsafe_from_utf8=bs[run:i]))
        if cp < 0:
            out += "\\x"
            _hex_into(out, b, 2)
        elif cp == 0x5C:
            out += "\\\\"
        elif cp == 0x27:
            out += "\\'"
        elif cp == 0x3A:
            out += "\\x3a"
        else:
            _escape_cp_into(out, cp)
        i += ln
        run = i
    if n > run:
        out.write_string(StringSlice(unsafe_from_utf8=bs[run:n]))


def escape_text(s: StringSlice, keep_tab: Bool = False) -> String:
    """`s` with every hidden code point (`is_hidden_code_point`) and every invalid UTF-8 byte
    written as an escape, and nothing else changed. For OpenQASM identifiers inside a code
    example of a hint (the lexer keeps spaces, quotes and ':' out of identifiers, so they stay
    one token), for the source line of a snippet (`keep_tab=True`), and for the message and hint
    fields that `diagnostic_from_error` reads."""
    var out = String()
    _escape_into(out, s, False, keep_tab)
    return out^


def quote_text(s: StringSlice) -> String:
    """`s` between single quotes, for free input text echoed in an error (names read from JSON,
    argument values, OpenQASM string literals): hidden code points and invalid bytes as in
    `escape_text`, plus `\\` -> `\\\\`, `'` -> `\\'` and ": " -> `\\x3a `. The result cannot
    contain " Hint: ", a line break or anything invisible, and ends with a quote."""
    var out = String("'")
    _escape_into(out, s, True, False)
    out += "'"
    return out^


def quote_list(names: List[String]) -> String:
    """`['a', 'b']`: each name through `quote_text`."""
    var out = String("[")
    for i in range(len(names)):
        if i > 0:
            out += ", "
        out += quote_text(names[i])
    out += "]"
    return out^


# ---------------------------------------------------------------------------
# Reading the fields back
# ---------------------------------------------------------------------------
def _is_digit(c: Int) -> Bool:
    return c >= 0x30 and c <= 0x39


def error_code_prefix(text: StringSlice) -> String:
    """`QM-Exxx` (or `QM-Wxxx`, `QM-Ixxx`) when `text` starts with it and a ':'; "" otherwise.
    A code anywhere else in the text is input or a wrapped error, never the code of this one."""
    var bs = text.as_bytes()
    if len(bs) < 8 or Int(bs[0]) != ord("Q") or Int(bs[1]) != ord("M") or Int(bs[2]) != ord("-"):
        return String()
    var k = Int(bs[3])
    if k != ord("E") and k != ord("W") and k != ord("I"):
        return String()
    if not (_is_digit(Int(bs[4])) and _is_digit(Int(bs[5])) and _is_digit(Int(bs[6]))) or Int(bs[7]) != ord(":"):
        return String()
    return String(unsafe_from_utf8=bs[0:7])


def snippet_start(text: StringSlice) -> Int:
    """Byte index of the line break that starts a trailing snippet, or -1. A snippet is the last
    two lines of the text, exactly as `format_qasm_error` writes them: ` L | <source line>` and
    ` <as many spaces as L has digits> | <spaces and tabs>^<~...>`, with nothing after. The text
    is split at `\\n` only; the source line may hold any other byte."""
    var bs = text.as_bytes()
    var n = len(bs)
    var p2 = -1
    var i = n - 1
    while i >= 0:
        if Int(bs[i]) == 0x0A:
            p2 = i
            break
        i -= 1
    if p2 < 0:
        return -1
    var p1 = -1
    i = p2 - 1
    while i >= 0:
        if Int(bs[i]) == 0x0A:
            p1 = i
            break
        i -= 1
    if p1 < 0:
        return -1
    # line A: " " digits " | " ...
    var a = p1 + 1
    if a >= p2 or Int(bs[a]) != 0x20:
        return -1
    var k = 0
    while a + 1 + k < p2 and _is_digit(Int(bs[a + 1 + k])):
        k += 1
    if k == 0 or a + k + 4 > p2:
        return -1
    if Int(bs[a + k + 1]) != 0x20 or Int(bs[a + k + 2]) != ord("|") or Int(bs[a + k + 3]) != 0x20:
        return -1
    # line B: " " k spaces " | " [ \t]* "^" "~"*
    var b = p2 + 1
    if b + k + 4 > n:
        return -1
    for j in range(k + 2):
        if Int(bs[b + j]) != 0x20:
            return -1
    if Int(bs[b + k + 2]) != ord("|") or Int(bs[b + k + 3]) != 0x20:
        return -1
    var j = b + k + 4
    while j < n and (Int(bs[j]) == 0x20 or Int(bs[j]) == 0x09):
        j += 1
    if j >= n or Int(bs[j]) != ord("^"):
        return -1
    j += 1
    while j < n and Int(bs[j]) == ord("~"):
        j += 1
    return p1 if j == n else -1


def byte_slice(s: StringSlice, start: Int, end: Int) -> String:
    """Bytes `[start, end)` of `s` as a String. Unlike `s[byte=start:end]`, it does not stop on a
    cut inside a code point: an error text may hold invalid UTF-8, which the escapes show as
    `\\xHH`, and the readers cut at the ASCII markers they find."""
    var bs = s.as_bytes()
    var a = max(0, min(start, len(bs)))
    var b = max(a, min(end, len(bs)))
    return String(unsafe_from_utf8=bs[a:b])


def find_hint(head: StringSlice) -> Int:
    """Byte index of the LAST " Hint: " in `head` (the hint is what follows it), or -1. QUMO
    writes its hint after the message, so input echoed in the message cannot replace it."""
    var bs = head.as_bytes()
    var n = len(bs)
    var i = n - 7
    while i >= 0:
        if (Int(bs[i]) == 0x20 and Int(bs[i + 1]) == ord("H") and Int(bs[i + 2]) == ord("i")
                and Int(bs[i + 3]) == ord("n") and Int(bs[i + 4]) == ord("t") and Int(bs[i + 5]) == ord(":")
                and Int(bs[i + 6]) == 0x20):
            return i
        i -= 1
    return -1


def _number_at(bs: Span[Byte, _], i: Int, end: Int) -> Tuple[Int, Int]:
    """(value, index after the digits) of the digits at `i`; (-1, i) if none."""
    var v = 0
    var j = i
    while j < end and _is_digit(Int(bs[j])):
        if v < 1_000_000_000_000:
            v = v * 10 + Int(bs[j]) - 0x30
        j += 1
    return (v if j > i else -1, j)


def _starts_at(bs: Span[Byte, _], i: Int, end: Int, word: StringSlice) -> Bool:
    var w = word.as_bytes()
    if i + len(w) > end:
        return False
    for k in range(len(w)):
        if bs[i + k] != w[k]:
            return False
    return True


def position_start(body: StringSlice) -> Tuple[Int, Int, Int]:
    """(start, line, col) of a position that ENDS `body` (trailing dots and spaces ignored):
    ` (line N)`, ` (line N, col M)` or ` (line N, col M, offset P)`, digits only. (-1, 0, 0) when
    the body does not end with one: a position inside the message is input, not a location."""
    var bs = body.as_bytes()
    var e = len(bs)
    while e > 0 and (Int(bs[e - 1]) == ord(".") or Int(bs[e - 1]) == 0x20):
        e -= 1
    if e == 0 or Int(bs[e - 1]) != ord(")"):
        return (-1, 0, 0)
    var s = String(unsafe_from_utf8=bs[0:e]).rfind(" (line ")
    if s < 0:
        return (-1, 0, 0)
    var ln = _number_at(bs, s + 7, e)
    if ln[0] < 0:
        return (-1, 0, 0)
    var j = ln[1]
    var col = 0
    if _starts_at(bs, j, e, ", col "):
        var c = _number_at(bs, j + 6, e)
        if c[0] < 0:
            return (-1, 0, 0)
        col = c[0]
        j = c[1]
        if _starts_at(bs, j, e, ", offset "):
            var o = _number_at(bs, j + 9, e)
            if o[0] < 0:
                return (-1, 0, 0)
            j = o[1]
    if j != e - 1:
        return (-1, 0, 0)
    return (s, ln[0], col)
