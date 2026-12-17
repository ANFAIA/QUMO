"""Errors raised by the `qumo` package.

Every failure of the native library arrives as a `QumoError` with the QUMO
error code (`QM-Exxx`, catalogued in docs/ERRORS.md) and a hint written for
Python callers.

The fields are read from the native text as `qumo.ai.diagnostics.diagnostic_from_error`
reads them (qumo/core/error_text.mojo): the code only at the start, the source excerpt only
as the last two lines in the form the OpenQASM parser writes, the hint after the last
" Hint: ". Messages echo input (parameter names, gate names, file text), so input placed in
a message cannot become the hint. Names from the input are written with `quote_text`, and
control and invisible characters in the message and hint with `escape_text`, so `str(err)`
cannot show a fake ``Hint:`` line either.

CPython ends an exception text at its first NUL character. QUMO's own texts hold none (names
are escaped, the OpenQASM lexer refuses NUL bytes, excerpts are escaped), but a str argument
passed from Python can hold one, and a native message that repeats it unquoted (a decoder
name, Stim or DEM text) is cut there. So `from_native` is given the arguments of the call:
when a str among them holds a NUL, it keeps the code, reads nothing else from the text and
gives a fixed hint to remove the NUL.
"""

from __future__ import annotations

import bisect
import re

__all__ = ["QumoError", "QumoTypeError", "QumoNativeMissing", "escape_text", "quote_text"]

_CODE = re.compile(r"^(QM-[EWI][0-9]{3}): ?")
_SNIPPET = re.compile(r"\n ([0-9]+) \| [^\n]*\n {2}( *)\| [ \t]*\^~*\Z")

# Code points that do not show as themselves: Unicode 15.1 general categories Cc, Cf, Zs (but
# U+0020), Zl, Zp, and Default_Ignorable_Code_Point. The same table as is_hidden_code_point in
# qumo/core/error_text.mojo; python/tests/test_errors.py checks both against `unicodedata`.
_HIDDEN = (
    (0x0, 0x1F), (0x7F, 0xA0), (0xAD, 0xAD), (0x34F, 0x34F), (0x600, 0x605), (0x61C, 0x61C),
    (0x6DD, 0x6DD), (0x70F, 0x70F), (0x890, 0x891), (0x8E2, 0x8E2), (0x115F, 0x1160), (0x1680, 0x1680),
    (0x17B4, 0x17B5), (0x180B, 0x180F), (0x2000, 0x200F), (0x2028, 0x202F), (0x205F, 0x206F),
    (0x3000, 0x3000), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFFB), (0x110BD, 0x110BD), (0x110CD, 0x110CD), (0x13430, 0x1343F), (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
)
_HIDDEN_STARTS = [a for a, _ in _HIDDEN]

# Hints of the native library name Mojo functions; these replace them with what
# a Python caller can type.
_PYTHON_HINTS = {
    "QM-E402": "call circuit.measure_all() (or circuit.measure(q, c)) before sampling, or use "
               "qumo.statevector(circuit) / qumo.expectation(circuit, observable).",
    "QM-E404": "Clifford circuits of any width run with qumo.sample() (automatic dispatch picks the "
               "stabilizer simulator); otherwise reduce the number of qubits.",
    "QM-E101": "pass params={name: value, ...} or bind first with circuit.bind({name: value, ...}); "
               "circuit.parameter_names lists the names.",
    "QM-E410": "qumo.sample() takes Pauli noise on more qubits (trajectories), or reduce the number of qubits.",
    "QM-E411": "use qumo.sample(), which runs per-shot trajectories.",
    "QM-E409": "use qumo.sample(circuit, method='auto'), which falls back to per-shot trajectories.",
}

_REWRITES = (
    ("evolve()/expectation()", "qumo.statevector() / qumo.expectation()"),
    ("density_evolve()", "qumo.expectation() / qumo.probabilities()"),
    ("sample_ptsbe()", "qumo.sample(circuit, method='ptsbe')"),
    ("sample()", "qumo.sample()"),
    ("measure_all()", "circuit.measure_all()"),
)


def _hidden(cp: int) -> bool:
    i = bisect.bisect_right(_HIDDEN_STARTS, cp) - 1
    return i >= 0 and cp <= _HIDDEN[i][1]


def _escape(text: str, quoted: bool) -> str:
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        cp = ord(ch)
        if quoted and ch == "\\":
            out.append("\\\\")
        elif quoted and ch == "'":
            out.append("\\'")
        elif quoted and ch == ":" and i + 1 < n and text[i + 1] == " ":
            out.append("\\x3a")
        elif not _hidden(cp):
            out.append(ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif cp < 0x80:
            out.append(f"\\x{cp:02x}")
        elif cp <= 0xFFFF:
            out.append(f"\\u{cp:04x}")
        else:
            out.append(f"\\U{cp:08x}")
    return "".join(out)


def escape_text(text: str) -> str:
    """`text` with control and invisible characters written as escapes (``\\n``, ``\\x1b``,
    ``\\u200b``, ``\\U000e0041``), as `escape_text` in qumo/core/error_text.mojo."""
    return _escape(text, False)


def quote_text(text: str) -> str:
    """`text` between single quotes for an error message: `escape_text`, plus ``\\``, ``'`` and
    the colon of ": " escaped, so it cannot hold " Hint: " or a line break (as the Mojo one)."""
    return "'" + _escape(text, True) + "'"


def _quote_list(names) -> str:
    return "[" + ", ".join(quote_text(n) for n in names) + "]"


def _show(value) -> str:
    """A value for an error message: a str as `quote_text` writes it, anything else as its repr."""
    return quote_text(value) if isinstance(value, str) else repr(value)


_NUL_HINT = ("remove the NUL character from the string argument: Python ends an error text at a NUL, "
             "so the rest of this text, the hint QUMO wrote included, may be missing.")


def _holds_nul(value, depth: int = 0) -> bool:
    """True when `value`, or a str inside it (lists, tuples, dicts, three levels), holds a NUL."""
    if isinstance(value, str):
        return "\x00" in value
    if depth < 3:
        if isinstance(value, (list, tuple)):
            return any(_holds_nul(v, depth + 1) for v in value)
        if isinstance(value, dict):
            return any(_holds_nul(k, depth + 1) or _holds_nul(v, depth + 1) for k, v in value.items())
    return False


class QumoError(Exception):
    """An error reported by QUMO.

    Attributes:
        code: the QUMO error code, e.g. ``"QM-E402"`` (``""`` when the native
            library gave none). ``docs/ERRORS.md`` has one entry per code.
        hint: what to do about it, or ``""``.
        message: the problem, without code and hint.

    Example:
        >>> import qumo
        >>> try:
        ...     qumo.sample(qumo.Circuit(1).h(0))
        ... except qumo.QumoError as e:
        ...     print(e.code)
        QM-E402
    """

    def __init__(self, message: str, code: str = "", hint: str = ""):
        self.message = message
        self.code = code
        self.hint = hint
        text = f"{code}: {message}" if code else message
        if hint:
            text += f"\n  Hint: {hint}"
        super().__init__(text)

    def __reduce__(self):
        return (type(self), (self.message, self.code, self.hint))

    @property
    def docs(self) -> str:
        """Anchor of this code in the error catalogue."""
        return f"docs/ERRORS.md#{self.code.lower()}" if self.code else ""


class QumoTypeError(QumoError, TypeError):
    """An argument has the wrong type (QM-E911). Also a `TypeError`."""


class QumoNativeMissing(QumoError, ImportError):
    """The compiled extension `qumo_py` was not found or could not be loaded."""


def _outside_quotes(text: str, at: int) -> bool:
    """True when `at` is outside every quoted token. A token opens at a ``'`` that does not follow
    a letter or digit (the apostrophe of "circuit's" opens none) and closes at the next ``'`` that
    is not escaped (`quote_text` writes a quote inside a token as ``\\'``)."""
    inside = False
    i = 0
    while i < at:
        ch = text[i]
        if inside:
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                inside = False
        elif ch == "'" and (i == 0 or not text[i - 1].isalnum()):
            inside = True
        i += 1
    return not inside


def from_native(exc: BaseException, args=()) -> QumoError:
    """Turn the bare `Exception` of the extension into a `QumoError`. `args` are the arguments of
    the native call: when a str among them holds a NUL, the text may have been cut there, so
    nothing after the code is read from it and the hint says to remove the NUL."""
    text = str(exc)
    m = _CODE.match(text)
    if not m:
        # not a QUMO text: no field is read from it
        return QumoError(escape_text(text))
    code = m.group(1)
    text = text[m.end():]
    cls = QumoTypeError if code == "QM-E911" else QumoError
    if _holds_nul(args):
        return cls(escape_text(text), code, _NUL_HINT)
    # the parser appends a source excerpt as the last two lines: keep it in the message
    excerpt = ""
    sm = _SNIPPET.search(text)
    if sm and len(sm.group(2)) == len(sm.group(1)):
        excerpt = text[sm.start():]
        text = text[:sm.start()]
    hint = ""
    at = text.rfind(" Hint: ")
    if at >= 0:
        hint = escape_text(text[at + 7:].strip())
        text = text[:at].rstrip()
    if code in _PYTHON_HINTS:
        hint = _PYTHON_HINTS[code]
    elif hint:
        for old, new in _REWRITES:
            if new in hint:
                continue
            # QUMO's words only: a name quoted in the hint is left as it was written
            spots = [k for k in range(len(hint)) if hint.startswith(old, k) and _outside_quotes(hint, k)]
            if spots:
                for k in reversed(spots):
                    hint = hint[:k] + new + hint[k + len(old):]
                break
    message = escape_text(text) + excerpt
    return cls(message, code, hint)
