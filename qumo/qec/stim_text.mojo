"""Stim text import: circuits (`from_stim`) and detector error models (`parse_dem`).

`from_stim` makes QUMO's QEC stack usable on any Stim circuit, not only on its two
built-in code generators. `REPEAT` is unrolled and rec[-k] becomes an absolute
record. A Pauli-product measurement is lowered to a basis change, a CX ladder and
a single-qubit M, which is what `stim.Circuit.decomposed()` does, so MPP needs no
opcode and every simulator takes it. The same lowering covers MX, MY, MR, RX, RY,
MXX, MZZ. `M(p)` flips the record and not the qubit, which X_ERROR cannot express,
so it measures a copy on one spare qubit appended to the circuit.

Not imported (QM-E734): rec-controlled gates, HERALDED_*, sweep bits, MPAD, SPP.
Text outside `#` comments must be ASCII. Qubit targets, record lookbacks, `REPEAT` /
`repeat` counts, `shift_detectors` and `D` / `L` ids are plain decimal digits, at most
18 after leading zeros (qubit targets up to 2^24 - 1, as in Stim). The parsers check
this before they cut lines by bytes, so bad text is QM-E734 (circuits, and syntax
errors in detector error models) or QM-E735 (other detector error model errors),
never a crash or QM-E999.
`to_stim` exports the result; compare with `.flattened()` or by detector error
model, since MPP comes back lowered.
"""

from std.collections import Dict
from std.math import log
from qumo.ir.gates import Op
from qumo.ir.circuit import Circuit, check_shots
from qumo.ir.program import MAX_NESTING
from qumo.qec.codes import CodeCircuit, NoiseParams
from qumo.qec.dem import DetectorErrorModel, DemError, _xor_sorted, _split
from qumo.sim.frame import DetectorSamples, BATCH, FW
from qumo.core.rng import Rng
from qumo.core.error_text import quote_text, decode_utf8_at, byte_slice

comptime _MAX_INSTRUCTIONS = 50_000_000  # circuit lines after unrolling
comptime _MAX_DEM_INSTRUCTIONS = 2_000_000  # DEM lines after unrolling: about 1 GB at a million mechanisms
comptime _MAX_DIGITS = 18  # significant digits of an index or count: 999999999999999999 fits in Int, and so does a sum of two
comptime _MAX_ID = 999_999_999_999_999_999  # the largest number of _MAX_DIGITS digits, also the largest shift_detectors total
comptime _MAX_QUBIT = 16_777_215  # 2^24 - 1, the largest target Stim takes ("Number too large"); bounds what from_stim allocates per qubit


def _stim_error(line: Int, msg: String) -> Error:
    return Error("QM-E734: Stim circuit line " + String(line) + ": " + msg + ".")


def _digits(s: StringSpan) -> Int:
    """`s` as a number of ASCII digits, at most `_MAX_DIGITS` after leading zeros (Stim reads
    `H 0001`); -1 for anything else. Stim writes indices and counts without a sign, '_' or
    spaces, which `Int(String)` would take, and `Int(String)` raises an uncoded error
    (QM-E999) on the rest."""
    var bs = s.as_bytes()
    var i = 0
    while i + 1 < len(bs) and Int(bs[i]) == ord("0"):  # keeps the last digit: "000" is 0
        i += 1
    if len(bs) == 0 or len(bs) - i > _MAX_DIGITS:
        return -1
    var v = 0
    for k in range(i, len(bs)):
        var d = Int(bs[k]) - ord("0")
        if d < 0 or d > 9:
            return -1
        v = 10 * v + d
    return v


def _non_ascii_error(dem: Bool, where_: Int, line: String) -> Error:
    """The first byte of `line` above 0x7F, named by its code point. Every later step slices
    lines by bytes, which stops the process inside a multi-byte character."""
    var bs = line.as_bytes()
    var i = 0
    while i < len(bs) and Int(bs[i]) < 0x80:
        i += 1
    var d = decode_utf8_at(bs, i)
    var what = String("a byte that is not UTF-8, ") + quote_text(byte_slice(line, i, i + 1))
    if d[0] >= 0:
        var h = hex(d[0], prefix="").upper()
        while h.byte_length() < 4:
            var h_next = "0" + h
            h = h_next^
        what = "the non-ASCII character " + quote_text(byte_slice(line, i, i + d[1])) + " (U+" + h + ")"
    var msg = quote_text(line) + " holds " + what + ". Hint: instructions, arguments and targets are ASCII; other text belongs in a # comment"
    return _dem_error(where_, msg) if dem else _stim_error(where_, msg)


struct _Parser:
    var lines: List[String]
    var numbers: List[Int]  # source line of each entry of `lines`
    var q_max: Int
    var clifford_ancilla: Bool

    def __init__(out self, text: String, dem: Bool) raises:
        self.lines = List[String]()
        self.numbers = List[Int]()
        self.q_max = -1
        self.clifford_ancilla = False
        var n = 0
        for raw in text.split("\n"):
            n += 1
            var s = String(raw)
            var hash = s.find("#").or_else(-1)
            if hash >= 0:
                var s_next = byte_slice(s, 0, hash)  # s[byte=0:hash] stops the process if the line starts inside a character
                s = s_next^
            var line = String(s.strip())  # strips ASCII whitespace only, byte by byte
            for b in line.as_bytes():
                if Int(b) >= 0x80:
                    raise _non_ascii_error(dem, n, line)
            if line.byte_length() > 0:
                self.lines.append(line^)
                self.numbers.append(n)


def _split_instruction(line: String, mut name: String, mut args: List[Float64], mut targets: List[String], where_: Int) raises:
    """`NAME(a, b) t0 t1`: fields, stripped. A tag, `NAME[text](a) t0`, stays part of
    `name` as written, so a tagged instruction matches no known one and is refused by
    name: dropping a tag could change what the line means."""
    var bs = line.as_bytes()
    var i = 0
    while i < len(bs) and Int(bs[i]) != ord(" ") and Int(bs[i]) != ord("(") and Int(bs[i]) != ord("["):
        i += 1
    name = String(line[byte=0:i]).upper()
    if i < len(bs) and Int(bs[i]) == ord("["):
        var start = i
        while i < len(bs) and Int(bs[i]) != ord("]"):  # Stim writes a literal ']' as \C
            i += 1
        if i == len(bs):
            raise _stim_error(where_, "missing ']' in '" + line + "'. Hint: a tag looks like NAME[tag](0.1)")
        i += 1
        name += String(line[byte=start:i])
    var rest = String(line[byte=i:].strip())
    args.clear()
    if rest.startswith("("):
        var close = rest.find(")").or_else(-1)
        if close < 0:
            raise _stim_error(where_, "missing ')' in '" + line + "'. Hint: arguments look like NAME(0.1, 0.2)")
        var inner = String(rest[byte=1:close])
        for a in inner.split(","):
            var t = String(a.strip())
            if t.byte_length() > 0:
                try:
                    args.append(Float64(t))
                except:
                    raise _stim_error(where_, "'" + t + "' in '" + line + "' is not a number. Hint: arguments look like NAME(0.1, 0.2)")
        var tail = String(rest[byte=close + 1:].strip())
        rest = tail^
    targets.clear()
    for t in rest.split(" "):
        var x = String(t.strip())
        if x.byte_length() > 0:
            targets.append(x^)


def _qubit(t: String, where_: Int) raises -> Int:
    var s = t
    if s.startswith("!"):
        var tail = String(s[byte=1:])
        s = tail^
    var q = _digits(s)
    if q < 0:
        raise _stim_error(where_, "'" + t + "' is not a qubit target. Hint: rec-controlled gates and sweep bits are not imported")
    return q


struct _Builder:
    var c: Circuit
    var coords: List[Float64]  # per detector
    var shift: List[Float64]
    var qubit_coords: Dict[Int, List[Float64]]
    var spare: Int
    var count: Int

    def __init__(out self, n: Int):
        self.c = Circuit(n, 0, "stim")
        self.coords = List[Float64]()
        self.shift = List[Float64]()
        self.qubit_coords = Dict[Int, List[Float64]]()
        self.spare = n - 1
        self.count = 0

    def measure(mut self, q: Int, invert: Bool, p: Float64):
        """Z measurement with a record-only flip probability and an inverted record."""
        if p > 0.0:
            # M(p) flips the record, not the qubit: copy to the spare qubit, measure there
            self.c.reset(self.spare)
            self.c.cx(q, self.spare)
            if invert:
                self.c.x(self.spare)
            self.c.x_error(p, self.spare)
            self.c.measure(self.spare, self.c.num_measurements)
            self.c.cx(q, self.spare)  # uncompute: the spare stays free for the next copy
            self.c.reset(self.spare)
            return
        if invert:
            self.c.x(q)
        self.c.measure(q, self.c.num_measurements)
        if invert:
            self.c.x(q)

    def basis_in(mut self, q: Int, letter: Int):
        if letter == 1:
            self.c.h(q)
        elif letter == 2:
            self.c.rx(1.5707963267948966, q)

    def basis_out(mut self, q: Int, letter: Int):
        if letter == 1:
            self.c.h(q)
        elif letter == 2:
            self.c.rx(-1.5707963267948966, q)

    def product_measure(mut self, qs: List[Int], letters: List[Int], invert: Bool, p: Float64) raises:
        for i in range(len(qs)):
            self.basis_in(qs[i], letters[i])
        var last = qs[len(qs) - 1]
        for i in range(len(qs) - 1):
            self.c.cx(qs[i], last)
        self.measure(last, invert, p)
        var i = len(qs) - 2
        while i >= 0:
            self.c.cx(qs[i], last)
            i -= 1
        for j in range(len(qs)):
            self.basis_out(qs[j], letters[j])


def _letter(s: String, where_: Int) raises -> Int:
    if s == "X":
        return 1
    if s == "Y":
        return 2
    if s == "Z":
        return 3
    raise _stim_error(where_, "'" + s + "' is not a Pauli target")


def _pauli_target(t: String, mut q: Int, mut l: Int, where_: Int) raises:
    """`X5` -> qubit 5, letter 1."""
    if t.byte_length() < 2:
        raise _stim_error(where_, "bad Pauli target '" + t + "'")
    l = _letter(String(t[byte=0:1]).upper(), where_)
    q = _qubit(String(t[byte=1:]), where_)


def _gate_1q(mut c: Circuit, name: String, q: Int) -> Bool:
    if name == "I": c.id(q)
    elif name == "X": c.x(q)
    elif name == "Y": c.y(q)
    elif name == "Z": c.z(q)
    elif name == "H" or name == "H_XZ": c.h(q)
    elif name == "S" or name == "SQRT_Z": c.s(q)
    elif name == "S_DAG" or name == "SQRT_Z_DAG": c.sdg(q)
    elif name == "SQRT_X": c.sx(q)
    elif name == "SQRT_X_DAG": c.sxdg(q)
    elif name == "SQRT_Y":
        c.ry(1.5707963267948966, q)
    elif name == "SQRT_Y_DAG":
        c.ry(-1.5707963267948966, q)
    elif name == "H_YZ":
        c.h(q)
        c.s(q)
        c.h(q)
        c.z(q)
    elif name == "H_XY":
        c.x(q)
        c.s(q)
    elif name == "C_XYZ":
        c.sdg(q)
        c.h(q)
    elif name == "C_ZYX":
        c.h(q)
        c.s(q)
    else:
        return False
    return True


def _gate_2q(mut c: Circuit, name: String, a: Int, b: Int) -> Bool:
    if name == "CX" or name == "CNOT" or name == "ZCX": c.cx(a, b)
    elif name == "CY" or name == "ZCY": c.cy(a, b)
    elif name == "CZ" or name == "ZCZ": c.cz(a, b)
    elif name == "SWAP": c.swap(a, b)
    elif name == "ISWAP": c.iswap(a, b)
    elif name == "ISWAP_DAG": c.add(Op.ISWAPDG, a, b)
    elif name == "XCX":
        c.h(a)
        c.cx(a, b)
        c.h(a)
    elif name == "XCZ": c.cx(b, a)
    elif name == "XCY":
        c.h(a)
        c.cy(a, b)
        c.h(a)
    elif name == "YCX" or name == "YCY" or name == "YCZ":
        c.rx(1.5707963267948966, a)
        if name == "YCX": c.cx(a, b)
        elif name == "YCY": c.cy(a, b)
        else: c.cz(a, b)
        c.rx(-1.5707963267948966, a)
    elif name == "SQRT_ZZ": c.rzz(1.5707963267948966, a, b)
    elif name == "SQRT_ZZ_DAG": c.rzz(-1.5707963267948966, a, b)
    elif name == "SQRT_XX": c.rxx(1.5707963267948966, a, b)
    elif name == "SQRT_XX_DAG": c.rxx(-1.5707963267948966, a, b)
    elif name == "SQRT_YY": c.ryy(1.5707963267948966, a, b)
    elif name == "SQRT_YY_DAG": c.ryy(-1.5707963267948966, a, b)
    else:
        return False
    return True


def _records(c: Circuit, targets: List[String], where_: Int) raises -> List[Int]:
    var out = List[Int]()
    for t in targets:
        var back = _digits(t[byte=5:t.byte_length() - 1]) if t.startswith("rec[-") and t.endswith("]") else -1
        if back < 1:
            raise _stim_error(where_, quote_text(t) + " is not a measurement record. Hint: write rec[-1]")
        var r = c.num_measurements - back
        if r < 0:
            raise _stim_error(where_, t + " reaches before the first measurement")
        out.append(r)
    return out^


def _stim_budget_error(line: Int) -> Error:
    return _stim_error(line, "more than " + String(_MAX_INSTRUCTIONS) + " instructions after unrolling. Hint: lower the REPEAT counts")


def _block_end(p: _Parser, i: Int, stop: Int) -> Int:
    """The index after the `}` that closes the REPEAT block whose body starts at entry `i` of
    `p.lines`, or -1 when no entry of lines[i:stop] closes it. Every line that ends with `{`
    opens a block."""
    var depth = 1
    var j = i
    while j < stop and depth > 0:
        if p.lines[j].endswith("{"):
            depth += 1
        elif p.lines[j] == "}":
            depth -= 1
        j += 1
    return j if depth == 0 else -1


def _name_is(line: String, word: StringSpan) -> Bool:
    """Whether `_split_instruction` reads the name of `line` as `word`, which is upper case:
    the name ends at a space, a `(` or the end of the line, and a tag (`[`) makes it another."""
    var bs = line.as_bytes()
    var ws = word.as_bytes()
    var n = len(ws)
    if len(bs) < n or (len(bs) > n and Int(bs[n]) != ord(" ") and Int(bs[n]) != ord("(")):
        return False
    for k in range(n):
        var c = Int(bs[k])
        if c >= ord("a") and c <= ord("z"):
            c -= 32
        if c != Int(ws[k]):
            return False
    return True


def _count_unrolled(p: _Parser, start: Int, stop: Int, level: Int, mut total: Int, budget: Int) raises -> Int:
    """Adds to `total` what `_run_block(p, start, stop, b, level)` adds to `b.count`, without
    running a line: one for each line it runs (a REPEAT line too) and one for each pass of a
    REPEAT. The first pass is walked and the others are multiplied out, so the time does not
    grow with the counts. Returns 0 when `total` stays within `budget` (at most 2^62), the
    source line at which `_run_block` would pass it, or -1 when a REPEAT nested too deeply, a
    bad count, an unclosed block or a stray `}` comes first, which `_run_block` then reports.
    The body of a REPEAT 0 is not read, as `_run_block` does not run it. `from_stim` calls it
    after `_max_qubit`, which has split every line, so `_split_instruction` cannot raise here."""
    var name = String("")
    var args = List[Float64]()
    var targets = List[String]()
    var i = start
    while i < stop:
        ref line = p.lines[i]
        var where_ = p.numbers[i]
        i += 1
        total += 1
        if total > budget:
            return where_
        if _name_is(line, "}"):
            return -1
        if not _name_is(line, "REPEAT"):
            continue
        _split_instruction(line, name, args, targets, where_)
        var count = _digits(targets[0]) if len(targets) > 0 else -1
        var j = _block_end(p, i, stop)
        if level >= MAX_NESTING or count < 0 or j < 0:
            return -1
        if count > 0:
            total += 1  # the first pass, walked
            if total > budget:
                return where_
            var before = total
            var inner = _count_unrolled(p, i, j - 1, level + 1, total, budget)
            if inner != 0:
                return inner
            var per_pass = 1 + total - before
            var room = budget - total
            if count - 1 > room // per_pass:
                # a later pass crosses, at its own charge (this line) or at a line of its body
                var into = room % per_pass
                if into == 0:
                    return where_
                var rest = 0
                return _count_unrolled(p, i, j - 1, level + 1, rest, into - 1)
            total += (count - 1) * per_pass
        i = j
    return 0


def _run_block(p: _Parser, start: Int, stop: Int, mut b: _Builder, level: Int) raises:
    """Execute lines[start:stop] (REPEAT recursion, targets resolved as we go).
    `level` is the number of REPEAT blocks around this one; the recursion is bounded by MAX_NESTING."""
    var i = start
    while i < stop:
        ref line = p.lines[i]
        var where_ = p.numbers[i]
        i += 1
        b.count += 1
        if b.count > _MAX_INSTRUCTIONS:  # from_stim's _count_unrolled refuses such text first
            raise _stim_budget_error(where_)
        var name = String("")
        var args = List[Float64]()
        var targets = List[String]()
        _split_instruction(line, name, args, targets, where_)
        if name == "REPEAT":
            if level >= MAX_NESTING:
                raise _stim_error(where_, "REPEAT nested deeper than " + String(MAX_NESTING) + " levels. Hint: write the inner blocks one after another")
            var count = _digits(targets[0]) if len(targets) > 0 else -1
            if count < 0:
                raise _stim_error(where_, "REPEAT needs a count from 0 to " + String(_MAX_ID) + ". Hint: REPEAT 3 { opens a block")
            var j = _block_end(p, i, stop)
            if j < 0:
                raise _stim_error(where_, "REPEAT block is not closed")
            for _ in range(count):
                # charge each pass, so an empty body cannot spin for a billion iterations
                b.count += 1
                if b.count > _MAX_INSTRUCTIONS:
                    raise _stim_budget_error(where_)
                _run_block(p, i, j - 1, b, level + 1)
            i = j
            continue
        if name == "}":
            raise _stim_error(where_, "unexpected '}' without a matching REPEAT block")
        if name == "TICK":
            b.c.tick()
            continue
        if name == "QUBIT_COORDS":
            for t in targets:
                b.qubit_coords[_qubit(t, where_)] = args.copy()
            continue
        if name == "SHIFT_COORDS":
            while len(b.shift) < len(args):
                b.shift.append(0.0)
            for k in range(len(args)):
                b.shift[k] += args[k]
            continue
        if name == "DETECTOR":
            for k in range(3):
                var v = args[k] if k < len(args) else 0.0
                b.coords.append(v + (b.shift[k] if k < len(b.shift) else 0.0))
            b.c.detector(_records(b.c, targets, where_))
            continue
        if name == "OBSERVABLE_INCLUDE":
            if len(args) != 1 or not (args[0] >= 0.0 and args[0] < 65536.0) or Float64(Int(args[0])) != args[0]:
                raise _stim_error(where_, "OBSERVABLE_INCLUDE takes one index, a whole number below 65536. Hint: OBSERVABLE_INCLUDE(0) rec[-1]")
            b.c.observable(Int(args[0]), _records(b.c, targets, where_))
            continue
        # noise
        var p0 = args[0] if len(args) > 0 else 0.0
        if (name == "DEPOLARIZE2" or name == "PAULI_CHANNEL_2" or name == "MXX" or name == "MYY" or name == "MZZ") and len(targets) % 2 != 0:
            raise _stim_error(where_, name + " takes pairs of targets")
        if name == "X_ERROR" or name == "Y_ERROR" or name == "Z_ERROR" or name == "DEPOLARIZE1":
            if not (p0 >= 0.0 and p0 <= 1.0):
                raise _stim_error(where_, name + " probability " + String(p0) + " is outside [0, 1]")
            for t in targets:
                var q = _qubit(t, where_)
                if name == "X_ERROR": b.c.x_error(p0, q)
                elif name == "Y_ERROR": b.c.y_error(p0, q)
                elif name == "Z_ERROR": b.c.z_error(p0, q)
                else: b.c.depolarize1(p0, q)
            continue
        if name == "DEPOLARIZE2":
            if not (p0 >= 0.0 and p0 <= 1.0):
                raise _stim_error(where_, name + " probability " + String(p0) + " is outside [0, 1]")
            for k in range(0, len(targets), 2):
                b.c.depolarize2(p0, _qubit(targets[k], where_), _qubit(targets[k + 1], where_))
            continue
        if name == "PAULI_CHANNEL_1":
            if len(args) != 3:
                raise _stim_error(where_, "PAULI_CHANNEL_1 takes 3 probabilities")
            if not (args[0] >= 0.0 and args[1] >= 0.0 and args[2] >= 0.0 and args[0] + args[1] + args[2] <= 1.0 + 1e-9):
                raise _stim_error(where_, "PAULI_CHANNEL_1 probabilities must be non-negative and sum to at most 1")
            for t in targets:
                b.c.pauli_channel_1(args[0], args[1], args[2], _qubit(t, where_))
            continue
        if name == "PAULI_CHANNEL_2":
            var pc2_tot = 0.0
            for a in args:
                if not (a >= 0.0 and a <= 1.0):
                    raise _stim_error(where_, "PAULI_CHANNEL_2 probability " + String(a) + " is outside [0, 1]")
                pc2_tot += a
            if not (pc2_tot <= 1.0 + 1e-9):
                raise _stim_error(where_, "PAULI_CHANNEL_2 probabilities sum to " + String(pc2_tot) + " > 1")
            for k in range(0, len(targets), 2):
                b.c.pauli_channel_2(args, _qubit(targets[k], where_), _qubit(targets[k + 1], where_))
            continue
        if name == "E" or name == "CORRELATED_ERROR" or name == "ELSE_CORRELATED_ERROR":
            if not (p0 >= 0.0 and p0 <= 1.0):
                raise _stim_error(where_, name + " probability " + String(p0) + " is outside [0, 1]")
            var qs = List[Int]()
            var ls = List[Int]()
            for t in targets:
                var q = 0
                var l = 0
                _pauli_target(t, q, l, where_)
                qs.append(q)
                ls.append(l)
            b.c.correlated_error(p0, qs, ls, name == "ELSE_CORRELATED_ERROR")
            continue
        # measurements and resets
        if name == "M" or name == "MZ" or name == "MR" or name == "MRZ" or name == "MX" or name == "MY" or name == "MRX" or name == "MRY":
            if not (p0 >= 0.0 and p0 <= 1.0):
                raise _stim_error(where_, name + " flip probability " + String(p0) + " is outside [0, 1]")
            for t in targets:
                var q = _qubit(t, where_)
                var inv = t.startswith("!")
                var letter = 1 if name == "MX" or name == "MRX" else (2 if name == "MY" or name == "MRY" else 3)
                b.basis_in(q, letter)
                b.measure(q, inv, p0)
                b.basis_out(q, letter)
                if name.startswith("MR"):
                    b.c.reset(q)
                    if letter == 1:
                        b.c.h(q)
                    elif letter == 2:
                        b.c.rx(-1.5707963267948966, q)
            continue
        if name == "R" or name == "RZ" or name == "RX" or name == "RY":
            for t in targets:
                var q = _qubit(t, where_)
                b.c.reset(q)
                if name == "RX":
                    b.c.h(q)
                elif name == "RY":
                    b.c.rx(-1.5707963267948966, q)
            continue
        if name == "MPP":
            if not (p0 >= 0.0 and p0 <= 1.0):
                raise _stim_error(where_, "MPP flip probability " + String(p0) + " is outside [0, 1]")
            for t in targets:
                var inv = t.startswith("!")
                var body = String(t[byte=1:]) if inv else t
                var qs = List[Int]()
                var ls = List[Int]()
                for part in body.split("*"):
                    var q = 0
                    var l = 0
                    _pauli_target(String(part), q, l, where_)
                    qs.append(q)
                    ls.append(l)
                b.product_measure(qs, ls, inv, p0)
            continue
        if name == "MXX" or name == "MYY" or name == "MZZ":
            if not (p0 >= 0.0 and p0 <= 1.0):
                raise _stim_error(where_, name + " flip probability " + String(p0) + " is outside [0, 1]")
            var l = 1 if name == "MXX" else (2 if name == "MYY" else 3)
            for k in range(0, len(targets), 2):
                var qs: List[Int] = [_qubit(targets[k], where_), _qubit(targets[k + 1], where_)]
                var ls: List[Int] = [l, l]
                b.product_measure(qs, ls, targets[k].startswith("!") != targets[k + 1].startswith("!"), p0)
            continue
        # gates
        var ok = False
        if len(targets) > 0 and _gate_1q(b.c, name, _qubit(targets[0], where_)):
            ok = True
            for k in range(1, len(targets)):
                _ = _gate_1q(b.c, name, _qubit(targets[k], where_))
        elif len(targets) >= 2 and _gate_2q(b.c, name, _qubit(targets[0], where_), _qubit(targets[1], where_)):
            ok = True
            if len(targets) % 2 != 0:
                raise _stim_error(where_, name + " takes pairs of targets")
            for k in range(2, len(targets), 2):
                _ = _gate_2q(b.c, name, _qubit(targets[k], where_), _qubit(targets[k + 1], where_))
        if not ok:
            raise _stim_error(where_, "'" + name + "' is not imported. Hint: docs/reference/qec.md lists the supported instructions")


def _max_qubit(p: _Parser, mut needs_spare: Bool) raises -> Int:
    var q_max = -1
    var name = String("")
    var args = List[Float64]()
    var targets = List[String]()
    for i in range(len(p.lines)):
        if p.lines[i] == "}":
            continue
        _split_instruction(p.lines[i], name, args, targets, p.numbers[i])
        if name.startswith("REPEAT") or name == "DETECTOR" or name == "OBSERVABLE_INCLUDE" or name == "TICK" or name == "SHIFT_COORDS":
            continue
        if name.startswith("M") and len(args) > 0 and args[0] > 0.0:
            needs_spare = True
        for t in targets:
            # digits of each operand: X1*Y2, !3, 7
            var v = 0
            var top = -1  # largest number in this target
            for c in t.as_bytes():
                var d = Int(c)
                if d >= ord("0") and d <= ord("9"):
                    v = min(10 * v + (d - ord("0")), _MAX_QUBIT + 1)  # saturates: no overflow
                    top = max(top, v)
                else:
                    v = 0
            if top > _MAX_QUBIT:
                raise _stim_error(p.numbers[i], quote_text(t) + " holds a number above " + String(_MAX_QUBIT) + ". Hint: Stim takes targets up to 16777215 (2^24 - 1)")
            q_max = max(q_max, top)
    return q_max


def from_stim(text: String) raises -> CodeCircuit:
    """Parse Stim circuit text. QM-E734 on anything it cannot represent exactly."""
    var p = _Parser(text, False)
    var spare = False
    var n = _max_qubit(p, spare) + 1
    if spare:
        n += 1
    # count the unrolled lines first, so that text past the budget builds nothing
    var total = 0
    var over = _count_unrolled(p, 0, len(p.lines), 0, total, _MAX_INSTRUCTIONS)
    if over > 0:
        raise _stim_budget_error(over)
    var b = _Builder(max(n, 1))
    _run_block(p, 0, len(p.lines), b, 0)
    b.c.num_clbits = max(b.c.num_clbits, 0)
    var cc = CodeCircuit(b.c.copy(), "stim", "", 0, 0, NoiseParams.noiseless())
    cc.detector_coords = b.coords.copy()
    var flat = List[Float64](length=2 * b.c.num_qubits, fill=0.0)
    for kv in b.qubit_coords.items():
        for k in range(min(2, len(kv.value))):
            flat[2 * kv.key + k] = kv.value[k]
    cc.qubit_coords = flat^
    return cc^


# ---------------------------------------------------------------------------
# Detector error models
# ---------------------------------------------------------------------------
def _dem_error(line: Int, msg: String) -> Error:
    return Error("QM-E735: detector error model line " + String(line) + ": " + msg + ".")


def _dem_id(t: String, prefix: String, where_: Int) raises -> Int:
    """The number of a `D3` or `L0` target, `prefix` being "D" or "L"; Stim also takes `d3` and `l0`."""
    var k = _digits(t[byte=1:]) if t.startswith(prefix) or t.startswith(prefix.lower()) else -1
    if k < 0:  # the hint names the prefix that was expected, not the target that was written
        raise _dem_error(where_, "bad target " + quote_text(t) + ". Hint: targets look like " + prefix + "3, with ids up to " + String(_MAX_ID))
    return k


struct _DemBuilder:
    var dem: DetectorErrorModel
    var offset: Int
    var max_det: Int
    var max_obs: Int
    var count: Int  # lines after unrolling, the budget of _MAX_DEM_INSTRUCTIONS

    def __init__(out self):
        self.dem = DetectorErrorModel(0, 0)
        self.offset = 0
        self.max_det = -1
        self.max_obs = -1
        self.count = 0


def _run_dem(p: _Parser, start: Int, stop: Int, mut b: _DemBuilder, level: Int) raises:
    """`level` is the number of repeat blocks around this one; bounded by MAX_NESTING."""
    var i = start
    while i < stop:
        ref line = p.lines[i]
        var where_ = p.numbers[i]
        i += 1
        b.count += 1
        if b.count > _MAX_DEM_INSTRUCTIONS:
            raise _dem_error(where_, "more than " + String(_MAX_DEM_INSTRUCTIONS) + " instructions after unrolling. Hint: lower the repeat counts")
        var name = String("")
        var args = List[Float64]()
        var targets = List[String]()
        _split_instruction(line, name, args, targets, where_)
        name = name.lower()
        if name == "repeat":
            if level >= MAX_NESTING:
                raise _dem_error(where_, "repeat nested deeper than " + String(MAX_NESTING) + " levels. Hint: write the inner blocks one after another")
            var count = _digits(targets[0]) if len(targets) > 0 else -1
            if count < 0:
                raise _dem_error(where_, "repeat needs a count from 0 to " + String(_MAX_ID) + ". Hint: repeat 3 { opens a block")
            var depth = 1
            var j = i
            while j < stop and depth > 0:
                if p.lines[j].endswith("{"):
                    depth += 1
                elif p.lines[j] == "}":
                    depth -= 1
                j += 1
            if depth != 0:
                raise _dem_error(where_, "repeat block is not closed")
            for _ in range(count):
                b.count += 1
                if b.count > _MAX_DEM_INSTRUCTIONS:
                    raise _dem_error(where_, "more than " + String(_MAX_DEM_INSTRUCTIONS) + " instructions after unrolling. Hint: lower the repeat counts")
                _run_dem(p, i, j - 1, b, level + 1)
            i = j
        elif name == "}":
            raise _dem_error(where_, "unexpected '}' without a matching repeat block")
        elif name == "shift_detectors":
            var shift = _digits(targets[0]) if len(targets) == 1 else -1
            if shift < 0:
                raise _dem_error(where_, "shift_detectors takes one count from 0 to " + String(_MAX_ID))
            if b.offset + shift > _MAX_ID:  # offset + id stays below 2 * 10^18, inside Int
                raise _dem_error(where_, "shift_detectors moves detector ids past " + String(_MAX_ID))
            b.offset += shift
        elif name == "detector":
            for t in targets:
                b.max_det = max(b.max_det, b.offset + _dem_id(t, "D", where_))
        elif name == "logical_observable":
            for t in targets:
                var k = _dem_id(t, "L", where_)
                if k >= 64:
                    raise _dem_error(where_, "at most 64 logical observables")
                b.max_obs = max(b.max_obs, k)
        elif name == "error":
            if len(args) != 1:
                raise _dem_error(where_, "error takes one probability")
            if not (args[0] >= 0.0 and args[0] <= 1.0):
                raise _dem_error(where_, "error probability " + String(args[0]) + " is outside [0, 1]")
            var comps = List[List[Int]]()
            var comp_obs = List[UInt64]()
            comps.append(List[Int]())
            comp_obs.append(0)
            for t in targets:
                if t == "^":
                    comps.append(List[Int]())
                    comp_obs.append(0)
                elif t.startswith("D") or t.startswith("d"):
                    var d = b.offset + _dem_id(t, "D", where_)
                    b.max_det = max(b.max_det, d)
                    comps[len(comps) - 1].append(d)
                elif t.startswith("L") or t.startswith("l"):
                    var k = _dem_id(t, "L", where_)
                    if k >= 64:
                        raise _dem_error(where_, "at most 64 logical observables")
                    b.max_obs = max(b.max_obs, k)
                    comp_obs[len(comp_obs) - 1] ^= UInt64(1) << UInt64(k)
                else:
                    raise _dem_error(where_, "bad target " + quote_text(t) + ". Hint: targets look like D3, L0 or ^")
            var full = List[Int]()
            var obs = UInt64(0)
            for c in range(len(comps)):
                sort(comps[c])
                var dedup = List[Int](capacity=len(comps[c]))
                var ci = 0
                while ci < len(comps[c]):
                    if ci + 1 < len(comps[c]) and comps[c][ci] == comps[c][ci + 1]:
                        ci += 2
                    else:
                        dedup.append(comps[c][ci])
                        ci += 1
                comps[c] = dedup^
                full = _xor_sorted(full, comps[c])
                obs ^= comp_obs[c]
            var e = DemError(args[0], full^, obs)
            if len(comps) > 1:
                e.comp_dets = comps.copy()
                e.comp_obs = comp_obs.copy()
            b.dem.errors.append(e^)
        else:
            raise _dem_error(where_, "unknown instruction '" + name + "'")


def parse_dem(text: String) raises -> DetectorErrorModel:
    """Stim detector error model text; `repeat` blocks are expanded."""
    var p = _Parser(text, True)
    var b = _DemBuilder()
    _run_dem(p, 0, len(p.lines), b, 0)
    b.dem.num_detectors = b.max_det + 1
    b.dem.num_observables = b.max_obs + 1
    return b.dem.copy()


def sample_dem(dem: DetectorErrorModel, shots: Int, seed: UInt64 = 1234) raises -> DetectorSamples:
    """Detection events drawn from the model directly, no circuit: each error fires
    in each shot with its probability, geometric skips over the shots."""
    check_shots(shots)
    var out = DetectorSamples(shots, dem.num_detectors, dem.num_observables)
    var rng = Rng(seed)
    var D = dem.num_detectors
    var K = min(64, dem.num_observables)
    for e in dem.errors:
        if not (e.p >= 0.0 and e.p <= 1.0):
            raise Error("QM-E735: error probability " + String(e.p) + " is outside [0, 1]. Hint: probabilities are in [0, 1].")
        if e.p == 0.0 or shots == 0:
            continue
        var lp = log(1.0 - e.p) if e.p < 1.0 else -1e300
        var s0 = log(1.0 - rng.uniform()) / lp
        if not (s0 >= 0.0 and s0 < Float64(shots)):
            continue
        var shot = Int(s0)
        while shot < shots:
            var b = shot // BATCH
            var s = shot % BATCH
            var word = s >> 6
            var bit = UInt64(1) << UInt64(s & 63)
            for d in e.dets:
                if d >= 0 and d < D:
                    var at = (b * D + d) * FW + word
                    out.dets[at] = out.dets[at] ^ bit
            if e.obs != 0:
                for k in range(K):
                    if (e.obs >> UInt64(k)) & 1 != 0:
                        var at = (b * dem.num_observables + k) * FW + word
                        out.obs[at] = out.obs[at] ^ bit
            # Draw before checking rem so the seeded RNG stream matches 0.7.0 even when firing on the last shot.
            var step = log(1.0 - rng.uniform()) / lp
            var rem = shots - shot - 1
            if rem <= 0 or not (step >= 0.0 and step < Float64(rem)):
                break
            shot += 1 + Int(step)
    return out^
