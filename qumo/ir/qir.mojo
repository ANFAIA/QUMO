"""QIR export: a `Circuit` as a QIR 1.0 Base Profile module, in LLVM text (`.ll`).

QIR is the LLVM-based format of the QIR Alliance (https://github.com/qir-alliance/qir-spec).
`to_qir(c)` writes the Base Profile of QIR 1.0, with typed pointers (`%Qubit*`, `%Result*`).
Consumers exercised: bench/crosscheck/qir.py parses and verifies the modules with pyqir 0.12.9
and llvm-as 18, and runs them on qir-runner 0.9.7 and on the QDK 1.34 simulator
(`qdk.simulation.run_qir`); pyqir 0.10.6 parsed and verified some by hand. No Azure Quantum
target and no hardware was tried; such targets may expect other calls (the QDK's own Base
Profile output uses `__quantum__qis__m__body` and `__quantum__rt__tuple_record_output`).
tests/test_qir_export.mojo checks the contract below in Mojo. This module imports only `qumo.ir`.

Module. Four blocks in the entry point `@ENTRYPOINT__main`, which takes no argument and
returns `i64 0`: `entry` (`__quantum__rt__initialize`), `body` (gates), `measurements`
(`__quantum__qis__mz__body`, result `writeonly`, attribute `"irreversible"`) and `output`
(`__quantum__rt__array_record_output`, then one `__quantum__rt__result_record_output` per
clbit). Attributes `"entry_point"`, `"output_labeling_schema"="qumo_v1"`,
`"qir_profiles"="base_profile"`, `"required_num_qubits"`, `"required_num_results"`; module flags
`qir_major_version` 1, `qir_minor_version` 0, `dynamic_qubit_management` and
`dynamic_result_management` false. Output labels are `c` for the array and `c0`, `c1`, ...
for the clbits.

Gates. `qir_gate_set()` is `x y z h s sdg t tdg rx ry rz cx cz swap ccx`, which qir-runner,
the QDK and `pyqir.qis` all have (`sdg` and `tdg` are `s__adj` and `t__adj`; `cx` is
`__quantum__qis__cx__body`, as in the QDK, which rejects `cnot`). They are the gate rows of
one table of callees (`_qis_table`), from which the calls, the declarations and the gate set
are made. `qir_lower_gate` rewrites every other unitary opcode into that set, exactly, with
the global phase it returns (g = e^{i phase} * out): multi-qubit gates other than `ccz` with
`expand_rule` of qumo/ir/gateset.mojo, applied until only gates of the set remain (no second
copy of those rules); `ccz` and the one-qubit gates with rules of the exporter: `sx = h s h`,
`sxdg = h sdg h`, `p(l) = e^{i l/2} rz(l)`, `u(t, f, l) = e^{i (f+l)/2} rz(l) ry(t) rz(f)`
(time order), `id` = no call and `ccz(a, b, c) = h(c) ccx(a, b, c) h(c)` (H X H = Z, so no
phase; basis translation in qumo/compiler/basis.mojo still uses the 13-gate Clifford+T form
of `expand_rule`). Calls per opcode: 1 for the 15 gates of the set and `p`, 0 for `id`, 3 for
`sx sxdg u cy rzz cswap ccz`, 4 for `cry crz`, 5 for `cp`, 6 for `iswap iswapdg ecr crx`,
7 for `ch rxx ryy`.

Contract.

* Qubits: qubit q is the static id q (`null` for 0); `required_num_qubits` = `c.num_qubits`.
* Results: the k-th `measure` in program order writes result k, and the `mz` calls keep that
  order; `required_num_results` = the number of measurements.
* Output: `array_record_output(num_clbits, "c")`, then for each clbit b
  `result_record_output(r, "c<b>")`, with r the last measurement into b (QDK 1.34 does the
  same). A QUMO bitstring is that array read right to left: `"001"` is `[One, Zero, Zero]`.
* Per qubit: any number of `reset` before its first use (dropped: a qubit starts in |0>),
  then gates, then at most one `measure`, then only barriers, annotations and noise. Every
  operand of a gate counts, and so does `id`, although it emits no call. Gates on other
  qubits may follow a measurement. Barriers, ticks, detectors and observables are dropped.
  No instruction may carry a classical condition.
* Phase and noise: QIR has no global phase. `c.global_phase` (it must be finite) plus the
  phases of the lowering, added in program order, is written as one comment,
  `; global phase <x> (not expressible in QIR)`, at the end of the body when it is not 0; the
  sum is infinite only for angles near the largest double, and then reads `inf` or `-inf`. A
  noise channel becomes `; noise channel not exported: <op>(<numbers>) q[<i>]` in the body,
  in program order: one that follows a qubit's measurement still comes before the `mz` calls,
  which are all in the next block.
* Angles: `qir_double(v)`: `String(v)` with `.0` inserted before `e`, or appended when it
  has no `.` (`3.0`, `1.0e-07`, `5.0e-324`, `-0.0`; LLVM rejects `3`, `1e-07`, `inf`, `nan`).
  The text is read back, and if it ever does not give the same bits the literal is LLVM's
  exact hex form (`0x43663152CB82A09D`). Mojo 1.2 needed that for some whole numbers from
  2^54 up; Mojo 1.3 prints them right and the hex form is a safety net that the tests
  expect never to be used. Every literal denotes the double bit for bit.
* Determinism: the text depends only on `ops`, `num_qubits`, `num_clbits` and
  `global_phase`, never on the circuit name, parameter names or Kraus channel names; comments
  hold only opcode names and numbers, so the module is printable ASCII and newlines. A
  function is declared if and only if it is called, in the order of the table: the runtime
  initialize, the one-qubit gates, `cx cz swap`, `ccx`, `rx ry rz`, `mz`, the records.

Errors, in this order (the first failing check wins; messages name instruction #i, its op and
the qubit or clbit): `Circuit.validate()` (QM-E001, QM-E002, QM-E003); an unbound parameter
(QM-E102: bind it, or export OpenQASM 3); register sizes (QM-E592); a NaN or infinite
`c.global_phase` (QM-E591); the first offending instruction in program order: an operation
after the qubit's measurement (a second `measure` included), a reset after first use or any
condition (QM-E590), a measurement into a clbit outside the register, a NaN or infinite angle
or an opcode with no QIR form (QM-E591), the line that takes the module past the limit
(QM-E592); then a clbit that no measurement writes (QM-E591: every clbit is recorded, and its
value would be undefined; QDK 1.34's own OpenQASM compiler rejects such a bit, "unsupported
Result literal in output"); then the phase comment, if it is the line past the limit
(QM-E592). QM-E593 means the exporter broke one of its own invariants (a bug).

Cost. Input may be untrusted (MCP). The entry point has at most 2^20 lines that are calls or
comments (gates after lowering, measurements, the initialize call, the output records, noise
comments and the phase comment), and the module at most 2^20 qubits; both are counted, by
lowering each gate, before any text is written (QM-E592). The longest of these lines is a
`ccx` on three 7-digit ids (168 bytes); a record (at most 168 bytes) also brings the
definition of its label (at most 52 bytes), and every clbit needs a measurement line of its
own. So the text is below 2^20 * 220 bytes + 4 KiB (about 231 MB); the largest module that
tests/test_qir_export.mojo builds at the limit (measurement and record pairs on 7-digit qubit
ids) has 182,994,517 bytes. An MCP response holds the module twice (`qir` and the content
text). Two passes over `ops` (check, count and size; then write, with
one reused lowering buffer and no lowered `Circuit`); the text is allocated once, from an
upper bound of its size that pass 1 adds up line by line from the same string pieces the
writer uses. A text longer than that bound is QM-E593 in every build, not a reallocation or a
debug-only check: the bound is what the size limit above rests on, so a wrong one must fail
the tests. Time O(ops + lines + qubits + clbits), memory the output plus O(qubits + clbits).

Not in the Base Profile, so not exported here: mid-circuit measurement followed by gates on
the same qubit, reset after use and conditions (the Adaptive Profile), a `Program` with
runtime regions (QM-E585 at the CLI and MCP), QIR 2.0 (opaque `ptr`) and bitcode.
"""

from std.math import isnan, isinf
from std.memory import bitcast

from qumo.ir.circuit import Circuit, Instruction
from qumo.ir.gates import Op, op_name, op_arity, op_num_params, op_is_noise, op_is_annotation
from qumo.ir.gateset import GateSet, expand_rule, rule_gate

comptime QIR_MAX_LINES = 1048576  # 2^20: calls and comment lines of the entry point
comptime QIR_MAX_QUBITS = 1048576  # 2^20
comptime _MAX_LOWERING_STEPS = 64  # rewrites of one gate; the deepest rule takes 4
comptime _LITERAL_MAX = 24  # longest double literal, "-2.2250738585072014e-308"

comptime _HINT_PROFILE = " Hint: measure each qubit once, after its last gate, unconditionally; or export OpenQASM 3 (to_qasm, CLI --to qasm3), which keeps mid-circuit measurement, reset and conditions."
comptime _HINT_SIZE = " Hint: split the circuit, or export OpenQASM 3 (to_qasm, CLI --to qasm3)."
comptime _HINT_BUG = " Hint: report this as a QUMO bug, with the circuit."


# ----------------------------------------------------------------------------
# The table of callees
# ----------------------------------------------------------------------------
@fieldwise_init
struct _Qis(Copyable):
    """One function a module may call. A gate row names the QUMO opcode it implements, its
    number of qubit operands and whether a `double` angle comes first; the writer has no
    per-gate code, so a new native gate is one more row."""

    var name: String  # e.g. "__quantum__qis__h__body"
    var params: String  # LLVM parameter types of the declaration
    var attrs: String  # written after the declaration, e.g. " #1"
    var opcode: Int  # the QUMO gate; -1 for the runtime functions and mz
    var qubits: Int
    var angle: Bool


def _gate(name: String, opcode: Int, qubits: Int, angle: Bool) -> _Qis:
    var p = String("double, ") if angle else String()
    for j in range(qubits):
        if j > 0:
            p += ", "
        p += "%Qubit*"
    return _Qis("__quantum__qis__" + name, p^, String(), opcode, qubits, angle)


def _qis_table() -> List[_Qis]:
    """Every function a module may call, in declaration order."""
    var t = List[_Qis]()
    t.append(_Qis("__quantum__rt__initialize", "i8*", "", -1, 0, False))
    t.append(_gate("x__body", Op.X, 1, False))
    t.append(_gate("y__body", Op.Y, 1, False))
    t.append(_gate("z__body", Op.Z, 1, False))
    t.append(_gate("h__body", Op.H, 1, False))
    t.append(_gate("s__body", Op.S, 1, False))
    t.append(_gate("s__adj", Op.SDG, 1, False))
    t.append(_gate("t__body", Op.T, 1, False))
    t.append(_gate("t__adj", Op.TDG, 1, False))
    t.append(_gate("cx__body", Op.CX, 2, False))
    t.append(_gate("cz__body", Op.CZ, 2, False))
    t.append(_gate("swap__body", Op.SWAP, 2, False))
    t.append(_gate("ccx__body", Op.CCX, 3, False))
    t.append(_gate("rx__body", Op.RX, 1, True))
    t.append(_gate("ry__body", Op.RY, 1, True))
    t.append(_gate("rz__body", Op.RZ, 1, True))
    t.append(_Qis("__quantum__qis__mz__body", "%Qubit*, %Result* writeonly", " #1", -1, 0, False))
    t.append(_Qis("__quantum__rt__array_record_output", "i64, i8*", "", -1, 0, False))
    t.append(_Qis("__quantum__rt__result_record_output", "%Result*, i8*", "", -1, 0, False))
    return t^


def _qis_index(t: List[_Qis], name: String) raises -> Int:
    for i in range(len(t)):
        if t[i].name == name:
            return i
    raise Error("QM-E593: QIR export: internal error, '" + name + "' is not in the table of callees." + _HINT_BUG)


# ----------------------------------------------------------------------------
# Gate set and lowering
# ----------------------------------------------------------------------------
def qir_gate_set() -> GateSet:
    """The gates written as QIS calls: `x y z h s sdg t tdg rx ry rz cx cz swap ccx` (the
    gate rows of the table of callees)."""
    var t = _qis_table()
    var ks = List[Int]()
    for i in range(len(t)):
        if t[i].opcode >= 0:
            ks.append(t[i].opcode)
    return GateSet(ks)


def _plain(k: Int, g: Instruction) -> Instruction:
    """`g` as a gate of kind `k` with only its own operands and angle (no condition)."""
    var a = op_arity(k)
    return Instruction.make(k, g.q0, g.q1 if a >= 2 else -1, g.q2 if a >= 3 else -1,
                            g.p0 if op_num_params(k) > 0 else 0.0)


def _no_form(k: Int) -> Error:
    return Error("QM-E591: QIR export: opcode " + String(k) + " ('" + op_name(k) + "') has no QIR form. Hint: build the circuit from QUMO's gates ('qumo describe gates'), or export OpenQASM 3 (to_qasm, CLI --to qasm3).")


def _unbound(what: String) -> Error:
    """QM-E102, the one text for an unbound parameter."""
    return Error("QM-E102: QIR export needs bound parameters; " + what + ". Hint: call bind() first (CLI and MCP: pass 'params'), or export OpenQASM 3 (to_qasm, CLI --to qasm3), which keeps 'input float' parameters.")


def _lower(g: Instruction, gs: GateSet, mut out: List[Instruction],
           mut stack: List[Instruction], mut seq: List[Instruction]) raises -> Float64:
    """Append `g` rewritten into `gs` to `out`; return the phase. `stack` and `seq` are
    scratch buffers, reused from gate to gate."""
    var k0 = g.kind
    if k0 < 0 or k0 > Op.CCZ:
        raise _no_form(k0)
    for j in range(op_num_params(k0)):
        if g.param(j).is_symbolic():
            raise _unbound("'" + op_name(k0) + "' has a symbolic angle")
    if gs.has(k0):
        out.append(_plain(k0, g))
        return 0.0
    var phase = 0.0
    var steps = 0
    stack.clear()
    stack.append(g)
    while len(stack) > 0:
        var h = stack.pop()
        var k = h.kind
        if k < 0 or k > Op.CCZ:
            raise _no_form(k)
        if gs.has(k):
            out.append(_plain(k, h))
            continue
        steps += 1
        if steps > _MAX_LOWERING_STEPS:
            raise Error("QM-E593: QIR export: internal error, lowering '" + op_name(k0) + "' took more than " + String(_MAX_LOWERING_STEPS) + " rewrites." + _HINT_BUG)
        if k == Op.I:
            continue
        seq.clear()
        var q = h.q0
        if k == Op.SX:
            seq.append(rule_gate(Op.H, q))
            seq.append(rule_gate(Op.S, q))
            seq.append(rule_gate(Op.H, q))
        elif k == Op.SXDG:
            seq.append(rule_gate(Op.H, q))
            seq.append(rule_gate(Op.SDG, q))
            seq.append(rule_gate(Op.H, q))
        elif k == Op.P:
            # p(l) = diag(1, e^{il}) = e^{il/2} rz(l)
            seq.append(rule_gate(Op.RZ, q, p0=h.p0))
            phase += h.p0.value() / 2
        elif k == Op.U:
            # u(t, f, l) = e^{i(f+l)/2} rz(f) ry(t) rz(l), as matrices; rz(l) acts first.
            # f/2 + l/2, not (f + l)/2: finite for every finite f and l.
            seq.append(rule_gate(Op.RZ, q, p0=h.p2))
            seq.append(rule_gate(Op.RY, q, p0=h.p0))
            seq.append(rule_gate(Op.RZ, q, p0=h.p1))
            phase += h.p1.value() / 2 + h.p2.value() / 2
        elif k == Op.CCZ and gs.has(Op.CCX) and gs.has(Op.H):
            # ccz = h ccx h, H on the last operand: H X H = Z exactly, no phase
            seq.append(rule_gate(Op.H, h.q2))
            seq.append(rule_gate(Op.CCX, h.q0, h.q1, h.q2))
            seq.append(rule_gate(Op.H, h.q2))
        elif op_arity(k) >= 2:
            var dropped = False
            phase += expand_rule(h, gs, seq, dropped)
            if len(seq) == 0 or dropped:
                raise _no_form(k0)
        else:
            raise _no_form(k0)
        # the first gate of the rewrite is taken next
        var j = len(seq) - 1
        while j >= 0:
            stack.append(seq[j])
            j -= 1
    return phase


def qir_lower_gate(g: Instruction, mut out: List[Instruction]) raises -> Float64:
    """Append unitary `g` rewritten into `qir_gate_set()` to `out` and return the phase:
    g = e^{i phase} * (the appended gates, in time order). QM-E590 for a classically
    conditioned `g` (the gates it returns carry no condition, so the lowering would drop it),
    QM-E591 for an opcode that is not a unitary gate, QM-E102 for a symbolic angle."""
    if g.cond >= 0 or g.cond_reg >= 0:
        raise Error("QM-E590: QIR Base Profile: '" + op_name(g.kind) + "' is classically conditioned, and the lowered gates carry no condition. Hint: lower the gate without its condition and keep the condition yourself; the Base Profile has no branches.")
    var stack = List[Instruction]()
    var seq = List[Instruction]()
    return _lower(g, qir_gate_set(), out, stack, seq)


# ----------------------------------------------------------------------------
# Literals
# ----------------------------------------------------------------------------
def _hex_double(v: Float64) -> String:
    """LLVM's exact hex form of a double: `0x` and 16 upper-case hex digits of its bits."""
    var b = bitcast[DType.uint64](v)
    var digits = String("0123456789ABCDEF")
    var s = String("0x")
    var i = 15
    while i >= 0:
        var d = Int((b >> UInt64(4 * i)) & 0xF)
        s += digits[byte=d:d + 1]
        i -= 1
    return s^


def qir_double(v: Float64) raises -> String:
    """LLVM `double` literal of `v` that denotes it bit for bit (see the module docstring).
    QM-E591 for NaN and infinities, which have no literal here."""
    if isnan(v) or isinf(v):
        raise Error("QM-E591: QIR export: the angle " + String(v) + " is not finite and has no LLVM double literal. Hint: use a finite angle.")
    var s = String(v)
    if "." not in s:
        var e = s.find("e").or_else(-1)
        if e >= 0:
            var fixed = String(s[byte=0:e]) + ".0" + String(s[byte=e:])
            s = fixed^
        else:
            s += ".0"
    if abs(v) >= 1e16 and bitcast[DType.uint64](Float64(s)) != bitcast[DType.uint64](v):
        return _hex_double(v)
    return s^


def _comment_real(v: Float64) raises -> String:
    """A number in a comment: the literal form, or `nan` / `inf` (comments only)."""
    if isnan(v) or isinf(v):
        return String(v)
    return qir_double(v)


def _digits(n: Int) -> Int:
    var d = 1
    var x = n
    while x >= 10:
        x //= 10
        d += 1
    return d


# ----------------------------------------------------------------------------
# Writing. Every byte of the module is one of the pieces below, a name or parameter list of
# the table of callees, an opcode name, an integer or a number literal (at most
# `_LITERAL_MAX` characters). The `_*_max` functions add up the same pieces, so the size
# reserved before writing follows any edit of a piece.
# ----------------------------------------------------------------------------
comptime _TYPES = "%Qubit = type opaque\n%Result = type opaque\n"
comptime _DEFINE = "\ndefine i64 @ENTRYPOINT__main() #0 {\nentry:\n"
comptime _INIT_ARGS = "i8* null)\n"
comptime _TO_BODY = "  br label %body\nbody:\n"
comptime _TO_MEASUREMENTS = "  br label %measurements\nmeasurements:\n"
comptime _TO_OUTPUT = "  br label %output\noutput:\n"
comptime _RET = "  ret i64 0\n}\n\n"
comptime _DECLARE = "declare void @"
comptime _ATTRS = "\nattributes #0 = { \"entry_point\" \"output_labeling_schema\"=\"qumo_v1\" \"qir_profiles\"=\"base_profile\" \"required_num_qubits\"=\""
comptime _ATTRS_RESULTS = "\" \"required_num_results\"=\""
comptime _ATTRS_END = "\" }\n"
comptime _ATTRS_MZ = "attributes #1 = { \"irreversible\" }\n"
comptime _FLAGS = "\n!llvm.module.flags = !{!0, !1, !2, !3}\n!0 = !{i32 1, !\"qir_major_version\", i32 1}\n!1 = !{i32 7, !\"qir_minor_version\", i32 0}\n!2 = !{i32 1, !\"dynamic_qubit_management\", i1 false}\n!3 = !{i32 1, !\"dynamic_result_management\", i1 false}\n"
comptime _CALL = "  call void @"  # then the callee's name and _OPEN
comptime _OPEN = "("
comptime _CLOSE = ")"
comptime _END = ")\n"
comptime _SEP = ", "
comptime _NL = "\n"
comptime _DOUBLE = "double "
comptime _I64 = "i64 "
comptime _QUBIT_NULL = "%Qubit* null"
comptime _QUBIT_ID = "%Qubit* inttoptr (i64 "
comptime _QUBIT_END = " to %Qubit*)"
comptime _RESULT_WRITEONLY = "%Result* writeonly "
comptime _RESULT = "%Result* "
comptime _NULL = "null"
comptime _RESULT_ID = "inttoptr (i64 "
comptime _RESULT_END = " to %Result*)"
comptime _LABEL_REF = "i8* getelementptr inbounds (["
comptime _LABEL_REF_ARRAY = " x i8], ["
comptime _LABEL_REF_AT = " x i8]* @"
comptime _LABEL_REF_END = ", i64 0, i64 0)"
comptime _LABEL_DEF = "@"
comptime _LABEL_DEF_TYPE = " = internal constant ["
comptime _LABEL_DEF_TEXT = " x i8] c\"c"
comptime _LABEL_DEF_END = "\\00\"\n"
comptime _NOISE = "  ; noise channel not exported: "
comptime _NOISE_COMMA = ","
comptime _NOISE_QUBIT = " q["  # the first operand
comptime _NOISE_NEXT_QUBIT = ",q["
comptime _NOISE_QUBIT_END = "]"
comptime _PHASE = "  ; global phase "
comptime _PHASE_END = " (not expressible in QIR)\n"


def _put_qubit(mut s: String, q: Int):
    if q == 0:
        s += _QUBIT_NULL
    else:
        s += _QUBIT_ID
        s.write(q)
        s += _QUBIT_END


def _qubit_max(digits: Int) -> Int:
    """Longest `_put_qubit` text for an id of at most `digits` digits."""
    return max(_QUBIT_NULL.byte_length(), _QUBIT_ID.byte_length() + digits + _QUBIT_END.byte_length())


def _put_result(mut s: String, r: Int, writeonly: Bool):
    if writeonly:
        s += _RESULT_WRITEONLY
    else:
        s += _RESULT
    if r == 0:
        s += _NULL
    else:
        s += _RESULT_ID
        s.write(r)
        s += _RESULT_END


def _result_max(digits: Int, writeonly: Bool) -> Int:
    """Longest `_put_result` text for an id of at most `digits` digits."""
    var n = max(_NULL.byte_length(), _RESULT_ID.byte_length() + digits + _RESULT_END.byte_length())
    if writeonly:
        return _RESULT_WRITEONLY.byte_length() + n
    return _RESULT.byte_length() + n


def _put_label(mut s: String, index: Int, size: Int):
    """The `i8*` argument that points at label `@index`, an array of `size` bytes."""
    s += _LABEL_REF
    s.write(size)
    s += _LABEL_REF_ARRAY
    s.write(size)
    s += _LABEL_REF_AT
    s.write(index)
    s += _LABEL_REF_END


def _label_max(index_digits: Int, size_digits: Int) -> Int:
    return (_LABEL_REF.byte_length() + 2 * size_digits + _LABEL_REF_ARRAY.byte_length()
            + _LABEL_REF_AT.byte_length() + index_digits + _LABEL_REF_END.byte_length())


def _put_label_def(mut s: String, index: Int, clbit: Int):
    """The definition of label `@index`: "c" and the clbit's number (none for -1), then NUL."""
    s += _LABEL_DEF
    s.write(index)
    s += _LABEL_DEF_TYPE
    s.write(_label_size(clbit))
    s += _LABEL_DEF_TEXT
    if clbit >= 0:
        s.write(clbit)
    s += _LABEL_DEF_END


def _label_size(clbit: Int) -> Int:
    """Bytes of the label of `clbit`: "c", its digits (none for -1) and NUL."""
    return 2 if clbit < 0 else _digits(clbit) + 2


def _label_def_max(index_digits: Int, clbit_digits: Int) -> Int:
    return (_LABEL_DEF.byte_length() + index_digits + _LABEL_DEF_TYPE.byte_length()
            + _digits(clbit_digits + 2) + _LABEL_DEF_TEXT.byte_length() + clbit_digits
            + _LABEL_DEF_END.byte_length())


def _call_head(e: _Qis) -> String:
    return _CALL + e.name + _OPEN


def _put_gate(mut s: String, head: String, e: _Qis, g: Instruction) raises:
    """One call of the gate row `e` (its call head is `head`)."""
    s += head
    if e.angle:
        s += _DOUBLE
        s += qir_double(g.p0.value())
        s += _SEP
    for j in range(e.qubits):
        if j > 0:
            s += _SEP
        _put_qubit(s, g.qubit(j))
    s += _END


def _gate_line_max(head: String, e: _Qis, id_digits: Int) -> Int:
    """Longest `_put_gate` line of the gate row `e` with ids of at most `id_digits` digits."""
    var n = head.byte_length() + _END.byte_length()
    if e.angle:
        n += _DOUBLE.byte_length() + _LITERAL_MAX + _SEP.byte_length()
    n += e.qubits * _qubit_max(id_digits) + (e.qubits - 1) * _SEP.byte_length()
    return n


def _put_mz(mut s: String, head: String, q: Int, r: Int):
    s += head
    _put_qubit(s, q)
    s += _SEP
    _put_result(s, r, True)
    s += _END


def _mz_line_max(head: String, id_digits: Int, result_digits: Int) -> Int:
    return (head.byte_length() + _qubit_max(id_digits) + _SEP.byte_length()
            + _result_max(result_digits, True) + _END.byte_length())


def _put_record(mut s: String, head: String, r: Int, clbit: Int):
    """The output record of `clbit`, whose last measurement is result `r`; label `@clbit+1`."""
    s += head
    _put_result(s, r, False)
    s += _SEP
    _put_label(s, clbit + 1, _label_size(clbit))
    s += _END


def _record_lines_max(head: String, result_digits: Int, clbit_digits: Int) -> Int:
    """Longest record line plus the definition of its label (label index <= num_clbits)."""
    var index_digits = clbit_digits + 1
    return (head.byte_length() + _result_max(result_digits, False) + _SEP.byte_length()
            + _label_max(index_digits, _digits(clbit_digits + 2)) + _END.byte_length()
            + _label_def_max(index_digits, clbit_digits))


def _put_noise_comment(mut s: String, g: Instruction) raises:
    var k = g.kind
    s += _NOISE
    s += op_name(k)
    var np = op_num_params(k)
    if np > 0:
        s += _OPEN
        for j in range(np):
            if j > 0:
                s += _NOISE_COMMA
            s += _comment_real(g.param(j).value())
        s += _CLOSE
    for j in range(op_arity(k)):
        if j == 0:
            s += _NOISE_QUBIT
        else:
            s += _NOISE_NEXT_QUBIT
        s.write(g.qubit(j))
        s += _NOISE_QUBIT_END
    s += _NL


def _noise_line_max(k: Int, id_digits: Int) -> Int:
    """Longest `_put_noise_comment` line of noise opcode `k` with ids of at most `id_digits`
    digits: each number at most `_LITERAL_MAX` characters (`nan`, `inf` and `-inf` are
    shorter); correlated_error has arity 0 and writes no qubit."""
    var np = op_num_params(k)
    var n = _NOISE.byte_length() + op_name(k).byte_length() + _NL.byte_length()
    if np > 0:
        n += _OPEN.byte_length() + np * _LITERAL_MAX + (np - 1) * _NOISE_COMMA.byte_length() + _CLOSE.byte_length()
    var opener = max(_NOISE_QUBIT.byte_length(), _NOISE_NEXT_QUBIT.byte_length())
    return n + op_arity(k) * (opener + id_digits + _NOISE_QUBIT_END.byte_length())


def _phase_line_max() -> Int:
    return _PHASE.byte_length() + _LITERAL_MAX + _PHASE_END.byte_length()


def _declaration_max(t: List[_Qis]) -> Int:
    """All declarations of the table (a module declares at most these)."""
    var n = 0
    for i in range(len(t)):
        n += (_DECLARE.byte_length() + t[i].name.byte_length() + _OPEN.byte_length()
              + t[i].params.byte_length() + _CLOSE.byte_length() + t[i].attrs.byte_length()
              + _NL.byte_length())
    return n


def _where(i: Int, g: Instruction) -> String:
    return "instruction #" + String(i) + " '" + op_name(g.kind) + "'"


def _past_limit(what: String, noise_lines: Int) -> Error:
    """QM-E592 for the line limit; the hint names the noise comments only when there are any."""
    var hint = String(_HINT_SIZE)
    if noise_lines > 0:
        hint = " Hint: split the circuit, remove its noise channels (" + String(noise_lines) + " of the lines are noise comments, which QIR export writes only as comments; the '#pragma qumo' noise lines in OpenQASM, Circuit.without_noise() in Mojo), or export OpenQASM 3 (to_qasm, CLI --to qasm3)."
    return Error("QM-E592: QIR export: " + what + " takes the module past " + String(QIR_MAX_LINES) + " (2^20) lines of calls and comments, output records included." + hint)


struct QirExport(Movable):
    """What `export_qir` returns: the module and the two counts its entry point declares."""

    var text: String  # the module, LLVM text
    var num_qubits: Int  # "required_num_qubits"
    var num_results: Int  # "required_num_results"

    def __init__(out self, var text: String, num_qubits: Int, num_results: Int):
        self.text = text^
        self.num_qubits = num_qubits
        self.num_results = num_results

    def take_text(deinit self) -> String:
        """The module, moved out (no copy)."""
        return self.text^


def to_qir(c: Circuit) raises -> String:
    """QIR 1.0 Base Profile module of `c`, as LLVM text (see the module docstring)."""
    return export_qir(c).take_text()


def export_qir(c: Circuit) raises -> QirExport:
    """`to_qir(c)` with the counts of its attributes `required_num_qubits` and
    `required_num_results` (for callers that report them, such as the MCP tool)."""
    c.validate()
    if c.num_params() > 0:
        raise _unbound("circuit has " + c.param_names_str())
    var nq = c.num_qubits
    var nc = c.num_clbits
    if nq < 0 or nq > QIR_MAX_QUBITS:
        raise Error("QM-E592: QIR export: the circuit has " + String(nq) + " qubits; a module takes 0 to " + String(QIR_MAX_QUBITS) + " (2^20)." + _HINT_SIZE)
    if nc < 0 or nc > QIR_MAX_LINES - 2:  # no addition: nc may be near Int.max
        raise Error("QM-E592: QIR export: the circuit has " + String(nc) + " clbits; with one output record each, plus the array record and the initialize call, a module has at most " + String(QIR_MAX_LINES) + " (2^20) lines of calls and comments." + _HINT_SIZE)
    if isnan(c.global_phase) or isinf(c.global_phase):
        raise Error("QM-E591: QIR export: the global phase " + String(c.global_phase) + " is not finite. Hint: use a finite global phase.")

    var qis = _qis_table()
    var heads = List[String]()
    var qis_of = List[Int](length=Op.CCZ + 1, fill=-1)  # gate opcode -> row
    for i in range(len(qis)):
        heads.append(_call_head(qis[i]))
        if qis[i].opcode >= 0:
            qis_of[qis[i].opcode] = i
    var i_init = _qis_index(qis, "__quantum__rt__initialize")
    var i_mz = _qis_index(qis, "__quantum__qis__mz__body")
    var i_array = _qis_index(qis, "__quantum__rt__array_record_output")
    var i_result = _qis_index(qis, "__quantum__rt__result_record_output")
    # An upper bound of the text's size, so that it is allocated once: the parts written once,
    # then (pass 1) the longest form of each line. Digits of the largest qubit id, result id
    # (fewer results than lines) and clbit.
    var dq = _digits(nq - 1 if nq > 1 else 0)
    var dr = _digits(QIR_MAX_LINES - 1)
    var dc = _digits(nc - 1 if nc > 1 else 0)
    var line_max = List[Int](length=len(qis), fill=0)
    for i in range(len(qis)):
        if qis[i].opcode >= 0:
            line_max[i] = _gate_line_max(heads[i], qis[i], dq)
    var mz_max = _mz_line_max(heads[i_mz], dq, dr)
    var record_max = _record_lines_max(heads[i_result], dr, dc)
    var once = (_TYPES.byte_length() + _label_def_max(1, 0) + _DEFINE.byte_length()
                + heads[i_init].byte_length() + _INIT_ARGS.byte_length() + _TO_BODY.byte_length()
                + _TO_MEASUREMENTS.byte_length() + _TO_OUTPUT.byte_length()
                + heads[i_array].byte_length() + _I64.byte_length() + _digits(nc) + _SEP.byte_length()
                + _label_max(1, 1) + _END.byte_length() + _RET.byte_length() + _declaration_max(qis)
                + _ATTRS.byte_length() + _digits(nq) + _ATTRS_RESULTS.byte_length() + dr
                + _ATTRS_END.byte_length() + _ATTRS_MZ.byte_length() + _FLAGS.byte_length())

    # Pass 1: Base Profile rules, the lines (each gate lowered, as pass 2 does), the phase,
    # the result of each measurement, the last writer of each clbit.
    var gs_ks = List[Int](capacity=len(qis))
    for i in range(len(qis)):
        if qis[i].opcode >= 0:
            gs_ks.append(qis[i].opcode)
    var gs = GateSet(gs_ks)
    var buf = List[Instruction]()
    var stack = List[Instruction]()
    var seq = List[Instruction]()
    var lines = 2 + nc  # initialize, array record, one record per clbit
    var size = once + record_max * nc
    var noise_lines = 0
    var phase = c.global_phase
    var state = List[UInt8](length=nq, fill=0)  # 0 unused, 1 used, 2 measured
    var last = List[Int](length=nc, fill=-1)  # clbit -> last result written into it
    var meas = List[Int]()  # result -> qubit
    for i in range(len(c.ops)):
        ref g = c.ops[i]
        var k = g.kind
        if g.cond >= 0 or g.cond_reg >= 0:
            var on = String("a register condition") if g.cond_reg >= 0 else "clbit " + String(g.cond)
            raise Error("QM-E590: QIR Base Profile: " + _where(i, g) + " is classically conditioned (on " + on + "); the Base Profile has no branches." + _HINT_PROFILE)
        # Circuit.validate() has checked that every operand is a qubit of the circuit.
        if k >= 0 and k <= Op.CCZ:
            var a = op_arity(k)
            for j in range(a):
                var q = g.qubit(j)
                if state[q] == 2:
                    raise Error("QM-E590: QIR Base Profile: " + _where(i, g) + " acts on qubit " + String(q) + " after its measurement." + _HINT_PROFILE)
            for j in range(op_num_params(k)):
                var p = g.param(j)
                if p.is_symbolic():  # a parameter of another circuit: c.num_params() is 0
                    raise _unbound(_where(i, g) + " has a symbolic angle")
                var v = p.value()
                if isnan(v) or isinf(v):
                    raise Error("QM-E591: QIR export: " + _where(i, g) + " on qubit " + String(g.q0) + " has angle " + String(v) + ", which has no LLVM double literal. Hint: use a finite angle.")
            for j in range(a):
                state[g.qubit(j)] = 1
            var idx = qis_of[k]
            if idx >= 0:
                lines += 1
                size += line_max[idx]
            else:
                buf.clear()
                phase += _lower(g, gs, buf, stack, seq)
                lines += len(buf)
                for j in range(len(buf)):
                    size += line_max[qis_of[buf[j].kind]]
        elif k == Op.MEASURE:
            var q = g.q0
            if state[q] == 2:
                raise Error("QM-E590: QIR Base Profile: " + _where(i, g) + " measures qubit " + String(q) + " a second time." + _HINT_PROFILE)
            if g.clbit < 0 or g.clbit >= nc:
                raise Error("QM-E591: QIR export: " + _where(i, g) + " of qubit " + String(q) + " writes clbit " + String(g.clbit) + ", outside the register of " + String(nc) + " clbits. Hint: measure into a declared clbit.")
            state[q] = 2
            last[g.clbit] = len(meas)
            meas.append(q)
            lines += 1
            size += mz_max
        elif k == Op.RESET:
            if state[g.q0] != 0:
                raise Error("QM-E590: QIR Base Profile: " + _where(i, g) + " resets qubit " + String(g.q0) + " after its first use." + _HINT_PROFILE)
        elif op_is_noise(k):
            for j in range(op_num_params(k)):
                if g.param(j).is_symbolic():
                    raise _unbound(_where(i, g) + " has a symbolic parameter")
            lines += 1
            noise_lines += 1
            size += _noise_line_max(k, dq)
        elif not op_is_annotation(k):
            raise Error("QM-E591: QIR export: " + _where(i, g) + " (opcode " + String(k) + ") has no QIR form. Hint: build the circuit from QUMO's gates ('qumo describe gates'), or export OpenQASM 3 (to_qasm, CLI --to qasm3).")
        if lines > QIR_MAX_LINES:
            raise _past_limit(_where(i, g), noise_lines)
    for b in range(nc):
        if last[b] < 0:
            raise Error("QM-E591: QIR export: clbit " + String(b) + " is never written by a measurement, but every clbit of the register is recorded in the output. Hint: measure into every clbit, or declare only the clbits you measure.")
    if phase != 0.0:
        lines += 1
        size += _phase_line_max()
        if lines > QIR_MAX_LINES:
            raise _past_limit("the global phase comment", noise_lines)
    var num_results = len(meas)

    # Pass 2: the text. `written` counts the lines pass 1 counted.
    var s = String(capacity_bytes=size)
    var written = 0
    s += _TYPES
    _put_label_def(s, 0, -1)  # the array's label, "c"
    for b in range(nc):
        _put_label_def(s, b + 1, b)
    s += _DEFINE
    s += heads[i_init]
    s += _INIT_ARGS
    s += _TO_BODY
    written += 1
    var used = List[Bool](length=len(qis), fill=False)
    used[i_init] = True
    for i in range(len(c.ops)):
        ref g = c.ops[i]
        var k = g.kind
        if k >= 0 and k <= Op.CCZ:
            var idx = qis_of[k]
            if idx >= 0:
                _put_gate(s, heads[idx], qis[idx], g)
                used[idx] = True
                written += 1
                continue
            buf.clear()
            _ = _lower(g, gs, buf, stack, seq)  # its phase is in `phase` already
            for j in range(len(buf)):
                var hidx = qis_of[buf[j].kind]
                _put_gate(s, heads[hidx], qis[hidx], buf[j])
                used[hidx] = True
            written += len(buf)
        elif op_is_noise(k):
            _put_noise_comment(s, g)
            written += 1
    if phase != 0.0:
        s += _PHASE
        s += _comment_real(phase)
        s += _PHASE_END
        written += 1
    s += _TO_MEASUREMENTS
    for r in range(num_results):
        _put_mz(s, heads[i_mz], meas[r], r)
    if num_results > 0:
        used[i_mz] = True
    written += num_results
    s += _TO_OUTPUT
    s += heads[i_array]
    s += _I64
    s.write(nc)
    s += _SEP
    _put_label(s, 0, _label_size(-1))
    s += _END
    used[i_array] = True
    written += 1
    for b in range(nc):
        _put_record(s, heads[i_result], last[b], b)
    if nc > 0:
        used[i_result] = True
    written += nc
    if written != lines:
        raise Error("QM-E593: QIR export: internal error, " + String(written) + " lines written but " + String(lines) + " counted." + _HINT_BUG)
    s += _RET
    for i in range(len(qis)):
        if used[i]:
            s += _DECLARE
            s += qis[i].name
            s += _OPEN
            s += qis[i].params
            s += _CLOSE
            s += qis[i].attrs
            s += _NL
    s += _ATTRS
    s.write(nq)
    s += _ATTRS_RESULTS
    s.write(num_results)
    s += _ATTRS_END
    if num_results > 0:
        s += _ATTRS_MZ
    s += _FLAGS
    if s.byte_length() > size:  # `size` bounds every line: the text was never reallocated
        raise Error("QM-E593: QIR export: internal error, the text has " + String(s.byte_length()) + " bytes but " + String(size) + " were reserved." + _HINT_BUG)
    return QirExport(s^, nq, num_results)
