"""OpenQASM parser: tokens -> Circuit or Program, and the public parsing API.

Part of the OpenQASM front end, split from qumo/ir/qasm.mojo (which re-exports every name).
The design notes are in qumo/ir/qasm.mojo.
"""

from std.collections import Dict
from std.math import pi, sin, cos, tan, sqrt, exp, log, asin, acos, atan, floor, ceil, isnan, isinf
from qumo.core.error_text import byte_slice, error_code_prefix, escape_text, snippet_start, find_hint, position_start
from qumo.ir.gates import Op, op_arity, op_num_params, op_period
from qumo.ir.circuit import UNUSED_WIRES, Circuit, Instruction
from qumo.ir.mc import controlled_by
from qumo.ir.gate_equiv import MAX_EQUIV_QUBITS, equal_up_to_phase
from qumo.ir.kraus import KrausChannel
from qumo.ir.param import Param
from qumo.ir.classical import (
    CExpr, CNodeOp, CFunc, CTypeKind, CType, type_name, bit_type, bool_type, int_type, uint_type, float_type, angle_type,
    ce_binary, ce_bnot, ce_cast, ce_explicit_cast, ce_function, ce_lnot, ce_logical, ce_neg, angle_radians,
    float_mod, never_negative, truncates)
from qumo.ir.program import CReg, ForRangeField, MAX_NESTING, Program, StmtKind, TapeBuilder, check_program, slot_prefix
from qumo.ir.qasm_lexer import (
    SpecialGate, Punct, TokenKind, Token, _quote_list, _span_eq, _special_arity, _special_nparams, builtin_gate_table,
    decimal_to_bits, format_qasm_error, suggest_names, tokenize_qasm)


# ===========================================================================
# Parser
# ===========================================================================
@fieldwise_init
struct Register(Copyable):
    var name: String
    var offset: Int
    var size: Int
    var is_qubit: Bool


struct GateDef(Copyable):
    var name: String
    var pnames: List[String]
    var qnames: List[String]
    var body_start: Int  # token index of first body token
    var body_end: Int  # token index of the closing '}'

    def __init__(out self, name: String, var pnames: List[String], var qnames: List[String], body_start: Int, body_end: Int):
        self.name = name
        self.pnames = pnames^
        self.qnames = qnames^
        self.body_start = body_start
        self.body_end = body_end


struct Scope(Copyable):
    var names: List[String]  # numeric bindings: gate params, loop variables
    var values: List[Param]
    var qnames: List[String]  # qubit bindings: gate arguments
    var qubits: List[Int]
    var closed: Bool  # gate scope: outer locals invisible
    var exprs: List[CExpr]  # typed values of `names`, for loop variables; else empty

    def __init__(out self, closed: Bool):
        self.names = List[String]()
        self.values = List[Param]()
        self.qnames = List[String]()
        self.qubits = List[Int]()
        self.closed = closed
        self.exprs = List[CExpr]()


comptime _MAX_GATE_DEPTH = 64
comptime _MAX_UNROLL = 1000000
# What a source may expand to beyond its own length in bytes: wires declared,
# statements run (gate bodies and unrolled loops run again), broadcast and slice
# targets, controls, pow repeats and the classical expression nodes a program keeps.
# An op is 136 bytes, so a short source stays near 1 GB of ops, under 2 GB while the
# list grows: below 2^23, where it would double once more. A long source pays with
# its own length (QM-E506).
comptime MAX_SOURCE_ITEMS = 8000000


struct NameKind:
    """What a name of a program scope stands for."""

    comptime VAR = 0  # index: variable id
    comptime CONST = 1  # index: into const_vals, a folded declaration or a loop value
    comptime REG = 2  # index: into regs, a bit register declared in a block


@fieldwise_init
struct _Name(Copyable):
    var name: String
    var kind: Int
    var index: Int


@fieldwise_init
struct _LoopName(Copyable):
    """A loop variable counts as declared first in the body of its loop."""

    var name: String
    var depth: Int  # block depth of the body


struct QasmParser(Movable):
    var src: String
    var toks: List[Token]
    var pos: Int
    var version: Int
    var circs: List[Circuit]  # [0] = result; top = current emission target
    var regs: List[Register]
    var reg_index: Dict[String, Int]
    var gate_table: Dict[String, Int]
    var gates: List[GateDef]
    var user_gates: Dict[String, Int]
    var consts: Dict[String, Param]
    var inputs: Dict[String, Int]
    var int_vars: Dict[String, List[Int]]  # `int x;` + `x = c;`: the bits x mirrors (for switch)
    var int_var_at: Dict[String, Int]  # len(ops) at `x = c;`: x is stale once those bits are rewritten
    var scopes: List[Scope]
    var cond_bit: Int
    var cond_val: Int
    var cond_reg: Int  # offset into circs[0].cond_table for register conditions (-1 none)
    var cond_reg_bits: List[Int]
    var cond_reg_vals: List[Int]
    var pragma_if: Bool  # parsing `#pragma qumo if (...) <pragma body>`
    var call_names: List[String]
    var call_lines: List[Int]
    var warnings: List[String]
    var depth: Int
    var unrolled: Int
    var stmt_count: Int
    var spent: Int  # items charged against `room` (MAX_SOURCE_ITEMS)
    var room: Int
    var wide: Token  # the declaration or `$n` that last added wires
    # program mode (parse_qasm_program): statements go to a tape, the ops of
    # circs[0] are its arena, and classical variables exist at run time
    var program_mode: Bool
    var shadow_nested: Bool  # parsing a native-comparison snippet: native-named definitions are used as written, unchecked
    var prog: Program
    var tb: TapeBuilder
    var reassigned: Dict[String, Bool]  # names assigned after their declaration
    var const_exprs: Dict[String, CExpr]  # typed values of global declarations (both parsers)
    var input_types: Dict[String, CType]  # `input` of a type other than float
    var names: List[_Name]  # visible names of program scopes, innermost last
    var scope_marks: List[Int]  # len(names) at each open block
    var const_vals: List[CExpr]  # values of NameKind.CONST names
    var scoped_regs: Dict[Int, Int]  # token of a block's `bit` declaration -> its register
    var temp_count: Int
    var block_depth: Int  # open `{`, in both parsers
    var open_statements: Int  # statements inside a statement, with no braces between them
    var nest: Int  # open parentheses, calls, casts and unary or power operators
    var loop_names: List[_LoopName]
    var openqasm3: Bool  # the source says OPENQASM 3
    var truncations: List[Token]  # integer divisions of constants that lost a remainder
    var warned: Dict[Int, Bool]  # start of each token warned about: unrolled bodies repeat
    var cexpr_open: Bool  # inside parse_cexpr
    var shadow: Bool  # parse_cexpr is reading a literal-only argument to compare meanings
    var saw_division: Bool
    var _ps: List[Param]
    var _flat: List[Int]
    var _lens: List[Int]
    var _qs: List[Int]
    var _last_reg_name: String
    var _last_reg_idx: Int

    def __init__(out self, src: String, name: String) raises:
        self.src = src
        var toks = tokenize_qasm(src)
        self.pos = 0
        self.version = 3
        self.circs = List[Circuit]()
        self.circs.append(Circuit(0, 0, name))
        # A statement is at most one instruction unless it is a broadcast, a loop or a gate call that
        # expands: reserving one slot per ';' keeps the instruction list of a long flat file from
        # growing by doubling (which holds two copies of it at each step).
        var semis = 0
        for t in toks:
            if t.kind == TokenKind.PUNCT and t.sub == Punct.SEMI:
                semis += 1
        self.toks = toks^
        self.circs[0].ops.reserve(semis)
        self.regs = List[Register]()
        self.reg_index = Dict[String, Int]()
        self.gate_table = builtin_gate_table()
        self.gates = List[GateDef]()
        self.user_gates = Dict[String, Int]()
        self.consts = Dict[String, Param]()
        self.inputs = Dict[String, Int]()
        self.int_vars = Dict[String, List[Int]]()
        self.int_var_at = Dict[String, Int]()
        self.scopes = List[Scope]()
        self.cond_bit = -1
        self.cond_val = 1
        self.cond_reg = -1
        self.cond_reg_bits = List[Int]()
        self.cond_reg_vals = List[Int]()
        self.pragma_if = False
        self.call_names = List[String]()
        self.call_lines = List[Int]()
        self.warnings = List[String]()
        self.depth = 0
        self.unrolled = 0
        self.stmt_count = 0
        self.spent = 0
        self.room = MAX_SOURCE_ITEMS + src.byte_length()
        self.wide = self.toks[0]
        self.program_mode = False
        self.shadow_nested = False
        self.prog = Program(Circuit(0, 0, name))
        self.tb = TapeBuilder()
        self.reassigned = Dict[String, Bool]()
        self.const_exprs = Dict[String, CExpr]()
        self.input_types = Dict[String, CType]()
        self.names = List[_Name]()
        self.scope_marks = List[Int]()
        self.const_vals = List[CExpr]()
        self.scoped_regs = Dict[Int, Int]()
        self.temp_count = 0
        self.block_depth = 0
        self.open_statements = 0
        self.nest = 0
        self.loop_names = List[_LoopName]()
        self.openqasm3 = False
        self.truncations = List[Token]()
        self.warned = Dict[Int, Bool]()
        self.cexpr_open = False
        self.shadow = False
        self.saw_division = False
        self._ps = List[Param](capacity=4)
        self._flat = List[Int](capacity=4)
        self._lens = List[Int](capacity=4)
        self._qs = List[Int](capacity=4)
        self._last_reg_name = String()
        self._last_reg_idx = -1

    # ------------------------------------------------------------ tokens
    def peek(self, k: Int = 0) -> Token:
        var i = min(self.pos + k, len(self.toks) - 1)
        return self.toks[i]

    def next(mut self) -> Token:
        var t = self.toks[self.pos]
        if self.pos < len(self.toks) - 1:
            self.pos += 1
        return t

    def text(self, t: Token) -> String:
        return String(unsafe_from_utf8=self.src.as_bytes()[t.start:t.end])

    def is_word(self, t: Token, w: StringSpan) -> Bool:
        return t.kind == TokenKind.IDENT and _span_eq(self.src.as_bytes(), t.start, t.end, w)

    def is_punct(self, t: Token, sub: Int) -> Bool:
        return t.kind == TokenKind.PUNCT and t.sub == sub

    def describe(self, t: Token) -> String:
        if t.kind == TokenKind.EOF:
            return "end of input"
        if t.kind == TokenKind.PUNCT and t.start == t.end:
            return "end of pragma line"
        return "'" + self.text(t) + "'"

    # ------------------------------------------------------------ errors
    def err(self, code: String, msg: String, t: Token, hint: String = "") -> Error:
        var h = hint
        if h.byte_length() == 0:
            h = "check the syntax near this token (see 'qumo describe capabilities' for the supported OpenQASM subset)"
        var m = msg
        var nc = len(self.call_names)
        if nc > 0:
            m += " [inside gate '" + self.call_names[nc - 1] + "' called on line " + String(self.call_lines[nc - 1]) + "]"
        return Error(format_qasm_error(self.src, code, m, t.start, t.end - t.start, t.line, h))

    def warn(mut self, code: String, msg: String, t: Token, hint: String = ""):
        # every OpenQASM text ends with a hint of QUMO's, so text quoted in the message cannot pass for one
        var h = hint if hint.byte_length() > 0 else "run 'qumo describe error " + code + "' for what it means"
        self.warnings.append(format_qasm_error(self.src, code, msg, t.start, t.end - t.start, t.line, h))

    def over_budget(self, t: Token) -> Error:
        return self.err("QM-E506", "the source expands past " + String(self.room) + " wires, statements and repeats", t, "QUMO expands gate calls, unrolled loops, broadcasts and pow at parse time, up to " + String(MAX_SOURCE_ITEMS) + " items plus the length of the source; write the operations out, or build the circuit through the API")

    def charge(mut self, n: Int, t: Token) raises:
        """Count `n` items against the budget, before allocating what they pay for."""
        if n > self.room - self.spent:
            raise self.over_budget(t)
        self.spent += n

    def check_wires(self, c: Circuit) raises:
        """A size has to come with the operations that use it, as in circuit_from_json."""
        var room = UNUSED_WIRES + 3 * len(c.ops)
        if c.num_qubits > room or c.num_clbits > room:
            raise self.err("QM-E507", String(c.num_qubits) + " qubits and " + String(c.num_clbits) + " bits for " + String(len(c.ops)) + " operations", self.wide, "a source may declare " + String(UNUSED_WIRES) + " wires beyond 3 per operation; shrink the registers")

    def relocate(self, e: String, t: Token) -> Error:
        """Attach a source location to an error raised by core IR code. A text the parser already
        formatted (a trailing snippet, or a position ending its message) is returned unchanged;
        the fields are found as `diagnostic_from_error` finds them (qumo/core/error_text.mojo),
        so text quoted in the message cannot pass for them."""
        var code = error_code_prefix(e)
        if code.byte_length() == 0:
            return self.err("QM-E500", escape_text(e), t)
        var body = byte_slice(e, 9 if e.byte_length() > 8 and Int(e.as_bytes()[8]) == 0x20 else 8, e.byte_length())
        if snippet_start(body) >= 0:
            return Error(e)
        var hint = String()
        var h = find_hint(body)
        if h >= 0:
            hint = byte_slice(body, h + 7, body.byte_length())
            var head = byte_slice(body, 0, h)
            body = head^
        if position_start(body)[0] >= 0:
            return Error(e)
        var bb = body.as_bytes()
        var bl = len(bb)
        while bl > 0 and (Int(bb[bl - 1]) == 0x2E or Int(bb[bl - 1]) == 0x20):
            bl -= 1
        return self.err(code, byte_slice(body, 0, bl), t, hint)

    def expect_punct(mut self, sub: Int, what: String, hint: String = "") raises -> Token:
        var t = self.peek()
        if not self.is_punct(t, sub):
            var h = hint
            var at = t
            if sub == Punct.SEMI:
                if h.byte_length() == 0:
                    h = "every statement ends with ';'"
                # rustc-style: point just after the previous token
                if self.pos > 0:
                    var prev = self.toks[self.pos - 1]
                    at = Token(TokenKind.PUNCT, 0, prev.end, prev.end, prev.line, 0.0)
            elif h.byte_length() == 0:
                if sub == Punct.RPAREN:
                    h = "a ')' is missing, or an operator (+ - * /) or ',' is missing between terms"
                elif sub == Punct.RBRACK:
                    h = "a ']' is missing; indices look like q[0], q[0:2] or q[{0, 2}]"
                elif sub == Punct.RBRACE:
                    h = "a '}' is missing"
                else:
                    h = "check the syntax near this token (see 'qumo describe capabilities' for the supported OpenQASM subset)"
            raise self.err("QM-E500", "expected " + what + ", found " + self.describe(t), at, h)
        return self.next()

    def expect_ident(mut self, what: String) raises -> Token:
        var t = self.peek()
        if t.kind != TokenKind.IDENT:
            raise self.err("QM-E500", "expected " + what + ", found " + self.describe(t), t, "an identifier (letters, digits, '_') is required here")
        return self.next()

    # ------------------------------------------------------------ emission
    def top(self) -> Int:
        return len(self.circs) - 1

    def emit(mut self, var inst: Instruction):
        if self.cond_bit >= 0 and len(self.circs) == 1:
            inst.cond = self.cond_bit
            inst.cond_val = self.cond_val
            inst.cond_reg = self.cond_reg
        self.circs[len(self.circs) - 1].ops.append(inst)

    def condition_last(mut self):
        """Attach the active `if` / `switch` condition to the op just appended
        by a Circuit builder (the channels kept in side tables bypass `emit`)."""
        if self.cond_bit >= 0 and len(self.circs) == 1:
            ref g = self.circs[0].ops[len(self.circs[0].ops) - 1]
            g.cond = self.cond_bit
            g.cond_val = self.cond_val
            g.cond_reg = self.cond_reg

    def add_phase(mut self, v: Float64):
        if self.cond_bit >= 0 and len(self.circs) == 1:
            return  # a classically-conditioned global phase is unobservable
        self.circs[len(self.circs) - 1].global_phase += v

    def push_target(mut self):
        var t = self.top()
        var c = Circuit(self.circs[t].num_qubits, self.circs[t].num_clbits, "sub")
        c.param_names = self.circs[t].param_names.copy()
        self.circs.append(c^)

    def pop_target(mut self) -> Circuit:
        return self.circs.pop()

    def compose_sub(mut self, sub: Circuit):
        var t = self.top()
        var start = len(self.circs[t].ops)
        self.circs[t].compose(sub)
        if self.cond_bit >= 0 and t == 0:
            for i in range(start, len(self.circs[t].ops)):
                self.circs[t].ops[i].cond = self.cond_bit
                self.circs[t].ops[i].cond_val = self.cond_val
                self.circs[t].ops[i].cond_reg = self.cond_reg
            self.circs[t].global_phase -= sub.global_phase

    # ------------------------------------------------------------ names
    def known_value_names(self) -> List[String]:
        var out = List[String]()
        for e in self.names:
            out.append(e.name)
        for s in self.scopes:
            for nm in s.names:
                out.append(nm)
        for k in self.consts.keys():
            out.append(k)
        for k in self.inputs.keys():
            out.append(k)
        out.append("pi")
        out.append("tau")
        out.append("euler")
        return out^

    def known_gate_names(self) -> List[String]:
        var out = List[String]()
        for k in self.gate_table.keys():
            out.append(k)
        for k in self.user_gates.keys():
            out.append(k)
        return out^

    def check_not_constant(self, t: Token) raises:
        """A declared name may not be a built-in constant: lookup_value resolves those
        first, so the declaration would be accepted and then never read."""
        var nm = self.text(t)
        if nm == "pi" or nm == "tau" or nm == "euler" or nm == "π" or nm == "τ" or nm == "ℇ":
            raise self.err("QM-E522", "'" + nm + "' is a built-in constant and cannot be declared", t, "pick another name: inside an expression '" + nm + "' always means the constant")

    def check_new_name(self, t: Token) raises:
        var nm = self.text(t)
        self.check_not_constant(t)
        for l in self.loop_names:
            if l.name == nm and l.depth == self.block_depth:
                raise self.err("QM-E522", "'" + nm + "' is the loop variable, declared first in this body", t, "pick another name, or declare it in an inner block")
        if self.program_mode:
            var inner = len(self.scope_marks) > 0
            var lo = self.scope_marks[len(self.scope_marks) - 1] if inner else 0
            for i in range(lo, len(self.names)):
                if self.names[i].name == nm:
                    raise self.err("QM-E522", "'" + nm + "' is already declared in this scope", t, "pick another name, or declare it in an inner block")
            if inner:
                return  # a block may shadow what lies outside it
        if nm in self.reg_index or nm in self.inputs or nm in self.consts:
            raise self.err("QM-E522", "name '" + nm + "' is already declared", t, "pick a unique name for each register, input and constant")

    # ------------------------------------------------------------ expressions
    def lookup_value(self, t: Token) raises -> Param:
        var nm = self.text(t)
        if nm == "pi" or nm == "π":
            return Param(pi)
        if nm == "tau" or nm == "τ":
            return Param(2.0 * pi)
        if nm == "euler" or nm == "ℇ":
            return Param(2.718281828459045)
        if nm == "true":
            return Param(1.0)
        if nm == "false":
            return Param(0.0)
        var s = len(self.scopes) - 1
        while s >= 0:
            for i in range(len(self.scopes[s].names)):
                if self.scopes[s].names[i] == nm:
                    return self.scopes[s].values[i]
            if self.scopes[s].closed:
                break
            s -= 1
        var k = self.find_name(nm) if self.program_mode and self.depth == 0 else -1
        if k >= 0:
            ref e = self.names[k]
            if e.kind == NameKind.CONST:
                return Param(_const_radians(self.const_vals[e.index]))
            raise self.err("QM-E584", "'" + nm + "' changes at run time, and a constant is needed here", t, "qubit indices, sizes and modifiers are fixed at parse time; use a constant, or a for loop that can unroll")
        var c = self.consts.get(nm)
        if c:
            return c.value()
        var ip = self.inputs.get(nm)
        if ip:
            return Param.symbol(ip.value())
        if nm in self.reg_index:
            if self.program_mode:
                raise self.err("QM-E584", "register '" + nm + "' changes at run time, and a constant is needed here", t, "qubit indices, sizes and modifiers are fixed at parse time")
            raise self.err("QM-E504", "reading register '" + nm + "' in an expression needs a value at run time", t, "parse with parse_qasm_program or load_any; conditions use 'if (c[0] == 1)'; angles must be numbers, constants or 'input float' parameters")
        if nm in self.int_vars:
            raise self.err("QM-E504", "reading '" + nm + "' in an expression needs a value at run time", t, "parse with parse_qasm_program or load_any")
        var sug = suggest_names(nm, self.known_value_names())
        var hint = String("declare it, e.g. 'input float " + escape_text(nm) + ";' for a symbolic parameter or 'const float " + escape_text(nm) + " = 0.5;'")
        if len(sug) > 0:
            var hint_next = "did you mean " + _quote_list(sug) + "? Otherwise " + hint
            hint = hint_next^
        raise self.err("QM-E520", "undeclared identifier '" + nm + "'", t, hint)

    def p_add(self, a: Param, b: Param, t: Token) raises -> Param:
        if not a.is_symbolic():
            return Param(a.offset + b.offset, b.index, b.coeff)
        if not b.is_symbolic():
            return Param(a.offset + b.offset, a.index, a.coeff)
        if a.index == b.index:
            return Param(a.offset + b.offset, a.index, a.coeff + b.coeff)
        raise self.err("QM-E532", "expression combines two different input parameters", t, "QUMO parameters are affine in ONE input (e.g. 2*theta + pi/2); introduce a separate gate per parameter")

    def p_mul(self, a: Param, b: Param, t: Token) raises -> Param:
        if not a.is_symbolic() and not b.is_symbolic():
            return Param(a.offset * b.offset)
        if a.is_symbolic() and b.is_symbolic():
            raise self.err("QM-E531", "product of input parameters is not affine", t, "QUMO parameters must be coeff*input + offset; bind values first or restructure the circuit")
        if a.is_symbolic():
            return Param(a.offset * b.offset, a.index, a.coeff * b.offset)
        return Param(a.offset * b.offset, b.index, b.coeff * a.offset)

    def p_div(self, a: Param, b: Param, t: Token) raises -> Param:
        if b.is_symbolic():
            raise self.err("QM-E531", "division by an input parameter is not affine", t, "only constants may appear in denominators")
        if b.offset == 0.0:
            raise self.err("QM-E533", "division by zero", t, "check the denominator")
        if not a.is_symbolic():
            return Param(a.offset / b.offset)
        return Param(a.offset / b.offset, a.index, a.coeff / b.offset)

    def need_const(self, p: Param, t: Token, what: String) raises -> Float64:
        if p.is_symbolic():
            raise self.err("QM-E530", what + " must be a constant, but depends on an input parameter", t, "bind the parameter first or use a numeric value")
        return p.offset

    def parse_expr(mut self) raises -> Param:
        var a = self.parse_term()
        while True:
            var t = self.peek()
            if self.is_punct(t, Punct.PLUS):
                _ = self.next()
                var b = self.parse_term()
                a = self.p_add(a, b, t)
            elif self.is_punct(t, Punct.MINUS):
                _ = self.next()
                var b = self.parse_term()
                a = self.p_add(a, -b, t)
            else:
                return a

    def parse_term(mut self) raises -> Param:
        var a = self.parse_unary()
        while True:
            var t = self.peek()
            if self.is_punct(t, Punct.STAR):
                _ = self.next()
                var b = self.parse_unary()
                a = self.p_mul(a, b, t)
            elif self.is_punct(t, Punct.SLASH):
                _ = self.next()
                var b = self.parse_unary()
                # `pi / 2` is the common case, and no integer division: a value with a
                # fraction has no integer type, and the deepest integer division in
                # an operand has whole operands, so note_real_division misses nothing
                if _is_whole(a) and _is_whole(b):
                    self.saw_division = True
                a = self.p_div(a, b, t)
            elif self.is_punct(t, Punct.PERCENT):
                _ = self.next()
                var b = self.parse_unary()
                var x = self.need_const(a, t, "operand of %")
                var y = self.need_const(b, t, "operand of %")
                if y == 0.0:
                    raise self.err("QM-E533", "modulo by zero", t, "check the right operand")
                self.saw_division = True
                a = Param(float_mod(x, y))
            else:
                return a

    def parse_unary(mut self) raises -> Param:
        var t = self.peek()
        if self.is_punct(t, Punct.MINUS):
            _ = self.next()
            self.enter(t)
            var v = self.parse_unary()
            self.nest -= 1
            return -v
        if self.is_punct(t, Punct.PLUS):
            _ = self.next()
            self.enter(t)
            var v = self.parse_unary()
            self.nest -= 1
            return v
        return self.parse_power()

    def parse_power(mut self) raises -> Param:
        var a = self.parse_primary()
        var t = self.peek()
        # OpenQASM 2 writes the power as `^`; in OpenQASM 3 `^` is XOR and the power is `**`
        if self.is_punct(t, Punct.POW) or (self.version == 2 and self.is_punct(t, Punct.CARET)):
            _ = self.next()
            self.enter(t)
            var b = self.parse_unary()
            self.nest -= 1
            var x = self.need_const(a, t, "base of the power")
            var y = self.need_const(b, t, "exponent of the power")
            return Param(x ** y)
        return a

    def parse_primary(mut self) raises -> Param:
        var t = self.peek()
        if t.kind == TokenKind.INT or t.kind == TokenKind.FLOAT:
            _ = self.next()
            return Param(t.num)
        if self.is_punct(t, Punct.LPAREN):
            _ = self.next()
            self.enter(t)
            var v = self.parse_expr()
            self.nest -= 1
            _ = self.expect_punct(Punct.RPAREN, "')'")
            return v
        if t.kind == TokenKind.IDENT:
            _ = self.next()
            if self.is_punct(self.peek(), Punct.LPAREN):
                return self.parse_call(t)
            return self.lookup_value(t)
        raise self.err("QM-E500", "expected an expression, found " + self.describe(t), t, "angles look like 0.5, pi/2, -theta or 2*theta + 0.1")

    def parse_call(mut self, f: Token) raises -> Param:
        var nm = self.text(f)
        _ = self.expect_punct(Punct.LPAREN, "'('")
        self.enter(f)
        var args = List[Param]()
        if not self.is_punct(self.peek(), Punct.RPAREN):
            args.append(self.parse_expr())
            while self.is_punct(self.peek(), Punct.COMMA):
                _ = self.next()
                args.append(self.parse_expr())
        self.nest -= 1
        _ = self.expect_punct(Punct.RPAREN, "')'")
        if nm == "float" or nm == "angle":
            if len(args) == 1:
                return args[0]
        if len(args) == 2 and nm == "pow":
            return Param(self.need_const(args[0], f, "argument of pow") ** self.need_const(args[1], f, "argument of pow"))
        if len(args) == 2 and nm == "mod":
            var x = self.need_const(args[0], f, "argument of mod")
            var y = self.need_const(args[1], f, "argument of mod")
            if y == 0.0:
                raise self.err("QM-E533", "modulo by zero", f, "check the right operand")
            return Param(float_mod(x, y))
        if len(args) != 1:
            raise self.err("QM-E534", "function '" + nm + "' called with " + String(len(args)) + " arguments", f, "supported: sin cos tan arcsin arccos arctan exp log sqrt abs floor ceiling int float (1 arg), pow mod (2 args)")
        var x = self.need_const(args[0], f, "argument of " + nm + "()")
        if nm == "sin": return Param(sin(x))
        if nm == "cos": return Param(cos(x))
        if nm == "tan": return Param(tan(x))
        if nm == "arcsin" or nm == "asin": return Param(asin(x))
        if nm == "arccos" or nm == "acos": return Param(acos(x))
        if nm == "arctan" or nm == "atan": return Param(atan(x))
        if nm == "exp": return Param(exp(x))
        if nm == "ln" or nm == "log":
            if x <= 0.0:
                raise self.err("QM-E533", "logarithm of a non-positive number", f, "check the argument")
            return Param(log(x))
        if nm == "sqrt":
            if x < 0.0:
                raise self.err("QM-E533", "square root of a negative number", f, "check the argument")
            return Param(sqrt(x))
        if nm == "abs": return Param(abs(x))
        if nm == "floor": return Param(floor(x))
        if nm == "ceiling" or nm == "ceil": return Param(ceil(x))
        if nm == "int" or nm == "uint":
            if isnan(x) or isinf(x):
                raise self.err("QM-E533", "cannot convert non-finite number to integer", f, "check the argument")
            if x < -9223372036854775808.0 or x >= 9223372036854775808.0:
                raise self.err("QM-E580", "value is too large to convert to integer", f, "use a smaller value")
            return Param(Float64(Int(x)))
        var cands: List[String] = ["sin", "cos", "tan", "arcsin", "arccos", "arctan", "exp", "ln", "log", "sqrt", "abs", "floor", "ceiling", "ceil", "int", "float", "pow", "mod"]
        var sug = suggest_names(nm, cands)
        var hint = String("supported functions: sin cos tan arcsin arccos arctan exp log sqrt abs floor ceiling pow mod")
        if len(sug) > 0:
            var hint_next = "did you mean " + _quote_list(sug) + "? " + hint
            hint = hint_next^
        raise self.err("QM-E534", "unknown function '" + nm + "'", f, hint)

    def parse_const_real(mut self, what: String) raises -> Float64:
        """A constant number that is not an angle (the `pow` modifier): by the
        classical table, literals included, as an integer position is."""
        var t = self.peek()
        var e = self.parse_cexpr()
        if not e.is_const():
            raise self.err("QM-E530", what + " must be a constant", t, "bind the parameter first or use a numeric value")
        self.warn_truncations()
        return _const_radians(e)

    def literal_ahead(self, at: Int) -> Bool:
        """The token at offset `at` ends a constant: no operator follows it."""
        var n = self.peek(at)
        if n.kind != TokenKind.PUNCT:
            return n.kind == TokenKind.IDENT or n.kind == TokenKind.EOF
        return n.sub == Punct.COMMA or n.sub == Punct.RPAREN or n.sub == Punct.RBRACK or n.sub == Punct.COLON or n.sub == Punct.RBRACE or n.sub == Punct.LBRACE or n.sub == Punct.SEMI or n.sub == Punct.ANDAND or n.sub == Punct.OROR

    def parse_const_int(mut self, what: String) raises -> Int:
        var t = self.peek()
        # the common case, by the shortest path
        var neg = self.is_punct(t, Punct.MINUS)
        var lit = self.peek(1) if neg else t
        if lit.kind == TokenKind.INT and self.literal_ahead(2 if neg else 1):
            if lit.num < 9007199254740992.0:  # the token's float is exact below 2^53
                _ = self.next()
                if neg:
                    _ = self.next()
                return -Int(lit.num) if neg else Int(lit.num)
            var value = self.parse_c_literal(lit)
            if value.root().ty.tag != CTypeKind.INT and not (neg and value.root().ty.tag == CTypeKind.UINT and value.const_int() == -9223372036854775807 - 1):
                raise self.err("QM-E580", what + " does not fit a 64-bit int", lit, "use a smaller value")
            _ = self.next()
            if neg:
                _ = self.next()
            return 0 - value.const_int() if neg else value.const_int()
        # anything else is the classical table's, exactly, with literals too: an
        # integer position takes integer arithmetic. && and || belong to the
        # condition around it, not to the integer
        self.enter(t)
        var e = self.parse_c_bor()
        self.nest -= 1
        if not e.is_const():
            if self.program_mode:
                raise self.err("QM-E584", what + " must be a constant", t, "use a constant, or a for loop that can unroll")
            raise self.err("QM-E530", what + " must be a constant", t, "bind the parameter first or use a numeric value")
        if e.ty().tag == CTypeKind.ANGLE:
            raise self.err("QM-E530", what + " must be an integer, not an angle", t, "use an integer constant")
        if e.ty().tag != CTypeKind.FLOAT:
            if e.ty().tag == CTypeKind.UINT and e.const_int() < 0:
                raise self.err("QM-E580", what + " does not fit a 64-bit int", t, "use a smaller value")
            return e.const_int()
        var x = e.const_float()
        if x != floor(x):
            raise self.err("QM-E530", what + " must be an integer, got " + String(x), t, "use an integer constant")
        if abs(x) >= 9007199254740992.0:
            raise self.err("QM-E580", what + " is too large to compute exactly", t, "write it as one integer literal")
        return Int(x)

    # ------------------------------------------------------------ operands
    def parse_index_set(mut self, size: Int, reg_t: Token, mut out: List[Int]) raises -> Bool:
        """After '[': parse index / slice / set; appends absolute positions
        within the register. Returns True when it was a single index."""
        var t = self.peek()
        if self.is_punct(t, Punct.LBRACE):
            _ = self.next()
            while True:
                var it = self.peek()
                var v = self.parse_const_int("register index")
                out.append(self.norm_index(v, size, reg_t, it))
                if self.is_punct(self.peek(), Punct.COMMA):
                    _ = self.next()
                    continue
                break
            _ = self.expect_punct(Punct.RBRACE, "'}'")
            _ = self.expect_punct(Punct.RBRACK, "']'")
            return False
        var a = self.parse_const_int("register index")
        if self.is_punct(self.peek(), Punct.COLON):
            _ = self.next()
            var b = self.parse_const_int("slice bound")
            var step = 1
            if self.is_punct(self.peek(), Punct.COLON):
                _ = self.next()
                step = b
                b = self.parse_const_int("slice bound")
            _ = self.expect_punct(Punct.RBRACK, "']'")
            if step == 0:
                raise self.err("QM-E530", "slice step must be non-zero", t, "write q[0:2] (inclusive) or q[0:2:6]")
            # both bounds are inclusive and negative ones count from the end (q[0:-1] is the
            # whole register); the step then walks the normalised bounds, up or down
            var i = self.norm_index(a, size, reg_t, t)
            var stop = self.norm_index(b, size, reg_t, t)
            while (step > 0 and i <= stop) or (step < 0 and i >= stop):
                out.append(i)
                if _last_step(i, step, stop):
                    break
                i += step
            return False
        _ = self.expect_punct(Punct.RBRACK, "']'")
        out.append(self.norm_index(a, size, reg_t, t))
        return True

    def require_selection(self, n: Int, reg_t: Token) raises:
        """A slice such as q[2:1] can select nothing; no operand may be empty."""
        if n == 0:
            raise self.err("QM-E521", "the index range of '" + self.text(reg_t) + "' selects no elements", reg_t, "ranges are inclusive and run in the direction of the step: write q[1:2], or q[2:-1:1] (start:step:stop) to count down")

    def norm_index(self, v: Int, size: Int, reg_t: Token, t: Token) raises -> Int:
        var i = v
        if i < 0:
            i += size
        if i < 0 or i >= size:
            raise self.err("QM-E521", "index " + String(v) + " out of range for register '" + self.text(reg_t) + "' of size " + String(size), t, "valid indices are 0.." + String(size - 1) + " (slices like q[0:2] are inclusive)")
        return i

    def parse_qubit_operand(mut self) raises -> List[Int]:
        var out = List[Int]()
        _ = self.parse_qubit_operand_into(out)
        return out^

    def parse_qubit_operand_into(mut self, mut out: List[Int]) raises -> Int:
        """Append the global qubit indices of one operand; returns how many."""
        var t = self.peek()
        if t.kind == TokenKind.HWQUBIT:
            _ = self.next()
            if t.num >= Float64(self.room):
                raise self.over_budget(t)
            var k = Int(t.num)
            if self.circs[0].num_qubits <= k:
                self.charge(k + 1 - self.circs[0].num_qubits, t)
                self.wide = t
                for ref c in self.circs:
                    if c.num_qubits <= k:
                        c.num_qubits = k + 1
            out.append(k)
            return 1
        if t.kind != TokenKind.IDENT:
            raise self.err("QM-E500", "expected a qubit operand, found " + self.describe(t), t, "operands look like q[0], q, q[0:2] or $0")
        _ = self.next()
        var r: Int
        if self.depth == 0 and len(self.names) == 0 and self._last_reg_idx >= 0 and self.is_word(t, self._last_reg_name):
            r = self._last_reg_idx
        else:
            var nm = self.text(t)
            # gate-argument bindings (closed scope)
            var in_gate = False
            if self.depth > 0:
                var s = len(self.scopes) - 1
                while s >= 0:
                    for i in range(len(self.scopes[s].qnames)):
                        if self.scopes[s].qnames[i] == nm:
                            if self.is_punct(self.peek(), Punct.LBRACK):
                                raise self.err("QM-E500", "gate argument '" + nm + "' is a single qubit and cannot be indexed", self.peek(), "use '" + escape_text(nm) + "' directly")
                            out.append(self.scopes[s].qubits[i])
                            return 1
                    if self.scopes[s].closed:
                        in_gate = True
                        break
                    s -= 1
            var ri = self.find_register(nm)
            if not ri:
                if in_gate:
                    raise self.err("QM-E520", "'" + nm + "' is not an argument of this gate", t, "gate bodies may only use their own qubit arguments")
                var cands = List[String]()
                for reg in self.regs:
                    if reg.is_qubit:
                        cands.append(reg.name)
                var sug = suggest_names(nm, cands)
                var hint = String("declare it first, e.g. 'qubit[2] " + escape_text(nm) + ";'")
                if len(sug) > 0:
                    hint = "did you mean " + _quote_list(sug) + "?"
                raise self.err("QM-E520", "undeclared qubit register '" + nm + "'", t, hint)
            r = ri.value()
            if not self.regs[r].is_qubit:
                raise self.err("QM-E520", "'" + nm + "' is a classical bit register, expected qubits", t, "gates act on qubit registers; bits are written by measure")
            if in_gate:
                raise self.err("QM-E520", "gate bodies cannot reference global register '" + nm + "'", t, "pass the qubit as a gate argument")
            if self.depth == 0 and len(self.names) == 0:
                self._last_reg_name = nm
                self._last_reg_idx = r
        var offset = self.regs[r].offset
        var size = self.regs[r].size
        if self.is_punct(self.peek(), Punct.LBRACK):
            # fast path: q[INT]
            var it = self.peek(1)
            if it.kind == TokenKind.INT and it.num < 9007199254740992.0 and self.is_punct(self.peek(2), Punct.RBRACK):
                self.pos += 3
                out.append(offset + self.norm_index(Int(it.num), size, t, it))
                return 1
            _ = self.next()
            var rel = List[Int]()
            _ = self.parse_index_set(size, t, rel)
            self.require_selection(len(rel), t)
            if len(rel) > 1:
                self.charge(len(rel), t)
            for x in rel:
                out.append(offset + x)
            return len(rel)
        if size > 1:
            self.charge(size, t)
        for i in range(size):
            out.append(offset + i)
        return size

    def parse_bit_operand(mut self) raises -> List[Int]:
        var t = self.peek()
        if t.kind != TokenKind.IDENT:
            raise self.err("QM-E500", "expected a classical bit operand, found " + self.describe(t), t, "write c[0] or c")
        _ = self.next()
        var nm = self.text(t)
        var ri = self.find_register(nm)
        if not ri:
            var cands = List[String]()
            for r in self.regs:
                if not r.is_qubit:
                    cands.append(r.name)
            var sug = suggest_names(nm, cands)
            var hint = String("declare it first, e.g. 'bit[2] " + escape_text(nm) + ";'")
            if len(sug) > 0:
                hint = "did you mean " + _quote_list(sug) + "?"
            raise self.err("QM-E520", "undeclared bit register '" + nm + "'", t, hint)
        var reg = self.regs[ri.value()].copy()
        if reg.is_qubit:
            raise self.err("QM-E520", "'" + nm + "' is a qubit register, expected classical bits", t, "measurement results go to a 'bit[n]' / 'creg' register")
        var out = List[Int]()
        if self.is_punct(self.peek(), Punct.LBRACK):
            _ = self.next()
            var rel = List[Int]()
            _ = self.parse_index_set(reg.size, t, rel)
            self.require_selection(len(rel), t)
            if len(rel) > 1:
                self.charge(len(rel), t)
            for r in rel:
                out.append(reg.offset + r)
            return out^
        if reg.size > 1:
            self.charge(reg.size, t)
        for i in range(reg.size):
            out.append(reg.offset + i)
        return out^

    # ------------------------------------------------------------ statements
    def parse_program(mut self) raises:
        while self.peek().kind != TokenKind.EOF:
            self.parse_statement()

    def forbid_in_gate(self, t: Token) raises:
        if self.depth > 0:
            raise self.err("QM-E504", "'" + self.text(t) + "' is not allowed inside a gate body", t, "gate bodies may only contain gate calls, gphase and modifiers")

    def too_deep(self, t: Token) -> Error:
        return self.err("QM-E505", "nesting deeper than " + String(MAX_NESTING) + " levels", t, "split it into smaller expressions or statements")

    def enter(mut self, t: Token) raises:
        """One more level of an expression. The stack is what this limit protects:
        recursion past it would end the process, and a source can come from anywhere."""
        self.nest += 1
        if self.nest > MAX_NESTING:
            raise self.too_deep(t)

    def parse_statement(mut self) raises:
        self.open_statements += 1
        if self.open_statements > MAX_NESTING + 1:  # the innermost is a plain statement
            raise self.too_deep(self.peek())
        self.parse_one_statement()
        self.open_statements -= 1

    def parse_one_statement(mut self) raises:
        var t = self.peek()
        self.stmt_count += 1
        if self.spent < self.room:
            self.spent += 1
        else:
            raise self.over_budget(t)
        if t.kind == TokenKind.PRAGMA:
            self.parse_pragma()
            return
        if t.kind == TokenKind.ANNOTATION:
            _ = self.next()
            self.warn("QM-W052", "annotation '" + self.text(t) + "' is ignored", t, "annotations carry no meaning in QUMO; the statement after it still runs")
            return
        if t.kind == TokenKind.PUNCT:
            if t.sub == Punct.SEMI:
                _ = self.next()
                return
            if t.sub == Punct.LBRACE:
                _ = self.next()
                if self.block_depth >= MAX_NESTING:
                    raise self.too_deep(t)
                self.push_scope()
                self.block_depth += 1
                self.open_statements -= 1  # braces count in block_depth, and only there
                while not self.is_punct(self.peek(), Punct.RBRACE):
                    if self.peek().kind == TokenKind.EOF:
                        raise self.err("QM-E500", "missing '}' to close block", t, "every '{' needs a matching '}'")
                    self.parse_statement()
                self.open_statements += 1
                _ = self.next()
                self.block_depth -= 1
                self.pop_scope()
                return
            raise self.err("QM-E500", "unexpected " + self.describe(t) + " at start of statement", t, "statements start with a declaration, a gate name, measure, reset, barrier, if or for")
        if t.kind != TokenKind.IDENT:
            raise self.err("QM-E500", "unexpected " + self.describe(t) + " at start of statement", t, "statements start with a declaration, a gate name, measure, reset, barrier, if or for")
        # fast path: the vast majority of statements are gate calls
        var nt = self.peek(1)
        if nt.kind == TokenKind.IDENT or nt.kind == TokenKind.HWQUBIT or self.is_punct(nt, Punct.LPAREN):
            var nm0 = self.text(t)
            var gc0 = self.gate_table.get(nm0)
            if gc0:
                self.parse_unmodified_gate_call(t, nm0, gc0.value(), -1)
                return
            var ug0 = self.user_gates.get(nm0)
            if ug0 and nm0 != "inv" and nm0 != "ctrl" and nm0 != "negctrl" and nm0 != "pow":
                self.parse_unmodified_gate_call(t, nm0, 0, ug0.value())
                return
        if self.is_word(t, "OPENQASM"):
            self.parse_version()
        elif self.is_word(t, "include"):
            _ = self.next()
            var s = self.peek()
            if s.kind != TokenKind.STRING:
                raise self.err("QM-E500", "expected a file name string after include", s, "write include \"stdgates.inc\";")
            _ = self.next()
            _ = self.expect_punct(Punct.SEMI, "';'")
        elif self.is_word(t, "qubit") or self.is_word(t, "qreg"):
            self.forbid_in_gate(t)
            self.parse_reg_decl(True)
        elif self.is_word(t, "bit") or self.is_word(t, "creg"):
            self.forbid_in_gate(t)
            self.parse_reg_decl(False)
        elif self.is_word(t, "input"):
            self.forbid_in_gate(t)
            self.parse_input()
        elif self.is_word(t, "output"):
            self.forbid_in_gate(t)
            _ = self.next()
            if self.is_word(self.peek(), "bit"):
                self.parse_reg_decl(False)
            elif self.program_mode:
                self.parse_decl_program(False, True)
            else:
                raise self.err("QM-E504", "only 'output bit[n] c;' outputs are supported", t, "QUMO returns measured bits; parse with parse_qasm_program or load_any for variable outputs")
        elif self.is_word(t, "const"):
            _ = self.next()
            if self.program_mode:
                self.parse_decl_program(True, False)
            else:
                self.parse_classical_decl(True)
        elif (self.is_word(t, "int") or self.is_word(t, "uint") or self.is_word(t, "float")
              or self.is_word(t, "angle") or self.is_word(t, "bool")):
            if self.program_mode:
                self.forbid_in_gate(t)
                self.parse_decl_program(False, False)
            else:
                self.parse_classical_decl(False)
        elif self.is_word(t, "gate"):
            self.forbid_in_gate(t)
            self.parse_gate_def()
        elif self.is_word(t, "measure"):
            self.forbid_in_gate(t)
            self.parse_measure_arrow()
        elif self.is_word(t, "reset"):
            self.forbid_in_gate(t)
            _ = self.next()
            var qs = self.parse_qubit_operand()
            _ = self.expect_punct(Punct.SEMI, "';'")
            for q in qs:
                self.emit(Instruction.make(Op.RESET, q))
        elif self.is_word(t, "barrier"):
            _ = self.next()
            if not self.is_punct(self.peek(), Punct.SEMI):
                _ = self.parse_qubit_operand()
                while self.is_punct(self.peek(), Punct.COMMA):
                    _ = self.next()
                    _ = self.parse_qubit_operand()
            _ = self.expect_punct(Punct.SEMI, "';'")
            if self.depth == 0:
                self.circs[self.top()].ops.append(Instruction.make(Op.BARRIER, -1))
        elif self.is_word(t, "if"):
            self.forbid_in_gate(t)
            self.parse_if()
        elif self.is_word(t, "for"):
            self.parse_for()
        elif self.is_word(t, "delay"):
            self.parse_delay()
        elif self.is_word(t, "opaque"):
            raise self.err("QM-E504", "opaque gates are not supported", t, "define the gate with a body: gate name(params) a, b { ... }")
        elif self.is_word(t, "def") or self.is_word(t, "extern"):
            raise self.err("QM-E504", "subroutines ('" + self.text(t) + "') are not supported", t, "inline the subroutine body or define a 'gate'")
        elif self.is_word(t, "while"):
            if not self.program_mode:
                raise self.err("QM-E504", "a while loop needs a Program", t, "parse with parse_qasm_program or load_any; a Circuit is straight-line")
            self.forbid_in_gate(t)
            self.parse_while()
        elif self.program_mode and (self.is_word(t, "break") or self.is_word(t, "continue")):
            self.forbid_in_gate(t)
            _ = self.next()
            _ = self.expect_punct(Punct.SEMI, "';'")
            try:
                self.tb.jump(StmtKind.BREAK if self.is_word(t, "break") else StmtKind.CONTINUE, self.ops_end(), t.line)
            except e:
                raise self.relocate(String(e), t)
        elif self.is_word(t, "box"):
            self.forbid_in_gate(t)
            self.parse_box()
        elif self.is_word(t, "switch"):
            self.forbid_in_gate(t)
            self.parse_switch()
        elif (self.is_word(t, "cal") or self.is_word(t, "defcal")
              or self.is_word(t, "defcalgrammar") or self.is_word(t, "let")
              or self.is_word(t, "return") or self.is_word(t, "break") or self.is_word(t, "continue")
              or self.is_word(t, "end") or self.is_word(t, "array") or self.is_word(t, "duration")
              or self.is_word(t, "stretch") or self.is_word(t, "complex")):
            raise self.err("QM-E504", "OpenQASM feature '" + self.text(t) + "' is not supported by QUMO" + (" outside a loop" if self.is_word(t, "break") or self.is_word(t, "continue") else ""), t, "a Circuit takes declarations, gates, modifiers, measure, reset, barrier, box, if on bits or a register, switch and constant for loops; parse_qasm_program or load_any add while, break, continue and classical variables")
        else:
            # assignment `c = measure q;` / `c[0] = measure q[0];`
            var nm = self.text(t)
            var k = self.find_name(nm) if self.program_mode else -1
            var ri = self.find_register(nm)
            if ri and not self.regs[ri.value()].is_qubit:
                self.forbid_in_gate(t)
                self.parse_measure_assign()
            elif ri:
                raise self.err("QM-E500", "statement starts with qubit register '" + nm + "'", t, "a gate name is missing, e.g. 'h " + escape_text(nm) + "[0];'")
            elif k >= 0 and self.names[k].kind == NameKind.VAR:
                self.forbid_in_gate(t)
                self.parse_var_assign()
            elif k >= 0 or self.is_loop_name(nm):
                raise self.err("QM-E504", "assignment to '" + nm + "', a constant here", t, "drop 'const', or assign to a variable; a loop variable that changes needs parse_qasm_program or load_any")
            elif nm in self.int_vars:
                self.parse_int_assign()
            elif nm in self.consts or nm in self.inputs:
                raise self.err("QM-E504", "assignment to classical variable '" + nm + "' is not supported", t, "a const or an input cannot change; other variables need parse_qasm_program or load_any")
            else:
                self.parse_gate_call()

    def parse_version(mut self) raises:
        var t = self.next()
        if self.stmt_count > 1:
            raise self.err("QM-E500", "OPENQASM version must be the first statement", t, "move 'OPENQASM 3.0;' to the top of the file")
        var v = self.peek()
        if v.kind != TokenKind.INT and v.kind != TokenKind.FLOAT:
            raise self.err("QM-E503", "expected a version number after OPENQASM", v, "write 'OPENQASM 3.0;' or 'OPENQASM 2.0;'")
        _ = self.next()
        if isnan(v.num) or isinf(v.num) or v.num < 0.0 or v.num >= 1000.0:
            raise self.err("QM-E503", "unsupported OpenQASM version " + self.text(v), v, "QUMO reads OpenQASM 2.0 and 3.x")
        var major = Int(floor(v.num))
        if major != 2 and major != 3:
            raise self.err("QM-E503", "unsupported OpenQASM version " + self.text(v), v, "QUMO reads OpenQASM 2.0 and 3.x")
        self.version = major
        self.openqasm3 = major == 3
        _ = self.expect_punct(Punct.SEMI, "';'")

    def parse_reg_decl(mut self, is_qubit: Bool) raises:
        var kw = self.next()
        if is_qubit and self.block_depth > 0:
            raise self.err("QM-E504", "qubits are declared at global scope", kw, "move the declaration out of the block")
        var old_style = self.is_word(kw, "qreg") or self.is_word(kw, "creg")
        var size = 1
        var have_size = False
        if not old_style and self.is_punct(self.peek(), Punct.LBRACK):
            _ = self.next()
            var st = self.peek()
            size = self.parse_const_int("register size")
            _ = self.expect_punct(Punct.RBRACK, "']'")
            have_size = True
            if size <= 0:
                raise self.err("QM-E523", "register size must be positive, got " + String(size), st, "write qubit[2] q;")
        var nt = self.expect_ident("register name")
        self.check_new_name(nt)
        if old_style and self.is_punct(self.peek(), Punct.LBRACK):
            _ = self.next()
            var st = self.peek()
            size = self.parse_const_int("register size")
            _ = self.expect_punct(Punct.RBRACK, "']'")
            have_size = True
            if size <= 0:
                raise self.err("QM-E523", "register size must be positive, got " + String(size), st, "write qreg q[2];")
        elif not old_style and self.is_punct(self.peek(), Punct.LBRACK):
            raise self.err("QM-E500", "OpenQASM 3 puts the size on the type", self.peek(), "write '" + self.text(kw) + "[n] " + escape_text(self.text(nt)) + ";' (or qreg/creg for OpenQASM 2)")
        _ = have_size
        var init_measure = False
        var init_value = False
        if self.is_punct(self.peek(), Punct.EQ):
            if not is_qubit and self.is_word(self.peek(1), "measure"):
                init_measure = True  # `bit[2] c = measure q;`
            elif not is_qubit and self.program_mode:
                init_value = True
            else:
                raise self.err("QM-E504", "initialized registers are only supported as 'bit[n] c = measure q;'", self.peek(), "declare 'bit[n] c;' (bits start at 0) and measure into it, or parse with parse_qasm_program or load_any")
        if not init_measure and not init_value:
            _ = self.expect_punct(Punct.SEMI, "';'")
        var nm = self.text(nt)
        var scoped = self.program_mode and not is_qubit and len(self.scope_marks) > 0
        var known = self.scoped_regs.get(kw.start) if scoped else None
        var offset: Int
        if known:
            if self.regs[known.value()].size != size:
                raise self.err("QM-E504", "a bit declared in a loop keeps its size on every pass", nt, "use a constant size, or declare the largest size before the loop")
            offset = self.regs[known.value()].offset  # the same declaration, on a later pass of an unrolled loop
        elif is_qubit:
            offset = self.circs[0].num_qubits
            self.charge(size, nt)
            self.wide = nt
            for ref c in self.circs:
                c.num_qubits = offset + size
        else:
            offset = self.circs[0].num_clbits
            self.charge(size, nt)
            self.wide = nt
            for ref c in self.circs:
                c.num_clbits = offset + size
        if scoped:
            if not known:
                self.scoped_regs[kw.start] = len(self.regs)
                self.regs.append(Register(nm, offset, size, False))
            self.names.append(_Name(nm, NameKind.REG, self.scoped_regs[kw.start]))
            if not init_measure and not init_value:
                # a block's bit starts at 0 each time it is entered
                self.assign_bits(offset, size, nm, CExpr.literal_int(0), kw)
        else:
            self.reg_index[nm] = len(self.regs)
            self.regs.append(Register(nm, offset, size, is_qubit))
        if init_measure:
            _ = self.next()  # '='
            var mt = self.next()  # 'measure'
            var qs = self.parse_qubit_operand()
            _ = self.expect_punct(Punct.SEMI, "';'")
            var cs = List[Int]()
            for i in range(size):
                cs.append(offset + i)
            self.emit_measures(qs, cs, mt)
        if init_value:
            var eq = self.next()
            var e = self.parse_cexpr()
            _ = self.expect_punct(Punct.SEMI, "';'")
            self.assign_bits(offset, size, nm, e, eq)

    def skip_type(mut self) raises -> Token:
        """Consume a classical type (+ optional [designator]); return its token."""
        var tt = self.expect_ident("a type")
        if self.is_punct(self.peek(), Punct.LBRACK):
            _ = self.next()
            var depth = 1
            while depth > 0:
                var t = self.next()
                if t.kind == TokenKind.EOF:
                    raise self.err("QM-E500", "missing ']' in type designator", tt)
                if self.is_punct(t, Punct.LBRACK):
                    depth += 1
                elif self.is_punct(t, Punct.RBRACK):
                    depth -= 1
        return tt

    def parse_input(mut self) raises:
        _ = self.next()
        var ty = float_type()
        var typed = False
        var tt = self.peek()
        if self.program_mode and not (self.is_word(tt, "float") or self.is_word(tt, "angle")):
            ty = self.parse_ctype(False)
            typed = True
        else:
            tt = self.skip_type()
            if not (self.is_word(tt, "float") or self.is_word(tt, "angle")):
                raise self.err("QM-E504", "only 'input float' / 'input angle' parameters are supported, got '" + self.text(tt) + "'", tt, "declare symbolic angles as 'input float theta;', or parse with parse_qasm_program or load_any")
        var nt = self.expect_ident("parameter name")
        self.check_new_name(nt)
        _ = self.expect_punct(Punct.SEMI, "';'")
        var nm = self.text(nt)
        var p = self.circs[0].parameter(nm)
        for i in range(1, len(self.circs)):
            _ = self.circs[i].parameter(nm)
        self.inputs[nm] = p.index
        if typed:
            self.input_types[nm] = ty
        if self.program_mode:
            self.prog.user_params.append(p.index)

    def parse_classical_decl(mut self, is_const: Bool) raises:
        var first = self.peek()
        if self.is_word(first, "bit") or self.is_word(first, "qubit"):
            raise self.err("QM-E504", "'const' registers are not supported", first, "declare 'bit[n] c;' without const")
        # a type the classical table covers decides the value, as in a program;
        # a designator it refuses (float[32]) keeps the legacy untyped constant
        var ty = float_type()
        var typed = True
        var save = self.pos
        var nest = self.nest
        try:
            ty = self.parse_ctype(False)
        except:
            typed = False
            self.pos = save
            self.nest = nest
        var tt = first
        if not typed:
            tt = self.skip_type()
            typed = self.is_word(tt, "float")  # float[32] folds as float does
        var nt = self.expect_ident("variable name")
        self.check_new_name(nt)
        if not self.is_punct(self.peek(), Punct.EQ):
            if (self.is_word(tt, "int") or self.is_word(tt, "uint")) and not is_const and self.is_punct(self.peek(), Punct.SEMI):
                # Qiskit's `int switch_dummy; switch_dummy = c; switch (switch_dummy)`
                _ = self.next()
                self.int_vars[self.text(nt)] = List[Int]()
                return
            raise self.err("QM-E504", "classical variables need an initializer", self.peek(), "write 'const float x = 0.5;' (QUMO folds classical values at parse time)")
        var eq = self.next()
        var nm = self.text(nt)
        if typed:
            var start = self.pos
            var ok = False
            var value = CExpr()
            try:
                var e = self.parse_cexpr()
                if self.is_punct(self.peek(), Punct.SEMI):
                    value = ce_cast(e, ty)
                    ok = value.is_const()
            except err:
                var msg = String(err)
                if msg.startswith("QM-E580") or msg.startswith("QM-E533") or msg.startswith("QM-E482"):
                    raise self.relocate(msg, eq)
                self.nest = nest
            if ok:
                if ty.tag == CTypeKind.FLOAT or ty.tag == CTypeKind.ANGLE:
                    self.warn_truncations()
                _ = self.next()
                var radians = _const_radians(value)
                self.check_finite_constant(radians, eq)
                self.const_exprs[nm] = value.copy()
                self.consts[nm] = Param(radians)
                return
            self.pos = start  # depends on an input: an affine Param, below
        var v = self.parse_expr()
        _ = self.expect_punct(Punct.SEMI, "';'")
        self.check_finite_param(v, eq)
        if self.is_word(tt, "int") or self.is_word(tt, "uint"):
            if not v.is_symbolic():
                if isnan(v.offset) or isinf(v.offset):
                    raise self.err("QM-E533", "this constant is not a finite number", eq, "check the expression")
                if v.offset < -9223372036854775808.0 or v.offset >= 9223372036854775808.0:
                    raise self.err("QM-E580", "constant is too large to convert to integer", eq, "use a smaller value")
                v = Param(Float64(Int(v.offset)))
        _ = is_const
        self.consts[nm] = v

    def parse_gate_def(mut self) raises:
        var gt = self.next()
        var nt = self.expect_ident("gate name")
        self.check_not_constant(nt)
        var nm = self.text(nt)
        var pnames = List[String]()
        var qnames = List[String]()
        if self.is_punct(self.peek(), Punct.LPAREN):
            _ = self.next()
            if not self.is_punct(self.peek(), Punct.RPAREN):
                # a parameter named pi would be shadowed by the constant inside the body
                var pt = self.expect_ident("parameter name")
                self.check_not_constant(pt)
                pnames.append(self.text(pt))
                while self.is_punct(self.peek(), Punct.COMMA):
                    _ = self.next()
                    pt = self.expect_ident("parameter name")
                    self.check_not_constant(pt)
                    var pnm = self.text(pt)
                    for prev_p in pnames:
                        if prev_p == pnm:
                            raise self.err("QM-E522", "duplicate parameter name '" + pnm + "' in gate '" + nm + "'", pt, "use distinct parameter names")
                    pnames.append(pnm^)
            _ = self.expect_punct(Punct.RPAREN, "')'")
        var qt = self.expect_ident("qubit argument name")
        qnames.append(self.text(qt))
        while self.is_punct(self.peek(), Punct.COMMA):
            _ = self.next()
            qt = self.expect_ident("qubit argument name")
            var qnm = self.text(qt)
            for prev_q in qnames:
                if prev_q == qnm:
                    raise self.err("QM-E522", "duplicate qubit name '" + qnm + "' in gate '" + nm + "'", qt, "use distinct qubit names")
            qnames.append(qnm^)
        var lb = self.expect_punct(Punct.LBRACE, "'{' to start the gate body")
        var body_start = self.pos
        var depth = 1
        while depth > 0:
            var t = self.next()
            if t.kind == TokenKind.EOF:
                raise self.err("QM-E500", "missing '}' to close gate '" + nm + "'", lb, "every '{' needs a matching '}'")
            if self.is_punct(t, Punct.LBRACE):
                depth += 1
            elif self.is_punct(t, Punct.RBRACE):
                depth -= 1
        var body_end = self.pos - 1
        var code = self.gate_table.get(nm)
        if code:
            var k = code.value()
            var np = _special_nparams(k) if k < 0 else op_num_params(k)
            var na = _special_arity(k) if k < 0 else op_arity(k)
            if np == len(pnames) and na == len(qnames):
                # In a comparison snippet the prelude holds definitions the outer parser already
                # decided to use; checking them again would nest one parse per earlier definition.
                var verdict = -2 if self.shadow_nested else self.definition_matches_native(nm, pnames, qnames, body_start, body_end)
                if verdict == 1:
                    return  # the native gate itself: keep exact native semantics
                if verdict == -2:
                    pass
                elif verdict == 0:
                    self.warn("QM-W056", "gate definition '" + nm + "' differs from the built-in gate of the same name; the definition is used", nt, "rename the gate if you meant a different gate, or fix the body if you meant the built-in one")
                else:
                    self.warn("QM-W056", "gate definition '" + nm + "' could not be compared with the built-in gate of the same name; the definition is used", nt, "the comparison needs a unitary body of at most " + String(MAX_EQUIV_QUBITS) + " qubits that uses only gates defined by the language")
                _ = self.gate_table.pop(nm)
            else:
                self.warn("QM-W050", "gate definition '" + nm + "' shadows a QUMO native gate with a different signature; the definition is used", nt, "rename the gate to avoid confusion")
                _ = self.gate_table.pop(nm)
        if nm in self.user_gates:
            raise self.err("QM-E522", "gate '" + nm + "' is already defined", nt, "rename one of the definitions")
        _ = gt
        self.user_gates[nm] = len(self.gates)
        self.gates.append(GateDef(nm, pnames^, qnames^, body_start, body_end))

    def gate_source(self, nm: String, pnames: List[String], qnames: List[String], body_start: Int, body_end: Int) -> String:
        """`gate nm(params) qubits { body }` rebuilt from the tokens of a definition."""
        var s = "gate " + nm
        if len(pnames) > 0:
            s += "("
            for i in range(len(pnames)):
                s += (", " if i > 0 else "") + pnames[i]
            s += ")"
        for i in range(len(qnames)):
            s += (", " if i > 0 else " ") + qnames[i]
        var bs = self.src.as_bytes()
        var from_byte = self.toks[body_start].start
        var to_byte = self.toks[body_end].start
        s += " {"
        if to_byte > from_byte:
            s += String(unsafe_from_utf8=bs[from_byte:to_byte])
        return s + "}\n"

    def definition_matches_native(self, nm: String, pnames: List[String], qnames: List[String], body_start: Int, body_end: Int) -> Int:
        """Whether the `gate` definition `nm` (same name and signature as a native
        gate) has the native gate's unitary up to global phase: 1 yes, 0 no, -1 it
        cannot be told (body not unitary or not self-contained, more than
        MAX_EQUIV_QUBITS qubits). Both sides are parsed as tiny programs by a fresh
        parser and compared densely; a parametrised gate is compared at three sets
        of generic angles."""
        var na = len(qnames)
        var n = na if na > 0 else 1
        if n > MAX_EQUIV_QUBITS:
            return -1
        var prelude = String()  # earlier user gates, which the body may call
        for g in self.gates:
            prelude += self.gate_source(g.name, g.pnames, g.qnames, g.body_start, g.body_end)
        var args = String()
        for i in range(na):
            args += (", " if i > 0 else "") + "q[" + String(i) + "]"
        var sets = 3 if len(pnames) > 0 else 1
        try:
            for s in range(sets):
                var angles = String()
                if len(pnames) > 0:
                    angles = "("
                    for i in range(len(pnames)):
                        angles += (", " if i > 0 else "") + String(0.731 + 0.613 * Float64(s) - 1.087 * Float64(s * s) + 0.377 * Float64(i))
                    angles += ")"
                var head = "OPENQASM 3.0;\nqubit[" + String(n) + "] q;\n"
                var native_src = head + nm + angles + (" " + args if na > 0 else "") + ";\n"
                var user_src = head + prelude + self.gate_source("qumo_shadow_check", pnames, qnames, body_start, body_end) + "qumo_shadow_check" + angles + (" " + args if na > 0 else "") + ";\n"
                var native = parse_qasm(native_src)
                var up = QasmParser(user_src, "shadow")
                up.shadow_nested = True
                up.parse_program()
                var user = up.finish()
                if native.num_qubits != n or user.num_qubits != n:
                    return -1
                if not equal_up_to_phase(native.ops, user.ops, n):
                    return 0
        except:
            return -1
        return 1

    def parse_measure_arrow(mut self) raises:
        var mt = self.next()
        var qs = self.parse_qubit_operand()
        var cs = List[Int]()
        if self.is_punct(self.peek(), Punct.ARROW):
            _ = self.next()
            cs = self.parse_bit_operand()
        else:
            # bare `measure q;` -> fresh anonymous clbits
            var base = self.circs[0].num_clbits
            for i in range(len(qs)):
                cs.append(base + i)
        _ = self.expect_punct(Punct.SEMI, "';'")
        self.emit_measures(qs, cs, mt)

    def parse_measure_assign(mut self) raises:
        var ct = self.peek()
        var cs = self.parse_bit_operand()
        var eq = self.peek()
        if self.program_mode and (self.is_punct(eq, Punct.OPASSIGN) or (self.is_punct(eq, Punct.EQ) and not self.is_word(self.peek(1), "measure"))):
            self.parse_bit_assign(ct, cs)
            return
        if self.is_punct(eq, Punct.OPASSIGN) or not self.is_punct(eq, Punct.EQ):
            raise self.err("QM-E500", "expected '= measure ...' after bit operand, found " + self.describe(eq), eq, "write 'c[0] = measure q[0];'")
        _ = self.next()
        var mt = self.peek()
        if not self.is_word(mt, "measure"):
            raise self.err("QM-E504", "only measurement results can be assigned to bits", mt, "write 'c[0] = measure q[0];', or parse with parse_qasm_program or load_any")
        _ = self.next()
        var qs = self.parse_qubit_operand()
        _ = self.expect_punct(Punct.SEMI, "';'")
        _ = ct
        self.emit_measures(qs, cs, mt)

    def emit_measures(mut self, qs: List[Int], cs: List[Int], t: Token) raises:
        if len(qs) != len(cs):
            raise self.err("QM-E540", "measurement maps " + String(len(qs)) + " qubit(s) to " + String(len(cs)) + " bit(s)", t, "qubit and bit operands must have the same size")
        for i in range(len(qs)):
            self.circs[0].measure(qs[i], cs[i])
            if self.cond_bit >= 0:
                self.circs[0].c_if(self.cond_bit, self.cond_val)
                self.circs[0].ops[len(self.circs[0].ops) - 1].cond_reg = self.cond_reg

    def parse_bit_test(mut self) raises -> Tuple[Int, Int]:
        """One `c[i]`, `!c[i]`, `c[i] == v` or `c[i] != v` of an `&&` chain."""
        var neg = False
        if self.is_punct(self.peek(), Punct.BANG):
            _ = self.next()
            neg = True
        var bt = self.peek()
        var bits = self.parse_bit_operand()
        if len(bits) != 1:
            raise self.err("QM-E541", "an '&&' condition tests single bits, not a " + String(len(bits)) + "-bit register", bt, "write if (c[0] == 1 && c[1] == 0)")
        var val = 1
        var ct = self.peek()
        if self.is_punct(ct, Punct.EQEQ) or self.is_punct(ct, Punct.NEQ):
            _ = self.next()
            var vt = self.peek()
            val = self.parse_const_int("condition value")
            if val != 0 and val != 1:
                raise self.err("QM-E541", "a single bit can only be compared with 0 or 1", vt, "write if (c[0] == 1)")
            if self.is_punct(ct, Punct.NEQ):
                val = 1 - val
        if neg:
            val = 1 - val
        return (bits[0], val)

    def parse_condition(mut self) raises -> Tuple[Int, Int]:
        """`(c[0])`, `(!c[0])`, `(c[0] == 1)`, whole-register `(c == N)` (OpenQASM
        2 style, N of any size), and `(c[0] == 1 && c[1] == 0)`, which is how
        to_qasm writes a condition on part of the classical bits. Register and
        `&&` conditions are recorded in self.cond_reg_bits / cond_reg_vals; the
        returned pair is the first bit."""
        var lp = self.expect_punct(Punct.LPAREN, "'(' after if")
        self.cond_reg_bits = List[Int]()
        self.cond_reg_vals = List[Int]()
        var negate = False
        if self.is_punct(self.peek(), Punct.BANG):
            _ = self.next()
            negate = True
        var bt = self.peek()
        if bt.kind != TokenKind.IDENT or self.text(bt) in self.consts or self.text(bt) in self.int_vars or self.text(bt) in self.inputs or self.is_word(bt, "true") or self.is_word(bt, "false"):
            raise self.err("QM-E541", "a Circuit condition tests bits or a register", bt, "parse with parse_qasm_program or load_any for conditions on values")
        var bits = self.parse_bit_operand()
        var val = 1
        var ct = self.peek()
        if self.is_punct(ct, Punct.EQEQ) or self.is_punct(ct, Punct.NEQ):
            _ = self.next()
            var vt = self.peek()
            if len(bits) > 1:
                if self.is_punct(ct, Punct.NEQ) or negate:
                    raise self.err("QM-E541", "'!=' / negation on a whole register is not supported", ct, "compare the register with '==' (OpenQASM 2 semantics)")
                if vt.kind != TokenKind.INT:
                    raise self.err("QM-E541", "a register condition needs a non-negative integer literal", vt, "write if (c == 5)")
                _ = self.next()
                var vbits = decimal_to_bits(self.text(vt), len(bits))
                if len(vbits) == 0:
                    raise self.err("QM-E541", "condition value does not fit in the " + String(len(bits)) + "-bit register", vt, "use a value below 2^" + String(len(bits)))
                for i in range(len(bits)):
                    self.cond_reg_bits.append(bits[i])
                    self.cond_reg_vals.append(vbits[i])
                if self.is_punct(self.peek(), Punct.ANDAND) or self.is_punct(self.peek(), Punct.OROR):
                    raise self.err("QM-E541", "a whole-register test cannot be combined with other tests", self.peek(), "spell the bits out: if (c[0] == 1 && c[1] == 0)")
                _ = self.expect_punct(Punct.RPAREN, "')' to close the condition")
                _ = lp
                return (bits[0], vbits[0])
            var v = self.parse_const_int("condition value")
            if v != 0 and v != 1:
                raise self.err("QM-E541", "a single bit can only be compared with 0 or 1", vt, "write if (c[0] == 1)")
            val = v
            if self.is_punct(ct, Punct.NEQ):
                val = 1 - val
        elif len(bits) > 1:
            raise self.err("QM-E541", "condition on a " + String(len(bits)) + "-bit register is ambiguous", bt, "index one bit: if (" + escape_text(self.text(bt)) + "[0]) ... or compare the register: if (" + escape_text(self.text(bt)) + " == 3)")
        if negate:
            val = 1 - val
        if self.is_punct(self.peek(), Punct.ANDAND):
            self.cond_reg_bits.append(bits[0])
            self.cond_reg_vals.append(val)
            while self.is_punct(self.peek(), Punct.ANDAND):
                _ = self.next()
                var test = self.parse_bit_test()
                self.cond_reg_bits.append(test[0])
                self.cond_reg_vals.append(test[1])
        if self.is_punct(self.peek(), Punct.OROR):
            raise self.err("QM-E541", "'||' conditions are not supported", self.peek(), "nest the operations or test one bit per if")
        _ = self.expect_punct(Punct.RPAREN, "')' to close the condition")
        _ = lp
        return (bits[0], val)

    def check_condition_kept(self, tested: List[Int], first: Int, t: Token) raises:
        """Conditions are evaluated gate by gate, so a write to a tested bit
        changes what the conditioned ops after it see. A write as the very last
        conditioned op is harmless; anything later would give a wrong answer."""
        ref ops = self.circs[0].ops
        var written = False
        for i in range(first, len(ops)):
            if written and ops[i].cond >= 0:
                raise self.err("QM-E541", "this 'if' writes a bit it tests, and the operations after that write would see the new value", t, "measure into another bit, move the write to the end of the body, or use parse_qasm_program or load_any, where the test runs once")
            if ops[i].kind == Op.MEASURE:
                for b in tested:
                    if ops[i].clbit == b:
                        written = True

    def parse_if(mut self) raises:
        var it = self.next()
        if self.program_mode:
            self.parse_if_region(it)
            return
        if self.cond_bit >= 0:
            raise self.err("QM-E541", "nested if statements are not supported", it, "QUMO instructions carry one condition")
        var cv = self.parse_condition()
        self.cond_bit = cv[0]
        self.cond_val = cv[1]
        self.cond_reg = -1
        var tested: List[Int] = [cv[0]]
        if len(self.cond_reg_bits) > 0:
            tested = self.cond_reg_bits.copy()
            ref c0 = self.circs[0]
            self.cond_reg = len(c0.cond_table)
            c0.cond_table.append(len(self.cond_reg_bits))
            for i in range(len(self.cond_reg_bits)):
                c0.cond_table.append(self.cond_reg_bits[i])
                c0.cond_table.append(self.cond_reg_vals[i])
        var first = len(self.circs[0].ops)
        if self.pragma_if:
            self.pragma_if = False
            self.parse_pragma_body(it)
        else:
            self.parse_statement()
        if self.is_word(self.peek(), "else"):
            if self.cond_reg >= 0:
                raise self.err("QM-E541", "'else' after a whole-register condition is not supported", self.peek(), "test single bits when an else branch is needed")
            _ = self.next()
            self.cond_val = 1 - cv[1]
            self.parse_statement()
        self.cond_bit = -1
        self.cond_val = 1
        self.cond_reg = -1
        self.check_condition_kept(tested, first, it)

    def parse_int_assign(mut self) raises:
        """`x = c;` for an `int x;`: x mirrors the bits of c, for a later switch."""
        var t = self.next()
        if self.cond_bit >= 0:
            raise self.err("QM-E541", "assignment to '" + self.text(t) + "' under a condition is not supported", t, "assign it before the if")
        _ = self.expect_punct(Punct.EQ, "'=' in assignment")
        var rt = self.peek()
        var nm = self.text(rt)
        var ri = self.reg_index.get(nm)
        if rt.kind != TokenKind.IDENT or not ri or self.regs[ri.value()].is_qubit:
            raise self.err("QM-E504", "an integer variable can only mirror a bit register", rt, "write '" + escape_text(self.text(t)) + " = c;' and use it as the target of a switch")
        self.int_vars[self.text(t)] = self.parse_bit_operand()
        self.int_var_at[self.text(t)] = len(self.circs[0].ops)
        _ = self.expect_punct(Punct.SEMI, "';'")

    def parse_box(mut self) raises:
        """`box [dur] { ... }`: gates cannot leave or enter, so a barrier on each side."""
        var bt = self.next()
        if self.is_punct(self.peek(), Punct.LBRACK):
            self.skip_balanced(Punct.LBRACK, Punct.RBRACK, self.peek())
            self.warn("QM-W053", "box duration is ignored (QUMO circuits have no timing model)", bt, "the box still keeps its gates together")
        if not self.is_punct(self.peek(), Punct.LBRACE):
            raise self.err("QM-E500", "expected '{' after box, found " + self.describe(self.peek()), self.peek(), "write 'box { ... }'")
        self.circs[self.top()].ops.append(Instruction.make(Op.BARRIER, -1))
        self.parse_statement()
        self.circs[self.top()].ops.append(Instruction.make(Op.BARRIER, -1))

    def parse_conditioned_body(mut self, bits: List[Int], vals: List[Int], body: Int) raises:
        """Parse the block at token `body` with every gate conditioned on bits == vals."""
        if len(bits) > 0:
            self.cond_bit = bits[0]
            self.cond_val = vals[0]
            self.cond_reg = -1
            if len(bits) > 1:
                ref c0 = self.circs[0]
                self.cond_reg = len(c0.cond_table)
                c0.cond_table.append(len(bits))
                for i in range(len(bits)):
                    c0.cond_table.append(bits[i])
                    c0.cond_table.append(vals[i])
        var t = self.toks[body]
        var first = len(self.circs[0].ops)
        self.pos = body
        self.parse_statement()
        self.cond_bit = -1
        self.cond_val = 1
        self.cond_reg = -1
        # conditions are evaluated gate by gate, so the body must not change them
        for i in range(first, len(self.circs[0].ops)):
            var g = self.circs[0].ops[i]
            if g.kind == Op.MEASURE:
                for b in bits:
                    if g.clbit == b:
                        raise self.err("QM-E541", "a switch body cannot measure into the bits it switches on", t, "measure into another register")

    def parse_switch(mut self) raises:
        """`switch (c) { case 0 { ... } case 1, 2 { ... } default { ... } }`, also
        Qiskit's older `case 1: case 2: { ... } break;`. The target is a bit
        register (register conditions, one body copy per value), an `int` that
        mirrors one, or a constant (the matching body only)."""
        var st = self.next()
        if self.program_mode:
            self.parse_switch_region(st)
            return
        if self.cond_bit >= 0:
            raise self.err("QM-E541", "nested conditions are not supported", st, "QUMO instructions carry one condition")
        _ = self.expect_punct(Punct.LPAREN, "'(' after switch")
        var parens = 1
        var t = self.peek()
        if (self.is_word(t, "int") or self.is_word(t, "uint")) and not (self.text(t) in self.consts):
            _ = self.skip_type()
            _ = self.expect_punct(Punct.LPAREN, "'(' after the cast")
            parens = 2
            t = self.peek()
        var bits = List[Int]()
        var is_const = False
        var cval = 0
        var nm = self.text(t)
        var ri = self.reg_index.get(nm)
        if nm in self.int_vars:
            _ = self.next()
            bits = self.int_vars[nm].copy()
            if len(bits) == 0:
                raise self.err("QM-E541", "switch on '" + nm + "' before it is assigned", t, "assign it first: '" + escape_text(nm) + " = c;'")
            # `x = c` records no value, x reads c's bits at the switch: refuse
            # the switch if they may differ from the copy the program asked for
            ref ops = self.circs[0].ops
            for i in range(self.int_var_at[nm], len(ops)):
                if ops[i].kind == Op.MEASURE:
                    for b in bits:
                        if ops[i].clbit == b:
                            raise self.err("QM-E541", "'" + nm + "' was assigned from bits that were measured again before this switch", t, "switch right after the assignment, or on the register itself; parse_qasm_program and load_any keep a real copy")
        elif ri and not self.regs[ri.value()].is_qubit:
            bits = self.parse_bit_operand()
        else:
            cval = self.parse_const_int("switch target")
            is_const = True
        for _ in range(parens):
            _ = self.expect_punct(Punct.RPAREN, "')'")
        var lb = self.expect_punct(Punct.LBRACE, "'{' to open the switch")
        var values = List[List[Int]]()  # values of each case
        var bodies = List[Int]()
        var default_body = -1
        while not self.is_punct(self.peek(), Punct.RBRACE):
            var c = self.peek()
            if c.kind == TokenKind.EOF:
                raise self.err("QM-E500", "missing '}' to close the switch", lb, "every '{' needs a matching '}'")
            var vs = List[Int]()
            var is_default = False
            while self.is_word(self.peek(), "case") or self.is_word(self.peek(), "default"):
                if self.is_word(self.peek(), "default"):
                    _ = self.next()
                    is_default = True
                else:
                    _ = self.next()
                    vs.append(self.parse_const_int("case value"))
                    while self.is_punct(self.peek(), Punct.COMMA):
                        _ = self.next()
                        vs.append(self.parse_const_int("case value"))
                if self.is_punct(self.peek(), Punct.COLON):
                    _ = self.next()
            if len(vs) == 0 and not is_default:
                raise self.err("QM-E500", "expected 'case' or 'default', found " + self.describe(c), c, "write 'case 0 { ... }' or 'default { ... }'")
            if not self.is_punct(self.peek(), Punct.LBRACE):
                raise self.err("QM-E500", "expected '{' to open the case, found " + self.describe(self.peek()), self.peek(), "write 'case 0 { ... }'")
            var body = self.pos
            self.skip_balanced(Punct.LBRACE, Punct.RBRACE, self.peek())
            if self.is_word(self.peek(), "break"):
                _ = self.next()
                _ = self.expect_punct(Punct.SEMI, "';'")
            if is_default:
                if default_body >= 0:
                    raise self.err("QM-E541", "a switch has one default", c, "merge the two bodies")
                default_body = body
            if len(vs) > 0:
                values.append(vs^)
                bodies.append(body)
        var after = self.pos + 1
        # cases are mutually exclusive by definition; catch duplicates early
        var seen = List[Int]()
        for vs in values:
            for v in vs:
                for u in seen:
                    if u == v:
                        raise self.err("QM-E541", "case value " + String(v) + " appears twice", st, "each value belongs to one case")
                seen.append(v)
        if is_const:
            var chosen = default_body
            for i in range(len(values)):
                for v in values[i]:
                    if v == cval:
                        chosen = bodies[i]
            if chosen >= 0:
                self.parse_conditioned_body(List[Int](), List[Int](), chosen)
            self.pos = after
            return
        var covered = List[List[Int]]()
        for i in range(len(values)):
            for v in values[i]:
                var vb = decimal_to_bits(String(v), len(bits)) if v >= 0 else List[Int]()
                if len(vb) == 0:
                    raise self.err("QM-E541", "case value " + String(v) + " does not fit the " + String(len(bits)) + "-bit target", st, "use a value in 0 .. 2^" + String(len(bits)) + " - 1")
                covered.append(vb.copy())
                self.parse_conditioned_body(bits, vb, bodies[i])
        if default_body >= 0:
            # the complement of the cases as a few partial-bit conditions
            var cubes = List[List[Int]]()
            var nbits = len(bits)
            if nbits > 0:
                var all_idx = List[Int](capacity=len(covered))
                for idx in range(len(covered)):
                    all_idx.append(idx)
                var stk_bit = List[Int]()
                var stk_idx = List[List[Int]]()
                var stk_fixed_b = List[Int]()
                var stk_fixed_v = List[Int]()
                stk_bit.append(nbits - 1)
                stk_idx.append(all_idx^)
                stk_fixed_b.append(-1)
                stk_fixed_v.append(-1)
                var cube = List[Int](length=nbits, fill=-1)
                var path_bits = List[Int]()
                while len(stk_bit) > 0:
                    var bit = stk_bit.pop()
                    var idxs = stk_idx.pop()
                    var fb = stk_fixed_b.pop()
                    var fv = stk_fixed_v.pop()
                    if fb >= 0:
                        while len(path_bits) > 0 and path_bits[len(path_bits) - 1] <= fb:
                            cube[path_bits.pop()] = -1
                        cube[fb] = fv
                        path_bits.append(fb)
                    if len(idxs) == 0:
                        self.charge(nbits, st)
                        cubes.append(cube.copy())
                        continue
                    if bit < 0:
                        continue
                    var side0 = List[Int]()
                    var side1 = List[Int]()
                    for idx in idxs:
                        if covered[idx][bit] == 0:
                            side0.append(idx)
                        else:
                            side1.append(idx)
                    # push 1 then 0 so 0 is processed first (matching recursive order)
                    stk_bit.append(bit - 1)
                    stk_idx.append(side1^)
                    stk_fixed_b.append(bit)
                    stk_fixed_v.append(1)
                    stk_bit.append(bit - 1)
                    stk_idx.append(side0^)
                    stk_fixed_b.append(bit)
                    stk_fixed_v.append(0)
            for ref q in cubes:
                var bs = List[Int]()
                var vs = List[Int]()
                for i in range(len(bits)):
                    if q[i] >= 0:
                        bs.append(bits[i])
                        vs.append(q[i])
                self.parse_conditioned_body(bs, vs, default_body)
        self.pos = after

    def skip_balanced(mut self, open: Int, close: Int, t: Token) raises:
        """At an `open` token: skip to just after its matching `close`."""
        var depth = 0
        while True:
            var x = self.next()
            if x.kind == TokenKind.EOF:
                raise self.err("QM-E500", "unbalanced brackets", t, "check that every bracket is closed")
            if self.is_punct(x, open):
                depth += 1
            elif self.is_punct(x, close):
                depth -= 1
                if depth == 0:
                    return

    def skip_statement(mut self, level: Int = 0) raises:
        var t = self.peek()
        if level > MAX_NESTING:
            raise self.too_deep(t)
        if self.is_punct(t, Punct.LBRACE):
            self.skip_balanced(Punct.LBRACE, Punct.RBRACE, t)
            return
        if self.is_word(t, "if"):
            _ = self.next()
            self.skip_balanced(Punct.LPAREN, Punct.RPAREN, self.peek())
            self.skip_statement(level + 1)
            if self.is_word(self.peek(), "else"):
                _ = self.next()
                self.skip_statement(level + 1)
            return
        if self.is_word(t, "while") or self.is_word(t, "switch"):
            _ = self.next()
            self.skip_balanced(Punct.LPAREN, Punct.RPAREN, self.peek())
            self.skip_statement(level + 1)
            return
        if self.is_word(t, "box"):
            _ = self.next()
            if self.is_punct(self.peek(), Punct.LBRACK):
                self.skip_balanced(Punct.LBRACK, Punct.RBRACK, self.peek())
            self.skip_statement(level + 1)
            return
        if self.is_word(t, "for"):
            while not self.is_word(self.peek(), "in"):
                if self.peek().kind == TokenKind.EOF:
                    raise self.err("QM-E500", "malformed for loop", t)
                _ = self.next()
            _ = self.next()
            var r = self.peek()
            if self.is_punct(r, Punct.LBRACK):
                self.skip_balanced(Punct.LBRACK, Punct.RBRACK, r)
            elif self.is_punct(r, Punct.LBRACE):
                self.skip_balanced(Punct.LBRACE, Punct.RBRACE, r)
            self.skip_statement(level + 1)
            return
        while True:
            var x = self.peek()
            if x.kind == TokenKind.EOF:
                raise self.err("QM-E500", "missing ';'", t, "every statement ends with ';'")
            if self.is_punct(x, Punct.LPAREN):
                self.skip_balanced(Punct.LPAREN, Punct.RPAREN, x)
                continue
            if self.is_punct(x, Punct.LBRACK):
                self.skip_balanced(Punct.LBRACK, Punct.RBRACK, x)
                continue
            _ = self.next()
            if self.is_punct(x, Punct.SEMI):
                return

    def parse_for(mut self) raises:
        var ft = self.next()
        # optional loop-variable type
        var loop_ty = int_type(64, True)
        var typed = self.depth == 0
        if not self.is_word(self.peek(1), "in"):
            if self.depth == 0:
                var save = self.pos
                var nest = self.nest
                try:
                    loop_ty = self.parse_ctype(True)
                except:
                    self.pos = save
                    self.nest = nest
                    _ = self.skip_type()
                    typed = False
            else:
                _ = self.skip_type()
        var vt = self.expect_ident("loop variable")
        var it = self.peek()
        if not self.is_word(it, "in"):
            raise self.err("QM-E500", "expected 'in' in for loop, found " + self.describe(it), it, "write 'for uint i in [0:3] { ... }' (ranges are inclusive)")
        _ = self.next()
        if self.program_mode and self.depth == 0 and not (typed and (loop_ty.tag == CTypeKind.INT or loop_ty.tag == CTypeKind.UINT)):
            raise self.err("QM-E580", "a loop counts in int or uint, not " + type_name(loop_ty), vt, "write 'for int i in ...'")
        typed = typed and (loop_ty.tag == CTypeKind.INT or loop_ty.tag == CTypeKind.UINT or loop_ty.tag == CTypeKind.FLOAT)
        if self.program_mode and self.depth == 0 and self.for_needs_region(loop_ty, self.text(vt)):
            self.parse_for_region(loop_ty, vt)
            return
        var values = List[Int]()
        var rt = self.peek()
        if self.is_punct(rt, Punct.LBRACK):
            _ = self.next()
            var a = self.parse_const_int("range start")
            _ = self.expect_punct(Punct.COLON, "':' in range", "write [start:stop] or [start:step:stop] (inclusive)")
            var b = self.parse_const_int("range bound")
            var step = 1
            if self.is_punct(self.peek(), Punct.COLON):
                _ = self.next()
                step = b
                b = self.parse_const_int("range stop")
            _ = self.expect_punct(Punct.RBRACK, "']' to close the range")
            if step == 0:
                raise self.err("QM-E570", "range step must be non-zero", rt, "write [0:2:10]")
            var i = a
            while (step > 0 and i <= b) or (step < 0 and i >= b):
                values.append(i)
                if len(values) > _MAX_UNROLL:
                    raise self.err("QM-E570", "for loop has more than " + String(_MAX_UNROLL) + " iterations", rt, "QUMO unrolls loops at parse time; reduce the range")
                if _last_step(i, step, b):
                    break
                i += step
        elif self.is_punct(rt, Punct.LBRACE):
            _ = self.next()
            values.append(self.parse_const_int("set element"))
            while self.is_punct(self.peek(), Punct.COMMA):
                _ = self.next()
                values.append(self.parse_const_int("set element"))
            _ = self.expect_punct(Punct.RBRACE, "'}' to close the set")
        else:
            raise self.err("QM-E570", "for loops need a constant range [a:b] or set {a, b}", rt, "write 'for uint i in [0:3] { ... }' (ranges are inclusive)")
        if not self.program_mode and typed and self.depth == 0:
            for v in values:
                if not _value_fits(v, loop_ty):
                    raise self.err("QM-E504", "value " + String(v) + " does not fit the loop variable's type", rt, "the variable wraps while the loop counts: parse with parse_qasm_program or load_any")
        self.unrolled += len(values)
        if self.unrolled > _MAX_UNROLL:
            raise self.err("QM-E570", "too many unrolled loop iterations", ft, "QUMO unrolls loops at parse time; keep the total below " + String(_MAX_UNROLL))
        var body = self.pos
        if len(values) == 0:
            if self.body_declares_bit():
                raise self.err("QM-E504", "a bit declared in a loop that never runs still takes a clbit", rt, "parse with parse_qasm_program or load_any, which keep the loop")
            self.skip_statement()
            return
        var nm = self.text(vt)
        self.check_not_constant(vt)
        var named = self.depth == 0
        if named:
            self.loop_names.append(_LoopName(nm, self.block_depth + (1 if self.is_punct(self.peek(), Punct.LBRACE) else 0)))
        if self.program_mode and self.depth == 0:
            for v in values:
                self.pos = body
                self.push_scope()
                # pop_scope frees this slot with its name, so every iteration reuses it
                self.names.append(_Name(nm, NameKind.CONST, len(self.const_vals)))
                self.const_vals.append(_loop_value(v, loop_ty))
                self.parse_statement()
                self.pop_scope()
        else:
            var sc = Scope(False)
            sc.names.append(nm)
            sc.values.append(Param(0.0))
            if (named and typed) or not named:
                sc.exprs.append(_loop_value(values[0], loop_ty if (named and typed) else int_type(64, True)))
            var sc_idx = len(self.scopes)
            self.scopes.append(sc^)
            for v in values:
                self.pos = body
                if named and typed:
                    var value = _loop_value(v, loop_ty)
                    self.scopes[sc_idx].values[0] = Param(_const_radians(value))
                    self.scopes[sc_idx].exprs[0] = value^
                elif not named:
                    self.scopes[sc_idx].values[0] = Param(Float64(v))
                    self.scopes[sc_idx].exprs[0] = _loop_value(v, int_type(64, True))
                else:
                    self.scopes[sc_idx].values[0] = Param(Float64(v))
                self.parse_statement()
            _ = self.scopes.pop()
        if named:
            _ = self.loop_names.pop()

    def parse_delay(mut self) raises:
        var dt = self.next()
        if self.is_punct(self.peek(), Punct.LBRACK):
            self.skip_balanced(Punct.LBRACK, Punct.RBRACK, self.peek())
        if not self.is_punct(self.peek(), Punct.SEMI):
            _ = self.parse_qubit_operand()
            while self.is_punct(self.peek(), Punct.COMMA):
                _ = self.next()
                _ = self.parse_qubit_operand()
        _ = self.expect_punct(Punct.SEMI, "';'")
        self.warn("QM-W051", "delay is ignored (QUMO circuits have no timing model)", dt, "model idle noise with '#pragma qumo depolarize1(p) q[0];'")

    def parse_pragma_constants(mut self, what: String) raises -> List[Float64]:
        """`(a, b, ...)` of constant expressions after a pragma word."""
        var out = List[Float64]()
        _ = self.expect_punct(Punct.LPAREN, "'(' after " + what)
        while True:
            var vt = self.peek()
            var p = self.parse_expr()
            var val = self.need_const(p, vt, what + " value")
            if isnan(val) or isinf(val):
                raise self.err("QM-E533", what + " value is not a finite number", vt, "use a finite numeric constant")
            out.append(val)
            if self.is_punct(self.peek(), Punct.COMMA):
                _ = self.next()
                continue
            break
        _ = self.expect_punct(Punct.RPAREN, "')'")
        return out^

    def parse_pragma(mut self) raises:
        var pt = self.next()
        if self.is_word(self.peek(), "if"):
            # `#pragma qumo if (...) <pragma body>`: the form to_qasm writes
            self.pragma_if = True
            self.parse_if()
            return
        self.parse_pragma_body(pt)

    def parse_pragma_body(mut self, pt: Token) raises:
        var t = self.peek()
        if self.is_word(t, "detector") or self.is_word(t, "observable"):
            self.forbid_in_gate(t)
            _ = self.next()
            var index = 0
            var is_obs = self.is_word(t, "observable")
            if is_obs:
                _ = self.expect_punct(Punct.LPAREN, "'(' after observable", "write '#pragma qumo observable(0) 3, 5'")
                var idx_t = self.peek()
                index = self.parse_const_int("observable index")
                if index < 0:
                    raise self.err("QM-E560", "observable index must be non-negative, got " + String(index), idx_t, "write '#pragma qumo observable(0) ...'")
                _ = self.expect_punct(Punct.RPAREN, "')'")
            var recs = List[Int]()
            if not self.is_punct(self.peek(), Punct.SEMI):
                while True:
                    var rt = self.peek()
                    var r = self.parse_const_int("measurement record index")
                    if r < 0:
                        r += self.circs[0].num_measurements
                    if r < 0 or r >= self.circs[0].num_measurements:
                        raise self.err("QM-E560", "measurement record " + String(r) + " does not exist yet (" + String(self.circs[0].num_measurements) + " measurements so far)", rt, "records are absolute measurement indices (0 = first measurement), or negative to count back")
                    recs.append(r)
                    if self.is_punct(self.peek(), Punct.COMMA):
                        _ = self.next()
                        continue
                    break
            _ = self.expect_punct(Punct.SEMI, "end of pragma line")
            if is_obs:
                self.circs[0].observable(index, recs)
            else:
                self.circs[0].detector(recs)
            return
        if self.is_word(t, "tick"):
            _ = self.next()
            _ = self.expect_punct(Punct.SEMI, "end of pragma line")
            self.circs[self.top()].ops.append(Instruction.make(Op.TICK, -1))
            return
        if self.is_word(t, "param"):
            _ = self.next()
            var it = self.expect_ident("parameter identifier")
            var st = self.peek()
            if st.kind != TokenKind.STRING:
                raise self.err("QM-E560", "expected the original parameter name as a string", st, "write '#pragma qumo param theta_0 \"theta[0]\"'")
            _ = self.next()
            _ = self.expect_punct(Punct.SEMI, "end of pragma line")
            var ip = self.inputs.get(self.text(it))
            if not ip:
                raise self.err("QM-E560", "'" + self.text(it) + "' is not a declared input parameter", it, "declare 'input float " + escape_text(self.text(it)) + ";' before the pragma")
            var nm = self.text(st)
            for ref c in self.circs:
                if ip.value() < len(c.param_names):
                    c.param_names[ip.value()] = nm
            return
        if self.is_word(t, "pauli_channel_2"):
            self.forbid_in_gate(t)
            _ = self.next()
            var probs = self.parse_pragma_constants("pauli_channel_2")
            if len(probs) != 15:
                raise self.err("QM-E560", "pauli_channel_2 takes 15 probabilities, got " + String(len(probs)), t, "IX, IY, IZ, XI, ... ZZ, with the left Pauli on the first qubit")
            var pa = self.parse_qubit_operand()
            _ = self.expect_punct(Punct.COMMA, "',' between the two qubits")
            var pb = self.parse_qubit_operand()
            _ = self.expect_punct(Punct.SEMI, "end of pragma line")
            if len(pa) != 1 or len(pb) != 1:
                raise self.err("QM-E560", "pauli_channel_2 takes two single qubits", t, "write q[0], q[1]")
            if pa[0] == pb[0]:
                raise self.err("QM-E560", "pauli_channel_2 qubits must be distinct (both are q[" + String(pa[0]) + "])", t, "pass two distinct qubits")
            self.circs[self.top()].pauli_channel_2(probs, pa[0], pb[0])
            self.condition_last()
            return
        if self.is_word(t, "correlated_error") or self.is_word(t, "else_correlated_error"):
            self.forbid_in_gate(t)
            var is_else = self.is_word(t, "else_correlated_error")
            _ = self.next()
            var ep = self.parse_pragma_constants("correlated_error")
            if len(ep) != 1:
                raise self.err("QM-E560", "correlated_error takes one probability", t, "write '#pragma qumo correlated_error(0.01) x q[0], z q[1];'")
            var eq = List[Int]()
            var el = List[Int]()
            while True:
                var lt = self.peek()
                var letter = 1 if self.is_word(lt, "x") else (2 if self.is_word(lt, "y") else (3 if self.is_word(lt, "z") else 0))
                if letter == 0:
                    raise self.err("QM-E560", "expected a Pauli letter x, y or z", lt, "write '#pragma qumo correlated_error(0.01) x q[0], z q[1];'")
                _ = self.next()
                var ot = self.parse_qubit_operand()
                if len(ot) != 1:
                    raise self.err("QM-E560", "each Pauli takes one qubit", lt, "write 'x q[0]', not a whole register")
                for prev_q in eq:
                    if prev_q == ot[0]:
                        raise self.err("QM-E560", "duplicate qubit q[" + String(ot[0]) + "] in correlated_error", lt, "list each qubit at most once")
                eq.append(ot[0])
                el.append(letter)
                if self.is_punct(self.peek(), Punct.COMMA):
                    _ = self.next()
                    continue
                break
            _ = self.expect_punct(Punct.SEMI, "end of pragma line")
            if is_else and self.cond_bit >= 0:
                # an ELSE reads whether its chain fired: it must run under the
                # same condition as the error before it, or the flag is stale
                ref ops = self.circs[0].ops
                var n = len(ops)
                if n == 0 or ops[n - 1].kind != Op.CORRELATED_ERROR or ops[n - 1].cond != self.cond_bit or ops[n - 1].cond_val != self.cond_val or ops[n - 1].cond_reg != self.cond_reg:
                    raise self.err("QM-E541", "else_correlated_error under a condition must follow an error under the same condition", t, "put the whole chain in the same if")
            self.circs[self.top()].correlated_error(ep[0], eq, el, is_else)
            self.condition_last()
            return
        if self.is_word(t, "kraus1") or self.is_word(t, "kraus2"):
            self.forbid_in_gate(t)
            var knq = 1 if self.is_word(t, "kraus1") else 2
            _ = self.next()
            var kn = self.peek()
            if kn.kind != TokenKind.STRING:
                raise self.err("QM-E560", "expected the channel name as a string", kn, "write '#pragma qumo kraus1 \"damp\" (re, im, ...) q[0];'")
            _ = self.next()
            var kv = self.parse_pragma_constants("kraus")
            var dd = (1 << knq) * (1 << knq)
            if len(kv) == 0 or len(kv) % (2 * dd) != 0:
                raise self.err("QM-E560", "kraus needs (re, im) pairs for whole " + String(1 << knq) + "x" + String(1 << knq) + " matrices", t, "matrices are row-major, one after the other")
            var ch = KrausChannel(self.text(kn), knq)
            var at = 0
            while at < len(kv):
                var re = List[Float64](capacity=dd)
                var im = List[Float64](capacity=dd)
                for j in range(dd):
                    re.append(kv[at + 2 * j])
                    im.append(kv[at + 2 * j + 1])
                ch.add(re^, im^)
                at += 2 * dd
            var ka = self.parse_qubit_operand()
            var kb = List[Int]()
            if knq == 2:
                _ = self.expect_punct(Punct.COMMA, "',' between the two qubits")
                kb = self.parse_qubit_operand()
            _ = self.expect_punct(Punct.SEMI, "end of pragma line")
            if len(ka) != 1 or len(kb) != knq - 1:
                raise self.err("QM-E560", "kraus takes single qubits", t, "write q[0] or q[0], q[1]")
            if knq == 2 and ka[0] == kb[0]:
                raise self.err("QM-E560", "kraus2 qubits must be distinct (both are q[" + String(ka[0]) + "])", t, "pass two distinct qubits")
            self.circs[self.top()].apply_channel(ch, ka[0], kb[0] if knq == 2 else -1)
            self.condition_last()
            return
        if t.kind == TokenKind.PUNCT and t.sub == Punct.SEMI:
            raise self.err("QM-E560", "empty qumo pragma", pt, "e.g. '#pragma qumo depolarize1(0.01) q[0];', '#pragma qumo detector 0, 1'")
        # any other statement (noise channels, conditioned noise, ...)
        self.parse_statement()

    # ------------------------------------------------------------ gate calls
    def parse_unmodified_gate_call(mut self, nt: Token, nm: String, code: Int, user: Int) raises:
        """Fast path for unmodified gate calls already resolved by `parse_one_statement`."""
        _ = self.next()  # consume gate name token
        var np: Int
        var na: Int
        if user >= 0:
            np = len(self.gates[user].pnames)
            na = len(self.gates[user].qnames)
        elif code < 0:
            np = _special_nparams(code)
            na = _special_arity(code)
        else:
            np = op_num_params(code)
            na = op_arity(code)
        var classical = self.program_mode or len(self.const_exprs) > 0 or len(self.scopes) > 0
        if user < 0:
            # Native/special gates never recurse into parse_unmodified_gate_call: reuse scratch buffers.
            var ps_tmp = List[Param]()
            var flat_tmp = List[Int]()
            var lens_tmp = List[Int]()
            var qs_tmp = List[Int]()
            swap(ps_tmp, self._ps)
            swap(flat_tmp, self._flat)
            swap(lens_tmp, self._lens)
            swap(qs_tmp, self._qs)
            ps_tmp.clear()
            flat_tmp.clear()
            lens_tmp.clear()
            try:
                if self.is_punct(self.peek(), Punct.LPAREN):
                    _ = self.next()
                    if not self.is_punct(self.peek(), Punct.RPAREN):
                        ps_tmp.append(self.parse_gate_arg() if classical else self.parse_plain_arg())
                        while self.is_punct(self.peek(), Punct.COMMA):
                            _ = self.next()
                            ps_tmp.append(self.parse_gate_arg() if classical else self.parse_plain_arg())
                    _ = self.expect_punct(Punct.RPAREN, "')' to close the parameter list")
                if not self.is_punct(self.peek(), Punct.SEMI):
                    lens_tmp.append(self.parse_qubit_operand_into(flat_tmp))
                    while self.is_punct(self.peek(), Punct.COMMA):
                        _ = self.next()
                        lens_tmp.append(self.parse_qubit_operand_into(flat_tmp))
                _ = self.expect_punct(Punct.SEMI, "';' after gate operands", "separate operands with ',' and end with ';'")
                if len(ps_tmp) != np:
                    raise self.err("QM-E511", "gate '" + nm + "' takes " + String(np) + " parameter(s), got " + String(len(ps_tmp)), nt, self.usage(nm, code, user))
                var nops = len(lens_tmp)
                if nops != na:
                    raise self.err("QM-E512", "gate '" + nm + "' expects " + String(na) + " qubit operand(s), got " + String(nops), nt, self.usage(nm, code, user))
                var width = 1
                for o in lens_tmp:
                    if o > 1:
                        if width > 1 and o != width:
                            raise self.err("QM-E514", "register operands of different sizes (" + String(width) + " vs " + String(o) + ") cannot be broadcast", nt, "broadcast operands must have equal size, or index single qubits")
                        width = max(width, o)
                if width == 1:
                    for i in range(nops):
                        for j in range(i + 1, nops):
                            if flat_tmp[i] == flat_tmp[j]:
                                raise self.err("QM-E513", "gate '" + nm + "' uses qubit " + String(flat_tmp[i]) + " more than once", nt, "each operand of a gate must be a distinct qubit")
                    self.apply_base(code, -1, ps_tmp, flat_tmp, nt)
                else:
                    for b in range(width):
                        qs_tmp.clear()
                        var base = 0
                        for o in lens_tmp:
                            qs_tmp.append(flat_tmp[base + b] if o > 1 else flat_tmp[base])
                            base += o
                        for i in range(len(qs_tmp)):
                            for j in range(i + 1, len(qs_tmp)):
                                if qs_tmp[i] == qs_tmp[j]:
                                    raise self.err("QM-E513", "gate '" + nm + "' uses qubit " + String(qs_tmp[i]) + " more than once", nt, "each operand of a gate must be a distinct qubit")
                        self.apply_base(code, -1, ps_tmp, qs_tmp, nt)
            except e:
                swap(ps_tmp, self._ps)
                swap(flat_tmp, self._flat)
                swap(lens_tmp, self._lens)
                swap(qs_tmp, self._qs)
                raise e^
            swap(ps_tmp, self._ps)
            swap(flat_tmp, self._flat)
            swap(lens_tmp, self._lens)
            swap(qs_tmp, self._qs)
            return
        var ps = List[Param](capacity=np)
        if self.is_punct(self.peek(), Punct.LPAREN):
            _ = self.next()
            if not self.is_punct(self.peek(), Punct.RPAREN):
                ps.append(self.parse_gate_arg() if classical else self.parse_plain_arg())
                while self.is_punct(self.peek(), Punct.COMMA):
                    _ = self.next()
                    ps.append(self.parse_gate_arg() if classical else self.parse_plain_arg())
            _ = self.expect_punct(Punct.RPAREN, "')' to close the parameter list")
        var flat = List[Int](capacity=4)
        var lens = List[Int](capacity=4)
        if not self.is_punct(self.peek(), Punct.SEMI):
            lens.append(self.parse_qubit_operand_into(flat))
            while self.is_punct(self.peek(), Punct.COMMA):
                _ = self.next()
                lens.append(self.parse_qubit_operand_into(flat))
        _ = self.expect_punct(Punct.SEMI, "';' after gate operands", "separate operands with ',' and end with ';'")
        if len(ps) != np:
            raise self.err("QM-E511", "gate '" + nm + "' takes " + String(np) + " parameter(s), got " + String(len(ps)), nt, self.usage(nm, code, user))
        var nops = len(lens)
        if nops != na:
            raise self.err("QM-E512", "gate '" + nm + "' expects " + String(na) + " qubit operand(s), got " + String(nops), nt, self.usage(nm, code, user))
        var width = 1
        for o in lens:
            if o > 1:
                if width > 1 and o != width:
                    raise self.err("QM-E514", "register operands of different sizes (" + String(width) + " vs " + String(o) + ") cannot be broadcast", nt, "broadcast operands must have equal size, or index single qubits")
                width = max(width, o)
        var qs = List[Int](capacity=nops)
        for b in range(width):
            qs.clear()
            var base = 0
            for o in lens:
                qs.append(flat[base + b] if o > 1 else flat[base])
                base += o
            for i in range(len(qs)):
                for j in range(i + 1, len(qs)):
                    if qs[i] == qs[j]:
                        raise self.err("QM-E513", "gate '" + nm + "' uses qubit " + String(qs[i]) + " more than once", nt, "each operand of a gate must be a distinct qubit")
            self.apply_base(code, user, ps, qs, nt)

    def parse_gate_call(mut self) raises:
        var first = self.peek()
        var mods = List[Int]()  # 1 inv, 2 ctrl, 3 negctrl, 4 pow
        var margs = List[Int]()
        var mtoks = List[Token]()
        while True:
            var t = self.peek()
            if t.kind != TokenKind.IDENT:
                break
            var is_inv = self.is_word(t, "inv")
            var is_ctrl = self.is_word(t, "ctrl")
            var is_neg = self.is_word(t, "negctrl")
            var is_pow = self.is_word(t, "pow")
            if not (is_inv or is_ctrl or is_neg or is_pow):
                break
            # must be followed by '@' (possibly after (...))
            var save = self.pos
            _ = self.next()
            var arg = 1
            if self.is_punct(self.peek(), Punct.LPAREN):
                _ = self.next()
                var at = self.peek()
                if is_pow:
                    var x = self.parse_const_real("pow() exponent")
                    if x != floor(x):
                        raise self.err("QM-E550", "pow(" + String(x) + ") @ needs an integer exponent", at, "QUMO supports integer powers; use inv @ for -1")
                    if abs(x) >= 9007199254740992.0:
                        raise self.err("QM-E550", "pow(" + String(x) + ") @: past 2^53 the exponent is not exact", at, "reduce it first: x, h and cx repeat after 2 powers, s and sx after 4, t after 8")
                    arg = Int(x)
                elif is_inv:
                    raise self.err("QM-E550", "inv takes no argument", at, "write 'inv @ gate ...'")
                else:
                    arg = self.parse_const_int("number of controls")
                    if arg < 1:
                        raise self.err("QM-E550", "ctrl count must be >= 1", at, "write ctrl(2) @ x a, b, c;")
                    self.charge(arg, at)  # before the counts are summed
                _ = self.expect_punct(Punct.RPAREN, "')'")
            elif is_pow:
                raise self.err("QM-E550", "pow needs an exponent", self.peek(), "write 'pow(2) @ gate ...'")
            if not self.is_punct(self.peek(), Punct.AT):
                if is_pow and not self.is_punct(self.peek(), Punct.AT):
                    raise self.err("QM-E500", "expected '@' after modifier, found " + self.describe(self.peek()), self.peek(), "write 'pow(2) @ x q[0];'")
                self.pos = save
                break
            _ = self.next()
            mods.append(1 if is_inv else (2 if is_ctrl else (3 if is_neg else 4)))
            margs.append(arg)
            mtoks.append(t)
        var nt = self.expect_ident("gate name")
        var nm = self.text(nt)
        var code = 0
        var user = -1
        var gc = self.gate_table.get(nm)
        if gc:
            code = gc.value()
        else:
            var ug = self.user_gates.get(nm)
            if ug:
                user = ug.value()
            else:
                var sug = suggest_names(nm, self.known_gate_names())
                var hint = String("run 'qumo describe gates' for the gate set, or define it: gate " + escape_text(nm) + "(params) a, b { ... }")
                if len(sug) > 0:
                    hint = "did you mean " + _quote_list(sug) + "?"
                if nm == "measure" or nm == "reset":
                    hint = "'" + escape_text(nm) + "' cannot take modifiers"
                raise self.err("QM-E510", "unknown gate '" + nm + "'", nt, hint)
        var ps = List[Param]()
        if self.is_punct(self.peek(), Punct.LPAREN):
            _ = self.next()
            if not self.is_punct(self.peek(), Punct.RPAREN):
                var classical = self.program_mode or len(self.const_exprs) > 0 or len(self.scopes) > 0
                ps.append(self.parse_gate_arg() if classical else self.parse_plain_arg())
                while self.is_punct(self.peek(), Punct.COMMA):
                    _ = self.next()
                    ps.append(self.parse_gate_arg() if classical else self.parse_plain_arg())
            _ = self.expect_punct(Punct.RPAREN, "')' to close the parameter list")
        var flat = List[Int](capacity=4)
        var lens = List[Int](capacity=4)
        if not self.is_punct(self.peek(), Punct.SEMI):
            lens.append(self.parse_qubit_operand_into(flat))
            while self.is_punct(self.peek(), Punct.COMMA):
                _ = self.next()
                lens.append(self.parse_qubit_operand_into(flat))
        _ = self.expect_punct(Punct.SEMI, "';' after gate operands", "separate operands with ',' and end with ';'")
        # signature checks
        var np: Int
        var na: Int
        if user >= 0:
            np = len(self.gates[user].pnames)
            na = len(self.gates[user].qnames)
        elif code < 0:
            np = _special_nparams(code)
            na = _special_arity(code)
        else:
            np = op_num_params(code)
            na = op_arity(code)
        if len(ps) != np:
            raise self.err("QM-E511", "gate '" + nm + "' takes " + String(np) + " parameter(s), got " + String(len(ps)), nt, self.usage(nm, code, user))
        var nctrl = 0
        for i in range(len(mods)):
            if mods[i] == 2 or mods[i] == 3:
                nctrl += margs[i]
        var nops = len(lens)
        if nops != na + nctrl:
            var extra = String("")
            if nctrl > 0:
                extra = " (" + String(nctrl) + " control(s) + " + String(na) + " target(s))"
            var uh = self.usage(nm, code, user)
            if nctrl > 0:
                uh += " The modifiers add " + String(nctrl) + " leading control qubit(s): list controls first, then the targets"
            raise self.err("QM-E512", "gate '" + nm + "' expects " + String(na + nctrl) + " qubit operand(s)" + extra + ", got " + String(nops), nt, uh)
        # broadcasting
        var width = 1
        for o in lens:
            if o > 1:
                if width > 1 and o != width:
                    raise self.err("QM-E514", "register operands of different sizes (" + String(width) + " vs " + String(o) + ") cannot be broadcast", nt, "broadcast operands must have equal size, or index single qubits")
                width = max(width, o)
        var qs = List[Int](capacity=nops)
        for b in range(width):
            qs.clear()
            var base = 0
            for o in lens:
                qs.append(flat[base + b] if o > 1 else flat[base])
                base += o
            for i in range(len(qs)):
                for j in range(i + 1, len(qs)):
                    if qs[i] == qs[j]:
                        raise self.err("QM-E513", "gate '" + nm + "' uses qubit " + String(qs[i]) + " more than once", nt, "each operand of a gate must be a distinct qubit")
            if len(mods) == 0:
                self.apply_base(code, user, ps, qs, nt)
            else:
                self.apply_modified(code, user, ps, qs, mods, margs, mtoks, nctrl, nt)
        _ = first

    def usage(self, nm: String, code: Int, user: Int) -> String:
        var np: Int
        var na: Int
        if user >= 0:
            np = len(self.gates[user].pnames)
            na = len(self.gates[user].qnames)
        elif code < 0:
            np = _special_nparams(code)
            na = _special_arity(code)
        else:
            np = op_num_params(code)
            na = op_arity(code)
        var s = "usage: " + escape_text(nm)
        if np > 0:
            s += "("
            for i in range(np):
                if i > 0:
                    s += ", "
                s += "p" + String(i)
            s += ")"
        for i in range(na):
            s += " q[" + String(i) + "]" if i == 0 else ", q[" + String(i) + "]"
        s += ";"
        if code == Op.CX or code == Op.CY or code == Op.CH or code == Op.CRX or code == Op.CRY or code == Op.CRZ or code == Op.CP:
            s += " (control first, then target)"
        return s^

    def apply_base(mut self, code: Int, user: Int, ps: List[Param], qs: List[Int], t: Token) raises:
        if user >= 0:
            self.expand_user_gate(user, ps, qs, t)
            return
        if code >= 0:
            var q0 = qs[0] if len(qs) > 0 else -1
            var q1 = qs[1] if len(qs) > 1 else -1
            var q2 = qs[2] if len(qs) > 2 else -1
            var p0 = ps[0] if len(ps) > 0 else Param(0.0)
            var p1 = ps[1] if len(ps) > 1 else Param(0.0)
            var p2 = ps[2] if len(ps) > 2 else Param(0.0)
            self.emit(Instruction.make(code, q0, q1, q2, p0, p1, p2))
            return
        if code == SpecialGate.GPHASE:
            var v = self.need_const(ps[0], t, "gphase angle")
            self.add_phase(v)
            return
        if code == SpecialGate.U2 or code == SpecialGate.U3:
            var th = Param(pi / 2) if code == SpecialGate.U2 else ps[0]
            var ph = ps[0] if code == SpecialGate.U2 else ps[1]
            var la = ps[1] if code == SpecialGate.U2 else ps[2]
            # Qiskit semantics: u3 == U, u2(phi, lambda) == U(pi/2, phi, lambda)
            # exactly (no implicit global phase), matching qiskit.qasm2/qasm3.
            self.emit(Instruction.make(Op.U, qs[0], -1, -1, th, ph, la))
            return
        # controlled specials: build sub-circuit and use the Controlled functor
        var c = qs[0]
        var tq = qs[1]
        self.push_target()
        if code == SpecialGate.CSX:
            self.emit(Instruction.make(Op.SX, tq))
        else:
            self.emit(Instruction.make(Op.U, tq, -1, -1, ps[0], ps[1], ps[2]))
        var sub = self.pop_target()
        var ctl: Circuit
        try:
            ctl = sub.controlled(c)
        except e:
            raise self.relocate(String(e), t)
        if code == SpecialGate.CU:
            self.emit(Instruction.make(Op.P, c, -1, -1, ps[3]))
        self.compose_sub(ctl)

    def apply_modified(mut self, code: Int, user: Int, ps: List[Param], qs: List[Int],
                       mods: List[Int], margs: List[Int], mtoks: List[Token], nctrl: Int, t: Token) raises:
        var base = List[Int]()
        for i in range(nctrl, len(qs)):
            base.append(qs[i])
        self.push_target()
        self.apply_base(code, user, ps, base, t)
        var sub = self.pop_target()
        var ci = nctrl
        var m = len(mods) - 1
        while m >= 0:
            var kind = mods[m]
            try:
                if kind == 1:
                    sub = sub.inverse()
                elif kind == 4:
                    sub = self.power_of(sub, margs[m], mtoks[m])
                else:
                    var k = margs[m]
                    var before = sub.copy()
                    var fallback = False
                    try:
                        for j in range(ci - k, ci):
                            var cq = qs[j]
                            var ctl = sub.controlled(cq)
                            if kind == 3:
                                var w = sub.empty_like()
                                w.num_qubits = ctl.num_qubits
                                w.global_phase = 0.0
                                w.x(cq)
                                w.compose(ctl)
                                w.x(cq)
                                sub = w^
                            else:
                                sub = ctl^
                    except e:
                        if not String(e).startswith("QM-E202"):
                            raise e^
                        fallback = True
                    if fallback:
                        # past what Circuit.controlled covers: full synthesis,
                        # borrowing every qubit outside this gate as dirty
                        var ctrls = List[Int]()
                        for j in range(ci - k, ci):
                            ctrls.append(qs[j])
                        var mc = controlled_by(before, ctrls, self.idle_qubits(qs))
                        if kind == 3:
                            var w = before.empty_like()
                            w.num_qubits = mc.num_qubits
                            w.global_phase = 0.0
                            for q in ctrls:
                                w.x(q)
                            w.compose(mc)
                            for q in ctrls:
                                w.x(q)
                            sub = w^
                        else:
                            sub = mc^
                    ci -= k
            except e:
                raise self.relocate(String(e), mtoks[m])
            m -= 1
        self.compose_sub(sub)

    def power_of(mut self, sub: Circuit, k: Int, t: Token) raises -> Circuit:
        """`sub^k`. One gate of known period p repeats at most p times: an exponent
        past p folds to k mod p, so `pow(2^53 - 1) @ x` is one x and `pow(4) @ h` no
        gate, while `pow(2) @ h` stays two. Anything else repeats in full, paid for
        before it is built."""
        var e = k
        if len(sub.ops) == 1 and sub.global_phase == 0.0:
            var p = op_period(sub.ops[0].kind)
            if p > 0 and abs(e) > p:
                var r = abs(e) % p
                e = r if e > 0 else -r
        var n = len(sub.ops)
        if n > 0:
            if abs(e) > (self.room - self.spent) // n:
                raise self.over_budget(t)
            self.spent += abs(e) * n
        return sub.power(e)

    def add_expr(mut self, e: CExpr) raises -> Int:
        """`Program.add_expr`, paying for the nodes: an unrolled loop keeps a copy per pass."""
        self.charge(len(e.nodes), self.peek())
        return self.prog.add_expr(e)

    def idle_qubits(self, qs: List[Int]) -> List[Int]:
        """Declared qubits other than `qs` (available as dirty ancillas)."""
        var out = List[Int]()
        for q in range(self.circs[0].num_qubits):
            var used = False
            for u in qs:
                used = used or u == q
            if not used:
                out.append(q)
        return out^

    def expand_user_gate(mut self, gi: Int, ps: List[Param], qs: List[Int], t: Token) raises:
        if self.depth >= _MAX_GATE_DEPTH:
            raise self.err("QM-E551", "gate expansion deeper than " + String(_MAX_GATE_DEPTH) + " (recursive gate definition?)", t, "gates must not call themselves")
        var body_start = self.gates[gi].body_start
        var body_end = self.gates[gi].body_end
        var sc = Scope(True)
        sc.names = self.gates[gi].pnames.copy()
        sc.values = ps.copy()
        sc.qnames = self.gates[gi].qnames.copy()
        sc.qubits = qs.copy()
        self.scopes.append(sc^)
        self.call_names.append(self.gates[gi].name)
        self.call_lines.append(t.line)
        var saved = self.pos
        self.pos = body_start
        self.depth += 1
        while self.pos < body_end:
            self.parse_statement()
        self.depth -= 1
        self.pos = saved
        _ = self.scopes.pop()
        _ = self.call_names.pop()
        _ = self.call_lines.pop()

    # ------------------------------------------------------------ program mode
    def ops_end(self) -> Int:
        return len(self.circs[0].ops)

    def push_scope(mut self):
        if self.program_mode:
            self.scope_marks.append(len(self.names))

    def pop_scope(mut self):
        if not self.program_mode:
            return
        var m = self.scope_marks.pop()
        while len(self.names) > m:
            var old = self.names.pop()
            if old.kind == NameKind.CONST and old.index == len(self.const_vals) - 1:
                _ = self.const_vals.pop()

    def find_name(self, nm: String) -> Int:
        """Index in `names` of the innermost declaration of `nm`, or -1."""
        var i = len(self.names) - 1
        while i >= 0:
            if self.names[i].name == nm:
                return i
            i -= 1
        return -1

    def find_var(self, nm: String) -> Int:
        """Id of the variable `nm` names here, or -1."""
        var k = self.find_name(nm)
        if k >= 0 and self.names[k].kind == NameKind.VAR:
            return self.names[k].index
        return -1

    def find_register(self, nm: String) -> Optional[Int]:
        """The register `nm` names here: a name of a program scope hides the
        registers of the global scope."""
        if self.program_mode and self.depth == 0:
            var k = self.find_name(nm)
            if k >= 0:
                if self.names[k].kind == NameKind.REG:
                    return self.names[k].index
                return None
        return self.reg_index.get(nm)

    def is_loop_name(self, nm: String) -> Bool:
        for l in self.loop_names:
            if l.name == nm:
                return True
        return False

    def declare_var(mut self, nm: String, ty: CType, is_output: Bool) -> Int:
        var v = self.prog.add_var(nm, ty, is_output)
        self.names.append(_Name(nm, NameKind.VAR, v))
        return v

    def prescan(mut self):
        """Names assigned after their declaration. A declaration with a constant
        initializer that is never reassigned still folds, so `int i = 2; h q[i];`
        parses as it does for a Circuit."""
        for i in range(1, len(self.toks) - 1):
            var t = self.toks[i]
            var n = self.toks[i + 1]
            if t.kind != TokenKind.IDENT or not (self.is_punct(n, Punct.EQ) or self.is_punct(n, Punct.OPASSIGN)):
                continue
            var prev = self.toks[i - 1]
            var declared = prev.kind == TokenKind.IDENT and not self.is_word(prev, "else")
            if self.is_punct(prev, Punct.RBRACK):
                # `int[8] x = 1;` declares; `for int i in [0:2] x = 1;` does not
                var k = i - 2
                var open = 1
                while k > 0 and open > 0:
                    if self.is_punct(self.toks[k], Punct.RBRACK):
                        open += 1
                    elif self.is_punct(self.toks[k], Punct.LBRACK):
                        open -= 1
                    k -= 1
                declared = k >= 0 and not self.is_word(self.toks[k], "in")
            if not declared:
                self.reassigned[self.text(t)] = True

    def parse_ctype(mut self, allow_bare_angle: Bool) raises -> CType:
        """A classical type with its designator (QM-E582 when not representable)."""
        var tt = self.expect_ident("a type")
        var nm = self.text(tt)
        var has = False
        var width = 0
        var wt = self.peek()
        if self.is_punct(wt, Punct.LBRACK):
            _ = self.next()
            wt = self.peek()
            width = self.parse_const_int("type width")
            _ = self.expect_punct(Punct.RBRACK, "']'")
            has = True
        if nm == "bool":
            if has:
                raise self.err("QM-E582", "bool takes no width", wt, "write 'bool b;'")
            return bool_type()
        if nm == "float":
            if has and width != 64:
                raise self.err("QM-E582", "float[" + String(width) + "] is not supported: QUMO floats are binary64", wt, "write 'float x;' or 'float[64] x;'")
            return float_type(not has)
        if nm != "int" and nm != "uint" and nm != "angle" and nm != "bit":
            raise self.err("QM-E504", "type '" + nm + "' is not supported in a Program", tt, "use bit, bool, int, uint, float or angle[n]")
        if has and (width < 1 or width > 64):
            raise self.err("QM-E582", "width " + String(width) + " is outside 1..64", wt, "use a width from 1 to 64")
        if nm == "angle":
            if not has and not allow_bare_angle:
                raise self.err("QM-E582", "a mutable angle needs a width", tt, "write 'angle[20] a;', or 'const angle a = pi/2;'")
            return angle_type(width if has else 64)
        if nm == "bit":
            return bit_type(width if has else 1)
        if nm == "int":
            return int_type(width if has else 64, not has)
        return uint_type(width if has else 64, not has)

    def rel(mut self, op: Int, a: CExpr, b: CExpr, t: Token) raises -> CExpr:
        try:
            return ce_binary(op, a, b)
        except e:
            raise self.relocate(String(e), t)

    def cast_at(self, e: CExpr, ty: CType, t: Token) raises -> CExpr:
        try:
            return ce_cast(e, ty)
        except err:
            raise self.relocate(String(err), t)

    def note_truncation(mut self, t: Token):
        self.truncations.append(t)

    def warn_truncations(mut self):
        """QM-W055 for each integer division that lost a remainder in a constant that
        is used as an angle or a float. OPENQASM 2 has no such division."""
        if self.openqasm3 and not self.shadow:
            for i in range(len(self.truncations)):
                var t = self.truncations[i]
                if t.start not in self.warned:
                    self.warned[t.start] = True
                    self.warn("QM-W055", "this integer division drops a remainder, and the result is used as an angle, a float or an exponent", t, "write it in floats, such as 3.0 / 4, to keep the fraction")
        if not self.shadow:
            self.truncations.clear()

    def note_real_division(mut self, begin: Int, t: Token, value: Param):
        """A literal-only gate argument keeps real arithmetic. QM-W055 when OpenQASM 3
        would read it otherwise: `rz(3/4*pi)` is 3 pi / 4 here, 0 there, and
        `rz(-7 % 2)` is 1 here, -1 there."""
        if not self.saw_division or not self.openqasm3:
            return
        self.saw_division = False
        var stop = self.pos
        self.pos = begin
        self.shadow = True
        var nest = self.nest
        var differs = False
        try:
            var e = self.parse_cexpr()
            if e.is_const() and not value.is_symbolic():
                var table = _const_radians(e)
                differs = abs(table - value.offset) > 1e-12 * max(1.0, abs(value.offset))
        except:
            self.truncations.clear()
            self.nest = nest
        self.shadow = False
        self.pos = stop
        if (differs or len(self.truncations) > 0) and t.start not in self.warned:
            self.warned[t.start] = True
            self.warn("QM-W055", "this argument keeps real arithmetic here, and the OpenQASM 3 specification and Qiskit read it as integers", t, "write it in floats, such as 3.0 / 4, so that every tool reads the same value")
        self.truncations.clear()

    def check_finite_constant(self, v: Float64, t: Token) raises:
        """A Circuit has nowhere to report NaN later: it would run on as a NaN state.
        A program checks its angles when it runs (QM-E482)."""
        if not self.program_mode and (isnan(v) or isinf(v)):
            raise self.err("QM-E533", "this constant is not a finite number", t, "check the expression: the square root of a negative, the logarithm of 0, or an overflow")

    def check_finite_param(self, p: Param, t: Token) raises:
        self.check_finite_constant(p.offset, t)
        if p.is_symbolic():
            self.check_finite_constant(p.coeff, t)

    def parse_cexpr(mut self) raises -> CExpr:
        """An expression evaluated at run time, in OpenQASM precedence; typing and
        casts come from qumo.ir.classical. `parse_expr` remains the constant path."""
        if self.cexpr_open:
            return self.parse_c_or()
        self.truncations.clear()
        self.cexpr_open = True
        var e: CExpr
        try:
            e = self.parse_c_or()
        except err:
            self.cexpr_open = False
            raise err^
        self.cexpr_open = False
        if e.ty().tag == CTypeKind.FLOAT:
            self.warn_truncations()
        return e^

    def parse_c_or(mut self) raises -> CExpr:
        var a = self.parse_c_and()
        while self.is_punct(self.peek(), Punct.OROR):
            var t = self.next()
            var b = self.parse_c_and()
            try:
                a = ce_logical(False, a, b)
            except e:
                raise self.relocate(String(e), t)
        return a^

    def parse_c_and(mut self) raises -> CExpr:
        var a = self.parse_c_bor()
        while self.is_punct(self.peek(), Punct.ANDAND):
            var t = self.next()
            var b = self.parse_c_bor()
            try:
                a = ce_logical(True, a, b)
            except e:
                raise self.relocate(String(e), t)
        return a^

    def parse_c_bor(mut self) raises -> CExpr:
        var a = self.parse_c_xor()
        while self.is_punct(self.peek(), Punct.PIPE):
            var t = self.next()
            a = self.rel(CNodeOp.OR, a, self.parse_c_xor(), t)
        return a^

    def parse_c_xor(mut self) raises -> CExpr:
        var a = self.parse_c_band()
        # in an OpenQASM 2 file `^` is the power operator, taken by parse_c_power
        while self.version != 2 and self.is_punct(self.peek(), Punct.CARET):
            var t = self.next()
            a = self.rel(CNodeOp.XOR, a, self.parse_c_band(), t)
        return a^

    def parse_c_band(mut self) raises -> CExpr:
        var a = self.parse_c_eq()
        while self.is_punct(self.peek(), Punct.AMP):
            var t = self.next()
            a = self.rel(CNodeOp.AND, a, self.parse_c_eq(), t)
        return a^

    def parse_c_eq(mut self) raises -> CExpr:
        var a = self.parse_c_rel()
        while True:
            var t = self.peek()
            if self.is_punct(t, Punct.EQEQ):
                _ = self.next()
                a = self.rel(CNodeOp.EQ, a, self.parse_c_rel(), t)
            elif self.is_punct(t, Punct.NEQ):
                _ = self.next()
                a = self.rel(CNodeOp.NE, a, self.parse_c_rel(), t)
            else:
                return a^

    def parse_c_rel(mut self) raises -> CExpr:
        var a = self.parse_c_shift()
        while True:
            var t = self.peek()
            var op = -1
            if self.is_punct(t, Punct.LT): op = CNodeOp.LT
            elif self.is_punct(t, Punct.LE): op = CNodeOp.LE
            elif self.is_punct(t, Punct.GT): op = CNodeOp.GT
            elif self.is_punct(t, Punct.GE): op = CNodeOp.GE
            if op < 0:
                return a^
            _ = self.next()
            a = self.rel(op, a, self.parse_c_shift(), t)

    def parse_c_shift(mut self) raises -> CExpr:
        var a = self.parse_c_add()
        while True:
            var t = self.peek()
            if self.is_punct(t, Punct.SHL):
                _ = self.next()
                a = self.rel(CNodeOp.SHL, a, self.parse_c_add(), t)
            elif self.is_punct(t, Punct.SHR):
                _ = self.next()
                a = self.rel(CNodeOp.SHR, a, self.parse_c_add(), t)
            else:
                return a^

    def parse_c_add(mut self) raises -> CExpr:
        var a = self.parse_c_mul()
        while True:
            var t = self.peek()
            if self.is_punct(t, Punct.PLUS):
                _ = self.next()
                a = self.rel(CNodeOp.ADD, a, self.parse_c_mul(), t)
            elif self.is_punct(t, Punct.MINUS):
                _ = self.next()
                a = self.rel(CNodeOp.SUB, a, self.parse_c_mul(), t)
            else:
                return a^

    def parse_c_mul(mut self) raises -> CExpr:
        var a = self.parse_c_unary()
        while True:
            var t = self.peek()
            var op = -1
            if self.is_punct(t, Punct.STAR): op = CNodeOp.MUL
            elif self.is_punct(t, Punct.SLASH): op = CNodeOp.DIV
            elif self.is_punct(t, Punct.PERCENT): op = CNodeOp.MOD
            if op < 0:
                return a^
            _ = self.next()
            var b = self.parse_c_unary()
            if op == CNodeOp.DIV and truncates(a, b):
                self.note_truncation(t)
            a = self.rel(op, a, b, t)

    def parse_c_unary(mut self) raises -> CExpr:
        var t = self.peek()
        if self.is_punct(t, Punct.MINUS) or self.is_punct(t, Punct.PLUS) or self.is_punct(t, Punct.BANG) or self.is_punct(t, Punct.TILDE):
            _ = self.next()
            self.enter(t)
            try:
                var v = self.parse_c_unary()
                self.nest -= 1
                if self.is_punct(t, Punct.MINUS):
                    return ce_neg(v)
                if self.is_punct(t, Punct.BANG):
                    return ce_lnot(v)
                if self.is_punct(t, Punct.TILDE):
                    return ce_bnot(v)
                return v^
            except e:
                raise self.relocate(String(e), t)
        var a = self.parse_c_atom()
        var p = self.peek()
        if self.is_punct(p, Punct.POW) or (self.version == 2 and self.is_punct(p, Punct.CARET)):
            _ = self.next()
            self.enter(p)
            var b = self.parse_c_unary()
            self.nest -= 1
            return self.rel(CNodeOp.POW, a, b, p)
        return a^

    def parse_c_literal(mut self, t: Token) raises -> CExpr:
        """An integer token, exact up to 2^64 (the token's float is not)."""
        var v: UInt64 = 0
        var digits = self.src.as_bytes()
        for i in range(t.start, t.end):
            var d = Int(digits[i])
            if d == 0x5F:
                continue
            var nv = v * 10 + UInt64(d - 0x30)
            if nv / 10 != v:
                return CExpr.literal_float(t.num)  # past 64 bits it goes on as a float
            v = nv
        if v >= UInt64(1) << 63:
            return CExpr.literal_uint(Int(v))
        return CExpr.literal_int(Int(v))

    def parse_c_atom(mut self) raises -> CExpr:
        var t = self.peek()
        if t.kind == TokenKind.INT:
            _ = self.next()
            return self.parse_c_literal(t)
        if t.kind == TokenKind.FLOAT:
            _ = self.next()
            return CExpr.literal_float(t.num)
        if t.kind == TokenKind.STRING:
            _ = self.next()
            var bs = self.src.as_bytes()
            var v = 0
            var n = t.end - t.start
            if n < 1 or n > 64:
                raise self.err("QM-E582", "a bit literal has 1 to 64 bits", t, "write \"0101\"")
            for i in range(t.start, t.end):
                if Int(bs[i]) != 0x30 and Int(bs[i]) != 0x31:
                    raise self.err("QM-E500", "a bit literal holds only 0 and 1", t, "write \"0101\"")
                v = (v << 1) | (Int(bs[i]) - 0x30)
            return CExpr.typed_const(bit_type(n), v)
        if self.is_punct(t, Punct.LPAREN):
            _ = self.next()
            self.enter(t)
            var e = self.parse_cexpr()
            self.nest -= 1
            _ = self.expect_punct(Punct.RPAREN, "')'")
            return e^
        if t.kind != TokenKind.IDENT:
            raise self.err("QM-E500", "expected an expression, found " + self.describe(t), t, "expressions read variables, bits, numbers and casts")
        var nm = self.text(t)
        var nx = self.peek(1)
        if (nm == "int" or nm == "uint" or nm == "float" or nm == "angle" or nm == "bool" or nm == "bit") and (self.is_punct(nx, Punct.LPAREN) or self.is_punct(nx, Punct.LBRACK)):
            var ty = self.parse_ctype(True)
            _ = self.expect_punct(Punct.LPAREN, "'(' after the type")
            self.enter(t)
            var e = self.parse_cexpr()
            self.nest -= 1
            _ = self.expect_punct(Punct.RPAREN, "')'")
            try:
                return ce_explicit_cast(e, ty)
            except err:
                raise self.relocate(String(err), t)
        if self.is_punct(nx, Punct.LPAREN):
            return self.parse_c_call(t)
        _ = self.next()
        if nm == "pi" or nm == "π":
            return CExpr.literal_float(pi)
        if nm == "tau" or nm == "τ":
            return CExpr.literal_float(2.0 * pi)
        if nm == "euler" or nm == "ℇ":
            return CExpr.literal_float(2.718281828459045)
        if nm == "true":
            return CExpr.literal_bool(True)
        if nm == "false":
            return CExpr.literal_bool(False)
        var k = self.find_name(nm) if self.program_mode and self.depth == 0 else -1
        if k >= 0:
            ref e = self.names[k]
            if e.kind == NameKind.VAR:
                ref cv = self.prog.vars[e.index]
                return CExpr.variable(cv.store, cv.ty)
            if e.kind == NameKind.CONST:
                return self.const_vals[e.index].copy()
            self.pos -= 1
            return self.parse_c_bits(t)
        var s = len(self.scopes) - 1
        while s >= 0:
            for i in range(len(self.scopes[s].names)):
                if self.scopes[s].names[i] == nm:
                    if len(self.scopes[s].exprs) > i:
                        return self.scopes[s].exprs[i].copy()
                    var q = self.scopes[s].values[i]
                    if q.is_symbolic():
                        return self.param_expr(q, t)
                    if not self.scopes[s].closed and q.offset == floor(q.offset) and abs(q.offset) < 9e15:
                        return CExpr.literal_int(Int(q.offset))
                    return CExpr.literal_float(q.offset)  # a gate parameter is an angle
            if self.scopes[s].closed:
                break
            s -= 1
        var ce = self.const_exprs.get(nm)
        if ce:
            return ce.value().copy()
        var ip = self.inputs.get(nm)
        if ip:
            var it = self.input_types.get(nm)
            if it:
                return self.cast_at(CExpr.input(ip.value()), it.value(), t)
            return CExpr.input(ip.value())
        var cp = self.consts.get(nm)
        if cp:
            if cp.value().is_symbolic():
                return self.param_expr(cp.value(), t)
            return CExpr.literal_float(cp.value().offset)
        if nm in self.int_vars:
            raise self.err("QM-E504", "reading '" + nm + "' in an expression needs a value at run time", t, "parse with parse_qasm_program or load_any")
        var ri = self.reg_index.get(nm)
        if ri:
            if self.regs[ri.value()].is_qubit:
                raise self.err("QM-E520", "'" + nm + "' is a qubit register, not a classical value", t, "measure it into a bit register first")
            self.pos -= 1
            return self.parse_c_bits(t)
        _ = self.lookup_value(t)  # raises the undeclared-identifier error
        return CExpr.literal_int(0)

    def param_expr(self, p: Param, t: Token) raises -> CExpr:
        """coeff * input + offset, which `affine` reads back as the same `Param`."""
        try:
            return ce_binary(CNodeOp.ADD, ce_binary(CNodeOp.MUL, CExpr.input(p.index), CExpr.literal_float(p.coeff)), CExpr.literal_float(p.offset))
        except e:
            raise self.relocate(String(e), t)

    def parse_c_bits(mut self, t: Token) raises -> CExpr:
        var bits = self.parse_bit_operand()
        for i in range(1, len(bits)):
            if bits[i] != bits[0] + i:
                raise self.err("QM-E504", "an expression reads consecutive ascending bits", t, "read the bits one by one")
        return CExpr.bits(bits[0], len(bits))

    def parse_c_call(mut self, f: Token) raises -> CExpr:
        var nm = self.text(f)
        _ = self.next()
        _ = self.expect_punct(Punct.LPAREN, "'('")
        self.enter(f)
        var args = List[CExpr]()
        if not self.is_punct(self.peek(), Punct.RPAREN):
            args.append(self.parse_cexpr())
            while self.is_punct(self.peek(), Punct.COMMA):
                _ = self.next()
                args.append(self.parse_cexpr())
        self.nest -= 1
        _ = self.expect_punct(Punct.RPAREN, "')'")
        var func = -1
        if nm == "sin": func = CFunc.SIN
        elif nm == "cos": func = CFunc.COS
        elif nm == "tan": func = CFunc.TAN
        elif nm == "arcsin" or nm == "asin": func = CFunc.ASIN
        elif nm == "arccos" or nm == "acos": func = CFunc.ACOS
        elif nm == "arctan" or nm == "atan": func = CFunc.ATAN
        elif nm == "exp": func = CFunc.EXP
        elif nm == "ln" or nm == "log": func = CFunc.LOG
        elif nm == "sqrt": func = CFunc.SQRT
        elif nm == "abs": func = CFunc.ABS
        elif nm == "floor": func = CFunc.FLOOR
        elif nm == "ceiling" or nm == "ceil": func = CFunc.CEIL
        elif nm == "popcount": func = CFunc.POPCOUNT
        try:
            if nm == "mod" and len(args) == 2:
                return ce_function(CFunc.MOD, args[0], args[1].copy())
            if nm == "pow" and len(args) == 2:
                return ce_binary(CNodeOp.POW, args[0], args[1])
            if func >= 0 and len(args) == 1:
                return ce_function(func, args[0])
        except e:
            raise self.relocate(String(e), f)
        raise self.err("QM-E534", "unknown function '" + nm + "' or wrong number of arguments (" + String(len(args)) + ")", f, "supported: sin cos tan arcsin arccos arctan exp log sqrt abs floor ceiling popcount (1 arg), pow mod (2 args)")

    def parse_decl_program(mut self, is_const: Bool, is_output: Bool) raises:
        var tt = self.peek()
        if self.is_word(tt, "bit") or self.is_word(tt, "qubit"):
            raise self.err("QM-E504", "'const' registers are not supported", tt, "declare 'bit[n] c;' without const")
        var ty = self.parse_ctype(is_const)
        var nt = self.expect_ident("variable name")
        self.check_new_name(nt)
        var nm = self.text(nt)
        if not self.is_punct(self.peek(), Punct.EQ):
            _ = self.expect_punct(Punct.SEMI, "';'")
            if is_const:
                raise self.err("QM-E584", "a const needs a value", nt, "write 'const int x = 3;'")
            _ = self.declare_var(nm, ty, is_output)
            return
        var eq = self.next()
        if self.is_word(self.peek(), "measure"):
            raise self.err("QM-E504", "only bit registers take a measurement directly", self.peek(), "measure into a bit register, then assign")
        var e = self.parse_cexpr()
        _ = self.expect_punct(Punct.SEMI, "';'")
        if ty.tag == CTypeKind.FLOAT or ty.tag == CTypeKind.ANGLE:
            self.warn_truncations()
        var value = self.cast_at(e, ty, eq)
        if value.is_const() and not is_output and (is_const or nm not in self.reassigned):
            if len(self.scope_marks) > 0:
                self.names.append(_Name(nm, NameKind.CONST, len(self.const_vals)))
                self.const_vals.append(value^)
            else:
                self.consts[nm] = Param(_const_radians(value))
                self.const_exprs[nm] = value^
            return
        if is_const and not value.is_const():
            raise self.err("QM-E584", "'" + nm + "' is const but its value is only known at run time", nt, "drop 'const'")
        var v = self.declare_var(nm, ty, is_output)
        self.tb.assign(v, self.add_expr(value), self.ops_end(), nt.line)

    def parse_var_assign(mut self) raises:
        """`x = e;`, `x += e;`."""
        var t = self.next()
        var v = self.find_var(self.text(t))
        var op = self.peek()
        if not (self.is_punct(op, Punct.EQ) or self.is_punct(op, Punct.OPASSIGN)):
            raise self.err("QM-E500", "expected '=' after variable '" + self.text(t) + "', found " + self.describe(op), op, "write 'x = 1;'")
        _ = self.next()
        if self.is_word(self.peek(), "measure"):
            raise self.err("QM-E504", "only bit registers take a measurement directly", self.peek(), "measure into a bit register, then assign")
        var ty = self.prog.vars[v].ty
        var store = self.prog.vars[v].store
        var e = self.parse_cexpr()
        _ = self.expect_punct(Punct.SEMI, "';'")
        if ty.tag == CTypeKind.FLOAT or ty.tag == CTypeKind.ANGLE:
            self.warn_truncations()
        if self.is_punct(op, Punct.OPASSIGN):
            e = self.compound(op, CExpr.variable(store, ty), e)
        self.tb.assign(v, self.add_expr(self.cast_at(e, ty, op)), self.ops_end(), t.line)

    def compound(mut self, op: Token, a: CExpr, b: CExpr) raises -> CExpr:
        """The value of `a op= b`."""
        var txt = self.text(op)
        var code = CNodeOp.ADD
        if txt == "-=": code = CNodeOp.SUB
        elif txt == "*=": code = CNodeOp.MUL
        elif txt == "/=": code = CNodeOp.DIV
        elif txt == "%=": code = CNodeOp.MOD
        elif txt == "**=": code = CNodeOp.POW
        elif txt == "&=": code = CNodeOp.AND
        elif txt == "|=": code = CNodeOp.OR
        elif txt == "^=": code = CNodeOp.XOR
        elif txt == "<<=": code = CNodeOp.SHL
        elif txt == ">>=": code = CNodeOp.SHR
        return self.rel(code, a, b, op)

    def parse_bit_assign(mut self, ct: Token, cs: List[Int]) raises:
        """`c[0] = e;`, `c = e;`, `c ^= e;` for the bits parsed into `cs`."""
        var op = self.next()
        for i in range(1, len(cs)):
            if cs[i] != cs[0] + i:
                raise self.err("QM-E504", "an assignment writes consecutive ascending bits", ct, "assign the bits one by one")
        var e = self.parse_cexpr()
        _ = self.expect_punct(Punct.SEMI, "';'")
        if self.is_punct(op, Punct.OPASSIGN):
            e = self.compound(op, CExpr.bits(cs[0], len(cs)), e)
        self.assign_bits(cs[0], len(cs), self.text(ct), e, op)

    def assign_bits(mut self, first: Int, width: Int, nm: String, e: CExpr, t: Token) raises:
        var v = -1
        for i in range(len(self.prog.vars)):
            ref cv = self.prog.vars[i]
            if cv.ty.tag == CTypeKind.BIT and cv.store == first and cv.ty.width == width:
                v = i
        if v < 0:
            v = self.prog.add_bit_var(nm + "[" + String(first) + "]", first, width)
        self.tb.assign(v, self.add_expr(self.cast_at(e, bit_type(width), t)), self.ops_end(), t.line)

    def parse_if_region(mut self, it: Token) raises:
        self.forbid_in_gate(it)
        _ = self.expect_punct(Punct.LPAREN, "'(' after if")
        var e = self.parse_cexpr()
        _ = self.expect_punct(Punct.RPAREN, "')' to close the condition")
        self.tb.begin(StmtKind.IF, self.add_expr(self.cast_at(e, bool_type(), it)), -1, self.ops_end(), it.line)
        if self.pragma_if:
            self.pragma_if = False
            self.parse_pragma_body(it)
        else:
            self.parse_statement()
        if self.is_word(self.peek(), "else"):
            var et = self.next()
            self.tb.else_(self.ops_end(), et.line)
            self.parse_statement()
        self.tb.end(self.ops_end(), it.line)

    def parse_while(mut self) raises:
        var wt = self.next()
        _ = self.expect_punct(Punct.LPAREN, "'(' after while")
        var e = self.parse_cexpr()
        _ = self.expect_punct(Punct.RPAREN, "')' to close the condition")
        self.tb.begin(StmtKind.WHILE, self.add_expr(self.cast_at(e, bool_type(), wt)), -1, self.ops_end(), wt.line)
        self.parse_statement()
        self.tb.end(self.ops_end(), wt.line)

    def body_has_jump(mut self) raises -> Bool:
        """Does the statement at self.pos hold a break or continue of its own
        loop? Inner loops take theirs, and `case 0 { } break;` closes a case."""
        var save = self.pos
        var start = self.pos
        self.skip_statement()
        var stop = self.pos
        self.pos = start
        var found = False
        var depth = 0
        var switch_depths = List[Int]()
        while self.pos < stop:
            var t = self.peek()
            if self.is_word(t, "while") or self.is_word(t, "for"):
                self.skip_statement()
                continue
            if self.is_word(t, "switch"):
                switch_depths.append(depth + 1)
            elif self.is_punct(t, Punct.LBRACE):
                depth += 1
            elif self.is_punct(t, Punct.RBRACE):
                if len(switch_depths) > 0 and switch_depths[len(switch_depths) - 1] == depth:
                    _ = switch_depths.pop()
                depth -= 1
            elif self.is_word(t, "continue"):
                found = True
            elif self.is_word(t, "break"):
                if not (len(switch_depths) > 0 and switch_depths[len(switch_depths) - 1] == depth):
                    found = True
            _ = self.next()
        self.pos = save
        return found

    def body_declares_bit(mut self) raises -> Bool:
        """Does the statement at self.pos declare a `bit`? Only a statement starts
        with that word: `bit[1](x)` in an expression is a cast."""
        var save = self.pos
        self.skip_statement()
        var stop = self.pos
        self.pos = save
        for i in range(save, stop):
            ref t = self.toks[i]
            if t.kind == TokenKind.IDENT and self.text(t) == "bit":
                ref before = self.toks[i - 1]
                if i == save or before.kind != TokenKind.PUNCT or before.sub == Punct.SEMI or before.sub == Punct.LBRACE or before.sub == Punct.RBRACE:
                    return True
        return False

    def body_assigns(mut self, nm: String) raises -> Bool:
        """Does the statement at self.pos assign `nm`?"""
        var save = self.pos
        self.skip_statement()
        var stop = self.pos
        self.pos = save
        for i in range(save, stop):
            ref t = self.toks[i]
            if t.kind == TokenKind.IDENT and (self.is_punct(self.toks[i + 1], Punct.EQ) or self.is_punct(self.toks[i + 1], Punct.OPASSIGN)) and self.text(t) == nm:
                return True
        return False

    def for_needs_region(mut self, ty: CType, nm: String) raises -> Bool:
        """With the iterable next: a FOR stays on the tape when its bounds are known
        only at run time, its values do not fit the variable's type, or its body
        jumps or assigns the variable. Otherwise it unrolls, to the same effect."""
        var save = self.pos
        var nest = self.nest
        var runtime = False
        var r = self.peek()
        var fits = True
        var empty = False
        try:
            if self.is_punct(r, Punct.LBRACK):
                _ = self.next()
                var a = self.parse_const_int("range start")
                _ = self.expect_punct(Punct.COLON, "':' in range")
                var b = self.parse_const_int("range bound")
                var step = 1
                if self.is_punct(self.peek(), Punct.COLON):
                    _ = self.next()
                    step = b
                    b = self.parse_const_int("range stop")
                _ = self.expect_punct(Punct.RBRACK, "']'")
                # empty ranges fit; otherwise the two ends bound every value
                if step != 0 and ((step > 0 and a <= b) or (step < 0 and a >= b)):
                    fits = _value_fits(a, ty) and _value_fits(b, ty)
                else:
                    empty = True
            elif self.is_punct(r, Punct.LBRACE):
                _ = self.next()
                while True:
                    fits = _value_fits(self.parse_const_int("set element"), ty) and fits
                    if not self.is_punct(self.peek(), Punct.COMMA):
                        break
                    _ = self.next()
            self.pos = save
        except:
            runtime = True  # the classical parser reports what is really wrong
            self.pos = save
            self.nest = nest
        if runtime or not fits:
            return True
        self.skip_iterable()
        # a bit in the body takes a clbit even if the loop never runs, as on the tape
        var needs = self.body_has_jump() or self.body_assigns(nm) or (empty and self.body_declares_bit())
        self.pos = save
        return needs

    def skip_iterable(mut self) raises:
        var r = self.peek()
        if self.is_punct(r, Punct.LBRACK):
            self.skip_balanced(Punct.LBRACK, Punct.RBRACK, r)
        elif self.is_punct(r, Punct.LBRACE):
            self.skip_balanced(Punct.LBRACE, Punct.RBRACE, r)
        else:
            raise self.err("QM-E570", "for loops need a range [a:b] or set {a, b}", r, "write 'for uint i in [0:3] { ... }' (ranges are inclusive)")

    def parse_for_region(mut self, ty: CType, vt: Token) raises:
        var off = len(self.prog.for_ranges)
        var i64 = int_type(64)
        var rt = self.peek()
        var starts = -1
        var steps = -1
        var stops = -1
        var set_off = -1
        var unsigned_ = 0
        if self.is_punct(rt, Punct.LBRACK):
            _ = self.next()
            var a = self.parse_cexpr()
            _ = self.expect_punct(Punct.COLON, "':' in range", "write [start:stop] or [start:step:stop] (inclusive)")
            var b = self.parse_cexpr()
            var step = CExpr.literal_int(1)
            var has_step = False
            if self.is_punct(self.peek(), Punct.COLON):
                _ = self.next()
                step = b^
                b = self.parse_cexpr()
                has_step = True
            _ = self.expect_punct(Punct.RBRACK, "']' to close the range")
            a = _integral_bound(a)  # 0.0 unrolls as 0, so it counts here too
            b = _integral_bound(b)
            step = _integral_bound(step)
            if step.ty().tag == CTypeKind.FLOAT:
                raise self.err("QM-E570", "range step must be an integer, got " + type_name(step.ty()), rt, "write [0:2:10]")
            if a.ty().tag == CTypeKind.FLOAT or b.ty().tag == CTypeKind.FLOAT:
                raise self.err("QM-E570", "range " + ("start" if a.ty().tag == CTypeKind.FLOAT else "stop") + " must be an integer, got a float", rt, "write [0:3], or cast the bound with int(x)")
            _ = has_step
            if step.is_const() and step.const_int() == 0:
                raise self.err("QM-E570", "range step must be non-zero", rt, "write [0:2:10]")
            unsigned_ = ForRangeField.BOUNDS_UNSIGNED if never_negative(a) and never_negative(b) else 0
            unsigned_ |= self.uint_flag(step, ForRangeField.STEP_UINT, rt)
            if unsigned_ & ForRangeField.BOUNDS_UNSIGNED == 0:
                unsigned_ |= self.uint_flag(a, ForRangeField.START_UINT, rt) | self.uint_flag(b, ForRangeField.STOP_UINT, rt)
            starts = self.add_expr(self.cast_at(a, i64, rt))
            steps = self.add_expr(self.cast_at(step, i64, rt))
            stops = self.add_expr(self.cast_at(b, i64, rt))
        else:
            _ = self.next()
            var vals = List[Int]()
            vals.append(self.parse_exact_int("set element", ty))
            while self.is_punct(self.peek(), Punct.COMMA):
                _ = self.next()
                vals.append(self.parse_exact_int("set element", ty))
            _ = self.expect_punct(Punct.RBRACE, "'}' to close the set")
            set_off = len(self.prog.case_vals)
            self.prog.case_vals.append(len(vals))
            for v in vals:
                self.prog.case_vals.append(v)
        self.prog.for_ranges.append(starts)
        self.prog.for_ranges.append(steps)
        self.prog.for_ranges.append(stops)
        self.prog.for_ranges.append(self.prog.num_store)
        self.prog.num_store += 3
        self.prog.for_ranges.append(set_off)
        self.prog.for_ranges.append(unsigned_)
        self.push_scope()
        self.check_not_constant(vt)
        var v = self.declare_var(self.text(vt), ty, False)
        self.tb.begin(StmtKind.FOR, v, off, self.ops_end(), vt.line)
        self.loop_names.append(_LoopName(self.text(vt), self.block_depth + (1 if self.is_punct(self.peek(), Punct.LBRACE) else 0)))
        self.parse_statement()
        _ = self.loop_names.pop()
        self.tb.end(self.ops_end(), vt.line)
        self.pop_scope()

    def parse_switch_region(mut self, st: Token) raises:
        self.forbid_in_gate(st)
        _ = self.expect_punct(Punct.LPAREN, "'(' after switch")
        var e = self.parse_cexpr()
        _ = self.expect_punct(Punct.RPAREN, "')'")
        if e.ty().tag == CTypeKind.FLOAT:
            raise self.err("QM-E580", "switch takes an integer or bits, not a float", st, "cast the target: switch (int(x))")
        var unsigned_target = not e.ty().is_signed()
        self.tb.begin(StmtKind.SWITCH, self.add_expr(self.cast_at(e, int_type(64), st)), -1, self.ops_end(), st.line)
        var lb = self.expect_punct(Punct.LBRACE, "'{' to open the switch")
        var seen = List[Int]()
        var has_default = False
        while not self.is_punct(self.peek(), Punct.RBRACE):
            var c = self.peek()
            if c.kind == TokenKind.EOF:
                raise self.err("QM-E500", "missing '}' to close the switch", lb, "every '{' needs a matching '}'")
            var vs = List[Int]()
            var is_default = False
            var has_label = False
            while self.is_word(self.peek(), "case") or self.is_word(self.peek(), "default"):
                if self.is_word(self.peek(), "default"):
                    _ = self.next()
                    is_default = True
                else:
                    _ = self.next()
                    self.parse_case_value(vs, unsigned_target)
                    while self.is_punct(self.peek(), Punct.COMMA):
                        _ = self.next()
                        self.parse_case_value(vs, unsigned_target)
                    has_label = True
                if self.is_punct(self.peek(), Punct.COLON):
                    _ = self.next()
            if not has_label and not is_default:
                raise self.err("QM-E500", "expected 'case' or 'default', found " + self.describe(c), c, "write 'case 0 { ... }' or 'default { ... }'")
            if not self.is_punct(self.peek(), Punct.LBRACE):
                raise self.err("QM-E500", "expected '{' to open the case, found " + self.describe(self.peek()), self.peek(), "write 'case 0 { ... }'")
            for v in vs:
                for u in seen:
                    if u == v:
                        raise self.err("QM-E541", "case value " + String(v) + " appears twice", st, "each value belongs to one case")
                seen.append(v)
            if is_default:
                if has_default:
                    raise self.err("QM-E541", "a switch has one default", c, "merge the two bodies")
                has_default = True
                self.tb.case_(-1, -1, self.ops_end(), c.line)  # values on a default body are covered by it
            else:
                var lo = len(self.prog.case_vals)
                for v in vs:
                    self.prog.case_vals.append(v)
                self.tb.case_(lo, len(self.prog.case_vals), self.ops_end(), c.line)
            self.parse_statement()
            if self.is_word(self.peek(), "break"):
                _ = self.next()
                _ = self.expect_punct(Punct.SEMI, "';'")
        _ = self.next()
        self.tb.end(self.ops_end(), st.line)

    def parse_exact_int(mut self, what: String, ty: CType) raises -> Int:
        """A constant integer for a variable of type `ty`, exact to its 64 bits (held
        by its bits at or above 2^63)."""
        var t = self.peek()
        var e = self.parse_cexpr()
        if not e.is_const() or e.ty().tag == CTypeKind.FLOAT or e.ty().tag == CTypeKind.ANGLE:
            raise self.err("QM-E584", what + " must be a constant integer", t, "use an integer literal or a const")
        if e.ty().tag == CTypeKind.UINT and e.const_int() < 0 and ty.tag == CTypeKind.INT:
            raise self.err("QM-E580", what + " does not fit a 64-bit int", t, "count in a uint")
        return e.const_int()

    def uint_flag(self, e: CExpr, flag: Int, t: Token) raises -> Int:
        """`flag` when `e` is a uint that a run has to look at, which a constant at or
        above 2^63 already fails, as it does in a flat range."""
        if e.ty().tag != CTypeKind.UINT or e.ty().width < 64:
            return 0
        if e.is_const():
            if e.const_int() < 0:
                raise self.err("QM-E580", "this range value does not fit a 64-bit int", t, "use a smaller value, or both bounds uint")
            return 0
        return flag

    def parse_case_value(mut self, mut vs: List[Int], unsigned_target: Bool) raises:
        """One case label, exact to its 64 bits. A value of the other sign could only
        match by accident of its bits (-1 is not 2^64 - 1), so it is refused."""
        var t = self.peek()
        var e = self.parse_cexpr()
        if not e.is_const() or e.ty().tag == CTypeKind.FLOAT or e.ty().tag == CTypeKind.ANGLE:
            raise self.err("QM-E584", "case value must be a constant integer", t, "use an integer literal or a const")
        var v = e.const_int()
        if (unsigned_target and e.ty().is_signed() and v < 0) or (not unsigned_target and e.ty().tag == CTypeKind.UINT and v < 0):
            raise self.err("QM-E580", "this case value has the wrong sign for the switch target, so it can never match", t, "drop the case, or cast the target")
        vs.append(v)

    def slot_for(mut self, v: Int) -> Int:
        """The parameter slot that mirrors variable `v`, in every open circuit."""
        var cur = self.prog.vars[v].slot
        if cur >= 0:
            return cur
        var nm = slot_prefix() + String(v) + "_" + self.prog.vars[v].name
        var index = self.circs[0].parameter(nm).index
        for i in range(1, len(self.circs)):
            _ = self.circs[i].parameter(nm)
        self.prog.vars[v].slot = index
        return index

    def var_of_store(self, store: Int) -> Int:
        for i in range(len(self.prog.vars)):
            if self.prog.vars[i].store == store and self.prog.vars[i].ty.tag != CTypeKind.BIT:
                return i
        return -1

    def affine(mut self, e: CExpr, n: Int, mut kind: Int, mut index: Int, mut coeff: Float64, mut offset: Float64) -> Bool:
        """Node `n` of `e` as coeff * s + offset for one symbol s. kind: 0 constant,
        1 variable with storage `index`, 2 input `index`. False when it is not
        affine in float arithmetic: integer nodes wrap, so they do not qualify."""
        var g = e.nodes[n]
        kind = 0
        index = -1
        coeff = 0.0
        offset = 0.0
        if g.op == CNodeOp.CONST:
            if g.ty.tag != CTypeKind.FLOAT:
                return False
            offset = g.f
            return True
        if g.op == CNodeOp.INPUT:
            kind = 2
            index = g.x
            coeff = 1.0
            return True
        if g.op == CNodeOp.VAR:
            if g.ty.tag != CTypeKind.FLOAT:
                return False
            kind = 1
            index = g.x
            coeff = 1.0
            return True
        if g.op == CNodeOp.CAST and g.ty.tag == CTypeKind.FLOAT:
            var src = e.nodes[g.x]
            if src.op == CNodeOp.VAR and (src.ty.tag == CTypeKind.INT or src.ty.tag == CTypeKind.UINT):
                kind = 1
                index = src.x
                coeff = 1.0
                return True
            return False
        if g.op == CNodeOp.NEG:
            if not self.affine(e, g.x, kind, index, coeff, offset):
                return False
            coeff = -coeff
            offset = -offset
            return True
        if g.op == CNodeOp.ADD or g.op == CNodeOp.SUB or g.op == CNodeOp.MUL or g.op == CNodeOp.DIV:
            var k1 = 0
            var i1 = -1
            var c1 = 0.0
            var o1 = 0.0
            var k2 = 0
            var i2 = -1
            var c2 = 0.0
            var o2 = 0.0
            if g.ty.tag != CTypeKind.FLOAT or not self.affine(e, g.x, k1, i1, c1, o1) or not self.affine(e, g.y, k2, i2, c2, o2):
                return False
            if g.op == CNodeOp.ADD or g.op == CNodeOp.SUB:
                if k1 != 0 and k2 != 0 and (k1 != k2 or i1 != i2):
                    return False
                var sg = 1.0 if g.op == CNodeOp.ADD else -1.0
                kind = k1 if k1 != 0 else k2
                index = i1 if k1 != 0 else i2
                coeff = c1 + sg * c2
                offset = o1 + sg * o2
                return True
            if g.op == CNodeOp.MUL:
                if k1 != 0 and k2 != 0:
                    return False
                kind = k1 if k1 != 0 else k2
                index = i1 if k1 != 0 else i2
                if k1 != 0:
                    coeff = c1 * o2
                    offset = o1 * o2
                else:
                    coeff = c2 * o1
                    offset = o2 * o1
                return True
            if k2 != 0 or o2 == 0.0:
                return False
            kind = k1
            index = i1
            coeff = c1 / o2
            offset = o1 / o2
            return True
        return False

    def reads_typed(self) -> Bool:
        """Does the expression at self.pos name a typed constant? Its meaning is then
        the classical table's, in both parsers; a literal-only expression keeps the
        constant path's (`rz(1/2)` is 0.5, as it always was here)."""
        var open = 0
        var square = 0  # inside `int[8](x)` or `c[0]`, a `]` ends nothing
        var i = self.pos
        while i < len(self.toks):
            ref t = self.toks[i]
            if t.kind == TokenKind.EOF:
                return False
            if t.kind == TokenKind.PUNCT:
                if t.sub == Punct.LPAREN:
                    open += 1
                elif t.sub == Punct.RPAREN:
                    if open == 0:
                        return False
                    open -= 1
                elif t.sub == Punct.LBRACK:
                    square += 1
                elif t.sub == Punct.RBRACK and square > 0:
                    square -= 1
                elif open == 0 and square == 0 and (t.sub == Punct.COMMA or t.sub == Punct.RBRACK or t.sub == Punct.COLON or t.sub == Punct.SEMI or t.sub == Punct.LBRACE or t.sub == Punct.RBRACE or t.sub == Punct.ANDAND or t.sub == Punct.OROR):
                    return False
            elif t.kind == TokenKind.IDENT:
                var nm = self.text(t)
                if (nm == "int" or nm == "uint" or nm == "float" or nm == "angle" or nm == "bit") and self.is_punct(self.toks[i + 1], Punct.LBRACK):
                    return True  # a sized cast: only the classical table reads it
                if self.program_mode and self.depth == 0:
                    var k = self.find_name(nm)
                    if k >= 0:
                        if self.names[k].kind == NameKind.CONST:
                            return True
                        i += 1
                        continue
                if nm in self.const_exprs or nm in self.input_types:
                    return True
                var s = len(self.scopes) - 1
                while s >= 0:
                    for j in range(len(self.scopes[s].exprs)):
                        if self.scopes[s].names[j] == nm:
                            return True
                    if self.scopes[s].closed:
                        break
                    s -= 1
            i += 1
        return False

    def parse_plain_arg(mut self) raises -> Param:
        """The argument of a gate in a source with no typed constants at all, which
        is most of them, by the shortest path."""
        var begin = self.pos
        var t = self.peek()
        if t.kind == TokenKind.FLOAT or t.kind == TokenKind.INT:
            var n1 = self.peek(1)
            if n1.kind == TokenKind.PUNCT and (n1.sub == Punct.COMMA or n1.sub == Punct.RPAREN):
                self.pos += 1
                self.check_finite_constant(t.num, t)
                return Param(t.num)
        elif t.kind == TokenKind.PUNCT and t.sub == Punct.MINUS:
            var t1 = self.peek(1)
            if t1.kind == TokenKind.FLOAT or t1.kind == TokenKind.INT:
                var n2 = self.peek(2)
                if n2.kind == TokenKind.PUNCT and (n2.sub == Punct.COMMA or n2.sub == Punct.RPAREN):
                    self.pos += 2
                    var v = -t1.num
                    self.check_finite_constant(v, t)
                    return Param(v)
        self.saw_division = False
        var plain: Param
        var nest = self.nest
        try:
            plain = self.parse_expr()
        except e:
            self.pos = begin
            self.nest = nest
            if self.reads_typed():  # a sized cast
                return self.parse_gate_arg()
            raise e^
        self.check_finite_param(plain, t)
        if self.saw_division:
            self.note_real_division(begin, t, plain)
        return plain

    def parse_gate_arg(mut self) raises -> Param:
        """A gate angle. Without typed constants, whatever the constant path takes
        keeps its exact value. Otherwise the classical parser decides: an affine
        expression becomes a `Param`, and in a program anything else goes to a
        temporary assigned just before the gate. A gate body has no such place, so
        what is not affine there stays with the constant path."""
        var begin = self.pos
        var t = self.peek()
        if t.kind == TokenKind.FLOAT or (t.kind == TokenKind.INT and t.num < 9007199254740992.0):
            var n1 = self.peek(1)
            if n1.kind == TokenKind.PUNCT and (n1.sub == Punct.COMMA or n1.sub == Punct.RPAREN):
                self.pos += 1
                self.check_finite_constant(t.num, t)
                return Param(t.num)
        elif t.kind == TokenKind.PUNCT and t.sub == Punct.MINUS:
            var t1 = self.peek(1)
            if t1.kind == TokenKind.FLOAT or (t1.kind == TokenKind.INT and t1.num < 9007199254740992.0):
                var n2 = self.peek(2)
                if n2.kind == TokenKind.PUNCT and (n2.sub == Punct.COMMA or n2.sub == Punct.RPAREN):
                    self.pos += 2
                    var v = -t1.num
                    self.check_finite_constant(v, t)
                    return Param(v)
        self.saw_division = False
        var in_body = self.depth > 0
        if not self.reads_typed():
            if not self.program_mode or in_body:
                var plain = self.parse_expr()
                self.check_finite_param(plain, t)
                self.note_real_division(begin, t, plain)
                return plain
            var save = self.pos
            var nest = self.nest
            try:
                var value = self.parse_expr()
                if self.is_punct(self.peek(), Punct.COMMA) or self.is_punct(self.peek(), Punct.RPAREN):
                    self.note_real_division(begin, t, value)
                    return value
            except:
                self.nest = nest
            self.pos = save  # not a constant expression: the classical parser reports errors
        var e = self.parse_cexpr()
        self.warn_truncations()
        if e.is_const():
            var radians = _const_radians(e)
            self.check_finite_constant(radians, t)
            return Param(radians)
        var ty = e.ty()
        if ty.tag == CTypeKind.ANGLE and self.program_mode and not in_body:
            var root = e.root()
            if root.op == CNodeOp.VAR:
                return Param.symbol(self.slot_for(self.var_of_store(root.x)))
            var a = self.temp_var(ty)
            self.tb.assign(a, self.add_expr(e), self.ops_end(), t.line)
            return Param.symbol(self.slot_for(a))
        if ty.tag != CTypeKind.FLOAT and ty.tag != CTypeKind.ANGLE:
            if ty.tag == CTypeKind.BIT or ty.tag == CTypeKind.BOOL:
                e = self.cast_at(e, uint_type(ty.width), t)
            e = self.cast_at(e, float_type(), t)
        var kind = 0
        var index = -1
        var coeff = 0.0
        var offset = 0.0
        if ty.tag != CTypeKind.ANGLE and self.affine(e, len(e.nodes) - 1, kind, index, coeff, offset):
            if kind == 0:
                return Param(offset)
            if kind == 2:
                return Param(offset, index, coeff)
            return Param(offset, self.slot_for(self.var_of_store(index)), coeff)
        if not self.program_mode or in_body:
            self.pos = begin  # products and the like: the constant path says what is wrong
            return self.parse_expr()
        var tmp = self.temp_var(float_type())
        self.tb.assign(tmp, self.add_expr(e), self.ops_end(), t.line)
        return Param.symbol(self.slot_for(tmp))

    def temp_var(mut self, ty: CType) -> Int:
        var nm = "__t" + String(self.temp_count)
        self.temp_count += 1
        return self.prog.add_var(nm, ty, False)

    def finish_program(mut self) raises -> Program:
        var c = self.circs.pop()
        self.check_wires(c)
        c.validate()
        var line = self.peek().line
        self.tb.flush(len(c.ops), line)
        if len(self.tb.open) > 0:
            raise Error("QM-E583: a region was left open. Hint: check the braces.")
        var p = Program(Circuit(0, 0))
        swap(p, self.prog)
        swap(p.tape, self.tb.tape)
        for r in self.regs:
            if not r.is_qubit:
                p.cregs.append(CReg(r.name, r.offset, r.size))
        p.body = c^
        _ = check_program(p)
        return p^

    def finish(mut self) raises -> Circuit:
        var c = self.circs.pop()
        self.check_wires(c)
        try:
            c.validate()
        except e:
            raise Error(String(e))
        return c^


def _is_whole(p: Param) -> Bool:
    """A value that could be an integer: a symbol here is a float or an angle."""
    return not p.is_symbolic() and p.offset == floor(p.offset)


def _const_radians(e: CExpr) -> Float64:
    """A constant as parse_expr and gates read it: an angle in radians."""
    if e.ty().tag == CTypeKind.ANGLE:
        return angle_radians(e.const_int(), e.ty().width)
    return e.const_float()


def _integral_bound(e: CExpr) -> CExpr:
    """A constant float range value with no fraction, as an integer."""
    if e.is_const() and e.ty().tag == CTypeKind.FLOAT and e.root().f == floor(e.root().f) and abs(e.root().f) < 9007199254740992.0:
        return CExpr.literal_int(Int(e.root().f))
    return e.copy()


def _value_fits(v: Int, ty: CType) -> Bool:
    """The int64 `v` is representable in the loop type `ty`."""
    if ty.tag == CTypeKind.FLOAT or ty.width >= 64 and ty.tag == CTypeKind.INT:
        return True
    if ty.tag == CTypeKind.INT:
        return v >= -(1 << (ty.width - 1)) and v < (1 << (ty.width - 1))
    return v >= 0 and (ty.width >= 63 or v < (1 << ty.width))


def _loop_value(v: Int, ty: CType) -> CExpr:
    """What a loop variable of type `ty` holds on the pass with value `v`."""
    if ty.tag == CTypeKind.FLOAT:
        return CExpr.typed_const(ty, 0, Float64(v))
    return CExpr.typed_const(ty, v)


def _last_step(i: Int, step: Int, stop: Int) -> Bool:
    """Is `i` the last value of the range? Compares distances, so that the value
    after it need not exist in 64 bits."""
    var room = UInt64(stop) - UInt64(i) if step > 0 else UInt64(i) - UInt64(stop)
    var stride = UInt64(step) if step > 0 else UInt64(0) - UInt64(step)
    return stride > room


# ===========================================================================
# Public parsing API
# ===========================================================================
def parse_qasm_with_warnings(source: String, mut warnings: List[String], name: String = "qasm") raises -> Circuit:
    """Parse OpenQASM 2/3 source; parser warnings (QM-W05x) are appended."""
    var p = QasmParser(source, name)
    p.parse_program()
    for w in p.warnings:
        warnings.append(w)
    return p.finish()


def parse_qasm(source: String, name: String = "qasm") raises -> Circuit:
    """Parse OpenQASM 2.0 / 3.0 source into a `Circuit` (raises QM-E5xx)."""
    var p = QasmParser(source, name)
    p.parse_program()
    return p.finish()


def parse_qasm_program(source: String, name: String = "qasm") raises -> Program:
    """Parse OpenQASM into a `Program`: as `parse_qasm`, plus while, break, continue,
    classical variables and conditions on any value."""
    var p = QasmParser(source, name)
    p.program_mode = True
    p.prescan()
    p.parse_program()
    return p.finish_program()


def load_any(source: String, name: String = "qasm") raises -> Program:
    """The flat parser first, so anything a Circuit can hold keeps its exact
    meaning. After QM-E504 or QM-E541 the input needs a program, and the program
    parser's verdict stands. Any other error may still be classical syntax the
    constant path cannot read (`int[8](x)` is QM-E520 there), so the program parser
    gets a try, and if it refuses too the flat diagnostic is the one reported."""
    var flat_error: String
    try:
        return Program.from_circuit(parse_qasm(source, name))
    except e:
        flat_error = String(e)
    if flat_error.startswith("QM-E504") or flat_error.startswith("QM-E541"):
        return parse_qasm_program(source, name)
    if _final_size_error(flat_error):
        raise Error(flat_error)
    try:
        return parse_qasm_program(source, name)
    except:
        raise Error(flat_error)


def _final_size_error(flat_error: String) -> Bool:
    """The program parser charges the same budget and keeps at most the flat
    parser's ops, so it would refuse the same sizes; one parse of them is enough."""
    return flat_error.startswith("QM-E506") or flat_error.startswith("QM-E507")


def load_any_with_warnings(source: String, mut warnings: List[String], name: String = "qasm") raises -> Program:
    """`load_any`; the warnings of the parser whose result stands are appended."""
    var flat_warnings = List[String]()
    var flat_error: String
    try:
        var c = parse_qasm_with_warnings(source, flat_warnings, name)
        warnings.extend(flat_warnings^)
        return Program.from_circuit(c)
    except e:
        flat_error = String(e)
    if _final_size_error(flat_error):
        warnings.extend(flat_warnings^)
        raise Error(flat_error)
    var p = QasmParser(source, name)
    p.program_mode = True
    p.prescan()
    try:
        p.parse_program()
        var out = p.finish_program()
        warnings.extend(p.warnings.copy())
        return out^
    except e:
        if flat_error.startswith("QM-E504") or flat_error.startswith("QM-E541"):
            raise e^
    warnings.extend(flat_warnings^)
    raise Error(flat_error)


def load_qasm(path: String) raises -> Circuit:
    var text: String
    try:
        with open(path, "r") as f:
            text = f.read()
    except e:
        raise Error("QM-E920: cannot read file '" + path + "': " + String(e) + ". Hint: check the path and permissions.")
    return parse_qasm(text, path)
