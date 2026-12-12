"""Exact enumeration of sign faults in magic-state preparations (state vector).

Input-noise model of Theorem 3 of Gao, Yuan and Yao, "Tight Bounds for Magic T-State
Preparation", https://arxiv.org/abs/2612.10263: after every T-type gate the Pauli along its
rotation axis is applied with probability p, independently (Z after T, TDG, RZ and P by an odd
multiple of pi/4; Y after RY; X after RX). Clifford gates, measurements and resets are ideal,
every measurement is post-selected on 0 (the accept branch of the flags), and the final
projection onto the code, (I + g)/2 for each generator, is ideal. The target is Rz(theta)|+>_L
(logical Bloch vector (cos theta, sin theta, 0)), as in valid_magic_state_preparation.

For every set of 1..max_weight locations the accept branch is run with the axis Paulis inserted.
The accepted weight a_e is the squared norm of the unnormalised projected state, and the
fidelity F_e comes from the logical Bloch vector. A set is harmful if a_e >= 1e-12 and
1 - F_e > 1e-9. The suppression order is the least weight with a harmful set, and the leading
coefficient is sum over those sets of a_e (1 - F_e) / A(0): the p^order coefficient of the
conditional infidelity. Not modelled: Clifford, preparation, readout and idle faults (this is
not the paper's circuit-level I_C). qumo.ft.faults is the Clifford-only circuit-level check.

Scope: k = 1 codes, at most 24 qubits, unconditioned circuits of Clifford gates (rotations by
multiples of pi/2 included), T-type gates, measurements and resets of qubits in a basis state.
Anything else raises QM-E743.

Error codes: QM-E743.
"""

from std.math import pi, cos, sin

from qumo.ir.circuit import Circuit, Instruction
from qumo.ir.gates import Op, op_name, op_is_unitary, op_is_annotation, matrix_1q
from qumo.sim.statevector import StateVector
from qumo.sim.runner import apply_instruction
from qumo.ft.code import StabilizerCode
from qumo.ft.pauli import SymPauli
from qumo.ft.gadgets import sv_pauli_expectation
from qumo.core.json import JsonWriter


comptime ACCEPT_TOL = 1e-12  # a set with accepted weight below this is rejected
comptime HARM_TOL = 1e-9  # accepted and 1 - F above this: harmful
comptime ANGLE_TOL = 1e-12  # on angle / (pi/4)
comptime MAX_QUBITS = 24


struct MagicFaultReport(Copyable, Writable):
    var non_clifford: Int  # number of T-type locations
    var locations: List[Int]  # their instruction indices in impl.ops
    var max_weight: Int
    var accept_clean: Float64  # A(0): acceptance without faults
    var order: Int  # 0 = no harmful accepted set of weight <= max_weight (not "order zero"); a circuit with no T-type gate also reports 0
    var sets_by_weight: List[Int]  # index w = 0..max_weight; C(L, w)
    var accepted_by_weight: List[Int]
    var harmful_by_weight: List[Int]
    var harm_by_weight: List[Float64]  # sum of a_e (1 - F_e) over the harmful sets of weight w
    var leading_coefficient: Float64  # harm_by_weight[order] / accept_clean; 0 if order == 0
    var witness: String  # first harmful set of weight order, "" if none

    def __init__(out self, var locations: List[Int], max_weight: Int, accept_clean: Float64):
        self.non_clifford = len(locations)
        self.locations = locations^
        self.max_weight = max_weight
        self.accept_clean = accept_clean
        self.order = 0
        self.sets_by_weight = List[Int](length=max_weight + 1, fill=0)
        self.accepted_by_weight = List[Int](length=max_weight + 1, fill=0)
        self.harmful_by_weight = List[Int](length=max_weight + 1, fill=0)
        self.harm_by_weight = List[Float64](length=max_weight + 1, fill=0.0)
        self.leading_coefficient = 0.0
        self.witness = String("")

    def to_json(self) -> String:
        var w = JsonWriter()
        w.begin_object()
        w.kv_int("non_clifford", self.non_clifford)
        w.kv_int_list("locations", self.locations)
        w.kv_int("max_weight", self.max_weight)
        w.kv_float("accept_clean", self.accept_clean)
        w.kv_int("order", self.order)
        w.kv_int_list("sets_by_weight", self.sets_by_weight)
        w.kv_int_list("accepted_by_weight", self.accepted_by_weight)
        w.kv_int_list("harmful_by_weight", self.harmful_by_weight)
        w.kv_float("leading_coefficient", self.leading_coefficient)
        w.kv_string("witness", self.witness)
        w.end_object()
        return w.finish()

    def write_to(self, mut w: Some[Writer]):
        w.write("sign faults: ", self.non_clifford, " T-type locations, ")
        if self.order == 0:
            w.write("no harmful set up to weight ", self.max_weight)
        else:
            w.write("order ", self.order, ", leading coefficient ", self.leading_coefficient)
        w.write("; harmful sets by weight 1..", self.max_weight, ":")
        for k in range(1, self.max_weight + 1):
            w.write(" ", self.harmful_by_weight[k])


def _axis_of(g: Instruction, i: Int) raises -> Int:
    """0 = not a fault location (Clifford, measure, reset, annotation); 1 X, 2 Y, 3 Z = axis Pauli."""
    var k = g.kind
    if g.cond >= 0:
        raise Error("QM-E743: instruction #" + String(i) + " is classically conditioned. Hint: enumerate sign faults on an unconditioned preparation.")
    if k == Op.MEASURE or k == Op.RESET or op_is_annotation(k):
        return 0
    if not op_is_unitary(k):
        raise Error("QM-E743: instruction #" + String(i) + " '" + op_name(k) + "' is a noise channel. Hint: pass the noiseless circuit; the sign-fault model inserts its own Paulis.")
    if g.is_parametric():
        raise Error("QM-E743: instruction #" + String(i) + " has an unbound parameter. Hint: bind parameters first.")
    if g.is_clifford():
        return 0
    if k == Op.T or k == Op.TDG:
        return 3
    if k == Op.RX or k == Op.RY or k == Op.RZ or k == Op.P:
        var r = g.p0.value() / (pi / 4)
        var m = round(r)
        if abs(r - m) < ANGLE_TOL and abs(Int(m)) % 2 == 1:
            return 1 if k == Op.RX else (2 if k == Op.RY else 3)
    raise Error("QM-E743: instruction #" + String(i) + " '" + op_name(k) + "' is neither a named Clifford gate nor a rotation by a multiple of pi/2, nor T, T^dag or an X/Y/Z rotation by an odd multiple of pi/4. Hint: a Clifford written as u(...) or cp(...) is also refused; rewrite it with named gates.")


def non_clifford_locations(impl: Circuit) raises -> List[Int]:
    """Instruction indices of the T-type gates of `impl` (the sign-fault locations)."""
    var out = List[Int]()
    for i in range(len(impl.ops)):
        if _axis_of(impl.ops[i], i) != 0:
            out.append(i)
    return out^


def _apply_axis(mut sv: StateVector, axis: Int, q: Int):
    """Copy of qumo/sim/runner.mojo `_apply_pauli`: 1 X, 2 Y, 3 Z, 0 nothing."""
    if axis == 1:
        sv.apply_x(q)
    elif axis == 2:
        sv.apply_1q(matrix_1q(Op.Y), q)
    elif axis == 3:
        sv.apply_diag_1q(1.0, 0.0, -1.0, 0.0, q)


def _apply_sym(mut sv: StateVector, p: SymPauli) raises:
    """sv <- p sv for a Hermitian SymPauli (x = z = 1 on a qubit is Y, as in expectation_term)."""
    var s = p.sign()
    if s == 0:
        raise Error("QM-E743: code generator " + p.label() + " is not Hermitian. Hint: generators carry sign + or -.")
    for q in range(p.n):
        var x = p.x(q)
        var z = p.z(q)
        _apply_axis(sv, 2 if (x == 1 and z == 1) else (1 if x == 1 else (3 if z == 1 else 0)), q)
    if s < 0:
        sv.apply_scale(-1.0, 0.0)


def _accept_branch(impl: Circuit, fault_at: List[Int]) raises -> StateVector:
    """Unnormalised accept branch: every measurement projected on 0 without renormalising,
    the axis Pauli fault_at[i] (0 = none) applied right after instruction i."""
    var sv = StateVector(impl.num_qubits)
    var empty = List[Float64]()
    for i in range(len(impl.ops)):
        var g = impl.ops[i]
        var k = g.kind
        if k == Op.MEASURE:
            var bit = 1 << g.q0
            for j in range(sv.size()):
                if (j & bit) != 0:
                    sv.re[j] = 0.0
                    sv.im[j] = 0.0
            if sv.norm_sq() < ACCEPT_TOL:
                return sv^  # rejected: the caller sees the small norm
        elif k == Op.RESET:
            var bit = 1 << g.q0
            var p1 = 0.0
            for j in range(sv.size()):
                if (j & bit) != 0:
                    p1 += sv.re[j] * sv.re[j] + sv.im[j] * sv.im[j]
            var tot = sv.norm_sq()
            if p1 > ACCEPT_TOL * tot:
                if tot - p1 > ACCEPT_TOL * tot:
                    raise Error("QM-E743: reset at instruction #" + String(i) + " acts on qubit " + String(g.q0) + " in a superposition. Hint: reset only qubits that were just measured or are in a basis state.")
                sv.apply_x(g.q0)
        elif op_is_annotation(k):
            continue
        else:
            apply_instruction(sv, g, empty)
        if fault_at[i] != 0:
            _apply_axis(sv, fault_at[i], g.q0)
    return sv^


def _evaluate(impl: Circuit, code: StabilizerCode, theta: Float64, fault_at: List[Int],
              lx: SymPauli, ly: SymPauli) raises -> Tuple[Float64, Float64]:
    """(accepted weight a, fidelity F with Rz(theta)|+>_L); (0, 1) when rejected."""
    var sv = _accept_branch(impl, fault_at)
    var n = impl.num_qubits
    if sv.norm_sq() < ACCEPT_TOL:
        return (0.0, 1.0)
    for g in code.generators:
        var t = sv.copy()
        _apply_sym(t, g.embed(0, n))
        for j in range(sv.size()):
            sv.re[j] = 0.5 * (sv.re[j] + t.re[j])
            sv.im[j] = 0.5 * (sv.im[j] + t.im[j])
    var a = sv.norm_sq()
    if a < ACCEPT_TOL:
        return (0.0, 1.0)
    var ex = sv_pauli_expectation(sv, lx) / a
    var ey = sv_pauli_expectation(sv, ly) / a
    return (a, 0.5 * (1.0 + ex * cos(theta) + ey * sin(theta)))


def _binom(n: Int, k: Int) -> Int:
    if k < 0 or k > n:
        return 0
    var r = 1
    for i in range(k):
        r = r * (n - i) // (i + 1)
    return r


def magic_state_sign_faults(impl: Circuit, code: StabilizerCode, theta: Float64 = pi / 4,
                            max_weight: Int = 3, max_fault_sets: Int = 200_000) raises -> MagicFaultReport:
    """Every set of 1..max_weight sign faults of `impl`, which prepares Rz(theta)|+>_L on its first
    code.n qubits (accept branch of every measurement). See the module docstring.
    order = 0 means no harmful accepted set of weight <= max_weight (not "order zero"); a circuit
    with no T-type gate also reports 0."""
    if code.k != 1:
        raise Error("QM-E743: code '" + code.name + "' has k = " + String(code.k) + ". Hint: magic_state_sign_faults takes k = 1 codes.")
    if impl.num_qubits < code.n or impl.num_qubits > MAX_QUBITS:
        raise Error("QM-E743: the preparation has " + String(impl.num_qubits) + " qubits; it needs at least code.n = " + String(code.n) + " and at most " + String(MAX_QUBITS) + ". Hint: one block plus its ancillas.")
    if max_weight < 1:
        raise Error("QM-E743: max_weight must be at least 1, got " + String(max_weight) + ". Hint: enumerate sets of 1 or more faults.")
    var locs = non_clifford_locations(impl)
    var axes = List[Int]()
    for i in locs:
        axes.append(_axis_of(impl.ops[i], i))
    var nl = len(locs)
    var total = 0
    for w in range(1, max_weight + 1):
        total += _binom(nl, w)
    if total > max_fault_sets:
        raise Error("QM-E743: " + String(nl) + " locations up to weight " + String(max_weight) + " give " + String(total) + " fault sets, more than max_fault_sets = " + String(max_fault_sets) + ". Hint: lower max_weight or raise max_fault_sets.")
    var n = impl.num_qubits
    var lx = code.logical(0, "X").embed(0, n)
    var ly = code.logical(0, "Y").embed(0, n)
    var fault_at = List[Int](length=len(impl.ops), fill=0)
    var clean = _evaluate(impl, code, theta, fault_at, lx, ly)
    if clean[0] < ACCEPT_TOL:
        raise Error("QM-E743: the fault-free preparation is never accepted. Hint: check it with valid_magic_state_preparation.")
    if 1.0 - clean[1] > HARM_TOL:
        raise Error("QM-E743: the fault-free output has fidelity " + String(clean[1]) + " with Rz(theta)|+>_L. Hint: check theta and the circuit with valid_magic_state_preparation.")
    var r = MagicFaultReport(locs.copy(), max_weight, clean[0])
    r.sets_by_weight[0] = 1
    r.accepted_by_weight[0] = 1
    for w in range(1, max_weight + 1):
        r.sets_by_weight[w] = _binom(nl, w)
        if w > nl:
            continue
        var idx = List[Int](capacity=w)
        for i in range(w):
            idx.append(i)
        while True:
            for i in range(w):
                fault_at[locs[idx[i]]] = axes[idx[i]]
            var res = _evaluate(impl, code, theta, fault_at, lx, ly)
            for i in range(w):
                fault_at[locs[idx[i]]] = 0
            if res[0] >= ACCEPT_TOL:
                r.accepted_by_weight[w] += 1
                if 1.0 - res[1] > HARM_TOL:
                    r.harmful_by_weight[w] += 1
                    r.harm_by_weight[w] += res[0] * (1.0 - res[1])
                    if r.order == 0:
                        r.order = w
                        var s = String("")
                        for i in range(w):
                            var g = impl.ops[locs[idx[i]]]
                            s += ("" if i == 0 else ", ") + "#" + String(locs[idx[i]]) + " " + op_name(g.kind) + " q" + String(g.q0)
                        r.witness = s
            # next combination (as qumo/ft/code.mojo:240-247)
            var j = w - 1
            while j >= 0 and idx[j] == nl - w + j:
                j -= 1
            if j < 0:
                break
            idx[j] += 1
            for m in range(j + 1, w):
                idx[m] = idx[m - 1] + 1
    if r.order > 0:
        r.leading_coefficient = r.harm_by_weight[r.order] / r.accept_clean
    return r^
