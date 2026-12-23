"""Pauli propagation: expectation values in the Heisenberg picture, up to 64 qubits.

`propagate_pauli(circuit, observable, options)` walks the circuit from the last
instruction to the first and replaces the observable O by G^dag O G at each gate,
so at the end it holds U^dag O U as a sum of Pauli strings, and
<0^n| U^dag O U |0^n> is the sum of the coefficients of its Z/I-only strings.
The method is the one of Rudolph, Jones, Teng, Angrisani and Holmes, "Pauli
Propagation: A Computational Framework for Simulating Quantum Systems"
(arXiv:2505.21606, Sec. II.2 and III; the PauliPropagation.jl package).

What each instruction does to a Pauli string P (coefficient c):

* Clifford opcode (I, X, Y, Z, H, S, SDG, SX, SXDG, CX, CY, CZ, SWAP, ISWAP,
  ISWAPDG, ECR): one string to one string with a sign, from the shared table
  `qumo.ir.clifford_table.clifford_heisenberg`.
* Pauli rotation exp(-i theta G / 2): P is kept if it commutes with G; otherwise
  c P -> c cos(theta) P + c sin(theta) (-i P G), two strings.
* Other gates are written exactly as Clifford gates and Pauli rotations (global
  phase dropped, it cancels in U^dag O U): T, TDG, RX, RY, RZ, P, U (RZ RY RZ),
  RXX, RYY, RZZ, CP, CRX, CRY, CRZ (rotations about Z_a, Z_b, Z_a Z_b, X_b,
  Z_a X_b, ...), CH (RY(-pi/4), CZ, RY(pi/4) on the target), CCZ (seven
  commuting Z-string rotations), CCX (H CCZ H), CSWAP (CX CCX CX).
* Pauli noise, exactly, as the adjoint channel: a string is multiplied by
  1 - 2 (total probability of the Paulis that anticommute with it). Taken:
  X_ERROR, Y_ERROR, Z_ERROR, PAULI_CHANNEL_1, DEPOLARIZE1 (p/3 each),
  DEPOLARIZE2 (p/15 each). With noise the result is Tr(O E(|0><0|)).
* Barriers, ticks, detectors, observables: skipped. Terminal measurements are
  ignored, as `expectation()` does: the value is that of the state before them.

Refused with QM-E435: more than 64 qubits, classically conditioned gates,
resets, mid-circuit measurements (a gate or noise on a measured qubit),
Kraus channels, PAULI_CHANNEL_2 and correlated errors (E / ELSE).

Truncation (`PropagationOptions`), applied after every instruction:
`min_abs_coeff` drops strings whose |c| is below it, `max_weight` drops strings
acting on more qubits than it. Both are off by default; with both off nothing is
dropped except strings whose coefficient is exactly 0.0, and the result is exact
up to floating-point rounding. `max_terms` is a hard cap, not a truncation: when
more strings than that survive an instruction, the run stops with QM-E436. A
rotation can double the list before it is truncated: with n strings held, the
peak is the 2n strings (24 bytes each), a buffer of the n new ones and a hash
index of 4n to 8n slots (8 bytes each), at most about 140 bytes per string of
max_terms (some 600 MB at the default 2^22).

What the reported error means. `discarded_abs_sum` is the sum of |c| over every
string dropped, at every step. Each dropped piece D_k would have contributed
Tr(rho_k D_k) to the answer, where rho_k is the (possibly noisy) state at that
point of the circuit, and |Tr(rho D)| <= ||D|| <= sum |c|; unitaries and Pauli
channels do not increase the operator norm. So, in exact arithmetic,

    |exact expectation - reported expectation| <= discarded_abs_sum

for this circuit (this is the worst-case bound of arXiv:2505.21606, Theory
Box 3). The argument does not use the initial state, so the same number bounds
|Tr(rho U^dag O U) - Tr(rho O')| for the returned operator O' in any state rho
(and, with noise, Tr(E^dag(O) rho)). It is an upper bound, not an estimate: the
actual error is often far smaller (dropped strings with X or Y factors have no
overlap with |0^n>, and signs cancel); tests/test_pauli_prop.mojo measures it at
about 1.6% of the bound on average on its random circuits. It does not cover
floating-point rounding (of order 1e-16 times the l1 norm of the kept
coefficients), and it is not a bound on the operator error in other norms.
`discarded_terms` counts the dropped strings; a run with none is exact.
"""

from std.bit import pop_count
from std.math import cos, sin, pi
from qumo.ir.circuit import Circuit, Instruction, check_finite_values
from qumo.ir.gates import Op, op_name, op_arity, op_is_unitary, op_is_noise
from qumo.ir.pauli import PauliSum, PauliTerm
from qumo.ir.clifford_table import clifford_heisenberg

comptime PP_MAX_QUBITS = 64
comptime PP_DEFAULT_MAX_TERMS = 1 << 22


struct PropagationOptions(ImplicitlyCopyable):
    """Truncation settings. Defaults: no truncation, a cap of 2^22 strings."""

    var min_abs_coeff: Float64  # drop |c| < this; 0 = off
    var max_weight: Int  # drop weight > this; -1 = off
    var max_terms: Int  # hard cap: QM-E436 above it

    def __init__(out self, min_abs_coeff: Float64 = 0.0, max_weight: Int = -1, max_terms: Int = PP_DEFAULT_MAX_TERMS):
        self.min_abs_coeff = min_abs_coeff
        self.max_weight = max_weight
        self.max_terms = max_terms

    def truncates(self) -> Bool:
        return self.min_abs_coeff > 0.0 or self.max_weight >= 0


struct PropagationResult(Copyable, Writable):
    var expectation: Float64  # <0^n| (propagated observable) |0^n>
    var observable: PauliSum  # U^dag O U after truncation
    var discarded_abs_sum: Float64  # sum |c| of every dropped string: bounds the error
    var discarded_terms: Int  # number of strings dropped (exact zeros not counted)
    var peak_terms: Int  # most strings held after any instruction

    def __init__(out self):
        self.expectation = 0.0
        self.observable = PauliSum()
        self.discarded_abs_sum = 0.0
        self.discarded_terms = 0
        self.peak_terms = 0

    def is_exact(self) -> Bool:
        """True when no string was dropped (exact up to rounding)."""
        return self.discarded_terms == 0

    def write_to(self, mut w: Some[Writer]):
        w.write("PropagationResult(expectation=", self.expectation, ", terms=", len(self.observable))
        w.write(", peak_terms=", self.peak_terms, ", discarded_terms=", self.discarded_terms)
        w.write(", error_bound=", self.discarded_abs_sum, ")")


# ----------------------------------------------------------------------------
# Steps: a gate as Clifford opcodes and Pauli rotations, in circuit order
# ----------------------------------------------------------------------------
@fieldwise_init
struct _Step(ImplicitlyCopyable):
    var rot: Bool  # True: exp(-i theta G / 2) with G = (gx, gz); False: Clifford opcode
    var kind: Int
    var a: Int
    var b: Int
    var gx: UInt64
    var gz: UInt64
    var theta: Float64


def _bit(q: Int) -> UInt64:
    return UInt64(1) << UInt64(q)


def _cliff(mut s: List[_Step], kind: Int, a: Int, b: Int = -1):
    s.append(_Step(False, kind, a, b, 0, 0, 0.0))


def _rot(mut s: List[_Step], gx: UInt64, gz: UInt64, theta: Float64):
    s.append(_Step(True, 0, -1, -1, gx, gz, theta))


def _ccz_steps(mut s: List[_Step], a: Int, b: Int, c: Int):
    """exp(i pi |111><111|) = exp(i pi/8 (I - sum Z + sum ZZ - ZZZ))."""
    var za = _bit(a)
    var zb = _bit(b)
    var zc = _bit(c)
    _rot(s, 0, za, pi / 4)
    _rot(s, 0, zb, pi / 4)
    _rot(s, 0, zc, pi / 4)
    _rot(s, 0, za | zb, -pi / 4)
    _rot(s, 0, za | zc, -pi / 4)
    _rot(s, 0, zb | zc, -pi / 4)
    _rot(s, 0, za | zb | zc, pi / 4)


def _steps(g: Instruction, params: List[Float64], index: Int) raises -> List[_Step]:
    var s = List[_Step]()
    var k = g.kind
    var a = g.q0
    var b = g.q1
    var t0 = g.p0.resolve(params)
    var ba = _bit(a)
    if k == Op.I or k == Op.X or k == Op.Y or k == Op.Z or k == Op.H or k == Op.S or k == Op.SDG or k == Op.SX or k == Op.SXDG:
        _cliff(s, k, a)
    elif k == Op.CX or k == Op.CY or k == Op.CZ or k == Op.SWAP or k == Op.ISWAP or k == Op.ISWAPDG or k == Op.ECR:
        _cliff(s, k, a, b)
    elif k == Op.T:
        _rot(s, 0, ba, pi / 4)
    elif k == Op.TDG:
        _rot(s, 0, ba, -pi / 4)
    elif k == Op.RX:
        _rot(s, ba, 0, t0)
    elif k == Op.RY:
        _rot(s, ba, ba, t0)
    elif k == Op.RZ or k == Op.P:
        _rot(s, 0, ba, t0)
    elif k == Op.U:
        # U3(theta, phi, lam) = e^{i(phi+lam)/2} RZ(phi) RY(theta) RZ(lam)
        _rot(s, 0, ba, g.p2.resolve(params))
        _rot(s, ba, ba, t0)
        _rot(s, 0, ba, g.p1.resolve(params))
    else:
        var bb = _bit(b)
        if k == Op.RXX:
            _rot(s, ba | bb, 0, t0)
        elif k == Op.RYY:
            _rot(s, ba | bb, ba | bb, t0)
        elif k == Op.RZZ:
            _rot(s, 0, ba | bb, t0)
        elif k == Op.CP:
            _rot(s, 0, ba, t0 / 2)
            _rot(s, 0, bb, t0 / 2)
            _rot(s, 0, ba | bb, -t0 / 2)
        elif k == Op.CRZ:
            _rot(s, 0, bb, t0 / 2)
            _rot(s, 0, ba | bb, -t0 / 2)
        elif k == Op.CRX:
            _rot(s, bb, 0, t0 / 2)
            _rot(s, bb, ba, -t0 / 2)
        elif k == Op.CRY:
            _rot(s, bb, bb, t0 / 2)
            _rot(s, bb, ba | bb, -t0 / 2)
        elif k == Op.CH:
            _rot(s, bb, bb, -pi / 4)
            _cliff(s, Op.CZ, a, b)
            _rot(s, bb, bb, pi / 4)
        elif k == Op.CCZ:
            _ccz_steps(s, a, b, g.q2)
        elif k == Op.CCX:
            _cliff(s, Op.H, g.q2)
            _ccz_steps(s, a, b, g.q2)
            _cliff(s, Op.H, g.q2)
        elif k == Op.CSWAP:
            # cswap c, a, b = cx b, a; ccx c, a, b; cx b, a  (c = q0)
            var c = g.q0
            var x = g.q1
            var y = g.q2
            _cliff(s, Op.CX, y, x)
            _cliff(s, Op.H, y)
            _ccz_steps(s, c, x, y)
            _cliff(s, Op.H, y)
            _cliff(s, Op.CX, y, x)
        else:
            raise _unsupported(g, index, "no decomposition into Clifford gates and Pauli rotations")
    return s^


def _unsupported(g: Instruction, index: Int, why: String) -> Error:
    return Error("QM-E435: Pauli propagation cannot take instruction #" + String(index) + " '" + op_name(g.kind) + "': " + why + ". Hint: it takes unitary gates, terminal measurements and X/Y/Z_ERROR, PAULI_CHANNEL_1, DEPOLARIZE1/2 noise on up to 64 qubits; use density_evolve() or sample() for the rest.")


# ----------------------------------------------------------------------------
# The term list
# ----------------------------------------------------------------------------
struct _Terms(Movable, Sized):
    var xs: List[UInt64]
    var zs: List[UInt64]
    var cs: List[Float64]
    var slots: List[Int32]  # reusable open-addressing index, -1 = empty
    var anti: List[Int32]  # reusable scratch for anticommuting indices

    def __init__(out self):
        self.xs = List[UInt64]()
        self.zs = List[UInt64]()
        self.cs = List[Float64]()
        self.slots = List[Int32]()
        self.anti = List[Int32]()

    def __len__(self) -> Int:
        return len(self.cs)


@always_inline
def _hash(x: UInt64, z: UInt64) -> UInt64:
    var h = x * UInt64(0x9E3779B97F4A7C15) ^ (z + UInt64(0x632BE59BD9B4E019))
    h ^= h >> 31
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 29
    return h


def _prepare_slots(mut t: _Terms, need: Int) -> Int:
    """Ensure t.slots has capacity >= cap (power of 2 >= 2*need) and clear [0, cap) to -1."""
    var cap = 16
    while cap < 2 * need:
        cap <<= 1
    if len(t.slots) < cap:
        t.slots.resize(cap, Int32(-1))
    var sp = t.slots.unsafe_ptr()
    for i in range(cap):
        sp[unsafe_offset=i] = Int32(-1)
    return cap


def _rebuild_index(mut t: _Terms, need: Int) -> Int:
    var cap = _prepare_slots(t, need)
    var mask = UInt64(cap - 1)
    var sp = t.slots.unsafe_ptr()
    var xp = t.xs.unsafe_ptr()
    var zp = t.zs.unsafe_ptr()
    for i in range(len(t.cs)):
        var h = _hash(xp[unsafe_offset=i], zp[unsafe_offset=i]) & mask
        while sp[unsafe_offset=Int(h)] >= 0:
            h = (h + 1) & mask
        sp[unsafe_offset=Int(h)] = Int32(i)
    return cap


def _add_merge(mut t: _Terms, cap: Int, x: UInt64, z: UInt64, c: Float64):
    """Add c to string (x, z), appending it if absent (index of size `cap` has room)."""
    var mask = UInt64(cap - 1)
    var sp = t.slots.unsafe_ptr()
    var h = _hash(x, z) & mask
    while True:
        var j = Int(sp[unsafe_offset=Int(h)])
        if j < 0:
            sp[unsafe_offset=Int(h)] = Int32(len(t.cs))
            t.xs.append(x)
            t.zs.append(z)
            t.cs.append(c)
            return
        if t.xs[j] == x and t.zs[j] == z:
            t.cs[j] += c
            return
        h = (h + 1) & mask


def _pc(v: UInt64) -> Int:
    return Int(pop_count(v))


def _cos_sin(theta: Float64) -> Tuple[Float64, Float64]:
    """cos and sin, exactly 0 / +-1 when theta is a multiple of pi/2 to rounding."""
    var r = theta / (pi / 2)
    var n = round(r)
    if abs(n) < 4194304.0 and abs(theta - n * (pi / 2)) <= 4e-16 * max(1.0, abs(theta)):
        var m = Int(n) & 3
        if m == 0: return (1.0, 0.0)
        if m == 1: return (0.0, 1.0)
        if m == 2: return (-1.0, 0.0)
        return (0.0, -1.0)
    return (cos(theta), sin(theta))


@always_inline
def _rot_sign(x: UInt64, z: UInt64, gx: UInt64, gz: UInt64, ag: Int, single_kind: Int) -> Float64:
    """Sign s in {-1, +1} such that -i P G = s (P ^ G) for anticommuting P and G."""
    if single_kind == 1:  # single-qubit Z rotation (gx == 0)
        return 1.0 if (z & gz) != 0 else -1.0
    if single_kind == 2:  # single-qubit X rotation (gz == 0)
        return 1.0 if (x & gx) == 0 else -1.0
    if single_kind == 3:  # single-qubit Y rotation (gx == gz)
        return 1.0 if (x & gx) != 0 else -1.0
    var x3 = x ^ gx
    var z3 = z ^ gz
    var m = _pc(x & z) + ag + 2 * _pc(z & gx) - _pc(x3 & z3)
    return 1.0 if ((m - 1) & 3) == 0 else -1.0


def _apply_rotation(mut t: _Terms, gx: UInt64, gz: UInt64, theta: Float64) -> Int:
    """Heisenberg image of exp(-i theta G/2): P -> cos P + sin (-i P G) on anticommuting P.

    Returns 0 if nothing changed or only signs flipped (no compaction needed),
    1 if pure Clifford rotation (co == 0, only max_weight compaction needed),
    2 if general rotation (full compaction needed).
    """
    var cssn = _cos_sin(theta)
    var co = cssn[0]
    var si = cssn[1]
    var n = len(t.cs)
    if n == 0 or (si == 0.0 and co == 1.0):
        return 0
    # Classify single-qubit generator to skip pop_count in the inner loop.
    var single_kind = 0
    if gx == 0 and gz != 0 and (gz & (gz - 1)) == 0:
        single_kind = 1
    elif gz == 0 and gx != 0 and (gx & (gx - 1)) == 0:
        single_kind = 2
    elif gx == gz and gx != 0 and (gx & (gx - 1)) == 0:
        single_kind = 3
    var ag = _pc(gx & gz)

    # Fast path 1: si == 0, co == -1 -> negate anticommuting coefficients in place.
    if si == 0.0:
        var xp = t.xs.unsafe_ptr()
        var zp = t.zs.unsafe_ptr()
        var cp = t.cs.unsafe_ptr()
        if single_kind == 1:
            for i in range(n):
                if (xp[unsafe_offset=i] & gz) != 0:
                    cp[unsafe_offset=i] = -cp[unsafe_offset=i]
        elif single_kind == 2:
            for i in range(n):
                if (zp[unsafe_offset=i] & gx) != 0:
                    cp[unsafe_offset=i] = -cp[unsafe_offset=i]
        elif single_kind == 3:
            for i in range(n):
                if ((xp[unsafe_offset=i] ^ zp[unsafe_offset=i]) & gx) != 0:
                    cp[unsafe_offset=i] = -cp[unsafe_offset=i]
        else:
            for i in range(n):
                if ((_pc(xp[unsafe_offset=i] & gz) + _pc(zp[unsafe_offset=i] & gx)) & 1) != 0:
                    cp[unsafe_offset=i] = -cp[unsafe_offset=i]
        return 0

    # Fast path 2: co == 0 (theta = +-pi/2) -> bijection on anticommuting strings in place.
    if co == 0.0:
        var xp = t.xs.unsafe_ptr()
        var zp = t.zs.unsafe_ptr()
        var cp = t.cs.unsafe_ptr()
        for i in range(n):
            var x = xp[unsafe_offset=i]
            var z = zp[unsafe_offset=i]
            var anti: Bool
            if single_kind == 1:
                anti = (x & gz) != 0
            elif single_kind == 2:
                anti = (z & gx) != 0
            elif single_kind == 3:
                anti = ((x ^ z) & gx) != 0
            else:
                anti = ((_pc(x & gz) + _pc(z & gx)) & 1) != 0
            if not anti:
                continue
            var sgn = _rot_sign(x, z, gx, gz, ag, single_kind)
            xp[unsafe_offset=i] = x ^ gx
            zp[unsafe_offset=i] = z ^ gz
            cp[unsafe_offset=i] *= si * sgn
        return 1

    # General case: collect anticommuting indices into reusable scratch `t.anti`.
    # Because P -> P ^ G is an involution on anticommuting strings, a partner P ^ G
    # can only collide with another anticommuting string (never a commuting one).
    t.anti.clear()
    if t.anti.capacity() < n:
        t.anti.reserve(n)
    var xp0 = t.xs.unsafe_ptr()
    var zp0 = t.zs.unsafe_ptr()
    if single_kind == 1:
        for i in range(n):
            if (xp0[unsafe_offset=i] & gz) != 0:
                t.anti.append(Int32(i))
    elif single_kind == 2:
        for i in range(n):
            if (zp0[unsafe_offset=i] & gx) != 0:
                t.anti.append(Int32(i))
    elif single_kind == 3:
        for i in range(n):
            if ((xp0[unsafe_offset=i] ^ zp0[unsafe_offset=i]) & gx) != 0:
                t.anti.append(Int32(i))
    else:
        for i in range(n):
            if ((_pc(xp0[unsafe_offset=i] & gz) + _pc(zp0[unsafe_offset=i] & gx)) & 1) != 0:
                t.anti.append(Int32(i))
    var k = len(t.anti)
    if k == 0:
        return 0

    # Index ONLY the k anticommuting strings in the reusable Int32 slot table.
    var cap = _prepare_slots(t, k)
    var mask = UInt64(cap - 1)
    var sp = t.slots.unsafe_ptr()
    var ap = t.anti.unsafe_ptr()
    var xp1 = t.xs.unsafe_ptr()  # taken again: _prepare_slots(t, ...) ends the lifetime of xp0 and zp0
    var zp1 = t.zs.unsafe_ptr()
    for a in range(k):
        var i = Int(ap[unsafe_offset=a])
        var h = _hash(xp1[unsafe_offset=i], zp1[unsafe_offset=i]) & mask
        while sp[unsafe_offset=Int(h)] >= 0:
            h = (h + 1) & mask
        sp[unsafe_offset=Int(h)] = Int32(i)

    # Pre-size arrays to n + k so raw pointers stay valid while appending unmatched partners.
    t.xs.resize(n + k, UInt64(0))
    t.zs.resize(n + k, UInt64(0))
    t.cs.resize(n + k, 0.0)
    var xp = t.xs.unsafe_ptr()
    var zp = t.zs.unsafe_ptr()
    var cp = t.cs.unsafe_ptr()
    var w = n
    for a in range(k):
        var i = Int(ap[unsafe_offset=a])
        var x = xp[unsafe_offset=i]
        var z = zp[unsafe_offset=i]
        var x3 = x ^ gx
        var z3 = z ^ gz
        var h = _hash(x3, z3) & mask
        var found = -1
        while True:
            var j = Int(sp[unsafe_offset=Int(h)])
            if j < 0:
                break
            if xp[unsafe_offset=j] == x3 and zp[unsafe_offset=j] == z3:
                found = j
                break
            h = (h + 1) & mask
        if found >= 0:
            if i < found:
                var s = si * _rot_sign(x, z, gx, gz, ag, single_kind)
                var ci = cp[unsafe_offset=i]
                var cj = cp[unsafe_offset=found]
                cp[unsafe_offset=i] = co * ci - s * cj
                cp[unsafe_offset=found] = co * cj + s * ci
        else:
            var ci = cp[unsafe_offset=i]
            var s = si * _rot_sign(x, z, gx, gz, ag, single_kind)
            cp[unsafe_offset=i] = ci * co
            xp[unsafe_offset=w] = x3
            zp[unsafe_offset=w] = z3
            cp[unsafe_offset=w] = ci * s
            w += 1
    t.xs.resize(w, UInt64(0))
    t.zs.resize(w, UInt64(0))
    t.cs.resize(w, 0.0)
    return 2


def _pc2(v: Int) -> Int:
    return (v & 1) + ((v >> 1) & 1)


def _apply_clifford(mut t: _Terms, kind: Int, a: Int, b: Int) raises:
    """Heisenberg image G^dag P G with specialized fast paths and 16-entry table fallback."""
    var n = len(t.cs)
    if n == 0 or kind == Op.I:
        return
    var xp = t.xs.unsafe_ptr()
    var zp = t.zs.unsafe_ptr()
    var cp = t.cs.unsafe_ptr()
    var ba = UInt64(a)
    var ma = UInt64(1) << ba
    if kind == Op.H:
        for i in range(n):
            var x = xp[unsafe_offset=i]
            var z = zp[unsafe_offset=i]
            var diff = (x ^ z) & ma
            if diff != 0:
                xp[unsafe_offset=i] = x ^ diff
                zp[unsafe_offset=i] = z ^ diff
            elif (x & ma) != 0:
                cp[unsafe_offset=i] = -cp[unsafe_offset=i]
        return
    if kind == Op.S:
        for i in range(n):
            var x = xp[unsafe_offset=i]
            if (x & ma) != 0:
                var z = zp[unsafe_offset=i]
                if (z & ma) == 0:
                    cp[unsafe_offset=i] = -cp[unsafe_offset=i]
                zp[unsafe_offset=i] = z ^ ma
        return
    if kind == Op.SDG:
        for i in range(n):
            var x = xp[unsafe_offset=i]
            if (x & ma) != 0:
                var z = zp[unsafe_offset=i]
                if (z & ma) != 0:
                    cp[unsafe_offset=i] = -cp[unsafe_offset=i]
                zp[unsafe_offset=i] = z ^ ma
        return
    if kind == Op.X:
        for i in range(n):
            if (zp[unsafe_offset=i] & ma) != 0:
                cp[unsafe_offset=i] = -cp[unsafe_offset=i]
        return
    if kind == Op.Z:
        for i in range(n):
            if (xp[unsafe_offset=i] & ma) != 0:
                cp[unsafe_offset=i] = -cp[unsafe_offset=i]
        return
    if kind == Op.Y:
        for i in range(n):
            if ((xp[unsafe_offset=i] ^ zp[unsafe_offset=i]) & ma) != 0:
                cp[unsafe_offset=i] = -cp[unsafe_offset=i]
        return
    if kind == Op.CX:
        var bb = UInt64(b)
        var mb = UInt64(1) << bb
        for i in range(n):
            var x = xp[unsafe_offset=i]
            var z = zp[unsafe_offset=i]
            var xa = (x >> ba) & 1
            var zb = (z >> bb) & 1
            if (xa | zb) == 0:
                continue
            if xa != 0:
                xp[unsafe_offset=i] = x ^ mb
            if zb != 0:
                zp[unsafe_offset=i] = z ^ ma
            if (xa & zb) != 0 and (((x >> bb) ^ (z >> ba)) & 1) == 0:
                cp[unsafe_offset=i] = -cp[unsafe_offset=i]
        return
    if kind == Op.CZ:
        var bb = UInt64(b)
        for i in range(n):
            var x = xp[unsafe_offset=i]
            var xa = (x >> ba) & 1
            var xb = (x >> bb) & 1
            if (xa | xb) == 0:
                continue
            var z = zp[unsafe_offset=i]
            if (xa & xb) != 0 and (((z >> ba) ^ (z >> bb)) & 1) != 0:
                cp[unsafe_offset=i] = -cp[unsafe_offset=i]
            zp[unsafe_offset=i] = z ^ ((xa << bb) | (xb << ba))
        return
    if kind == Op.SWAP:
        var bb = UInt64(b)
        var mb = UInt64(1) << bb
        for i in range(n):
            var x = xp[unsafe_offset=i]
            var z = zp[unsafe_offset=i]
            if (((x >> ba) ^ (x >> bb)) & 1) != 0:
                xp[unsafe_offset=i] = x ^ ma ^ mb
            if (((z >> ba) ^ (z >> bb)) & 1) != 0:
                zp[unsafe_offset=i] = z ^ ma ^ mb
        return

    var two = b >= 0
    # images of X_a, Z_a, X_b, Z_b as (u, v, k): local bits (bit 0 = a, bit 1 = b)
    var iu = SIMD[DType.int64, 4](0)
    var iv = SIMD[DType.int64, 4](0)
    var ik = SIMD[DType.int64, 4](0)
    var nimg = 4 if two else 2
    for idx in range(nimg):
        var xa = 0
        var za = 0
        var xb = 0
        var zb = 0
        var k = 0
        if not clifford_heisenberg(kind, idx, xa, za, xb, zb, k):
            raise Error("QM-E435: Pauli propagation has no Clifford table entry for '" + op_name(kind) + "'. Hint: report it; the decomposition named a gate the table does not hold.")
        iu[idx] = Int64(xa | (xb << 1))
        iv[idx] = Int64(za | (zb << 1))
        ik[idx] = Int64(k)
    var out_u = List[Int](length=16, fill=0)
    var out_v = List[Int](length=16, fill=0)
    var out_s = List[Float64](length=16, fill=1.0)
    for p in range(16):
        if not two and p >= 4:
            break
        var kk = (p & 1) & ((p >> 1) & 1)
        kk += ((p >> 2) & 1) & ((p >> 3) & 1)
        var u = 0
        var v = 0
        # X_a^xa Z_a^za X_b^xb Z_b^zb, images multiplied in this order
        for idx in range(nimg):
            if ((p >> idx) & 1) == 0:
                continue
            kk += Int(ik[idx]) + 2 * _pc2(v & Int(iu[idx]))
            u ^= Int(iu[idx])
            v ^= Int(iv[idx])
        var e = kk - _pc2(u & v)
        out_u[p] = u
        out_v[p] = v
        out_s[p] = -1.0 if (e & 2) != 0 else 1.0
    var oup = out_u.unsafe_ptr()
    var ovp = out_v.unsafe_ptr()
    var osp = out_s.unsafe_ptr()
    var bb = UInt64(b) if two else UInt64(0)
    var clear = ~(ma | (_bit(b) if two else UInt64(0)))
    for i in range(n):
        var x = xp[unsafe_offset=i]
        var z = zp[unsafe_offset=i]
        var p = Int((x >> ba) & 1) | (Int((z >> ba) & 1) << 1)
        if two:
            p |= (Int((x >> bb) & 1) << 2) | (Int((z >> bb) & 1) << 3)
        if p == 0:
            continue
        var u = oup[unsafe_offset=p]
        var v = ovp[unsafe_offset=p]
        var nxv = (x & clear) | (UInt64(u & 1) << ba)
        var nzv = (z & clear) | (UInt64(v & 1) << ba)
        if two:
            nxv |= UInt64((u >> 1) & 1) << bb
            nzv |= UInt64((v >> 1) & 1) << bb
        xp[unsafe_offset=i] = nxv
        zp[unsafe_offset=i] = nzv
        cp[unsafe_offset=i] *= osp[unsafe_offset=p]


def _check_prob(p: Float64, g: Instruction, index: Int) raises:
    if not (p >= 0.0 and p <= 1.0):
        raise Error("QM-E450: instruction #" + String(index) + " '" + op_name(g.kind) + "' has probability " + String(p) + ". Hint: probabilities must lie in [0, 1].")


def _apply_noise(mut t: _Terms, g: Instruction, params: List[Float64], index: Int) raises:
    """Adjoint of a Pauli channel: each string times 1 - 2 * P(anticommuting Pauli)."""
    var k = g.kind
    var a = g.q0
    var ba = UInt64(a)
    var p = g.p0.resolve(params)
    _check_prob(p, g, index)
    var px = 0.0
    var py = 0.0
    var pz = 0.0
    if k == Op.X_ERROR: px = p
    elif k == Op.Y_ERROR: py = p
    elif k == Op.Z_ERROR: pz = p
    elif k == Op.DEPOLARIZE1:
        px = p / 3.0; py = p / 3.0; pz = p / 3.0
    elif k == Op.PAULI_CHANNEL_1:
        px = p
        py = g.p1.resolve(params)
        pz = g.p2.resolve(params)
        _check_prob(py, g, index)
        _check_prob(pz, g, index)
        _check_prob(px + py + pz, g, index)
    var n = len(t.cs)
    var xp = t.xs.unsafe_ptr()
    var zp = t.zs.unsafe_ptr()
    var cp = t.cs.unsafe_ptr()
    if k == Op.DEPOLARIZE2:
        var mask = _bit(a) | _bit(g.q1)
        var f2 = 1.0 - 16.0 * p / 15.0
        for i in range(n):
            if ((xp[unsafe_offset=i] | zp[unsafe_offset=i]) & mask) != 0:
                cp[unsafe_offset=i] *= f2
        return
    # factor for local X, Y, Z on qubit a
    var fx = 1.0 - 2.0 * (py + pz)
    var fy = 1.0 - 2.0 * (px + pz)
    var fz = 1.0 - 2.0 * (px + py)
    var ma = UInt64(1) << ba
    for i in range(n):
        var hx = (xp[unsafe_offset=i] & ma) != 0
        var hz = (zp[unsafe_offset=i] & ma) != 0
        if hx and hz: cp[unsafe_offset=i] *= fy
        elif hx: cp[unsafe_offset=i] *= fx
        elif hz: cp[unsafe_offset=i] *= fz


def _compact(mut t: _Terms, opts: PropagationOptions, mut res: PropagationResult):
    var n = len(t.cs)
    var xp = t.xs.unsafe_ptr()
    var zp = t.zs.unsafe_ptr()
    var cp = t.cs.unsafe_ptr()
    var w = 0
    if not opts.truncates():
        for i in range(n):
            var c = cp[unsafe_offset=i]
            if c == 0.0:
                continue
            if w != i:
                xp[unsafe_offset=w] = xp[unsafe_offset=i]
                zp[unsafe_offset=w] = zp[unsafe_offset=i]
                cp[unsafe_offset=w] = c
            w += 1
    else:
        var min_c = opts.min_abs_coeff
        var max_w = opts.max_weight
        var disc_sum = res.discarded_abs_sum
        var disc_cnt = res.discarded_terms
        for i in range(n):
            var c = cp[unsafe_offset=i]
            if c == 0.0:
                continue
            var ac = abs(c)
            var drop = ac < min_c
            if not drop and max_w >= 0:
                drop = _pc(xp[unsafe_offset=i] | zp[unsafe_offset=i]) > max_w
            if drop:
                disc_sum += ac
                disc_cnt += 1
                continue
            if w != i:
                xp[unsafe_offset=w] = xp[unsafe_offset=i]
                zp[unsafe_offset=w] = zp[unsafe_offset=i]
                cp[unsafe_offset=w] = c
            w += 1
        res.discarded_abs_sum = disc_sum
        res.discarded_terms = disc_cnt
    if w != n:
        t.xs.resize(w, UInt64(0))
        t.zs.resize(w, UInt64(0))
        t.cs.resize(w, 0.0)


def _check_circuit(c: Circuit) raises:
    """Refuse what Pauli propagation does not take, before any work."""
    if c.num_qubits > PP_MAX_QUBITS:
        raise Error("QM-E435: Pauli propagation takes at most " + String(PP_MAX_QUBITS) + " qubits; the circuit has " + String(c.num_qubits) + ". Hint: Pauli strings are bit-packed into 64 qubits; use the stabilizer simulator for wider Clifford circuits.")
    var measured = List[Bool](length=c.num_qubits, fill=False)
    for i in range(len(c.ops)):
        ref g = c.ops[i]
        var k = g.kind
        if k == Op.BARRIER or k == Op.TICK or k == Op.DETECTOR or k == Op.OBSERVABLE:
            continue
        if g.cond >= 0:
            raise _unsupported(g, i, "it is classically conditioned")
        if k == Op.MEASURE:
            measured[g.q0] = True
            continue
        if k == Op.RESET:
            raise _unsupported(g, i, "resets are not taken")
        var ok = op_is_unitary(k) or k == Op.X_ERROR or k == Op.Y_ERROR or k == Op.Z_ERROR or k == Op.DEPOLARIZE1 or k == Op.DEPOLARIZE2 or k == Op.PAULI_CHANNEL_1
        if not ok:
            if op_is_noise(k):
                raise _unsupported(g, i, "only X/Y/Z_ERROR, PAULI_CHANNEL_1 and DEPOLARIZE1/2 noise is taken")
            raise _unsupported(g, i, "not a unitary gate or a Pauli channel")
        for j in range(op_arity(k)):
            if measured[g.qubit(j)]:
                raise _unsupported(g, i, "it acts on qubit " + String(g.qubit(j)) + " after that qubit was measured (mid-circuit measurement)")


def propagate_pauli(
    circuit: Circuit,
    observable: PauliSum,
    options: PropagationOptions = PropagationOptions(),
    params: List[Float64] = List[Float64](),
) raises -> PropagationResult:
    """U^dag O U by Pauli propagation and its expectation in |0^n>, with the error bound.

    The result holds the expectation, the propagated observable, and
    `discarded_abs_sum`, an upper bound on |exact - expectation| (module doc).
    """
    circuit.validate()
    if len(params) != circuit.num_params():
        raise Error("QM-E101: circuit has " + String(circuit.num_params()) + " parameters " + circuit.param_names_str() + " but " + String(len(params)) + " values were given.")
    check_finite_values(params)
    circuit.check_finite_angles(params)
    _check_circuit(circuit)
    if options.max_terms < 1:
        raise Error("QM-E436: max_terms = " + String(options.max_terms) + " leaves no room for the observable. Hint: pass max_terms >= 1 (the default is 2^22).")
    if observable.num_qubits() > circuit.num_qubits:
        raise Error("QM-E405: the observable acts on qubit " + String(observable.num_qubits() - 1) + " but the circuit has " + String(circuit.num_qubits) + " qubits. Hint: Pauli indices are 0-based; widen the circuit or fix the observable.")
    var t = _Terms()
    for ref term in observable.terms:
        t.xs.append(term.x)
        t.zs.append(term.z)
        t.cs.append(term.coeff)
    # merge repeated strings of the input (PauliSum.add merges, but the list is public)
    var xs0 = t.xs.copy()
    var zs0 = t.zs.copy()
    var cs0 = t.cs.copy()
    t.xs.clear(); t.zs.clear(); t.cs.clear()
    var cap0 = _rebuild_index(t, len(cs0))
    for i in range(len(cs0)):
        _add_merge(t, cap0, xs0[i], zs0[i], cs0[i])
    var res = PropagationResult()
    _compact(t, options, res)
    res.peak_terms = len(t)
    var i = len(circuit.ops) - 1
    while i >= 0:
        ref g = circuit.ops[i]
        var k = g.kind
        if op_is_unitary(k):
            var steps = _steps(g, params, i)
            var j = len(steps) - 1
            while j >= 0:
                var s = steps[j]
                if s.rot:
                    var rc = _apply_rotation(t, s.gx, s.gz, s.theta)
                    if rc == 2 or (rc == 1 and options.max_weight >= 0):
                        _compact(t, options, res)
                else:
                    _apply_clifford(t, s.kind, s.a, s.b)
                    if options.max_weight >= 0:
                        _compact(t, options, res)
                if len(t) > options.max_terms:
                    raise Error("QM-E436: Pauli propagation holds " + String(len(t)) + " Pauli strings after instruction #" + String(i) + " '" + op_name(k) + "', above max_terms = " + String(options.max_terms) + ". Hint: truncate (min_abs_coeff, max_weight) and read the reported error bound, or raise max_terms if memory allows (up to about 140 bytes per string of max_terms at the peak).")
                j -= 1
        elif op_is_noise(k):
            _apply_noise(t, g, params, i)
            _compact(t, options, res)
        res.peak_terms = max(res.peak_terms, len(t))
        i -= 1
    var e = 0.0
    var n_out = len(t.cs)
    res.observable.terms = List[PauliTerm](capacity=n_out)
    var xp = t.xs.unsafe_ptr()
    var zp = t.zs.unsafe_ptr()
    var cp = t.cs.unsafe_ptr()
    for j in range(n_out):
        var c = cp[unsafe_offset=j]
        var x = xp[unsafe_offset=j]
        if x == 0:
            e += c
        res.observable.terms.append(PauliTerm(c, x, zp[unsafe_offset=j]))
    res.expectation = e
    return res^
