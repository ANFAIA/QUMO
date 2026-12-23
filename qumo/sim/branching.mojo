"""Stabilizer branching: near-Clifford circuits past the state-vector limit.

The idea of QDK 1.32's `BranchingState`: the state is C sum_x a_x |x>, one shared
Clifford frame C (an inverse tableau) and a sparse list of amplitudes. Clifford
gates change only the frame, whatever the number of branches. A non-Clifford
rotation exp(-i t/2 P) first maps P to P' = C^dag P C and then acts on the sparse
part, at most doubling it. So the cost is 2^(non-Clifford rotations that do not
commute), not 2^n: hundreds of qubits with a few T gates are cheap, and a generic
circuit with many T gates hits the limit of 2^20 branches (QM-E412).

Measurements project the sparse part. QDK's version keeps the projected pairs, so
a measurement can double the list; here the frame takes the projection instead:
with P' = C^dag Z_q C non-diagonal, the same column operations the tableau
simulator uses for a random outcome turn P' into a diagonal Pauli, each projected
pair collapses to one string, and measuring never grows the list.

Pauli noise and classical feed-forward run shot by shot as on the tableau.
"""

from std.bit import pop_count, count_trailing_zeros
from std.math import pi, cos, sin, sqrt
from qumo.ir.gates import Op, op_name, op_arity, op_is_unitary, op_is_noise, op_is_annotation
from qumo.ir.circuit import Circuit, Instruction, check_shots
from qumo.core.rng import Rng
from qumo.sim.stabilizer import TableauSimulator, bound_instruction
from qumo.sim.runner import SampleResult
from qumo.ir.gateset import GateSet
from qumo.ir.gateset import expand_rule
from max.algorithm import parallelize

comptime MAX_BRANCHES = 1 << 20
comptime AMPLITUDE_EPSILON = 1e-14
comptime KEY_WORDS = 8  # up to 512 qubits


@fieldwise_init
struct _Key(Equatable, ImplicitlyCopyable):
    """A computational basis state, or an X / Z mask."""

    var w: SIMD[DType.uint64, KEY_WORDS]

    @staticmethod
    def zero() -> _Key:
        return _Key(SIMD[DType.uint64, KEY_WORDS](0))

    def bit(self, q: Int) -> Int:
        return Int((self.w[q >> 6] >> UInt64(q & 63)) & 1)

    def flip(mut self, q: Int):
        self.w[q >> 6] = self.w[q >> 6] ^ (UInt64(1) << UInt64(q & 63))

    def __eq__(self, o: _Key) -> Bool:
        return all(self.w.eq(o.w))

    def is_zero(self) -> Bool:
        return all(self.w.eq(0))

    @always_inline
    def parity_with(self, o: _Key) -> Int:
        return Int(pop_count(self.w & o.w).reduce_add()) & 1


@always_inline
def _hash_key(k: _Key, nw: Int) -> UInt64:
    var h = k.w[0]
    if nw > 1:
        for i in range(1, nw):
            h ^= k.w[i] * UInt64(0x9E3779B97F4A7C15) + (h << 6) + (h >> 2)
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    h *= UInt64(0x94D049BB133111EB)
    h ^= h >> 31
    return h


@always_inline
def _eq_key(a: _Key, b: _Key, nw: Int) -> Bool:
    if nw == 1:
        return a.w[0] == b.w[0]
    return all(a.w.eq(b.w))


@fieldwise_init
struct _Pauli(ImplicitlyCopyable):
    """i^k X^x Z^z."""

    var k: Int
    var x: _Key
    var z: _Key

    def times(self, o: _Pauli) -> _Pauli:
        # X^a Z^b X^c Z^d = (-1)^(b.c) X^(a+c) Z^(b+d)
        var sign = self.z.parity_with(o.x)
        return _Pauli((self.k + o.k + 2 * sign) & 3, _Key(self.x.w ^ o.x.w), _Key(self.z.w ^ o.z.w))


struct BranchingSimulator(Copyable):
    var frame: TableauSimulator
    var keys: List[_Key]
    var re: List[Float64]
    var im: List[Float64]
    var slots: List[Int32]
    var index_valid: Bool
    var peak: Int

    def __init__(out self, num_qubits: Int, seed: UInt64 = 0) raises:
        if num_qubits > KEY_WORDS * 64:
            raise Error("QM-E413: stabilizer branching handles up to " + String(KEY_WORDS * 64) + " qubits, got " + String(num_qubits) + ". Hint: run Clifford circuits on the tableau simulator.")
        self.frame = TableauSimulator(num_qubits, seed)
        self.keys = List[_Key]()
        self.keys.append(_Key.zero())
        self.re = [1.0]
        self.im = [0.0]
        self.slots = List[Int32]()
        self.index_valid = False
        self.peak = 1

    def num_branches(self) -> Int:
        return len(self.keys)

    def _ensure_index(mut self, min_entries: Int):
        var cap = 16
        while cap < 2 * min_entries:
            cap *= 2
        if self.index_valid and len(self.slots) >= cap:
            return
        if len(self.slots) < cap or len(self.slots) > 4 * cap:
            self.slots = List[Int32](length=cap, fill=Int32(-1))
        else:
            cap = len(self.slots)
            var sp = self.slots.unsafe_ptr().as_unsafe_any_origin()
            var neg8 = SIMD[DType.int32, 8](-1)
            var i = 0
            while i + 8 <= cap:
                sp.unsafe_store(i, neg8)
                i += 8
            while i < cap:
                sp[unsafe_offset=i] = Int32(-1)
                i += 1
        var sp = self.slots.unsafe_ptr().as_unsafe_any_origin()
        var kp = self.keys.unsafe_ptr()
        var mask = UInt64(cap - 1)
        var nw = self.frame.nw
        var n = len(self.keys)
        for j in range(n):
            var h = _hash_key(kp[unsafe_offset=j], nw) & mask
            while sp[unsafe_offset=Int(h)] >= 0:
                h = (h + 1) & mask
            sp[unsafe_offset=Int(h)] = Int32(j)
        _ = len(self.slots); _ = len(self.keys)
        self.index_valid = True

    @always_inline
    def _lookup(self, key: _Key, nw: Int) -> Int:
        var sp = self.slots.unsafe_ptr()
        var kp = self.keys.unsafe_ptr()
        var mask = UInt64(len(self.slots) - 1)
        var h = _hash_key(key, nw) & mask
        while True:
            var j = Int(sp[unsafe_offset=Int(h)])
            if j < 0:
                return -1
            if _eq_key(kp[unsafe_offset=j], key, nw):
                return j
            h = (h + 1) & mask

    def _row(self, row: Int) -> _Pauli:
        """Tableau row as i^k X^x Z^z."""
        var nw = self.frame.nw
        var x = _Key.zero()
        var z = _Key.zero()
        var xp = self.frame.xs.unsafe_ptr()
        var zp = self.frame.zs.unsafe_ptr()
        var off = row * nw
        for w in range(nw):
            x.w[w] = xp[unsafe_offset=off + w]
            z.w[w] = zp[unsafe_offset=off + w]
        var ny = Int(pop_count(x.w & z.w).reduce_add())
        # letters to XZ form: Y = i X Z
        return _Pauli((2 * Int(self.frame.signs[row]) + ny) & 3, x, z)

    def preimage(self, xmask: _Key, zmask: _Key) -> _Pauli:
        """C^dag P C for the Hermitian letter product with these masks."""
        var n = self.frame.n
        var nw = self.frame.nw
        var out = _Pauli(0, _Key.zero(), _Key.zero())
        for w in range(nw):
            var comb = xmask.w[w] | zmask.w[w]
            while comb != 0:
                var bit = Int(count_trailing_zeros(comb))
                var m = UInt64(1) << UInt64(bit)
                comb ^= m
                var q = w * 64 + bit
                var xb = (xmask.w[w] & m) != 0
                var zb = (zmask.w[w] & m) != 0
                if xb:
                    out = out.times(self._row(q))
                if zb:
                    out = out.times(self._row(n + q))
                if xb and zb:
                    out.k = (out.k + 1) & 3  # Y = i X Z
        return out

    def _compact_and_check(mut self) raises:
        var n = len(self.keys)
        var kp = self.keys.unsafe_ptr().as_unsafe_any_origin()
        var rp = self.re.unsafe_ptr().as_unsafe_any_origin()
        var ip = self.im.unsafe_ptr().as_unsafe_any_origin()
        comptime EPS2 = AMPLITUDE_EPSILON * AMPLITUDE_EPSILON
        var w = 0
        for j in range(n):
            var r = rp[unsafe_offset=j]
            var im = ip[unsafe_offset=j]
            if r * r + im * im > EPS2:
                if w != j:
                    kp[unsafe_offset=w] = kp[unsafe_offset=j]
                    rp[unsafe_offset=w] = r
                    ip[unsafe_offset=w] = im
                w += 1
        _ = len(self.keys); _ = len(self.re); _ = len(self.im)
        if w < n:
            self.keys.resize(w, _Key.zero())
            self.re.resize(w, 0.0)
            self.im.resize(w, 0.0)
            self.index_valid = False
        if w > MAX_BRANCHES:
            raise Error("QM-E412: stabilizer branching passed " + String(MAX_BRANCHES) + " branches. Hint: the circuit has too many non-commuting non-Clifford gates; use the state vector, or fewer rotations.")
        self.peak = max(self.peak, w)

    def _apply_linear(mut self, cr: Float64, ci: Float64, pr: Float64, pi_: Float64, p: _Pauli) raises:
        """|phi> <- (c + d P)|phi>, c = cr + i ci, d = pr + i pi_."""
        # i^k
        var ir = 1.0 if p.k == 0 else (-1.0 if p.k == 2 else 0.0)
        var ii = 1.0 if p.k == 1 else (-1.0 if p.k == 3 else 0.0)
        var dr = pr * ir - pi_ * ii
        var di = pr * ii + pi_ * ir
        var orig_n = len(self.keys)
        if p.x.is_zero():
            # Diagonal Pauli: key ^ 0 == key, purely in-place with zero hashing.
            var kp = self.keys.unsafe_ptr()
            var rp = self.re.unsafe_ptr().as_unsafe_any_origin()
            var ip = self.im.unsafe_ptr().as_unsafe_any_origin()
            for j in range(orig_n):
                var ar = rp[unsafe_offset=j]
                var ai = ip[unsafe_offset=j]
                var sign = -1.0 if p.z.parity_with(kp[unsafe_offset=j]) == 1 else 1.0
                var mr = cr + sign * dr
                var mi = ci + sign * di
                rp[unsafe_offset=j] = mr * ar - mi * ai
                ip[unsafe_offset=j] = mr * ai + mi * ar
            _ = len(self.keys); _ = len(self.re); _ = len(self.im)
            self._compact_and_check()
            return
        # Non-diagonal Pauli: key -> key ^ p.x is an involution on distinct keys.
        var nw = self.frame.nw
        self._ensure_index(2 * orig_n)
        var mask = UInt64(len(self.slots) - 1)
        self.keys.reserve(2 * orig_n)
        self.re.reserve(2 * orig_n)
        self.im.reserve(2 * orig_n)
        for j in range(orig_n):
            var key = self.keys[j]
            var partner_key = _Key(key.w ^ p.x.w)
            var at = self._lookup(partner_key, nw)
            if at >= 0:
                if at < j:
                    continue
                var ar = self.re[j]
                var ai = self.im[j]
                var br = self.re[at]
                var bi = self.im[at]
                var sj = -1.0 if p.z.parity_with(key) == 1 else 1.0
                var sa = -1.0 if p.z.parity_with(partner_key) == 1 else 1.0
                self.re[j] = (cr * ar - ci * ai) + sa * (dr * br - di * bi)
                self.im[j] = (cr * ai + ci * ar) + sa * (dr * bi + di * br)
                self.re[at] = (cr * br - ci * bi) + sj * (dr * ar - di * ai)
                self.im[at] = (cr * bi + ci * br) + sj * (dr * ai + di * ar)
            else:
                var ar = self.re[j]
                var ai = self.im[j]
                self.re[j] = cr * ar - ci * ai
                self.im[j] = cr * ai + ci * ar
                var sj = -1.0 if p.z.parity_with(key) == 1 else 1.0
                var nr = sj * (dr * ar - di * ai)
                var ni = sj * (dr * ai + di * ar)
                var new_idx = len(self.keys)
                self.keys.append(partner_key)
                self.re.append(nr)
                self.im.append(ni)
                var h = _hash_key(partner_key, nw) & mask
                while self.slots[Int(h)] >= 0:
                    h = (h + 1) & mask
                self.slots[Int(h)] = Int32(new_idx)
        self._compact_and_check()

    def _normalize(mut self):
        var n = len(self.keys)
        var rp = self.re.unsafe_ptr().as_unsafe_any_origin()
        var ip = self.im.unsafe_ptr().as_unsafe_any_origin()
        var s4 = SIMD[DType.float64, 4](0.0)
        var j = 0
        while j + 4 <= n:
            var r = rp.unsafe_load[width=4](j)
            var im = ip.unsafe_load[width=4](j)
            s4 += r * r + im * im
            j += 4
        var s = s4.reduce_add()
        while j < n:
            var r = rp[unsafe_offset=j]
            var im = ip[unsafe_offset=j]
            s += r * r + im * im
            j += 1
        var f = 1.0 / sqrt(s)
        j = 0
        while j + 4 <= n:
            rp.unsafe_store(j, rp.unsafe_load[width=4](j) * f)
            ip.unsafe_store(j, ip.unsafe_load[width=4](j) * f)
            j += 4
        while j < n:
            rp[unsafe_offset=j] *= f
            ip[unsafe_offset=j] *= f
            j += 1
        _ = len(self.re); _ = len(self.im)

    def rotate(mut self, theta: Float64, xmask: _Key, zmask: _Key) raises:
        """exp(-i theta/2 P) on the physical state."""
        var p = self.preimage(xmask, zmask)
        self._apply_linear(cos(theta / 2), 0.0, 0.0, -sin(theta / 2), p)
        self._normalize()

    def rotate_axis(mut self, axis: Int, q: Int, theta: Float64) raises:
        """1 X, 2 Y, 3 Z."""
        var x = _Key.zero()
        var z = _Key.zero()
        if axis == 1 or axis == 2:
            x.flip(q)
        if axis == 3 or axis == 2:
            z.flip(q)
        self.rotate(theta, x, z)

    def expectation_pauli(self, xmask: _Key, zmask: _Key) -> Float64:
        """<psi|P|psi> for the Hermitian letter product with these masks."""
        var p = self.preimage(xmask, zmask)
        return self._expect(p)

    def _expect(self, p: _Pauli) -> Float64:
        var n = len(self.keys)
        var ir = 1.0 if p.k == 0 else (-1.0 if p.k == 2 else 0.0)
        var ii = 1.0 if p.k == 1 else (-1.0 if p.k == 3 else 0.0)
        var kp = self.keys.unsafe_ptr()
        var rp = self.re.unsafe_ptr()
        var ip = self.im.unsafe_ptr()
        if p.x.is_zero():
            var total = 0.0
            for j in range(n):
                var sign = -1.0 if p.z.parity_with(kp[unsafe_offset=j]) == 1 else 1.0
                var ar = rp[unsafe_offset=j]
                var ai = ip[unsafe_offset=j]
                total += sign * ir * (ar * ar + ai * ai)
            _ = len(self.keys); _ = len(self.re); _ = len(self.im)
            return total
        var nw = self.frame.nw
        if self.index_valid:
            var total = 0.0
            for j in range(n):
                var key = kp[unsafe_offset=j]
                var at = self._lookup(_Key(key.w ^ p.x.w), nw)
                if at < 0:
                    continue
                var sign = -1.0 if p.z.parity_with(key) == 1 else 1.0
                var ar = rp[unsafe_offset=j]
                var ai = ip[unsafe_offset=j]
                var br = sign * (ir * ar - ii * ai)
                var bi = sign * (ir * ai + ii * ar)
                total += rp[unsafe_offset=at] * br + ip[unsafe_offset=at] * bi
            _ = len(self.keys); _ = len(self.re); _ = len(self.im); _ = len(self.slots)
            return total
        # Local flat Int32 table when index_valid is False (self is immutable here).
        var cap = 16
        while cap < 2 * n:
            cap *= 2
        var loc = List[Int32](length=cap, fill=Int32(-1))
        var sp = loc.unsafe_ptr().as_unsafe_any_origin()
        var mask = UInt64(cap - 1)
        for j in range(n):
            var h = _hash_key(kp[unsafe_offset=j], nw) & mask
            while sp[unsafe_offset=Int(h)] >= 0:
                h = (h + 1) & mask
            sp[unsafe_offset=Int(h)] = Int32(j)
        var total = 0.0
        for j in range(n):
            var key = kp[unsafe_offset=j]
            var target = _Key(key.w ^ p.x.w)
            var h = _hash_key(target, nw) & mask
            var at = -1
            while True:
                var idx = Int(sp[unsafe_offset=Int(h)])
                if idx < 0:
                    break
                if _eq_key(kp[unsafe_offset=idx], target, nw):
                    at = idx
                    break
                h = (h + 1) & mask
            if at < 0:
                continue
            var sign = -1.0 if p.z.parity_with(key) == 1 else 1.0
            var ar = rp[unsafe_offset=j]
            var ai = ip[unsafe_offset=j]
            var br = sign * (ir * ar - ii * ai)
            var bi = sign * (ir * ai + ii * ar)
            total += rp[unsafe_offset=at] * br + ip[unsafe_offset=at] * bi
        _ = len(loc); _ = len(self.keys); _ = len(self.re); _ = len(self.im)
        return total

    def measure(mut self, q: Int, mut rng: Rng) raises -> Int:
        """Z measurement; the list of branches never grows."""
        var n = self.frame.n
        var nw = self.frame.nw
        var row = n + q
        var p = self._row(row)
        if not p.x.is_zero() and not self.index_valid:
            self._ensure_index(2 * len(self.keys))
        var e = self._expect(p)
        var p0 = max(0.0, min(1.0, (1.0 + e) / 2))
        var outcome = 0 if rng.uniform() < p0 else 1
        var prob = p0 if outcome == 0 else 1.0 - p0
        if prob < 1e-300:
            outcome = 1 - outcome
        # project: (1 +- P)/2 on the sparse part
        self._apply_linear(0.5, 0.0, 0.5 if outcome == 0 else -0.5, 0.0, p)
        self._normalize()
        if p.x.is_zero():
            return outcome
        # make P diagonal: the frame absorbs the projection, as in TableauSimulator.measure
        var pivot = -1
        for w in range(nw):
            if p.x.w[w] != 0:
                pivot = w * 64 + Int(count_trailing_zeros(p.x.w[w]))
                break
        var fan = p.x
        fan.flip(pivot)
        for w in range(nw):
            var fw = fan.w[w]
            while fw != 0:
                var bit = Int(count_trailing_zeros(fw))
                fw ^= UInt64(1) << UInt64(bit)
                self.frame._col_cx(pivot, w * 64 + bit)
        var yy = p.z.bit(pivot) == 1
        if yy:
            self.frame._col_hyz(pivot)
        else:
            self.frame._col_h(pivot)
        # the same gates on the sparse part: |phi'> = G^dag |phi>
        # First apply CX fan-out in place (a bijection on keys).
        var orig_n = len(self.keys)
        var kp = self.keys.unsafe_ptr().as_unsafe_any_origin()
        for j in range(orig_n):
            if kp[unsafe_offset=j].bit(pivot) == 1:
                kp[unsafe_offset=j] = _Key(kp[unsafe_offset=j].w ^ fan.w)
        _ = len(self.keys)
        self.index_valid = False
        # Then apply H or H_YZ on `pivot` via in-place involution pairing on `flip_mask`.
        self._ensure_index(2 * orig_n)
        var mask = UInt64(len(self.slots) - 1)
        var flip_mask = _Key.zero()
        flip_mask.flip(pivot)
        self.keys.reserve(2 * orig_n)
        self.re.reserve(2 * orig_n)
        self.im.reserve(2 * orig_n)
        comptime SQRT1_2 = 0.70710678118654752440
        for j in range(orig_n):
            var key = self.keys[j]
            var partner_key = _Key(key.w ^ flip_mask.w)
            var at = self._lookup(partner_key, nw)
            if at >= 0:
                if at < j:
                    continue
                var b = key.bit(pivot)
                var i0 = j if b == 0 else at
                var i1 = at if b == 0 else j
                var a0r = self.re[i0]
                var a0i = self.im[i0]
                var a1r = self.re[i1]
                var a1i = self.im[i1]
                if not yy:
                    self.re[i0] = SQRT1_2 * (a0r + a1r)
                    self.im[i0] = SQRT1_2 * (a0i + a1i)
                    self.re[i1] = SQRT1_2 * (a0r - a1r)
                    self.im[i1] = SQRT1_2 * (a0i - a1i)
                else:
                    # b=0 -> (SQRT1_2, i*SQRT1_2); b=1 -> (-i*SQRT1_2, -SQRT1_2)
                    self.re[i0] = SQRT1_2 * (a0r + a1i)
                    self.im[i0] = SQRT1_2 * (a0i - a1r)
                    self.re[i1] = SQRT1_2 * (-a0i - a1r)
                    self.im[i1] = SQRT1_2 * (a0r - a1i)
            else:
                var b = key.bit(pivot)
                var ar = self.re[j]
                var ai = self.im[j]
                var nr0: Float64
                var ni0: Float64
                var nr1: Float64
                var ni1: Float64
                if not yy:
                    nr0 = SQRT1_2 * ar
                    ni0 = SQRT1_2 * ai
                    nr1 = (SQRT1_2 if b == 0 else -SQRT1_2) * ar
                    ni1 = (SQRT1_2 if b == 0 else -SQRT1_2) * ai
                else:
                    if b == 0:
                        nr0 = SQRT1_2 * ar
                        ni0 = SQRT1_2 * ai
                        nr1 = -SQRT1_2 * ai
                        ni1 = SQRT1_2 * ar
                    else:
                        nr0 = SQRT1_2 * ai
                        ni0 = -SQRT1_2 * ar
                        nr1 = -SQRT1_2 * ar
                        ni1 = -SQRT1_2 * ai
                if b == 0:
                    self.re[j] = nr0
                    self.im[j] = ni0
                    self.keys.append(partner_key)
                    self.re.append(nr1)
                    self.im.append(ni1)
                else:
                    self.re[j] = nr1
                    self.im[j] = ni1
                    self.keys.append(partner_key)
                    self.re.append(nr0)
                    self.im.append(ni0)
                var new_idx = len(self.keys) - 1
                var h = _hash_key(partner_key, nw) & mask
                while self.slots[Int(h)] >= 0:
                    h = (h + 1) & mask
                self.slots[Int(h)] = Int32(new_idx)
        self._compact_and_check()
        self._normalize()
        return outcome

    def apply(mut self, g: Instruction, depth: Int = 0) raises:
        """One unitary gate: Clifford on the frame, the rest as Pauli rotations."""
        if g.is_clifford():
            self.frame.apply_gate(g)
            return
        var k = g.kind
        var v = g.p0.value()
        var a = g.q0
        var b = g.q1
        if k == Op.T:
            self.rotate_axis(3, a, pi / 4)
        elif k == Op.TDG:
            self.rotate_axis(3, a, -pi / 4)
        elif k == Op.RZ or k == Op.P:
            self.rotate_axis(3, a, v)
        elif k == Op.RX:
            self.rotate_axis(1, a, v)
        elif k == Op.RY:
            self.rotate_axis(2, a, v)
        elif k == Op.U:
            self.rotate_axis(3, a, g.p2.value())
            self.rotate_axis(2, a, v)
            self.rotate_axis(3, a, g.p1.value())
        elif k == Op.RZZ or k == Op.RXX or k == Op.RYY:
            var x = _Key.zero()
            var z = _Key.zero()
            if k != Op.RZZ:
                x.flip(a)
                x.flip(b)
            if k != Op.RXX:
                z.flip(a)
                z.flip(b)
            self.rotate(v, x, z)
        elif k == Op.CP or k == Op.CRZ:
            var x = _Key.zero()
            var z = _Key.zero()
            z.flip(a)
            z.flip(b)
            if k == Op.CP:
                self.rotate_axis(3, a, v / 2)
            self.rotate_axis(3, b, v / 2)
            self.rotate(-v / 2, x, z)
        elif depth < 4:
            var seq = List[Instruction]()
            var dropped = False
            var anyset = GateSet()
            _ = expand_rule(g, anyset, seq, dropped)
            if len(seq) == 0:
                raise Error("QM-E413: stabilizer branching has no decomposition for '" + op_name(k) + "'. Hint: translate to Clifford gates and rotations first.")
            for s in seq:
                self.apply(s, depth + 1)
        else:
            raise Error("QM-E413: stabilizer branching has no decomposition for '" + op_name(k) + "'. Hint: translate to Clifford gates and rotations first.")

    def run(mut self, c: Circuit, mut rng: Rng, noisy: Bool = True) raises:
        var n_clbits = c.num_clbits
        while len(self.frame.creg) < n_clbits:
            self.frame.creg.append(0)
        self.run_range(c, 0, len(c.ops), rng, noisy, List[Float64]())

    def run_range(mut self, c: Circuit, lo: Int, hi: Int, mut rng: Rng, noisy: Bool, params: List[Float64]) raises:
        """Execute ops [lo, hi); a non-empty `params` binds symbolic gates as they run."""
        var bind = len(params) > 0
        for i in range(lo, hi):
            var g = c.ops[i]
            if g.cond >= 0 and not self.frame._condition_holds(c, g):
                if g.kind == Op.MEASURE:
                    self.frame.records.append(0)  # records are indexed by measurement site
                continue
            if bind:
                g = bound_instruction(g, params)
            var k = g.kind
            if op_is_unitary(k):
                if g.is_parametric():
                    raise Error("QM-E413: stabilizer branching needs bound parameters. Hint: call bind() first.")
                self.apply(g)
            elif k == Op.MEASURE:
                var m = self.measure(g.q0, rng)
                self.frame.records.append(UInt8(m))
                if g.clbit >= 0:
                    self.frame.creg[g.clbit] = UInt8(m)
            elif k == Op.RESET:
                if self.measure(g.q0, rng) == 1:
                    self.frame.x(g.q0)
            elif op_is_noise(k):
                if noisy:
                    self.frame.apply_noise_in(c, g)


def sample_branching(c: Circuit, shots: Int, seed: UInt64 = 1234) raises -> SampleResult:
    """Shot-by-shot sampling on the branching simulator (any qubit count up to 512)."""
    check_shots(shots)
    c.validate()
    c.check_finite_angles(List[Float64]())  # constant angles; a symbolic one is QM-E413 below
    if c.num_measurements == 0:
        raise Error("QM-E402: circuit has no measurements. Hint: call measure_all() or use evolve()/expectation().")
    if c.num_clbits > 62:
        raise Error("QM-E406: the sampler packs classical registers into 62 bits; circuit has " + String(c.num_clbits) + " clbits. Hint: measure fewer bits or split the register.")
    if c.has_non_pauli_noise():
        raise Error("QM-E414: stabilizer branching takes Pauli noise only. Hint: use density_evolve() or sample().")
    var res = SampleResult(c.num_clbits, shots, "stabilizer:branching")
    var cregs = List[Int](length=shots, fill=0)
    var errors = List[String](length=shots, fill=String(""))
    var cp = cregs.unsafe_ptr()
    var ep = errors.unsafe_ptr()
    var base = Rng(seed)
    # Evolve any deterministic unconditioned unitary prefix once and share across shots.
    var prefix_end = 0
    for i in range(len(c.ops)):
        ref g = c.ops[i]
        if g.cond >= 0:
            break
        var k = g.kind
        if op_is_unitary(k) or op_is_annotation(k):
            prefix_end = i + 1
        else:
            break
    if prefix_end > 0 and shots > 1:
        var prefix_sim = BranchingSimulator(c.num_qubits, 0)
        while len(prefix_sim.frame.creg) < c.num_clbits:
            prefix_sim.frame.creg.append(0)
        var dummy_rng = Rng(0)
        prefix_sim.run_range(c, 0, prefix_end, dummy_rng, True, List[Float64]())
        var n_ops = len(c.ops)

        def shot_prefix(s: Int) {imm c, imm cp, imm ep, imm base, imm prefix_sim, imm prefix_end, imm n_ops}:
            try:
                var rng = base.split(s)
                var sim = prefix_sim.copy()
                sim.frame.rng = Rng(rng.next_u64())
                sim.run_range(c, prefix_end, n_ops, rng, True, List[Float64]())
                var creg = 0
                for b in range(c.num_clbits):
                    if sim.frame.creg[b] != 0:
                        creg |= 1 << b
                cp[unsafe_offset=s] = creg
            except e:
                ep[unsafe_offset=s] = String(e)

        parallelize(shot_prefix, shots)
    else:
        def shot(s: Int) {imm c, imm cp, imm ep, imm base}:
            try:
                var rng = base.split(s)
                var sim = BranchingSimulator(c.num_qubits, rng.next_u64())
                sim.run(c, rng)
                var creg = 0
                for b in range(c.num_clbits):
                    if sim.frame.creg[b] != 0:
                        creg |= 1 << b
                cp[unsafe_offset=s] = creg
            except e:
                ep[unsafe_offset=s] = String(e)

        parallelize(shot, shots)
    _ = len(cregs)
    _ = len(errors)
    for s in range(shots):
        if errors[s].byte_length() > 0:
            raise Error(errors[s])
        res.record(cregs[s])
    return res^
