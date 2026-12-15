"""Density-matrix simulator: exact noise, any Kraus channel.

rho is stored as a state vector on 2n qubits: bit q of the index is the row bit
of qubit q and bit q + n its column bit, so entry i + 2^n j is rho_ij. Then
U rho U^dag is U on qubit q and conj(U) on qubit q + n, which the state-vector
kernels do directly (a gate whose conjugate is again a gate keeps its fast
kernel). Pauli noise, measurement and reset have closed forms that are applied in
place. Any other channel sum_k K_k rho K_k^dag is one matrix S = sum_k K_k (x)
conj(K_k) on those bits, so its cost does not grow with the number of Kraus
operators; a 2-qubit S is applied through its non-zero entries.

Exact where trajectories are statistical, at 4^n cost: 16 bytes x 4^n, and at
most 15 qubits (16 GiB; QM-E410). Mid-circuit measurements are non-selective
(the qubit dephases). A single classical branch has no meaning in rho, so
classical conditions raise QM-E411; `sample()` runs those.
"""

from std.math import sqrt
from std.bit import pop_count
from qumo.ir.gates import Op, M2, M4, op_arity, op_is_unitary, op_is_noise, op_is_annotation, matrix_2q
from qumo.ir.circuit import Circuit, Instruction, check_finite_values, check_shots
from qumo.ir.param import Param
from qumo.ir.kraus import KrausChannel
from qumo.ir.pauli import PauliSum
from qumo.sim.statevector import StateVector, run_chunks
from qumo.core.rng import Rng
from qumo.sim.runner import apply_instruction, gate_matrix_1q, SampleResult, terminal_measure_map

comptime MAX_DM_QUBITS = 15
comptime _DMW = 4  # SIMD width of the in-place channel kernels
comptime _DENSE_S = 64  # non-zeros of a 16 x 16 superoperator above which one Kraus operator is applied as two 4 x 4 passes


def check_density_size(n: Int) raises:
    if n > MAX_DM_QUBITS:
        raise Error("QM-E410: a density matrix on " + String(n) + " qubits needs 4^" + String(n) + " x 16 bytes; the limit is " + String(MAX_DM_QUBITS) + " qubits (16 GiB). Hint: sample_ptsbe() or sample() take Pauli noise on more qubits.")


def _conj(m: M2) -> M2:
    return M2(m.re, -m.im)


def _conj4(m: M4) -> M4:
    var o = m
    o.im = -m.im
    return o


struct DensityMatrix(Copyable, Writable):
    var num_qubits: Int
    var state: StateVector

    def __init__(out self, num_qubits: Int) raises:
        check_density_size(num_qubits)
        self.num_qubits = num_qubits
        self.state = StateVector(2 * num_qubits)

    def element(self, i: Int, j: Int) -> Tuple[Float64, Float64]:
        """rho_ij as (re, im)."""
        var k = i + (j << self.num_qubits)
        return (self.state.re[k], self.state.im[k])

    def trace(self) -> Float64:
        var t = 0.0
        for i in range(1 << self.num_qubits):
            t += self.state.re[i + (i << self.num_qubits)]
        return t

    def purity(self) -> Float64:
        """Tr rho^2 = sum |rho_ij|^2: 1 for a pure state."""
        return self.state.norm_sq()

    def probabilities(self) -> List[Float64]:
        var out = List[Float64](capacity=1 << self.num_qubits)
        for i in range(1 << self.num_qubits):
            out.append(self.state.re[i + (i << self.num_qubits)])
        return out^

    def expectation(self, h: PauliSum) raises -> Float64:
        """Tr(rho H)."""
        if h.num_qubits() > self.num_qubits:
            raise Error("QM-E405: observable acts on qubit " + String(h.num_qubits() - 1) + " but the state has " + String(self.num_qubits) + " qubits. Hint: check Pauli indices (0-based, qubit 0 = least significant).")
        var total = 0.0
        var dim = 1 << self.num_qubits
        var n = self.num_qubits
        var rp = self.state.re.unsafe_ptr()
        var ip = self.state.im.unsafe_ptr()
        for t in h.terms:
            var ny = Int(pop_count(t.x & t.z))
            # P = i^ny X^x Z^z on letters; Tr(rho P) = sum_j <j|rho P|j> over j
            var acc_re = 0.0
            var acc_im = 0.0
            var tx = Int(t.x)
            var tz = t.z
            for j in range(dim):
                var i = j ^ tx
                var sign = -1.0 if (pop_count(UInt64(j) & tz) & 1) == 1 else 1.0
                var idx = j + (i << n)
                acc_re += sign * rp[unsafe_offset=idx]
                acc_im += sign * ip[unsafe_offset=idx]
            # i^ny
            var pr = 1.0 if ny % 4 == 0 else (-1.0 if ny % 4 == 2 else 0.0)
            var pi_ = 1.0 if ny % 4 == 1 else (-1.0 if ny % 4 == 3 else 0.0)
            total += t.coeff * (pr * acc_re - pi_ * acc_im)
        return total

    def fidelity_with(self, sv: StateVector) -> Float64:
        """<psi|rho|psi>."""
        var dim = 1 << self.num_qubits
        debug_assert[assert_mode="safe"](sv.size() == dim, "fidelity_with: state size mismatch")
        var n = self.num_qubits
        var rp = self.state.re.unsafe_ptr()
        var ip = self.state.im.unsafe_ptr()
        var srp = sv.re.unsafe_ptr()
        var sip = sv.im.unsafe_ptr()
        var total = 0.0
        for j in range(dim):
            var sjr = srp[unsafe_offset=j]
            var sji = sip[unsafe_offset=j]
            if sjr == 0.0 and sji == 0.0:
                continue
            var col = j << n
            var vvr = SIMD[DType.float64, _DMW](0.0)
            var vvi = SIMD[DType.float64, _DMW](0.0)
            var i = 0
            while i + _DMW <= dim:
                var pr = srp.unsafe_load[width=_DMW](i)
                var pi_ = sip.unsafe_load[width=_DMW](i)
                var rr = rp.unsafe_load[width=_DMW](col + i)
                var ri = ip.unsafe_load[width=_DMW](col + i)
                # conj(psi_i) * rho_{i,j}
                vvr += pr * rr + pi_ * ri
                vvi += pr * ri - pi_ * rr
                i += _DMW
            var vr = vvr.reduce_add()
            var vi = vvi.reduce_add()
            while i < dim:
                var pr = srp[unsafe_offset=i]
                var pi_ = sip[unsafe_offset=i]
                var rr = rp[unsafe_offset=col + i]
                var ri = ip[unsafe_offset=col + i]
                vr += pr * rr + pi_ * ri
                vi += pr * ri - pi_ * rr
                i += 1
            total += sjr * vr - sji * vi
        return total

    def write_to(self, mut w: Some[Writer]):
        w.write("DensityMatrix(qubits=", self.num_qubits, ", trace=", self.trace(), ", purity=", self.purity(), ")")


def pop_count_u(v: UInt64) -> Int:
    return Int(pop_count(v))


def _sort4(a0: Int, a1: Int, a2: Int, a3: Int) -> Tuple[Int, Int, Int, Int]:
    var x0 = a0
    var x1 = a1
    var x2 = a2
    var x3 = a3
    if x0 > x1:
        var t = x0; x0 = x1; x1 = t
    if x2 > x3:
        var t = x2; x2 = x3; x3 = t
    if x0 > x2:
        var t = x0; x0 = x2; x2 = t
    if x1 > x3:
        var t = x1; x1 = x3; x3 = t
    if x1 > x2:
        var t = x1; x1 = x2; x2 = t
    return (x0, x1, x2, x3)


def _apply_pauli1(mut rho: DensityMatrix, q: Int, px: Float64, py: Float64, pz: Float64):
    """In-place 1-qubit Pauli channel on (q, q + n) without KrausChannel allocation."""
    var p0 = 1.0 - px - py - pz
    var d_same = p0 + pz
    var d_flip = px + py
    var o_same = p0 - pz
    var o_flip = px - py
    var n = rho.num_qubits
    var size = rho.state.size()
    var b0 = q
    var b1 = q + n
    var m0 = 1 << b0
    var m1 = 1 << b1
    var lm0 = m0 - 1
    var lm1 = (1 << (b1 - 1)) - 1
    var rp = rho.state.re.unsafe_ptr().as_unsafe_any_origin()
    var ip = rho.state.im.unsafe_ptr().as_unsafe_any_origin()
    var pure_dephase = d_flip == 0.0 and o_flip == 0.0

    def body(
        lo: Int, hi: Int
    ) {
        imm rp, imm ip, imm m0, imm m1, imm lm0, imm lm1,
        imm d_same, imm d_flip, imm o_same, imm o_flip, imm pure_dephase
    }:
        var k = lo
        if pure_dephase:
            while k < hi:
                var low = k & lm0
                var base = low | (((k & lm1) & ~lm0) << 1) | ((k & ~lm1) << 2)
                var run = min(hi - k, m0 - low)
                var i0 = 0
                while i0 + _DMW <= run:
                    var j01 = base + i0 + m1
                    var j10 = base + i0 + m0
                    rp.unsafe_store(j01, rp.unsafe_load[width=_DMW](j01) * o_same)
                    ip.unsafe_store(j01, ip.unsafe_load[width=_DMW](j01) * o_same)
                    rp.unsafe_store(j10, rp.unsafe_load[width=_DMW](j10) * o_same)
                    ip.unsafe_store(j10, ip.unsafe_load[width=_DMW](j10) * o_same)
                    i0 += _DMW
                while i0 < run:
                    var j01 = base + i0 + m1
                    var j10 = base + i0 + m0
                    rp[unsafe_offset=j01] *= o_same
                    ip[unsafe_offset=j01] *= o_same
                    rp[unsafe_offset=j10] *= o_same
                    ip[unsafe_offset=j10] *= o_same
                    i0 += 1
                k += run
            return
        while k < hi:
            var low = k & lm0
            var base = low | (((k & lm1) & ~lm0) << 1) | ((k & ~lm1) << 2)
            var run = min(hi - k, m0 - low)
            var i0 = 0
            while i0 + _DMW <= run:
                var j00 = base + i0
                var j01 = j00 + m1
                var j10 = j00 + m0
                var j11 = j10 + m1
                var r00 = rp.unsafe_load[width=_DMW](j00)
                var i00 = ip.unsafe_load[width=_DMW](j00)
                var r11 = rp.unsafe_load[width=_DMW](j11)
                var i11 = ip.unsafe_load[width=_DMW](j11)
                rp.unsafe_store(j00, d_same * r00 + d_flip * r11)
                ip.unsafe_store(j00, d_same * i00 + d_flip * i11)
                rp.unsafe_store(j11, d_flip * r00 + d_same * r11)
                ip.unsafe_store(j11, d_flip * i00 + d_same * i11)
                var r01 = rp.unsafe_load[width=_DMW](j01)
                var i01 = ip.unsafe_load[width=_DMW](j01)
                var r10 = rp.unsafe_load[width=_DMW](j10)
                var i10 = ip.unsafe_load[width=_DMW](j10)
                rp.unsafe_store(j01, o_same * r01 + o_flip * r10)
                ip.unsafe_store(j01, o_same * i01 + o_flip * i10)
                rp.unsafe_store(j10, o_flip * r01 + o_same * r10)
                ip.unsafe_store(j10, o_flip * i01 + o_same * i10)
                i0 += _DMW
            while i0 < run:
                var j00 = base + i0
                var j01 = j00 + m1
                var j10 = j00 + m0
                var j11 = j10 + m1
                var r00 = rp[unsafe_offset=j00]
                var i00 = ip[unsafe_offset=j00]
                var r11 = rp[unsafe_offset=j11]
                var i11 = ip[unsafe_offset=j11]
                rp[unsafe_offset=j00] = d_same * r00 + d_flip * r11
                ip[unsafe_offset=j00] = d_same * i00 + d_flip * i11
                rp[unsafe_offset=j11] = d_flip * r00 + d_same * r11
                ip[unsafe_offset=j11] = d_flip * i00 + d_same * i11
                var r01 = rp[unsafe_offset=j01]
                var i01 = ip[unsafe_offset=j01]
                var r10 = rp[unsafe_offset=j10]
                var i10 = ip[unsafe_offset=j10]
                rp[unsafe_offset=j01] = o_same * r01 + o_flip * r10
                ip[unsafe_offset=j01] = o_same * i01 + o_flip * i10
                rp[unsafe_offset=j10] = o_flip * r01 + o_same * r10
                ip[unsafe_offset=j10] = o_flip * i01 + o_same * i10
                i0 += 1
            k += run

    run_chunks(body, size >> 2, 4)
    _ = len(rho.state.re)
    _ = len(rho.state.im)


def _apply_reset(mut rho: DensityMatrix, q: Int):
    """In-place reset channel on qubit q: rho_00 += rho_11, others = 0."""
    var size = rho.state.size()
    var m0 = 1 << q
    var m1 = 1 << (q + rho.num_qubits)
    var lm0 = m0 - 1
    var lm1 = (m1 >> 1) - 1
    var rp = rho.state.re.unsafe_ptr().as_unsafe_any_origin()
    var ip = rho.state.im.unsafe_ptr().as_unsafe_any_origin()

    def body(lo: Int, hi: Int) {imm rp, imm ip, imm m0, imm m1, imm lm0, imm lm1}:
        var zero = SIMD[DType.float64, _DMW](0.0)
        var k = lo
        while k < hi:
            var low = k & lm0
            var base = low | (((k & lm1) & ~lm0) << 1) | ((k & ~lm1) << 2)
            var run = min(hi - k, m0 - low)
            var i0 = 0
            while i0 + _DMW <= run:
                var j00 = base + i0
                var j11 = j00 + m0 + m1
                rp.unsafe_store(j00, rp.unsafe_load[width=_DMW](j00) + rp.unsafe_load[width=_DMW](j11))
                ip.unsafe_store(j00, ip.unsafe_load[width=_DMW](j00) + ip.unsafe_load[width=_DMW](j11))
                for j in [j00 + m0, j00 + m1, j11]:
                    rp.unsafe_store(j, zero)
                    ip.unsafe_store(j, zero)
                i0 += _DMW
            while i0 < run:
                var j00 = base + i0
                var j11 = j00 + m0 + m1
                rp[unsafe_offset=j00] += rp[unsafe_offset=j11]
                ip[unsafe_offset=j00] += ip[unsafe_offset=j11]
                for j in [j00 + m0, j00 + m1, j11]:
                    rp[unsafe_offset=j] = 0.0
                    ip[unsafe_offset=j] = 0.0
                i0 += 1
            k += run

    run_chunks(body, size >> 2, 4)
    _ = len(rho.state.re)
    _ = len(rho.state.im)


def _apply_depolarize2(mut rho: DensityMatrix, q0: Int, q1: Int, p: Float64):
    """In-place 2-qubit depolarizing channel in a single pass with zero allocations.

    (1 - p) rho + (p / 15) sum_{P != II} P rho P
      = (1 - 16p/15) rho + (4p/15) Tr_{q0,q1}(rho) (x) I_4.
    """
    var a = 1.0 - 16.0 * p / 15.0
    var b = 4.0 * p / 15.0
    var n = rho.num_qubits
    var size = rho.state.size()
    var m0 = 1 << q0
    var m1 = 1 << q1
    var m2 = 1 << (q0 + n)
    var m3 = 1 << (q1 + n)
    var d01 = m0 | m2
    var d10 = m1 | m3
    var d11 = d01 | d10
    var ps = _sort4(q0, q1, q0 + n, q1 + n)
    var lim0 = 1 << ps[0]
    var lm0 = lim0 - 1
    var lm1 = (1 << (ps[1] - 1)) - 1
    var lm2 = (1 << (ps[2] - 2)) - 1
    var lm3 = (1 << (ps[3] - 3)) - 1
    var rp = rho.state.re.unsafe_ptr().as_unsafe_any_origin()
    var ip = rho.state.im.unsafe_ptr().as_unsafe_any_origin()
    # Precompute the 12 off-diagonal bit offsets for (q0, q1, q0+n, q1+n).
    var off: List[Int] = [
        m0, m1, m0 | m1,
        m2, m1 | m2, m0 | m1 | m2,
        m3, m0 | m3, m0 | m1 | m3,
        m2 | m3, m0 | m2 | m3, m1 | m2 | m3,
    ]
    var offp = off.unsafe_ptr().as_unsafe_any_origin()

    def body(
        lo: Int, hi: Int
    ) {
        imm rp, imm ip, imm offp, imm a, imm b,
        imm d01, imm d10, imm d11, imm lim0, imm lm0, imm lm1, imm lm2, imm lm3
    }:
        var k = lo
        while k < hi:
            var low = k & lm0
            var blk = (
                low
                | (((k & lm1) & ~lm0) << 1)
                | (((k & lm2) & ~lm1) << 2)
                | (((k & lm3) & ~lm2) << 3)
                | ((k & ~lm3) << 4)
            )
            var run = min(hi - k, lim0 - low)
            var i0 = 0
            while i0 + _DMW <= run:
                var base = blk + i0
                var j00 = base
                var j01 = base + d01
                var j10 = base + d10
                var j11 = base + d11
                var r00 = rp.unsafe_load[width=_DMW](j00)
                var i00 = ip.unsafe_load[width=_DMW](j00)
                var r01 = rp.unsafe_load[width=_DMW](j01)
                var i01 = ip.unsafe_load[width=_DMW](j01)
                var r10 = rp.unsafe_load[width=_DMW](j10)
                var i10 = ip.unsafe_load[width=_DMW](j10)
                var r11 = rp.unsafe_load[width=_DMW](j11)
                var i11 = ip.unsafe_load[width=_DMW](j11)
                var sr = (r00 + r01 + r10 + r11) * b
                var si = (i00 + i01 + i10 + i11) * b
                rp.unsafe_store(j00, a * r00 + sr)
                ip.unsafe_store(j00, a * i00 + si)
                rp.unsafe_store(j01, a * r01 + sr)
                ip.unsafe_store(j01, a * i01 + si)
                rp.unsafe_store(j10, a * r10 + sr)
                ip.unsafe_store(j10, a * i10 + si)
                rp.unsafe_store(j11, a * r11 + sr)
                ip.unsafe_store(j11, a * i11 + si)
                comptime for m in range(12):
                    var jk = base + offp[unsafe_offset=m]
                    rp.unsafe_store(jk, rp.unsafe_load[width=_DMW](jk) * a)
                    ip.unsafe_store(jk, ip.unsafe_load[width=_DMW](jk) * a)
                i0 += _DMW
            while i0 < run:
                var base = blk + i0
                var j00 = base
                var j01 = base + d01
                var j10 = base + d10
                var j11 = base + d11
                var r00 = rp[unsafe_offset=j00]
                var i00 = ip[unsafe_offset=j00]
                var r01 = rp[unsafe_offset=j01]
                var i01 = ip[unsafe_offset=j01]
                var r10 = rp[unsafe_offset=j10]
                var i10 = ip[unsafe_offset=j10]
                var r11 = rp[unsafe_offset=j11]
                var i11 = ip[unsafe_offset=j11]
                var sr = (r00 + r01 + r10 + r11) * b
                var si = (i00 + i01 + i10 + i11) * b
                rp[unsafe_offset=j00] = a * r00 + sr
                ip[unsafe_offset=j00] = a * i00 + si
                rp[unsafe_offset=j01] = a * r01 + sr
                ip[unsafe_offset=j01] = a * i01 + si
                rp[unsafe_offset=j10] = a * r10 + sr
                ip[unsafe_offset=j10] = a * i10 + si
                rp[unsafe_offset=j11] = a * r11 + sr
                ip[unsafe_offset=j11] = a * i11 + si
                comptime for m in range(12):
                    var jk = base + offp[unsafe_offset=m]
                    rp[unsafe_offset=jk] *= a
                    ip[unsafe_offset=jk] *= a
                i0 += 1
            k += run

    run_chunks(body, size >> 4, 16)
    _ = len(off)
    _ = len(rho.state.re)
    _ = len(rho.state.im)


def _apply_channel(mut rho: DensityMatrix, ch: KrausChannel, q0: Int, q1: Int) raises:
    var n = rho.num_qubits
    if ch.num_qubits == 1:
        # S = sum K (x) conj(K) on (q, q + n), index = row bit + 2 col bit
        var s = M4()
        for k in range(ch.count()):
            for r in range(4):
                for c in range(4):
                    var a = (r & 1) * 2 + (c & 1)
                    var b = (r >> 1) * 2 + (c >> 1)
                    var ar = ch.re[k][a]
                    var ai = ch.im[k][a]
                    var br = ch.re[k][b]
                    var bi = -ch.im[k][b]
                    s.re[4 * r + c] += ar * br - ai * bi
                    s.im[4 * r + c] += ar * bi + ai * br
        rho.state.apply_2q(s, q0, q0 + n)
        return
    # Two-qubit Kraus: build the 16x16 superoperator S = sum_k K_k (x) conj(K_k)
    # on (q0, q1, q0 + n, q1 + n) and apply in a single in-place pass using sparse rows.
    var sre = List[Float64](length=256, fill=0.0)
    var sim = List[Float64](length=256, fill=0.0)
    for k in range(ch.count()):
        for r in range(16):
            var r_row = r & 3
            var r_col = r >> 2
            for c in range(16):
                var c_row = c & 3
                var c_col = c >> 2
                var ar = ch.re[k][4 * r_row + c_row]
                var ai = ch.im[k][4 * r_row + c_row]
                var br = ch.re[k][4 * r_col + c_col]
                var bi = -ch.im[k][4 * r_col + c_col]
                sre[16 * r + c] += ar * br - ai * bi
                sim[16 * r + c] += ar * bi + ai * br
    var row_ptr = List[Int](length=17, fill=0)
    var col_idx = List[Int](capacity=64)
    var val_re = List[Float64](capacity=64)
    var val_im = List[Float64](capacity=64)
    for r in range(16):
        row_ptr[r] = len(col_idx)
        for c in range(16):
            var vr = sre[16 * r + c]
            var vi = sim[16 * r + c]
            if vr != 0.0 or vi != 0.0:
                col_idx.append(c)
                val_re.append(vr)
                val_im.append(vi)
    row_ptr[16] = len(col_idx)
    if ch.count() == 1 and len(col_idx) > _DENSE_S:
        # one dense operator: K on the rows, then conj(K) on the columns, is less work than S
        var m = M4()
        for e in range(16):
            m.re[e] = ch.re[0][e]
            m.im[e] = ch.im[0][e]
        rho.state.apply_2q(m, q0, q1)
        rho.state.apply_2q(_conj4(m), q0 + n, q1 + n)
        return
    var size = rho.state.size()
    var m0 = 1 << q0
    var m1 = 1 << q1
    var m2 = 1 << (q0 + n)
    var m3 = 1 << (q1 + n)
    var offs = List[Int](length=16, fill=0)
    for u in range(16):
        var o = 0
        if (u & 1) != 0:
            o |= m0
        if (u & 2) != 0:
            o |= m1
        if (u & 4) != 0:
            o |= m2
        if (u & 8) != 0:
            o |= m3
        offs[u] = o
    var ps = _sort4(q0, q1, q0 + n, q1 + n)
    var lm0 = (1 << ps[0]) - 1
    var lm1 = (1 << (ps[1] - 1)) - 1
    var lm2 = (1 << (ps[2] - 2)) - 1
    var lm3 = (1 << (ps[3] - 3)) - 1
    var rp = rho.state.re.unsafe_ptr().as_unsafe_any_origin()
    var ip = rho.state.im.unsafe_ptr().as_unsafe_any_origin()
    var offp = offs.unsafe_ptr().as_unsafe_any_origin()
    var rowp = row_ptr.unsafe_ptr().as_unsafe_any_origin()
    var colp = col_idx.unsafe_ptr().as_unsafe_any_origin()
    var vrp = val_re.unsafe_ptr().as_unsafe_any_origin()
    var vip = val_im.unsafe_ptr().as_unsafe_any_origin()

    def body(lo: Int, hi: Int) {
        imm rp, imm ip, imm offp, imm rowp, imm colp, imm vrp, imm vip, imm lm0, imm lm1, imm lm2, imm lm3
    }:
        # _DMW blocks of 16 entries at a time: in[u] holds entry u of each block
        var in_r = List[SIMD[DType.float64, _DMW]](length=16, fill=0.0)
        var in_i = List[SIMD[DType.float64, _DMW]](length=16, fill=0.0)
        var xrp = in_r.unsafe_ptr()
        var xip = in_i.unsafe_ptr()
        var base = SIMD[DType.int64, _DMW](0)
        var k = lo
        while k < hi:
            var cnt = min(_DMW, hi - k)
            for b in range(cnt):
                var v = k + b
                base[b] = Int64(
                    (v & lm0)
                    | (((v & lm1) & ~lm0) << 1)
                    | (((v & lm2) & ~lm1) << 2)
                    | (((v & lm3) & ~lm2) << 3)
                    | ((v & ~lm3) << 4)
                )
            var b0 = Int(base[0])
            var contiguous = cnt == _DMW and Int(base[_DMW - 1]) == b0 + _DMW - 1
            for u in range(16):
                var o = offp[unsafe_offset=u]
                if contiguous:
                    xrp[unsafe_offset=u] = rp.unsafe_load[width=_DMW](b0 + o)
                    xip[unsafe_offset=u] = ip.unsafe_load[width=_DMW](b0 + o)
                else:
                    for b in range(cnt):
                        xrp[unsafe_offset=u][b] = rp[unsafe_offset=Int(base[b]) + o]
                        xip[unsafe_offset=u][b] = ip[unsafe_offset=Int(base[b]) + o]
            for r in range(16):
                var ar = SIMD[DType.float64, _DMW](0.0)
                var ai = SIMD[DType.float64, _DMW](0.0)
                for e in range(rowp[unsafe_offset=r], rowp[unsafe_offset=r + 1]):
                    var c = colp[unsafe_offset=e]
                    var vr = vrp[unsafe_offset=e]
                    var vi = vip[unsafe_offset=e]
                    var xr = xrp[unsafe_offset=c]
                    var xi = xip[unsafe_offset=c]
                    ar += vr * xr - vi * xi
                    ai += vr * xi + vi * xr
                var o = offp[unsafe_offset=r]
                if contiguous:
                    rp.unsafe_store(b0 + o, ar)
                    ip.unsafe_store(b0 + o, ai)
                else:
                    for b in range(cnt):
                        rp[unsafe_offset=Int(base[b]) + o] = ar[b]
                        ip[unsafe_offset=Int(base[b]) + o] = ai[b]
            k += cnt
        _ = len(in_r)
        _ = len(in_i)

    run_chunks(body, size >> 4, 16)
    _ = len(offs)
    _ = len(row_ptr)
    _ = len(col_idx)
    _ = len(val_re)
    _ = len(val_im)
    _ = len(rho.state.re)
    _ = len(rho.state.im)


def _check_probabilities(g: Instruction, px: Float64, py: Float64 = 0.0, pz: Float64 = 0.0) raises:
    """The closed forms of the Pauli channels would turn an impossible probability into an
    impossible rho without any sign of it."""
    if not (px >= 0.0 and py >= 0.0 and pz >= 0.0 and px + py + pz <= 1.0 + 1e-12):
        raise Error("QM-E414: noise instruction '" + String(g) + "' has a probability (or a sum of probabilities) outside [0, 1]. Hint: probabilities must lie in [0, 1].")


def _apply_conj_unitary(mut state: StateVector, g: Instruction, n: Int, params: List[Float64]) raises:
    """Apply conj(U) on the column qubits (q + n) using fast specialized kernels when possible."""
    var k = g.kind
    var a = op_arity(k)
    if a == 1:
        if k == Op.I:
            return
        if k == Op.H or k == Op.X or k == Op.Z or k == Op.RY:
            var h = g.copy()
            h.q0 += n
            apply_instruction(state, h, params)
            return
        if k == Op.S or k == Op.SDG or k == Op.T or k == Op.TDG or k == Op.SX or k == Op.SXDG:
            var h = g.copy()
            h.q0 += n
            if k == Op.S: h.kind = Op.SDG
            elif k == Op.SDG: h.kind = Op.S
            elif k == Op.T: h.kind = Op.TDG
            elif k == Op.TDG: h.kind = Op.T
            elif k == Op.SX: h.kind = Op.SXDG
            else: h.kind = Op.SX
            apply_instruction(state, h, params)
            return
        if k == Op.RZ or k == Op.P or k == Op.RX:
            var h = g.copy()
            h.q0 += n
            h.p0 = Param(-g.p0.resolve(params))
            apply_instruction(state, h, params)
            return
        state.apply_1q(_conj(gate_matrix_1q(g, params)), g.q0 + n)
    elif a == 2:
        if k == Op.CX or k == Op.CZ or k == Op.SWAP or k == Op.CH or k == Op.CRY:
            var h = g.copy()
            h.q0 += n
            h.q1 += n
            apply_instruction(state, h, params)
            return
        if k == Op.CP or k == Op.RZZ or k == Op.CRZ or k == Op.CRX:
            var h = g.copy()
            h.q0 += n
            h.q1 += n
            h.p0 = Param(-g.p0.resolve(params))
            apply_instruction(state, h, params)
            return
        state.apply_2q(_conj4(matrix_2q(k, g.p0.resolve(params))), g.q0 + n, g.q1 + n)
    else:
        var h = g.copy()  # 3q gates have real matrices
        h.q0 += n
        h.q1 += n
        h.q2 += n
        apply_instruction(state, h, params)


def density_evolve(c: Circuit, params: List[Float64] = List[Float64]()) raises -> DensityMatrix:
    """Final density matrix of `c` from |0...0>."""
    check_finite_values(params)
    c.validate()
    check_density_size(c.num_qubits)
    if len(params) != c.num_params():
        raise Error("QM-E101: circuit has " + String(c.num_params()) + " parameters " + c.param_names_str() + " but " + String(len(params)) + " values were given.")
    var n = c.num_qubits
    var rho = DensityMatrix(n)
    for g in c.ops:
        var k = g.kind
        if op_is_annotation(k):
            continue
        if g.cond >= 0:
            raise Error("QM-E411: instruction '" + String(g) + "' depends on a classical bit, which a density matrix does not track. Hint: use sample(), which runs per-shot trajectories.")
        if op_is_unitary(k):
            apply_instruction(rho.state, g, params)
            _apply_conj_unitary(rho.state, g, n, params)
        elif k == Op.MEASURE:
            _apply_pauli1(rho, g.q0, 0.0, 0.0, 0.5)
        elif k == Op.RESET:
            _apply_reset(rho, g.q0)
        elif op_is_noise(k):
            if k == Op.KRAUS1 or k == Op.KRAUS2:
                _apply_channel(rho, c.kraus[Int(g.p0.value())], g.q0, g.q1)
                continue
            var p = g.p0.resolve(params)
            if k == Op.PAULI_CHANNEL_1:
                var py = g.p1.resolve(params)
                var pz = g.p2.resolve(params)
                _check_probabilities(g, p, py, pz)
                _apply_pauli1(rho, g.q0, p, py, pz)
                continue
            if k not in (Op.X_ERROR, Op.Y_ERROR, Op.Z_ERROR, Op.DEPOLARIZE1, Op.DEPOLARIZE2):
                raise Error("QM-E414: the density-matrix simulator does not take this noise instruction. Hint: use Kraus channels or Pauli noise.")
            _check_probabilities(g, p)
            if k == Op.X_ERROR:
                _apply_pauli1(rho, g.q0, p, 0.0, 0.0)
            elif k == Op.Y_ERROR:
                _apply_pauli1(rho, g.q0, 0.0, p, 0.0)
            elif k == Op.Z_ERROR:
                _apply_pauli1(rho, g.q0, 0.0, 0.0, p)
            elif k == Op.DEPOLARIZE1:
                _apply_pauli1(rho, g.q0, p / 3.0, p / 3.0, p / 3.0)
            else:
                _apply_depolarize2(rho, g.q0, g.q1, p)
    return rho^


def sample_density(c: Circuit, shots: Int, seed: UInt64 = 1234,
                   params: List[Float64] = List[Float64]()) raises -> SampleResult:
    """Shots from the exact outcome distribution of a circuit with terminal measurements."""
    check_shots(shots)
    if c.num_measurements == 0:
        raise Error("QM-E402: circuit has no measurements. Hint: call measure_all() or use density_evolve().")
    if c.num_clbits > 62:
        raise Error("QM-E406: the sampler packs classical registers into 62 bits; circuit has " + String(c.num_clbits) + " clbits. Hint: measure fewer bits or split the register.")
    # is_dynamic also flags noise right after a measurement, which is fine for rho,
    # but then the record would differ from the measured bit
    if c.is_dynamic():
        raise Error("QM-E411: sampling needs terminal measurements; a density matrix does not keep the bit of a mid-circuit measurement. Hint: use sample(), which runs per-shot trajectories.")
    var rho = density_evolve(c, params)
    var probs = rho.probabilities()
    var mm = terminal_measure_map(c)
    var res = SampleResult(c.num_clbits, shots, "density_matrix")
    var rng = Rng(seed)
    # sorted uniforms over the CDF
    var us = List[Float64](capacity=shots)
    for _ in range(shots):
        us.append(rng.uniform())
    sort(us)
    var i = 0
    var cum = probs[0]
    var tr = rho.trace()
    for u in us:
        while u * tr >= cum and i + 1 < len(probs):
            i += 1
            cum += probs[i]
        res.record(mm.pack(i))
    return res^
