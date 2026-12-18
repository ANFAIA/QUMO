"""State-vector simulation of analog Rydberg programs (qumo.ir.analog), for small registers.

    H(t) = sum_i Omega(t)/2 (cos(phi) X_i - sin(phi) Y_i) - delta(t) sum_i n_i + sum_{i<j} C6/r_ij^6 n_i n_j

Basis state bit i = 1 means atom i is in |r>. Time evolution uses a second-order Trotter
splitting per step: half the diagonal part (detuning + van der Waals), the drive as exact
single-atom rotations, the other half of the diagonal. Times are converted from ns to us,
so energies are in rad/us. The reference has no noise (no SPAM, dephasing or relaxation),
which is why devices and noisy emulators give broader distributions.
"""

from std.collections import Dict
from std.math import cos, sin, sqrt
from std.runtime import parallelism_level
from max.algorithm import parallelize

from qumo.ir.analog import AnalogProgram
from qumo.core.rng import Rng

comptime MAX_ATOMS = 20
comptime _BLOCK_BITS = 11  # 2048 amplitudes = 32 KiB (L1-resident) for fused low-qubit drive
# Uses parallelize directly rather than statevector.run_chunks because fused L1 blocks do ~12
# passes per block (worth threading at n >= 14) while single-pass high-qubit / direct loops
# need larger states (n >= 17) to amortize barrier cost, with SIMD-aligned pair chunks.
comptime _PAR_BLOCK_MIN_ATOMS = 14  # parallelize fused diag + low-qubit blocks for dim >= 16384
comptime _PAR_HIGH_MIN_ATOMS = 17  # parallelize individual high-qubit / direct passes for dim >= 131072
comptime _W = 4
comptime _FPtr = MutPointer[Float64, MutAnyOrigin]


struct RydbergState(Movable):
    var n: Int
    var re: List[Float64]
    var im: List[Float64]

    def __init__(out self, n: Int):
        self.n = n
        var dim = 1 << n
        self.re = List[Float64](length=dim, fill=0.0)
        self.im = List[Float64](length=dim, fill=0.0)
        self.re[0] = 1.0  # all atoms in |g>

    def probabilities(self) -> List[Float64]:
        var dim = len(self.re)
        var out = List[Float64](length=dim, fill=0.0)
        var rp = self.re.unsafe_ptr()
        var ip = self.im.unsafe_ptr()
        var op = out.unsafe_ptr().as_unsafe_any_origin()
        var i = 0
        while i + _W <= dim:
            var r = rp.unsafe_load[width=_W](i)
            var im = ip.unsafe_load[width=_W](i)
            op.unsafe_store(i, r * r + im * im)
            i += _W
        while i < dim:
            var r = rp[unsafe_offset=i]
            var im = ip[unsafe_offset=i]
            op[unsafe_offset=i] = r * r + im * im
            i += 1
        _ = len(self.re); _ = len(self.im); _ = len(out)
        return out^


def _interaction_diagonal(prog: AnalogProgram, c6: Float64) -> List[Float64]:
    """sum_{i<j} C6 / r^6 over the excited pairs of each basis state in O(2^n) additions."""
    var n = prog.num_atoms()
    var dim = 1 << n
    var v = List[Float64](length=dim, fill=0.0)
    if n < 2:
        return v^
    var w = List[Float64](length=1 << (n - 1), fill=0.0)
    var vp = v.unsafe_ptr().as_unsafe_any_origin()
    var wp = w.unsafe_ptr().as_unsafe_any_origin()
    for j in range(1, n):
        var half = 1 << j
        wp[unsafe_offset=0] = 0.0
        for i in range(j):
            var dx = prog.xs[i] - prog.xs[j]
            var dy = prog.ys[i] - prog.ys[j]
            var r2 = dx * dx + dy * dy
            var vij = c6 / (r2 * r2 * r2)
            var bit = 1 << i
            var m = 0
            while m + _W <= bit:
                wp.unsafe_store(bit + m, wp.unsafe_load[width=_W](m) + vij)
                m += _W
            while m < bit:
                wp[unsafe_offset=bit + m] = wp[unsafe_offset=m] + vij
                m += 1
        var m = 0
        while m + _W <= half:
            vp.unsafe_store(half + m, vp.unsafe_load[width=_W](m) + wp.unsafe_load[width=_W](m))
            m += _W
        while m < half:
            vp[unsafe_offset=half + m] = vp[unsafe_offset=m] + wp[unsafe_offset=m]
            m += 1
    _ = len(v); _ = len(w)
    return v^


def _popcounts(n: Int) -> List[UInt8]:
    var dim = 1 << n
    var out = List[UInt8](length=dim, fill=UInt8(0))
    var op = out.unsafe_ptr().as_unsafe_any_origin()
    for b in range(1, dim):
        op[unsafe_offset=b] = op[unsafe_offset=b >> 1] + UInt8(b & 1)
    _ = len(out)
    return out^


def _diag_phase_direct(mut st: RydbergState, vdiag: List[Float64], pop: List[UInt8], delta: Float64, dt_us: Float64):
    var dim = len(st.re)
    var rp = st.re.unsafe_ptr().as_unsafe_any_origin()
    var ip = st.im.unsafe_ptr().as_unsafe_any_origin()
    var vp = vdiag.unsafe_ptr()
    var pp = pop.unsafe_ptr()
    if st.n >= _PAR_HIGH_MIN_ATOMS:
        var nchunks = min(dim, max(1, parallelism_level()))
        var chunk = (dim + nchunks - 1) // nchunks
        nchunks = (dim + chunk - 1) // chunk

        def task(tid: Int) {imm rp, imm ip, imm vp, imm pp, imm delta, imm dt_us, imm chunk, imm dim}:
            var lo = tid * chunk
            var hi = min(lo + chunk, dim)
            for b in range(lo, hi):
                var ang = -(vp[unsafe_offset=b] - delta * Float64(pp[unsafe_offset=b])) * dt_us
                var c = cos(ang)
                var s = sin(ang)
                var r = rp[unsafe_offset=b]
                var im = ip[unsafe_offset=b]
                rp[unsafe_offset=b] = r * c - im * s
                ip[unsafe_offset=b] = r * s + im * c

        parallelize(task, nchunks)
    else:
        for b in range(dim):
            var ang = -(vp[unsafe_offset=b] - delta * Float64(pp[unsafe_offset=b])) * dt_us
            var c = cos(ang)
            var s = sin(ang)
            var r = rp[unsafe_offset=b]
            var im = ip[unsafe_offset=b]
            rp[unsafe_offset=b] = r * c - im * s
            ip[unsafe_offset=b] = r * s + im * c
    _ = len(st.re); _ = len(st.im); _ = len(vdiag); _ = len(pop)


def _fill_det_table(det_dt: Float64, n: Int, mut det_re: List[Float64], mut det_im: List[Float64]):
    var drp = det_re.unsafe_ptr().as_unsafe_any_origin()
    var dip = det_im.unsafe_ptr().as_unsafe_any_origin()
    drp[unsafe_offset=0] = 1.0
    dip[unsafe_offset=0] = 0.0
    var c1 = cos(det_dt)
    var s1 = sin(det_dt)
    var cr = 1.0
    var ci = 0.0
    for m in range(1, n + 1):
        var nr = cr * c1 - ci * s1
        var ni = cr * s1 + ci * c1
        cr = nr
        ci = ni
        drp[unsafe_offset=m] = cr
        dip[unsafe_offset=m] = ci
    _ = len(det_re); _ = len(det_im)


@always_inline
def _diag_block(
    rp: _FPtr,
    ip: _FPtr,
    vrp: Pointer[Float64, _],
    vip: Pointer[Float64, _],
    pp: Pointer[UInt8, _],
    drp: Pointer[Float64, _],
    dip: Pointer[Float64, _],
    has_det: Bool,
    lo: Int,
    hi: Int,
):
    var b = lo
    if has_det:
        while b + _W <= hi:
            var r = rp.unsafe_load[width=_W](b)
            var im = ip.unsafe_load[width=_W](b)
            var vc = vrp.unsafe_load[width=_W](b)
            var vs = vip.unsafe_load[width=_W](b)
            var p0 = Int(pp[unsafe_offset=b])
            var p1 = Int(pp[unsafe_offset=b + 1])
            var p2 = Int(pp[unsafe_offset=b + 2])
            var p3 = Int(pp[unsafe_offset=b + 3])
            var dc = SIMD[DType.float64, _W](
                drp[unsafe_offset=p0], drp[unsafe_offset=p1], drp[unsafe_offset=p2], drp[unsafe_offset=p3]
            )
            var ds = SIMD[DType.float64, _W](
                dip[unsafe_offset=p0], dip[unsafe_offset=p1], dip[unsafe_offset=p2], dip[unsafe_offset=p3]
            )
            var cc = vc * dc - vs * ds
            var cs = vc * ds + vs * dc
            rp.unsafe_store(b, r * cc - im * cs)
            ip.unsafe_store(b, r * cs + im * cc)
            b += _W
        while b < hi:
            var r = rp[unsafe_offset=b]
            var im = ip[unsafe_offset=b]
            var vc = vrp[unsafe_offset=b]
            var vs = vip[unsafe_offset=b]
            var p = Int(pp[unsafe_offset=b])
            var dc = drp[unsafe_offset=p]
            var ds = dip[unsafe_offset=p]
            var cc = vc * dc - vs * ds
            var cs = vc * ds + vs * dc
            rp[unsafe_offset=b] = r * cc - im * cs
            ip[unsafe_offset=b] = r * cs + im * cc
            b += 1
    else:
        while b + _W <= hi:
            var r = rp.unsafe_load[width=_W](b)
            var im = ip.unsafe_load[width=_W](b)
            var vc = vrp.unsafe_load[width=_W](b)
            var vs = vip.unsafe_load[width=_W](b)
            rp.unsafe_store(b, r * vc - im * vs)
            ip.unsafe_store(b, r * vs + im * vc)
            b += _W
        while b < hi:
            var r = rp[unsafe_offset=b]
            var im = ip[unsafe_offset=b]
            var vc = vrp[unsafe_offset=b]
            var vs = vip[unsafe_offset=b]
            rp[unsafe_offset=b] = r * vc - im * vs
            ip[unsafe_offset=b] = r * vs + im * vc
            b += 1


@always_inline
def _drive_block_low(
    rp: _FPtr,
    ip: _FPtr,
    base: Int,
    blk_len: Int,
    q_count: Int,
    c: Float64,
    a_re: Float64,
    a_im: Float64,
    b_re: Float64,
    b_im: Float64,
):
    """Apply single-atom drive rotations for q = 0 .. q_count - 1 inside a contiguous L1 block."""
    var end = base + blk_len
    # q = 0 (stride = 1)
    if q_count >= 1:
        var i = base
        while i < end:
            var g_re = rp[unsafe_offset=i]
            var g_im = ip[unsafe_offset=i]
            var r_re = rp[unsafe_offset=i + 1]
            var r_im = ip[unsafe_offset=i + 1]
            rp[unsafe_offset=i] = c * g_re + (a_re * r_re - a_im * r_im)
            ip[unsafe_offset=i] = c * g_im + (a_re * r_im + a_im * r_re)
            rp[unsafe_offset=i + 1] = c * r_re + (b_re * g_re - b_im * g_im)
            ip[unsafe_offset=i + 1] = c * r_im + (b_re * g_im + b_im * g_re)
            i += 2
    # q = 1 (stride = 2)
    if q_count >= 2:
        var i = base
        while i < end:
            var g_re = rp.unsafe_load[width=2](i)
            var g_im = ip.unsafe_load[width=2](i)
            var r_re = rp.unsafe_load[width=2](i + 2)
            var r_im = ip.unsafe_load[width=2](i + 2)
            rp.unsafe_store(i, c * g_re + (a_re * r_re - a_im * r_im))
            ip.unsafe_store(i, c * g_im + (a_re * r_im + a_im * r_re))
            rp.unsafe_store(i + 2, c * r_re + (b_re * g_re - b_im * g_im))
            ip.unsafe_store(i + 2, c * r_im + (b_re * g_im + b_im * g_re))
            i += 4
    # q = 2 .. q_count - 1 (stride >= 4)
    for q in range(2, q_count):
        var stride = 1 << q
        var step = stride << 1
        var blk = base
        while blk < end:
            var j = blk
            var j_end = blk + stride
            while j < j_end:
                var g_re = rp.unsafe_load[width=_W](j)
                var g_im = ip.unsafe_load[width=_W](j)
                var r_re = rp.unsafe_load[width=_W](j + stride)
                var r_im = ip.unsafe_load[width=_W](j + stride)
                rp.unsafe_store(j, c * g_re + (a_re * r_re - a_im * r_im))
                ip.unsafe_store(j, c * g_im + (a_re * r_im + a_im * r_re))
                rp.unsafe_store(j + stride, c * r_re + (b_re * g_re - b_im * g_im))
                ip.unsafe_store(j + stride, c * r_im + (b_re * g_im + b_im * g_re))
                j += _W
            blk += step


def _drive_high(
    rp: _FPtr,
    ip: _FPtr,
    n: Int,
    q_start: Int,
    c: Float64,
    a_re: Float64,
    a_im: Float64,
    b_re: Float64,
    b_im: Float64,
):
    """Apply single-atom drive rotations for high qubits q = q_start .. n - 1 (contiguous streaming)."""
    var dim = 1 << n
    var use_par = n >= _PAR_HIGH_MIN_ATOMS
    var nthreads = max(1, parallelism_level()) if use_par else 1
    for q in range(q_start, n):
        var stride = 1 << q
        var step = stride << 1
        if use_par:
            var half = dim >> 1
            var lo_mask = stride - 1
            var chunk = ((half + nthreads - 1) // nthreads + _W - 1) & ~(_W - 1)
            var actual = (half + chunk - 1) // chunk

            def task(
                tid: Int
            ) {imm rp, imm ip, imm stride, imm lo_mask, imm chunk, imm half, imm c, imm a_re, imm a_im, imm b_re, imm b_im}:
                var p = tid * chunk
                var p_hi = min(p + chunk, half)
                while p < p_hi:
                    var g = ((p & ~lo_mask) << 1) | (p & lo_mask)
                    var r = g + stride
                    var g_re = rp.unsafe_load[width=_W](g)
                    var g_im = ip.unsafe_load[width=_W](g)
                    var r_re = rp.unsafe_load[width=_W](r)
                    var r_im = ip.unsafe_load[width=_W](r)
                    rp.unsafe_store(g, c * g_re + (a_re * r_re - a_im * r_im))
                    ip.unsafe_store(g, c * g_im + (a_re * r_im + a_im * r_re))
                    rp.unsafe_store(r, c * r_re + (b_re * g_re - b_im * g_im))
                    ip.unsafe_store(r, c * r_im + (b_re * g_im + b_im * g_re))
                    p += _W

            parallelize(task, actual)
        else:
            var blk = 0
            while blk < dim:
                var j = blk
                var j_end = blk + stride
                while j < j_end:
                    var g_re = rp.unsafe_load[width=_W](j)
                    var g_im = ip.unsafe_load[width=_W](j)
                    var r_re = rp.unsafe_load[width=_W](j + stride)
                    var r_im = ip.unsafe_load[width=_W](j + stride)
                    rp.unsafe_store(j, c * g_re + (a_re * r_re - a_im * r_im))
                    ip.unsafe_store(j, c * g_im + (a_re * r_im + a_im * r_re))
                    rp.unsafe_store(j + stride, c * r_re + (b_re * g_re - b_im * g_im))
                    ip.unsafe_store(j + stride, c * r_im + (b_re * g_im + b_im * g_re))
                    j += _W
                blk += step


def _drive(mut st: RydbergState, omega: Float64, phi: Float64, dt_us: Float64):
    """exp(-i dt Omega/2 (cos phi X - sin phi Y)) on every atom: [[c, -i s e^{i phi}], [-i s e^{-i phi}, c]]
    in the basis (|g>, |r>) = (bit 0, bit 1)."""
    if omega == 0.0:
        return
    var theta = omega * dt_us / 2.0
    var c = cos(theta)
    var s = sin(theta)
    var a_re = s * sin(phi)  # (-i s e^{i phi}) = s sin(phi) - i s cos(phi)
    var a_im = -s * cos(phi)
    var b_re = -s * sin(phi)  # (-i s e^{-i phi}) = -s sin(phi) - i s cos(phi)
    var b_im = -s * cos(phi)
    var n = st.n
    var dim = len(st.re)
    var rp = st.re.unsafe_ptr().as_unsafe_any_origin()
    var ip = st.im.unsafe_ptr().as_unsafe_any_origin()
    var q_low = min(n, _BLOCK_BITS)
    var blk_len = 1 << q_low
    var nblocks = dim >> q_low
    if n >= _PAR_BLOCK_MIN_ATOMS:
        var nchunks = min(nblocks, max(1, parallelism_level()))
        var bchunk = (nblocks + nchunks - 1) // nchunks
        nchunks = (nblocks + bchunk - 1) // bchunk

        def task(
            tid: Int
        ) {imm rp, imm ip, imm blk_len, imm q_low, imm bchunk, imm nblocks, imm c, imm a_re, imm a_im, imm b_re, imm b_im}:
            var b_lo = tid * bchunk
            var b_hi = min(b_lo + bchunk, nblocks)
            for bi in range(b_lo, b_hi):
                _drive_block_low(rp, ip, bi * blk_len, blk_len, q_low, c, a_re, a_im, b_re, b_im)

        parallelize(task, nchunks)
    else:
        for bi in range(nblocks):
            _drive_block_low(rp, ip, bi * blk_len, blk_len, q_low, c, a_re, a_im, b_re, b_im)
    if n > q_low:
        _drive_high(rp, ip, n, q_low, c, a_re, a_im, b_re, b_im)
    _ = len(st.re); _ = len(st.im)


def _fused_diag_and_drive(
    mut st: RydbergState,
    vd_re: List[Float64],
    vd_im: List[Float64],
    pop: List[UInt8],
    mut det_re: List[Float64],
    mut det_im: List[Float64],
    det_dt: Float64,
    omega: Float64,
    phi: Float64,
    dt_us: Float64,
):
    """Apply precomputed full diagonal phase followed by all single-atom drives, fusing diag + low qubits in L1."""
    var n = st.n
    var dim = len(st.re)
    var has_det = det_dt != 0.0
    if has_det:
        _fill_det_table(det_dt, n, det_re, det_im)
    var has_drive = omega != 0.0
    var c = 1.0
    var a_re = 0.0
    var a_im = 0.0
    var b_re = 0.0
    var b_im = 0.0
    if has_drive:
        var theta = omega * dt_us / 2.0
        c = cos(theta)
        var s = sin(theta)
        a_re = s * sin(phi)
        a_im = -s * cos(phi)
        b_re = -s * sin(phi)
        b_im = -s * cos(phi)
    var rp = st.re.unsafe_ptr().as_unsafe_any_origin()
    var ip = st.im.unsafe_ptr().as_unsafe_any_origin()
    var vrp = vd_re.unsafe_ptr()
    var vip = vd_im.unsafe_ptr()
    var pp = pop.unsafe_ptr()
    var drp = det_re.unsafe_ptr()
    var dip = det_im.unsafe_ptr()
    var q_low = min(n, _BLOCK_BITS)
    var blk_len = 1 << q_low
    var nblocks = dim >> q_low
    if n >= _PAR_BLOCK_MIN_ATOMS:
        var nchunks = min(nblocks, max(1, parallelism_level()))
        var bchunk = (nblocks + nchunks - 1) // nchunks
        nchunks = (nblocks + bchunk - 1) // bchunk

        def task(
            tid: Int
        ) {
            imm rp, imm ip, imm vrp, imm vip, imm pp, imm drp, imm dip,
            imm has_det, imm has_drive, imm blk_len, imm q_low, imm bchunk, imm nblocks,
            imm c, imm a_re, imm a_im, imm b_re, imm b_im,
        }:
            var b_lo = tid * bchunk
            var b_hi = min(b_lo + bchunk, nblocks)
            for bi in range(b_lo, b_hi):
                var base = bi * blk_len
                _diag_block(rp, ip, vrp, vip, pp, drp, dip, has_det, base, base + blk_len)
                if has_drive:
                    _drive_block_low(rp, ip, base, blk_len, q_low, c, a_re, a_im, b_re, b_im)

        parallelize(task, nchunks)
    else:
        for bi in range(nblocks):
            var base = bi * blk_len
            _diag_block(rp, ip, vrp, vip, pp, drp, dip, has_det, base, base + blk_len)
            if has_drive:
                _drive_block_low(rp, ip, base, blk_len, q_low, c, a_re, a_im, b_re, b_im)
    if has_drive and n > q_low:
        _drive_high(rp, ip, n, q_low, c, a_re, a_im, b_re, b_im)
    _ = len(st.re); _ = len(st.im); _ = len(vd_re); _ = len(vd_im)
    _ = len(pop); _ = len(det_re); _ = len(det_im)


def _precompute_vdiag_phases(
    vdiag: List[Float64], dt_us: Float64, n: Int, mut vd_re: List[Float64], mut vd_im: List[Float64]
):
    var dim = len(vdiag)
    var vp = vdiag.unsafe_ptr()
    var vrp = vd_re.unsafe_ptr().as_unsafe_any_origin()
    var vip = vd_im.unsafe_ptr().as_unsafe_any_origin()
    if n >= _PAR_HIGH_MIN_ATOMS:
        var nchunks = min(dim, max(1, parallelism_level()))
        var chunk = (dim + nchunks - 1) // nchunks
        nchunks = (dim + chunk - 1) // chunk

        def task(tid: Int) {imm vp, imm vrp, imm vip, imm dt_us, imm chunk, imm dim}:
            var lo = tid * chunk
            var hi = min(lo + chunk, dim)
            for b in range(lo, hi):
                var ang = -vp[unsafe_offset=b] * dt_us
                vrp[unsafe_offset=b] = cos(ang)
                vip[unsafe_offset=b] = sin(ang)

        parallelize(task, nchunks)
    else:
        for b in range(dim):
            var ang = -vp[unsafe_offset=b] * dt_us
            vrp[unsafe_offset=b] = cos(ang)
            vip[unsafe_offset=b] = sin(ang)
    _ = len(vdiag); _ = len(vd_re); _ = len(vd_im)


def simulate_analog(prog: AnalogProgram, c6: Float64, step_ns: Float64 = 1.0) raises -> List[Float64]:
    """Final measurement probabilities over the 2^n basis states (bit i = atom i in |r>)."""
    var n = prog.num_atoms()
    if n == 0 or n > MAX_ATOMS:
        raise Error("QM-E956: the local Rydberg simulator takes 1.." + String(MAX_ATOMS) + " atoms")
    var st = RydbergState(n)
    var dim = 1 << n
    var vdiag = _interaction_diagonal(prog, c6)
    var pop = _popcounts(n)
    var vd_re = List[Float64]()
    var vd_im = List[Float64]()
    var det_re = List[Float64](length=n + 1, fill=1.0)
    var det_im = List[Float64](length=n + 1, fill=0.0)
    var cached_dt = -1.0
    for p in prog.pulses:
        var dur = Float64(p.duration())
        var steps = max(1, Int(dur / step_ns + 0.5))
        var h = dur / Float64(steps)
        var dt_us = h / 1000.0
        # Fuse adjacent half-steps (Strang splitting) and precompute exp(-i V_b dt_us) once per dt_us.
        if steps > 1 and cached_dt != dt_us:
            if len(vd_re) != dim:
                vd_re = List[Float64](length=dim, fill=0.0)
                vd_im = List[Float64](length=dim, fill=0.0)
            _precompute_vdiag_phases(vdiag, dt_us, n, vd_re, vd_im)
            cached_dt = dt_us
        var de_prev = p.detuning.at(0.5 * h)
        _diag_phase_direct(st, vdiag, pop, de_prev, dt_us / 2.0)
        _drive(st, p.amplitude.at(0.5 * h), p.phase, dt_us)
        for k in range(1, steps):
            var t_mid = (Float64(k) + 0.5) * h
            var de_next = p.detuning.at(t_mid)
            var om = p.amplitude.at(t_mid)
            _fused_diag_and_drive(
                st, vd_re, vd_im, pop, det_re, det_im, (de_prev + de_next) * (dt_us / 2.0), om, p.phase, dt_us
            )
            de_prev = de_next
        _diag_phase_direct(st, vdiag, pop, de_prev, dt_us / 2.0)
    return st.probabilities()


def bitstring_of(index: Int, n: Int) -> String:
    """Basis index -> bitstring in register order: atom 0 is the leftmost character."""
    var s = String()
    for i in range(n):
        s += "1" if ((index >> i) & 1) == 1 else "0"
    return s^


def sample_analog(probs: List[Float64], n: Int, shots: Int, seed: UInt64) -> Dict[String, Int]:
    var cdf = List[Float64](capacity=len(probs))
    var acc = 0.0
    for p in probs:
        acc += p
        cdf.append(acc)
    var rng = Rng(seed)
    var out = Dict[String, Int]()
    for _ in range(shots):
        var u = rng.uniform() * acc
        var lo = 0
        var hi = len(cdf) - 1
        while lo < hi:
            var mid = (lo + hi) // 2
            if cdf[mid] > u:
                hi = mid
            else:
                lo = mid + 1
        var key = bitstring_of(lo, n)
        out[key] = out.get(key, 0) + 1
    return out^
