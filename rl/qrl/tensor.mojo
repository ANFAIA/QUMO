"""f32 matrices, GEMM family and vector kernels for the native RL stack.

Everything here is portable SIMD Mojo (no vendor intrinsics, no BLAS): a register-tiled outer-product GEMM and a few
row-wise vector kernels, all operating on raw f32 pointers (`FPtr`). MOJO_PORT.md sections 4.2 and 15 (G1).

Conventions
  * Row-major storage with an explicit leading dimension (`lda`, `ldb`, `ldc` = distance in floats between rows).
  * `gemm_*` compute `C[m, n] (+)= op(A) . op(B)`; `acc = True` accumulates into C, `acc = False` overwrites it.
      gemm_nn : C = A[m,k]   . B[k,n]      backward `dx = dz W`, forward when the weight is held transposed
      gemm_nt : C = A[m,k]   . B[n,k]^T    forward `x W^T`
      gemm_tn : C = A[k,m]^T . B[k,n]      backward `dW = dz^T x`
  * Kernels are single-threaded and re-entrant (the nt variant allocates its own scratch); threading happens one
    level up (virtual workers, MOJO_PORT.md section 3).
  * Raw-pointer code: there are no bounds checks. A kernel reads exactly the elements of the operands it is given
    (`A`: m rows of k, `B`: k rows of n, etc.) and writes exactly `C[0:m, 0:n]`; the tests surround every buffer with
    sentinel guard regions to prove it.
  * Every output element of gemm_nn / gemm_tn is a single sequential fused-multiply-add chain over the k index, so
    its value does not depend on which tile or SIMD width produced it (bit-identical across edge/interior tiles).
    gemm_nt uses the same chain except on its small-matrix path, which sums with SIMD partial sums along k.
  * Callers keep the owning lists alive with `_ = len(lst)` after the last use of a pointer taken from them
    (ASAP destruction, docs/guides/mojo-guide.md).
"""

from std.math import fma
from std.memory import unsafe_stack_allocation

# The one pointer alias of the contract; every other qrl module imports it from here.
comptime FPtr = MutPointer[Float32, MutAnyOrigin]
comptime LANES = 8
comptime CHUNK_ROWS = 512
comptime VW = 16

comptime _F32 = DType.float32
comptime _KC = 128
comptime _NC = 64  # 4 strips of 16 columns; _KC * _NC * 4 bytes = 32 KB (4x a_pack reuse, 2 passes for k<=256)
comptime GEMM_NT_PACK_MIN = 8  # minimum m and n for packed gemm_nt / pre-transposed gemm_nn path


struct Mat(Movable, Copyable):
    """Row-major f32 matrix."""

    var rows: Int
    var cols: Int
    var data: List[Float32]

    def __init__(out self, rows: Int, cols: Int):
        self.rows = rows
        self.cols = cols
        self.data = List[Float32](length=rows * cols, fill=0.0)

    def ptr(mut self) -> FPtr:
        return self.data.unsafe_ptr().as_unsafe_any_origin()


# ------------------------------------------------------------------------------------------------ GEMM tile kernel


@always_inline
def _tile_packed_nn[
    MR: Int
](
    kc: Int,
    a: FPtr,
    lda: Int,
    i0: Int,
    k0: Int,
    bp: FPtr,
    c: FPtr,
    ldc: Int,
    j0: Int,
    acc: Bool,
):
    """MR x 16 output tile with contiguous packed B[kc, 16] and row-major A[i0:i0+MR, k0:k0+kc]."""
    comptime W = 16
    var c0 = SIMD[_F32, W](0)
    var c1 = SIMD[_F32, W](0)
    var c2 = SIMD[_F32, W](0)
    var c3 = SIMD[_F32, W](0)
    if acc:
        c0 = c.unsafe_load[width=W](i0 * ldc + j0)
        comptime if MR > 1:
            c1 = c.unsafe_load[width=W]((i0 + 1) * ldc + j0)
        comptime if MR > 2:
            c2 = c.unsafe_load[width=W]((i0 + 2) * ldc + j0)
            c3 = c.unsafe_load[width=W]((i0 + 3) * ldc + j0)
    var a0 = i0 * lda + k0
    var a1 = a0 + lda
    var a2 = a1 + lda
    var a3 = a2 + lda
    var p = 0
    while p + 4 <= kc:
        comptime for u in range(4):
            var bv = bp.unsafe_load[width=W]((p + u) * W)
            c0 = fma(SIMD[_F32, W](a[unsafe_offset = a0 + p + u]), bv, c0)
            comptime if MR > 1:
                c1 = fma(SIMD[_F32, W](a[unsafe_offset = a1 + p + u]), bv, c1)
            comptime if MR > 2:
                c2 = fma(SIMD[_F32, W](a[unsafe_offset = a2 + p + u]), bv, c2)
                c3 = fma(SIMD[_F32, W](a[unsafe_offset = a3 + p + u]), bv, c3)
        p += 4
    while p < kc:
        var bv = bp.unsafe_load[width=W](p * W)
        c0 = fma(SIMD[_F32, W](a[unsafe_offset = a0 + p]), bv, c0)
        comptime if MR > 1:
            c1 = fma(SIMD[_F32, W](a[unsafe_offset = a1 + p]), bv, c1)
        comptime if MR > 2:
            c2 = fma(SIMD[_F32, W](a[unsafe_offset = a2 + p]), bv, c2)
            c3 = fma(SIMD[_F32, W](a[unsafe_offset = a3 + p]), bv, c3)
        p += 1
    c.unsafe_store(i0 * ldc + j0, c0)
    comptime if MR > 1:
        c.unsafe_store((i0 + 1) * ldc + j0, c1)
    comptime if MR > 2:
        c.unsafe_store((i0 + 2) * ldc + j0, c2)
        c.unsafe_store((i0 + 3) * ldc + j0, c3)


@always_inline
def _tile_packed_tn[
    MR: Int
](
    kc: Int,
    ap: FPtr,
    bp: FPtr,
    c: FPtr,
    ldc: Int,
    i0: Int,
    j0: Int,
    acc: Bool,
):
    """MR x 16 output tile with contiguous packed A[kc, 4] and packed B[kc, 16]."""
    comptime W = 16
    var c0 = SIMD[_F32, W](0)
    var c1 = SIMD[_F32, W](0)
    var c2 = SIMD[_F32, W](0)
    var c3 = SIMD[_F32, W](0)
    if acc:
        c0 = c.unsafe_load[width=W](i0 * ldc + j0)
        comptime if MR > 1:
            c1 = c.unsafe_load[width=W]((i0 + 1) * ldc + j0)
        comptime if MR > 2:
            c2 = c.unsafe_load[width=W]((i0 + 2) * ldc + j0)
            c3 = c.unsafe_load[width=W]((i0 + 3) * ldc + j0)
    var p = 0
    while p + 4 <= kc:
        comptime for u in range(4):
            var bv = bp.unsafe_load[width=W]((p + u) * W)
            var ab = (p + u) * 4
            c0 = fma(SIMD[_F32, W](ap[unsafe_offset=ab]), bv, c0)
            comptime if MR > 1:
                c1 = fma(SIMD[_F32, W](ap[unsafe_offset = ab + 1]), bv, c1)
            comptime if MR > 2:
                c2 = fma(SIMD[_F32, W](ap[unsafe_offset = ab + 2]), bv, c2)
                c3 = fma(SIMD[_F32, W](ap[unsafe_offset = ab + 3]), bv, c3)
        p += 4
    while p < kc:
        var bv = bp.unsafe_load[width=W](p * W)
        var ab = p * 4
        c0 = fma(SIMD[_F32, W](ap[unsafe_offset=ab]), bv, c0)
        comptime if MR > 1:
            c1 = fma(SIMD[_F32, W](ap[unsafe_offset = ab + 1]), bv, c1)
        comptime if MR > 2:
            c2 = fma(SIMD[_F32, W](ap[unsafe_offset = ab + 2]), bv, c2)
            c3 = fma(SIMD[_F32, W](ap[unsafe_offset = ab + 3]), bv, c3)
        p += 1
    c.unsafe_store(i0 * ldc + j0, c0)
    comptime if MR > 1:
        c.unsafe_store((i0 + 1) * ldc + j0, c1)
    comptime if MR > 2:
        c.unsafe_store((i0 + 2) * ldc + j0, c2)
        c.unsafe_store((i0 + 3) * ldc + j0, c3)


@always_inline
def _tile_k[
    MR: Int, W: Int, TA: Bool
](
    k0: Int,
    kc: Int,
    a: FPtr,
    lda: Int,
    i0: Int,
    b: FPtr,
    ldb: Int,
    j0: Int,
    c: FPtr,
    ldc: Int,
    acc: Bool,
):
    """One MR x W output tile over `p in k0..k0+kc` without packing (used for small m or column tails)."""
    var c0 = SIMD[_F32, W](0)
    var c1 = SIMD[_F32, W](0)
    var c2 = SIMD[_F32, W](0)
    var c3 = SIMD[_F32, W](0)
    if acc:
        c0 = c.unsafe_load[width=W](i0 * ldc + j0)
        comptime if MR > 1:
            c1 = c.unsafe_load[width=W]((i0 + 1) * ldc + j0)
        comptime if MR > 2:
            c2 = c.unsafe_load[width=W]((i0 + 2) * ldc + j0)
            c3 = c.unsafe_load[width=W]((i0 + 3) * ldc + j0)
    for p in range(k0, k0 + kc):
        var bv = b.unsafe_load[width=W](p * ldb + j0)
        comptime if TA:
            var base = p * lda + i0
            c0 = fma(SIMD[_F32, W](a[unsafe_offset=base]), bv, c0)
            comptime if MR > 1:
                c1 = fma(SIMD[_F32, W](a[unsafe_offset = base + 1]), bv, c1)
            comptime if MR > 2:
                c2 = fma(SIMD[_F32, W](a[unsafe_offset = base + 2]), bv, c2)
                c3 = fma(SIMD[_F32, W](a[unsafe_offset = base + 3]), bv, c3)
        else:
            c0 = fma(SIMD[_F32, W](a[unsafe_offset = i0 * lda + p]), bv, c0)
            comptime if MR > 1:
                c1 = fma(SIMD[_F32, W](a[unsafe_offset = (i0 + 1) * lda + p]), bv, c1)
            comptime if MR > 2:
                c2 = fma(SIMD[_F32, W](a[unsafe_offset = (i0 + 2) * lda + p]), bv, c2)
                c3 = fma(SIMD[_F32, W](a[unsafe_offset = (i0 + 3) * lda + p]), bv, c3)
    c.unsafe_store(i0 * ldc + j0, c0)
    comptime if MR > 1:
        c.unsafe_store((i0 + 1) * ldc + j0, c1)
    comptime if MR > 2:
        c.unsafe_store((i0 + 2) * ldc + j0, c2)
        c.unsafe_store((i0 + 3) * ldc + j0, c3)


@always_inline
def _row_block_range[
    MR: Int, TA: Bool
](
    j_start: Int,
    j_end: Int,
    k0: Int,
    kc: Int,
    a: FPtr,
    lda: Int,
    i0: Int,
    b: FPtr,
    ldb: Int,
    c: FPtr,
    ldc: Int,
    acc: Bool,
):
    """MR output rows over columns `j_start..j_end`: 16-wide tiles, then 8, 4 and 1."""
    var j = j_start
    while j + 16 <= j_end:
        _tile_k[MR, 16, TA](k0, kc, a, lda, i0, b, ldb, j, c, ldc, acc)
        j += 16
    if j + 8 <= j_end:
        _tile_k[MR, 8, TA](k0, kc, a, lda, i0, b, ldb, j, c, ldc, acc)
        j += 8
    if j + 4 <= j_end:
        _tile_k[MR, 4, TA](k0, kc, a, lda, i0, b, ldb, j, c, ldc, acc)
        j += 4
    while j < j_end:
        _tile_k[MR, 1, TA](k0, kc, a, lda, i0, b, ldb, j, c, ldc, acc)
        j += 1


@always_inline
def _pack_a_tn[MR: Int](kc: Int, k0: Int, a: FPtr, lda: Int, i0: Int, ap: FPtr):
    """Packs `A[k0:k0+kc, i0:i0+MR]` (TA=True) into contiguous `ap[kc, 4]`."""
    for p in range(kc):
        var base = (k0 + p) * lda + i0
        comptime if MR == 4:
            ap.unsafe_store(p * 4, a.unsafe_load[width=4](base))
        elif MR == 2:
            ap[unsafe_offset = p * 4] = a[unsafe_offset=base]
            ap[unsafe_offset = p * 4 + 1] = a[unsafe_offset = base + 1]
        else:
            ap[unsafe_offset = p * 4] = a[unsafe_offset=base]


@always_inline
def _run_packed_rows[
    MR: Int, TA: Bool
](
    i0: Int,
    kc: Int,
    k0: Int,
    n16: Int,
    jb: Int,
    a: FPtr,
    lda: Int,
    bp: FPtr,
    ap: FPtr,
    c: FPtr,
    ldc: Int,
    acc_k: Bool,
):
    comptime if TA:
        _pack_a_tn[MR](kc, k0, a, lda, i0, ap)
        for s in range(n16):
            _tile_packed_tn[MR](kc, ap, bp.unsafe_offset(s * kc * 16), c, ldc, i0, jb + s * 16, acc_k)
    else:
        for s in range(n16):
            _tile_packed_nn[MR](kc, a, lda, i0, k0, bp.unsafe_offset(s * kc * 16), c, ldc, jb + s * 16, acc_k)


@always_inline
def _gemm_core[
    TA: Bool
](m: Int, n: Int, k: Int, a: FPtr, lda: Int, b: FPtr, ldb: Int, c: FPtr, ldc: Int, acc: Bool):
    """Shared driver of gemm_nn (TA False) and gemm_tn (TA True): L1-tiled KC x NC with stack-packed B (and A for TA)
    so every output element executes the exact sequential FMA chain over p = 0..k-1 without cache-set aliasing."""
    if m <= 0 or n <= 0:
        return
    if k <= 0:
        if not acc:
            for i in range(m):
                fill_f32(c.unsafe_offset(i * ldc), n, 0.0)
        return
    if m < 8 or n < 16:
        var i = 0
        while i + 4 <= m:
            _row_block_range[4, TA](0, n, 0, k, a, lda, i, b, ldb, c, ldc, acc)
            i += 4
        if i + 2 <= m:
            _row_block_range[2, TA](0, n, 0, k, a, lda, i, b, ldb, c, ldc, acc)
            i += 2
        if i < m:
            _row_block_range[1, TA](0, n, 0, k, a, lda, i, b, ldb, c, ldc, acc)
        return

    var bp = unsafe_stack_allocation[_KC * _NC, Float32, alignment=64]().as_unsafe_any_origin()
    var ap = unsafe_stack_allocation[_KC * 4, Float32, alignment=64]().as_unsafe_any_origin()

    var k0 = 0
    while k0 < k:
        var kc = min(_KC, k - k0)
        var acc_k = acc or (k0 > 0)
        var jb = 0
        while jb < n:
            var nc = min(_NC, n - jb)
            var n16 = nc // 16
            if n16 > 0:
                # Pack n16 strips of (kc x 16) contiguously into stack L1 buffer
                for s in range(n16):
                    var dst = bp.unsafe_offset(s * kc * 16)
                    var col = jb + s * 16
                    for p in range(kc):
                        dst.unsafe_store(p * 16, b.unsafe_load[width=16]((k0 + p) * ldb + col))
                var i = 0
                while i + 4 <= m:
                    _run_packed_rows[4, TA](i, kc, k0, n16, jb, a, lda, bp, ap, c, ldc, acc_k)
                    i += 4
                if i + 2 <= m:
                    _run_packed_rows[2, TA](i, kc, k0, n16, jb, a, lda, bp, ap, c, ldc, acc_k)
                    i += 2
                if i < m:
                    _run_packed_rows[1, TA](i, kc, k0, n16, jb, a, lda, bp, ap, c, ldc, acc_k)
            var j_tail = jb + n16 * 16
            if j_tail < jb + nc:
                var i = 0
                while i + 4 <= m:
                    _row_block_range[4, TA](j_tail, jb + nc, k0, kc, a, lda, i, b, ldb, c, ldc, acc_k)
                    i += 4
                if i + 2 <= m:
                    _row_block_range[2, TA](j_tail, jb + nc, k0, kc, a, lda, i, b, ldb, c, ldc, acc_k)
                    i += 2
                if i < m:
                    _row_block_range[1, TA](j_tail, jb + nc, k0, kc, a, lda, i, b, ldb, c, ldc, acc_k)
            jb += nc
        k0 += kc


def gemm_nn(m: Int, n: Int, k: Int, a: FPtr, lda: Int, b: FPtr, ldb: Int, c: FPtr, ldc: Int, acc: Bool):
    """C[m,n] (+)= A[m,k] . B[k,n]."""
    _gemm_core[False](m, n, k, a, lda, b, ldb, c, ldc, acc)


def gemm_tn(m: Int, n: Int, k: Int, a: FPtr, lda: Int, b: FPtr, ldb: Int, c: FPtr, ldc: Int, acc: Bool):
    """C[m,n] (+)= A[k,m]^T . B[k,n]."""
    _gemm_core[True](m, n, k, a, lda, b, ldb, c, ldc, acc)


# ------------------------------------------------------------------------------------------------ gemm_nt


@always_inline
def _transpose_4x4(src: FPtr, lds: Int, dst: FPtr, ldd: Int):
    """SIMD 4x4 float32 transpose: dst[j*ldd + i] = src[i*lds + j]."""
    var r0 = src.unsafe_load[width=4](0)
    var r1 = src.unsafe_load[width=4](lds)
    var r2 = src.unsafe_load[width=4](2 * lds)
    var r3 = src.unsafe_load[width=4](3 * lds)
    var t0 = r0.interleave(r2)  # [r0[0], r2[0], r0[1], r2[1], r0[2], r2[2], r0[3], r2[3]]
    var t1 = r1.interleave(r3)  # [r1[0], r3[0], r1[1], r3[1], r1[2], r3[2], r1[3], r3[3]]
    var u0 = t0.slice[4, offset=0]().interleave(t1.slice[4, offset=0]())
    var u1 = t0.slice[4, offset=4]().interleave(t1.slice[4, offset=4]())
    dst.unsafe_store(0, u0.slice[4, offset=0]())
    dst.unsafe_store(ldd, u0.slice[4, offset=4]())
    dst.unsafe_store(2 * ldd, u1.slice[4, offset=0]())
    dst.unsafe_store(3 * ldd, u1.slice[4, offset=4]())


def transpose_into(rows: Int, cols: Int, src: FPtr, lds: Int, dst: FPtr, ldd: Int):
    """`dst[j*ldd + i] = src[i*lds + j]` for `i < rows`, `j < cols` (SIMD 4x4 micro-transposes over 4-row strips).
    Used by callers that keep a transposed copy of a weight for `gemm_nn`."""
    var ib = 0
    while ib + 4 <= rows:
        var jb = 0
        while jb + 4 <= cols:
            _transpose_4x4(src.unsafe_offset(ib * lds + jb), lds, dst.unsafe_offset(jb * ldd + ib), ldd)
            jb += 4
        while jb < cols:
            for i in range(ib, ib + 4):
                dst[unsafe_offset = jb * ldd + i] = src[unsafe_offset = i * lds + jb]
            jb += 1
        ib += 4
    while ib < rows:
        for j in range(cols):
            dst[unsafe_offset = j * ldd + ib] = src[unsafe_offset = ib * lds + j]
        ib += 1


def _gemm_nt_dot(m: Int, n: Int, k: Int, a: FPtr, lda: Int, b: FPtr, ldb: Int, c: FPtr, ldc: Int, acc: Bool):
    """Small-matrix / GEMV path: SIMD dot products (two accumulators, 4-way unrolled over output rows or columns)."""
    var main = (k // (2 * LANES)) * (2 * LANES)
    if n == 1 and m >= 4:
        # 4-row-unrolled GEMV for single-output heads (e.g. value head rows x 1)
        var i = 0
        while i + 4 <= m:
            var ai0 = i * lda
            var ai1 = (i + 1) * lda
            var ai2 = (i + 2) * lda
            var ai3 = (i + 3) * lda
            var s00 = SIMD[_F32, LANES](0)
            var s01 = SIMD[_F32, LANES](0)
            var s10 = SIMD[_F32, LANES](0)
            var s11 = SIMD[_F32, LANES](0)
            var s20 = SIMD[_F32, LANES](0)
            var s21 = SIMD[_F32, LANES](0)
            var s30 = SIMD[_F32, LANES](0)
            var s31 = SIMD[_F32, LANES](0)
            var p = 0
            while p < main:
                var bv0 = b.unsafe_load[width=LANES](p)
                var bv1 = b.unsafe_load[width=LANES](p + LANES)
                s00 = fma(a.unsafe_load[width=LANES](ai0 + p), bv0, s00)
                s01 = fma(a.unsafe_load[width=LANES](ai0 + p + LANES), bv1, s01)
                s10 = fma(a.unsafe_load[width=LANES](ai1 + p), bv0, s10)
                s11 = fma(a.unsafe_load[width=LANES](ai1 + p + LANES), bv1, s11)
                s20 = fma(a.unsafe_load[width=LANES](ai2 + p), bv0, s20)
                s21 = fma(a.unsafe_load[width=LANES](ai2 + p + LANES), bv1, s21)
                s30 = fma(a.unsafe_load[width=LANES](ai3 + p), bv0, s30)
                s31 = fma(a.unsafe_load[width=LANES](ai3 + p + LANES), bv1, s31)
                p += 2 * LANES
            var v0 = (s00 + s01).reduce_add()
            var v1 = (s10 + s11).reduce_add()
            var v2 = (s20 + s21).reduce_add()
            var v3 = (s30 + s31).reduce_add()
            while p < k:
                var bp = b[unsafe_offset=p]
                v0 = fma(a[unsafe_offset = ai0 + p], bp, v0)
                v1 = fma(a[unsafe_offset = ai1 + p], bp, v1)
                v2 = fma(a[unsafe_offset = ai2 + p], bp, v2)
                v3 = fma(a[unsafe_offset = ai3 + p], bp, v3)
                p += 1
            if acc:
                v0 += c[unsafe_offset = i * ldc]
                v1 += c[unsafe_offset = (i + 1) * ldc]
                v2 += c[unsafe_offset = (i + 2) * ldc]
                v3 += c[unsafe_offset = (i + 3) * ldc]
            c[unsafe_offset = i * ldc] = v0
            c[unsafe_offset = (i + 1) * ldc] = v1
            c[unsafe_offset = (i + 2) * ldc] = v2
            c[unsafe_offset = (i + 3) * ldc] = v3
            i += 4
        while i < m:
            var ai = i * lda
            var s0 = SIMD[_F32, LANES](0)
            var s1 = SIMD[_F32, LANES](0)
            var p = 0
            while p < main:
                s0 = fma(a.unsafe_load[width=LANES](ai + p), b.unsafe_load[width=LANES](p), s0)
                s1 = fma(a.unsafe_load[width=LANES](ai + p + LANES), b.unsafe_load[width=LANES](p + LANES), s1)
                p += 2 * LANES
            var v = (s0 + s1).reduce_add()
            while p < k:
                v = fma(a[unsafe_offset = ai + p], b[unsafe_offset=p], v)
                p += 1
            var o = i * ldc
            if acc:
                v += c[unsafe_offset=o]
            c[unsafe_offset=o] = v
            i += 1
        return

    for i in range(m):
        var ai = i * lda
        var j = 0
        while j + 4 <= n:
            var bj0 = j * ldb
            var bj1 = (j + 1) * ldb
            var bj2 = (j + 2) * ldb
            var bj3 = (j + 3) * ldb
            var s00 = SIMD[_F32, LANES](0)
            var s01 = SIMD[_F32, LANES](0)
            var s10 = SIMD[_F32, LANES](0)
            var s11 = SIMD[_F32, LANES](0)
            var s20 = SIMD[_F32, LANES](0)
            var s21 = SIMD[_F32, LANES](0)
            var s30 = SIMD[_F32, LANES](0)
            var s31 = SIMD[_F32, LANES](0)
            var p = 0
            while p < main:
                var av0 = a.unsafe_load[width=LANES](ai + p)
                var av1 = a.unsafe_load[width=LANES](ai + p + LANES)
                s00 = fma(av0, b.unsafe_load[width=LANES](bj0 + p), s00)
                s01 = fma(av1, b.unsafe_load[width=LANES](bj0 + p + LANES), s01)
                s10 = fma(av0, b.unsafe_load[width=LANES](bj1 + p), s10)
                s11 = fma(av1, b.unsafe_load[width=LANES](bj1 + p + LANES), s11)
                s20 = fma(av0, b.unsafe_load[width=LANES](bj2 + p), s20)
                s21 = fma(av1, b.unsafe_load[width=LANES](bj2 + p + LANES), s21)
                s30 = fma(av0, b.unsafe_load[width=LANES](bj3 + p), s30)
                s31 = fma(av1, b.unsafe_load[width=LANES](bj3 + p + LANES), s31)
                p += 2 * LANES
            var v0 = (s00 + s01).reduce_add()
            var v1 = (s10 + s11).reduce_add()
            var v2 = (s20 + s21).reduce_add()
            var v3 = (s30 + s31).reduce_add()
            while p < k:
                var ap = a[unsafe_offset = ai + p]
                v0 = fma(ap, b[unsafe_offset = bj0 + p], v0)
                v1 = fma(ap, b[unsafe_offset = bj1 + p], v1)
                v2 = fma(ap, b[unsafe_offset = bj2 + p], v2)
                v3 = fma(ap, b[unsafe_offset = bj3 + p], v3)
                p += 1
            var o = i * ldc + j
            if acc:
                v0 += c[unsafe_offset=o]
                v1 += c[unsafe_offset = o + 1]
                v2 += c[unsafe_offset = o + 2]
                v3 += c[unsafe_offset = o + 3]
            c[unsafe_offset=o] = v0
            c[unsafe_offset = o + 1] = v1
            c[unsafe_offset = o + 2] = v2
            c[unsafe_offset = o + 3] = v3
            j += 4
        while j < n:
            var bj = j * ldb
            var s0 = SIMD[_F32, LANES](0)
            var s1 = SIMD[_F32, LANES](0)
            var p = 0
            while p < main:
                s0 = fma(a.unsafe_load[width=LANES](ai + p), b.unsafe_load[width=LANES](bj + p), s0)
                s1 = fma(a.unsafe_load[width=LANES](ai + p + LANES), b.unsafe_load[width=LANES](bj + p + LANES), s1)
                p += 2 * LANES
            var v = (s0 + s1).reduce_add()
            while p < k:
                v = fma(a[unsafe_offset = ai + p], b[unsafe_offset = bj + p], v)
                p += 1
            var o = i * ldc + j
            if acc:
                v += c[unsafe_offset=o]
            c[unsafe_offset=o] = v
            j += 1


def gemm_nt(m: Int, n: Int, k: Int, a: FPtr, lda: Int, b: FPtr, ldb: Int, c: FPtr, ldc: Int, acc: Bool):
    """C[m,n] (+)= A[m,k] . B[n,k]^T.

    For matrices with at least 8 rows and 8 columns, B[n,k] is transposed on-the-fly in KC x NC stack panels (zero
    heap allocation) and multiplied by the packed L1 kernel; a caller that multiplies by the same weight many times
    can still pre-transpose once (`transpose_into`) and call `gemm_nn` directly. Smaller shapes use SIMD dot products."""
    if m <= 0 or n <= 0:
        return
    if k <= 0:
        if not acc:
            for i in range(m):
                fill_f32(c.unsafe_offset(i * ldc), n, 0.0)
        return
    if m < GEMM_NT_PACK_MIN or n < GEMM_NT_PACK_MIN:
        _gemm_nt_dot(m, n, k, a, lda, b, ldb, c, ldc, acc)
        return
    var bp = unsafe_stack_allocation[_KC * _NC, Float32, alignment=64]().as_unsafe_any_origin()
    var k0 = 0
    while k0 < k:
        var kc = min(_KC, k - k0)
        var acc_k = acc or (k0 > 0)
        var jb = 0
        while jb < n:
            var nc = min(_NC, n - jb)
            var n16 = nc // 16
            if n16 > 0:
                for s in range(n16):
                    var dst = bp.unsafe_offset(s * kc * 16)
                    var col = jb + s * 16
                    transpose_into(16, kc, b.unsafe_offset(col * ldb + k0), ldb, dst, 16)
                var i = 0
                while i + 4 <= m:
                    for s in range(n16):
                        _tile_packed_nn[4](kc, a, lda, i, k0, bp.unsafe_offset(s * kc * 16), c, ldc, jb + s * 16, acc_k)
                    i += 4
                if i + 2 <= m:
                    for s in range(n16):
                        _tile_packed_nn[2](kc, a, lda, i, k0, bp.unsafe_offset(s * kc * 16), c, ldc, jb + s * 16, acc_k)
                    i += 2
                if i < m:
                    for s in range(n16):
                        _tile_packed_nn[1](kc, a, lda, i, k0, bp.unsafe_offset(s * kc * 16), c, ldc, jb + s * 16, acc_k)
            var j_tail = jb + n16 * 16
            var rem = jb + nc - j_tail
            if rem > 0:
                # Pack the remaining `rem` (< 16) columns of B^T into bp[kc, rem] and run _row_block_range
                transpose_into(rem, kc, b.unsafe_offset(j_tail * ldb + k0), ldb, bp, rem)
                var i = 0
                while i + 4 <= m:
                    _row_block_range[4, False](0, rem, 0, kc, a.unsafe_offset(k0), lda, i, bp, rem, c.unsafe_offset(j_tail), ldc, acc_k)
                    i += 4
                if i + 2 <= m:
                    _row_block_range[2, False](0, rem, 0, kc, a.unsafe_offset(k0), lda, i, bp, rem, c.unsafe_offset(j_tail), ldc, acc_k)
                    i += 2
                if i < m:
                    _row_block_range[1, False](0, rem, 0, kc, a.unsafe_offset(k0), lda, i, bp, rem, c.unsafe_offset(j_tail), ldc, acc_k)
            jb += nc
        k0 += kc


# ------------------------------------------------------------------------------------------------ vector kernels


def add_bias_rows(x: FPtr, rows: Int, cols: Int, bias: FPtr):
    """x[i, :] += bias for every row (x is rows x cols, contiguous)."""
    var main = (cols // LANES) * LANES
    for i in range(rows):
        var base = i * cols
        var j = 0
        while j < main:
            x.unsafe_store(base + j, x.unsafe_load[width=LANES](base + j) + bias.unsafe_load[width=LANES](j))
            j += LANES
        while j < cols:
            x[unsafe_offset = base + j] = x[unsafe_offset = base + j] + bias[unsafe_offset=j]
            j += 1


def relu_inplace(x: FPtr, n: Int):
    """x = max(x, 0); a NaN stays NaN (the usual framework convention)."""
    var zero = SIMD[_F32, LANES](0)
    var main = (n // LANES) * LANES
    var i = 0
    while i < main:
        var v = x.unsafe_load[width=LANES](i)
        x.unsafe_store(i, v.lt(zero).select(zero, v))
        i += LANES
    while i < n:
        if x[unsafe_offset=i] < 0.0:
            x[unsafe_offset=i] = 0.0
        i += 1


def relu_backward(dx: FPtr, pre: FPtr, n: Int):
    """dx *= (pre > 0): the gradient is 0 where the pre-activation is <= 0 (exactly 0 included)."""
    var zero = SIMD[_F32, LANES](0)
    var main = (n // LANES) * LANES
    var i = 0
    while i < main:
        var pv = pre.unsafe_load[width=LANES](i)
        dx.unsafe_store(i, pv.le(zero).select(zero, dx.unsafe_load[width=LANES](i)))
        i += LANES
    while i < n:
        if pre[unsafe_offset=i] <= 0.0:
            dx[unsafe_offset=i] = 0.0
        i += 1


def col_sum_acc(g: FPtr, m: Int, n: Int, dst: FPtr):
    """dst[j] += sum_i g[i, j] (g is m x n contiguous). Rows are summed sequentially per column into a register
    accumulator that is added to `dst` once."""
    comptime W = 16
    var j = 0
    while j + W <= n:
        var s = SIMD[_F32, W](0)
        for i in range(m):
            s += g.unsafe_load[width=W](i * n + j)
        dst.unsafe_store(j, dst.unsafe_load[width=W](j) + s)
        j += W
    while j < n:
        var s: Float32 = 0.0
        for i in range(m):
            s += g[unsafe_offset = i * n + j]
        dst[unsafe_offset=j] = dst[unsafe_offset=j] + s
        j += 1


def saxpy(y: FPtr, x: FPtr, alpha: Float32, n: Int):
    """y += alpha * x (fused multiply-add)."""
    var av = SIMD[_F32, LANES](alpha)
    var main = (n // LANES) * LANES
    var i = 0
    while i < main:
        y.unsafe_store(i, fma(av, x.unsafe_load[width=LANES](i), y.unsafe_load[width=LANES](i)))
        i += LANES
    while i < n:
        y[unsafe_offset=i] = fma(alpha, x[unsafe_offset=i], y[unsafe_offset=i])
        i += 1


def add_inplace(dst: FPtr, src: FPtr, n: Int):
    """dst += src (exact adds; used to reduce the virtual-worker gradient buffers and for embedding row scatter)."""
    var main = (n // LANES) * LANES
    var i = 0
    while i < main:
        dst.unsafe_store(i, dst.unsafe_load[width=LANES](i) + src.unsafe_load[width=LANES](i))
        i += LANES
    while i < n:
        dst[unsafe_offset=i] = dst[unsafe_offset=i] + src[unsafe_offset=i]
        i += 1


def sub_inplace(dst: FPtr, src: FPtr, n: Int):
    """dst -= src (exact subtracts; used for negative sign-embedding accumulation in RouterNet)."""
    var main = (n // LANES) * LANES
    var i = 0
    while i < main:
        dst.unsafe_store(i, dst.unsafe_load[width=LANES](i) - src.unsafe_load[width=LANES](i))
        i += LANES
    while i < n:
        dst[unsafe_offset=i] = dst[unsafe_offset=i] - src[unsafe_offset=i]
        i += 1


def scale_inplace(x: FPtr, n: Int, s: Float32):
    """x *= s."""
    var sv = SIMD[_F32, LANES](s)
    var main = (n // LANES) * LANES
    var i = 0
    while i < main:
        x.unsafe_store(i, x.unsafe_load[width=LANES](i) * sv)
        i += LANES
    while i < n:
        x[unsafe_offset=i] = x[unsafe_offset=i] * s
        i += 1


def fill_f32(x: FPtr, n: Int, v: Float32):
    """x[0:n] = v."""
    var vv = SIMD[_F32, LANES](v)
    var main = (n // LANES) * LANES
    var i = 0
    while i < main:
        x.unsafe_store(i, vv)
        i += LANES
    while i < n:
        x[unsafe_offset=i] = v
        i += 1


def sumsq_f64(p: FPtr, n: Int) -> Float64:
    """Sum of squares accumulated in f64 (8 f64 lanes, fixed reduction order)."""
    var s = SIMD[DType.float64, LANES](0)
    var main = (n // LANES) * LANES
    var i = 0
    while i < main:
        var v = p.unsafe_load[width=LANES](i).cast[DType.float64]()
        s += v * v
        i += LANES
    var total = s.reduce_add()
    while i < n:
        var x = Float64(p[unsafe_offset=i])
        total += x * x
        i += 1
    return total
