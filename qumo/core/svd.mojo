"""Complex singular value decomposition by one-sided Jacobi.

`svd(a)` returns the thin SVD A = U diag(s) V^H of a complex m x n matrix: k = min(m, n),
U is m x k with orthonormal columns, s holds k singular values in non-increasing order and
V is n x k with orthonormal columns. It is the decomposition the matrix product state
simulator (`qumo.sim.mps`) truncates, and it is a plain numerical kernel: it imports nothing
from QUMO, so every layer may use it.

Method: one-sided Jacobi (Hestenes), Algorithm 4.1 of J. Demmel and K. Veselic, "Jacobi's
method is more accurate than QR", LAPACK Working Note 15 (1989), section 4,
https://www.netlib.org/lapack/lawnspdf/lawn15.pdf (SIAM J. Matrix Anal. Appl. 13 (1992)
1204-1245). Plane rotations are applied to pairs of columns of a working copy G of A (and
accumulated in V) until every pair is orthogonal to working precision; the singular values
are then the column norms of G and the left singular vectors its normalized columns.

* A^H A is never formed. Each rotation needs only the three numbers ||g_i||^2, ||g_j||^2 and
  g_i^H g_j of the pair it acts on (the 2 x 2 pivot of the paper). The inner product is
  recomputed from the current columns every time; the squared norms are kept per column and
  recomputed from the new entries whenever a rotation changes the column.
* Complex entries: write g_i^H g_j = |c| e^{i phi}. Multiplying column j by e^{-i phi} makes the
  pivot real, and the paper's real rotation (zeta = (b - a) / (2|c|),
  t = sign(zeta) / (|zeta| + sqrt(1 + zeta^2)), cs = 1 / sqrt(1 + t^2), sn = cs t) then
  orthogonalizes the pair. The combined 2 x 2 matrix [[cs, sn], [-sn e^{-i phi}, cs e^{-i phi}]]
  is unitary, so A = G V^H holds throughout.
* Stopping rule: the paper's relative criterion |g_i^H g_j| <= tol sqrt(||g_i||^2 ||g_j||^2) for
  every pair, with tol = max(m, n) * 2^-52 here. A sweep that rotates no pair ends the
  iteration. At most SVD_MAX_SWEEPS sweeps run; a matrix that has not converged by then raises
  QM-E431 (it has not happened in the tests; Jacobi converges quadratically).
* Wide matrices (m < n) are decomposed through A^H, so the working matrix always has at least
  as many rows as columns.
* The input is divided by its largest entry modulus before the sweeps (a division, so a
  subnormal largest entry works too) and the singular values are multiplied back. Nothing
  overflows inside the sweeps; a singular value above the largest double (possible only when
  entries are within a factor sqrt(m n) of it) comes back as inf, and singular values in the
  subnormal range lose relative precision as such numbers do.
* Negligible columns: a column of G whose norm falls below 1e-40 (of the scaled matrix) is not
  rotated any more. In a rank-deficient matrix the columns that carry rounding noise shrink by
  about 2^-52 per sweep; rotating them on into subnormal numbers made the complex phase of a
  rotation lose its unit modulus, so the rotation was no longer unitary and the large singular
  values went wrong (at 1e-6 in a case met by the MPS simulator). Such a column, and a column
  that is exactly zero, has its left singular vector completed by Gram-Schmidt (two passes)
  against the other columns of U, so U has orthonormal columns also for rank-deficient input.
  Its singular value is the column norm as computed: below 1e-40 times the largest entry
  modulus, with no relative accuracy.

Bounds (QM-E430): min(m, n) <= SVD_MAX_MIN_DIM (1024) and m * n <= SVD_MAX_ENTRIES (2^22, 64 MiB
of complex entries); entries must be finite. A sweep costs O(m n^2) flops for n <= m, and so
does the completion of the left vectors of zero singular values (O(p k) per vector), so with
at most SVD_MAX_SWEEPS sweeps the cap also bounds the running time.

`thin_qr(a)` is the thin Householder QR A = Q R that the MPS simulator uses to move its
orthogonality centre, where no singular values are needed.
"""

from std.math import sqrt

comptime SVD_MAX_MIN_DIM = 1024
comptime SVD_MAX_ENTRIES = 1 << 22
comptime SVD_MAX_SWEEPS = 60
comptime SVD_EPS = 2.220446049250313e-16  # 2^-52
comptime SVD_TINY = 1e-80  # squared column norm (input scaled to max |a_ij| = 1) below which a column is not rotated
comptime CMATRIX_MAX_ENTRIES = 1 << 28


struct CMatrix(Copyable, Writable):
    """Dense complex matrix, row-major, split real and imaginary parts."""

    var rows: Int
    var cols: Int
    var re: List[Float64]
    var im: List[Float64]

    def __init__(out self, rows: Int, cols: Int) raises:
        if rows < 0 or cols < 0 or (rows > 0 and cols > CMATRIX_MAX_ENTRIES // rows):
            raise Error("QM-E430: a complex matrix of " + String(rows) + " x " + String(cols) + " entries cannot be allocated (dimensions must be >= 0 and the product at most 2^28). Hint: pass non-negative dimensions; split the problem if it is this large.")
        self.rows = rows
        self.cols = cols
        self.re = List[Float64](length=rows * cols, fill=0.0)
        self.im = List[Float64](length=rows * cols, fill=0.0)

    @staticmethod
    def identity(n: Int) raises -> CMatrix:
        var m = CMatrix(n, n)
        for i in range(n):
            m.re[i * n + i] = 1.0
        return m^

    @always_inline
    def get_re(self, r: Int, c: Int) -> Float64:
        return self.re[r * self.cols + c]

    @always_inline
    def get_im(self, r: Int, c: Int) -> Float64:
        return self.im[r * self.cols + c]

    @always_inline
    def set(mut self, r: Int, c: Int, re: Float64, im: Float64 = 0.0):
        self.re[r * self.cols + c] = re
        self.im[r * self.cols + c] = im

    def write_to(self, mut w: Some[Writer]):
        w.write("CMatrix(", self.rows, "x", self.cols, ")")


struct SVDResult(Copyable):
    """Thin SVD A = U diag(s) V^H. U: m x k, V: n x k, k = min(m, n), s non-increasing."""

    var u: CMatrix
    var s: List[Float64]
    var v: CMatrix
    var sweeps: Int  # Jacobi sweeps run, the last one rotating no pair

    def __init__(out self, var u: CMatrix, var s: List[Float64], var v: CMatrix, sweeps: Int):
        self.u = u^
        self.s = s^
        self.v = v^
        self.sweeps = sweeps


def check_svd_size(rows: Int, cols: Int) raises:
    """Raise QM-E430 if `svd` refuses a rows x cols matrix."""
    var lo = min(rows, cols)
    if rows < 0 or cols < 0:
        raise Error("QM-E430: svd got a " + String(rows) + " x " + String(cols) + " matrix. Hint: dimensions must be >= 0.")
    if lo > SVD_MAX_MIN_DIM or (rows > 0 and cols > SVD_MAX_ENTRIES // rows):
        raise Error("QM-E430: svd of a " + String(rows) + " x " + String(cols) + " matrix is over the limit (min(m, n) <= " + String(SVD_MAX_MIN_DIM) + " and m * n <= 2^22). Hint: the one-sided Jacobi SVD costs O(m n^2) per sweep; reduce the matrix (for an MPS, a smaller max_bond).")


comptime _SVDW = 4
comptime _BIDIAG_MIN_Q = 25


@always_inline
def _dot_cols(
    gr: MutPointer[Float64, MutAnyOrigin],
    gi: MutPointer[Float64, MutAnyOrigin],
    oi: Int,
    oj: Int,
    n: Int,
) -> Tuple[Float64, Float64]:
    """Compute conj(g_i)^T g_j with 2x-unrolled SIMD accumulators."""
    var vcr0 = SIMD[DType.float64, _SVDW](0.0)
    var vci0 = SIMD[DType.float64, _SVDW](0.0)
    var vcr1 = SIMD[DType.float64, _SVDW](0.0)
    var vci1 = SIMD[DType.float64, _SVDW](0.0)
    var k = 0
    while k + 2 * _SVDW <= n:
        var xr0 = gr.unsafe_load[width=_SVDW](oi + k)
        var xi0 = gi.unsafe_load[width=_SVDW](oi + k)
        var yr0 = gr.unsafe_load[width=_SVDW](oj + k)
        var yi0 = gi.unsafe_load[width=_SVDW](oj + k)
        vcr0 += xr0 * yr0 + xi0 * yi0
        vci0 += xr0 * yi0 - xi0 * yr0
        var xr1 = gr.unsafe_load[width=_SVDW](oi + k + _SVDW)
        var xi1 = gi.unsafe_load[width=_SVDW](oi + k + _SVDW)
        var yr1 = gr.unsafe_load[width=_SVDW](oj + k + _SVDW)
        var yi1 = gi.unsafe_load[width=_SVDW](oj + k + _SVDW)
        vcr1 += xr1 * yr1 + xi1 * yi1
        vci1 += xr1 * yi1 - xi1 * yr1
        k += 2 * _SVDW
    while k + _SVDW <= n:
        var xr = gr.unsafe_load[width=_SVDW](oi + k)
        var xi = gi.unsafe_load[width=_SVDW](oi + k)
        var yr = gr.unsafe_load[width=_SVDW](oj + k)
        var yi = gi.unsafe_load[width=_SVDW](oj + k)
        vcr0 += xr * yr + xi * yi
        vci0 += xr * yi - xi * yr
        k += _SVDW
    var cr = (vcr0 + vcr1).reduce_add()
    var ci = (vci0 + vci1).reduce_add()
    while k < n:
        var xr = gr[unsafe_offset=oi + k]
        var xi = gi[unsafe_offset=oi + k]
        var yr = gr[unsafe_offset=oj + k]
        var yi = gi[unsafe_offset=oj + k]
        cr += xr * yr + xi * yi
        ci += xr * yi - xi * yr
        k += 1
    return (cr, ci)


@always_inline
def _rot_cols(
    gr: MutPointer[Float64, MutAnyOrigin],
    gi: MutPointer[Float64, MutAnyOrigin],
    oi: Int,
    oj: Int,
    n: Int,
    cs: Float64,
    sn: Float64,
    er: Float64,
    ei: Float64,
):
    """Apply the 2x2 unitary [[cs, sn], [-sn e^{-i phi}, cs e^{-i phi}]] to columns oi, oj."""
    var k = 0
    while k + 2 * _SVDW <= n:
        var xr0 = gr.unsafe_load[width=_SVDW](oi + k)
        var xi0 = gi.unsafe_load[width=_SVDW](oi + k)
        var yr0 = gr.unsafe_load[width=_SVDW](oj + k)
        var yi0 = gi.unsafe_load[width=_SVDW](oj + k)
        var ypr0 = er * yr0 - ei * yi0
        var ypi0 = er * yi0 + ei * yr0
        gr.unsafe_store(oi + k, cs * xr0 - sn * ypr0)
        gi.unsafe_store(oi + k, cs * xi0 - sn * ypi0)
        gr.unsafe_store(oj + k, sn * xr0 + cs * ypr0)
        gi.unsafe_store(oj + k, sn * xi0 + cs * ypi0)
        var xr1 = gr.unsafe_load[width=_SVDW](oi + k + _SVDW)
        var xi1 = gi.unsafe_load[width=_SVDW](oi + k + _SVDW)
        var yr1 = gr.unsafe_load[width=_SVDW](oj + k + _SVDW)
        var yi1 = gi.unsafe_load[width=_SVDW](oj + k + _SVDW)
        var ypr1 = er * yr1 - ei * yi1
        var ypi1 = er * yi1 + ei * yr1
        gr.unsafe_store(oi + k + _SVDW, cs * xr1 - sn * ypr1)
        gi.unsafe_store(oi + k + _SVDW, cs * xi1 - sn * ypi1)
        gr.unsafe_store(oj + k + _SVDW, sn * xr1 + cs * ypr1)
        gi.unsafe_store(oj + k + _SVDW, sn * xi1 + cs * ypi1)
        k += 2 * _SVDW
    while k + _SVDW <= n:
        var xr = gr.unsafe_load[width=_SVDW](oi + k)
        var xi = gi.unsafe_load[width=_SVDW](oi + k)
        var yr = gr.unsafe_load[width=_SVDW](oj + k)
        var yi = gi.unsafe_load[width=_SVDW](oj + k)
        var ypr = er * yr - ei * yi
        var ypi = er * yi + ei * yr
        gr.unsafe_store(oi + k, cs * xr - sn * ypr)
        gi.unsafe_store(oi + k, cs * xi - sn * ypi)
        gr.unsafe_store(oj + k, sn * xr + cs * ypr)
        gi.unsafe_store(oj + k, sn * xi + cs * ypi)
        k += _SVDW
    while k < n:
        var xr = gr[unsafe_offset=oi + k]
        var xi = gi[unsafe_offset=oi + k]
        var yr = gr[unsafe_offset=oj + k]
        var yi = gi[unsafe_offset=oj + k]
        var ypr = er * yr - ei * yi
        var ypi = er * yi + ei * yr
        gr[unsafe_offset=oi + k] = cs * xr - sn * ypr
        gi[unsafe_offset=oi + k] = cs * xi - sn * ypi
        gr[unsafe_offset=oj + k] = sn * xr + cs * ypr
        gi[unsafe_offset=oj + k] = sn * xi + cs * ypi
        k += 1


@always_inline
def _rot_cols_norms(
    gr: MutPointer[Float64, MutAnyOrigin],
    gi: MutPointer[Float64, MutAnyOrigin],
    oi: Int,
    oj: Int,
    n: Int,
    cs: Float64,
    sn: Float64,
    er: Float64,
    ei: Float64,
) -> Tuple[Float64, Float64]:
    """Apply the 2x2 unitary to columns oi, oj and return their updated squared norms."""
    var va0 = SIMD[DType.float64, _SVDW](0.0)
    var vb0 = SIMD[DType.float64, _SVDW](0.0)
    var va1 = SIMD[DType.float64, _SVDW](0.0)
    var vb1 = SIMD[DType.float64, _SVDW](0.0)
    var k = 0
    while k + 2 * _SVDW <= n:
        var xr0 = gr.unsafe_load[width=_SVDW](oi + k)
        var xi0 = gi.unsafe_load[width=_SVDW](oi + k)
        var yr0 = gr.unsafe_load[width=_SVDW](oj + k)
        var yi0 = gi.unsafe_load[width=_SVDW](oj + k)
        var ypr0 = er * yr0 - ei * yi0
        var ypi0 = er * yi0 + ei * yr0
        var nxr0 = cs * xr0 - sn * ypr0
        var nxi0 = cs * xi0 - sn * ypi0
        var nyr0 = sn * xr0 + cs * ypr0
        var nyi0 = sn * xi0 + cs * ypi0
        gr.unsafe_store(oi + k, nxr0)
        gi.unsafe_store(oi + k, nxi0)
        gr.unsafe_store(oj + k, nyr0)
        gi.unsafe_store(oj + k, nyi0)
        va0 += nxr0 * nxr0 + nxi0 * nxi0
        vb0 += nyr0 * nyr0 + nyi0 * nyi0
        var xr1 = gr.unsafe_load[width=_SVDW](oi + k + _SVDW)
        var xi1 = gi.unsafe_load[width=_SVDW](oi + k + _SVDW)
        var yr1 = gr.unsafe_load[width=_SVDW](oj + k + _SVDW)
        var yi1 = gi.unsafe_load[width=_SVDW](oj + k + _SVDW)
        var ypr1 = er * yr1 - ei * yi1
        var ypi1 = er * yi1 + ei * yr1
        var nxr1 = cs * xr1 - sn * ypr1
        var nxi1 = cs * xi1 - sn * ypi1
        var nyr1 = sn * xr1 + cs * ypr1
        var nyi1 = sn * xi1 + cs * ypi1
        gr.unsafe_store(oi + k + _SVDW, nxr1)
        gi.unsafe_store(oi + k + _SVDW, nxi1)
        gr.unsafe_store(oj + k + _SVDW, nyr1)
        gi.unsafe_store(oj + k + _SVDW, nyi1)
        va1 += nxr1 * nxr1 + nxi1 * nxi1
        vb1 += nyr1 * nyr1 + nyi1 * nyi1
        k += 2 * _SVDW
    while k + _SVDW <= n:
        var xr = gr.unsafe_load[width=_SVDW](oi + k)
        var xi = gi.unsafe_load[width=_SVDW](oi + k)
        var yr = gr.unsafe_load[width=_SVDW](oj + k)
        var yi = gi.unsafe_load[width=_SVDW](oj + k)
        var ypr = er * yr - ei * yi
        var ypi = er * yi + ei * yr
        var nxr = cs * xr - sn * ypr
        var nxi = cs * xi - sn * ypi
        var nyr = sn * xr + cs * ypr
        var nyi = sn * xi + cs * ypi
        gr.unsafe_store(oi + k, nxr)
        gi.unsafe_store(oi + k, nxi)
        gr.unsafe_store(oj + k, nyr)
        gi.unsafe_store(oj + k, nyi)
        va0 += nxr * nxr + nxi * nxi
        vb0 += nyr * nyr + nyi * nyi
        k += _SVDW
    var na = (va0 + va1).reduce_add()
    var nb = (vb0 + vb1).reduce_add()
    while k < n:
        var xr = gr[unsafe_offset=oi + k]
        var xi = gi[unsafe_offset=oi + k]
        var yr = gr[unsafe_offset=oj + k]
        var yi = gi[unsafe_offset=oj + k]
        var ypr = er * yr - ei * yi
        var ypi = er * yi + ei * yr
        var nxr = cs * xr - sn * ypr
        var nxi = cs * xi - sn * ypi
        var nyr = sn * xr + cs * ypr
        var nyi = sn * xi + cs * ypi
        gr[unsafe_offset=oi + k] = nxr
        gi[unsafe_offset=oi + k] = nxi
        gr[unsafe_offset=oj + k] = nyr
        gi[unsafe_offset=oj + k] = nyi
        na += nxr * nxr + nxi * nxi
        nb += nyr * nyr + nyi * nyi
        k += 1
    return (na, nb)


@always_inline
def _jacobi_pair(
    gr: MutPointer[Float64, MutAnyOrigin],
    gi: MutPointer[Float64, MutAnyOrigin],
    pr: MutPointer[Float64, MutAnyOrigin],
    pi_: MutPointer[Float64, MutAnyOrigin],
    n2p: MutPointer[Float64, MutAnyOrigin],
    np: MutPointer[Float64, MutAnyOrigin],
    i: Int,
    j: Int,
    p: Int,
    q: Int,
    tol: Float64,
) -> Bool:
    """Orthogonalize column pair (i, j) if above tolerance; returns True iff rotated."""
    var a = n2p[unsafe_offset=i]
    var b = n2p[unsafe_offset=j]
    if a < SVD_TINY or b < SVD_TINY:
        return False
    var oi = i * p
    var oj = j * p
    var dot = _dot_cols(gr, gi, oi, oj, p)
    var cr = dot[0]
    var ci = dot[1]
    var thr = tol * np[unsafe_offset=i] * np[unsafe_offset=j]
    var c2 = cr * cr + ci * ci
    if c2 <= thr * thr:
        return False
    var cabs = sqrt(c2)
    var zeta = (b - a) / (2.0 * cabs)
    var t: Float64
    if abs(zeta) > 1e150:
        t = 0.5 / zeta
    else:
        var sg = 1.0 if zeta >= 0.0 else -1.0
        t = sg / (abs(zeta) + sqrt(1.0 + zeta * zeta))
    var cs = 1.0 / sqrt(1.0 + t * t)
    var sn = cs * t
    var er = cr / cabs  # e^{-i phi} = conj(c) / |c|
    var ei = -ci / cabs
    var nn = _rot_cols_norms(gr, gi, oi, oj, p, cs, sn, er, ei)
    n2p[unsafe_offset=i] = nn[0]
    np[unsafe_offset=i] = sqrt(nn[0])
    n2p[unsafe_offset=j] = nn[1]
    np[unsafe_offset=j] = sqrt(nn[1])
    _rot_cols(pr, pi_, i * q, j * q, q, cs, sn, er, ei)
    return True


def _jacobi_sweeps(mut wr: List[Float64], mut wi: List[Float64], p: Int, q: Int,
                   mut vr: List[Float64], mut vi: List[Float64]) raises -> Int:
    """Orthogonalize the q columns (length p, column-major) of W; accumulate the
    rotations in the q x q column-major V. Returns the number of sweeps."""
    var tol = SVD_EPS * Float64(max(p, q))
    var gr = wr.unsafe_ptr().as_unsafe_any_origin()
    var gi = wi.unsafe_ptr().as_unsafe_any_origin()
    var pr = vr.unsafe_ptr().as_unsafe_any_origin()
    var pi_ = vi.unsafe_ptr().as_unsafe_any_origin()
    var norm2 = List[Float64](length=q, fill=0.0)
    var norm = List[Float64](length=q, fill=0.0)
    var n2p = norm2.unsafe_ptr().as_unsafe_any_origin()
    var np = norm.unsafe_ptr().as_unsafe_any_origin()
    for j in range(q):
        var oj = j * p
        var vs = SIMD[DType.float64, _SVDW](0.0)
        var k = 0
        while k + _SVDW <= p:
            var xr = gr.unsafe_load[width=_SVDW](oj + k)
            var xi = gi.unsafe_load[width=_SVDW](oj + k)
            vs += xr * xr + xi * xi
            k += _SVDW
        var s2 = vs.reduce_add()
        while k < p:
            var xr = gr[unsafe_offset=oj + k]
            var xi = gi[unsafe_offset=oj + k]
            s2 += xr * xr + xi * xi
            k += 1
        n2p[unsafe_offset=j] = s2
        np[unsafe_offset=j] = sqrt(s2)

    for sweep in range(SVD_MAX_SWEEPS):
        var rotated = False
        for i in range(q - 1):
            if n2p[unsafe_offset=i] < SVD_TINY:
                continue
            for j in range(i + 1, q):
                if _jacobi_pair(gr, gi, pr, pi_, n2p, np, i, j, p, q, tol):
                    rotated = True
                    if n2p[unsafe_offset=i] < SVD_TINY:
                        break
        if not rotated:
            _ = len(wr); _ = len(wi); _ = len(vr); _ = len(vi); _ = len(norm2); _ = len(norm)
            return sweep + 1
    raise Error("QM-E431: the one-sided Jacobi SVD of a " + String(p) + " x " + String(q) + " matrix did not converge in " + String(SVD_MAX_SWEEPS) + " sweeps. Hint: report the matrix; check it for entries spanning more than ~300 orders of magnitude.")


@always_inline
def _givens_real(a: Float64, b: Float64) -> Tuple[Float64, Float64, Float64]:
    """Compute (c, s, r) with c*a + s*b = r >= 0, -s*a + c*b = 0 (overflow- and subnormal-safe)."""
    if b == 0.0:
        if a >= 0.0:
            return (1.0, 0.0, a)
        return (-1.0, 0.0, -a)
    if a == 0.0:
        if b >= 0.0:
            return (0.0, 1.0, b)
        return (0.0, -1.0, -b)
    var aa = abs(a)
    var ab = abs(b)
    if aa >= ab:
        var t = b / a
        var h = sqrt(1.0 + t * t)
        var c = (1.0 if a >= 0.0 else -1.0) / h
        return (c, c * t, aa * h)
    else:
        var t = a / b
        var h = sqrt(1.0 + t * t)
        var s = (1.0 if b >= 0.0 else -1.0) / h
        return (s * t, s, ab * h)


@always_inline
def _rot_cols_real(
    gr: MutPointer[Float64, MutAnyOrigin],
    gi: MutPointer[Float64, MutAnyOrigin],
    oi: Int,
    oj: Int,
    n: Int,
    c: Float64,
    s: Float64,
):
    """Apply real Givens [[c, -s], [s, c]] on the right to complex columns oi, oj:
    col_i' = c * col_i + s * col_j, col_j' = -s * col_i + c * col_j."""
    var k = 0
    while k + 2 * _SVDW <= n:
        var xr0 = gr.unsafe_load[width=_SVDW](oi + k)
        var xi0 = gi.unsafe_load[width=_SVDW](oi + k)
        var yr0 = gr.unsafe_load[width=_SVDW](oj + k)
        var yi0 = gi.unsafe_load[width=_SVDW](oj + k)
        gr.unsafe_store(oi + k, c * xr0 + s * yr0)
        gi.unsafe_store(oi + k, c * xi0 + s * yi0)
        gr.unsafe_store(oj + k, c * yr0 - s * xr0)
        gi.unsafe_store(oj + k, c * yi0 - s * xi0)
        var xr1 = gr.unsafe_load[width=_SVDW](oi + k + _SVDW)
        var xi1 = gi.unsafe_load[width=_SVDW](oi + k + _SVDW)
        var yr1 = gr.unsafe_load[width=_SVDW](oj + k + _SVDW)
        var yi1 = gi.unsafe_load[width=_SVDW](oj + k + _SVDW)
        gr.unsafe_store(oi + k + _SVDW, c * xr1 + s * yr1)
        gi.unsafe_store(oi + k + _SVDW, c * xi1 + s * yi1)
        gr.unsafe_store(oj + k + _SVDW, c * yr1 - s * xr1)
        gi.unsafe_store(oj + k + _SVDW, c * yi1 - s * xi1)
        k += 2 * _SVDW
    while k + _SVDW <= n:
        var xr = gr.unsafe_load[width=_SVDW](oi + k)
        var xi = gi.unsafe_load[width=_SVDW](oi + k)
        var yr = gr.unsafe_load[width=_SVDW](oj + k)
        var yi = gi.unsafe_load[width=_SVDW](oj + k)
        gr.unsafe_store(oi + k, c * xr + s * yr)
        gi.unsafe_store(oi + k, c * xi + s * yi)
        gr.unsafe_store(oj + k, c * yr - s * xr)
        gi.unsafe_store(oj + k, c * yi - s * xi)
        k += _SVDW
    while k < n:
        var xr = gr[unsafe_offset=oi + k]
        var xi = gi[unsafe_offset=oi + k]
        var yr = gr[unsafe_offset=oj + k]
        var yi = gi[unsafe_offset=oj + k]
        gr[unsafe_offset=oi + k] = c * xr + s * yr
        gi[unsafe_offset=oi + k] = c * xi + s * yi
        gr[unsafe_offset=oj + k] = c * yr - s * xr
        gi[unsafe_offset=oj + k] = c * yi - s * xi
        k += 1


@always_inline
def _householder_vec(
    xr: MutPointer[Float64, MutAnyOrigin],
    xi: MutPointer[Float64, MutAnyOrigin],
    xo: Int,
    vr: MutPointer[Float64, MutAnyOrigin],
    vi: MutPointer[Float64, MutAnyOrigin],
    vo: Int,
    n: Int,
) -> Tuple[Float64, Float64, Float64]:
    """Build Householder H = I - beta v v^H mapping x[xo:xo+n] to (alr, ali) * e_0.
    Returns (beta, alr, ali); beta == 0 means x is zero."""
    var xmax = 0.0
    for t in range(n):
        xmax = max(xmax, max(abs(xr[unsafe_offset=xo + t]), abs(xi[unsafe_offset=xo + t])))
    if xmax == 0.0:
        return (0.0, 0.0, 0.0)
    var vn2 = SIMD[DType.float64, _SVDW](0.0)
    var t = 0
    while t + _SVDW <= n:
        var a = xr.unsafe_load[width=_SVDW](xo + t) / xmax
        var b = xi.unsafe_load[width=_SVDW](xo + t) / xmax
        vn2 += a * a + b * b
        t += _SVDW
    var n2 = vn2.reduce_add()
    while t < n:
        var a = xr[unsafe_offset=xo + t] / xmax
        var b = xi[unsafe_offset=xo + t] / xmax
        n2 += a * a + b * b
        t += 1
    var norm_s = sqrt(n2)
    var norm_x = norm_s * xmax
    var x0r = xr[unsafe_offset=xo] / xmax
    var x0i = xi[unsafe_offset=xo] / xmax
    var x0m = max(abs(x0r), abs(x0i))
    var r0 = 0.0
    var er = 1.0
    var ei = 0.0
    if x0m > 0.0:
        var pr = x0r / x0m
        var pim = x0i / x0m
        var h = sqrt(pr * pr + pim * pim)
        er = pr / h
        ei = pim / h
        r0 = x0m * h
    var alr = -er * norm_x
    var ali = -ei * norm_x
    var inv_rs = 1.0 / (r0 + norm_s)
    vr[unsafe_offset=vo] = er
    vi[unsafe_offset=vo] = ei
    t = 1
    while t + _SVDW <= n:
        vr.unsafe_store(vo + t, (xr.unsafe_load[width=_SVDW](xo + t) / xmax) * inv_rs)
        vi.unsafe_store(vo + t, (xi.unsafe_load[width=_SVDW](xo + t) / xmax) * inv_rs)
        t += _SVDW
    while t < n:
        vr[unsafe_offset=vo + t] = (xr[unsafe_offset=xo + t] / xmax) * inv_rs
        vi[unsafe_offset=vo + t] = (xi[unsafe_offset=xo + t] / xmax) * inv_rs
        t += 1
    var beta = (r0 + norm_s) / norm_s
    return (beta, alr, ali)


def _bidiag_svd(
    mut wr: List[Float64],
    mut wi: List[Float64],
    p: Int,
    q: Int,
    mut ur: List[Float64],
    mut ui: List[Float64],
    mut vr: List[Float64],
    mut vi: List[Float64],
    mut s_out: List[Float64],
) raises -> Int:
    """Thin SVD W = U diag(s) V^H for scaled column-major p x q W (p >= q) via
    Golub-Kahan Householder bidiagonalization + implicit QR with Wilkinson shift.
    Writes column-major orthonormal U (p x q), V (q x q), and unsorted non-negative s_out (q)."""
    var wrp = wr.unsafe_ptr().as_unsafe_any_origin()
    var wip = wi.unsafe_ptr().as_unsafe_any_origin()
    # Store left Householder vectors (p x q) and right Householder vectors (q x q)
    var lvr = List[Float64](length=p * q, fill=0.0)
    var lvi = List[Float64](length=p * q, fill=0.0)
    var lbeta = List[Float64](length=q, fill=0.0)
    var rvr = List[Float64](length=q * q, fill=0.0)
    var rvi = List[Float64](length=q * q, fill=0.0)
    var rbeta = List[Float64](length=q, fill=0.0)
    var dr_c = List[Float64](length=q, fill=0.0)
    var di_c = List[Float64](length=q, fill=0.0)
    var er_c = List[Float64](length=q, fill=0.0)
    var ei_c = List[Float64](length=q, fill=0.0)
    var row_r = List[Float64](length=q, fill=0.0)
    var row_i = List[Float64](length=q, fill=0.0)
    var y_r = List[Float64](length=p, fill=0.0)
    var y_i = List[Float64](length=p, fill=0.0)
    var lvrp = lvr.unsafe_ptr().as_unsafe_any_origin()
    var lvip = lvi.unsafe_ptr().as_unsafe_any_origin()
    var rvrp = rvr.unsafe_ptr().as_unsafe_any_origin()
    var rvip = rvi.unsafe_ptr().as_unsafe_any_origin()
    var rowrp = row_r.unsafe_ptr().as_unsafe_any_origin()
    var rowip = row_i.unsafe_ptr().as_unsafe_any_origin()
    var yrp = y_r.unsafe_ptr().as_unsafe_any_origin()
    var yip = y_i.unsafe_ptr().as_unsafe_any_origin()

    # 1. Householder bidiagonalization: U_b^H W V_b = B (complex upper bidiagonal)
    for k in range(q):
        var len_l = p - k
        var lo = k * p + k
        var hl = _householder_vec(wrp, wip, lo, lvrp, lvip, lo, len_l)
        var beta = hl[0]
        lbeta[k] = beta
        dr_c[k] = hl[1]
        di_c[k] = hl[2]
        if beta != 0.0:
            for c in range(k + 1, q):
                _apply_householder_col(lvrp, lvip, lo, wrp, wip, c * p + k, len_l, beta)
        if k + 1 < q:
            var len_r = q - 1 - k
            if len_r == 1:
                er_c[k] = wrp[unsafe_offset=(k + 1) * p + k]
                ei_c[k] = wip[unsafe_offset=(k + 1) * p + k]
                rbeta[k] = 0.0
            else:
                # Extract conj(W[k, k+1..q-1]) for right Householder H_R
                for j in range(len_r):
                    var off = (k + 1 + j) * p + k
                    rowrp[unsafe_offset=j] = wrp[unsafe_offset=off]
                    rowip[unsafe_offset=j] = -wip[unsafe_offset=off]
                var ro = k * q + (k + 1)
                var hr = _householder_vec(rowrp, rowip, 0, rvrp, rvip, ro, len_r)
                var rb = hr[0]
                rbeta[k] = rb
                # row_k * H_R has first entry conj(hr[1] + i hr[2])
                er_c[k] = hr[1]
                ei_c[k] = -hr[2]
                if rb != 0.0 and k + 1 < p:
                    var m_rem = p - (k + 1)
                    var r0 = k + 1
                    for t in range(m_rem):
                        yrp[unsafe_offset=t] = 0.0
                        yip[unsafe_offset=t] = 0.0
                    # y = W[r0..p-1, k+1..q-1] * v  (column-major SIMD saxpy)
                    for j in range(len_r):
                        var vrj = rvrp[unsafe_offset=ro + j]
                        var vij = rvip[unsafe_offset=ro + j]
                        if vrj == 0.0 and vij == 0.0:
                            continue
                        var co = (k + 1 + j) * p + r0
                        var t = 0
                        while t + _SVDW <= m_rem:
                            var a = wrp.unsafe_load[width=_SVDW](co + t)
                            var b = wip.unsafe_load[width=_SVDW](co + t)
                            yrp.unsafe_store(t, yrp.unsafe_load[width=_SVDW](t) + (a * vrj - b * vij))
                            yip.unsafe_store(t, yip.unsafe_load[width=_SVDW](t) + (a * vij + b * vrj))
                            t += _SVDW
                        while t < m_rem:
                            var a = wrp[unsafe_offset=co + t]
                            var b = wip[unsafe_offset=co + t]
                            yrp[unsafe_offset=t] += a * vrj - b * vij
                            yip[unsafe_offset=t] += a * vij + b * vrj
                            t += 1
                    # W[r0..p-1, k+1..q-1] -= y * (rb * v^H)
                    for j in range(len_r):
                        var sr = rb * rvrp[unsafe_offset=ro + j]
                        var si = -rb * rvip[unsafe_offset=ro + j]
                        if sr == 0.0 and si == 0.0:
                            continue
                        var co = (k + 1 + j) * p + r0
                        var t = 0
                        while t + _SVDW <= m_rem:
                            var a = yrp.unsafe_load[width=_SVDW](t)
                            var b = yip.unsafe_load[width=_SVDW](t)
                            wrp.unsafe_store(co + t, wrp.unsafe_load[width=_SVDW](co + t) - (a * sr - b * si))
                            wip.unsafe_store(co + t, wip.unsafe_load[width=_SVDW](co + t) - (a * si + b * sr))
                            t += _SVDW
                        while t < m_rem:
                            var a = yrp[unsafe_offset=t]
                            var b = yip[unsafe_offset=t]
                            wrp[unsafe_offset=co + t] -= a * sr - b * si
                            wip[unsafe_offset=co + t] -= a * si + b * sr
                            t += 1

    # 2. Accumulate U_b (p x q) and V_b (q x q) backwards from identity
    var urp = ur.unsafe_ptr().as_unsafe_any_origin()
    var uip = ui.unsafe_ptr().as_unsafe_any_origin()
    var vrp = vr.unsafe_ptr().as_unsafe_any_origin()
    var vip = vi.unsafe_ptr().as_unsafe_any_origin()
    for k in range(q):
        urp[unsafe_offset=k * p + k] = 1.0
    var k = q - 1
    while k >= 0:
        var beta = lbeta[k]
        if beta != 0.0:
            var len_l = p - k
            var lo = k * p + k
            for c in range(k, q):
                _apply_householder_col(lvrp, lvip, lo, urp, uip, c * p + k, len_l, beta)
        k -= 1
    k = q - 3
    while k >= 0:
        var rb = rbeta[k]
        if rb != 0.0:
            var len_r = q - 1 - k
            var ro = k * q + (k + 1)
            for c in range(k + 1, q):
                _apply_householder_col(rvrp, rvip, ro, vrp, vip, c * q + (k + 1), len_r, rb)
        k -= 1

    # 3. Convert complex bidiagonal B to real non-negative (d, e) by absorbing unit phases into U, V
    var d = List[Float64](length=q, fill=0.0)
    var e = List[Float64](length=q, fill=0.0)
    var qr_p = 1.0
    var qi_p = 0.0
    for j in range(q):
        # z = d_c[j] * q_j
        var zr = dr_c[j] * qr_p - di_c[j] * qi_p
        var zi = dr_c[j] * qi_p + di_c[j] * qr_p
        var zm = max(abs(zr), abs(zi))
        var pr_p = 1.0
        var pi_p = 0.0
        if zm > 0.0:
            var ar = zr / zm
            var ai = zi / zm
            var h = sqrt(ar * ar + ai * ai)
            d[j] = zm * h
            pr_p = ar / h
            pi_p = ai / h
        else:
            d[j] = 0.0
        # Scale column j of U by p_j and column j of V by q_j
        if pr_p != 1.0 or pi_p != 0.0:
            var ou = j * p
            var t = 0
            while t + _SVDW <= p:
                var a = urp.unsafe_load[width=_SVDW](ou + t)
                var b = uip.unsafe_load[width=_SVDW](ou + t)
                urp.unsafe_store(ou + t, a * pr_p - b * pi_p)
                uip.unsafe_store(ou + t, a * pi_p + b * pr_p)
                t += _SVDW
            while t < p:
                var a = urp[unsafe_offset=ou + t]
                var b = uip[unsafe_offset=ou + t]
                urp[unsafe_offset=ou + t] = a * pr_p - b * pi_p
                uip[unsafe_offset=ou + t] = a * pi_p + b * pr_p
                t += 1
        if qr_p != 1.0 or qi_p != 0.0:
            var ov = j * q
            var t = 0
            while t + _SVDW <= q:
                var a = vrp.unsafe_load[width=_SVDW](ov + t)
                var b = vip.unsafe_load[width=_SVDW](ov + t)
                vrp.unsafe_store(ov + t, a * qr_p - b * qi_p)
                vip.unsafe_store(ov + t, a * qi_p + b * qr_p)
                t += _SVDW
            while t < q:
                var a = vrp[unsafe_offset=ov + t]
                var b = vip[unsafe_offset=ov + t]
                vrp[unsafe_offset=ov + t] = a * qr_p - b * qi_p
                vip[unsafe_offset=ov + t] = a * qi_p + b * qr_p
                t += 1
        if j + 1 < q:
            # w = conj(p_j) * e_c[j]
            var wr_ = pr_p * er_c[j] + pi_p * ei_c[j]
            var wi_ = pr_p * ei_c[j] - pi_p * er_c[j]
            var wm = max(abs(wr_), abs(wi_))
            if wm > 0.0:
                var ar = wr_ / wm
                var ai = wi_ / wm
                var h = sqrt(ar * ar + ai * ai)
                e[j] = wm * h
                qr_p = ar / h
                qi_p = -ai / h  # conj(w) / |w|
            else:
                e[j] = 0.0
                qr_p = 1.0
                qi_p = 0.0

    # 4. Real bidiagonal SVD via Golub-Kahan implicit QR with Wilkinson shift
    var bmax = 0.0
    for j in range(q):
        bmax = max(bmax, abs(d[j]))
        if j + 1 < q:
            bmax = max(bmax, abs(e[j]))
    var tol_e = SVD_EPS
    var tol_zero = SVD_EPS * bmax
    var hi = q - 1
    var iters = 0
    var max_iters = 60 * q
    while hi > 0:
        if iters >= max_iters:
            raise Error("QM-E431: the bidiagonal QR SVD of a " + String(p) + " x " + String(q) + " matrix did not converge. Hint: report the matrix.")
        # Deflate converged superdiagonals at the bottom
        while hi > 0 and abs(e[hi - 1]) <= tol_e * (abs(d[hi - 1]) + abs(d[hi])):
            e[hi - 1] = 0.0
            hi -= 1
        if hi == 0:
            break
        # Find start of the unreduced block [lo..hi]
        var lo = hi - 1
        while lo > 0 and abs(e[lo - 1]) > tol_e * (abs(d[lo - 1]) + abs(d[lo])):
            lo -= 1
        if lo > 0:
            e[lo - 1] = 0.0
        # Check for negligible diagonal inside [lo..hi - 1] -> chase e[z] right
        var z_idx = -1
        for z in range(lo, hi):
            if abs(d[z]) <= tol_zero:
                d[z] = 0.0
                z_idx = z
                break
        if z_idx >= 0:
            var f = e[z_idx]
            e[z_idx] = 0.0
            for j in range(z_idx + 1, hi + 1):
                var gv = _givens_real(d[j], f)
                var c = gv[0]
                var s = gv[1]
                d[j] = gv[2]
                # Left rotation on rows (z_idx, j): U[:, z_idx], U[:, j]
                # [c  s; -s c] applied to [d[j]; f] -> zeroed f at row z_idx
                # U_new[:, j] = c * U[:, j] + s * U[:, z_idx], U_new[:, z_idx] = -s * U[:, j] + c * U[:, z_idx]
                _rot_cols_real(urp, uip, j * p, z_idx * p, p, c, s)
                if j < hi:
                    f = -s * e[j]
                    e[j] = c * e[j]
            continue
        # Wilkinson shift on trailing 2x2 of B^T B (scaled by bmax to avoid overflow/underflow)
        var inv_b = 1.0 / bmax if bmax > 0.0 else 1.0
        var dm = d[hi - 1] * inv_b
        var dn = d[hi] * inv_b
        var em = e[hi - 1] * inv_b
        var em1 = e[hi - 2] * inv_b if hi - 1 > lo else 0.0
        var t11 = dm * dm + em1 * em1
        var t22 = dn * dn + em * em
        var t12 = dm * em
        var delta = 0.5 * (t11 - t22)
        var denom: Float64
        var h_d = sqrt(delta * delta + t12 * t12)
        if delta >= 0.0:
            denom = delta + h_d
        else:
            denom = delta - h_d
        var mu = t22 - (t12 * t12 / denom if denom != 0.0 else 0.0)
        var d0 = d[lo] * inv_b
        var e0 = e[lo] * inv_b
        var f = d0 * d0 - mu
        var g = d0 * e0
        # Bulge chase across [lo..hi - 1]
        for j in range(lo, hi):
            var grv = _givens_real(f, g)
            var cr = grv[0]
            var sr = grv[1]
            if j > lo:
                e[j - 1] = grv[2]
            var f_next = cr * d[j] + sr * e[j]
            var e_tmp = -sr * d[j] + cr * e[j]
            var bulge = sr * d[j + 1]
            var d_next = cr * d[j + 1]
            _rot_cols_real(vrp, vip, j * q, (j + 1) * q, q, cr, sr)
            var glv = _givens_real(f_next, bulge)
            var cl = glv[0]
            var sl = glv[1]
            d[j] = glv[2]
            f = cl * e_tmp + sl * d_next
            d[j + 1] = -sl * e_tmp + cl * d_next
            if j + 1 < hi:
                g = sl * e[j + 1]
                e[j + 1] = cl * e[j + 1]
            _rot_cols_real(urp, uip, j * p, (j + 1) * p, p, cl, sl)
        e[hi - 1] = f
        iters += 1

    # Make all singular values non-negative
    for j in range(q):
        if d[j] < 0.0:
            d[j] = -d[j]
            var ou = j * p
            for t in range(p):
                urp[unsafe_offset=ou + t] = -urp[unsafe_offset=ou + t]
                uip[unsafe_offset=ou + t] = -uip[unsafe_offset=ou + t]
        s_out[j] = d[j]
    _ = len(lvr); _ = len(lvi); _ = len(rvr); _ = len(rvi); _ = len(row_r); _ = len(row_i); _ = len(y_r); _ = len(y_i)
    return iters


def svd(a: CMatrix) raises -> SVDResult:
    """Thin SVD of `a` by one-sided Jacobi (see the module docstring)."""
    var m = a.rows
    var n = a.cols
    check_svd_size(m, n)
    var wide = m < n
    var p = n if wide else m  # rows of the working matrix (p >= q)
    var q = m if wide else n
    var k = q
    var scale = 0.0
    for i in range(m * n):
        var x = abs(a.re[i])
        var y = abs(a.im[i])
        if not (x <= 1.7976931348623157e308 and y <= 1.7976931348623157e308):
            raise Error("QM-E430: svd got a non-finite entry (NaN or infinity) at row " + String(i // max(n, 1)) + ", column " + String(i % max(n, 1)) + ". Hint: the matrix entries must be finite.")
        scale = max(scale, max(x, y))
    # Working matrix W (p x q, column-major): A, or A^H when wide.
    var wr = List[Float64](length=p * q, fill=0.0)
    var wi = List[Float64](length=p * q, fill=0.0)
    var div = scale if scale > 0.0 else 1.0  # divide: 1 / scale overflows for a subnormal scale
    for r in range(m):
        for c in range(n):
            var x = a.re[r * n + c] / div
            var y = a.im[r * n + c] / div
            if wide:  # W = A^H: W[c, r] = conj(A[r, c]); column r of W
                wr[r * p + c] = x
                wi[r * p + c] = -y
            else:  # W = A: column c
                wr[c * p + r] = x
                wi[c * p + r] = y
    var vr = List[Float64](length=q * q, fill=0.0)
    var vi = List[Float64](length=q * q, fill=0.0)
    for i in range(q):
        vr[i * q + i] = 1.0
    var sweeps = 0
    if q >= _BIDIAG_MIN_Q and scale > 0.0:
        var ur = List[Float64](length=p * k, fill=0.0)
        var ui = List[Float64](length=p * k, fill=0.0)
        var s_raw = List[Float64](length=q, fill=0.0)
        sweeps = _bidiag_svd(wr, wi, p, q, ur, ui, vr, vi, s_raw)
        var order = List[Int](capacity=q)
        for j in range(q):
            order.append(j)
        for i in range(1, q):  # insertion sort, descending, stable
            var x = order[i]
            var j = i - 1
            while j >= 0 and s_raw[order[j]] < s_raw[x]:
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = x
        var s = List[Float64](length=k, fill=0.0)
        var u = CMatrix(m, k)
        var v = CMatrix(n, k)
        for t in range(k):
            var j = order[t]
            s[t] = s_raw[j] * scale
            if wide:
                for i in range(q):
                    u.set(i, t, vr[j * q + i], vi[j * q + i])
                for i in range(p):
                    v.set(i, t, ur[j * p + i], ui[j * p + i])
            else:
                for i in range(p):
                    u.set(i, t, ur[j * p + i], ui[j * p + i])
                for i in range(q):
                    v.set(i, t, vr[j * q + i], vi[j * q + i])
        return SVDResult(u^, s^, v^, sweeps)
    if q > 0 and scale > 0.0:
        sweeps = _jacobi_sweeps(wr, wi, p, q, vr, vi)
    # Column norms and order.
    var norms = List[Float64](length=q, fill=0.0)
    for j in range(q):
        var s2 = 0.0
        for i in range(p):
            s2 += wr[j * p + i] * wr[j * p + i] + wi[j * p + i] * wi[j * p + i]
        norms[j] = sqrt(s2)
    var order = List[Int](capacity=q)
    for j in range(q):
        order.append(j)
    for i in range(1, q):  # insertion sort, descending, stable
        var x = order[i]
        var j = i - 1
        while j >= 0 and norms[order[j]] < norms[x]:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = x
    # Left vectors of W (p x k, column-major) and right vectors (q x k).
    var ur = List[Float64](length=p * k, fill=0.0)
    var ui = List[Float64](length=p * k, fill=0.0)
    var s = List[Float64](length=k, fill=0.0)
    var zero_cols = List[Int]()
    for t in range(k):
        var j = order[t]
        var nj = norms[j]
        s[t] = nj * scale
        if nj * nj >= SVD_TINY:
            var r = 1.0 / nj
            for i in range(p):
                ur[t * p + i] = wr[j * p + i] * r
                ui[t * p + i] = wi[j * p + i] * r
        else:
            zero_cols.append(t)
    _complete_columns(ur, ui, p, k, zero_cols)
    # Assemble U (m x k) and V (n x k), row-major.
    var u = CMatrix(m, k)
    var v = CMatrix(n, k)
    for t in range(k):
        var j = order[t]
        if wide:  # A = Vw diag(s) Uw^H: U = Vw (q x k = m x k), V = Uw (p x k = n x k)
            for i in range(q):
                u.set(i, t, vr[j * q + i], vi[j * q + i])
            for i in range(p):
                v.set(i, t, ur[t * p + i], ui[t * p + i])
        else:
            for i in range(p):
                u.set(i, t, ur[t * p + i], ui[t * p + i])
            for i in range(q):
                v.set(i, t, vr[j * q + i], vi[j * q + i])
    return SVDResult(u^, s^, v^, sweeps)


def _complete_columns(mut ur: List[Float64], mut ui: List[Float64], p: Int, k: Int, zero_cols: List[Int]):
    """Fill the columns `zero_cols` of U (p x k, column-major; they hold zeros) with
    orthonormal vectors orthogonal to the other columns. For each one, take the unit
    vector e_r with the largest residual 1 - sum_c |U[r, c]|^2 over the columns already
    filled (kept up to date in O(p) per column: at least (p - filled) / p > 0), project
    out every filled column twice and normalize. O(p k) per column, O(p k^2) in all."""
    if len(zero_cols) == 0:
        return
    var res = List[Float64](length=p, fill=1.0)
    for c in range(k):
        var o = c * p
        for i in range(p):
            res[i] -= ur[o + i] * ur[o + i] + ui[o + i] * ui[o + i]
    var xr = List[Float64](length=p, fill=0.0)
    var xi = List[Float64](length=p, fill=0.0)
    for t in zero_cols:
        var best = 0
        for i in range(1, p):
            if res[i] > res[best]:
                best = i
        for i in range(p):
            xr[i] = 0.0
            xi[i] = 0.0
        xr[best] = 1.0
        for _pass in range(2):
            for c in range(k):  # unfilled columns are zero: projecting on them is a no-op
                if c == t:
                    continue
                var o = c * p
                var dr = 0.0
                var di = 0.0
                for i in range(p):  # u_c^H x
                    dr += ur[o + i] * xr[i] + ui[o + i] * xi[i]
                    di += ur[o + i] * xi[i] - ui[o + i] * xr[i]
                if dr == 0.0 and di == 0.0:
                    continue
                for i in range(p):  # x -= u_c (u_c^H x)
                    xr[i] -= ur[o + i] * dr - ui[o + i] * di
                    xi[i] -= ur[o + i] * di + ui[o + i] * dr
        var nn = 0.0
        for i in range(p):
            nn += xr[i] * xr[i] + xi[i] * xi[i]
        var inv = 1.0 / sqrt(nn)
        var o = t * p
        for i in range(p):
            ur[o + i] = xr[i] * inv
            ui[o + i] = xi[i] * inv
            res[i] -= ur[o + i] * ur[o + i] + ui[o + i] * ui[o + i]


@always_inline
def _apply_householder_col(
    ur: MutPointer[Float64, MutAnyOrigin],
    ui: MutPointer[Float64, MutAnyOrigin],
    uo: Int,
    cr: MutPointer[Float64, MutAnyOrigin],
    ci: MutPointer[Float64, MutAnyOrigin],
    co: Int,
    n: Int,
    beta: Float64,
):
    """Apply H = I - beta u u^H to column c[co : co+n] using vector u[uo : uo+n]."""
    var vdr = SIMD[DType.float64, _SVDW](0.0)
    var vdi = SIMD[DType.float64, _SVDW](0.0)
    var k = 0
    while k + _SVDW <= n:
        var xr = ur.unsafe_load[width=_SVDW](uo + k)
        var xi = ui.unsafe_load[width=_SVDW](uo + k)
        var yr = cr.unsafe_load[width=_SVDW](co + k)
        var yi = ci.unsafe_load[width=_SVDW](co + k)
        vdr += xr * yr + xi * yi
        vdi += xr * yi - xi * yr
        k += _SVDW
    var dr = vdr.reduce_add()
    var di = vdi.reduce_add()
    while k < n:
        var xr = ur[unsafe_offset=uo + k]
        var xi = ui[unsafe_offset=uo + k]
        var yr = cr[unsafe_offset=co + k]
        var yi = ci[unsafe_offset=co + k]
        dr += xr * yr + xi * yi
        di += xr * yi - xi * yr
        k += 1
    var sr = beta * dr
    var si = beta * di
    if sr == 0.0 and si == 0.0:
        return
    k = 0
    while k + _SVDW <= n:
        var xr = ur.unsafe_load[width=_SVDW](uo + k)
        var xi = ui.unsafe_load[width=_SVDW](uo + k)
        cr.unsafe_store(co + k, cr.unsafe_load[width=_SVDW](co + k) - (sr * xr - si * xi))
        ci.unsafe_store(co + k, ci.unsafe_load[width=_SVDW](co + k) - (sr * xi + si * xr))
        k += _SVDW
    while k < n:
        var xr = ur[unsafe_offset=uo + k]
        var xi = ui[unsafe_offset=uo + k]
        cr[unsafe_offset=co + k] -= sr * xr - si * xi
        ci[unsafe_offset=co + k] -= sr * xi + si * xr
        k += 1


def thin_qr(a: CMatrix) raises -> Tuple[CMatrix, CMatrix]:
    """Thin complex Householder QR decomposition A = Q R.

    For m x n matrix A with k = min(m, n), returns (Q, R) where Q is m x k
    with orthonormal columns (Q^H Q = I_k) and R is k x n upper trapezoidal.
    """
    var m = a.rows
    var n = a.cols
    var k = min(m, n)
    # Column-major working copy of A (m x n) with finiteness check
    var rr = List[Float64](length=m * n, fill=0.0)
    var ri = List[Float64](length=m * n, fill=0.0)
    for r in range(m):
        for c in range(n):
            var x = a.re[r * n + c]
            var y = a.im[r * n + c]
            if not (abs(x) <= 1.7976931348623157e308 and abs(y) <= 1.7976931348623157e308):
                raise Error("QM-E430: thin_qr got a non-finite entry (NaN or infinity) at row " + String(r) + ", column " + String(c) + ". Hint: the matrix entries must be finite.")
            rr[c * m + r] = x
            ri[c * m + r] = y
    var vr = List[Float64](length=m * k, fill=0.0)
    var vi = List[Float64](length=m * k, fill=0.0)
    var betas = List[Float64](length=k, fill=0.0)
    var rrp = rr.unsafe_ptr().as_unsafe_any_origin()
    var rip = ri.unsafe_ptr().as_unsafe_any_origin()
    var vrp = vr.unsafe_ptr().as_unsafe_any_origin()
    var vip = vi.unsafe_ptr().as_unsafe_any_origin()
    for j in range(k):
        var len_x = m - j
        var o = j * m + j
        var xmax = 0.0
        for t in range(len_x):
            xmax = max(xmax, max(abs(rrp[unsafe_offset=o + t]), abs(rip[unsafe_offset=o + t])))
        if xmax == 0.0:
            betas[j] = 0.0
            continue
        var n2 = 0.0
        for t in range(len_x):
            var xr = rrp[unsafe_offset=o + t] / xmax
            var xi = rip[unsafe_offset=o + t] / xmax
            n2 += xr * xr + xi * xi
        var norm_s = sqrt(n2)
        var norm_x = norm_s * xmax
        var x0r = rrp[unsafe_offset=o] / xmax
        var x0i = rip[unsafe_offset=o] / xmax
        # Phase and modulus of the pivot, scaled by its larger part: the square of a pivot below
        # about 1e-154 is subnormal or zero, and a phase computed from it has no unit modulus, so
        # H would not be unitary (met by the MPS simulator on rank-deficient bonds).
        var x0m = max(abs(x0r), abs(x0i))
        var r0 = 0.0
        var er = 1.0
        var ei = 0.0
        if x0m > 0.0:
            var pr = x0r / x0m
            var pim = x0i / x0m
            var h = sqrt(pr * pr + pim * pim)  # in [1, sqrt(2)]
            er = pr / h
            ei = pim / h
            r0 = x0m * h
        var alr = -er * norm_x
        var ali = -ei * norm_x
        var vo = j * m + j
        var inv_rs = 1.0 / (r0 + norm_s)
        vrp[unsafe_offset=vo] = er
        vip[unsafe_offset=vo] = ei
        for t in range(1, len_x):
            vrp[unsafe_offset=vo + t] = (rrp[unsafe_offset=o + t] / xmax) * inv_rs
            vip[unsafe_offset=vo + t] = (rip[unsafe_offset=o + t] / xmax) * inv_rs
        var beta = (r0 + norm_s) / norm_s  # always in [1, 2]
        betas[j] = beta
        rrp[unsafe_offset=o] = alr
        rip[unsafe_offset=o] = ali
        for t in range(1, len_x):
            rrp[unsafe_offset=o + t] = 0.0
            rip[unsafe_offset=o + t] = 0.0
        for c in range(j + 1, n):
            _apply_householder_col(vrp, vip, vo, rrp, rip, c * m + j, len_x, beta)
    # Accumulate Q (m x k, column-major) from I_{m x k} backwards
    var qr = List[Float64](length=m * k, fill=0.0)
    var qi = List[Float64](length=m * k, fill=0.0)
    for j in range(k):
        qr[j * m + j] = 1.0
    var qrp = qr.unsafe_ptr().as_unsafe_any_origin()
    var qip = qi.unsafe_ptr().as_unsafe_any_origin()
    var j = k - 1
    while j >= 0:
        var beta = betas[j]
        if beta != 0.0:
            var len_x = m - j
            var vo = j * m + j
            for c in range(j, k):
                _apply_householder_col(vrp, vip, vo, qrp, qip, c * m + j, len_x, beta)
        j -= 1
    _ = len(rr); _ = len(ri); _ = len(vr); _ = len(vi); _ = len(qr); _ = len(qi)
    var qmat = CMatrix(m, k)
    var rmat = CMatrix(k, n)
    for c in range(k):
        for r in range(m):
            qmat.set(r, c, qr[c * m + r], qi[c * m + r])
    for c in range(n):
        var lim = min(k, c + 1)
        for r in range(lim):
            rmat.set(r, c, rr[c * m + r], ri[c * m + r])
    return (qmat^, rmat^)
