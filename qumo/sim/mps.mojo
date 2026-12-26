"""Matrix product state (MPS) simulator for noiseless circuits.

Scope: pure states of up to MPS_MAX_QUBITS qubits, 1-qubit and 2-qubit unitary gates on any
pair of qubits, and the 3-qubit gates (CCX, CCZ, CSWAP) through their exact decomposition into
1- and 2-qubit gates (`qumo.ir.gateset.expand_rule`, global phase kept). Results: amplitudes,
Pauli expectation values and seeded samples of all qubits in the computational basis.
Not supported (QM-E432): measurements followed by more gates on the measured qubit, resets,
noise channels and classically conditioned gates. Terminal measurements, barriers, ticks,
detectors and observables are ignored, as in `evolve`.

Representation. Site k holds qubit k (QUMO's order: qubit k is bit k of a basis index) as a
tensor A_k[l, s, r] of shape (D_{k-1}, 2, D_k), D_{-1} = D_{n-1} = 1, stored row-major
((l * 2 + s) * D_k + r) with split real and imaginary parts. The amplitude of the basis state
with qubit values b_0 ... b_{n-1} is the 1 x 1 product A_0[:, b_0, :] A_1[:, b_1, :] ...
The state is kept in mixed canonical form: sites left of the orthogonality centre are left
isometries, sites right of it right isometries.

Gates. A 1-qubit gate is contracted into its site. A 2-qubit gate on neighbours k, k + 1
moves the centre to k (thin Householder QR, `qumo.core.svd.thin_qr`), contracts the two sites, applies the
4 x 4 matrix, and splits the (2 D_{k-1}) x (2 D_{k+1}) result by SVD. A gate on qubits further
apart is applied by swapping the farther qubit next to the nearer one with adjacent SWAP
gates, applying the gate and swapping back: the qubit order of the MPS never changes.

Truncation. At each split the singular values s_0 >= s_1 >= ... are kept while
i < max_bond, s_i > 0 and s_i > cutoff * s_0 (at least one is always kept). Singular values
returned as 0.0 are dropped silently (for splits with min(2 D_{k-1}, 2 D_{k+1}) >= 25, the
bidiagonal SVD in `qumo.core.svd` zeroes singular values at or below ~eps * ||B||, i.e.
backward-error level ~1e-16). The state is NOT renormalized after a truncation, and two numbers
are accumulated:

* `discarded_weight` = sum over truncations of w_i, the sum of the squared singular values
  dropped at that truncation. Because the environment of the split is orthonormal, each
  truncation is an orthogonal projection of the current state removing exactly w_i of its
  squared norm, so ||phi||^2 = 1 - discarded_weight (up to rounding), phi the final MPS.
* `error_bound` = sum over truncations of sqrt(w_i). With psi the exact final state
  (U_N ... U_1 |0...0>) and phi the final MPS, ||psi - phi||_2 <= error_bound: the error
  after a step is the earlier error, mapped by a unitary or a projection (neither increases
  norms), plus the new discarded component of norm sqrt(w_i) (triangle inequality).

Consequences, with delta = error_bound: an amplitude <x|phi> from `amplitude` differs from
<x|psi> by at most delta; for the normalized state phi^ = phi / ||phi|| (what `expectation`
and `sample` use), ||psi - phi^|| <= 2 delta, a Pauli expectation value differs from the exact
one by at most 4 delta per unit of |coefficient|, and the distribution of `sample` is within
total variation distance 2 delta of the exact one. The bounds do not include floating-point
rounding (about 1e-15 per gate on small states). With cutoff = 0 and a max_bond no smaller than
2^floor(n / 2), nothing is truncated and discarded_weight and error_bound are exactly 0.

Gate angles (after binding `params`) and the global phase must be finite (QM-E482).

Bounds (QM-E433): `sample` takes 1 to MPS_MAX_SHOTS shots and at most MPS_MAX_SAMPLE_BITS
(2^27) sampled bits per call (shots * num_qubits: every distinct outcome keeps an n-character
key); 1 <= num_qubits <= MPS_MAX_QUBITS, 1 <= max_bond <= MPS_MAX_BOND (512, so
that every SVD stays within the cap of `qumo.core.svd`), 0 <= cutoff < 1, and the largest
memory the tensors can reach, sum over sites of 32 D_{k-1} D_k bytes with
D_k = min(2^(k+1), 2^(n-k-1), max_bond), at most MPS_MAX_BYTES (4 GiB). A 2-qubit gate costs
one SVD of a (2 D) x (2 D) matrix, O(D^3) (on one core of an Apple M5: about 0.2 s at
D = 128, 1.6 s at D = 256), plus up to
2 |q0 - q1| - 2 more for the swaps of a non-adjacent gate.
"""

from std.math import sqrt, cos, sin, isnan, isinf
from std.collections import Dict
from max.algorithm import parallelize
from qumo.core.rng import Rng
from qumo.core.svd import CMatrix, svd, thin_qr
from qumo.ir.circuit import Circuit, Instruction, check_finite_values
from qumo.ir.gates import (
    Op, op_arity, op_num_params, op_is_unitary, op_is_noise, op_is_annotation, op_name, M2, M4,
    matrix_1q, matrix_2q,
)
from qumo.ir.gateset import GateSet, expand_rule
from qumo.ir.pauli import PauliSum

comptime MPS_MAX_QUBITS = 4096
comptime MPS_MAX_BOND = 512
comptime MPS_MAX_BYTES = 1 << 32
comptime MPS_MAX_SHOTS = 10_000_000
comptime MPS_MAX_SAMPLE_BITS = 1 << 27  # shots * num_qubits: bounds the memory of the count keys


struct MPSSite(Copyable):
    """Tensor A[l, s, r] of one qubit, shape (dl, 2, dr), row-major, split re/im."""

    var dl: Int
    var dr: Int
    var re: List[Float64]
    var im: List[Float64]

    def __init__(out self, dl: Int, dr: Int):
        self.dl = dl
        self.dr = dr
        self.re = List[Float64](length=dl * 2 * dr, fill=0.0)
        self.im = List[Float64](length=dl * 2 * dr, fill=0.0)

    @always_inline
    def at(self, l: Int, s: Int, r: Int) -> Int:
        return (l * 2 + s) * self.dr + r


def _bond_cap(n: Int, k: Int, max_bond: Int) -> Int:
    """Largest dimension bond k (between sites k and k + 1) can reach."""
    var e = min(k + 1, n - k - 1)
    if e >= 20:
        return max_bond
    return min(1 << e, max_bond)


def mps_memory_bound(num_qubits: Int, max_bond: Int) -> Int:
    """Bytes the tensors can reach at most: sum over sites of 32 D_left D_right."""
    var total = 0
    var left = 1
    for k in range(num_qubits):
        var right = 1 if k == num_qubits - 1 else _bond_cap(num_qubits, k, max_bond)
        total += 32 * left * right
        if total > MPS_MAX_BYTES:
            return total
        left = right
    return total


struct MPS(Copyable):
    """Matrix product state of `num_qubits` qubits, initially |0...0> (see the module doc)."""

    var num_qubits: Int
    var max_bond: Int
    var cutoff: Float64
    var sites: List[MPSSite]
    var center: Int
    var discarded_weight: Float64  # sum of the squared singular values dropped
    var error_bound: Float64  # sum of sqrt(weight dropped per truncation) >= ||psi - phi||
    var truncations: Int  # splits that dropped a non-zero singular value
    var max_bond_seen: Int

    def __init__(out self, num_qubits: Int, max_bond: Int = 64, cutoff: Float64 = 1e-14) raises:
        if num_qubits < 1 or num_qubits > MPS_MAX_QUBITS:
            raise Error("QM-E433: an MPS needs 1 to " + String(MPS_MAX_QUBITS) + " qubits, got " + String(num_qubits) + ". Hint: split the register or reduce the circuit.")
        if max_bond < 1 or max_bond > MPS_MAX_BOND:
            raise Error("QM-E433: max_bond must be in [1, " + String(MPS_MAX_BOND) + "], got " + String(max_bond) + ". Hint: the SVD of a split is (2 max_bond) x (2 max_bond); larger bonds are not supported.")
        if not (cutoff >= 0.0 and cutoff < 1.0):
            raise Error("QM-E433: cutoff must be in [0, 1), got " + String(cutoff) + ". Hint: cutoff is relative to the largest singular value of a split; 0 keeps every non-zero one.")
        var mem = mps_memory_bound(num_qubits, max_bond)
        if mem > MPS_MAX_BYTES:
            raise Error("QM-E433: an MPS of " + String(num_qubits) + " qubits with max_bond " + String(max_bond) + " can need more than " + String(MPS_MAX_BYTES) + " bytes. Hint: lower max_bond or the number of qubits.")
        self.num_qubits = num_qubits
        self.max_bond = max_bond
        self.cutoff = cutoff
        self.sites = List[MPSSite](capacity=num_qubits)
        self.center = 0
        self.discarded_weight = 0.0
        self.error_bound = 0.0
        self.truncations = 0
        self.max_bond_seen = 1
        for _ in range(num_qubits):
            var s = MPSSite(1, 1)
            s.re[0] = 1.0
            self.sites.append(s^)

    # ------------------------------------------------------------------ checks
    def _check_qubit(self, q: Int) raises:
        if q < 0 or q >= self.num_qubits:
            raise Error("QM-E434: qubit " + String(q) + " is outside this " + String(self.num_qubits) + "-qubit MPS. Hint: qubits are 0 .. num_qubits - 1.")

    def bond_dims(self) -> List[Int]:
        """D_0 .. D_{n-2}: the dimension of each bond."""
        var out = List[Int]()
        for k in range(self.num_qubits - 1):
            out.append(self.sites[k].dr)
        return out^

    # ------------------------------------------------------------------ gauge
    def _shift_right(mut self) raises:
        """Move the centre from k to k + 1 via thin QR: A_k = Q, A_{k+1} = R A_{k+1}."""
        var k = self.center
        var dl = self.sites[k].dl
        var dr = self.sites[k].dr
        var m = CMatrix(dl * 2, dr)
        for i in range(dl * 2 * dr):
            m.re[i] = self.sites[k].re[i]
            m.im[i] = self.sites[k].im[i]
        var qr = thin_qr(m)
        ref qmat = qr[0]
        ref rmat = qr[1]
        var keep = qmat.cols
        var a = MPSSite(dl, keep)
        for i in range(dl * 2 * keep):
            a.re[i] = qmat.re[i]
            a.im[i] = qmat.im[i]
        ref nxt = self.sites[k + 1]
        var b = MPSSite(keep, nxt.dr)
        var stride = 2 * nxt.dr
        var brp = b.re.unsafe_ptr().as_unsafe_any_origin()
        var bip = b.im.unsafe_ptr().as_unsafe_any_origin()
        var nrp = nxt.re.unsafe_ptr().as_unsafe_any_origin()
        var nip = nxt.im.unsafe_ptr().as_unsafe_any_origin()
        for x in range(keep):
            var bo = x * stride
            for y in range(x, dr):  # R is upper trapezoidal
                var vr = rmat.re[x * dr + y]
                var vi = rmat.im[x * dr + y]
                if vr == 0.0 and vi == 0.0:
                    continue
                var no = y * stride
                var j = 0
                while j + 4 <= stride:
                    var nr = nrp.unsafe_load[width=4](no + j)
                    var ni = nip.unsafe_load[width=4](no + j)
                    brp.unsafe_store(bo + j, brp.unsafe_load[width=4](bo + j) + (vr * nr - vi * ni))
                    bip.unsafe_store(bo + j, bip.unsafe_load[width=4](bo + j) + (vr * ni + vi * nr))
                    j += 4
                while j < stride:
                    var nr = nrp[unsafe_offset=no + j]
                    var ni = nip[unsafe_offset=no + j]
                    brp[unsafe_offset=bo + j] += vr * nr - vi * ni
                    bip[unsafe_offset=bo + j] += vr * ni + vi * nr
                    j += 1
        _ = len(b.re); _ = len(b.im); _ = len(nxt.re); _ = len(nxt.im)
        self.sites[k] = a^
        self.sites[k + 1] = b^
        self.center = k + 1

    def _shift_left(mut self) raises:
        """Move the centre from k to k - 1 via thin QR on A_k^H: A_k = Q^H, A_{k-1} = A_{k-1} R^H."""
        var k = self.center
        var dl = self.sites[k].dl
        var dr = self.sites[k].dr
        var cols = 2 * dr
        var mh = CMatrix(cols, dl)
        for r in range(dl):
            for c in range(cols):
                mh.re[c * dl + r] = self.sites[k].re[r * cols + c]
                mh.im[c * dl + r] = -self.sites[k].im[r * cols + c]
        var qr = thin_qr(mh)
        ref qmat = qr[0]
        ref rmat = qr[1]
        var keep = qmat.cols
        var a = MPSSite(keep, dr)
        for x in range(keep):
            for j in range(cols):
                a.re[x * cols + j] = qmat.re[j * keep + x]
                a.im[x * cols + j] = -qmat.im[j * keep + x]
        ref prv = self.sites[k - 1]
        var b = MPSSite(prv.dl, keep)
        var brp = b.re.unsafe_ptr().as_unsafe_any_origin()
        var bip = b.im.unsafe_ptr().as_unsafe_any_origin()
        var prp = prv.re.unsafe_ptr().as_unsafe_any_origin()
        var pip = prv.im.unsafe_ptr().as_unsafe_any_origin()
        var rrp = rmat.re.unsafe_ptr().as_unsafe_any_origin()
        var rip = rmat.im.unsafe_ptr().as_unsafe_any_origin()
        for row in range(prv.dl * 2):
            var po = row * dl
            var bo = row * keep
            for x in range(keep):
                # R^H[y, x] = conj(R[x, y]) = 0 for y < x
                var ro = x * dl
                var y = x
                var sr4 = SIMD[DType.float64, 4](0.0)
                var si4 = SIMD[DType.float64, 4](0.0)
                while y + 4 <= dl:
                    var pr = prp.unsafe_load[width=4](po + y)
                    var pim = pip.unsafe_load[width=4](po + y)
                    var ur = rrp.unsafe_load[width=4](ro + y)
                    var ui = -rip.unsafe_load[width=4](ro + y)
                    sr4 += pr * ur - pim * ui
                    si4 += pr * ui + pim * ur
                    y += 4
                var sr = sr4.reduce_add()
                var si = si4.reduce_add()
                while y < dl:
                    var pr = prp[unsafe_offset=po + y]
                    var pim = pip[unsafe_offset=po + y]
                    var ur = rrp[unsafe_offset=ro + y]
                    var ui = -rip[unsafe_offset=ro + y]
                    sr += pr * ur - pim * ui
                    si += pr * ui + pim * ur
                    y += 1
                brp[unsafe_offset=bo + x] = sr
                bip[unsafe_offset=bo + x] = si
        _ = len(b.re); _ = len(b.im); _ = len(prv.re); _ = len(prv.im); _ = len(rmat.re); _ = len(rmat.im)
        self.sites[k] = a^
        self.sites[k - 1] = b^
        self.center = k - 1

    def move_center(mut self, k: Int) raises:
        """Bring the orthogonality centre to site k (exact; changes the gauge, not the state)."""
        self._check_qubit(k)
        while self.center < k:
            self._shift_right()
        while self.center > k:
            self._shift_left()

    # ------------------------------------------------------------------ gates
    def apply_1q(mut self, m: M2, q: Int) raises:
        self._check_qubit(q)
        ref st = self.sites[q]
        for l in range(st.dl):
            for r in range(st.dr):
                var i0 = st.at(l, 0, r)
                var i1 = st.at(l, 1, r)
                var ar = st.re[i0]
                var ai = st.im[i0]
                var br = st.re[i1]
                var bi = st.im[i1]
                st.re[i0] = m.re[0] * ar - m.im[0] * ai + m.re[1] * br - m.im[1] * bi
                st.im[i0] = m.re[0] * ai + m.im[0] * ar + m.re[1] * bi + m.im[1] * br
                st.re[i1] = m.re[2] * ar - m.im[2] * ai + m.re[3] * br - m.im[3] * bi
                st.im[i1] = m.re[2] * ai + m.im[2] * ar + m.re[3] * bi + m.im[3] * br

    def apply_2q(mut self, m: M4, q0: Int, q1: Int) raises:
        """Apply a 4 x 4 unitary (index b(q0) + 2 b(q1), as `qumo.ir.gates.M4`) to q0, q1."""
        self._check_qubit(q0)
        self._check_qubit(q1)
        if q0 == q1:
            raise Error("QM-E434: a 2-qubit gate got qubit " + String(q0) + " twice. Hint: pass two distinct qubits.")
        var lo = min(q0, q1)
        var hi = max(q0, q1)
        if hi == lo + 1:
            self._apply_adjacent(m, lo, q0 == lo)
            return
        var swap = matrix_2q(Op.SWAP)
        var j = hi
        while j > lo + 1:  # bring qubit hi to site lo + 1
            self._apply_adjacent(swap, j - 1, True)
            j -= 1
        self._apply_adjacent(m, lo, q0 == lo)
        j = lo + 2
        while j <= hi:  # and back: every other qubit returns to its site
            self._apply_adjacent(swap, j - 1, True)
            j += 1

    def _apply_adjacent(mut self, m: M4, k: Int, q0_left: Bool) raises:
        """Gate on sites k, k + 1; q0 (bit 0 of the 4 x 4 index) is site k iff q0_left."""
        self.move_center(k)
        var dl = self.sites[k].dl
        var dm = self.sites[k].dr
        var dr = self.sites[k + 1].dr
        # theta[l, s1, s2, r] = sum_m A_k[l, s1, m] A_{k+1}[m, s2, r]
        var tr = List[Float64](length=dl * 4 * dr, fill=0.0)
        var ti = List[Float64](length=dl * 4 * dr, fill=0.0)
        ref a = self.sites[k]
        ref b = self.sites[k + 1]
        var stride = 2 * dr
        var trp = tr.unsafe_ptr().as_unsafe_any_origin()
        var tip = ti.unsafe_ptr().as_unsafe_any_origin()
        var brp = b.re.unsafe_ptr().as_unsafe_any_origin()
        var bip = b.im.unsafe_ptr().as_unsafe_any_origin()
        for l in range(dl):
            for s1 in range(2):
                var to = (l * 2 + s1) * stride
                for x in range(dm):
                    var ar = a.re[(l * 2 + s1) * dm + x]
                    var ai = a.im[(l * 2 + s1) * dm + x]
                    if ar == 0.0 and ai == 0.0:
                        continue
                    var bo = x * stride
                    var j = 0
                    while j + 4 <= stride:
                        var br = brp.unsafe_load[width=4](bo + j)
                        var bi = bip.unsafe_load[width=4](bo + j)
                        trp.unsafe_store(to + j, trp.unsafe_load[width=4](to + j) + (ar * br - ai * bi))
                        tip.unsafe_store(to + j, tip.unsafe_load[width=4](to + j) + (ar * bi + ai * br))
                        j += 4
                    while j < stride:
                        var br = brp[unsafe_offset=bo + j]
                        var bi = bip[unsafe_offset=bo + j]
                        trp[unsafe_offset=to + j] += ar * br - ai * bi
                        tip[unsafe_offset=to + j] += ar * bi + ai * br
                        j += 1
        # Permute gate rows/cols once to match local (s1*2 + s2) indexing (no per-(l,r) allocs).
        var gre = SIMD[DType.float64, 16](0.0)
        var gim = SIMD[DType.float64, 16](0.0)
        var idx = SIMD[DType.int64, 4](0, 2, 1, 3) if q0_left else SIMD[DType.int64, 4](0, 1, 2, 3)
        comptime for t in range(4):
            var row = Int(idx[t])
            comptime for u in range(4):
                var col = Int(idx[u])
                gre[t * 4 + u] = m.re[row * 4 + col]
                gim[t * 4 + u] = m.im[row * 4 + col]
        var th = CMatrix(dl * 2, stride)
        var thr = th.re.unsafe_ptr().as_unsafe_any_origin()
        var thi = th.im.unsafe_ptr().as_unsafe_any_origin()
        for l in range(dl):
            var b00 = (l * 4 + 0) * dr
            var b01 = (l * 4 + 1) * dr
            var b10 = (l * 4 + 2) * dr
            var b11 = (l * 4 + 3) * dr
            var d0 = (l * 2) * stride
            var d1 = (l * 2 + 1) * stride
            var r = 0
            while r + 4 <= dr:
                var v0r = trp.unsafe_load[width=4](b00 + r)
                var v0i = tip.unsafe_load[width=4](b00 + r)
                var v1r = trp.unsafe_load[width=4](b01 + r)
                var v1i = tip.unsafe_load[width=4](b01 + r)
                var v2r = trp.unsafe_load[width=4](b10 + r)
                var v2i = tip.unsafe_load[width=4](b10 + r)
                var v3r = trp.unsafe_load[width=4](b11 + r)
                var v3i = tip.unsafe_load[width=4](b11 + r)
                comptime for t in range(4):
                    var sr = (
                        gre[t * 4 + 0] * v0r - gim[t * 4 + 0] * v0i
                        + gre[t * 4 + 1] * v1r - gim[t * 4 + 1] * v1i
                        + gre[t * 4 + 2] * v2r - gim[t * 4 + 2] * v2i
                        + gre[t * 4 + 3] * v3r - gim[t * 4 + 3] * v3i
                    )
                    var si = (
                        gre[t * 4 + 0] * v0i + gim[t * 4 + 0] * v0r
                        + gre[t * 4 + 1] * v1i + gim[t * 4 + 1] * v1r
                        + gre[t * 4 + 2] * v2i + gim[t * 4 + 2] * v2r
                        + gre[t * 4 + 3] * v3i + gim[t * 4 + 3] * v3r
                    )
                    comptime if t == 0:
                        thr.unsafe_store(d0 + r, sr)
                        thi.unsafe_store(d0 + r, si)
                    elif t == 1:
                        thr.unsafe_store(d0 + dr + r, sr)
                        thi.unsafe_store(d0 + dr + r, si)
                    elif t == 2:
                        thr.unsafe_store(d1 + r, sr)
                        thi.unsafe_store(d1 + r, si)
                    else:
                        thr.unsafe_store(d1 + dr + r, sr)
                        thi.unsafe_store(d1 + dr + r, si)
                r += 4
            while r < dr:
                var vr = SIMD[DType.float64, 4](
                    trp[unsafe_offset=b00 + r], trp[unsafe_offset=b01 + r],
                    trp[unsafe_offset=b10 + r], trp[unsafe_offset=b11 + r],
                )
                var vi = SIMD[DType.float64, 4](
                    tip[unsafe_offset=b00 + r], tip[unsafe_offset=b01 + r],
                    tip[unsafe_offset=b10 + r], tip[unsafe_offset=b11 + r],
                )
                comptime for t in range(4):
                    var gr = gre.slice[4, offset=t * 4]()
                    var gi = gim.slice[4, offset=t * 4]()
                    var sr = (gr * vr - gi * vi).reduce_add()
                    var si = (gr * vi + gi * vr).reduce_add()
                    comptime if t == 0:
                        thr[unsafe_offset=d0 + r] = sr
                        thi[unsafe_offset=d0 + r] = si
                    elif t == 1:
                        thr[unsafe_offset=d0 + dr + r] = sr
                        thi[unsafe_offset=d0 + dr + r] = si
                    elif t == 2:
                        thr[unsafe_offset=d1 + r] = sr
                        thi[unsafe_offset=d1 + r] = si
                    else:
                        thr[unsafe_offset=d1 + dr + r] = sr
                        thi[unsafe_offset=d1 + dr + r] = si
                r += 1
        _ = len(tr); _ = len(ti); _ = len(b.re); _ = len(b.im); _ = len(th.re); _ = len(th.im)
        var f = svd(th)
        var smax = f.s[0] if len(f.s) > 0 else 0.0
        var keep = 0
        for i in range(len(f.s)):
            if i < self.max_bond and f.s[i] > 0.0 and f.s[i] > self.cutoff * smax:
                keep += 1
            else:
                break
        keep = max(keep, 1)
        var w = 0.0
        for i in range(keep, len(f.s)):
            w += f.s[i] * f.s[i]
        if w > 0.0:
            self.discarded_weight += w
            self.error_bound += sqrt(w)
            self.truncations += 1
        var na = MPSSite(dl, keep)
        for row in range(dl * 2):
            for c in range(keep):
                na.re[row * keep + c] = f.u.get_re(row, c)
                na.im[row * keep + c] = f.u.get_im(row, c)
        var nb = MPSSite(keep, dr)
        for x in range(keep):
            for j in range(2 * dr):
                nb.re[x * 2 * dr + j] = f.s[x] * f.v.get_re(j, x)
                nb.im[x * 2 * dr + j] = -f.s[x] * f.v.get_im(j, x)
        self.sites[k] = na^
        self.sites[k + 1] = nb^
        self.center = k + 1
        self.max_bond_seen = max(self.max_bond_seen, keep)

    def apply_global_phase(mut self, phase: Float64):
        if phase == 0.0:
            return
        var c = cos(phase)
        var s = sin(phase)
        ref st = self.sites[self.center]
        for i in range(len(st.re)):
            var r = st.re[i]
            var im = st.im[i]
            st.re[i] = c * r - s * im
            st.im[i] = c * im + s * r

    # ------------------------------------------------------------------ queries
    def norm_sq(self) -> Float64:
        """||phi||^2 = 1 - discarded_weight (up to rounding): the centre tensor's norm."""
        ref st = self.sites[self.center]
        var t = 0.0
        for i in range(len(st.re)):
            t += st.re[i] * st.re[i] + st.im[i] * st.im[i]
        return t

    def amplitude(self, bits: List[Int]) raises -> Tuple[Float64, Float64]:
        """<b|phi> for qubit values bits[q] (q = 0 .. n-1), not renormalized."""
        if len(bits) != self.num_qubits:
            raise Error("QM-E434: amplitude needs one bit per qubit (" + String(self.num_qubits) + "), got " + String(len(bits)) + ". Hint: bits[q] is the value of qubit q.")
        var vr = List[Float64](length=1, fill=1.0)
        var vi = List[Float64](length=1, fill=0.0)
        for k in range(self.num_qubits):
            var b = bits[k]
            if b != 0 and b != 1:
                raise Error("QM-E434: bit " + String(k) + " is " + String(b) + ". Hint: bits are 0 or 1.")
            ref st = self.sites[k]
            var nr = List[Float64](length=st.dr, fill=0.0)
            var ni = List[Float64](length=st.dr, fill=0.0)
            for l in range(st.dl):
                var xr = vr[l]
                var xi = vi[l]
                for r in range(st.dr):
                    var o = st.at(l, b, r)
                    nr[r] += xr * st.re[o] - xi * st.im[o]
                    ni[r] += xr * st.im[o] + xi * st.re[o]
            vr = nr^
            vi = ni^
        return (vr[0], vi[0])

    def amplitude_index(self, index: Int) raises -> Tuple[Float64, Float64]:
        """<index|phi>, little-endian (bit k of index = qubit k); needs n <= 62."""
        if self.num_qubits > 62 or index < 0 or index >= (1 << self.num_qubits):
            raise Error("QM-E434: basis index " + String(index) + " is not valid for " + String(self.num_qubits) + " qubits (0 <= index < 2^n, n <= 62). Hint: use amplitude(bits) for wider states.")
        var bits = List[Int](capacity=self.num_qubits)
        for k in range(self.num_qubits):
            bits.append((index >> k) & 1)
        return self.amplitude(bits)

    def _pauli_value(self, ops: List[Int]) -> Tuple[Float64, Float64]:
        """<phi|P|phi> for P = tensor of ops[q] (0 I, 1 X, 2 Y, 3 Z); not normalized."""
        # Mixed canonical form: sites < center are left isometries (A^H A = I) and
        # sites > center are right isometries (A A^H = I), so identity sites outside
        # [min(first, center), max(last, center)] contract to the identity matrix.
        var first = -1
        var last = -1
        for k in range(self.num_qubits):
            if ops[k] != 0:
                if first < 0:
                    first = k
                last = k
        if first < 0:
            return (self.norm_sq(), 0.0)
        var lo = min(first, self.center)
        var hi = max(last, self.center)
        var max_d = 1
        for k in range(lo, hi + 1):
            ref st = self.sites[k]
            if st.dl > max_d:
                max_d = st.dl
            if st.dr > max_d:
                max_d = st.dr
        var sz2 = 2 * max_d * max_d
        var sz1 = max_d * max_d if lo < hi else 1
        var br = List[Float64](length=sz2, fill=0.0)
        var bi = List[Float64](length=sz2, fill=0.0)
        var tr = List[Float64](length=sz2, fill=0.0)
        var ti = List[Float64](length=sz2, fill=0.0)
        var lr = List[Float64](length=sz1, fill=0.0)
        var li = List[Float64](length=sz1, fill=0.0)
        var nr = List[Float64](length=sz1, fill=0.0)
        var ni = List[Float64](length=sz1, fill=0.0)
        var brp = br.unsafe_ptr().as_unsafe_any_origin()
        var bip = bi.unsafe_ptr().as_unsafe_any_origin()
        var trp = tr.unsafe_ptr().as_unsafe_any_origin()
        var tip = ti.unsafe_ptr().as_unsafe_any_origin()
        var lrp = lr.unsafe_ptr().as_unsafe_any_origin()
        var lip = li.unsafe_ptr().as_unsafe_any_origin()
        var nrp = nr.unsafe_ptr().as_unsafe_any_origin()
        var nip = ni.unsafe_ptr().as_unsafe_any_origin()
        var zero4 = SIMD[DType.float64, 4](0.0)
        for k in range(lo, hi + 1):
            ref st = self.sites[k]
            var dl = st.dl
            var dr = st.dr
            var stride = 2 * dr
            var p = ops[k]
            var arp = st.re.unsafe_ptr().as_unsafe_any_origin()
            var aip = st.im.unsafe_ptr().as_unsafe_any_origin()
            # B[l', s, r'] = sum_s' P[s, s'] A[l', s', r']
            var b_re = arp
            var b_im = aip
            if p != 0:
                b_re = brp
                b_im = bip
                for l in range(dl):
                    var o0 = (l * 2) * dr
                    var o1 = o0 + dr
                    var r = 0
                    if p == 1:
                        while r + 4 <= dr:
                            brp.unsafe_store(o0 + r, arp.unsafe_load[width=4](o1 + r))
                            bip.unsafe_store(o0 + r, aip.unsafe_load[width=4](o1 + r))
                            brp.unsafe_store(o1 + r, arp.unsafe_load[width=4](o0 + r))
                            bip.unsafe_store(o1 + r, aip.unsafe_load[width=4](o0 + r))
                            r += 4
                        while r < dr:
                            brp[unsafe_offset=o0 + r] = arp[unsafe_offset=o1 + r]
                            bip[unsafe_offset=o0 + r] = aip[unsafe_offset=o1 + r]
                            brp[unsafe_offset=o1 + r] = arp[unsafe_offset=o0 + r]
                            bip[unsafe_offset=o1 + r] = aip[unsafe_offset=o0 + r]
                            r += 1
                    elif p == 2:  # Y = [[0, -i], [i, 0]]
                        while r + 4 <= dr:
                            brp.unsafe_store(o0 + r, aip.unsafe_load[width=4](o1 + r))
                            bip.unsafe_store(o0 + r, -arp.unsafe_load[width=4](o1 + r))
                            brp.unsafe_store(o1 + r, -aip.unsafe_load[width=4](o0 + r))
                            bip.unsafe_store(o1 + r, arp.unsafe_load[width=4](o0 + r))
                            r += 4
                        while r < dr:
                            brp[unsafe_offset=o0 + r] = aip[unsafe_offset=o1 + r]
                            bip[unsafe_offset=o0 + r] = -arp[unsafe_offset=o1 + r]
                            brp[unsafe_offset=o1 + r] = -aip[unsafe_offset=o0 + r]
                            bip[unsafe_offset=o1 + r] = arp[unsafe_offset=o0 + r]
                            r += 1
                    else:  # Z
                        while r + 4 <= dr:
                            brp.unsafe_store(o0 + r, arp.unsafe_load[width=4](o0 + r))
                            bip.unsafe_store(o0 + r, aip.unsafe_load[width=4](o0 + r))
                            brp.unsafe_store(o1 + r, -arp.unsafe_load[width=4](o1 + r))
                            bip.unsafe_store(o1 + r, -aip.unsafe_load[width=4](o1 + r))
                            r += 4
                        while r < dr:
                            brp[unsafe_offset=o0 + r] = arp[unsafe_offset=o0 + r]
                            bip[unsafe_offset=o0 + r] = aip[unsafe_offset=o0 + r]
                            brp[unsafe_offset=o1 + r] = -arp[unsafe_offset=o1 + r]
                            bip[unsafe_offset=o1 + r] = -aip[unsafe_offset=o1 + r]
                            r += 1
            # T[l, s, r'] = sum_l' L[l, l'] B[l', s, r']; at k == lo, L = I so T = B.
            var t_re = b_re
            var t_im = b_im
            if k > lo:
                t_re = trp
                t_im = tip
                var total_t = dl * stride
                var z = 0
                while z + 4 <= total_t:
                    trp.unsafe_store(z, zero4)
                    tip.unsafe_store(z, zero4)
                    z += 4
                while z < total_t:
                    trp[unsafe_offset=z] = 0.0
                    tip[unsafe_offset=z] = 0.0
                    z += 1
                for l in range(dl):
                    var to = l * stride
                    var loff = l * dl
                    for lp in range(dl):
                        var xr = lrp[unsafe_offset=loff + lp]
                        var xi = lip[unsafe_offset=loff + lp]
                        if xr == 0.0 and xi == 0.0:
                            continue
                        var bo = lp * stride
                        var j = 0
                        while j + 4 <= stride:
                            var yr = b_re.unsafe_load[width=4](bo + j)
                            var yi = b_im.unsafe_load[width=4](bo + j)
                            trp.unsafe_store(to + j, trp.unsafe_load[width=4](to + j) + (xr * yr - xi * yi))
                            tip.unsafe_store(to + j, tip.unsafe_load[width=4](to + j) + (xr * yi + xi * yr))
                            j += 4
                        while j < stride:
                            var yr = b_re[unsafe_offset=bo + j]
                            var yi = b_im[unsafe_offset=bo + j]
                            trp[unsafe_offset=to + j] += xr * yr - xi * yi
                            tip[unsafe_offset=to + j] += xr * yi + xi * yr
                            j += 1
            if k == hi:
                # Right environment is I_{dr}, so <phi|P|phi> = Tr(A^H T) = sum_i conj(A[i]) * T[i].
                var n_elem = dl * stride
                var sr4 = zero4
                var si4 = zero4
                var i = 0
                while i + 4 <= n_elem:
                    var ar = arp.unsafe_load[width=4](i)
                    var ai = -aip.unsafe_load[width=4](i)
                    var yr = t_re.unsafe_load[width=4](i)
                    var yi = t_im.unsafe_load[width=4](i)
                    sr4 += ar * yr - ai * yi
                    si4 += ar * yi + ai * yr
                    i += 4
                var sr = sr4.reduce_add()
                var si = si4.reduce_add()
                while i < n_elem:
                    var ar = arp[unsafe_offset=i]
                    var ai = -aip[unsafe_offset=i]
                    var yr = t_re[unsafe_offset=i]
                    var yi = t_im[unsafe_offset=i]
                    sr += ar * yr - ai * yi
                    si += ar * yi + ai * yr
                    i += 1
                _ = len(br); _ = len(bi); _ = len(tr); _ = len(ti)
                _ = len(lr); _ = len(li); _ = len(nr); _ = len(ni)
                _ = len(st.re); _ = len(st.im)
                return (sr, si)
            # L'[r, r'] = sum_{l, s} conj(A[l, s, r]) T[l, s, r']
            var dr2 = dr * dr
            var z = 0
            while z + 4 <= dr2:
                nrp.unsafe_store(z, zero4)
                nip.unsafe_store(z, zero4)
                z += 4
            while z < dr2:
                nrp[unsafe_offset=z] = 0.0
                nip[unsafe_offset=z] = 0.0
                z += 1
            for ls in range(dl * 2):
                var ao = ls * dr
                for r in range(dr):
                    var ar = arp[unsafe_offset=ao + r]
                    var ai = -aip[unsafe_offset=ao + r]
                    if ar == 0.0 and ai == 0.0:
                        continue
                    var no = r * dr
                    var rp = 0
                    while rp + 4 <= dr:
                        var yr = t_re.unsafe_load[width=4](ao + rp)
                        var yi = t_im.unsafe_load[width=4](ao + rp)
                        nrp.unsafe_store(no + rp, nrp.unsafe_load[width=4](no + rp) + (ar * yr - ai * yi))
                        nip.unsafe_store(no + rp, nip.unsafe_load[width=4](no + rp) + (ar * yi + ai * yr))
                        rp += 4
                    while rp < dr:
                        var yr = t_re[unsafe_offset=ao + rp]
                        var yi = t_im[unsafe_offset=ao + rp]
                        nrp[unsafe_offset=no + rp] += ar * yr - ai * yi
                        nip[unsafe_offset=no + rp] += ar * yi + ai * yr
                        rp += 1
            var tmp_r = lrp; lrp = nrp; nrp = tmp_r
            var tmp_i = lip; lip = nip; nip = tmp_i
            _ = len(st.re); _ = len(st.im)
        _ = len(br); _ = len(bi); _ = len(tr); _ = len(ti)
        _ = len(lr); _ = len(li); _ = len(nr); _ = len(ni)
        return (lrp[unsafe_offset=0], lip[unsafe_offset=0])

    def expectation_ops(self, ops: List[Int]) raises -> Float64:
        """<P> in the normalized state, P = tensor of ops[q] (0 I, 1 X, 2 Y, 3 Z), any width."""
        if len(ops) != self.num_qubits:
            raise Error("QM-E434: expectation_ops needs one Pauli per qubit (" + String(self.num_qubits) + "), got " + String(len(ops)) + ". Hint: ops[q] is 0 (I), 1 (X), 2 (Y) or 3 (Z) for qubit q.")
        for o in ops:
            if o < 0 or o > 3:
                raise Error("QM-E434: Pauli code " + String(o) + " is not 0 (I), 1 (X), 2 (Y) or 3 (Z). Hint: ops[q] is one of 0, 1, 2, 3.")
        var nn = self.norm_sq()
        if nn <= 0.0:
            raise Error("QM-E434: the MPS has zero norm (everything was truncated). Hint: raise max_bond or lower cutoff.")
        var v = self._pauli_value(ops)
        return v[0] / nn

    def expectation_label(self, label: String) raises -> Float64:
        """<P> for a Pauli label of length n, Qiskit order (leftmost character = qubit n - 1)."""
        var n = label.byte_length()
        if n != self.num_qubits:
            raise Error("QM-E434: Pauli label has " + String(n) + " characters for a " + String(self.num_qubits) + "-qubit MPS. Hint: one character (I, X, Y, Z) per qubit, the leftmost for qubit n - 1.")
        var bs = label.as_bytes()
        var ops = List[Int](length=n, fill=0)
        for i in range(n):
            var ch = Int(bs[i])
            var q = n - 1 - i
            if ch == ord("I"):
                ops[q] = 0
            elif ch == ord("X"):
                ops[q] = 1
            elif ch == ord("Y"):
                ops[q] = 2
            elif ch == ord("Z"):
                ops[q] = 3
            else:
                raise Error("QM-E434: Pauli label character '" + String(label[byte=i:i + 1]) + "' is not I, X, Y or Z. Hint: use upper-case I, X, Y, Z.")
        return self.expectation_ops(ops)

    def expectation(self, h: PauliSum) raises -> Float64:
        """<H> in the normalized state for a Pauli sum (its terms address qubits < 64)."""
        if h.num_qubits() > self.num_qubits:
            raise Error("QM-E405: observable acts on qubit " + String(h.num_qubits() - 1) + " but the MPS has " + String(self.num_qubits) + " qubits. Hint: check Pauli indices (0-based, qubit 0 = least significant).")
        var n_terms = len(h.terms)
        if n_terms == 0:
            return 0.0
        var nn = self.norm_sq()
        if nn <= 0.0:
            raise Error("QM-E434: the MPS has zero norm (everything was truncated). Hint: raise max_bond or lower cutoff.")
        var q_lim = min(self.num_qubits, 64)
        var cur_max_d = 1
        for k in range(self.num_qubits):
            ref st = self.sites[k]
            if st.dr > cur_max_d:
                cur_max_d = st.dr
        var total = 0.0
        if n_terms >= 4 and n_terms * cur_max_d * cur_max_d * cur_max_d >= 65536:
            var partials = List[Float64](length=n_terms, fill=0.0)
            var pp = partials.unsafe_ptr().as_unsafe_any_origin()

            def worker(idx: Int) {imm self, imm h, imm q_lim, imm pp}:
                var t = h.terms[idx]
                var ops = List[Int](length=self.num_qubits, fill=0)
                for q in range(q_lim):
                    var b = UInt64(1) << UInt64(q)
                    var x = (t.x & b) != 0
                    var z = (t.z & b) != 0
                    ops[q] = 2 if (x and z) else (1 if x else (3 if z else 0))
                pp[unsafe_offset=idx] = t.coeff * self._pauli_value(ops)[0]

            parallelize(worker, n_terms)
            for idx in range(n_terms):
                total += partials[idx]
            return total / nn
        var ops = List[Int](length=self.num_qubits, fill=0)
        for idx in range(n_terms):
            var t = h.terms[idx]
            for q in range(q_lim):
                var b = UInt64(1) << UInt64(q)
                var x = (t.x & b) != 0
                var z = (t.z & b) != 0
                ops[q] = 2 if (x and z) else (1 if x else (3 if z else 0))
            total += t.coeff * self._pauli_value(ops)[0]
        return total / nn

    def sample(mut self, shots: Int, seed: UInt64) raises -> Dict[String, Int]:
        """Counts of `shots` samples of every qubit, from the normalized state. Keys are
        Qiskit-style (leftmost character = qubit n - 1). Moves the centre to site 0."""
        if shots < 1 or shots > MPS_MAX_SHOTS:
            raise Error("QM-E433: shots must be in [1, " + String(MPS_MAX_SHOTS) + "], got " + String(shots) + ". Hint: split the run into several calls with different seeds.")
        if shots > MPS_MAX_SAMPLE_BITS // self.num_qubits:
            raise Error("QM-E433: " + String(shots) + " shots of " + String(self.num_qubits) + " qubits is over the limit of 2^27 sampled bits (shots * num_qubits): each distinct outcome keeps an n-character key. Hint: at most " + String(MPS_MAX_SAMPLE_BITS // self.num_qubits) + " shots per call; split the run into calls with different seeds.")
        self.move_center(0)
        if self.norm_sq() <= 0.0:
            raise Error("QM-E434: the MPS has zero norm (everything was truncated). Hint: raise max_bond or lower cutoff.")
        var rng = Rng(seed)
        var counts = Dict[String, Int]()
        var n = self.num_qubits
        var chars = List[UInt8](length=n, fill=UInt8(ord("0")))
        var max_d = 1
        for k in range(n):
            ref st = self.sites[k]
            if st.dl > max_d:
                max_d = st.dl
            if st.dr > max_d:
                max_d = st.dr
        var vr = List[Float64](length=max_d, fill=0.0)
        var vi = List[Float64](length=max_d, fill=0.0)
        var w0r = List[Float64](length=max_d, fill=0.0)
        var w0i = List[Float64](length=max_d, fill=0.0)
        var w1r = List[Float64](length=max_d, fill=0.0)
        var w1i = List[Float64](length=max_d, fill=0.0)
        var vrp = vr.unsafe_ptr().as_unsafe_any_origin()
        var vip = vi.unsafe_ptr().as_unsafe_any_origin()
        var w0rp = w0r.unsafe_ptr().as_unsafe_any_origin()
        var w0ip = w0i.unsafe_ptr().as_unsafe_any_origin()
        var w1rp = w1r.unsafe_ptr().as_unsafe_any_origin()
        var w1ip = w1i.unsafe_ptr().as_unsafe_any_origin()
        var zero4 = SIMD[DType.float64, 4](0.0)
        for _ in range(shots):
            vrp[unsafe_offset=0] = 1.0
            vip[unsafe_offset=0] = 0.0
            for k in range(n):
                ref st = self.sites[k]
                var dl = st.dl
                var dr = st.dr
                var arp = st.re.unsafe_ptr().as_unsafe_any_origin()
                var aip = st.im.unsafe_ptr().as_unsafe_any_origin()
                var z = 0
                while z + 4 <= dr:
                    w0rp.unsafe_store(z, zero4)
                    w0ip.unsafe_store(z, zero4)
                    w1rp.unsafe_store(z, zero4)
                    w1ip.unsafe_store(z, zero4)
                    z += 4
                while z < dr:
                    w0rp[unsafe_offset=z] = 0.0
                    w0ip[unsafe_offset=z] = 0.0
                    w1rp[unsafe_offset=z] = 0.0
                    w1ip[unsafe_offset=z] = 0.0
                    z += 1
                for l in range(dl):
                    var xr = vrp[unsafe_offset=l]
                    var xi = vip[unsafe_offset=l]
                    if xr == 0.0 and xi == 0.0:
                        continue
                    var o0 = (l * 2) * dr
                    var o1 = o0 + dr
                    var r = 0
                    while r + 4 <= dr:
                        var a0r = arp.unsafe_load[width=4](o0 + r)
                        var a0i = aip.unsafe_load[width=4](o0 + r)
                        var a1r = arp.unsafe_load[width=4](o1 + r)
                        var a1i = aip.unsafe_load[width=4](o1 + r)
                        w0rp.unsafe_store(r, w0rp.unsafe_load[width=4](r) + (xr * a0r - xi * a0i))
                        w0ip.unsafe_store(r, w0ip.unsafe_load[width=4](r) + (xr * a0i + xi * a0r))
                        w1rp.unsafe_store(r, w1rp.unsafe_load[width=4](r) + (xr * a1r - xi * a1i))
                        w1ip.unsafe_store(r, w1ip.unsafe_load[width=4](r) + (xr * a1i + xi * a1r))
                        r += 4
                    while r < dr:
                        var a0r = arp[unsafe_offset=o0 + r]
                        var a0i = aip[unsafe_offset=o0 + r]
                        var a1r = arp[unsafe_offset=o1 + r]
                        var a1i = aip[unsafe_offset=o1 + r]
                        w0rp[unsafe_offset=r] += xr * a0r - xi * a0i
                        w0ip[unsafe_offset=r] += xr * a0i + xi * a0r
                        w1rp[unsafe_offset=r] += xr * a1r - xi * a1i
                        w1ip[unsafe_offset=r] += xr * a1i + xi * a1r
                        r += 1
                var p0v = zero4
                var p1v = zero4
                var r = 0
                while r + 4 <= dr:
                    var u0r = w0rp.unsafe_load[width=4](r)
                    var u0i = w0ip.unsafe_load[width=4](r)
                    var u1r = w1rp.unsafe_load[width=4](r)
                    var u1i = w1ip.unsafe_load[width=4](r)
                    p0v += u0r * u0r + u0i * u0i
                    p1v += u1r * u1r + u1i * u1i
                    r += 4
                var p0 = p0v.reduce_add()
                var p1 = p1v.reduce_add()
                while r < dr:
                    var u0r = w0rp[unsafe_offset=r]
                    var u0i = w0ip[unsafe_offset=r]
                    var u1r = w1rp[unsafe_offset=r]
                    var u1i = w1ip[unsafe_offset=r]
                    p0 += u0r * u0r + u0i * u0i
                    p1 += u1r * u1r + u1i * u1i
                    r += 1
                var bit = 0 if rng.uniform() * (p0 + p1) < p0 else 1
                var inv = 1.0 / sqrt(p1 if bit == 1 else p0)
                var srp = w0rp if bit == 0 else w1rp
                var sip = w0ip if bit == 0 else w1ip
                r = 0
                while r + 4 <= dr:
                    vrp.unsafe_store(r, srp.unsafe_load[width=4](r) * inv)
                    vip.unsafe_store(r, sip.unsafe_load[width=4](r) * inv)
                    r += 4
                while r < dr:
                    vrp[unsafe_offset=r] = srp[unsafe_offset=r] * inv
                    vip[unsafe_offset=r] = sip[unsafe_offset=r] * inv
                    r += 1
                chars[n - 1 - k] = UInt8(ord("1")) if bit == 1 else UInt8(ord("0"))
                _ = len(st.re); _ = len(st.im)
            var key = String(unsafe_from_utf8=Span(chars))
            counts[key] = counts.get(key, 0) + 1
        _ = len(vr); _ = len(vi); _ = len(w0r); _ = len(w0i); _ = len(w1r); _ = len(w1i)
        return counts^


def check_mps_circuit(circuit: Circuit) raises:
    """Raise QM-E432 for what the MPS simulator does not run (see the module doc)."""
    var measured = List[Bool](length=circuit.num_qubits, fill=False)
    for i in range(len(circuit.ops)):
        ref g = circuit.ops[i]
        var k = g.kind
        var what = String("")
        if g.cond >= 0 or g.cond_reg >= 0:
            what = "a classically conditioned '" + op_name(k) + "'"
        elif k == Op.RESET:
            what = "a reset"
        elif op_is_noise(k):
            what = "the noise channel '" + op_name(k) + "'"
        elif k == Op.MEASURE:
            if g.q0 >= 0 and g.q0 < circuit.num_qubits:
                measured[g.q0] = True
            continue
        elif op_is_unitary(k):
            for j in range(op_arity(k)):
                var q = g.qubit(j)
                if q >= 0 and q < circuit.num_qubits and measured[q]:
                    what = "a gate on qubit " + String(q) + " after it was measured (mid-circuit measurement)"
                    break
        elif not op_is_annotation(k):
            what = "the operation '" + op_name(k) + "'"
        if what.byte_length() > 0:
            raise Error("QM-E432: the MPS simulator cannot take a circuit with " + what + " (instruction #" + String(i) + "): it simulates one noiseless pure state. Hint: use sample() (trajectories) or the density-matrix simulator; terminal measurements are fine.")


def _apply_instruction(mut st: MPS, g: Instruction, params: List[Float64], depth: Int) raises:
    var k = g.kind
    var a = op_arity(k)
    if a == 1:
        if k != Op.I:
            st.apply_1q(matrix_1q(k, g.p0.resolve(params), g.p1.resolve(params), g.p2.resolve(params)), g.q0)
        return
    if a == 2:
        st.apply_2q(matrix_2q(k, g.p0.resolve(params)), g.q0, g.q1)
        return
    # 3-qubit gates: the exact rewrite of the IR (CSWAP -> CX, CCX, CX -> ...).
    var seq = List[Instruction]()
    var dropped = False
    var phase = expand_rule(g, GateSet(), seq, dropped)
    if len(seq) == 0 or depth > 3:
        raise Error("QM-E432: the MPS simulator has no decomposition for '" + op_name(k) + "'. Hint: rewrite it into 1- and 2-qubit gates.")
    for s in seq:
        _apply_instruction(st, s, params, depth + 1)
    st.apply_global_phase(phase)


def mps_evolve(circuit: Circuit, max_bond: Int = 64, cutoff: Float64 = 1e-14,
               params: List[Float64] = List[Float64]()) raises -> MPS:
    """Run a noiseless circuit on an MPS from |0...0> (see the module doc for the options,
    the truncation rule and what `error_bound` bounds)."""
    circuit.validate()
    check_mps_circuit(circuit)
    if len(params) != circuit.num_params():
        raise Error("QM-E101: circuit has " + String(circuit.num_params()) + " parameters " + circuit.param_names_str() + " but " + String(len(params)) + " values were given.")
    check_finite_values(params)
    if isnan(circuit.global_phase) or isinf(circuit.global_phase):
        raise Error("QM-E482: the circuit's global phase is " + String(circuit.global_phase) + ". Hint: a global phase must be a finite number.")
    for i in range(len(circuit.ops)):
        ref g = circuit.ops[i]
        if not op_is_unitary(g.kind):
            continue
        for j in range(op_num_params(g.kind)):
            var v = g.p0.resolve(params) if j == 0 else (g.p1.resolve(params) if j == 1 else g.p2.resolve(params))
            if isnan(v) or isinf(v):
                raise Error("QM-E482: gate '" + op_name(g.kind) + "' (instruction #" + String(i) + ") has angle " + String(v) + ". Hint: gate angles must be finite numbers; a NaN would run on as a NaN state.")
    var st = MPS(circuit.num_qubits, max_bond, cutoff)
    for g in circuit.ops:
        if op_is_unitary(g.kind):
            _apply_instruction(st, g, params, 0)
    st.apply_global_phase(circuit.global_phase)
    return st^
