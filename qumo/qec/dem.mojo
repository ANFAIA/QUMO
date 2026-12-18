"""Detector error models (DEM): the "narrow waist" between circuits and decoders.

A DEM lists independent error mechanisms, each with a probability and the set
of detectors / logical observables it flips (Stim's `DetectorErrorModel`):

    error(0.001) D0 D1
    error(0.0005) D3 L0
    error(0.0002) D4 D9 ^ D5 D11        <- decomposed into graph-like pieces

Extraction (Stim's ErrorAnalyzer, done backwards in one sweep):
  We walk the circuit (already lowered to frame primitives by
  `qumo.sim.frame.FrameProgram`) in *reverse*, maintaining for every qubit
  the sensitivity sets  sens_x[q], sens_z[q]  = detectors/observables that an
  X (Z) error at the current time would flip. Reverse gate rules are the
  Heisenberg conjugations (e.g. CX: sens_x[c] ^= sens_x[t],
  sens_z[t] ^= sens_z[c]); a Z-measurement adds its record's detectors to
  sens_x; resets clear both. Each noise channel met on the way contributes one
  mechanism per Pauli component with signature = XOR of the relevant sets.
  Cost is O(circuit size x average set size), i.e. linear for local codes,
  instead of re-simulating every error forwards.

Channel conversion follows Stim: DEPOLARIZE1(p) becomes independent X, Y, Z
mechanisms with q = (1 - sqrt(1 - 4p/3))/2, DEPOLARIZE2(p) 15 mechanisms with
q = (1 - (1 - 16p/15)^(1/8))/2, PAULI_CHANNEL_1 is converted from disjoint to
independent by fixed-point iteration. Identical mechanisms are merged with
p = p1(1-p2) + p2(1-p1).

Decomposition (`decompose=True`, Stim's `decompose_errors`): every mechanism
of a channel is split along the channel's single-qubit X/Z "basis errors"
into graph-like pieces (<= 2 detectors): detectors that some basis
combination flips alone become single-detector pieces, otherwise an
"irreducible pair" plus singles is used. This reproduces Stim's choice, so
`MatchingGraph` builds the same graph PyMatching builds from Stim's DEM.
Mechanisms that cannot be split locally are kept whole and decomposed later
against the global set of graph-like edges.

A Z-type sensitivity surviving into a measurement or reset means a detector
anticommutes with the circuit's stabilizers: QM-E703 (non-deterministic
detector), exactly what Stim reports.
"""

from std.math import sqrt, pow
from std.collections import Dict

from qumo.ir.circuit import Circuit
from qumo.sim.frame import FrameProgram, FrameOp, FrameKind


struct DemError(Copyable, Writable):
    var p: Float64
    var dets: List[Int]  # sorted detector ids (full symptom)
    var obs: UInt64  # bit k = flips logical observable k
    var comp_dets: List[List[Int]]  # graph-like decomposition (empty = none)
    var comp_obs: List[UInt64]

    def __init__(out self, p: Float64, var dets: List[Int], obs: UInt64):
        self.p = p
        self.dets = dets^
        self.obs = obs
        self.comp_dets = List[List[Int]]()
        self.comp_obs = List[UInt64]()

    def is_graphlike(self) -> Bool:
        return len(self.dets) <= 2

    def num_components(self) -> Int:
        return len(self.comp_dets)

    def write_to(self, mut w: Some[Writer]):
        w.write("error(", self.p, ")")
        if len(self.comp_dets) > 1:
            for c in range(len(self.comp_dets)):
                if c > 0:
                    w.write(" ^")
                for d in self.comp_dets[c]:
                    w.write(" D", d)
                _write_obs(w, self.comp_obs[c])
            return
        for d in self.dets:
            w.write(" D", d)
        _write_obs(w, self.obs)


def _write_obs(mut w: Some[Writer], obs: UInt64):
    for k in range(64):
        if ((obs >> UInt64(k)) & 1) != 0:
            w.write(" L", k)


struct DetectorErrorModel(Copyable, Writable):
    var num_detectors: Int
    var num_observables: Int
    var errors: List[DemError]
    var detector_coords: List[Float64]  # flat (x, y, t) per detector (optional)

    def __init__(out self, num_detectors: Int, num_observables: Int):
        self.num_detectors = num_detectors
        self.num_observables = num_observables
        self.errors = List[DemError]()
        self.detector_coords = List[Float64]()

    def num_errors(self) -> Int:
        return len(self.errors)

    def total_probability(self) -> Float64:
        var s = 0.0
        for e in self.errors:
            s += e.p
        return s

    def to_text(self) -> String:
        """Stim DEM syntax (errors, then detector coordinate annotations)."""
        var s = String()
        for e in self.errors:
            s += String(e) + "\n"
        if len(self.detector_coords) >= 3 * self.num_detectors:
            for d in range(self.num_detectors):
                s += "detector(" + String(self.detector_coords[3 * d]) + ", " + String(self.detector_coords[3 * d + 1]) + ", " + String(self.detector_coords[3 * d + 2]) + ") D" + String(d) + "\n"
        else:
            if self.num_detectors > 0:
                s += "detector D" + String(self.num_detectors - 1) + "\n"
        for k in range(self.num_observables):
            s += "logical_observable L" + String(k) + "\n"
        return s

    def write_to(self, mut w: Some[Writer]):
        w.write("DetectorErrorModel(detectors=", self.num_detectors, ", observables=",
                self.num_observables, ", errors=", len(self.errors), ")")


def _xor_sorted_into(a: List[Int], b: List[Int], mut out: List[Int]):
    """Symmetric difference of two sorted id lists, written into `out`."""
    out.clear()
    var i = 0
    var j = 0
    var na = len(a)
    var nb = len(b)
    while i < na and j < nb:
        var va = a[i]
        var vb = b[j]
        if va < vb:
            out.append(va)
            i += 1
        elif va > vb:
            out.append(vb)
            j += 1
        else:
            i += 1
            j += 1
    while i < na:
        out.append(a[i])
        i += 1
    while j < nb:
        out.append(b[j])
        j += 1


def _xor_sorted(a: List[Int], b: List[Int]) -> List[Int]:
    """Symmetric difference of two sorted id lists."""
    var out = List[Int](capacity=len(a) + len(b))
    _xor_sorted_into(a, b, out)
    return out^


def _toggle(mut a: List[Int], v: Int):
    """XOR a single id into a sorted list in-place (zero temp allocations)."""
    var lo = 0
    var hi = len(a)
    while lo < hi:
        var mid = (lo + hi) >> 1
        if a[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(a) and a[lo] == v:
        for i in range(lo, len(a) - 1):
            a[i] = a[i + 1]
        _ = a.pop()
    else:
        a.append(v)
        var i = len(a) - 1
        while i > lo:
            a[i] = a[i - 1]
            i -= 1
        a[lo] = v


def depolarize1_independent(p: Float64) -> Float64:
    """Per-Pauli independent probability equivalent to DEPOLARIZE1(p)."""
    var v = 1.0 - 4.0 * p / 3.0
    if v <= 0.0:
        return 0.5
    return 0.5 - 0.5 * sqrt(v)


def depolarize2_independent(p: Float64) -> Float64:
    var v = 1.0 - 16.0 * p / 15.0
    if v <= 0.0:
        return 0.5
    return 0.5 - 0.5 * pow(v, 0.125)


def pauli_channel_independent(px: Float64, py: Float64, pz: Float64) -> Tuple[Float64, Float64, Float64]:
    """Disjoint (px, py, pz) -> independent X/Y/Z mechanism probabilities."""
    var qx = px
    var qy = py
    var qz = pz
    for _ in range(100):
        var nx = min(0.5, max(0.0, (px - (1 - qx) * qy * qz) / max(1e-300, (1 - qy) * (1 - qz))))
        var ny = min(0.5, max(0.0, (py - (1 - qy) * qx * qz) / max(1e-300, (1 - qx) * (1 - qz))))
        var nz = min(0.5, max(0.0, (pz - (1 - qz) * qx * qy) / max(1e-300, (1 - qx) * (1 - qy))))
        if nx == qx and ny == qy and nz == qz:
            break
        qx = nx
        qy = ny
        qz = nz
    return (qx, qy, qz)


@always_inline
def combine_independent(p1: Float64, p2: Float64) -> Float64:
    return p1 * (1 - p2) + p2 * (1 - p1)


def _split(sig: List[Int], D: Int, mut dets: List[Int]) -> UInt64:
    """Split an id list into detector ids (appended to `dets`) and an observable mask."""
    var obs: UInt64 = 0
    for v in sig:
        if v < D:
            dets.append(v)
        else:
            obs ^= UInt64(1) << UInt64(v - D)
    return obs


def _ndets(sig: List[Int], D: Int) -> Int:
    var n = 0
    for v in sig:
        if v < D:
            n += 1
    return n


def _contains(sorted_ids: List[Int], v: Int) -> Bool:
    for x in sorted_ids:
        if x == v:
            return True
    return False


@always_inline
def _sig_matches_dets_obs(sig: List[Int], D: Int, dets: List[Int], obs: UInt64) -> Bool:
    var nd = len(dets)
    if len(sig) < nd:
        return False
    for t in range(nd):
        if sig[t] != dets[t]:
            return False
    if nd < len(sig) and sig[nd] < D:
        return False
    var o: UInt64 = 0
    for t in range(nd, len(sig)):
        o ^= UInt64(1) << UInt64(sig[t] - D)
    return o == obs


struct _DemAccumulator:
    var num_detectors: Int
    var errors: List[DemError]
    var table: Dict[UInt64, Int]
    var _full: List[Int]
    var _tmp: List[Int]
    var _order: List[Int]

    def __init__(out self, num_detectors: Int):
        self.num_detectors = num_detectors
        self.errors = List[DemError]()
        self.table = Dict[UInt64, Int]()
        self._full = List[Int]()
        self._tmp = List[Int]()
        self._order = List[Int]()

    def add_sig(mut self, p: Float64, sig: List[Int]):
        """Fast path for a single (undecomposed) mechanism: zero allocations on hit."""
        if p <= 0.0 or len(sig) == 0:
            return
        var D = self.num_detectors
        var h: UInt64 = 0xCBF29CE484222325
        var nd = 0
        var obs: UInt64 = 0
        for t in range(len(sig)):
            var v = sig[t]
            h = (h ^ UInt64(v + 1)) * 0x100000001B3
            if v < D:
                nd += 1
            else:
                obs ^= UInt64(1) << UInt64(v - D)
        h = (h ^ 0xFFFF) * 0x100000001B3
        while True:
            var idx = self.table.get(h, -1)
            if idx < 0:
                self.table[h] = len(self.errors)
                var dets = List[Int](capacity=nd)
                for t in range(nd):
                    dets.append(sig[t])
                self.errors.append(DemError(p, dets^, obs))
                return
            ref e = self.errors[idx]
            if len(e.comp_dets) == 0 and e.obs == obs and len(e.dets) == nd:
                var eq = True
                for t in range(nd):
                    if e.dets[t] != sig[t]:
                        eq = False
                        break
                if eq:
                    e.p = combine_independent(e.p, p)
                    return
            h += 1

    def add_channel_pieces(mut self, p: Float64, ch: _ChannelScratch):
        """Add the pieces currently in `ch.piece_ks`: zero allocations on hit."""
        var np = len(ch.piece_ks)
        if p <= 0.0 or np == 0:
            return
        if np == 1:
            self.add_sig(p, ch.sigs[ch.piece_ks[0]])
            return
        var D = self.num_detectors
        # full symptom = XOR of all pieces
        self._full.clear()
        for t in range(len(ch.sigs[ch.piece_ks[0]])):
            self._full.append(ch.sigs[ch.piece_ks[0]][t])
        for pi in range(1, np):
            _xor_sorted_into(self._full, ch.sigs[ch.piece_ks[pi]], self._tmp)
            swap(self._full, self._tmp)
        if len(self._full) == 0:
            return
        # canonical piece order (by lexicographic signature)
        self._order.clear()
        for pi in range(np):
            self._order.append(ch.piece_ks[pi])
        for i in range(1, np):
            var j = i
            while j > 0 and _less(ch.sigs[self._order[j]], ch.sigs[self._order[j - 1]]):
                var t = self._order[j]
                self._order[j] = self._order[j - 1]
                self._order[j - 1] = t
                j -= 1
        var h: UInt64 = 0xCBF29CE484222325
        for pi in range(np):
            ref s = ch.sigs[self._order[pi]]
            for t in range(len(s)):
                h = (h ^ UInt64(s[t] + 1)) * 0x100000001B3
            h = (h ^ 0xFFFF) * 0x100000001B3
        var nd = 0
        var obs: UInt64 = 0
        for t in range(len(self._full)):
            var v = self._full[t]
            if v < D:
                nd += 1
            else:
                obs ^= UInt64(1) << UInt64(v - D)
        while True:
            var idx = self.table.get(h, -1)
            if idx < 0:
                self.table[h] = len(self.errors)
                var dets = List[Int](capacity=nd)
                for t in range(nd):
                    dets.append(self._full[t])
                var e = DemError(p, dets^, obs)
                for pi in range(np):
                    var cd = List[Int]()
                    var co = _split(ch.sigs[self._order[pi]], D, cd)
                    e.comp_dets.append(cd^)
                    e.comp_obs.append(co)
                self.errors.append(e^)
                return
            ref e = self.errors[idx]
            if len(e.comp_dets) == np and e.obs == obs and len(e.dets) == nd:
                var eq = True
                for t in range(nd):
                    if e.dets[t] != self._full[t]:
                        eq = False
                        break
                if eq:
                    for pi in range(np):
                        if not _sig_matches_dets_obs(ch.sigs[self._order[pi]], D, e.comp_dets[pi], e.comp_obs[pi]):
                            eq = False
                            break
                if eq:
                    e.p = combine_independent(e.p, p)
                    return
            h += 1


def _less(a: List[Int], b: List[Int]) -> Bool:
    var m = min(len(a), len(b))
    for t in range(m):
        if a[t] != b[t]:
            return a[t] < b[t]
    return len(a) < len(b)


@always_inline
def _contains_prefix(a: List[Int], n: Int, v: Int) -> Bool:
    for i in range(n):
        if a[i] == v:
            return True
    return False


struct _ChannelScratch:
    """Reusable local (per noise channel) Stim-style decomposition scratch.

    Pre-allocates all 16 combination signature lists once per DEM extraction
    and precomputes per-combination detector count, first two detector ids,
    and observable mask so decomposition does zero heap allocations.
    """

    var D: Int
    var nsigs: Int
    var decompose: Bool
    var sigs: List[List[Int]]
    var ndets: List[Int]
    var det0: List[Int]
    var det1: List[Int]
    var obs: List[UInt64]
    var singles: List[Int]
    var piece_ks: List[Int]
    var rem: List[Int]
    var _tmp: List[Int]

    def __init__(out self, D: Int, decompose: Bool):
        self.D = D
        self.nsigs = 0
        self.decompose = decompose
        self.sigs = List[List[Int]](length=16, fill=List[Int]())
        self.ndets = List[Int](length=16, fill=0)
        self.det0 = List[Int](length=16, fill=-1)
        self.det1 = List[Int](length=16, fill=-1)
        self.obs = List[UInt64](length=16, fill=0)
        self.singles = List[Int]()
        self.piece_ks = List[Int]()
        self.rem = List[Int]()
        self._tmp = List[Int]()

    def _finish_sig(mut self, k: Int):
        var D = self.D
        var nd = 0
        var d0 = -1
        var d1 = -1
        var o: UInt64 = 0
        ref s = self.sigs[k]
        for t in range(len(s)):
            var v = s[t]
            if v < D:
                if nd == 0:
                    d0 = v
                elif nd == 1:
                    d1 = v
                nd += 1
            else:
                o ^= UInt64(1) << UInt64(v - D)
        self.ndets[k] = nd
        self.det0[k] = d0
        self.det1[k] = d1
        self.obs[k] = o
        if nd == 1 and not _contains(self.singles, d0):
            self.singles.append(d0)

    def load_1q(mut self, b0: List[Int], b1: List[Int]):
        self.nsigs = 4
        self.singles.clear()
        self.sigs[1].clear()
        for x in b0:
            self.sigs[1].append(x)
        self._finish_sig(1)
        self.sigs[2].clear()
        for x in b1:
            self.sigs[2].append(x)
        self._finish_sig(2)
        _xor_sorted_into(b0, b1, self.sigs[3])
        self._finish_sig(3)

    def load_2q(mut self, b0: List[Int], b1: List[Int], b2: List[Int], b3: List[Int]):
        self.nsigs = 16
        self.singles.clear()
        self.sigs[1].clear()
        for x in b0:
            self.sigs[1].append(x)
        self._finish_sig(1)
        self.sigs[2].clear()
        for x in b1:
            self.sigs[2].append(x)
        self._finish_sig(2)
        _xor_sorted_into(b0, b1, self.sigs[3])
        self._finish_sig(3)
        self.sigs[4].clear()
        for x in b2:
            self.sigs[4].append(x)
        self._finish_sig(4)
        for k in range(5, 8):
            _xor_sorted_into(self.sigs[k ^ 4], b2, self._tmp)
            swap(self.sigs[k], self._tmp)
            self._finish_sig(k)
        self.sigs[8].clear()
        for x in b3:
            self.sigs[8].append(x)
        self._finish_sig(8)
        for k in range(9, 16):
            _xor_sorted_into(self.sigs[k ^ 8], b3, self._tmp)
            swap(self.sigs[k], self._tmp)
            self._finish_sig(k)

    def _singles_cover_prefix(mut self, sig_k: Int, idx: Int, nd: Int, target: UInt64) -> Bool:
        if idx == nd:
            return target == 0
        var d = self.sigs[sig_k][idx]
        for k in range(1, self.nsigs):
            if self.ndets[k] == 1 and self.det0[k] == d:
                self.piece_ks.append(k)
                if self._singles_cover_prefix(sig_k, idx + 1, nd, target ^ self.obs[k]):
                    return True
                _ = self.piece_ks.pop()
        return False

    def _singles_cover_rem(mut self, idx: Int, target: UInt64) -> Bool:
        if idx == len(self.rem):
            return target == 0
        var d = self.rem[idx]
        for k in range(1, self.nsigs):
            if self.ndets[k] == 1 and self.det0[k] == d:
                self.piece_ks.append(k)
                if self._singles_cover_rem(idx + 1, target ^ self.obs[k]):
                    return True
                _ = self.piece_ks.pop()
        return False

    def decompose_k(mut self, k: Int):
        """Populate `self.piece_ks` with the graph-like decomposition of combination k."""
        self.piece_ks.clear()
        if not self.decompose or self.ndets[k] <= 1:
            self.piece_ks.append(k)
            return
        var nd = self.ndets[k]
        var obs = self.obs[k]
        var all_single = True
        for i in range(nd):
            if not _contains(self.singles, self.sigs[k][i]):
                all_single = False
                break
        if nd == 2 and not all_single:
            self.piece_ks.append(k)
            return
        if all_single:
            if self._singles_cover_prefix(k, 0, nd, obs):
                return
            self.piece_ks.clear()
            if nd == 2:
                self.piece_ks.append(k)
                return
        # irreducible pair + singles
        for k2 in range(1, self.nsigs):
            if self.ndets[k2] != 2:
                continue
            var a0 = self.det0[k2]
            var a1 = self.det1[k2]
            if _contains(self.singles, a0) and _contains(self.singles, a1):
                continue
            if not (_contains_prefix(self.sigs[k], nd, a0) and _contains_prefix(self.sigs[k], nd, a1)):
                continue
            self.rem.clear()
            var ok = True
            for i in range(nd):
                var d = self.sigs[k][i]
                if d != a0 and d != a1:
                    if not _contains(self.singles, d):
                        ok = False
                        break
                    self.rem.append(d)
            if not ok:
                continue
            self.piece_ks.clear()
            self.piece_ks.append(k2)
            if self._singles_cover_rem(0, obs ^ self.obs[k2]):
                return
        self.piece_ks.clear()
        self.piece_ks.append(k)


def _gauge_error(ids: List[Int], num_detectors: Int, where_: String) -> Error:
    var s = String()
    for i in range(min(len(ids), 8)):
        if ids[i] < num_detectors:
            s += " D" + String(ids[i])
        else:
            s += " L" + String(ids[i] - num_detectors)
    return Error(
        "QM-E703: non-deterministic detectors/observables" + s + " (they anticommute with a "
        + where_ + "). Hint: in noiseless execution every DETECTOR/OBSERVABLE must have a fixed"
        " parity; check the first-round detectors and the logical operator's basis."
    )


def _add_1q(mut acc: _DemAccumulator, mut ch: _ChannelScratch, sx: List[Int], sz: List[Int], qx: Float64, qy: Float64, qz: Float64):
    ch.load_1q(sx, sz)
    if qx > 0:
        ch.decompose_k(1)
        acc.add_channel_pieces(qx, ch)
    if qy > 0:
        ch.decompose_k(3)
        acc.add_channel_pieces(qy, ch)
    if qz > 0:
        ch.decompose_k(2)
        acc.add_channel_pieces(qz, ch)


def detector_error_model(circuit: Circuit, decompose: Bool = True) raises -> DetectorErrorModel:
    """Extract the DEM of a noisy Clifford circuit with DETECTOR/OBSERVABLE annotations.

    `decompose=True` also records Stim-style graph-like decompositions
    (`A B ^ C`), which `MatchingGraph` uses to build the matching graph.
    """
    var prog = FrameProgram(circuit, with_reference=False)
    return detector_error_model_from_program(prog, decompose)


def detector_error_model_from_program(prog: FrameProgram, decompose: Bool = True) raises -> DetectorErrorModel:
    """Extract the DEM from a prebuilt `FrameProgram` (avoids lowering twice)."""
    var D = prog.num_detectors
    var K = prog.num_observables
    if K > 64:
        raise Error("QM-E705: at most 64 logical observables are supported (got " + String(K) + ").")
    var n = prog.num_qubits
    var sx = List[List[Int]](length=n, fill=List[Int]())
    var sz = List[List[Int]](length=n, fill=List[Int]())
    var rec_sens = List[List[Int]](length=max(1, prog.num_measurements), fill=List[Int]())
    var acc = _DemAccumulator(D)
    var ch = _ChannelScratch(D, decompose)
    var xor_buf = List[Int]()
    var corr_whole = List[Int]()
    var by_mask = List[Float64](length=16, fill=0.0)
    var i = len(prog.ops) - 1
    while i >= 0:
        var fo = prog.ops[i]
        i -= 1
        var k = fo.kind
        if k == FrameKind.CX:
            _xor_sorted_into(sx[fo.a], sx[fo.b], xor_buf)
            swap(sx[fo.a], xor_buf)
            _xor_sorted_into(sz[fo.b], sz[fo.a], xor_buf)
            swap(sz[fo.b], xor_buf)
        elif k == FrameKind.H:
            swap(sx[fo.a], sz[fo.a])
        elif k == FrameKind.S:
            _xor_sorted_into(sx[fo.a], sz[fo.a], xor_buf)
            swap(sx[fo.a], xor_buf)
        elif k == FrameKind.SX:
            _xor_sorted_into(sz[fo.a], sx[fo.a], xor_buf)
            swap(sz[fo.a], xor_buf)
        elif k == FrameKind.CZ:
            _xor_sorted_into(sx[fo.a], sz[fo.b], xor_buf)
            swap(sx[fo.a], xor_buf)
            _xor_sorted_into(sx[fo.b], sz[fo.a], xor_buf)
            swap(sx[fo.b], xor_buf)
        elif k == FrameKind.SWAP:
            swap(sx[fo.a], xor_buf)
            swap(sx[fo.b], xor_buf)
            swap(sx[fo.a], xor_buf)
            swap(sz[fo.a], xor_buf)
            swap(sz[fo.b], xor_buf)
            swap(sz[fo.a], xor_buf)
        elif k == FrameKind.M:
            if len(sz[fo.a]) > 0:
                raise _gauge_error(sz[fo.a], D, "Z-basis measurement of qubit " + String(fo.a))
            _xor_sorted_into(sx[fo.a], rec_sens[fo.b], xor_buf)
            swap(sx[fo.a], xor_buf)
        elif k == FrameKind.R:
            if len(sz[fo.a]) > 0:
                raise _gauge_error(sz[fo.a], D, "reset of qubit " + String(fo.a))
            sx[fo.a].clear()
            sz[fo.a].clear()
        elif k == FrameKind.DET:
            for j in range(fo.b):
                _toggle(rec_sens[prog.records[fo.a + j]], fo.c)
        elif k == FrameKind.OBS:
            for j in range(fo.b):
                _toggle(rec_sens[prog.records[fo.a + j]], D + fo.c)
        elif k == FrameKind.FEED:
            if fo.c == 1 or fo.c == 2:
                _xor_sorted_into(rec_sens[fo.a], sx[fo.b], xor_buf)
                swap(rec_sens[fo.a], xor_buf)
            if fo.c >= 2:
                _xor_sorted_into(rec_sens[fo.a], sz[fo.b], xor_buf)
                swap(rec_sens[fo.a], xor_buf)
        elif k == FrameKind.XE:
            acc.add_sig(fo.p, sx[fo.a])
        elif k == FrameKind.ZE:
            acc.add_sig(fo.p, sz[fo.a])
        elif k == FrameKind.YE:
            _add_1q(acc, ch, sx[fo.a], sz[fo.a], 0.0, fo.p, 0.0)
        elif k == FrameKind.DEP1:
            var q = depolarize1_independent(fo.p)
            _add_1q(acc, ch, sx[fo.a], sz[fo.a], q, q, q)
        elif k == FrameKind.PC1:
            var pz = fo.p - fo.px - fo.py
            var qs = pauli_channel_independent(fo.px, fo.py, pz)
            _add_1q(acc, ch, sx[fo.a], sz[fo.a], qs[0], qs[1], qs[2])
        elif k == FrameKind.PC2:
            # disjoint probabilities taken as independent (Stim's approximate_disjoint_errors)
            ch.load_2q(sx[fo.a], sz[fo.a], sx[fo.b], sz[fo.b])
            var prev = 0.0
            for m0 in range(16):
                by_mask[m0] = 0.0
            for j in range(15):
                var pj = prog.table[fo.c + j] - prev
                prev = prog.table[fo.c + j]
                var la = (j + 1) >> 2
                var lb = (j + 1) & 3
                var mask = 0
                if la == 1 or la == 2: mask |= 1
                if la >= 2: mask |= 2
                if lb == 1 or lb == 2: mask |= 4
                if lb >= 2: mask |= 8
                by_mask[mask] = pj
            # outcomes of one channel are disjoint: equal symptoms add
            for m0 in range(1, 16):
                if by_mask[m0] <= 0.0:
                    continue
                var total = by_mask[m0]
                for m1 in range(m0 + 1, 16):
                    if by_mask[m1] > 0.0 and ch.sigs[m0] == ch.sigs[m1]:
                        total += by_mask[m1]
                        by_mask[m1] = 0.0
                ch.decompose_k(m0)
                acc.add_channel_pieces(total, ch)
        elif k == FrameKind.CORR:
            if fo.c != 0:
                raise Error("QM-E733: ELSE_CORRELATED_ERROR has no detector error model: its chance depends on the errors before it. Hint: sample it with the Pauli-frame simulator.")
            corr_whole.clear()
            for j in range(fo.b):
                var q = prog.product[fo.a + 2 * j]
                var l = prog.product[fo.a + 2 * j + 1]
                if l == 1 or l == 2:
                    _xor_sorted_into(corr_whole, sx[q], xor_buf)
                    swap(corr_whole, xor_buf)
                if l >= 2:
                    _xor_sorted_into(corr_whole, sz[q], xor_buf)
                    swap(corr_whole, xor_buf)
            acc.add_sig(fo.p, corr_whole)
        elif k == FrameKind.DEP2:
            var q = depolarize2_independent(fo.p)
            ch.load_2q(sx[fo.a], sz[fo.a], sx[fo.b], sz[fo.b])
            for kk in range(1, 16):
                ch.decompose_k(kk)
                acc.add_channel_pieces(q, ch)
    for q in range(n):
        if len(sz[q]) > 0:
            raise _gauge_error(sz[q], D, "the initial |0> state of qubit " + String(q))
    var dem = DetectorErrorModel(D, K)
    # Deterministic output order: sort by detector list then observables.
    var order = List[Int](capacity=len(acc.errors))
    for j in range(len(acc.errors)):
        order.append(j)
    var errs = List[DemError]()
    swap(errs, acc.errors)

    def less(a: Int, b: Int) {imm errs} -> Bool:
        ref ea = errs[a]
        ref eb = errs[b]
        var m = min(len(ea.dets), len(eb.dets))
        for t in range(m):
            if ea.dets[t] != eb.dets[t]:
                return ea.dets[t] < eb.dets[t]
        if len(ea.dets) != len(eb.dets):
            return len(ea.dets) < len(eb.dets)
        if ea.obs != eb.obs:
            return ea.obs < eb.obs
        if len(ea.comp_dets) != len(eb.comp_dets):
            return len(ea.comp_dets) < len(eb.comp_dets)
        for ci in range(len(ea.comp_dets)):
            ref ca = ea.comp_dets[ci]
            ref cb = eb.comp_dets[ci]
            var cm = min(len(ca), len(cb))
            for t in range(cm):
                if ca[t] != cb[t]:
                    return ca[t] < cb[t]
            if len(ca) != len(cb):
                return len(ca) < len(cb)
            if ea.comp_obs[ci] != eb.comp_obs[ci]:
                return ea.comp_obs[ci] < eb.comp_obs[ci]
        return False

    sort(Span(order), less)
    dem.errors = List[DemError](capacity=len(order))
    for j in order:
        dem.errors.append(errs[j].copy())
    return dem^
