"""Sliding-window decoding over any `Decoder`.

A memory experiment of thousands of rounds cannot wait for its last round: a
window of W rounds is decoded, only the corrections of its first C rounds (the
commit region) are kept, and the next window starts C rounds later, with the
syndrome changed by what was committed (Dennis et al., quant-ph/0110143; the
rule (rounds - window) % step == 0 is cudaq-qec's).

The `Decoder` trait returns only an observable mask, which says nothing about
which edges a decoder chose, so the window asks it through that mask. Each
window gets its own detector error model in which an error of the commit region
also flips one *virtual observable* per detector it touches after that region.
The mask then is exactly the part of the correction that crosses into the future.
With more such detectors than free mask bits, a window has several decoders, one
per chunk of virtual observables, all fed the same syndrome; this relies on the
decoder being deterministic, as every QUMO decoder is.

window >= rounds is the plain decoder on the plain model.
"""

from std.collections import Dict
from qumo.qec.dem import DetectorErrorModel, DemError
from qumo.qec.decoders import Decoder, MatchingGraph, graphlike_dem


@fieldwise_init
struct _Window(Copyable):
    var first: Int  # first of the window's entries in plan.decoders
    var chunks: Int
    var detectors: List[Int]  # local detector index -> global
    var future: List[Int]  # virtual observable index -> global detector
    var per_chunk: Int


@fieldwise_init
struct WindowPlan(Copyable):
    """Sub-models to build decoders from: one per window chunk, in order."""

    var dems: List[DetectorErrorModel]
    var windows: List[_Window]
    var num_detectors: Int
    var num_observables: Int


def detector_rounds(dem: DetectorErrorModel) raises -> List[Int]:
    """Round of each detector, from the t coordinate of the model."""
    if len(dem.detector_coords) < 3 * dem.num_detectors:
        raise Error("QM-E736: this detector error model has no detector coordinates. Hint: pass the round of each detector to plan_windows.")
    var out = List[Int](capacity=dem.num_detectors)
    for d in range(dem.num_detectors):
        out.append(Int(dem.detector_coords[3 * d + 2]))
    return out^


def _graph_pieces(dem: DetectorErrorModel) -> List[DemError]:
    """Every error as graph-like pieces of at most two detectors."""
    var out = List[DemError]()
    var g = graphlike_dem(dem)
    for e in g.errors:
        if len(e.comp_dets) > 1:
            for c in range(len(e.comp_dets)):
                out.append(DemError(e.p, e.comp_dets[c].copy(), e.comp_obs[c]))
        elif len(e.comp_dets) == 1 or len(e.dets) <= 2:
            out.append(DemError(e.p, e.dets.copy(), e.obs))
    return out^


def plan_windows(dem: DetectorErrorModel, rounds_of: List[Int], window: Int, step: Int) raises -> WindowPlan:
    """Split `dem` into overlapping windows; `rounds_of[d]` is the round of detector d."""
    if len(rounds_of) != dem.num_detectors:
        raise Error("QM-E736: rounds_of has " + String(len(rounds_of)) + " entries for " + String(dem.num_detectors) + " detectors. Hint: one round per detector.")
    var rounds = 0
    for r in rounds_of:
        if r < 0:
            raise Error("QM-E736: negative detector round " + String(r) + ". Hint: detector rounds must be non-negative.")
        rounds = max(rounds, r + 1)
    if step <= 0 or window < step or (window < rounds and (rounds - window) % step != 0):
        raise Error("QM-E736: window " + String(window) + ", step " + String(step) + " for " + String(rounds) + " rounds. Hint: 0 < step <= window, and (rounds - window) % step == 0 when window < rounds.")
    var plan = WindowPlan(List[DetectorErrorModel](), List[_Window](), dem.num_detectors, dem.num_observables)
    if window >= rounds:
        var w = _Window(0, 1, List[Int](), List[Int](), 0)
        plan.dems.append(dem.copy())
        plan.windows.append(w^)
        return plan^
    var pieces = _graph_pieces(dem)
    var K = dem.num_observables
    var free = 64 - K
    if free <= 0:
        raise Error("QM-E736: no observable bits left for the window state (" + String(K) + " observables). Hint: decode with at most 63 observables.")
    # Bucket pieces by their minimum detector round once in O(|E|), so each window
    # only visits pieces with min_round in [start, stop) (O(R * d^2) instead of O(R^2 * d^2)).
    var by_round = List[List[Int]](capacity=rounds)
    for _ in range(rounds):
        by_round.append(List[Int]())
    for pi in range(len(pieces)):
        ref e = pieces[pi]
        if len(e.dets) == 0:
            continue
        var mr = rounds_of[e.dets[0]]
        for j in range(1, len(e.dets)):
            var r = rounds_of[e.dets[j]]
            if r < mr:
                mr = r
        if mr >= 0 and mr < rounds:
            by_round[mr].append(pi)
    var dets_by_round = List[List[Int]](capacity=rounds)
    for _ in range(rounds):
        dets_by_round.append(List[Int]())
    for d in range(dem.num_detectors):
        var r = rounds_of[d]
        if r >= 0 and r < rounds:
            dets_by_round[r].append(d)
    var local = List[Int](length=dem.num_detectors, fill=-1)
    var future_index = List[Int](length=dem.num_detectors, fill=-1)
    var commit_pis = List[Int]()
    var win_pis = List[Int]()
    var start = 0
    while True:
        var last = start + window >= rounds
        var commit_end = rounds if last else start + step
        var stop = rounds if last else start + window
        # local detectors (in ascending detector-id order within [start, stop))
        var w = _Window(len(plan.dems), 1, List[Int](), List[Int](), free)
        for r in range(start, stop):
            for d in dets_by_round[r]:
                w.detectors.append(d)
        sort(w.detectors)
        for idx in range(len(w.detectors)):
            local[w.detectors[idx]] = idx
        # Gather piece indices from round buckets and sort to preserve exact piece order
        # (bit-exact w.future, sub.errors, and MatchingGraph tie-breaking).
        commit_pis.clear()
        for r in range(start, commit_end):
            for pi in by_round[r]:
                commit_pis.append(pi)
        sort(commit_pis)
        win_pis.clear()
        for pi in commit_pis:
            win_pis.append(pi)
        for r in range(commit_end, stop):
            for pi in by_round[r]:
                win_pis.append(pi)
        sort(win_pis)
        # virtual observables: detectors after the commit region touched by a committed error
        for pi in commit_pis:
            ref e = pieces[pi]
            for d in e.dets:
                if rounds_of[d] >= commit_end and future_index[d] < 0:
                    future_index[d] = len(w.future)
                    w.future.append(d)
        w.chunks = max(1, (len(w.future) + free - 1) // free)
        # Use one uniform observable count across all chunks of this window so every
        # chunk decoder (e.g. MwpmDecoder APSP vs Dijkstra) picks the same matching.
        var sub_obs = min(64, K + len(w.future)) if len(w.future) > 0 else K
        for chunk in range(w.chunks):
            var sub = DetectorErrorModel(len(w.detectors), sub_obs)
            for pi in win_pis:
                ref e = pieces[pi]
                var dets = List[Int]()
                var committed = False
                for d in e.dets:
                    var at = local[d]
                    if at >= 0:
                        dets.append(at)
                        if rounds_of[d] < commit_end:
                            committed = True
                if len(dets) == 0:
                    continue
                var obs = e.obs if committed else UInt64(0)
                if committed:
                    for d in e.dets:
                        var f = future_index[d]
                        if f >= 0 and f // free == chunk:
                            obs |= UInt64(1) << UInt64(K + f % free)
                sub.errors.append(DemError(e.p, dets^, obs))
            plan.dems.append(sub^)
        for d in w.detectors:
            local[d] = -1
        for d in w.future:
            future_index[d] = -1
        plan.windows.append(w^)
        if last:
            break
        start += step
    return plan^


struct SlidingWindowDecoder[D: Decoder](Decoder):
    """`decoders[i]` must be built from `plan.dems[i]`."""

    var plan: WindowPlan
    var decoders: List[Self.D]
    var syndrome: List[Bool]
    var fired_list: List[Int]

    def __init__(out self, var plan: WindowPlan, var decoders: List[Self.D]) raises:
        if len(decoders) != len(plan.dems):
            raise Error("QM-E736: " + String(len(decoders)) + " decoders for " + String(len(plan.dems)) + " window models. Hint: build one decoder per entry of plan.dems.")
        self.syndrome = List[Bool](length=plan.num_detectors, fill=False)
        self.plan = plan^
        self.decoders = decoders^
        self.fired_list = List[Int]()

    def name(self) -> String:
        return "sliding_window"

    def decode(mut self, fired: List[Int]) -> UInt64:
        if len(self.plan.windows) == 1 and len(self.plan.windows[0].detectors) == 0:
            return self.decoders[0].decode(fired)
        var nd = len(self.syndrome)
        for d in fired:
            if d >= 0 and d < nd:
                self.syndrome[d] = True
        var K = self.plan.num_observables
        var logical_mask = (UInt64(1) << UInt64(K)) - 1 if K < 64 else ~UInt64(0)
        var out = UInt64(0)
        for wi in range(len(self.plan.windows)):
            self.fired_list.clear()
            ref w = self.plan.windows[wi]
            for i in range(len(w.detectors)):
                if self.syndrome[w.detectors[i]]:
                    self.fired_list.append(i)
            for chunk in range(w.chunks):
                var mask = self.decoders[w.first + chunk].decode(self.fired_list)
                if chunk == 0:
                    out ^= mask & logical_mask
                var bits = mask >> UInt64(K)
                var i = 0
                while bits != 0:
                    if (bits & 1) != 0:
                        var d = w.future[chunk * w.per_chunk + i]
                        self.syndrome[d] = not self.syndrome[d]
                    bits >>= 1
                    i += 1
        for d in fired:
            if d >= 0 and d < nd:
                self.syndrome[d] = False
        for w in self.plan.windows:
            for d in w.detectors:
                self.syndrome[d] = False
            for d in w.future:
                self.syndrome[d] = False
        return out
