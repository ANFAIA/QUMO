"""Complementary gap: a soft output for matching decoders.

For a syndrome s and a logical observable k, W_c (c = 0, 1) is the smallest total weight of a
set of matching-graph edges whose detectors XOR to s and which flips observable k an odd
(c = 1) or even (c = 0) number of times. The matching decoder returns the class
argmin_c W_c; the complementary gap G = |W1 - W0| (nats, weights log((1-p)/p)) says how much
more likely the best correction of the chosen class is than the best of the other class. This is
the per-observable gap that rule B of Pandey (arXiv:2611.35323) is built from. Rule B itself takes
the minimum over the X and Z parts (G = min(G_X, G_Z)); this module computes one part, and a
caller can form the minimum with two GapDecoders. QUMO has no code-capacity depolarizing model
to run rule B on.

Construction: one extra detector D* (id = num_detectors) is put on every matching-graph edge
that flips observable k, and both W_c come from two exact matchings (sparse blossom) on that
graph, with D* forced to c. Pandey (arXiv:2611.35323, Sec. 2) obtains the class-restricted
weights this way, citing Gidney, Newman, Brooks and Jones, arXiv:2312.04522, and Meister,
Pattison and Preskill, arXiv:2405.07433; Meister et al. describe the complementary gap as a
previously formulated soft-output modification of MWPM. The graph is the one the matching
decoders use (`MatchingGraph(dem)`: merged parallel edges, decomposed hyperedges), with each
boundary edge that flips k redirected to D*, so min(W0, W1) is the weight the plain decoder
finds and argmin is its class whenever the gap is not zero. This stays a matching problem only
if every edge that flips k has one detector (a boundary edge): `gap_dem` refuses an edge
between two detectors that flips k (QM-E742). It also refuses a model with parallel matching-graph
edges that have different observable masks (QM-E742): the matching graph keeps only the likelier
one, so the class-restricted weights would be wrong. QUMO's memory circuits with
`detector_error_model(circuit, decompose=True)` satisfy both; their `decompose=False` models do
not.

Conventions: weights are those of sparse blossom (2^24 levels), so W_c is exact for the
discretised weights and within about n_edges * 0.5 / weight_scale() nats of the real-valued
optimum. A class with no edge set (D* parity cannot be met) has W_c = +inf and integer weight
-1. If both classes are impossible (a defect in a component without boundary), the result has
obs = 0, W0 = W1 = +inf and gap 0. On a tie (W0 == W1 in integer units) the decision is class 0.
Undetectable mechanisms (no detector) are skipped, as the matching graph skips them.

`postselection_curve(scores, fail, alphas)`: accept the fraction alpha of shots with the highest
score and return the mean of `fail` over the accepted shots; shots tied at the cut are accepted
fractionally (exact expectation over random tie-breaking), as in Pandey's paper. `fail` may be
0/1 outcomes or failure probabilities.

Pandey reports that under depolarizing code-capacity noise the gap ranking is far from the
optimal (maximum-likelihood) ranking: at d = 11, p = 0.05, alpha = 0.5 the accepted failure is
about 1300 times the optimum (preprint v1, unreproduced). QUMO does not have that model; see
docs/reference/qec.md.

Error codes: QM-E742 (observable not in the model or flipped by no edge, an edge between two
detectors that flips it, conflicting parallel edges, bad postselection_curve input).
"""

from std.math import inf, isnan

from qumo.qec.dem import DetectorErrorModel, DemError
from qumo.qec.decoders import Decoder, MatchingGraph
from qumo.qec.sparse_blossom import SparseBlossomDecoder


@fieldwise_init
struct GapResult(ImplicitlyCopyable, Writable):
    """Class-restricted matching weights of one syndrome for one observable."""

    var obs: UInt64  # predicted observable mask of the chosen class (bit k = the class)
    var w0: Float64  # W0 in nats (+inf: no edge set of class 0)
    var w1: Float64  # W1 in nats (+inf: no edge set of class 1)
    var gap: Float64  # |W1 - W0| in nats (+inf if one class is impossible, 0 if both)
    var iw0: Int  # W0 in sparse-blossom integer units (-1: impossible)
    var iw1: Int  # W1 in integer units (-1: impossible)

    def write_to(self, mut w: Some[Writer]):
        w.write("GapResult(obs=", self.obs, ", w0=", self.w0, ", w1=", self.w1, ", gap=", self.gap, ")")


def gap_dem(dem: DetectorErrorModel, observable: Int = 0) raises -> DetectorErrorModel:
    """The matching graph of `dem` as a model with one more detector, D* = dem.num_detectors,
    on every edge that flips `observable`. One plain mechanism per edge of MatchingGraph(dem),
    with that edge's (merged) probability and observable mask, so MatchingGraph of the result
    has the same edges and weights. Raises QM-E742 if `observable` is not in the model, if an
    edge between two detectors flips it, if no edge flips it, or if the model has parallel
    matching-graph edges with different observable masks (the matching graph would keep only the
    likelier one)."""
    if observable < 0 or observable >= dem.num_observables or observable >= 64:
        raise Error(
            "QM-E742: gap_dem: observable " + String(observable) + " is not in the model (it has "
            + String(dem.num_observables) + " observables). Hint: pass 0 <= observable < num_observables."
        )
    var g = MatchingGraph(dem)
    if g.num_conflicts > 0:
        raise Error(
            "QM-E742: gap_dem: the model has " + String(g.num_conflicts)
            + " parallel matching-graph edges with different observable masks; the matching graph keeps"
            + " only the likelier one, so the class-restricted weights would be wrong."
            + " Hint: merge or remove the conflicting mechanisms; QUMO's memory circuits with"
            + " decompose=True have none."
        )
    var D = dem.num_detectors
    var bit = UInt64(1) << UInt64(observable)
    var out = DetectorErrorModel(D + 1, dem.num_observables)
    var flips = 0
    for e in range(g.num_edges()):
        var hit = (g.eobs[e] & bit) != 0
        var dets = List[Int]()
        dets.append(g.eu[e])
        if g.ev[e] != g.boundary:
            if hit:
                raise Error(
                    "QM-E742: gap_dem: the matching-graph edge D" + String(g.eu[e]) + " D" + String(g.ev[e])
                    + " flips observable " + String(observable)
                    + "; with the extra detector it would flip three detectors, so the class-restricted"
                    + " problem is not a matching. Hint: build the model with detector_error_model(circuit,"
                    + " decompose=True), or use an observable that only boundary edges (one detector) flip."
                )
            dets.append(g.ev[e])
        elif hit:
            dets.append(D)
            flips += 1
        out.errors.append(DemError(g.ep[e], dets^, g.eobs[e]))
    if flips == 0:
        raise Error(
            "QM-E742: gap_dem: no edge of the matching graph flips observable " + String(observable)
            + ", so its two classes cannot be told apart. Hint: check the model's observables"
            + " (an undetectable mechanism is not an edge)."
        )
    return out^


struct GapDecoder(Decoder):
    """Two sparse-blossom matchings per syndrome on `gap_dem(dem, observable)`.

    `decode_gap(fired)` returns the class-restricted weights and the gap; `decode(fired)`
    (trait `Decoder`) returns the chosen class's observable mask, so the decoder also runs in
    `decode_samples`. Copies share the immutable integer graph.

    Detector ids: an id outside [0, num_detectors) is skipped and counted in `ignored`. A
    repeated in-range id is skipped, not XORed, as in SparseBlossomDecoder, so
    `decode_gap([0, 0])` equals `decode_gap([0])`; `ignored` counts out-of-range ids only."""

    var dec: SparseBlossomDecoder
    var observable: Int
    var num_detectors: Int  # of the original model; D* has this id
    var ignored: Int  # ids outside [0, num_detectors) skipped (cumulative)
    var buf: List[Int]

    def __init__(out self, dem: DetectorErrorModel, observable: Int = 0) raises:
        var gd = gap_dem(dem, observable)
        self.dec = SparseBlossomDecoder(MatchingGraph(gd))
        self.observable = observable
        self.num_detectors = dem.num_detectors
        self.ignored = 0
        self.buf = List[Int]()

    def name(self) -> String:
        return "gap_matching"

    def weight_scale(self) -> Float64:
        """Integer units per nat before doubling (as SparseBlossomDecoder.weight_scale)."""
        return self.dec.weight_scale()

    def decode_gap(mut self, fired: List[Int]) -> GapResult:
        self.buf.clear()
        for d in fired:
            if d >= 0 and d < self.num_detectors:
                self.buf.append(d)
            else:
                self.ignored += 1
        var f0 = self.dec.failures
        var o0 = self.dec.decode(self.buf)
        var iw0 = self.dec.last_weight()
        if self.dec.failures != f0:
            iw0 = -1
        self.buf.append(self.num_detectors)  # force D* = 1
        var f1 = self.dec.failures
        var o1 = self.dec.decode(self.buf)
        var iw1 = self.dec.last_weight()
        if self.dec.failures != f1:
            iw1 = -1
        var two_c = 2.0 * self.dec.weight_scale()
        var big = inf[DType.float64]()
        var w0 = big if iw0 < 0 else Float64(iw0) / two_c
        var w1 = big if iw1 < 0 else Float64(iw1) / two_c
        if iw0 < 0 and iw1 < 0:
            return GapResult(UInt64(0), big, big, 0.0, -1, -1)
        if iw1 < 0:
            return GapResult(o0, w0, big, big, iw0, -1)
        if iw0 < 0:
            return GapResult(o1, big, w1, big, -1, iw1)
        var gap = Float64(abs(iw1 - iw0)) / two_c
        if iw0 <= iw1:
            return GapResult(o0, w0, w1, gap, iw0, iw1)
        return GapResult(o1, w0, w1, gap, iw0, iw1)

    def decode(mut self, fired: List[Int]) -> UInt64:
        return self.decode_gap(fired).obs


def postselection_curve(scores: List[Float64], fail: List[Float64], alphas: List[Float64]) raises -> List[Float64]:
    """Mean of `fail` over the fraction alpha of shots with the highest `score`, for each alpha.
    Shots tied at the cut are accepted fractionally (exact expectation over tie-breaking).
    Scores may be +inf; `fail` is a 0/1 outcome or a probability in [0, 1]."""
    var n = len(scores)
    if n == 0 or len(fail) != n:
        raise Error(
            "QM-E742: postselection_curve needs at least one shot and one failure value per score (got "
            + String(n) + " scores and " + String(len(fail)) + " failure values). Hint: pass lists of equal, nonzero length."
        )
    for i in range(n):
        if isnan(scores[i]):
            raise Error("QM-E742: postselection_curve: score " + String(i) + " is NaN. Hint: use +inf for a shot whose other class is impossible.")
        if isnan(fail[i]) or fail[i] < 0.0 or fail[i] > 1.0:
            raise Error("QM-E742: postselection_curve: failure value " + String(i) + " is " + String(fail[i]) + ", outside [0, 1]. Hint: pass 0/1 outcomes or failure probabilities.")
    for a in alphas:
        if isnan(a) or a <= 0.0 or a > 1.0:
            raise Error("QM-E742: postselection_curve: acceptance fraction " + String(a) + " is outside (0, 1]. Hint: 0 < alpha <= 1; alpha = 1 keeps every shot.")
    var order = List[Int](capacity=n)
    for i in range(n):
        order.append(i)

    def higher(a: Int, b: Int) {imm scores} -> Bool:
        return scores[a] > scores[b]

    sort(Span(order), higher)
    # tie groups in decreasing score: start offsets and cumulative failure sums
    var start = List[Int]()
    var fsum = List[Float64]()
    var pref_f = List[Float64]()
    pref_f.append(0.0)
    var i = 0
    while i < n:
        var s = scores[order[i]]
        var j = i
        var acc = 0.0
        while j < n and scores[order[j]] == s:
            acc += fail[order[j]]
            j += 1
        start.append(i)
        fsum.append(acc)
        pref_f.append(pref_f[len(pref_f) - 1] + acc)
        i = j
    start.append(n)
    var ng = len(fsum)
    var out = List[Float64](capacity=len(alphas))
    for a in alphas:
        var m = a * Float64(n)
        # Binary search for the first group g with start[g + 1] > m (equivalently largest g with start[g] <= m).
        var lo = 0
        var hi = ng
        while lo < hi:
            var mid = (lo + hi) >> 1
            if Float64(start[mid + 1]) <= m:
                lo = mid + 1
            else:
                hi = mid
        var tot = pref_f[lo]
        if lo < ng:
            var taken = Float64(start[lo])
            var size = Float64(start[lo + 1] - start[lo])
            tot += (m - taken) / size * fsum[lo]
        out.append(tot / m)
    return out^
