"""Shot-based expectation values of a PauliSum: the ONE implementation.

<H> from shots = for each qubit-wise-commuting (QWC) group of H (`PauliSum.group_qwc`):
rotate every qubit into the group's basis (X -> H, Y -> Sdg H), measure all qubits,
and read every term of the group from the SAME shots. The value of a group is the
mean of the per-shot weighted sum of its terms and its variance is the variance of
that sum, so the covariance between terms is counted (Z0 - Z1 on a Bell pair is 0
on every shot: standard error 0, not sqrt(2 / shots)).

Layers, lowest first:
  * `qwc_setting`        the measured circuit of one group (optional X twirl mask);
  * `qwc_moments`        sum and sum of squares of a per-shot weighted parity sum;
  * `qwc_group_stats`    (mean, variance of the mean) of one group;
  * `qwc_estimate`       all groups through a `run(circuit, shots, seed)` closure;
  * `shots_for_precision` shots per setting for a target standard error;
  * `qwc_hits`           the terms each setting diagonalises (a superset of its group);
  * `allocate_shots`     unequal shots over the settings that minimise the bound of
                         arXiv:2612.17178 (Theorem 1), with its optimality certificate;
  * `qwc_estimate_pooled` every term read from EVERY setting that hits it, with a `ShotPlan`.

Callers: `qumo.exec.primitives.run_estimator` (precision > 0),
`qumo.algorithms.mitigation` (`sampled_expectation`, `noisy_expectation`, so ZNE, and
`trex_expectation`). The module imports only `qumo.ir` and `SampleResult`: the
sampler is the caller's closure, so noise models, GPUs and devices plug in above.
`allocate_shots` and `qwc_estimate_pooled` are opt-in: no library caller uses them, so
`qwc_estimate` and its callers are unchanged.
"""

from std.math import sqrt, ceil, floor, isinf, isnan

from qumo.ir.circuit import Circuit
from qumo.ir.gates import Op
from qumo.ir.pauli import PauliSum, PauliTerm
from qumo.sim.runner import SampleResult

comptime MAX_ESTIMATOR_SHOTS = 10_000_000
comptime QWC_GROUP_SEED_STRIDE = 1000003  # group gi is sampled with seed + gi * stride


@always_inline
def pop_parity(x: Int) -> Bool:
    var v = x
    var p = 0
    while v != 0:
        v &= v - 1
        p ^= 1
    return p == 1


def qwc_setting(circuit: Circuit, h: PauliSum, grp: List[Int], mut base: Int, flip: UInt64 = 0) -> Circuit:
    """The circuit that measures one QWC group of `h`: the basis rotation, then every
    qubit q into clbit `base + q`. A circuit whose measurements are all terminal
    loses them (base = 0). A dynamic one (reset, mid-circuit measurement, classical
    control) keeps every operation and gets the new bits after its own.
    `flip` puts an X on its qubits between the rotation and the measurement (the
    readout twirl of T-REX); read the shots back with the same `flip`."""
    var n = circuit.num_qubits
    var gx: UInt64 = 0
    var gy: UInt64 = 0
    for ti in grp:
        gx |= h.terms[ti].x
        gy |= h.terms[ti].x & h.terms[ti].z  # Y marker
    var m: Circuit
    if circuit.is_dynamic():
        m = circuit.copy()
        base = circuit.num_clbits
    else:
        m = circuit.empty_like()
        for g in circuit.ops:
            if g.kind != Op.MEASURE:
                m.append(g)
        m.num_clbits = 0
        base = 0
    for q in range(n):
        var b = UInt64(1) << UInt64(q)
        if (gx & b) != 0:
            if (gy & b) != 0:
                m.sdg(q)
            m.h(q)
    if flip != 0:
        for q in range(n):
            if (flip & (UInt64(1) << UInt64(q))) != 0:
                m.x(q)
    for q in range(n):
        m.measure(q, base + q)
    return m^


def qwc_moments(res: SampleResult, supports: List[Int], weights: List[Float64], base: Int, flip: Int,
                mut s1: Float64, mut s2: Float64):
    """Add to (s1, s2) the sum and the sum of squares, over the shots of `res`, of
    v = sum_k weights[k] * (-1)^parity(bits & supports[k]), where bits are the
    setting's clbits (from `base`), flipped back through `flip`."""
    for o in res.memory:
        var bits = (o >> base) ^ flip
        var v = 0.0
        for k in range(len(supports)):
            v += -weights[k] if pop_parity(bits & supports[k]) else weights[k]
        s1 += v
        s2 += v * v


def moments_variance_of_mean(s1: Float64, s2: Float64, shots: Int) -> Float64:
    """Variance of the mean of `shots` values with sum s1 and sum of squares s2."""
    var mean = s1 / Float64(shots)
    var var1 = max(0.0, s2 / Float64(shots) - mean * mean)
    return var1 / Float64(shots)


def qwc_group_stats(res: SampleResult, h: PauliSum, grp: List[Int], base: Int) -> Tuple[Float64, Float64]:
    """(mean, variance of the mean) of sum_t coeff_t <P_t> over the group's non-identity
    terms. All terms are read from the SAME shots, so the variance is that of the
    per-shot weighted sum, not the sum of the per-term variances: they are correlated
    (Z0 - Z1 on a Bell pair is 0 on every shot)."""
    var shots = len(res.memory)
    var supports = List[Int]()
    var weights = List[Float64]()
    for ti in grp:
        var t = h.terms[ti]
        var support = Int(t.x | t.z)
        if support == 0:
            continue
        supports.append(support)
        weights.append(t.coeff)
    var s1 = 0.0
    var s2 = 0.0
    qwc_moments(res, supports, weights, base, 0, s1, s2)
    return (s1 / Float64(shots), moments_variance_of_mean(s1, s2, shots))


def qwc_estimate[S: def(Circuit, Int, UInt64) raises -> SampleResult](
    run: S, circuit: Circuit, h: PauliSum, shots: Int, seed: UInt64
) raises -> Tuple[Float64, Float64]:
    """(<h>, standard error): one measurement setting per QWC group of `h`, each
    sampled by `run(setting, shots, seed + gi * QWC_GROUP_SEED_STRIDE)`. `run` is the
    real sampler of the caller (parameters bound, noise model applied, a device...),
    so reset, noise and mid-circuit measurement count. Identity terms add their
    coefficient and cost no shots."""
    var groups = h.group_qwc()
    var ev = 0.0
    var var_total = 0.0
    for gi in range(len(groups)):
        ref g = groups[gi]
        var has_support = False
        for ti in g:
            var t = h.terms[ti]
            if (t.x | t.z) == 0:
                ev += t.coeff
            else:
                has_support = True
        if not has_support:
            continue
        var base = 0
        var m = qwc_setting(circuit, h, g, base)
        var res = run(m, shots, seed + UInt64(gi) * QWC_GROUP_SEED_STRIDE)
        var st = qwc_group_stats(res, h, g, base)
        ev += st[0]
        var_total += st[1]
    return (ev, sqrt(var_total))


def shots_for_precision(observables: List[PauliSum], precision: Float64) raises -> Int:
    """Shots per measurement setting so that every observable's standard error is at
    most `precision`. A group's per-shot value is bounded by L = sum |coeff| of its
    non-identity terms, so its variance is at most L^2 / shots, and the observable's
    standard error is at most sqrt(sum_g L_g^2 / shots). Hence
    shots = ceil(max over observables of sum_g L_g^2 / precision^2) (at least 1).
    It is a bound, the reported std is usually smaller. QM-E913 past
    MAX_ESTIMATOR_SHOTS."""
    if not (precision > 0.0 and precision < Float64.MAX):
        raise Error("QM-E913: argument 'precision' = " + String(precision) + " is out of range. Hint: pass a finite standard error > 0, or 0 for the exact value.")
    var worst = 0.0
    for o in range(len(observables)):
        var groups = observables[o].group_qwc()
        var total = 0.0
        for gi in range(len(groups)):
            var l1 = 0.0
            for ti in groups[gi]:
                var t = observables[o].terms[ti]
                if (t.x | t.z) != 0:
                    l1 += abs(t.coeff)
            total += l1 * l1
        worst = max(worst, total)
    var need = ceil(worst / (precision * precision))
    if need > Float64(MAX_ESTIMATOR_SHOTS):
        raise Error("QM-E913: precision " + String(precision) + " needs " + String(need) + " shots per setting for these observables (limit " + String(MAX_ESTIMATOR_SHOTS) + "). Hint: raise precision, scale the observable down, or use precision=0 for the exact value.")
    return max(1, Int(need))


# ---------------------------------------------------------------------------
# Pooled read-out and shot allocation (arXiv:2612.17178, depth-0 settings only)
# ---------------------------------------------------------------------------


def _e913(msg: String) raises:
    raise Error("QM-E913: " + msg)


def qwc_hits(h: PauliSum, groups: List[List[Int]]) -> List[List[Int]]:
    """Term indices each setting of `groups` diagonalises (non-identity terms only, increasing
    order). A superset of the group: a setting also reads terms of other groups that match
    its basis."""
    var out = List[List[Int]]()
    for ref g in groups:
        var gx: UInt64 = 0
        var gy: UInt64 = 0
        for ti in g:
            gx |= h.terms[ti].x
            gy |= h.terms[ti].x & h.terms[ti].z  # Y marker
        # The setting measures X where gx and not gy, Y where gx and gy, Z elsewhere.
        var basis = PauliTerm(0.0, gx, gy | ~gx)
        var hit = List[Int]()
        for i in range(len(h.terms)):
            var t = h.terms[i]
            if (t.x | t.z) != 0 and basis.qubit_wise_commutes(t):
                hit.append(i)
        out.append(hit^)
    return out^


def term_shots(h: PauliSum, hits: List[List[Int]], shots: List[Int]) -> List[Int]:
    """N_P of Eq. 1: shots whose setting hits term P."""
    var n = List[Int](length=len(h.terms), fill=0)
    for j in range(len(hits)):
        for i in hits[j]:
            n[i] += shots[j]
    return n^


def pooled_bound(h: PauliSum, hits: List[List[Int]], shots: List[Int]) raises -> Float64:
    """sigma = sum_P |c_P| / sqrt(N_P) (arXiv:2612.17178, Theorem 1): Var(estimate) <= sigma^2
    for any state. Pass the groups themselves as `hits` to get the bound of today's partition
    read-out (`qwc_estimate`)."""
    if len(shots) != len(hits):
        _e913("shots has " + String(len(shots)) + " entries for " + String(len(hits)) + " settings. Hint: pass one shot count per setting.")
    for j in range(len(shots)):
        if shots[j] < 0:
            _e913("shots[" + String(j) + "] = " + String(shots[j]) + " is negative. Hint: pass shot counts >= 0.")
    var n = term_shots(h, hits, shots)
    var sigma = 0.0
    for i in range(len(h.terms)):
        var t = h.terms[i]
        if (t.x | t.z) == 0 or t.coeff == 0.0:
            continue
        if n[i] == 0:
            _e913("term " + String(i) + " is hit by no shot, so the schedule does not cover the operator. Hint: give a shot to a setting that hits it.")
        sigma += abs(t.coeff) / sqrt(Float64(n[i]))
    return sigma


@fieldwise_init
struct ShotPlan(Copyable, Movable, Writable):
    var groups: List[List[Int]]  # the settings (copy of the groups given)
    var hits: List[List[Int]]  # qwc_hits(h, groups)
    var fractions: List[Float64]  # q_j, sum 1 over settings with hits (0 elsewhere)
    var shots: List[Int]  # m_j after QUMO's rounding; sum = total_shots
    var total_shots: Int
    var f: Float64  # f(eta) at `fractions` (Eq. 3)
    var s_max: Float64  # max_j score_j at `fractions` (Eq. 4); 1 at the optimum
    var continuous_bound: Float64  # f / sqrt(total_shots)
    var lower: Float64  # f / sqrt(s_max) / sqrt(total_shots) (Eq. 5): no allocation over these settings has a smaller sigma
    var bound: Float64  # Theorem 1 sigma at the integer shots (pooled_bound)
    var iterations: Int  # number of Eq. B2 updates applied
    var converged: Bool  # s_max - 1 <= tol
    var objective: List[Float64]  # f before each update, then the final f (Theorem S3: non-increasing)

    def write_to(self, mut w: Some[Writer]):
        w.write("ShotPlan(settings=", len(self.shots), ", total_shots=", self.total_shots,
                ", bound=", self.bound, ", lower=", self.lower, ", s_max=", self.s_max,
                ", iterations=", self.iterations, ", converged=", self.converged, ")")


def _alloc_stats(a: List[Float64], hits: List[List[Int]], q: List[Float64], mut scores: List[Float64]) -> Tuple[Float64, Float64]:
    """(f, s_max) of Eqs. 3-4 at fractions `q`; fills `scores` (score_j of every setting)."""
    var eta = List[Float64](length=len(a), fill=0.0)
    for j in range(len(hits)):
        for i in hits[j]:
            eta[i] += q[j]
    var f = 0.0
    var l = List[Float64](length=len(a), fill=0.0)
    for i in range(len(a)):
        if a[i] > 0.0:
            f += a[i] / sqrt(eta[i])
            l[i] = a[i] / (2.0 * eta[i] * sqrt(eta[i]))
    var den = 0.0
    for i in range(len(a)):
        den += eta[i] * l[i]
    var s_max = 0.0
    for j in range(len(hits)):
        var num = 0.0
        for i in hits[j]:
            num += l[i]
        scores[j] = num / den
        if q[j] > 0.0 and scores[j] > s_max:
            s_max = scores[j]
    return (f, s_max)


def allocate_shots(h: PauliSum, groups: List[List[Int]], total_shots: Int, max_iter: Int = 10000, tol: Float64 = 1e-10) raises -> ShotPlan:
    """Minimises sigma of Theorem 1 of arXiv:2612.17178 over the given product-basis settings,
    with the update of End Matter B Eq. B2 from equal fractions. Stops when s_max - 1 <= tol
    (Theorem 2: s_max = 1 iff optimal) or after max_iter updates. `lower` is the certificate of
    Eq. 5 and holds whether or not it converged. The integer rounding is QUMO's rule (one shot
    reserved for every setting that is the only cover of some term, the rest by largest
    remainder, ties to the lower index), not the paper's. The bound minimised is state-independent
    and conservative (it is not the variance)."""
    if total_shots < 1 or total_shots > MAX_ESTIMATOR_SHOTS:
        _e913("argument 'total_shots' = " + String(total_shots) + " is out of range. Hint: pass 1 <= total_shots <= " + String(MAX_ESTIMATOR_SHOTS) + ".")
    if max_iter < 0:
        _e913("argument 'max_iter' = " + String(max_iter) + " is out of range. Hint: pass max_iter >= 0.")
    if isnan(tol) or isinf(tol) or tol <= 0.0:
        _e913("argument 'tol' = " + String(tol) + " is out of range. Hint: pass a finite tol > 0.")
    var nterms = len(h.terms)
    for g in groups:
        for i in g:
            if i < 0 or i >= nterms:
                _e913("term index " + String(i) + " is out of range for an operator of " + String(nterms) + " terms. Hint: pass h.group_qwc() or groups of term indices of h.")
    var hits = qwc_hits(h, groups)
    var a = List[Float64](length=nterms, fill=0.0)
    for i in range(nterms):
        var t = h.terms[i]
        if (t.x | t.z) != 0:
            a[i] = abs(t.coeff)
    var nsettings = len(groups)
    var active = List[Bool](length=nsettings, fill=False)
    var cover_count = List[Int](length=nterms, fill=0)
    var last_cover = List[Int](length=nterms, fill=-1)
    var num_active = 0
    for j in range(nsettings):
        var mass = 0.0
        for i in hits[j]:
            mass += a[i]
        if mass > 0.0:
            active[j] = True
            num_active += 1
            for i in hits[j]:
                if a[i] > 0.0:
                    cover_count[i] += 1
                    last_cover[i] = j
    for i in range(nterms):
        if a[i] > 0.0 and cover_count[i] == 0:
            _e913("term " + String(i) + " (" + String(h.terms[i]) + ") is measured by none of the settings. Hint: add a group that contains it (h.group_qwc() covers every term).")
    if num_active == 0:
        # identity or all-zero operator: nothing to measure. The shots still sum to total_shots,
        # so they all go to setting 0 (the estimator then returns the identity part, sampled once).
        if nsettings == 0:
            _e913("groups is empty, so total_shots = " + String(total_shots) + " has no setting to go to. Hint: pass h.group_qwc(), which holds the identity.")
        var zero_obj = List[Float64]()
        zero_obj.append(0.0)
        var zero_shots = List[Int](length=nsettings, fill=0)
        zero_shots[0] = total_shots
        return ShotPlan(groups.copy(), hits^, List[Float64](length=nsettings, fill=0.0),
                        zero_shots^, total_shots, 0.0, 1.0, 0.0, 0.0, 0.0,
                        0, True, zero_obj^)
    # Eq. B2 from equal fractions over the active settings.
    var q = List[Float64](length=nsettings, fill=0.0)
    for j in range(nsettings):
        if active[j]:
            q[j] = 1.0 / Float64(num_active)
    var scores = List[Float64](length=nsettings, fill=0.0)
    var objective = List[Float64]()
    var iterations = 0
    var f = 0.0
    var s_max = 0.0
    var converged = False
    for it in range(max_iter + 1):
        var st = _alloc_stats(a, hits, q, scores)
        f = st[0]
        s_max = st[1]
        objective.append(f)
        if s_max - 1.0 <= tol:
            converged = True
            break
        if it == max_iter:
            break
        var norm = 0.0
        for j in range(nsettings):
            if q[j] > 0.0:
                q[j] *= scores[j] ** (2.0 / 3.0)
                norm += q[j]
        for j in range(nsettings):
            q[j] /= norm
        iterations += 1
    # Integer rounding (QUMO's rule).
    var is_sole = List[Bool](length=nsettings, fill=False)
    var reserved = 0
    for i in range(nterms):
        if a[i] > 0.0 and cover_count[i] == 1:
            var j = last_cover[i]
            if not is_sole[j]:
                is_sole[j] = True
                reserved += 1
    if total_shots < reserved:
        _e913("total_shots = " + String(total_shots) + " is below the " + String(reserved) + " settings that are the only cover of some term. Hint: pass total_shots >= " + String(reserved) + ".")
    var budget = total_shots - reserved
    var t_frac = List[Float64](length=nsettings, fill=0.0)
    var m = List[Int](length=nsettings, fill=0)
    var msum = 0
    for j in range(nsettings):
        if active[j]:
            t_frac[j] = Float64(budget) * q[j]
            m[j] = Int(floor(t_frac[j]))
            msum += m[j]
    var rem = budget - msum
    while rem < 0:
        var best = -1
        for j in range(nsettings):
            if active[j] and m[j] > 0 and (best < 0 or m[j] > m[best]):
                best = j
        if best < 0:
            break
        m[best] -= 1
        rem += 1
    var bumped = List[Bool](length=nsettings, fill=False)
    for _k in range(rem):
        var best = -1
        var best_frac = -1.0
        for j in range(nsettings):
            if active[j] and not bumped[j]:
                var frac = t_frac[j] - Float64(m[j])
                if frac > best_frac:
                    best = j
                    best_frac = frac
        if best < 0:
            break
        bumped[best] = True
        m[best] += 1
    for j in range(nsettings):
        if is_sole[j]:
            m[j] += 1
    var n_p = term_shots(h, hits, m)
    for i in range(nterms):
        if a[i] > 0.0 and n_p[i] == 0:
            _e913("total_shots = " + String(total_shots) + " leaves term " + String(i) + " without a shot after rounding. Hint: raise total_shots.")
    var bound = pooled_bound(h, hits, m)
    var sb = sqrt(Float64(total_shots))
    return ShotPlan(groups.copy(), hits^, q^, m^, total_shots, f, s_max, f / sb, f / sqrt(s_max) / sb,
                    bound, iterations, converged, objective^)


def qwc_estimate_pooled[S: def(Circuit, Int, UInt64) raises -> SampleResult](
    run: S, circuit: Circuit, h: PauliSum, plan: ShotPlan, seed: UInt64
) raises -> Tuple[Float64, Float64]:
    """(<h>, standard error) with every term read from every setting that hits it.

    Term P is estimated by c_P / N_P times the sum of its +-1 outcomes over all N_P shots
    that hit it (Eq. 1). Setting j's shots carry the per-shot value
    sum_{P in hits_j} c_P (m_j / N_P) (+-1), whose mean over m_j shots is that setting's share.
    The settings are independent, so the variance is the sum over settings of the variance of
    the mean, covariance inside a setting included (the per-shot value is one sum, so its
    sample variance includes the covariances of its terms). For m_j >= 2 the sample variance
    of the m_j per-shot values uses the unbiased divisor m_j - 1, divided by m_j. For m_j == 1
    there is no sample variance, so the setting contributes the conservative bound a_j^2, where
    a_j = sum_{P in hits_j} |c_P| m_j / N_P bounds every per-shot value of setting j in absolute
    value. Setting j is sampled with seed + j * QWC_GROUP_SEED_STRIDE, as `qwc_estimate` does.
    QM-E913 for a shot count < 0, a term index out of range, or a plan that does not match `h`."""
    var nsettings = len(plan.groups)
    if len(plan.shots) != nsettings or len(plan.hits) != nsettings:
        _e913("plan is inconsistent: " + String(len(plan.shots)) + " shot counts and " + String(len(plan.hits)) + " hit lists for " + String(nsettings) + " settings. Hint: build it with allocate_shots(h, groups, total_shots).")
    for j in range(nsettings):
        for i in plan.groups[j]:
            if i < 0 or i >= len(h.terms):
                _e913("plan refers to term " + String(i) + " in a setting, but the operator has " + String(len(h.terms)) + " terms. Hint: build the plan for this operator with allocate_shots(h, groups, total_shots).")
    for j in range(nsettings):
        for i in plan.hits[j]:
            if i < 0 or i >= len(h.terms):
                _e913("plan refers to term " + String(i) + " but the operator has " + String(len(h.terms)) + " terms. Hint: build the plan for this operator with allocate_shots(h, groups, total_shots).")
    for j in range(nsettings):
        if plan.shots[j] < 0:
            _e913("plan has " + String(plan.shots[j]) + " shots for setting " + String(j) + ". Hint: build the plan with allocate_shots(h, groups, total_shots), or pass shot counts >= 0.")
    var n_p = term_shots(h, plan.hits, plan.shots)
    var ev = 0.0
    for t in h.terms:
        if (t.x | t.z) == 0:
            ev += t.coeff
    var var_total = 0.0
    for j in range(nsettings):
        var m = plan.shots[j]
        if m == 0:
            continue
        var supports = List[Int]()
        var weights = List[Float64]()
        var amax = 0.0  # a_j: the largest |per-shot value| of setting j
        for i in plan.hits[j]:
            var t = h.terms[i]
            supports.append(Int(t.x | t.z))
            var w = t.coeff * (Float64(m) / Float64(n_p[i]))  # keep this order: exact 1.0 when N == m
            weights.append(w)
            amax += abs(w)
        var base = 0
        var setting = qwc_setting(circuit, h, plan.groups[j], base)
        var res = run(setting, m, seed + UInt64(j) * QWC_GROUP_SEED_STRIDE)
        var s1 = 0.0
        var s2 = 0.0
        qwc_moments(res, supports, weights, base, 0, s1, s2)
        ev += s1 / Float64(m)
        if m >= 2:
            # Unbiased sample variance of the m per-shot values, divided by m for the mean.
            var mean = s1 / Float64(m)
            var sample_var = max(0.0, (s2 - Float64(m) * mean * mean) / Float64(m - 1))
            var_total += sample_var / Float64(m)
        else:
            # One shot: no sample variance. A single per-shot value lies in [-a_j, a_j].
            var_total += amax * amax
    return (ev, sqrt(var_total))
