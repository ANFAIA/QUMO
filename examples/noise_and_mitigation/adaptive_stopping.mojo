"""Adaptive stopping of a shot estimate with an empirical-Bernstein confidence sequence.

Reproduces: Hart, Cirstoiu - Efficient estimation and verification of quantum properties by stopping early (Eq. 9, Eq. 20, Sec. III.2)
Source: https://arxiv.org/abs/2612.06471
Framework: QUMO - https://github.com/ANFAIA/QUMO

A fixed-shot plan picks n from Hoeffding, n = R^2 log(2/delta) / (2 eps^2) (Eq. 4), which
only uses the range R of a shot's value. The paper instead runs a time-uniform
confidence sequence and stops the first time it is 2 eps wide; the guarantee
P(|estimate - <O>| <= eps) >= 1 - delta survives the data-dependent stop. When the
per-shot variance is well below R^2 / 4 the sequence stops much earlier.

Here O = 0.5 Z0 Z1 + 0.5 Z1 Z2 on a 3-qubit GHZ state with two-qubit depolarizing noise
(p = 0.02 after each CX). Its exact value comes from the dense density-matrix simulator;
shots come from `sample_density`. `qumo.sim.cseq.adaptive_expectation` runs the sequence
for 200 seeds at eps = 0.02 and delta = 0.05. Numbers are QUMO's, on this circuit; the
paper's 10x figure for molecular energies is the authors' and is not reproduced here.

Checks:
- every run stopped with an interval at most 2 eps wide;
- the fraction of runs off by more than eps is <= delta (plus binomial slack);
- the mean number of shots is below the Hoeffding plan at the same eps and delta.

Run: .venv/bin/mojo run -I . examples/noise_and_mitigation/adaptive_stopping.mojo

example-meta: {"framework": "qumo", "tier": "fast", "timeout": 120, "requires": [], "args": []}
"""

from std.math import sqrt
from qumo.ir.circuit import Circuit
from qumo.ir.pauli import parse_pauli_sum
from qumo.sim.runner import SampleResult
from qumo.sim.density import density_evolve, sample_density
from qumo.sim.cseq import adaptive_expectation, hoeffding_shots
from qumo.testing.checks import CheckLog


def run_density(c: Circuit, shots: Int, seed: UInt64) raises -> SampleResult:
    return sample_density(c, shots, seed)


def main() raises:
    var log = CheckLog("adaptive_stopping")
    var c = Circuit(3)
    c.h(0)
    c.cx(0, 1)
    c.depolarize2(0.02, 0, 1)
    c.cx(1, 2)
    c.depolarize2(0.02, 1, 2)
    var h = parse_pauli_sum("0.5 * Z0 Z1 + 0.5 * Z1 Z2")
    var exact = density_evolve(c).expectation(h)
    var eps = 0.02
    var delta = 0.05
    var n_h = hoeffding_shots(eps, delta, 2.0)  # per-shot value in [-1, 1]
    var runs = 200
    var total = 0
    var misses = 0
    var all_narrow = True
    for r in range(runs):
        var est = adaptive_expectation(run_density, c, h, eps, delta, batch=128, seed=UInt64(101 + r))
        total += est.shots_used
        if not est.stopped or est.upper - est.lower > 2.0 * eps + 1e-12:
            all_narrow = False
        if abs(est.value - exact) > eps:
            misses += 1
    var mean_shots = Float64(total) / Float64(runs)
    print("exact <O> =", exact)
    print("Hoeffding fixed shots:", n_h, " adaptive mean shots:", mean_shots,
          " ratio:", Float64(n_h) / mean_shots)
    _ = log.check("all runs stopped at width <= 2 eps", all_narrow)
    var slack = 3.0 * sqrt(delta * (1.0 - delta) / Float64(runs))
    _ = log.within("miss rate", Float64(misses) / Float64(runs), 0.0, delta + slack)
    _ = log.within("adaptive shots / Hoeffding shots", mean_shots / Float64(n_h), 0.0, 1.0)
    log.finish()
