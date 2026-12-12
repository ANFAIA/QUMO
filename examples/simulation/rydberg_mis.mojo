"""Maximum independent set on a 5-atom chain by an adiabatic Rydberg sweep, simulated locally.

Reproduces: Pulser - maximum independent set by adiabatic preparation on a Rydberg register
Source: https://github.com/pasqal-io/Pulser (Pulser, Apache-2.0)
Framework: Pulser (Pasqal) - https://github.com/pasqal-io/Pulser

An analog neutral-atom program has no gates: atoms sit at fixed positions and one global laser
drives all of them. Two atoms closer than the blockade radius cannot both be excited, so the
excited atoms of a low-energy state form an independent set of the "closer than the radius" graph.

Five atoms sit 5 um apart. With Omega = 2 pi x 1 MHz the blockade radius is about 7.2 um:
neighbours block each other, second neighbours do not, and the graph is the path 0-1-2-3-4,
whose maximum independent set is {0, 2, 4}. Ramping Omega up at negative detuning, sweeping
the detuning to positive and ramping Omega down prepares it: the bitstring 10101 (atom 0
leftmost, 1 = excited) dominates.

Everything here is QUMO's core: the program model `qumo.ir.analog` and the state-vector
simulator `qumo.sim.rydberg` (noiseless). Sending the same program to a device is
examples/hardware/pasqal_mis.mojo.

Checks:
- the blockade radius lies between the spacing and twice the spacing;
- the sweep puts more than 80% of the probability on 10101, and it is the most frequent sample;
- almost no probability is on a state with two excited neighbours;
- a sweep ten times faster is not adiabatic and finds the set less often.

Run: .venv/bin/mojo run -I . examples/simulation/rydberg_mis.mojo
example-meta: {"framework": "pulser", "tier": "fast", "timeout": 120, "requires": [], "args": []}
"""

from std.math import pi

from qumo.ir.analog import AnalogProgram, adiabatic_sweep, blockade_radius, c6_for_level
from qumo.sim.rydberg import bitstring_of, sample_analog, simulate_analog
from qumo.testing.checks import CheckLog

comptime N = 5
comptime SHOTS = 200
comptime MIS = "10101"
comptime SPACING = 5.0  # um


def chain(rise_ns: Int, sweep_ns: Int, fall_ns: Int) raises -> AnalogProgram:
    """Five atoms in a row and the sweep: Omega = 2 pi rad/us, detuning from -3 pi to +3 pi rad/us."""
    var prog = AnalogProgram("mis-chain-5")
    for i in range(N):
        prog.add_atom(SPACING * Float64(i), 0.0)
    adiabatic_sweep(prog, 2.0 * pi, -3.0 * pi, 3.0 * pi, rise_ns, sweep_ns, fall_ns)
    return prog^


def has_excited_neighbours(index: Int) -> Bool:
    return (index & (index >> 1)) != 0


def main() raises:
    var log = CheckLog("rydberg_mis")
    var c6 = c6_for_level(60)
    var radius = blockade_radius(c6, 2.0 * pi)
    print("5 atoms,", SPACING, "um apart; blockade radius", radius, "um")
    _ = log.within("blockade radius between the spacing and twice the spacing", radius, SPACING, 2.0 * SPACING)

    var prog = chain(500, 3000, 500)
    var probs = simulate_analog(prog, c6)
    var mis_index = 0
    var blocked = 0.0
    for i in range(1 << N):
        if bitstring_of(i, N) == MIS:
            mis_index = i
        if has_excited_neighbours(i):
            blocked += probs[i]
    print("sweep of", prog.duration(), "ns: P(" + MIS + ") =", probs[mis_index])
    _ = log.within("P(10101) after the sweep", probs[mis_index], 0.8, 1.0)
    _ = log.within("probability of two excited neighbours", blocked, 0.0, 0.01)

    var counts = sample_analog(probs, N, SHOTS, 7)
    var best = String()
    var best_count = -1
    for kv in counts.items():
        if kv.value > best_count:
            best = kv.key
            best_count = kv.value
    print(SHOTS, "samples: most frequent", best, "(" + String(best_count) + ")")
    _ = log.check("the most frequent sample is the maximum independent set", best == MIS, best)

    var fast = simulate_analog(chain(50, 300, 50), c6)
    print("sweep ten times faster: P(" + MIS + ") =", fast[mis_index])
    _ = log.check("a faster sweep finds the set less often", fast[mis_index] < probs[mis_index] - 0.2,
                  String(fast[mis_index]) + " against " + String(probs[mis_index]))
    log.finish()
