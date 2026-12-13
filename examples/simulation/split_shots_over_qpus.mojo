"""Splitting the shots of one circuit over several QPUs: one simulation, many batches.

Reproduces: Polypus - run_quantum_circuit(..., n_qpus=k) on the QAOA MaxCut circuit of its backend comparison
Source: https://github.com/Bahia-Software/polypus/blob/main/examples/infraestructures.py (EUPL-1.2)
Framework: Polypus (Bahia Software, CESGA) - https://github.com/Bahia-Software/polypus

A job of 8192 shots is spread over 16 simulated QPUs. `sample_split` evolves the circuit once and every
batch samples that state with its own seed, so the batches cost one simulation, not sixteen. The
circuit is the example's one-layer QAOA for MaxCut on the complete graph (beta 0.8, gamma 0.4).

Checks:
- 16 batches of 512 shots, 8192 in all;
- every batch is, count for count, the plain `sample` call with seed + index;
- the mean cut of the merged counts matches the exact expectation value of the cut;
- a circuit with a conditioned gate still splits (as trajectories).

Run: .venv/bin/mojo run -I . examples/simulation/split_shots_over_qpus.mojo
example-meta: {"framework": "polypus", "tier": "fast", "timeout": 120, "requires": [], "args": []}
"""

from qumo.ir.circuit import Circuit
from qumo.ir.pauli import PauliSum, parse_pauli_sum
from qumo.sim.runner import sample, sample_split, expectation
from qumo.testing.checks import CheckLog

comptime NODES = 10
comptime SHOTS = 8192
comptime QPUS = 16


def qaoa(measure: Bool) -> Circuit:
    var c = Circuit(NODES)
    for q in range(NODES):
        c.h(q)
    for a in range(NODES):
        for b in range(a + 1, NODES):
            c.cx(a, b)
            c.rz(-0.4, b)
            c.cx(a, b)
    for q in range(NODES):
        c.rx(1.6, q)
    if measure:
        c.measure_all()
    return c^


def cut_of(key: String) -> Int:
    """Edges of the complete graph cut by a counts key: ones x zeros."""
    var ones = 0
    for ch in key.codepoint_slices():
        if ch == "1":
            ones += 1
    return ones * (NODES - ones)


def main() raises:
    var log = CheckLog("split_shots_over_qpus")
    var c = qaoa(True)
    var batches = List[Int](length=QPUS, fill=SHOTS // QPUS)
    var parts = sample_split(c, batches, 7)

    var total = 0
    var cut_sum = 0.0
    var same = True
    for i in range(QPUS):
        var plain = sample(c, batches[i], 7 + UInt64(i))
        same = same and len(plain.counts) == len(parts[i].counts)
        for kv in parts[i].counts.items():
            total += kv.value
            cut_sum += Float64(cut_of(kv.key) * kv.value)
            same = same and plain.counts.get(kv.key, -1) == kv.value
    _ = log.close("batches", Float64(len(parts)), Float64(QPUS), 0.0)
    _ = log.close("shots in all", Float64(total), Float64(SHOTS), 0.0)
    _ = log.check("each batch equals sample(circuit, 512, seed + i)", same)

    # <cut> = sum over edges of (1 - <Z_a Z_b>) / 2, from the exact state
    var terms = String("")
    var edges = 0
    for a in range(NODES):
        for b in range(a + 1, NODES):
            terms += (" + " if edges > 0 else "") + "Z" + String(a) + " Z" + String(b)
            edges += 1
    var zz = expectation(qaoa(False), parse_pauli_sum(terms))
    var exact = (Float64(edges) - zz) / 2.0
    print("mean cut of the merged counts", cut_sum / Float64(SHOTS), "exact", exact)
    _ = log.close("mean cut of the merged counts", cut_sum / Float64(SHOTS), exact, 0.15)

    var d = Circuit(2)
    d.h(0)
    d.measure(0, 0)
    d.x(1)
    d.c_if(0, 1)
    d.measure(1, 1)
    var db: List[Int] = [100, 100]
    var dp = sample_split(d, db, 3)
    var correlated = True
    for r in dp:
        for kv in r.counts.items():
            correlated = correlated and (kv.key == "00" or kv.key == "11")
    _ = log.check("a dynamic circuit splits as trajectories", correlated and dp[0].method == "statevector:trajectories")
    log.finish()
