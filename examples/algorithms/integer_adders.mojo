"""Integer adders: ripple carry with Toffolis or with measured ANDs, and a cheap controlled adder.

Reproduces: Cuccaro, Draper, Kutin, Moulton - A new quantum ripple-carry addition circuit (the simple MAJ / UMA ripple, no carry out)
Source: https://arxiv.org/abs/quant-ph/0410184
Source: https://arxiv.org/abs/1709.06648 (Gidney, "Halving the cost of quantum addition": 4 T gates per bit)
Framework: QUMO - https://github.com/ANFAIA/QUMO

Three ways to add integers held in qubits:

1. `cuccaro_adder(n)`: b := a + b with one ancilla and 2(n-1) Toffolis.
2. `gidney_adder(n)`: the same sum with n-1 ancillas and n-1 temporary ANDs. An AND costs
   4 T gates to compute and none to erase: an X measurement and a conditioned CZ do it.
3. `conjugate(QFT, phases)`: adds a constant in the Fourier basis (Draper). To control it,
   `controlled_conjugate` controls the phases alone, because the QFT and its inverse cancel
   when the control is off; `controlled_by` controls every gate.

Checks (the reference is integer addition, computed here):
- both adders map |a>|b> to |a>|a + b mod 16> for all 256 inputs at n = 4, ancillas back in |0>;
- the T counts are 4(n-1) for Gidney and 7 * 2(n-1) for Cuccaro at n = 4, 8, 16, 32;
- the controlled constant adder adds only when its control is 1, for all 16 inputs, and has
  fewer two-qubit gates than the one that controls every gate.

The Cuccaro T count uses the textbook 7-T Toffoli. With 4-T Toffolis the ratio would be 2 (the
"halving" of Gidney's title), not 3.5. Not reproduced: Cuccaro's
optimised variants, the carry
lookahead comparison and the surface-code layouts of the papers.

Run: .venv/bin/mojo run -I . examples/algorithms/integer_adders.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 120, "requires": [], "args": []}
"""

from std.math import pi

from qumo.algorithms.arithmetic import cuccaro_adder, gidney_adder
from qumo.algorithms.library import qft
from qumo.compiler.resources import estimate_resources
from qumo.ir.circuit import Circuit
from qumo.ir.mc import conjugate, controlled_by, controlled_conjugate
from qumo.sim.runner import sample
from qumo.testing.checks import CheckLog


def run_on(c: Circuit, x: Int) raises -> Int:
    """Prepare |x>, run `c`, measure every qubit; -1 if the shots disagree."""
    var full = Circuit(c.num_qubits, c.num_clbits)
    for q in range(c.num_qubits):
        if (x >> q) & 1:
            full.x(q)
    full.compose(c)
    for q in range(c.num_qubits):
        full.measure(q, c.num_clbits + q)
    var r = sample(full, 4)
    var out = r.memory[0] >> c.num_clbits
    for m in r.memory:
        if m >> c.num_clbits != out:
            return -1
    return out


def wrong_sums(c: Circuit, n: Int) raises -> Int:
    var wrong = 0
    for a in range(1 << n):
        for b in range(1 << n):
            if run_on(c, a | (b << n)) != a | (((a + b) % (1 << n)) << n):
                wrong += 1
    return wrong


def add_constant_phases(n: Int, k: Int) -> Circuit:
    var c = Circuit(n)
    for q in range(n):
        c.p(2.0 * pi * Float64(k * (1 << q)) / Float64(1 << n), q)
    return c^


def main() raises:
    var log = CheckLog("integer_adders")

    _ = log.check("Cuccaro: all 256 sums at n = 4", wrong_sums(cuccaro_adder(4), 4) == 0)
    _ = log.check("Gidney (measured): all 256 sums at n = 4", wrong_sums(gidney_adder(4), 4) == 0)

    print("\n  n | Cuccaro: qubits  T count | Gidney: qubits  T count  measurements")
    var counts_ok = True
    for n in [4, 8, 16, 32]:
        var rc = estimate_resources(cuccaro_adder(n))
        var rg = estimate_resources(gidney_adder(n))
        print(" ", n, "|", rc.num_qubits, rc.t_count, "|", rg.num_qubits, rg.t_count, rg.measurements)
        if rc.t_count != 14 * (n - 1) or rg.t_count != 4 * (n - 1):
            counts_ok = False
    _ = log.check("T counts: 14(n-1) and 4(n-1)", counts_ok)

    var n = 4
    var k = 5
    var cheap = controlled_conjugate(qft(n), add_constant_phases(n, k), [n])
    var plain = controlled_by(conjugate(qft(n), add_constant_phases(n, k)), [n])
    var wrong = 0
    for x in range(1 << n):
        if run_on(cheap, x) != x:
            wrong += 1
        if run_on(cheap, x | (1 << n)) != ((x + k) % (1 << n)) | (1 << n):
            wrong += 1
    _ = log.check("controlled x := x + 5: all 16 inputs, control 0 and 1", wrong == 0)
    var g_cheap = estimate_resources(cheap)
    var g_plain = estimate_resources(plain)
    print("\n  controlled +5 on 4 bits, two- and three-qubit gates:")
    print("    phases controlled  ", g_cheap.gates_2q, g_cheap.gates_3q)
    print("    everything controlled", g_plain.gates_2q, g_plain.gates_3q)
    _ = log.check("controlling the phases alone takes fewer entangling gates",
                  g_cheap.gates_2q + g_cheap.gates_3q < g_plain.gates_2q + g_plain.gates_3q)
    log.finish()
