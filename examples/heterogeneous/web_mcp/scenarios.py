"""Recorded decisions for the scripted mode. The MCP calls they trigger run for real.

The GHZ scenario starts with a deliberate mistake (`hadamard` instead of `h`, an unknown gate) so the
audience sees a stable QM-E code with a hint come back through MCP and the fix that follows. The
error-correction scenario writes no circuit: it calls QUMO's memory experiment once per point.
"""

from portfolio import BEST, PORTFOLIO, hamiltonian, inputs
from portfolio import table as portfolio_table
from shor import SHOR, table

HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'

GHZ = HEAD + """qubit[3] q;
bit[3] c;
h q[0];
cx q[0], q[1];
cx q[1], q[2];
c = measure q;
"""
GHZ_WRONG = GHZ.replace("h q[0];", "hadamard q[0];")

# Deferred measurement: the two corrections are controlled gates instead of `if` statements, which
# the hardware bridges cannot export when the condition is one bit of a wider register.
TELEPORT = HEAD + """qubit[3] q;
bit[3] c;
ry(1.2) q[0];
h q[1];
cx q[1], q[2];
cx q[0], q[1];
h q[0];
cx q[1], q[2];
cz q[0], q[2];
c = measure q;
"""


def _qft(register: str, n: int, inverse: bool = False) -> list[str]:
    """The quantum Fourier transform without its final swaps; `inverse` undoes it."""
    ops = []
    for j in reversed(range(n)):
        ops.append(f"h {register}[{j}];")
        ops += [f"cp(pi/{2 ** (j - k)}) {register}[{k}], {register}[{j}];" for k in reversed(range(j))]
    return [op.replace("cp(pi/", "cp(-pi/") for op in reversed(ops)] if inverse else ops


def draper_adder(n: int, a: int, b: int) -> str:
    """Draper's adder: b becomes (a + b) mod 2^n, by adding phases in the Fourier basis."""
    lines = [f"qubit[{n}] a;", f"qubit[{n}] b;", f"bit[{n}] c;", "// load the two numbers"]
    lines += [f"x a[{i}];" for i in range(n) if a >> i & 1] + [f"x b[{i}];" for i in range(n) if b >> i & 1]
    lines += ["// to the Fourier basis"] + _qft("b", n) + ["// add a, one controlled phase per pair of bits"]
    lines += [f"cp({'pi' if j == k else f'pi/{2 ** (j - k)}'}) a[{k}], b[{j}];" for j in range(n) for k in range(j + 1)]
    lines += ["// back from the Fourier basis"] + _qft("b", n, inverse=True) + ["c = measure b;"]
    return HEAD + "\n".join(lines) + "\n"


# Five bits per number: 10 qubits and 35 controlled phases, enough to give the compiler real work.
ADDER = draper_adder(5, 11, 14)


# Built with the same function that reads real counts, for the four values theory predicts.
_SHOR_TABLE = table([(format(m, "04b"), "≈ 25%") for m in (0, 4, 8, 12)])


def _run(qasm: str, say: str) -> dict:
    return {"say": say, "tool": "qumo_run_qasm", "arguments": {"qasm": qasm, "shots": 1024, "seed": 1234}}


def _memory(distance: int, p: float, say: str) -> dict:
    return {"say": say, "tool": "qumo_qec_memory", "arguments": {
        "code": "surface_z", "distance": distance, "rounds": distance, "p": p, "shots": 20000, "seed": 1}}


# In the order of the talk: the AI loop, the compiler, error correction; then two optional ones.
SCENARIOS = {
    "ghz": {
        "title": "1 · GHZ: the AI fixes its own mistake",
        "prompt": "Create a 3-qubit GHZ state, run it and explain the result.",
        "steps": [
            {"say": "I write the circuit and validate it before running it.", "tool": "qumo_validate_qasm",
             "arguments": {"qasm": GHZ_WRONG}},
            {"say": "QUMO does not know `hadamard`: the Hadamard gate is called `h`. I fix it and validate again.",
             "tool": "qumo_validate_qasm", "arguments": {"qasm": GHZ}},
            {"say": "I draw the circuit.", "tool": "qumo_draw", "arguments": {"qasm": GHZ, "style": "unicode"}},
            _run(GHZ, "It is valid. I run it 1024 times on the simulator."),
            {"answer": "The circuit prepares (|000> + |111>)/√2. Only 000 and 111 appear, about half each: "
                       "the three qubits are entangled and always agree."},
        ],
    },
    "adder": {
        "title": "2 · Quantum adder, 11 + 14: work for the compiler",
        "prompt": "Add 11 and 14 on a quantum computer with a Draper (Fourier) adder, 5 qubits per number.",
        "steps": [
            {"say": "Draper's adder: put b in the Fourier basis, add a with controlled phases, and transform back. "
                    "10 qubits. I validate it first.", "tool": "qumo_validate_qasm", "arguments": {"qasm": ADDER}},
            {"say": "Before running it, I check its size.", "tool": "qumo_circuit_info", "arguments": {"qasm": ADDER}},
            _run(ADDER, "I run it 1024 times on the ideal simulator."),
            {"answer": "## 11 + 14 = 25\n\nThe register `b` ends in `11001`, which is **25** in binary, in all "
                       "1024 ideal shots.\n\n- **How:** a Fourier transform, one controlled phase for each pair "
                       "of bits that matters, and the inverse transform. The sum is taken modulo 32.\n- **Why it "
                       "is a good compiler test:** the phases link qubits that are not neighbours on a real chip.\n\n"
                       "Now compile it in **step 2** and compare chips. Then run it with noise in **step 3** and "
                       "see how often 25 is still the answer."},
        ],
    },
    "qec": {
        "title": "3 · Error correction: does a bigger code help?",
        "prompt": "Measure the logical error rate of a surface-code memory at distances 3, 5 and 7, for physical "
                  "error rates of 0.3% and 2%, and explain what the threshold is.",
        "steps": [
            _memory(3, 0.003, "No circuit to write here: QUMO has the experiment built in. A surface code of "
                              "distance d stores one logical qubit in a d × d patch and keeps checking it for "
                              "errors. I start with distance 3 and a physical error rate of 0.3%."),
            _memory(5, 0.003, "Same noise, a larger code: distance 5."),
            _memory(7, 0.003, "And distance 7."),
            _memory(3, 0.02, "Now much noisier qubits, 2% error, again from distance 3."),
            _memory(5, 0.02, "Distance 5 at 2%."),
            _memory(7, 0.02, "Distance 7 at 2%."),
            {"answer": "## A bigger code helps only below the threshold\n\nThe chart shows how often the stored "
                       "bit came out wrong after decoding.\n\n- **At 0.3% physical error**, every step up in "
                       "distance lowers the logical error: correction is winning.\n- **At 2%**, a bigger code is "
                       "worse: errors arrive faster than the code can fix them.\n\nThe error rate where the two "
                       "behaviours meet is the **threshold**. It is why hardware has to get below it before "
                       "adding qubits pays off.\n\n### What this is\n- A simulation: the same error rate on "
                       "every operation, decoded by minimum-weight perfect matching. No device was used.\n- An "
                       "experiment, not a circuit to run: steps 2 and 3 of the page do not apply to it."},
        ],
    },
    "portfolio": {
        "title": "Optional · Portfolio: pick two of four stocks",
        "prompt": "Find the optimal stock selection based on the market, following Microsoft, Google, Amazon and "
                  "Anthropic.",
        "steps": [
            {"say": "I have no tool for market data, so I cannot read today's prices, and Anthropic is not listed on "
                    "a stock exchange: it has no share price. I use **illustrative** yearly figures instead, and "
                    "say so in the answer:\n\n" + inputs() + "\n\nThe question becomes: which **two** of the four "
                    "give the best return for their risk? Each qubit is a stock, 1 means buy. I write the score "
                    "(return minus risk, with a penalty unless exactly two are chosen) as an energy, and build a "
                    "QAOA circuit of depth 2 that makes low energies likely. I validate it.",
             "tool": "qumo_validate_qasm", "arguments": {"qasm": PORTFOLIO}},
            _run(PORTFOLIO, "Valid: 4 qubits and 24 CX. I run it 1024 times. The rightmost bit is Microsoft, the "
                            "leftmost Anthropic."),
            {"say": "`1001`, Microsoft + Anthropic, comes out most often. QAOA gives a distribution, not one answer, so "
                    "I check its average energy too.",
             "tool": "qumo_expectation", "arguments": {"qasm": PORTFOLIO, "observable": hamiltonian()}},
            {"say": "The average is well above the lowest energy: QAOA samples good answers, it does not sit on the "
                    "best one. A second method, VQE, searches for the lowest energy directly.",
             "tool": "qumo_vqe", "arguments": {"hamiltonian": hamiltonian(), "num_qubits": 4}},
            {"say": "VQE stopped at −8.10. That is Google + Anthropic, and the samples already contain a better "
                    "portfolio: a local minimum. I start it again from another point.",
             "tool": "qumo_vqe", "arguments": {"hamiltonian": hamiltonian(), "num_qubits": 4, "seed": 1}},
            {"answer": f"## {BEST['name']}\n\nWith these figures, **{BEST['name']}** has the best return for its "
                       f"risk. Three methods agree: it is the most frequent QAOA outcome, VQE's lowest energy "
                       f"(−{BEST['score']:.2f}) is its score, and trying all six pairs on a normal computer gives:\n\n"
                       + portfolio_table() + "\n\n**Why not the two highest returns?** Amazon + Anthropic earns "
                       "more but swings more: Microsoft moves least with Anthropic (correlation 0.10), so the pair "
                       "cancels part of each other's risk.\n\n### What this is not\n- **Not market data and not "
                       "advice.** The figures are made up for the demo, and Anthropic shares are not publicly "
                       "traded.\n- **No quantum advantage.** Six choices are trivial for a laptop; the same method "
                       "matters only for many assets with constraints, and even then it is an open research "
                       "question.\n\nCompile it in **step 2** and run it with noise in **step 3**: the page "
                       "reads the portfolio from that run's counts."},
        ],
    },
    "shor": {
        "title": "Optional · Shor's algorithm: factor 15",
        "prompt": "Factor 15 with Shor's algorithm, using a = 7, and explain how the factors come out.",
        "steps": [
            {"say": "Shor turns factoring into finding the order r of 7 modulo 15. The quantum circuit uses 4 "
                    "counting qubits and 4 work qubits: controlled multiplications by 7 and 4 (the powers "
                    "7^1 and 7^2 mod 15; the higher ones equal 1), then an inverse Fourier transform. These "
                    "multiplication gates are built by hand for 15. I validate the circuit.",
             "tool": "qumo_validate_qasm", "arguments": {"qasm": SHOR}},
            _run(SHOR, "I run it 1024 times on the ideal simulator."),
            {"say": "Last, I ask what even this small circuit would need on an error-corrected machine.",
             "tool": "qumo_estimate_resources", "arguments": {"qasm": SHOR, "profile": "superconducting"}},
            {"answer": "## 15 = 3 × 5\n\nThe counting register gives only four values, about equally often. A "
                       "normal computer then reads each one as a fraction whose denominator is a candidate "
                       "for the order:\n\n" + _SHOR_TABLE + "\n\nSo about **half the shots** give the factors "
                       "directly, and any answer is checked by multiplying: 3 × 5 = 15.\n\n### What this is "
                       "not\n- 15 is a teaching size: your laptop factors it instantly.\n- The multiplication "
                       "gates are specific to 15. Breaking real encryption needs far larger arithmetic "
                       "circuits and error-corrected machines.\n- The estimate above is for this small circuit: "
                       "even it needs thousands of physical qubits once errors are corrected.\n\nCompile it in "
                       "**step 2**, then run it with noise in **step 3**: the page works out the factors from "
                       "that run's counts."},
        ],
    },
    "teleport": {
        "title": "Optional · Teleportation: where the AI compiler helps",
        "prompt": "Teleport the state ry(1.2)|0> from qubit 0 to qubit 2.",
        "steps": [
            {"say": "I use deferred measurement: both corrections are controlled gates, so it runs on every "
                    "target. I validate first.", "tool": "qumo_validate_qasm", "arguments": {"qasm": TELEPORT}},
            _run(TELEPORT, "I run it 1024 times."),
            {"answer": "The first bit of each outcome (qubit 2) is 1 with probability sin²(0.6) ≈ 0.32, the same "
                       "as the original qubit. The other two bits are random: they are what the classical "
                       "protocol would send for the corrections.\n\nIn **step 2**, compile it for heavy-hex with "
                       "**Standard** and then with **AI hybrid**, and compare the 2-qubit gates."},
        ],
    },
}
