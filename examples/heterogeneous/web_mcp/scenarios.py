"""Recorded decisions for the scripted mode. The MCP calls they trigger run for real.

The GHZ scenario starts with a deliberate mistake (`hadamard` instead of `h`, an unknown gate) so the
audience sees a stable QM-E code with a hint come back through MCP and the fix that follows.
"""

HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'

GHZ = HEAD + """qubit[3] q;
bit[3] c;
h q[0];
cx q[0], q[1];
cx q[1], q[2];
c = measure q;
"""
GHZ_WRONG = GHZ.replace("h q[0];", "hadamard q[0];")

GROVER = HEAD + """qubit[2] q;
bit[2] c;
h q[0];
h q[1];
cz q[0], q[1];
h q[0];
h q[1];
x q[0];
x q[1];
cz q[0], q[1];
x q[0];
x q[1];
h q[0];
h q[1];
c = measure q;
"""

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


def _run(qasm: str, say: str) -> dict:
    return {"say": say, "tool": "qumo_run_qasm", "arguments": {"qasm": qasm, "shots": 1024, "seed": 1234}}


SCENARIOS = {
    "ghz": {
        "title": "3-qubit GHZ (with a mistake and its fix)",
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
    "grover": {
        "title": "2-qubit Grover (searches for |11>)",
        "prompt": "Find the state |11> with Grover's algorithm on 2 qubits.",
        "steps": [
            {"say": "Superposition, a CZ oracle and the diffuser. I validate first.", "tool": "qumo_validate_qasm",
             "arguments": {"qasm": GROVER}},
            _run(GROVER, "I run it 1024 times."),
            {"answer": "On 2 qubits a single Grover iteration moves all the probability to the marked state: "
                       "on the ideal simulator all 1024 measurements give 11."},
        ],
    },
    "teleport": {
        "title": "Teleportation (deferred corrections)",
        "prompt": "Teleport the state ry(1.2)|0> from qubit 0 to qubit 2.",
        "steps": [
            {"say": "I use deferred measurement: both corrections are controlled gates, so it runs on every "
                    "target. I validate first.", "tool": "qumo_validate_qasm", "arguments": {"qasm": TELEPORT}},
            _run(TELEPORT, "I run it 1024 times."),
            {"answer": "The first bit of each outcome (qubit 2) is 1 with probability sin²(0.6) ≈ 0.32, the same "
                       "as the original qubit. The other two bits are random: they are what the classical "
                       "protocol would send for the corrections."},
        ],
    },
}
