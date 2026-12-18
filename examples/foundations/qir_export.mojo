"""Export a circuit as QIR (Base Profile) and check it by simulating the calls back.

Reproduces: QUMO - QIR export of a circuit, the QIR 1.0 Base Profile as LLVM text
Source: https://github.com/qir-alliance/qir-spec/blob/1.0/specification/profiles/Base_Profile.md
Framework: QUMO - https://github.com/ANFAIA/QUMO

QIR is the LLVM-based intermediate representation of the QIR Alliance
(https://github.com/qir-alliance/qir-spec). `to_qir` writes the QIR 1.0 Base Profile as
LLVM text (`.ll`): the gates, then one measurement per qubit, then the output records.
A gate outside the profile's gate set is rewritten into it exactly (here `cp`, which becomes
three `rz` and two `cx`); QIR has no global phase, so the phase of that rewrite is written as a
comment.

The checks do not trust the exporter: they parse the gate calls back out of the text,
simulate them with QUMO's state-vector simulator, and compare with the original circuit,
global phase included. The same module from the command line:

    build/qumo convert examples/foundations/bell.qasm --to qir -o bell.ll

and it runs on qir-runner (`qir-runner -f bell.ll -s 100`) or on the QDK simulator
(`qdk.simulation.run_qir`); bench/crosscheck/qir.py does both.

Run: .venv/bin/mojo run -I . examples/foundations/qir_export.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 120, "requires": [], "args": []}
"""

from std.math import pi

from qumo.ir.circuit import Circuit
from qumo.ir.gates import Op
from qumo.ir.qir import to_qir
from qumo.sim.runner import evolve
from qumo.testing.checks import CheckLog


def qubit_id(arg: String) raises -> Int:
    """`%Qubit* null` is qubit 0; `%Qubit* inttoptr (i64 N to %Qubit*)` is qubit N."""
    if arg.endswith("null"):
        return 0
    var start = arg.find("(i64 ").or_else(-1) + 5
    return Int(String(arg[byte=start:arg.find(" to ").or_else(-1)]))


def read_back(text: String, num_qubits: Int) raises -> Circuit:
    """The gate calls of the module's body as a circuit, with the phase from its comment."""
    var c = Circuit(num_qubits)
    for raw in text.split("\n"):
        var line = String(raw)
        if line.startswith("  ; global phase "):
            var t = String(line[byte=17:])
            c.global_phase = Float64(String(t[byte=0:t.find(" ").or_else(-1)]))
            continue
        var pre = "  call void @__quantum__qis__"
        if not line.startswith(pre) or line.startswith(pre + "mz__"):
            continue
        var name = String(line[byte=pre.byte_length():line.find("(").or_else(-1)])
        var arg_text = String(line[byte=line.find("(").or_else(-1) + 1:line.byte_length() - 1])
        var args = arg_text.split(", ")
        if name == "h__body":
            c.h(qubit_id(String(args[0])))
        elif name == "cx__body":
            c.cx(qubit_id(String(args[0])), qubit_id(String(args[1])))
        elif name == "rz__body" or name == "ry__body":
            var angle = Float64(String(String(args[0])[byte=7:]))  # after "double "
            if name == "rz__body":
                c.rz(angle, qubit_id(String(args[1])))
            else:
                c.ry(angle, qubit_id(String(args[1])))
        else:
            raise Error("this example reads only h, cx, ry and rz, not " + name)
    return c^


def main() raises:
    var log = CheckLog("foundations/qir_export")

    # A GHZ-like circuit with a controlled phase, measured at the end.
    var c = Circuit(3, 3)
    c.h(0)
    c.cx(0, 1)
    c.cp(pi / 3, 1, 2)
    c.ry(0.4, 2)
    c.measure(0, 0)
    c.measure(1, 1)
    c.measure(2, 2)
    var module = to_qir(c)
    print(module)

    _ = log.check("module is QIR 1.0 Base Profile",
                  "\"qir_profiles\"=\"base_profile\"" in module and "!{i32 1, !\"qir_major_version\", i32 1}" in module)
    _ = log.check("3 qubits and 3 results are declared",
                  "\"required_num_qubits\"=\"3\" \"required_num_results\"=\"3\"" in module)
    _ = log.check("cp is written as rz and cx (5 calls)",
                  module.count("call void @__quantum__qis__rz__body(") == 3 and module.count("call void @__quantum__qis__cx__body(") == 3)

    # The module read back and simulated gives the circuit's state, global phase included.
    var back = read_back(module, 3)
    var a = evolve(c)
    var b = evolve(back)
    var diff = 0.0
    for i in range(len(a.re)):
        diff = max(diff, abs(a.re[i] - b.re[i]) + abs(a.im[i] - b.im[i]))
    print("largest amplitude difference after read-back:", diff)
    _ = log.close("read-back state equals the circuit's", diff, 0.0, 1e-12)

    # clbit b is recorded under label "c<b>" with the last measurement into it.
    var p = Circuit(2, 2)
    p.x(0)
    p.measure(0, 1)
    p.measure(1, 0)
    var mp = to_qir(p)
    _ = log.check("clbit 0 records the result of qubit 1",
                  "result_record_output(%Result* inttoptr (i64 1 to %Result*), i8* getelementptr inbounds ([3 x i8], [3 x i8]* @1," in mp)

    # The Base Profile has no mid-circuit measurement: a gate after a qubit's measurement is refused.
    var mid = Circuit(1, 1)
    mid.measure(0, 0)
    mid.x(0)
    var err = String()
    try:
        _ = to_qir(mid)
    except e:
        err = String(e)
    print(err)
    _ = log.check("gate after measurement gives QM-E590", err.startswith("QM-E590:"))
    log.finish()
