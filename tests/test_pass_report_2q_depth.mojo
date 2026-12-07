"""The 2-qubit depth ("CX layers") in each PassReport.

The report's value comes from the one-sweep level arrays of the pass manager. It is checked here
against hand-counted circuits and against an oracle that works differently: the longest chain over
the multi-qubit gates, where one gate precedes a later one if they share a qubit or a barrier lies
between them (quadratic, so only for small circuits).
"""

from std.testing import assert_equal, assert_true
from qumo.ir.circuit import Circuit
from qumo.ir.gates import Op, op_arity, op_is_unitary
from qumo.ir.qasm import parse_qasm
from qumo.sim.rng import Rng
from qumo.compiler.target import parse_target
from qumo.compiler.pass_manager import transpile


def _longest_chain(c: Circuit) -> Int:
    var index = List[Int]()  # positions of the multi-qubit gates
    var chain = List[Int]()  # longest chain ending at each of them
    var best = 0
    for i in range(len(c.ops)):
        var g = c.ops[i]
        if not op_is_unitary(g.kind) or op_arity(g.kind) < 2:
            continue
        var longest = 0
        for n in range(len(index)):
            var earlier = c.ops[index[n]]
            var linked = False
            for a in range(op_arity(g.kind)):
                for b in range(op_arity(earlier.kind)):
                    if g.qubit(a) == earlier.qubit(b):
                        linked = True
            for k in range(index[n] + 1, i):
                if c.ops[k].kind == Op.BARRIER:
                    linked = True
            if linked:
                longest = max(longest, chain[n])
        index.append(i)
        chain.append(longest + 1)
        best = max(best, longest + 1)
    return best


def _first_report_value(source: String) raises -> Int:
    """The 2q depth the pass manager reports for the circuit as written."""
    var r = transpile(parse_qasm(source), parse_target("all:4/cx,rz,sx,x"), 0)
    return r.reports[0].depth2q_before


def test_hand_counted() raises:
    var head = String('OPENQASM 3.0; include "stdgates.inc"; qubit[4] q; ')
    assert_equal(_first_report_value(head + "h q[0]; x q[1]; h q[2];"), 0)
    # two CX side by side are one layer
    assert_equal(_first_report_value(head + "cx q[0], q[1]; cx q[2], q[3];"), 1)
    assert_equal(_first_report_value(head + "cx q[0], q[1]; cx q[2], q[3]; cx q[1], q[2]; h q[0]; cx q[0], q[1];"), 3)
    # one-qubit gates add no layer
    assert_equal(_first_report_value(head + "cx q[0], q[1]; h q[0]; t q[0]; h q[0]; cx q[0], q[1];"), 2)
    # a barrier synchronises, as it does for the full depth
    assert_equal(_first_report_value(head + "cx q[0], q[1]; barrier q; cx q[2], q[3];"), 2)


def test_matches_oracle_and_chains() raises:
    var targets = List[String]()
    targets.append("line:6/cx,rz,sx,x")
    targets.append("grid:2x3/sc_cz")
    targets.append("trapped_ion:6")
    var rng = Rng(17)
    var checked = 0
    for trial in range(12):
        var c = Circuit(6)
        for _ in range(30):
            var a = rng.below(6)
            var b = (a + 1 + rng.below(5)) % 6
            var kind = rng.below(4)
            if kind == 0:
                c.h(a)
            elif kind == 1:
                c.t(a)
            else:
                c.cx(a, b)
        var r = transpile(c, parse_target(targets[trial % 3]), trial % 4)
        assert_equal(r.reports[0].depth2q_before, _longest_chain(c))
        var last = len(r.reports) - 1
        assert_equal(r.reports[last].depth2q_after, _longest_chain(r.circuit))
        for i in range(len(r.reports)):
            assert_true(r.reports[i].depth2q_after <= r.reports[i].depth_after, "2q depth above depth")
            if i > 0:
                assert_equal(r.reports[i].depth2q_before, r.reports[i - 1].depth2q_after)
        assert_true('"2q_depth":[' in r.reports[0].to_json(), "the JSON has no 2q_depth")
        checked += 1
    assert_equal(checked, 12)


def main() raises:
    test_hand_counted()
    test_matches_oracle_and_chains()
    print("test_pass_report_2q_depth: OK")
