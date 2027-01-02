"""`qumo.Circuit.to_qir()`: the QIR 1.0 Base Profile export from Python.

The references do not come from the Python binding: the example module of the
issue that asked for QIR export, as `tests/test_qir_export.mojo` checks it; angles
worked out by hand; pyqir's parser and verifier, when pyqir is installed; and, as a
parity check of the binding (the same exporter, not an oracle), the text
`build/qumo convert --to qir` writes for the same circuit. Three further assertions
check that two Python routes agree: a program and its circuit, a bound parameter and
the literal angle, the native method and the wrapper.
"""

import math
import subprocess

import pytest

import qumo
from conftest import ROOT

# Copied from `expected_example()` in tests/test_qir_export.mojo, the example module
# of the issue that asked for QIR export; written by hand, not by QUMO. pyqir 0.12.9
# parses and verifies it.
EXPECTED = "".join(line + "\n" for line in (
    '%Qubit = type opaque',
    '%Result = type opaque',
    '@0 = internal constant [2 x i8] c"c\\00"',
    '@1 = internal constant [3 x i8] c"c0\\00"',
    '@2 = internal constant [3 x i8] c"c1\\00"',
    '',
    'define i64 @ENTRYPOINT__main() #0 {',
    'entry:',
    '  call void @__quantum__rt__initialize(i8* null)',
    '  br label %body',
    'body:',
    '  call void @__quantum__qis__h__body(%Qubit* null)',
    '  call void @__quantum__qis__cx__body(%Qubit* null, %Qubit* inttoptr (i64 1 to %Qubit*))',
    '  call void @__quantum__qis__rz__body(double 0.7853981633974483, %Qubit* inttoptr (i64 1 to %Qubit*))',
    '  br label %measurements',
    'measurements:',
    '  call void @__quantum__qis__mz__body(%Qubit* null, %Result* writeonly null)',
    '  call void @__quantum__qis__mz__body(%Qubit* inttoptr (i64 1 to %Qubit*), %Result* writeonly inttoptr (i64 1 to %Result*))',
    '  br label %output',
    'output:',
    '  call void @__quantum__rt__array_record_output(i64 2, i8* getelementptr inbounds ([2 x i8], [2 x i8]* @0, i64 0, i64 0))',
    '  call void @__quantum__rt__result_record_output(%Result* null, i8* getelementptr inbounds ([3 x i8], [3 x i8]* @1, i64 0, i64 0))',
    '  call void @__quantum__rt__result_record_output(%Result* inttoptr (i64 1 to %Result*), i8* getelementptr inbounds ([3 x i8], [3 x i8]* @2, i64 0, i64 0))',
    '  ret i64 0',
    '}',
    '',
    'declare void @__quantum__rt__initialize(i8*)',
    'declare void @__quantum__qis__h__body(%Qubit*)',
    'declare void @__quantum__qis__cx__body(%Qubit*, %Qubit*)',
    'declare void @__quantum__qis__rz__body(double, %Qubit*)',
    'declare void @__quantum__qis__mz__body(%Qubit*, %Result* writeonly) #1',
    'declare void @__quantum__rt__array_record_output(i64, i8*)',
    'declare void @__quantum__rt__result_record_output(%Result*, i8*)',
    '',
    'attributes #0 = { "entry_point" "output_labeling_schema"="qumo_v1" "qir_profiles"="base_profile" "required_num_qubits"="2" "required_num_results"="2" }',
    'attributes #1 = { "irreversible" }',
    '',
    '!llvm.module.flags = !{!0, !1, !2, !3}',
    '!0 = !{i32 1, !"qir_major_version", i32 1}',
    '!1 = !{i32 7, !"qir_minor_version", i32 0}',
    '!2 = !{i32 1, !"dynamic_qubit_management", i1 false}',
    '!3 = !{i32 1, !"dynamic_result_management", i1 false}',
))

# As in test_circuit.py.
BELL_QASM3 = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc[0] = measure q[0];\nc[1] = measure q[1];\n'

# Repeat-until-success, as in plugins/hardware/tests/test_program.py: run-time control flow.
RUS = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
output uint[4] tries;
uint[4] k = 0;
while (!c[0] && k < 7) {
  reset q[0];
  h q[0];
  c[0] = measure q[0];
  k = k + 1;
}
tries = k;
"""

CLI = ROOT / "build" / "qumo"


def _bell():
    return qumo.Circuit(2).h(0).cx(0, 1).measure_all()


def _mixed():
    """Lowered gates, a global phase comment, a noise comment, a reset before first use
    and a barrier (both dropped), and permuted clbits."""
    c = qumo.Circuit(3)
    c.reset(2).sx(0).p(0.3, 1).u(0.1, 0.2, 0.3, 2).cp(0.4, 0, 1).iswap(1, 2).ccz(0, 1, 2).barrier()
    c.depolarize1(0.01, 0)
    return c.measure(0, 2).measure(1, 0).measure(2, 1)


def _unmeasured():
    return qumo.Circuit(1).h(0)


def _bound_by_cli():
    return qumo.Circuit(2).ry("theta", 0).cx(0, 1).measure_all()


def _affine():
    theta = qumo.Parameter("theta")
    return qumo.Circuit(1).rx(2 * theta + 0.5, 0).measure_all()


# ----------------------------------------------------------------------------- the issue's module

def test_example_module_of_the_issue_byte_for_byte():
    # math.pi / 4 is the same double as Mojo's pi / 4 in tests/test_qir_export.mojo.
    text = qumo.Circuit(2).h(0).cx(0, 1).rz(math.pi / 4, 1).measure(0, 0).measure(1, 1).to_qir()
    assert type(text) is str
    assert text == EXPECTED


# ----------------------------------------------------------------------------- same text as the CLI

def _cli_convert(c, tmp_path, *extra):
    if not CLI.exists():
        pytest.skip("build/qumo is not built (make cli)")
    src = tmp_path / "c.qasm"
    src.write_text(c.to_qasm(3))
    return subprocess.run([str(CLI), "convert", str(src), "--to", "qir", *extra],
                          capture_output=True, text=True)


# name: (circuit, CLI arguments, the same values for Python's bind); the CLI's
# `--params` is Python's `bind`.
CLI_CASES = {
    "bell": (_bell, [], None),
    "mixed": (_mixed, [], None),
    "unmeasured": (_unmeasured, [], None),
    "bound": (_bound_by_cli, ["--params", '{"theta": 0.5}'], {"theta": 0.5}),
}


@pytest.mark.parametrize("name", list(CLI_CASES))
def test_same_text_as_the_cli(name, tmp_path):
    make, extra, values = CLI_CASES[name]
    c = make()
    run = _cli_convert(c, tmp_path, *extra)
    text = (c.bind(values) if values else c).to_qir()
    assert run.returncode == 0, run.stderr
    assert run.stdout == text


def test_same_error_as_the_cli(tmp_path):
    c = qumo.Circuit(1).measure(0).x(0)
    run = _cli_convert(c, tmp_path)
    assert run.returncode == 1
    assert "QM-E590" in run.stderr
    with pytest.raises(qumo.QumoError) as e:
        c.to_qir()
    assert e.value.code == "QM-E590"


# ----------------------------------------------------------------------------- errors

# (circuit, code, message fragments, hint fragment); the texts are the exporter's,
# qumo/ir/qir.mojo.
ERRORS = {
    "unbound": (lambda: qumo.Circuit(1).rx("theta", 0).measure_all(), "QM-E102", ["'theta'"], "bind()"),
    "after-measure": (lambda: qumo.Circuit(1).measure(0).x(0), "QM-E590",
                      ["#1 'x'", "after its measurement"], "to_qasm"),
    "measure-twice": (lambda: qumo.Circuit(1).measure(0, 0).measure(0, 1), "QM-E590",
                      ["#1 'measure'", "a second time"], ""),
    "reset-after-use": (lambda: qumo.Circuit(1).x(0).reset(0).measure(0), "QM-E590",
                        ["#1 'reset'", "after its first use"], ""),
    "condition": (lambda: qumo.Circuit(2).h(0).measure(0, 0).x(1).c_if(0, 1).measure(1, 1), "QM-E590",
                  ["#2 'x' is classically conditioned (on clbit 0)"], ""),
    "unwritten-clbit": (lambda: qumo.Circuit(2).measure(0, 0).measure(1, 2), "QM-E591",
                        ["clbit 1 is never written"], ""),
    # the builder refuses a NaN or infinite angle (QM-E482); bind() can still make one, by overflow
    "inf-angle": (lambda: qumo.Circuit(1).rx(qumo.Parameter("t") * 1e300, 0).measure_all().bind({"t": 1e300}),
                  "QM-E591", ["#0 'rx'", "angle inf"], ""),
    "too-many-qubits": (lambda: qumo.Circuit(2**20 + 1), "QM-E592", ["1048577"], ""),
}


@pytest.mark.parametrize("name", list(ERRORS))
def test_errors_and_their_codes(name):
    make, code, fragments, hint = ERRORS[name]
    c = make()
    with pytest.raises(qumo.QumoError) as e:
        c.to_qir()
    assert not isinstance(e.value, TypeError)
    assert e.value.code == code, str(e.value)
    for fragment in fragments:
        assert fragment in e.value.message, (fragment, e.value.message)
    assert e.value.hint
    assert hint in e.value.hint, e.value.hint


# ----------------------------------------------------------------------------- parameters

def test_parameters_bound_and_unbound():
    c = _affine()
    with pytest.raises(qumo.QumoError) as e:
        c.to_qir()
    assert e.value.code == "QM-E102"
    text = c.bind(theta=0.25).to_qir()
    # 2 * 0.25 + 0.5 = 1.0, by hand; the exporter writes it as 1.0.
    assert "  call void @__quantum__qis__rx__body(double 1.0, %Qubit* null)\n" in text
    assert text == qumo.Circuit(1).rx(1.0, 0).measure_all().to_qir()
    # The hint's other way: OpenQASM 3 keeps the parameter as an input.
    assert "input float" in c.to_qasm(3)


# ----------------------------------------------------------------------------- programs

def test_a_program_exports_through_its_circuit(q, bell):
    prog = q.load_program(BELL_QASM3)
    assert qumo.Circuit.from_native(prog.to_circuit()).to_qir() == bell.to_qir()
    with pytest.raises(Exception, match="QM-E585"):
        q.load_program(RUS).to_circuit()


# ----------------------------------------------------------------------------- the binding

def test_pending_gates_are_sent():
    c = qumo.Circuit(1).h(0)
    first = c.to_qir()
    c.x(0).measure(0)
    second = c.to_qir()
    assert "__quantum__qis__x__body" not in first
    assert "  call void @__quantum__qis__x__body(%Qubit* null)\n" in second


def test_native_method(q, bell):
    assert q.Circuit.to_qir.__doc__.startswith("to_qir() -> str")
    assert bell.native.to_qir() == bell.to_qir()


# ----------------------------------------------------------------------------- pyqir

def test_pyqir_parses_and_verifies():
    pyqir = pytest.importorskip("pyqir")
    for c in [_bell(), _mixed(), _unmeasured(), _affine().bind(theta=0.25)]:
        ctx = pyqir.Context()  # kept alive while the module is used
        module = pyqir.Module.from_ir(ctx, c.to_qir())
        assert module.verify() is None
        entries = [f for f in module.functions if pyqir.is_entry_point(f)]
        assert len(entries) == 1
        assert pyqir.required_num_qubits(entries[0]) == c.num_qubits
        assert pyqir.required_num_results(entries[0]) == c.count_ops().get("measure", 0)
