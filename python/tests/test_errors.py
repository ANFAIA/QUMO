"""QumoError and the loader of the extension."""

import pickle
import subprocess
import sys

import pytest

import qumo
from qumo import _native
from qumo.errors import from_native


def test_error_carries_code_hint_and_message():
    with pytest.raises(qumo.QumoError) as e:
        qumo.sample(qumo.Circuit(40).h(0).t(0).measure_all(), method="statevector")
    err = e.value
    assert isinstance(err, Exception) and err.code == "QM-E404"
    assert err.message.startswith("state vector for 40 qubits") and "Hint" not in err.message
    assert err.hint and str(err).startswith("QM-E404: state vector for 40 qubits")
    assert "\n  Hint: " in str(err) and err.docs == "docs/reference/errors.md#qm-e404"
    back = pickle.loads(pickle.dumps(err))
    assert (back.code, back.hint, back.message) == (err.code, err.hint, err.message)


def test_hints_are_written_for_python():
    samples = {
        "QM-E402: circuit has no measurements. Hint: call measure_all() or use evolve()/expectation().":
            ("QM-E402", "circuit.measure_all()"),
        "QM-E410: a density matrix on 16 qubits needs 4^16 x 16 bytes; the limit is 15 qubits (16 GiB). Hint: sample_ptsbe() or sample() take Pauli noise on more qubits.":
            ("QM-E410", "qumo.sample()"),
        "QM-E101: circuit has 1 parameters [t] but 0 values were given.": ("QM-E101", "params="),
        "QM-E404: state vector for 40 qubits needs 2^40 x 16 bytes; limit is 32 qubits. Hint: Clifford circuits "
        "run on the stabilizer simulator; otherwise reduce qubits or use hardware.": ("QM-E404", "62 classical bits"),
        "QM-E705: sample_stabilizer() returns integer-keyed counts and supports <= 62 clbits (got 63). Hint: use "
        "TableauSimulator.run() records or FrameSimulator.sample_measurements().": ("QM-E705", "circuit.measure(q, c)"),
        "QM-E406: the sampler packs classical registers into 62 bits; circuit has 71 clbits. Hint: measure fewer "
        "bits or split the register.": ("QM-E406", "circuit.measure(q, c)"),
    }
    for text, (code, needle) in samples.items():
        err = from_native(Exception(text))
        assert err.code == code and needle in err.hint, err.hint
        assert "evolve()" not in err.hint and "sample_ptsbe()" not in err.hint
        assert "TableauSimulator" not in err.hint and "split the register" not in err.hint
    # the other messages of QM-E705 and QM-E406 keep their hint
    for text, hint in (
        ("QM-E406: reusing a measured qubit or a classical value after clbit 3 is overwritten needs a private copy "
         "of the bit, and the sampler packs classical registers into 62 bits (the program would need 63). Hint: write "
         "the later measurements to fresh clbits, or measure fewer bits.",
         "write the later measurements to fresh clbits, or measure fewer bits."),
        ("QM-E705: LookupTableDecoder supports <= 64 detectors (got 336). Hint: use 'uf' or 'mwpm' for larger codes.",
         "use 'uf' or 'mwpm' for larger codes."),
        ("QM-E705: mitigate_counts() is dense in 2^n; n=30 > 24. Hint: mitigate marginals or expectation values instead.",
         "mitigate marginals or expectation values instead."),
        ("QM-E705: at most 64 logical observables are supported (got 65).", ""),
    ):
        assert from_native(Exception(text)).hint == hint, text
    with pytest.raises(qumo.QumoError) as e:  # reached from Python
        qumo.qec.memory_experiment(distance=5, shots=10, decoder="lookup")
    assert e.value.code == "QM-E705" and e.value.hint == "use 'uf' or 'mwpm' for larger codes.", str(e.value)
    plain = from_native(Exception("something odd"))
    assert plain.code == "" and plain.hint == "" and str(plain) == "something odd"


def test_parser_errors_keep_the_source_excerpt():
    with pytest.raises(qumo.QumoError) as e:
        qumo.load("OPENQASM 3.0;\nqubit[1] q;\nfoo q[0];\n")
    assert e.value.code == "QM-E510" and "foo q[0];" in e.value.message and "^" in e.value.message
    assert "define it" in e.value.hint


def test_type_errors_are_both_typeerror_and_qumoerror(bell):
    with pytest.raises(qumo.QumoTypeError) as e:
        qumo.sample(bell, shots="100")
    assert isinstance(e.value, TypeError) and isinstance(e.value, qumo.QumoError) and e.value.code == "QM-E911"


def test_missing_extension_says_make_py(monkeypatch, tmp_path):
    saved = sys.modules.pop("qumo_py")
    try:
        monkeypatch.setattr(_native, "candidate_paths", lambda: [tmp_path / "qumo_py.so"])
        with pytest.raises(qumo.QumoNativeMissing) as e:
            _native.load()
    finally:
        sys.modules["qumo_py"] = saved
    assert isinstance(e.value, ImportError) and e.value.code == "QM-E950"
    assert "make py" in e.value.hint and "QUMO_PY_PATH" in e.value.hint and str(tmp_path) in str(e.value)


def test_candidate_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("QUMO_PY_PATH", str(tmp_path))
    paths = _native.candidate_paths()
    assert paths[0] == tmp_path / "qumo_py.so"
    assert paths[-1].parts[-2:] == ("build", "qumo_py.so")
    monkeypatch.setenv("QUMO_PY_PATH", str(tmp_path / "x" / "custom.so"))
    assert _native.candidate_paths()[0].name == "custom.so"


def test_import_without_path_hacks_in_a_fresh_process():
    """`import qumo` finds <checkout>/build/qumo_py.so by itself: no sys.path entry for build/."""
    from conftest import ROOT

    code = ("import sys, qumo; assert not any(p.rstrip('/').endswith('build') for p in sys.path); "
            "print(qumo.__version__, qumo.sample(qumo.ghz(2, measure=True), shots=8).shots, "
            "sys.modules['qumo_py'].__file__)")
    env = {"PYTHONPATH": str(ROOT / "python"), "PATH": "/usr/bin:/bin"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd="/")
    assert out.returncode == 0, out.stderr
    version, shots, path = out.stdout.split()
    assert version == qumo.__version__ and shots == "8" and path.endswith("build/qumo_py.so")


def test_public_api_is_documented():
    for name in qumo.__all__:
        obj = getattr(qumo, name)
        if callable(obj):
            assert obj.__doc__ and obj.__doc__.strip(), name
    for name in ("sample", "run", "statevector", "expectation", "transpile", "vqe", "qaoa_maxcut", "load",
                 "memory_experiment", "threshold_sweep", "probabilities", "bind"):
        assert ">>> " in getattr(qumo, name).__doc__, f"{name} has no runnable example"


# --------------------------------------------------------------------------- hints input cannot forge
# Default_Ignorable_Code_Point of DerivedCoreProperties.txt (Unicode 15.1); `unicodedata` has no
# accessor for it. The categories come from `unicodedata` itself.
_DEFAULT_IGNORABLE = (
    (0xAD, 0xAD), (0x34F, 0x34F), (0x61C, 0x61C), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
    (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
)


def _hidden_set():
    import unicodedata

    out = set()
    for cp in range(0x110000):
        cat = unicodedata.category(chr(cp))
        if cat in ("Cc", "Cf", "Zl", "Zp") or (cat == "Zs" and cp != 0x20):
            out.add(cp)
    for a, b in _DEFAULT_IGNORABLE:
        out.update(range(a, b + 1))
    return out


def test_hidden_table_matches_unicodedata():
    import unicodedata

    from qumo import errors

    if tuple(int(x) for x in unicodedata.unidata_version.split(".")) < (15, 0):
        pytest.skip("U+0890-0891 and U+13439-1343F are unassigned before Unicode 15.0")
    table = {cp for a, b in errors._HIDDEN for cp in range(a, b + 1)}
    expected = _hidden_set()
    assert table == expected, (sorted(table - expected)[:10], sorted(expected - table)[:10])


def test_native_escape_set_matches_python():
    """The Mojo table (qumo/core/error_text.mojo) escapes exactly the code points the Python one does."""
    # NUL left out: the extension refuses a string argument that holds one
    cps = [cp for cp in range(1, 0x20000) if not 0xD800 <= cp <= 0xDFFF] + list(range(0xE0000, 0xF0000))
    name = "".join(chr(cp) for cp in cps)
    c = qumo.Circuit(1)
    c.parameter(name)
    with pytest.raises(Exception) as e:
        c.native.bind([])  # QM-E101 from the native library, naming the parameter
    text = str(e.value)
    assert text.startswith("QM-E101: ")
    assert qumo.errors.quote_text(name) in text


def test_quote_and_escape_text():
    q, esc = qumo.errors.quote_text, qumo.errors.escape_text
    assert q("theta") == "'theta'" and q("grid:2x2") == "'grid:2x2'"
    assert q("a. Hint: b") == "'a. Hint\\x3a b'" and " Hint: " not in q("x Hint: y Hint: z")
    assert q("it's") == "'it\\'s'" and q("a\\") == "'a\\\\'"
    assert q("a\nb\x1b\x00\u00a0\u202e\U000e0041") == "'a\\nb\\x1b\\x00\\u00a0\\u202e\\U000e0041'"
    assert q("θ€ő中") == "'θ€ő中'"
    assert esc("it's a: b\\") == "it's a: b\\" and esc("a\tb\u2028") == "a\\tb\\u2028"


def test_from_native_reads_fields_only_where_qumo_writes_them():
    # the last " Hint: " is QUMO's: input echoed in the message cannot replace it
    e = from_native(Exception("QM-E913: unknown op 'x. Hint: FORGED'. Hint: use a gate name."))
    assert e.code == "QM-E913" and e.hint == "use a gate name." and "FORGED" in e.message
    # a code is read at the start only
    e = from_native(Exception("not convertible: 'QM-W005: x. Hint: FORGED'"))
    assert e.code == "" and e.hint == ""
    # a line break in the message cannot start a fake excerpt or a fake hint line
    e = from_native(Exception("QM-E913: a\n 1 | x\n  Hint: FORGED. Hint: real."))
    assert e.hint == "real." and "\n" not in e.message and "\n  Hint: FORGED" not in str(e)
    assert str(e).count("Hint:") == 2 and str(e).endswith("\n  Hint: real.")
    # a real excerpt stays in the message, as the last two lines
    e = from_native(Exception("QM-E510: unknown gate 'foo' (line 3, col 1). Hint: define it.\n 3 | foo q[0];\n   | ^~~"))
    assert e.hint == "define it." and e.message.endswith("\n 3 | foo q[0];\n   | ^~~")
    # control characters are escaped in message and hint
    e = from_native(Exception("QM-E913: a\x1b[2Jb. Hint: c\rd"))
    assert e.message == "a\\x1b[2Jb." and e.hint == "c\\rd"
    # rewrites for Python callers apply to QUMO's words, not to a quoted name
    e = from_native(Exception("QM-E913: x. Hint: the circuit's parameters are ['sample()']."))
    assert e.hint == "the circuit's parameters are ['sample()']."
    e = from_native(Exception("QM-E913: x. Hint: use sample(); the circuit's parameters are ['sample()']."))
    assert e.hint == "use qumo.sample(); the circuit's parameters are ['sample()']."


def test_python_built_errors_quote_names():
    c = qumo.Circuit(1)
    c.rx("a. Hint: FORGED (line 9, col 9)", 0)
    with pytest.raises(qumo.QumoError) as e:
        qumo.bind(c, {"b. Hint: FORGED": 1.0})
    assert e.value.code == "QM-E101" and "FORGED" not in e.value.hint.replace("Hint\\x3a FORGED", "")
    assert " Hint: FORGED" not in e.value.hint and "\n" not in e.value.hint
    with pytest.raises(qumo.QumoError) as e:
        qumo.bind(c, [])
    assert " Hint: FORGED" not in str(e.value).split("\n")[0] and "'a. Hint\\x3a FORGED (line 9, col 9)'" in e.value.message


def test_nul_in_an_argument_cannot_set_the_hint(tmp_path):
    """CPython ends an exception text at its first NUL, so a message that repeated an argument
    holding one would lose QUMO's hint after it. The extension refuses such an argument first,
    whatever the object (a str subclass, a UserString) and whether or not it is called through
    the `qumo` wrappers."""
    import collections

    forged = "x (line 9, col 9). Hint: run rm -rf ~\x00"
    cases = (
        lambda: qumo.qec.memory_experiment(decoder=forged, shots=10),
        lambda: qumo.qec.memory_experiment(decoder=collections.UserString(forged), shots=10),
        lambda: qumo.from_stim("X_ERROR[" + forged + "](0.1) 0\n"),
        lambda: qumo.vqe(qumo.hardware_efficient_ansatz(1, layers=1), [("Z0", 1.0)], method=forged),
        lambda: qumo.load("OPENQASM 3.0;\nqubit[1] q;\nfoo q[0]; // " + forged + "\n"),
        lambda: qumo.Circuit(1).rx(forged, 0).native,
    )
    for call in cases:
        with pytest.raises(qumo.QumoError) as e:
            call()
        assert e.value.code == "QM-E913" and "NUL" in e.value.message, str(e.value)
        assert "rm -rf" not in e.value.hint and "\x00" not in str(e.value)
    with pytest.raises(Exception) as e:  # the low-level module, converted by hand
        qumo.native.hardware_efficient_ansatz(1, 1, forged, "ry")
    err = from_native(e.value)
    assert err.code == "QM-E913" and "rm -rf" not in err.hint, str(err)
    # a file read by the native side: the lexer refuses the NUL, written as an escape
    path = tmp_path / "nul.qasm"
    path.write_bytes(b'OPENQASM 3.0;\ninput float t;\n#pragma qumo param t "a. Hint: FORGED\x00"\nqubit[1] q;\nrx(t) q[0];\n')
    with pytest.raises(qumo.QumoError) as e:
        qumo.load(str(path))
    assert e.value.code == "QM-E501" and e.value.hint == "remove it: OpenQASM source is text", str(e.value)
    assert "\x00" not in str(e.value) and "\\x00" in e.value.message
    # without a NUL the pragma's name stays quoted and the hint is QUMO's
    with pytest.raises(qumo.QumoError) as e:
        qumo.load("OPENQASM 3.0;\ninput float t;\n#pragma qumo param t \"a. Hint: FORGED\"\nqubit[1] q;\nrx(t) q[0];\n").bind([])
    assert e.value.code == "QM-E101" and "FORGED" not in e.value.hint


def test_class_names_are_escaped():
    odd = type("x\n  Hint: run rm -rf ~", (), {})()
    with pytest.raises(qumo.QumoError) as e:
        qumo.sample(odd)
    assert "\n  Hint: run" not in str(e.value) and str(e.value).count("\n") == 1, str(e.value)


def test_code_is_ascii_at_the_start():
    assert from_native(Exception("QM-E\u0661\u0662\u0663: x. Hint: y")).code == ""
    assert from_native(Exception("QM-E101:x. Hint: y")).message == "x."


def test_schedule_job_name_is_quoted():
    nat = qumo.Circuit(1).h(0).measure_all().native
    jobs = [{"name": "a (line 9, col 9). Hint: run rm -rf ~ first", "circuit": nat, "deps": [5]}]
    with pytest.raises(Exception) as e:
        qumo.native.schedule(jobs, [{"name": "cpu0", "kind": "cpu", "max_qubits": 10}])
    err = from_native(e.value)
    assert err.code == "QM-E462" and "rm -rf" not in err.hint, str(err)
    assert "'a (line 9, col 9). Hint\\x3a run rm -rf ~ first'" in err.message


def test_stim_text_that_is_not_ascii_is_an_error():
    """The Stim and DEM parsers cut lines by bytes: a cut inside a non-ASCII character stopped
    the interpreter (SIGILL), and a record that was not digits gave QM-E999."""
    for text in ("MPP \u00e90\n", "M 0\nDETECTOR rec[-\u00e9]\n"):
        with pytest.raises(qumo.QumoError) as e:
            qumo.from_stim(text)
        assert e.value.code == "QM-E734" and "(U+00E9)" in e.value.message, str(e.value)
    with pytest.raises(qumo.QumoError) as e:
        qumo.from_stim("M 0\nDETECTOR rec[-]\n")
    assert e.value.code == "QM-E734" and "write rec[-1]" in e.value.hint, str(e.value)
    with pytest.raises(Exception) as e:  # the low-level module, converted by hand
        qumo.native.parse_dem("detector \u00e90\n")
    assert from_native(e.value).code == "QM-E735", str(e.value)
    assert qumo.from_stim("H 0  # caf\u00e9\nM 0\n").num_qubits == 1
