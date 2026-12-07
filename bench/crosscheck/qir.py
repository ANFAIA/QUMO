#!/usr/bin/env python
"""Cross-check of QUMO's QIR export (`qumo convert --to qir`) with independent QIR tools.

QUMO runs through its CLI only (build/qumo: `convert`, `run`, and `tool` for circuit JSON and
for `qumo_statevector` with threshold 0); no Python binding. The other side shares no code with QUMO:

  parse   pyqir parses and verifies every module, and reads back its attributes, module flags,
          output labels and every angle constant; the angles must have the bits of the value
          put in (hex literals included) and of Python's own reading of the text. llvm-as too,
          when it is on PATH. (verify() accepts a gate after mz, so it does not replace the
          Base Profile scanner of tests/test_qir_export.mojo.)
  state   per opcode (34 opcodes x 2 operand layouts, generic 3-qubit input), qir-runner's
          state (a __quantum__qis__dumpmachine__body call inserted before
          `br label %measurements`) equals QUMO's state vector up to global phase, 1e-12.
  counts  qir-runner and the QDK simulator (`qdk.simulation.run_qir`, type "cpu") against
          `qumo run`: asymmetric, permuted, interleaved, overwritten-bit and 4 random circuits,
          20,000 shots each; two-sample chi-square. Wide register: 104 qubits measured into 104
          clbits in a permuted order (output labels c0 to c103), on qir-runner and the QDK's
          "clifford" simulator, against the exact distribution the script computes (`qumo run`
          refuses more than 62 clbits on its stabilizer path, QM-E705, and the dense path stops
          at 28 qubits). Every comparison passes when p > 0.01 / k, k the number of comparisons
          made (18). Negative control: the same test must reject the asymmetric case with two
          records swapped.

Every seed, the shots' included, is derived from --seed (default 20261205). Exit status 1 when a
check fails.

    uv venv build/qir-venv
    uv pip install --python build/qir-venv -r bench/crosscheck/requirements-qir.txt
    build/qir-venv/bin/python bench/crosscheck/qir.py --qumo build/qumo [parse state counts]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")

import pyqir  # noqa: E402
from scipy.stats import chi2_contingency  # noqa: E402

# QUMO opcodes 0..33 in opcode order, with arity and number of angles (qumo/ir/gates.mojo).
OPS = [
    ("id", 1, 0), ("x", 1, 0), ("y", 1, 0), ("z", 1, 0), ("h", 1, 0), ("s", 1, 0), ("sdg", 1, 0),
    ("t", 1, 0), ("tdg", 1, 0), ("sx", 1, 0), ("sxdg", 1, 0), ("rx", 1, 1), ("ry", 1, 1),
    ("rz", 1, 1), ("p", 1, 1), ("u", 1, 3), ("cx", 2, 0), ("cy", 2, 0), ("cz", 2, 0), ("ch", 2, 0),
    ("swap", 2, 0), ("iswap", 2, 0), ("iswapdg", 2, 0), ("ecr", 2, 0), ("cp", 2, 1), ("crx", 2, 1),
    ("cry", 2, 1), ("crz", 2, 1), ("rxx", 2, 1), ("ryy", 2, 1), ("rzz", 2, 1), ("ccx", 3, 0),
    ("cswap", 3, 0), ("ccz", 3, 0),
]
HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
FAILURES: list[str] = []


def fail(msg: str) -> None:
    FAILURES.append(msg)
    print("FAIL", msg, flush=True)


def bits(v: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", v))[0]


def literal_value(text: str) -> float:
    """Python's reading of an LLVM double literal (hex form = the bits)."""
    if text.startswith("0x"):
        return struct.unpack(">d", bytes.fromhex(text[2:]))[0]
    return float(text)


class Qumo:
    def __init__(self, path: str, tmp: str):
        self.path = path
        self.tmp = tmp
        self.n = 0

    def _file(self, text: str, ext: str) -> str:
        self.n += 1
        p = os.path.join(self.tmp, f"c{self.n}{ext}")
        with open(p, "w") as f:
            f.write(text)
        return p

    def _run(self, args: list[str]) -> str:
        r = subprocess.run([self.path] + args, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"qumo {' '.join(args[:3])} failed: {r.stderr.strip()[:400]}")
        return r.stdout

    def qir(self, qasm: str) -> str:
        return self._run(["convert", self._file(qasm, ".qasm"), "--to", "qir"])

    def qir_of_json(self, circuit: dict) -> str:
        out = self._run(["tool", "qumo_convert", json.dumps({"circuit": circuit, "to": "qir"})])
        return json.loads(out)["qir"]

    def statevector(self, qasm: str, n: int) -> list[complex]:
        # the MCP tool through the CLI: `qumo statevector` has no --threshold, and the default
        # (probability 1e-12) would drop amplitudes below 1e-6
        args = {"qasm": qasm, "max_amplitudes": 1 << n, "threshold": 0}
        out = self._run(["tool", "qumo_statevector", json.dumps(args)])
        v = [0j] * (1 << n)
        for a in json.loads(out)["amplitudes"]:
            v[a["index"]] = complex(a["re"], a["im"])
        return v

    def counts(self, qasm: str, shots: int, seed: int) -> dict[str, int]:
        out = self._run(["run", self._file(qasm, ".qasm"), "--shots", str(shots), "--seed", str(seed), "--json"])
        return {k: int(v) for k, v in json.loads(out)["counts"].items()}


# ---------------------------------------------------------------------------
# parse: pyqir and llvm-as
# ---------------------------------------------------------------------------
ANGLE_RE = re.compile(r"__quantum__qis__r[xyz]__body\(double ([^,]+),")


def check_module(name: str, text: str, num_qubits: int, num_results: int, angles: list[float] | None = None) -> None:
    """pyqir (and llvm-as) read the module; attributes, flags, labels and angles as expected."""
    ctx = pyqir.Context()  # keep the context alive while the module is used
    try:
        m = pyqir.Module.from_ir(ctx, text)
    except Exception as e:  # noqa: BLE001
        fail(f"{name}: pyqir cannot parse: {str(e).splitlines()[0][:200]}")
        return
    err = m.verify()
    if err is not None:
        fail(f"{name}: pyqir verify: {err[:200]}")
    if (pyqir.qir_major_version(m), pyqir.qir_minor_version(m)) != (1, 0):
        fail(f"{name}: QIR version flags")
    if pyqir.dynamic_qubit_management(m) or pyqir.dynamic_result_management(m):
        fail(f"{name}: dynamic management flags")
    entries = [f for f in m.functions if pyqir.is_entry_point(f)]
    if len(entries) != 1:
        fail(f"{name}: {len(entries)} entry points")
        return
    f = entries[0]
    attrs = f.attributes.func
    if attrs["qir_profiles"].string_value != "base_profile" or attrs["output_labeling_schema"].string_value != "qumo_v1":
        fail(f"{name}: profile or labeling attributes")
    if (pyqir.required_num_qubits(f), pyqir.required_num_results(f)) != (num_qubits, num_results):
        fail(f"{name}: required counts {pyqir.required_num_qubits(f)}, {pyqir.required_num_results(f)} != {num_qubits}, {num_results}")
    blocks = [b.name for b in f.basic_blocks]
    if blocks != ["entry", "body", "measurements", "output"]:
        fail(f"{name}: blocks {blocks}")
    read = []
    labels = []
    for b in f.basic_blocks:
        for ins in b.instructions:
            if not isinstance(ins, pyqir.Call):
                continue
            callee = ins.callee.name
            if callee in ("__quantum__qis__rx__body", "__quantum__qis__ry__body", "__quantum__qis__rz__body"):
                a = ins.args[0]
                if not isinstance(a, pyqir.FloatConstant):
                    fail(f"{name}: angle is not a constant")
                    continue
                read.append(a.value)
            if callee.endswith("record_output"):
                labels.append(pyqir.extract_byte_string(ins.args[1]))
    if len(set(labels)) != len(labels) or (labels and labels[0] != b"c\x00"):
        fail(f"{name}: output labels {labels[:4]}")
    for i, lab in enumerate(labels[1:]):
        if lab != f"c{i}\x00".encode():
            fail(f"{name}: label {i} is {lab!r}")
            break
    texts = ANGLE_RE.findall(text)
    if len(texts) != len(read):
        fail(f"{name}: {len(texts)} angle literals in the text, pyqir read {len(read)}")
    for t, v in zip(texts, read):
        if bits(literal_value(t)) != bits(v):
            fail(f"{name}: LLVM reads {t} as {v!r}, Python as {literal_value(t)!r}")
            break
    if angles is not None:
        bad = [(a, v) for a, v in zip(angles, read) if bits(a) != bits(v)]
        if len(read) != len(angles) or bad:
            fail(f"{name}: angles differ from the input: {bad[:3]}")
    llvm_as = shutil.which("llvm-as") or shutil.which("llvm-as-18")
    if llvm_as:
        r = subprocess.run([llvm_as, "-", "-o", os.devnull], input=text, capture_output=True, text=True)
        if r.returncode != 0:
            fail(f"{name}: llvm-as: {r.stderr.strip()[:200]}")


def section_parse(q: Qumo, rng: random.Random) -> dict:
    print("\n## parse: pyqir 0.12.9 (and llvm-as)\n", flush=True)
    n = 0
    # every opcode, two layouts, plus a global phase
    s = HEADER + "qubit[3] q;\nbit[3] c;\n"
    for name, ar, np_ in OPS:
        for qs in ([0, 1, 2], [2, 0, 1]):
            ps = [0.37, -2.1, 1.9][:np_]
            s += name + ("(" + ", ".join(repr(x) for x in ps) + ")" if ps else "") + " " + ", ".join(f"q[{i}]" for i in qs[:ar]) + ";\n"
    s += "c = measure q;\n"
    check_module("all opcodes", q.qir(s), 3, 3)
    n += 1
    # angles that are hard to print: through circuit JSON, so the input doubles are exact
    vals = [0.1, 1e-7, 1e16, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, -0.0, 0.0, 3.0,
            math.pi, -math.pi / 2, 1e-300, 123456789.0, float(2 ** 53), 4.9973449272394984e16, 1e21, 1e22, -1e-5]
    vals += [rng.uniform(-10.0, 10.0) for _ in range(300)]
    vals += [rng.uniform(1e16, 1e21) * rng.choice([1, -1]) for _ in range(600)]  # where String(Float64) loses digits
    while len(vals) < 1600:
        v = struct.unpack(">d", struct.pack(">Q", rng.getrandbits(64)))[0]
        if math.isfinite(v):
            vals.append(v)
    circ = {"format": "qumo.circuit.v1", "num_qubits": 1, "num_clbits": 0,
            "instructions": [{"op": "rz", "qubits": [0], "params": [v]} for v in vals]}
    text = q.qir_of_json(circ)
    hexes = text.count("(double 0x")
    check_module("angles", text, 1, 0, vals)
    n += 1
    print(f"  {len(vals)} angles read back bit for bit; {hexes} written in hex", flush=True)
    # bigger and odd shapes: no measurement, unmeasured qubits, wide register
    check_module("no measurement", q.qir(HEADER + "qubit[2] q;\nh q[0];\n"), 2, 0)
    check_module("wide", q.qir(HEADER + "qubit[40] q;\nbit[2] c;\nx q[39];\nc[1] = measure q[39];\nc[0] = measure q[7];\n"), 40, 2)
    check_module("104 clbits", q.qir(WIDE_QASM), WIDE_N, WIDE_N)  # labels of 1, 2 and 3 digits
    n += 3
    print(f"  {n} modules checked", flush=True)
    return {"modules": n, "angles": len(vals), "hex": hexes}


# ---------------------------------------------------------------------------
# state: qir-runner's state vector against qumo statevector
# ---------------------------------------------------------------------------
STATE_RE = re.compile(r"STATE: \[(.*)\]")
AMP_RE = re.compile(r"\|(\d+)⟩: ([^,]+),")


def runner_state(runner: str, text: str, tmp: str, n: int) -> list[complex]:
    text = text.replace("  br label %measurements\n", "  call void @__quantum__qis__dumpmachine__body(i8* null)\n  br label %measurements\n", 1)
    text = text.replace("declare void @__quantum__rt__initialize(i8*)\n",
                        "declare void @__quantum__rt__initialize(i8*)\ndeclare void @__quantum__qis__dumpmachine__body(i8*)\n", 1)
    path = os.path.join(tmp, "dump.ll")
    with open(path, "w") as f:
        f.write(text)
    out = subprocess.run([runner, "-f", path, "-s", "1", "-r", "1"], capture_output=True, text=True).stdout
    m = STATE_RE.search(out)
    if not m:
        raise RuntimeError("qir-runner printed no state: " + out[:300])
    v = [0j] * (1 << n)
    for idx, val in AMP_RE.findall(m.group(1) + ","):
        v[int(idx)] = complex(val.replace(" ", "").replace("i", "j").replace("+-", "-"))
    return v


def diff_up_to_phase(a: list[complex], b: list[complex]) -> float:
    k = max(range(len(b)), key=lambda i: abs(b[i]))
    ph = a[k] / b[k]
    ph /= abs(ph)
    return max(abs(x - ph * y) for x, y in zip(a, b))


def section_state(q: Qumo, runner: str, tmp: str, rng: random.Random) -> dict:
    print("\n## state: qir-runner 0.9.7 (dumpmachine) against qumo statevector\n", flush=True)
    # the convention first: x on qubit 0 is basis index 1 on both sides
    probe = HEADER + "qubit[3] q;\nx q[0];\n"
    a, b = q.statevector(probe, 3), runner_state(runner, q.qir(probe), tmp, 3)
    if abs(a[1] - 1) > 1e-12 or abs(b[1] - 1) > 1e-12:
        fail("state: qubit order differs (x q[0] is not index 1)")
    worst = 0.0
    rows = 0
    for name, ar, np_ in OPS:
        for qs in ([0, 1, 2], [2, 0, 1]):
            s = HEADER + "qubit[3] q;\n"
            for i in range(3):  # a generic, entangled input
                s += f"ry({rng.uniform(0.1, 3.0)!r}) q[{i}];\nrz({rng.uniform(-3, 3)!r}) q[{i}];\n"
            s += "cx q[0], q[1];\n" + f"rx({rng.uniform(0.1, 3.0)!r}) q[2];\n"
            ps = [rng.uniform(-3, 3) for _ in range(np_)]
            s += name + ("(" + ", ".join(repr(x) for x in ps) + ")" if ps else "") + " " + ", ".join(f"q[{i}]" for i in qs[:ar]) + ";\n"
            d = diff_up_to_phase(q.statevector(s, 3), runner_state(runner, q.qir(s), tmp, 3))
            worst = max(worst, d)
            rows += 1
            if d > 1e-12:
                fail(f"state: {name} on {qs[:ar]}: difference {d:.2e}")
    print(f"  {rows} cases (34 opcodes x 2 layouts), worst difference up to global phase {worst:.2e}", flush=True)
    return {"cases": rows, "worst": worst}


# ---------------------------------------------------------------------------
# counts: qir-runner and the QDK simulator against qumo run
# ---------------------------------------------------------------------------
def runner_counts(runner: str, text: str, tmp: str, shots: int, seed: int) -> dict[str, int]:
    path = os.path.join(tmp, "counts.ll")
    with open(path, "w") as f:
        f.write(text)
    out = subprocess.run([runner, "-f", path, "-s", str(shots), "-r", str(seed)], capture_output=True, text=True).stdout
    counts: dict[str, int] = {}
    for shot in out.split("START")[1:]:
        rec = re.findall(r"OUTPUT\tRESULT\t([01])\tc(\d+)", shot)
        if [int(i) for _, i in rec] != list(range(len(rec))):
            raise RuntimeError("qir-runner records out of order: " + shot[:200])
        key = "".join(b for b, _ in reversed(rec))  # element i = clbit i; QUMO keys put clbit 0 last
        counts[key] = counts.get(key, 0) + 1
    return counts


def qdk_counts(text: str, shots: int, seed: int, sim: str = "cpu") -> dict[str, int]:
    from qdk.simulation import run_qir

    counts: dict[str, int] = {}
    for r in run_qir(text, shots=shots, seed=seed, type=sim):
        key = "".join("1" if str(x) == "One" else "0" for x in reversed(r))
        counts[key] = counts.get(key, 0) + 1
    return counts


def two_sample_p(a: dict[str, int], b: dict[str, int]) -> float:
    """Chi-square test of homogeneity; outcomes seen fewer than 10 times in total are pooled."""
    keys = sorted(set(a) | set(b))
    rows = [[], []]
    pool = [0, 0]
    for k in keys:
        x, y = a.get(k, 0), b.get(k, 0)
        if x + y < 10:
            pool[0] += x
            pool[1] += y
        else:
            rows[0].append(x)
            rows[1].append(y)
    if pool[0] + pool[1] > 0:
        rows[0].append(pool[0])
        rows[1].append(pool[1])
    if len(rows[0]) < 2:
        return 1.0 if set(a) == set(b) else 0.0
    return float(chi2_contingency(rows)[1])


def random_qasm(rng: random.Random, n: int, gates: int) -> str:
    s = HEADER + f"qubit[{n}] q;\nbit[{n}] c;\n"
    for _ in range(gates):
        name, ar, np_ = rng.choice(OPS)
        qs = rng.sample(range(n), ar)
        ps = [rng.uniform(-3, 3) for _ in range(np_)]
        s += name + ("(" + ", ".join(repr(x) for x in ps) + ")" if ps else "") + " " + ", ".join(f"q[{i}]" for i in qs) + ";\n"
    return s + "c = measure q;\n"


def swap_first_two_records(text: str) -> str:
    """Swap the %Result* arguments of the first two result_record_output calls."""
    lines = text.split("\n")
    idx = [i for i, l in enumerate(lines) if l.startswith("  call void @__quantum__rt__result_record_output(")]
    pat = re.compile(r"\(%Result\* (null|inttoptr \(i64 \d+ to %Result\*\)), ")
    a, b = pat.search(lines[idx[0]]).group(1), pat.search(lines[idx[1]]).group(1)
    lines[idx[0]] = lines[idx[0]].replace("(%Result* " + a + ", ", "(%Result* " + b + ", ", 1)
    lines[idx[1]] = lines[idx[1]].replace("(%Result* " + b + ", ", "(%Result* " + a + ", ", 1)
    if lines == text.split("\n"):
        raise RuntimeError("control: records not swapped")
    return "\n".join(lines)


# 104 qubits, each measured into clbit 7q mod 104 (a permutation): x on q = 0 mod 3, three random
# bits (h q[1]; h q[50] copied to q[103] by cx; h s on q[77]), so 8 outcomes of probability 1/8.
WIDE_N = 104
WIDE_QASM = (HEADER + f"qubit[{WIDE_N}] q;\nbit[{WIDE_N}] c;\n" + "".join(f"x q[{i}];\n" for i in range(0, WIDE_N, 3))
             + "h q[1];\nh q[50];\ncx q[50], q[103];\ns q[77];\nh q[77];\n"
             + "".join(f"c[{(i * 7) % WIDE_N}] = measure q[{i}];\n" for i in range(WIDE_N)))


def wide_expected() -> dict[str, float]:
    """Exact distribution of WIDE_QASM over QUMO bitstrings (clbit 0 last)."""
    out = {}
    for r1 in (0, 1):
        for r50 in (0, 1):
            for r77 in (0, 1):
                qubit = [1 if i % 3 == 0 else 0 for i in range(WIDE_N)]
                qubit[1], qubit[50], qubit[103], qubit[77] = r1, r50, r50, r77
                bit = [0] * WIDE_N
                for i in range(WIDE_N):
                    bit[(i * 7) % WIDE_N] = qubit[i]
                out["".join(str(b) for b in reversed(bit))] = 1 / 8
    return out


def goodness_p(counts: dict[str, int], expected: dict[str, float]) -> float:
    """Chi-square goodness of fit; 0 when an outcome outside the support was seen."""
    from scipy.stats import chisquare

    if set(counts) - set(expected):
        return 0.0
    total = sum(counts.values())
    keys = sorted(expected)
    return float(chisquare([counts.get(k, 0) for k in keys], [expected[k] * total for k in keys])[1])


def section_counts(q: Qumo, runner: str, tmp: str, rng: random.Random, shots: int, seed: int) -> dict:
    print(f"\n## counts: qir-runner 0.9.7 and QDK 1.34 run_qir against qumo run ({shots} shots)\n", flush=True)
    cases = [
        ("asymmetric", HEADER + "qubit[3] q;\nbit[3] c;\nx q[0];\nh q[2];\nc[0] = measure q[0];\nc[1] = measure q[1];\nc[2] = measure q[2];\n"),
        ("permuted", HEADER + "qubit[3] q;\nbit[3] c;\nx q[0];\nx q[1];\nry(0.9) q[2];\nc[2] = measure q[0];\nc[0] = measure q[1];\nc[1] = measure q[2];\n"),
        ("interleaved", HEADER + "qubit[2] q;\nbit[2] c;\nh q[0];\nc[0] = measure q[0];\nry(1.1) q[1];\nc[1] = measure q[1];\n"),
        ("overwritten bit", HEADER + "qubit[3] q;\nbit[2] c;\nh q[0];\nry(0.7) q[1];\nc[0] = measure q[0];\nc[0] = measure q[1];\nrx(2.0) q[2];\nc[1] = measure q[2];\n"),
    ]
    for i in range(4):
        cases.append((f"random{i}", random_qasm(rng, 4, 40)))

    def sd(offset: int) -> int:  # every shot seed comes from --seed
        return (seed + offset) % (1 << 31)

    # The family of comparisons: every p-value below, against one Bonferroni threshold whose
    # divisor is the number of p-values collected (not a constant).
    family: list[tuple[str, float]] = []
    for i, (name, src) in enumerate(cases):
        text = q.qir(src)
        ref = q.counts(src, shots, sd(1000 + i))
        p1 = two_sample_p(ref, runner_counts(runner, text, tmp, shots, sd(2000 + i)))
        p2 = two_sample_p(ref, qdk_counts(text, shots, sd(3000 + i)))
        top = sorted(ref.items(), key=lambda kv: -kv[1])[:3]
        print(f"  {name:16s} outcomes {len(ref):2d}  p(qir-runner)={p1:.3f}  p(QDK)={p2:.3f}  qumo top {top}", flush=True)
        family += [(f"{name}: qir-runner", p1), (f"{name}: QDK", p2)]
    # 104 clbits: labels c0..c103, against the exact distribution
    text = q.qir(WIDE_QASM)
    exp = wide_expected()
    p1 = goodness_p(runner_counts(runner, text, tmp, shots, sd(4000)), exp)
    p2 = goodness_p(qdk_counts(text, shots, sd(5000), "clifford"), exp)
    print(f"  104 clbits       outcomes  8  p(qir-runner)={p1:.3f}  p(QDK clifford)={p2:.3f}  (exact distribution, chi-square goodness of fit)", flush=True)
    family += [("104 clbits: qir-runner", p1), ("104 clbits: QDK clifford", p2)]
    k = len(family)
    threshold = 0.01 / k
    for label, p in family:
        if p <= threshold:
            fail(f"counts {label}: p = {p:.4f} <= {threshold:.5f}")
    pmin = min(p for _, p in family)
    print(f"  min p {pmin:.4f} over {k} comparisons, threshold 0.01/{k} = {threshold:.5f}", flush=True)
    # negative control (not in the family): the same test must reject the asymmetric case with
    # its first two records swapped, at the same threshold
    name, src = cases[0]
    text = swap_first_two_records(q.qir(src))
    ref = q.counts(src, shots, sd(1000))
    p1 = two_sample_p(ref, runner_counts(runner, text, tmp, shots, sd(2000)))
    p2 = two_sample_p(ref, qdk_counts(text, shots, sd(3000)))
    print(f"  control: {name} with records c0/c1 swapped  p(qir-runner)={p1:.2e}  p(QDK)={p2:.2e} (must be rejected)", flush=True)
    if p1 > threshold or p2 > threshold:
        fail("counts control: a wrong record mapping was not rejected")
    return {"comparisons": k, "min_p": pmin}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sections", nargs="*", default=["parse", "state", "counts"])
    ap.add_argument("--qumo", default="build/qumo")
    ap.add_argument("--runner", default=None, help="qir-runner executable (default: next to this Python, then PATH)")
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()
    runner = args.runner or os.path.join(os.path.dirname(sys.executable), "qir-runner")
    if not os.path.exists(runner):
        runner = shutil.which("qir-runner") or runner
    from importlib.metadata import version

    print("versions: pyqir", version("pyqir"), "qirrunner", version("qirrunner"), "qdk", version("qdk"),
          "scipy", version("scipy"), "llvm-as", shutil.which("llvm-as") or "absent")
    with tempfile.TemporaryDirectory() as tmp:
        q = Qumo(args.qumo, tmp)
        for sec in args.sections:
            rng = random.Random(args.seed + {"parse": 0, "state": 1, "counts": 2}.get(sec, 3))
            if sec == "parse":
                section_parse(q, rng)
            elif sec == "state":
                section_state(q, runner, tmp, rng)
            elif sec == "counts":
                section_counts(q, runner, tmp, rng, args.shots, args.seed)
            else:
                ap.error("unknown section " + sec)
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S)")
        return 1
    print("qir cross-check OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
