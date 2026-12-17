#!/usr/bin/env python3
"""Cost of `qumo convert --to qir` against `--to qasm3` on the same inputs (CONTRIBUTING format).

Two seeded random OpenQASM 3 circuits on 16 qubits, each ending with `c = measure q;`:

  native   N gates of the QIR gate set (h x y z s sdg t tdg, rx ry rz, cx cz swap, ccx), one QIR
           call each; default N = 10^5 and 10^6.
  lowered  N gates that the exporter rewrites (ccz cp u ch crx iswap cswap: 13 5 3 7 6 6 3 calls),
           so its lowering is timed too; default N = 10^4 and 10^5 (10^6 would pass the 2^20
           line limit).

For each circuit the script runs

    QUMO convert IN --to qir   -o /dev/null
    QUMO convert IN --to qasm3 -o /dev/null

alternately, R times each (default 5), and reports every run, the median wall time, the largest
peak RSS of the runs, the time per gate, the difference qir - qasm3 and the ratio qir / qasm3 per
gate (with the number of QIR calls per gate: one on the native mix, 3 to 13 on the lowered mix).
Then it runs each command once more into a file and checks the output (equal work): the QIR
module has the expected number of gate calls, 16 mz calls, 16 output records and the required
counts 16/16; the OpenQASM 3 text has one gate line per input gate and 16 measurements. The last
lines are the scaling check, per mix: the ratio of the per-gate time of `--to qir` at the largest
N to that at the smallest (the issue asks for < 2).

Peak RSS is the command's ru_maxrss from os.wait4. On Linux that also counts the memory the child
had before exec, which is this script's (its peak so far, since subprocess starts the child with
vfork); so the script writes the circuits and reads the outputs line by line, prints its own peak
at the end, and marks with <= a figure that is not above its own peak (then it is only an upper
bound of the command's peak).

The binary's commit cannot be read from the binary. The script prints its sha256 and mtime, and
refuses to time it when it is older than a Mojo source under qumo/ or cli/ of this checkout
(then it was not built from this tree: run `make cli`), unless --binary-label names the build,
which is then printed as given, unchecked. Python standard library only; Linux or macOS.

    python3 bench/qir_perf.py --qumo build/qumo [--sizes 100000 1000000] [--lowered-sizes 10000 100000]
                              [--reps 5] [--seed 20261205] [--binary-label TEXT]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import platform
import random
import re
import resource
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NQ = 16
# QIR calls of each gate of the lowered mix (the docstring of qumo/ir/qir.mojo, "Calls per opcode")
LOWERED_CALLS = {"ccz": 13, "cp": 5, "u": 3, "ch": 7, "crx": 6, "iswap": 6, "cswap": 3}


def write_circuit(path: str, n: int, seed: int, mix: str) -> int:
    """Write the circuit; return the number of QIR gate calls it must give."""
    rng = random.Random(seed)
    one = ["h", "x", "y", "z", "s", "sdg", "t", "tdg"]
    rot = ["rx", "ry", "rz"]
    two = ["cx", "cz", "swap"]
    # written line by line, so that this process stays small (see run_once)
    f = open(path, "w")
    f.write(f'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[{NQ}] q;\nbit[{NQ}] c;\n')
    calls = 0
    for _ in range(n):
        if mix == "native":
            k = rng.random()
            if k < 0.4:
                f.write(f"{rng.choice(one)} q[{rng.randrange(NQ)}];\n")
            elif k < 0.7:
                f.write(f"{rng.choice(rot)}({rng.uniform(-3.2, 3.2)!r}) q[{rng.randrange(NQ)}];\n")
            elif k < 0.95:
                a, b = rng.sample(range(NQ), 2)
                f.write(f"{rng.choice(two)} q[{a}], q[{b}];\n")
            else:
                a, b, c = rng.sample(range(NQ), 3)
                f.write(f"ccx q[{a}], q[{b}], q[{c}];\n")
            calls += 1
        else:
            g = rng.choice(sorted(LOWERED_CALLS))
            qs = rng.sample(range(NQ), 3)
            ang = lambda: repr(rng.uniform(-3.2, 3.2))  # noqa: E731
            if g in ("ccz", "cswap"):
                f.write(f"{g} q[{qs[0]}], q[{qs[1]}], q[{qs[2]}];\n")
            elif g in ("ch", "iswap"):
                f.write(f"{g} q[{qs[0]}], q[{qs[1]}];\n")
            elif g in ("cp", "crx"):
                f.write(f"{g}({ang()}) q[{qs[0]}], q[{qs[1]}];\n")
            else:
                f.write(f"u({ang()}, {ang()}, {ang()}) q[{qs[0]}];\n")
            calls += LOWERED_CALLS[g]
    f.write("c = measure q;\n")
    f.close()
    return calls


def mib(ru: resource.struct_rusage) -> float:
    """ru_maxrss in MiB (KiB on Linux, bytes on macOS)."""
    return ru.ru_maxrss / (1024.0 * 1024.0) if sys.platform == "darwin" else ru.ru_maxrss / 1024.0


def run_once(cmd: list[str]) -> tuple[float, float, bool]:
    """Wall seconds and peak RSS (MiB) of one child, and whether that figure is the child's own;
    exits on failure.

    On Linux the child's ru_maxrss (os.wait4) also counts the memory it had before exec, which is
    this process's: its peak so far when subprocess starts the child with vfork, its current size
    after a fork. So this process stays small, and a figure that is not above this process's own
    peak is only an upper bound of the child's own peak."""
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _, status, ru = os.wait4(p.pid, 0)
    wall = time.perf_counter() - t0
    err = p.stderr.read().decode(errors="replace") if p.stderr else ""
    if os.waitstatus_to_exitcode(status) != 0:
        sys.exit(f"{' '.join(cmd)} failed: {err.strip()[:400]}")
    rss = mib(ru)
    return wall, rss, rss > mib(resource.getrusage(resource.RUSAGE_SELF))


def check_output(qumo: str, path: str, to: str, n: int, calls: int, tmp: str) -> str:
    """Run once into a file and check that the output did the expected work; exits on a mismatch."""
    out = os.path.join(tmp, "out." + to)
    subprocess.run([qumo, "convert", path, "--to", to, "-o", out], check=True, capture_output=True)
    if to == "qir":
        # read line by line, so that this process stays small (see run_once)
        gate = mz = rec = 0
        req = False
        call = re.compile(r"^  call void @__quantum__qis__(?!mz__body)\w+\(")
        with open(out) as f:
            for line in f:
                gate += bool(call.match(line))
                mz += line.startswith("  call void @__quantum__qis__mz__body(")
                rec += line.startswith("  call void @__quantum__rt__result_record_output(")
                req = req or f'"required_num_qubits"="{NQ}" "required_num_results"="{NQ}"' in line
        os.remove(out)
        got = (gate, mz, rec, req)
        want = (calls, NQ, NQ, True)
        what = "gate calls, mz calls, records, required counts"
    else:
        body = meas = 0
        with open(out) as f:
            for line in f:
                line = line.rstrip("\n")
                if line.endswith(";") and "q[" in line:
                    body += 1
                    meas += "measure" in line
        os.remove(out)
        got = (body - meas, meas)
        want = (n, NQ)
        what = "gate lines, measurements"
    if got != want:
        sys.exit(f"output check failed for --to {to} on {os.path.basename(path)}: {what} {got}, expected {want}")
    return f"{what} {got}"


def machine() -> str:
    cpu = platform.processor() or platform.machine()
    if os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    mem = ""
    if os.path.exists("/proc/meminfo"):
        kb = int(open("/proc/meminfo").readline().split()[1])
        mem = f", {kb / 1024 / 1024:.1f} GiB RAM"
    return f"{cpu}, {os.cpu_count()} logical CPUs{mem}, {platform.system()} {platform.release()}"


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True).stdout.strip()


def binary_report(qumo: str, label: str | None) -> str:
    """What was timed; exits when the binary is older than this checkout's Mojo sources."""
    st = os.stat(qumo)
    h = hashlib.sha256()
    with open(qumo, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    digest = h.hexdigest()[:16]
    when = datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")
    newest, newest_path = 0.0, ""
    for top in ("qumo", "cli"):
        for d, _, files in os.walk(os.path.join(ROOT, top)):
            for f in files:
                if f.endswith(".mojo"):
                    m = os.stat(os.path.join(d, f)).st_mtime
                    if m > newest:
                        newest, newest_path = m, os.path.join(d, f)
    commit = git("rev-parse", "--short", "HEAD")
    changed = git("status", "--porcelain", "--untracked-files=no", "--", "qumo", "cli")
    head = f"binary {qumo}, sha256 {digest}..., modified {when}"
    if label is not None:
        return f"{head}\nbuild: {label} (given with --binary-label, not checked against the tree)"
    if st.st_mtime < newest:
        sys.exit(f"{head}\nrefused: the binary is older than {os.path.relpath(newest_path, ROOT)}, so it was not built "
                 f"from this checkout; run `make cli`, or pass --binary-label to time another build")
    tree = f"commit {commit}" + (" with local changes under qumo/ or cli/" if changed else "")
    return f"{head}\nbuild: this checkout, {tree} (the binary is newer than every .mojo file under qumo/ and cli/)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--qumo", default="build/qumo")
    ap.add_argument("--sizes", type=int, nargs="+", default=[100000, 1000000], help="native gates")
    ap.add_argument("--lowered-sizes", type=int, nargs="*", default=[10000, 100000], help="lowered gates")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--binary-label", default=None, help="time a binary not built from this checkout")
    args = ap.parse_args()
    if args.reps < 3:
        ap.error("--reps must be at least 3 (CONTRIBUTING: medians of at least 3 runs)")
    qumo = os.path.abspath(args.qumo)
    print("command: " + " ".join(shlex.quote(a) for a in [sys.executable, *sys.argv]))
    print(binary_report(qumo, args.binary_label))
    version = subprocess.run([qumo, "version"], capture_output=True, text=True).stdout.strip()
    mojo = os.path.join(ROOT, ".venv", "bin", "mojo")
    mojo_v = subprocess.run([mojo, "--version"], capture_output=True, text=True).stdout.strip() if os.path.exists(mojo) else "not found"
    print(f"versions: {version}; {mojo_v} (.venv); Python {platform.python_version()}")
    print(f"machine: {machine()}")
    print(f"load average before: {' '.join(f'{x:.2f}' for x in os.getloadavg())}")
    print(f"{args.reps} runs of each command, alternating qir and qasm3; reported: every run, the median wall time "
          f"and the largest peak RSS of the runs (the command's own, from os.wait4; <= marks a figure that is not above "
          f"this script's own peak, so only an upper bound)\n")
    print(f"{'mix':>8} {'gates':>9} {'to':>6} {'median s':>9} {'runs s':>{7 * args.reps}} {'peak RSS MiB':>13} {'us/gate':>8}")
    per_gate: dict[str, dict[int, float]] = {"native": {}, "lowered": {}}
    checks = []
    with tempfile.TemporaryDirectory() as tmp:
        for mix, sizes in (("native", args.sizes), ("lowered", args.lowered_sizes)):
            for n in sizes:
                path = os.path.join(tmp, f"{mix}{n}.qasm")
                calls = write_circuit(path, n, args.seed, mix)
                walls: dict[str, list[float]] = {"qir": [], "qasm3": []}
                rss: dict[str, list[tuple[float, bool]]] = {"qir": [], "qasm3": []}
                for _ in range(args.reps):
                    for to in ("qir", "qasm3"):
                        w, r, own = run_once([qumo, "convert", path, "--to", to, "-o", os.devnull])
                        walls[to].append(w)
                        rss[to].append((r, own))
                med = {to: statistics.median(walls[to]) for to in walls}
                for to in ("qir", "qasm3"):
                    runs = " ".join(f"{w:.3f}" for w in walls[to])
                    r, own = max(rss[to])
                    peak = f"{r:.0f}" if own else f"<={r:.0f}"
                    print(f"{mix:>8} {n:>9} {to:>6} {med[to]:>9.3f} {runs:>{7 * args.reps}} {peak:>13} {med[to] / n * 1e6:>8.3f}")
                print(f"{mix:>8} {n:>9} {'qir - qasm3':>16} {med['qir'] - med['qasm3']:>+9.3f} s, {(med['qir'] - med['qasm3']) / n * 1e6:+.3f} us/gate")
                print(f"{mix:>8} {n:>9} {'qir / qasm3':>16} {med['qir'] / med['qasm3']:>9.2f}x per gate (ratio of the medians); "
                      f"{calls / n:.2f} QIR calls per gate")
                per_gate[mix][n] = med["qir"] / n
                for to in ("qir", "qasm3"):
                    checks.append(f"  {mix} {n} --to {to}: {check_output(qumo, path, to, n, calls, tmp)}, as expected")
    print("\nequal work (each command run once more into a file):")
    print("\n".join(checks))
    print(f"load average after: {' '.join(f'{x:.2f}' for x in os.getloadavg())}")
    print(f"peak RSS of this script: {mib(resource.getrusage(resource.RUSAGE_SELF)):.0f} MiB (a command's figure "
          f"is its own only above this)")
    print("scaling check (the issue's bound: the per-gate time of --to qir at the larger size within 2x of that at "
          "the smaller size):")
    for mix, pg in per_gate.items():
        if len(pg) > 1:
            lo, hi = min(pg), max(pg)
            ratio = pg[hi] / pg[lo]
            print(f"  {mix}: per-gate time of --to qir at {hi} gates / at {lo} gates: {ratio:.2f} "
                  f"({'within 2x' if ratio < 2 else 'NOT within 2x'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
