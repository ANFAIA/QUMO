"""QUMO against Polypus (https://github.com/Bahia-Software/polypus) on the one job both do: CPU state-vector
simulation of an OpenQASM 2 circuit.

Polypus is a distributed-execution and training library; it has no hardware compiler, so the compiler benchmarks of
this repository do not apply to it. This harness compares its native Rust simulator (`backend="polypus"`, one local
QPU) with QUMO's CPU simulator.

usage: run_polypus.py --out RESULTS.jsonl [--nmax 26] [--reps 3] [--shots 1000] [--check-max 20] [--timeout 1800]
                      [--allow-stale]

Inputs (the same file is given to both SDKs):
  * layered, qft, random at 12..nmax qubits: gate for gate the circuits of bench/bench_sv.mojo and bench_sv_aer.py;
  * every circuit of bench/neutral/circuits with at most nmax qubits (QASMBench, Feynman).
Tasks: `sample` (SHOTS shots, seed 7, a `measure` on every qubit appended) and `statevector` (2^n complex128).
Each (sdk, task, circuit) runs in a fresh process (bench/polypus/worker.py); the order of the two SDKs alternates
from circuit to circuit. Both use their default thread count and default gate fusion.

Check, up to --check-max qubits, against Qiskit Aer (an independent simulator, run here from the same file):
  * fidelity |<aer|sdk>|^2 of the state vector;
  * sampled counts: every sampled bitstring must have non-zero Aer probability, and the mean Aer probability of the
    sampled strings times 2^n (`xeb`) is recorded next to its expected value 2^n * sum(p^2).

Both simulate the state vector: QUMO is called with method="statevector" (its default would send a Clifford circuit
to the stabilizer simulator) and a row whose recorded method is anything else is marked as failed.

The run stops if build/qumo_py.so is older than a Mojo source (--allow-stale overrides and is reported). The CPU use
of the other processes is sampled before every measurement and the report says how busy the machine was
(bench/polypus/hostinfo.py): both SDKs use every core, so a busy machine inflates the times unevenly.

Setup: `make py`, then `bench/.venv/bin/python -m venv bench/polypus/.venv` and
`bench/polypus/.venv/bin/pip install polypus-quantum numpy` (Polypus kept out of bench/.venv and its lock file).
"""
import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostinfo  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PY = {"qumo": os.path.join(ROOT, "bench", ".venv", "bin", "python"),
      "polypus": os.path.join(HERE, ".venv", "bin", "python")}
HEAD = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
MASK64 = (1 << 64) - 1


class Lcg:
    """64-bit LCG of bench/bench_sv.mojo (Knuth MMIX constants); output = state >> 33."""

    def __init__(self, seed):
        self.s = seed & MASK64

    def next(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & MASK64
        return self.s >> 33

    def angle(self):
        return float(self.next() % 1000) / 1000.0 * math.pi


def layered(n, depth=10):
    g = []
    for d in range(depth):
        for q in range(n):
            g.append(f"ry({0.1 + 0.01 * (q + d)!r}) q[{q}];")
            g.append(f"rz({0.2 + 0.03 * (q * d)!r}) q[{q}];")
        for q in range(d % 2, n - 1, 2):
            g.append(f"cx q[{q}],q[{q + 1}];")
    return g


def qft(n):
    g = []
    for j in range(n - 1, -1, -1):
        g.append(f"h q[{j}];")
        for k in range(j - 1, -1, -1):
            g.append(f"cu1({math.pi / float(1 << (j - k))!r}) q[{k}],q[{j}];")
    for q in range(n // 2):
        g.append(f"swap q[{q}],q[{n - 1 - q}];")
    return g


def random_pairs(n, depth=10, seed=7):
    rng, g = Lcg(seed), []
    for _ in range(depth):
        for q in range(n):
            th, ph, la = rng.angle(), rng.angle(), rng.angle()
            g.append(f"u3({th!r},{ph!r},{la!r}) q[{q}];")
        perm = list(range(n))
        for i in range(n - 1, 0, -1):
            j = rng.next() % (i + 1)
            perm[i], perm[j] = perm[j], perm[i]
        for k in range(0, n - 1, 2):
            g.append(f"cx q[{perm[k]}],q[{perm[k + 1]}];")
    return g


def inputs(nmax, work):
    """[(name, family, qubits, gates, path_without_measure, path_with_measure)]"""
    out = []

    def add(name, family, n, body):
        plain, meas = os.path.join(work, name + ".qasm"), os.path.join(work, name + ".m.qasm")
        open(plain, "w").write(body)
        open(meas, "w").write(body + f"creg c[{n}];\nmeasure q -> c;\n")
        gates = sum(1 for l in body.splitlines() if l.strip() and not l.startswith(("OPENQASM", "include", "qreg")))
        out.append((name, family, n, gates, plain, meas))

    for fam, make in (("layered", layered), ("qft", qft), ("random", random_pairs)):
        for n in range(12, nmax + 1, 2):
            add(f"{fam}_{n}", fam, n, HEAD + f"qreg q[{n}];\n" + "\n".join(make(n)) + "\n")
    src = os.path.join(ROOT, "bench", "neutral", "circuits")
    for f in sorted(os.listdir(src)):
        if not f.endswith(".qasm"):
            continue
        body = open(os.path.join(src, f)).read()
        regs = re.findall(r"qreg\s+(\w+)\[(\d+)\];", body)
        if len(regs) != 1 or regs[0][0] != "q" or "creg" in body or int(regs[0][1]) > nmax:
            continue
        add(f[:-5], f.split("__")[0], int(regs[0][1]), body if body.endswith("\n") else body + "\n")
    return out


def work(sdk, task, path, reps, shots, dump, timeout):
    cmd = [PY[sdk], os.path.join(HERE, "worker.py"), sdk, task, path, str(reps), str(shots), dump]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"sdk": sdk, "task": task, "status": "timeout", "error": f"over {timeout} s"}
    line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    if not line.startswith("{"):
        return {"sdk": sdk, "task": task, "status": "crash", "error": (p.stderr or "no output")[-300:]}
    return json.loads(line)


def aer_state(path):
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    c = QuantumCircuit.from_qasm_file(path)
    c.save_statevector()
    import numpy as np
    return np.asarray(AerSimulator(method="statevector", precision="double").run(c).result().get_statevector())


def version(sdk, mod):
    return subprocess.run([PY[sdk], "-c", f"import importlib.metadata as m; print(m.version('{mod}'))"],
                          capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--nmax", type=int, default=26)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--check-max", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds for one worker (all its repetitions)")
    ap.add_argument("--allow-stale", action="store_true", help="measure even if build/qumo_py.so is older than its sources")
    a = ap.parse_args()
    import numpy as np

    git = lambda *x: subprocess.run(["git", "-C", ROOT, *x], capture_output=True, text=True).stdout.strip()
    meta = {
        "record": "meta", "command": "bench/polypus/run_polypus.py " + " ".join(sys.argv[1:]),
        "date": time.strftime("%Y-%m-%d"), "commit": git("rev-parse", "--short", "HEAD"),
        "tree_dirty_outside_bench_polypus": bool([l for l in git("status", "--porcelain").splitlines()
                                                  if "bench/polypus" not in l and "bench/results/polypus" not in l
                                                  and l[3:] != ".claude/"]),  # local Claude Code config, not code
        "machine": platform.machine(), "os": platform.platform(), "cpus": os.cpu_count(),
        "cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
        "python": platform.python_version(), "polypus": version("polypus", "polypus-quantum"),
        "qiskit": version("qumo", "qiskit"), "qiskit_aer": version("qumo", "qiskit-aer"),
        "precision": "fp64", "threads": "SDK default (all cores)", "fusion": "SDK default",
        "reps": a.reps, "shots": a.shots, "seed": 7, "aggregation": "median of reps inside one process",
        "timeout_s": a.timeout, **hostinfo.machine_meta(a.allow_stale),
    }
    with tempfile.TemporaryDirectory() as tmp, open(a.out, "w") as fh:
        fh.write(json.dumps(meta) + "\n")
        items = inputs(a.nmax, tmp)
        for i, (name, family, n, gates, plain, meas) in enumerate(items):
            order = ("qumo", "polypus") if i % 2 == 0 else ("polypus", "qumo")
            ref = None
            if n <= a.check_max:
                try:
                    ref = aer_state(plain)
                except Exception as e:  # noqa: BLE001
                    print(f"  aer refused {name}: {type(e).__name__}", flush=True)
            for task, path in (("sample", meas), ("statevector", plain)):
                for sdk in order:
                    dump = os.path.join(tmp, f"{sdk}.{'json' if task == 'sample' else 'npy'}")
                    if os.path.exists(dump):
                        os.remove(dump)
                    busy = hostinfo.other_cpu_pct()
                    r = work(sdk, task, path, a.reps, a.shots, dump, a.timeout)
                    r.update(circuit=name, family=family, qubits=n, gates=gates, other_cpu_pct=busy)
                    if r["status"] == "ok" and sdk == "qumo" and task == "sample" and not str(r.get("method", "")).startswith("statevector"):
                        r.update(status="error", error=f"QUMO sampled with {r.get('method')!r}, not the state vector")
                    if r["status"] == "ok" and ref is not None:
                        if task == "statevector":
                            r["fidelity_vs_aer"] = float(abs(np.vdot(ref, np.load(dump))) ** 2)
                        else:
                            p = np.abs(ref) ** 2
                            counts = json.load(open(dump))
                            ps = [(float(p[int(k.replace(" ", ""), 2)]), v) for k, v in counts.items()]
                            r["shots_counted"] = sum(v for _, v in ps)
                            r["impossible_shots"] = sum(v for q, v in ps if q < 1e-12)
                            r["xeb"] = float(sum(q * v for q, v in ps) / a.shots * (1 << n))
                            r["xeb_expected"] = float((p ** 2).sum() * (1 << n))
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
                    print(f"{i + 1}/{len(items)} {name} {task} {sdk}: {r['status']} "
                          f"{r.get('run_s', float('nan')):.4f}s {r.get('error', '')[:80]}", flush=True)


if __name__ == "__main__":
    main()
