"""QUMO and Polypus on what Polypus is built for: splitting shots over QPUs and training a variational circuit.

Workloads follow Polypus' own examples (https://github.com/Bahia-Software/polypus, examples/ at commit 04d658f;
rewritten here, no code copied):
  shots   examples/infraestructures.py, sections 1-2: the one-layer QAOA MaxCut circuit on the complete graph
          (beta 0.8, gamma 0.4), 8192 shots, here at several widths and split over 1, 4, 16 and 64 local QPUs.
  train_a examples/infraestructures.py, section 3: train that ansatz (12 nodes, 2 parameters) with
          DE(generations=15, population_size=20, tolerance=1e-6), 1024 shots, on 1, 16 and 64 local QPUs.
  train_b examples/max_cut_qaoa.py: nx.gnp_random_graph(n, 0.6, seed=7), layers = 2 * (n // 2),
          population = 8 * layers, generations = 5 * n, 10000 shots, tolerance 1e-5, 32 QPUs (its defaults with one
          node and two cores per QPU); DE as in `--method polypus_local` and PSO as in `polypus_local_pso`.
Polypus runs on its native simulator (backend="polypus"), the one the first benchmark measures; the examples leave
the default backend, Qiskit Aer. cores_per_qpu is the examples' (1 in infraestructures.py, 2 in max_cut_qaoa.py).

The two SDKs do not offer the same thing, and the report says so:
  * Polypus splits shots and optimizer populations over `n_qpus`. QUMO splits shots with `sample_split` (the "split"
    series: one simulation, one batch per QPU); "single" is one call with all the shots and "replicas" a Python loop
    of independent sampling calls, what one had to write before `sample_split` existed. QUMO has no population split.
  * Polypus trains from sampled counts with population optimizers (DE, PSO); QUMO's qaoa_maxcut trains on the exact
    state vector with adjoint gradients (bfgs, adam) or spsa, 4 restarts. Each runs its own documented path; the
    comparison is time to a solution and the quality of that solution, not equal work per step.
  * Polypus runs with the Python cost of its examples ("callable") and with its native Ising cost ("ising"), the
    faster option it documents.

Scoring is the same for both and independent of both: the trained circuit is exported as OpenQASM 2 and Qiskit Aer
computes its exact state; `ratio` = exact expected cut / brute-force maximum cut, `p_opt` = probability of a maximum
cut. Sampled counts are checked against the exact Hamming-weight (shots) or cut-value distribution within the
Bretagnolle-Huber-Carol sampling bound at a 1e-6 false-alarm rate.

usage: run_distributed.py --out RESULTS.jsonl [--quick] [--allow-stale]
Every measurement is a fresh process (dist_worker.py); the two SDKs alternate. Setup, the check that the extension
is not older than its sources and the record of how busy the machine was: as run_polypus.py.
"""
import argparse
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostinfo  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PY = {"qumo": os.path.join(ROOT, "bench", ".venv", "bin", "python"), "polypus": os.path.join(HERE, ".venv", "bin", "python")}
SHOTS = 8192


def qaoa_qasm(n, edges, betas, gammas, measure):
    g = ['OPENQASM 2.0;', 'include "qelib1.inc";', f"qreg q[{n}];"] + ([f"creg c[{n}];"] if measure else [])
    g += [f"h q[{q}];" for q in range(n)]
    for beta, gamma in zip(betas, gammas):
        for a, b in edges:
            g += [f"cx q[{a}],q[{b}];", f"rz({-gamma!r}) q[{b}];", f"cx q[{a}],q[{b}];"]
        g += [f"rx({2 * beta!r}) q[{q}];" for q in range(n)]
    return "\n".join(g + (["measure q -> c;"] if measure else [])) + "\n"


def exact_probs(qasm_text):
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    c = QuantumCircuit.from_qasm_str(qasm_text)
    c.save_statevector()
    return np.abs(np.asarray(AerSimulator(method="statevector", precision="double").run(c).result().get_statevector())) ** 2


def cut_values(n, edges):
    """cut of every basis state; index bit q = node q."""
    import numpy as np
    idx = np.arange(1 << n, dtype=np.int64)
    cut = np.zeros(1 << n, dtype=np.int64)
    for a, b in edges:
        cut += ((idx >> a) ^ (idx >> b)) & 1
    return cut


def bhc(shots, bins, false_alarm=1e-6):
    """TVD a sample of `shots` shots exceeds from its own distribution over `bins` outcomes with probability < false_alarm."""
    return math.sqrt((bins * math.log(2) + math.log(2 / false_alarm)) / (2 * shots))


def tvd_binned(counts, probs, label_of, bins, shots):
    import numpy as np
    emp, ref = np.zeros(bins), np.zeros(bins)
    np.add.at(ref, label_of, probs)
    for key, v in counts.items():
        emp[label_of[int(key.replace(" ", ""), 2)]] += v
    return float(0.5 * np.abs(emp / shots - ref).sum())


def work(sdk, task, params, tmp, timeout):
    pfile, out = os.path.join(tmp, "params.json"), os.path.join(tmp, "out.json")
    json.dump(params, open(pfile, "w"))
    if os.path.exists(out):
        os.remove(out)
    try:
        p = subprocess.run([PY[sdk], os.path.join(HERE, "dist_worker.py"), sdk, task, pfile, out],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"sdk": sdk, "task": task, "status": "timeout", "error": f"over {timeout} s"}, None
    line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    if not line.startswith("{"):
        return {"sdk": sdk, "task": task, "status": "crash", "error": (p.stderr or "no output")[-300:]}, None
    r = json.loads(line)
    return r, (json.load(open(out)) if r["status"] == "ok" else None)


def pip_version(sdk, dist):
    return subprocess.run([PY[sdk], "-c", f"import importlib.metadata as m; print(m.version('{dist}'))"],
                          capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="small sizes, one seed (smoke run)")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--allow-stale", action="store_true", help="measure even if build/qumo_py.so is older than its sources")
    a = ap.parse_args()
    import networkx as nx
    import numpy as np

    git = lambda *x: subprocess.run(["git", "-C", ROOT, *x], capture_output=True, text=True).stdout.strip()
    qumo_v = subprocess.run([PY["qumo"], "-c", "import sys; sys.path.insert(0, 'python'); import qumo; print(qumo.__version__)"],
                            capture_output=True, text=True, cwd=ROOT).stdout.strip()
    meta = {"record": "meta", "command": "bench/polypus/run_distributed.py " + " ".join(sys.argv[1:]),
            "date": time.strftime("%Y-%m-%d"), "commit": git("rev-parse", "--short", "HEAD"),
            "cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
            "cpus": os.cpu_count(), "os": platform.platform(), "python": platform.python_version(), "qumo": qumo_v,
            "polypus": pip_version("polypus", "polypus-quantum"), "qiskit_aer": pip_version("qumo", "qiskit-aer"),
            "polypus_examples_commit": "04d658f", "precision": "fp64", "threads": "SDK default (all cores)",
            "quick": a.quick, **hostinfo.machine_meta(a.allow_stale),
            "tree_dirty_outside_bench_polypus": bool([l for l in git("status", "--porcelain").splitlines()
                                                      if "bench/polypus" not in l and "bench/results/polypus" not in l
                                                      and l[3:] != ".claude/"])}  # local Claude Code config, not code
    widths = [12, 16] if a.quick else [12, 16, 20, 24]
    qpus = [1, 16] if a.quick else [1, 4, 16, 64]
    seeds = [1] if a.quick else [1, 2, 3]
    sizes_b = [4, 6] if a.quick else [4, 6, 8, 10, 12]
    reps = 3 if a.quick else 7
    flip = [0]
    busy = [0.0]  # CPU use of the other processes, sampled before the measurement being emitted

    def order():
        flip[0] += 1
        return ("qumo", "polypus") if flip[0] % 2 else ("polypus", "qumo")

    with tempfile.TemporaryDirectory() as tmp, open(a.out, "w") as fh:
        def emit(r, **kw):
            r.update(kw)
            r["other_cpu_pct"] = busy[0]
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(" ".join(f"{k}={r[k]}" for k in ("suite", "sdk", "config", "nodes", "n_qpus", "seed", "status") if k in r),
                  f"{r.get('seconds', float('nan')):.4f}s", r.get("error", "")[:90], flush=True)

        fh.write(json.dumps(meta) + "\n")
        # ---- shots: one circuit, 8192 shots, split over k QPUs
        for n in widths:
            edges = list(itertools.combinations(range(n), 2))
            path = os.path.join(tmp, f"qaoa_{n}.qasm")
            open(path, "w").write(qaoa_qasm(n, edges, [0.8], [0.4], True))
            probs = exact_probs(qaoa_qasm(n, edges, [0.8], [0.4], False))
            idx = np.arange(1 << n, dtype=np.int64)
            weight = sum((idx >> q) & 1 for q in range(n))
            jobs = [("qumo", "single", 1)] + [("qumo", "replicas", k) for k in qpus] + \
                [(s, "split" if s == "qumo" else "n_qpus", k) for k in qpus for s in order()]
            for sdk, mode, k in jobs:
                busy[0] = hostinfo.other_cpu_pct()
                r, art = work(sdk, "shots", {"qasm": path, "shots": SHOTS, "n_qpus": k, "reps": reps, "mode": mode}, tmp, a.timeout)
                if art:
                    r["shots_counted"] = sum(art["counts"].values())
                    r["tvd_hamming"] = tvd_binned(art["counts"], probs, weight, n + 1, SHOTS)
                    r["tvd_bound"] = bhc(SHOTS, n + 1)
                emit(r, suite="shots", config=mode, nodes=n, n_qpus=k, shots=SHOTS, gates=2 * n + 3 * len(edges))

        # ---- training
        def train_suite(suite, n, edges, layers, base, polypus_cfgs, qpu_list):
            cut = cut_values(n, edges)
            best = int(cut.max())
            for seed in seeds:
                jobs = [("polypus", c, k) for c in polypus_cfgs for k in qpu_list] + [("qumo", c, None) for c in ("bfgs", "adam", "spsa")]
                if order()[0] == "qumo":
                    jobs.reverse()
                for sdk, cfg, k in jobs:
                    params = dict(base, nodes=n, edges=edges, layers=layers, config=cfg, seed=seed, n_qpus=k or 1)
                    busy[0] = hostinfo.other_cpu_pct()
                    r, art = work(sdk, "train", params, tmp, a.timeout)
                    if art:
                        p = exact_probs(art["qasm"])
                        r["exact_cut"] = float((p * cut).sum())
                        r["ratio"] = r["exact_cut"] / best
                        r["p_opt"] = float(p[cut == best].sum())
                    emit(r, suite=suite, config=cfg, nodes=n, n_qpus=k, seed=seed, layers=layers, edges=len(edges),
                         max_cut=best, **{f"cfg_{x}": base[x] for x in ("shots", "generations", "population")})

        n = 12
        train_suite("train_a", n, list(itertools.combinations(range(n), 2)), 1,
                    {"shots": 1024, "generations": 15, "population": 20, "tolerance": 1e-6, "cores_per_qpu": 1},
                    ["DE+callable", "DE+ising"], [1, 16] if a.quick else [1, 16, 64])
        for n in sizes_b:
            layers = 2 * (n // 2)
            train_suite("train_b", n, [list(e) for e in nx.gnp_random_graph(n, 0.6, seed=7).edges()], layers,
                        {"shots": 10000, "generations": 5 * n, "population": 8 * layers, "tolerance": 1e-5, "cores_per_qpu": 2},
                        ["DE+callable", "DE+ising", "PSO+ising"], [32])


if __name__ == "__main__":
    main()
