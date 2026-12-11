"""One (sdk, task, circuit) measurement in a fresh process. Called by run_polypus.py.

usage: worker.py SDK TASK QASM_FILE REPS SHOTS [DUMP.npy]
  SDK  = qumo | polypus        TASK = sample | statevector
Prints one JSON line. Times are wall seconds; `run_s` is the median over REPS, `first_s` the first repetition.
  sample      : parsed circuit -> counts of SHOTS shots (seed 7), CPU state vector (QUMO: method="statevector", so
                that a Clifford circuit is not handed to its stabilizer simulator; `method` records what ran).
  statevector : parsed circuit -> 2^n complex128 NumPy array.
  parse_s is the OpenQASM 2 text -> circuit step (qumo.load_qasm, polypus.Circuit.from_qasm2), timed apart.
Peak RSS is the process maximum (ru_maxrss), idle RSS the value after import and warm-up.
"""
import json
import os
import resource
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
WARM = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\nh q[0];\ncx q[0],q[1];\nmeasure q -> c;\n'
SEED = 7


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1 << 20) if sys.platform == "darwin" else r / 1024


def main():
    sdk, task, path, reps, shots = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    dump = sys.argv[6] if len(sys.argv) > 6 else None
    text = open(path).read()
    out = {"sdk": sdk, "task": task, "circuit": os.path.basename(path), "reps": reps, "shots": shots, "status": "ok"}
    t0 = time.perf_counter()
    if sdk == "qumo":
        sys.path.insert(0, os.path.join(ROOT, "python"))
        import qumo
        out["version"] = qumo.__version__
        parse = qumo.load_qasm
        # method="statevector": qumo.sample would hand a Clifford circuit to its stabilizer simulator, and this
        # benchmark compares state-vector simulators. The method that ran is recorded and checked by the driver.
        used = []

        def sample(c):
            r = qumo.sample(c, shots=shots, seed=SEED, device="cpu", method="statevector")
            used.append(r.method)
            return dict(r)
        state = qumo.statevector
        sample(parse(WARM))
        used.clear()
    else:
        import polypus
        out["version"] = polypus.__version__
        out["calibration"] = {k: v for k, v in polypus.calibrate_parallel_threshold().items() if k != "cache_path"}
        parse = polypus.Circuit.from_qasm2
        sample = lambda c: dict(polypus.run_quantum_circuit(c, shots, "local", backend="polypus", seed=SEED).merged_counts)
        state = polypus.statevector
        sample(parse(WARM))
    out["import_s"] = time.perf_counter() - t0
    out["rss_idle_mb"] = rss_mb()
    try:
        runs, parses, res = [], [], None
        for _ in range(reps):
            t = time.perf_counter()
            c = parse(text)
            parses.append(time.perf_counter() - t)
            t = time.perf_counter()
            res = sample(c) if task == "sample" else state(c)
            runs.append(time.perf_counter() - t)
        out["parse_s"] = statistics.median(parses)
        out["run_s"] = statistics.median(runs)
        out["first_s"] = runs[0]
        out["rss_peak_mb"] = rss_mb()
        if sdk == "qumo" and task == "sample":
            out["method"] = ",".join(sorted(set(used)))
        if dump:
            if task == "sample":
                json.dump(res, open(dump, "w"))
            else:
                import numpy as np
                np.save(dump, res)
    except Exception as e:  # noqa: BLE001 - the driver records what the SDK refused
        out["status"] = "error"
        out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    print(json.dumps(out))


if __name__ == "__main__":
    main()
