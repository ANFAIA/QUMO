"""One measurement of run_distributed.py in a fresh process.  usage: dist_worker.py SDK TASK PARAMS.json OUT.json

TASK shots : PARAMS {qasm, shots, n_qpus, reps}. The circuit's `shots` shots are split over `n_qpus` simulated QPUs.
    polypus : run_quantum_circuit(circuit, shots, "local", backend="polypus", n_qpus=n_qpus, seed=7), its own split.
    qumo    : `mode` "replicas" makes n_qpus calls of qumo.sample with the shots
              apportioned as Polypus does (equal parts, remainder to the first replicas) and seeds 7, 8, ..., and sums
              the counts; `mode` "single" is one call with all the shots (n_qpus ignored); `mode` "split" is
              qumo.sample_split(circuit, shots, parts=n_qpus, seed=7): one simulation, one batch per QPU.
    Timed: the call(s) and the merge, circuit parsed before. Median of `reps` after one warm-up.
TASK train : PARAMS {nodes, edges, layers, config, seed, shots, n_qpus, cores_per_qpu, generations, population,
    tolerance}. QAOA MaxCut.
    polypus : polypus.train on the ansatz of examples/infraestructures.py (h; per layer cx-rz-cx on every edge and rx
              on every qubit, one Param per layer and kind), optimizer and cost named by `config`, on Polypus' native
              simulator (backend="polypus"; the examples leave the default, Qiskit Aer).
    qumo    : qumo.qaoa_maxcut(edges, p=layers, method=config), its defaults otherwise (4 restarts, 200 iterations).
    Timed: the training call. OUT gets the trained circuit, bound, as OpenQASM 2 without measurements, so the driver
    can score both SDKs with one independent evaluator.
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SEED = 7


def split(shots, k):
    return [shots // k + (1 if i < shots % k else 0) for i in range(k)]


def task_shots(sdk, p):
    text = open(p["qasm"]).read()
    shots, k = p["shots"], p["n_qpus"]
    if sdk == "polypus":
        import polypus
        polypus.calibrate_parallel_threshold()
        c = polypus.Circuit.from_qasm2(text)

        def run():
            r = polypus.run_quantum_circuit(c, shots, "local", backend="polypus", n_qpus=k, seed=SEED)
            return dict(r.merged_counts), len(r.counts)
    else:
        sys.path.insert(0, os.path.join(ROOT, "python"))
        import qumo
        c = qumo.load_qasm(text)
        parts = split(shots, k) if p["mode"] == "replicas" else [shots]

        def run_split():
            merged = {}
            batches = qumo.sample_split(c, shots, parts=k, seed=SEED)
            for b in batches:
                for key, v in b.items():
                    merged[key] = merged.get(key, 0) + v
            return merged, len(batches)

        def run():
            if p["mode"] == "split":
                return run_split()
            merged = {}
            for i, s in enumerate(parts):
                if s:
                    for key, v in qumo.sample(c, shots=s, seed=SEED + i, device="cpu", method="statevector").items():
                        merged[key] = merged.get(key, 0) + v
            return merged, len(parts)
    run()
    times, counts, replicas = [], None, 0
    for _ in range(p["reps"]):
        t = time.perf_counter()
        counts, replicas = run()
        times.append(time.perf_counter() - t)
    return {"seconds": statistics.median(times), "times": times, "replicas": replicas}, {"counts": counts}


def task_train(sdk, p):
    n, edges, layers, cfg = p["nodes"], [tuple(e) for e in p["edges"]], p["layers"], p["config"]
    if sdk == "polypus":
        import polypus
        polypus.calibrate_parallel_threshold()

        def ansatz(measure):
            qc = polypus.Circuit(n)
            for q in range(n):
                qc = qc.h(q)
            for l in range(layers):
                for a, b in edges:
                    qc = qc.cx(a, b).rz(b, polypus.Param(2 * l)).cx(a, b)
                for q in range(n):
                    qc = qc.rx(q, polypus.Param(2 * l + 1))
            return qc.measure_all() if measure else qc
        opt_name, cost_name = cfg.split("+")
        if cost_name == "callable":  # the Python cost of the examples; counts keys have qubit 0 rightmost
            cost = lambda key: sum(1 for a, b in edges if key[n - 1 - a] != key[n - 1 - b])  # noqa: E731
        else:  # cut = sum over edges of (1 - z_a z_b) / 2, evaluated inside Polypus
            cost = polypus.Ising(n, couplings=[(a, b, -0.5) for a, b in edges], constant=len(edges) / 2)
        gens, pop = p["generations"], p["population"]
        if opt_name == "DE":
            method = polypus.DE(generations=gens, population_size=pop, tolerance=p["tolerance"])
        elif opt_name == "PSO":
            method = polypus.PSO(generations=gens, population_size=pop, bounds=(0.0, 3.141592653589793), tolerance=p["tolerance"])
        else:
            raise SystemExit(f"unknown Polypus optimizer {opt_name}")
        circ = ansatz(True)
        t = time.perf_counter()
        r = polypus.train(circ, method, shots=p["shots"], n_qpus=p["n_qpus"], dimensions=2 * layers,
                          expectation_function=cost, infrastructure="local", nodes=1,
                          cores_per_qpu=p["cores_per_qpu"], id="bench",
                          backend="polypus", seed=p["seed"])
        dt = time.perf_counter() - t
        info = {"seconds": dt, "iterations": r.iterations_run, "converged": bool(r.converged),
                "own_fitness": float(r.best_fitness), "circuit_evals": None}
        return info, {"qasm": ansatz(False).to_qasm2(list(r.best_params))}
    sys.path.insert(0, os.path.join(ROOT, "python"))
    import qumo
    t = time.perf_counter()
    r = qumo.qaoa_maxcut(edges, num_nodes=n, p=layers, method=cfg, shots=p["shots"], seed=p["seed"])
    dt = time.perf_counter() - t
    a = qumo.qaoa_maxcut_ansatz(edges, p=layers, num_nodes=n)
    vals = {f"gamma[{i}]": float(r["gammas"][i]) for i in range(layers)}
    vals.update({f"beta[{i}]": float(r["betas"][i]) for i in range(layers)})
    info = {"seconds": dt, "iterations": None, "converged": None, "own_fitness": float(r["expected_cut"]),
            "circuit_evals": int(r["circuit_evals"]), "native_seconds": float(r["wall_time_s"])}
    return info, {"qasm": a.bind(vals).to_qasm2()}


def main():
    sdk, task, p, out = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])), sys.argv[4]
    res = {"sdk": sdk, "task": task, "status": "ok"}
    try:
        info, artefact = (task_shots if task == "shots" else task_train)(sdk, p)
        res.update(info)
        json.dump(artefact, open(out, "w"))
    except Exception as e:  # noqa: BLE001 - the driver records what the SDK refused
        res.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
