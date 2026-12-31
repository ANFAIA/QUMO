# Warm-started QAOA with QPU escalation

`ws_qaoa_escalation.py` solves a 12-node weighted MaxCut with warm-started
QAOA (Egger, Marecek, Woerner 2021): a classical warm start on the CPU, exact
adjoint training on the GPU, many cheap shots on a superconducting emulator,
then a few high-fidelity shots on a trapped-ion emulator to verify the best
candidates, and a final local search.

```bash
PYTHONPATH=build/gpu:plugins/hardware bench/.venv/bin/python examples/heterogeneous/qaoa_escalation/ws_qaoa_escalation.py
bench/.venv/bin/python examples/heterogeneous/ai_gpu_qpu.py --offline --problem examples/heterogeneous/problems/maxcut_ws_escalation.json
```

## Pipeline: stage, device, why

| Stage | Device | Why this device |
|---|---|---|
| Goemans-Williamson warm start | CPU (NumPy) | MaxCut SDP by a Burer-Monteiro factorisation (rank 6), best of 10 random hyperplanes: an upper bound and a good cut (23.764 of 24.525 here). |
| Exact training | GPU: `qumo_py.value_and_gradient(device="gpu")`, fp32 (CPU fp64 fallback) | Exact energy and adjoint gradient of the full state per optimiser step: no shot noise, no QPU time. GPU adjoint via a doubled register (see docs/guides/gpu.md). |
| Sampling | QPU: `local:qumo-sim:grid:3x4/sc_cz+noise:superconducting` (emulated) | 4000 cheap shots of the trained circuit; the grid needs SWAPs (81 CZ). |
| Verification | QPU: `local:qumo-sim:all:16/ion_zz+noise:trapped_ion` (emulated) | 400 high-fidelity shots (31 ZZ, no SWAPs): confirms the superconducting top-k candidates and estimates <cut> closer to the ideal value. |
| Local search | CPU | One-flip polish of the confirmed candidates. |

The default graph (`--seed 57`, also in the problem file) was picked because
its warm start misses the optimum. That is not typical: Goemans-Williamson
already finds the optimum on 85 of the graphs of seeds 1 to 100. To count them:

```bash
PYTHONPATH=examples/heterogeneous/qaoa_escalation bench/.venv/bin/python -c "
import ws_qaoa_escalation as W
graphs = [(s, W.random_graph(12, s)) for s in range(1, 101)]
print(sum(W.goemans_williamson(12, e, s)['cut'] > W.brute_force(12, e)[0] - 1e-9 for s, e in graphs))"
```

The example shows how the stages work together, not an advantage of the trained
QAOA: on this graph the untrained circuit (gamma = beta = 0) and a few one-flip
searches from random starts usually reach the optimum too.

Several restarts, and mirrored training starts, end at the same value up to
round-off, which changes with the CPU and the BLAS library. The first one within
a tolerance is used.

## Measured (Apple M5 Pro, 2026-12-30, seed 57, NumPy 2.5.4)

The first command above, three runs with the GPU build and three with the CPU
build (`PYTHONPATH=build:plugins/hardware`). Times are medians of three; the other
results agree in all six runs. One row is older and names its own machine.

| Quantity | Value |
|---|---|
| Max cut (brute force) / SDP bound / GW cut | 24.525 / 25.079 / 23.764 |
| Ideal approximation ratio, p = 1 | WS-QAOA 0.871, standard QAOA 0.808, warm-start state 0.748 |
| <cut>: ideal / superconducting / ion | 21.36 / 20.74 +- 0.04 / 21.23 +- 0.12 |
| Candidates | 7 of the 8 best superconducting samples confirmed by the ion shots; final cut 24.525 = optimum |
| Training, 12 qubits | CPU fp64 0.43 s (78 calls); GPU fp32 0.86 s (179 calls) - below the GPU threshold the CPU wins |
| One value + gradient (p = 2, 3-regular-like graphs), on an Apple M5, 2026-10-17 | 16 qubits: CPU 33 ms, GPU 19 ms; 20 qubits: 224 vs 73 ms; 22 qubits: 1217 vs 232 ms |
| Wall time | 1.2 s (GPU training), 0.7 s (CPU training) |

## Checks

SDP bound >= max cut; GW rounding >= 0.878 x SDP; GPU gradient = CPU fp64
gradient (1e-4); WS-QAOA ratio >= standard QAOA and >= the warm-start
state; best superconducting sample >= GW cut; ion <cut> no further from the
ideal than the superconducting one (3 sigma slack); final cut = brute-force
optimum; no remote submission.

## Limits

The graph is small enough to brute-force (the check needs it); both QPUs
are QUMO's modality-preset emulators; "verification" is statistical (the
ion shots re-sample the same circuit), MaxCut values themselves are checked
classically. `--gpu-device gpu` (default) forces the GPU below its threshold
to exercise it; `auto` applies the threshold.

Sources: Egger, Marecek, Woerner, [Quantum 5, 479 (2021)](https://quantum-journal.org/papers/q-2021-06-17-479/)
([arXiv:2009.10095](https://arxiv.org/abs/2009.10095)); Goemans & Williamson,
[J. ACM 42 (1995)](https://dl.acm.org/doi/10.1145/227683.227684).
