<p align="center">
  <a href="https://qumostack.com"><img src="docs/website/logo-wordmark.svg" alt="QUMO" width="320"></a>
</p>

<p align="center">
  <a href="https://qumostack.com">Website</a> ·
  <a href="https://qumostack.com/read">Web Docs</a> ·
  <a href="https://qumostack.com/read#d-docs-guides-getting-started">Getting started</a> ·
  <a href="https://qumostack.com/read#d-docs-guides-tutorial">Tutorial</a> ·
  <a href="https://qumostack.com/read#d-docs-reference-agent-reference">For AI agents</a> ·
  <a href="examples/CATALOG.md">Examples</a>
</p>

# QUMO v0.8.5

A hardware-neutral, AI-native Quantum software stack written in [Mojo](https://mojolang.org) (**QU**ANTUM+**MO**JO). One language, one binary: circuits, compiler, simulators, GPU Compute kernels, Error-Correction/Fault-Tolerance and an MCP server for AI Agents as interface. It takes the best ideas of Qiskit, TKET, CUDA-Q, PennyLane, Cirq, Q#, Amazon Braket and Qibo ([analysis](docs/research/frameworks.md)).

No vendor is a default: targets are data, and presets are named by modality (superconducting, trapped ion, neutral atom, abstract).

## Who is it for

QUMO is a research project for people who want to learn, teach, experiment and build with Quantum + AI. Pick a route:

- **Learn** (students, hobby developers, teachers): the [tutorial](docs/guides/tutorial.md) goes from a Bell pair to Grover and VQE in about an hour, with every command and its expected output. Then try the five "Start here" [examples](examples/README.md).
- **Research**: the module reference in [docs/README.md](docs/README.md), [how to extend QUMO](docs/guides/extending.md) (gates, noise channels, passes, decoders, targets, orchestrate), the benchmark reports with their disclosure sections, and [how to cite](#citing-and-contributing).
- **Work in Python**: `import qumo` gives a circuit builder, simulators, the compiler and the research drivers, with NumPy arrays out; the computation runs in the compiled Mojo core. [QUMO from Python](docs/guides/python.md).
- **Coming from another SDK**: [From Qiskit, Cirq or PennyLane](docs/guides/from-qiskit.md), [From Cirq](docs/guides/from-cirq.md), and [From Amazon Braket](docs/guides/from-braket.md) map the calls you know to QUMO and show how to move circuits across with OpenQASM.

## Quick start

Needs macOS 15+ (Apple silicon) or Linux, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ANFAIA/QUMO.git && cd QUMO
make setup        # Mojo 1.3 toolchain in .venv
make cli          # build/qumo : CLI + MCP server
build/qumo run examples/foundations/bell.qasm --shots 1000 --seed 7
```

`make setup` installs about 850 MB into `.venv`; `make cli` takes about a minute. `make help` lists the build targets. On Windows, use WSL2: a user has run QUMO that way. The Mojo toolchain has no native Windows wheel ([platforms](docs/guides/getting-started.md#platforms)).

From Python only, no clone is needed: `pip install pyqumo` ([below](#quick-start)).

The same binary compiles a circuit for a device, runs it on a noisy model of that device, and runs a small VQE:

```bash
build/qumo transpile examples/foundations/bell.qasm --target grid:2x2/sc_cz
build/qumo emulate examples/foundations/bell.qasm --target superconducting_grid:2x2 --shots 1000
build/qumo vqe "Z0 Z1 + 0.5*X0 + 0.5*X1"
build/qumo convert examples/foundations/bell.qasm --to qir -o bell.ll
```

The last line writes the circuit as QIR (Base Profile, LLVM text) for QIR runtimes such as qir-runner and the QDK simulator.

`build/qumo --help` lists the commands and `build/qumo <command> --help` their options. An option a command does not know is an error, never ignored.

**From Python** ([QUMO from Python](docs/guides/python.md)): install [`pyqumo`](https://pypi.org/project/pyqumo/) from PyPI and write circuits with gate methods. The import name is `qumo`.

```bash
pip install pyqumo                # or: uv pip install pyqumo
```

The wheels cover macOS 13+ on Apple silicon, and Linux with glibc 2.34+ on x86_64 (AVX2) or aarch64. In a clone, use your own build instead: `make py && pip install -e .`

```python
import qumo

bell = qumo.Circuit(2).h(0).cx(0, 1).measure_all()
print(qumo.sample(bell, shots=1000))
```

```
1000 shots, 2 outcome(s), statevector:static
  11       504  0.5040  ####################
  00       496  0.4960  ####################
```

**From Mojo**, one import brings the names a first program needs. Save this as `my.mojo` and run `.venv/bin/mojo run -I . my.mojo` from the repository root; it prints `{"00": 496, "11": 504}`:

```mojo
from qumo import *


def main() raises:
    var c = Circuit(2)
    c.h(0)
    c.cx(0, 1)
    c.measure_all()
    print(sample_auto(c, 1000))
```

**From an AI agent**, paste this into your coding agent:

```text
Set up QUMO from https://github.com/ANFAIA/QUMO and read its skill.
```

The skill is [skills/qumo/SKILL.md](skills/qumo/SKILL.md): how to install QUMO, which interface to pick, a table of what to write and what not to, every MCP tool, and recipes whose commands the checks run. To install it yourself:

| Where | Command |
|---|---|
| Claude Code 2.1.275 or later | `/plugin install qumo --marketplace ANFAIA/QUMO` |
| Any agent with a skills folder, from a clone | `make install-skills` (links it into `~/.claude/skills`; `SKILLS_DEST=dir` for another folder) |
| MCP tools in the agent | `claude mcp add qumo -- /abs/path/to/QUMO/build/qumo mcp` |

To work on QUMO itself with an agent, add the contributor skills: `/plugin install qumo-contrib --marketplace ANFAIA/QUMO`, or `make install-skills SKILLS_ARGS=--all`.

Full install, update, GPU and hardware steps: [Getting started](docs/guides/getting-started.md).

## What is inside

| Module | What it does |
|---|---|
| `qumo.ir` | Circuit IR, `Program` (`while`, classical variables), symbolic parameters, OpenQASM 2/3, QIR export (Base Profile) |
| `qumo.device` | `Target`: coupling graph, native basis, errors and durations, one-line specs (`parse_target`) |
| `qumo.compiler` | Compiles for any `Target`: text-spec pass pipelines ([Compiler passes](docs/reference/passes.md)), SABRE routing, KAK, AI transpiler |
| `qumo.sim` | State vector (SIMD, threads), stabilizer tableau, Pauli-frame sampler, density matrix, matrix product states, Pauli propagation, adaptive shot stopping |
| `qumo.noise` | `NoiseModel` from calibration data, randomized benchmarking, T1/Ramsey fits, readout mitigation (tensored and M3) |
| `qumo.gpu` | One Mojo source for NVIDIA, AMD and Apple GPUs |
| `qumo.exec` | Sampler/Estimator primitives, HEFT orchestration over CPU/GPU/QPU (resource estimation: `qumo.compiler.resources`; simulator selection: `qumo.gpu.dispatch`; device emulation: `qumo.noise.emulate`) |
| `qumo.algorithms` | QFT, Grover, QPE, Trotter (with error bounds), UCCSD (real and complex excitations), gradients, VQE, QAOA, QML |
| `qumo.qec`, `qumo.ft` | Surface codes, decoders (with complementary-gap soft output), detector error models, exact circuit distance; fault-tolerant programming |
| `qumo.ai`, `cli/` | JSON everywhere, stable `QM-Exxx` error codes with hints, MCP server, CLI |
| `qumo.core`, `qumo.net`, `qumo.bench`, `qumo.testing` | Support code: JSON, the seeded `Rng`, complex SVD, native HTTP/TLS client used by the vendor clients of `plugins/hardware/native`, benchmark circuit generators, `CheckLog` for machine-checked examples and an exact decimal-to-double check for tests |
| `plugins/hardware` | Run compiled circuits on IBM Quantum, Quantinuum, IonQ (simulator), qBraid and SpeQtrum (no remote submission without `--yes`); native Mojo vendor clients in `native/qumo_hw` |
| `agents/` | AI agents that keep QUMO current: a Python package (`agents/qumo_agents`, on deepagents) and a native Mojo harness (`agents/mojo/`) |

### What you need and what you can ignore

| Group | Directories | Needed for |
|---|---|---|
| Core | `qumo/` (the library), `cli/` (the `qumo` tool and MCP server), `python/` (the `qumo` Python package and the `qumo_py` extension under it), `tests/`, `docs/` | everything; this is all the tutorial uses |
| Optional | `examples/` (runnable, checked examples), `plugins/` (hardware providers), `agents/` (AI agents), `bench/` (benchmark harnesses and results) | learning by example, real devices, reproducing the numbers below |
| Research | `rl/` (native Mojo reinforcement-learning stack that trains the AI-transpiler models), `models/` (the trained models, loaded only by the AI transpiler) | the AI transpiler ([AI transpiler](docs/reference/ai-transpiler.md)); nothing else depends on them |

### New in 0.8.0

| Feature | Module | Doc | Example |
|---|---|---|---|
| Mojo 1.3.0 & MAX 26.8.0 migration: tracked pointer origins in parallel closures, `Optional`-based string search, shortest round-trip `Float64` formatting, updated GPU host APIs | `qumo/`, `cli/`, `rl/`, `agents/` | [Mojo guide](docs/guides/mojo-guide.md) | |
| PyPI package (`pyqumo`) with macOS Apple silicon and Linux (`x86_64` AVX2, `aarch64`) wheels | `python/qumo` | [QUMO from Python](docs/guides/python.md) | |
| Integer adders `cuccaro_adder` (one ancilla) and `gidney_adder` (measured uncomputation), and compute-act-uncompute circuits with `conjugate` and `controlled_conjugate` | `qumo.algorithms.arithmetic`, `qumo.ir.mc` | [Algorithms](docs/reference/algorithms.md) | [integer_adders](examples/algorithms/integer_adders.mojo) |
| Complementary-gap calibration: logistic MLE slope fit (`fit_gap_slope`), `residual_risk`, risk-budget `gate_threshold`, and asymptotic limits | `qumo.qec.gap_calibration` | [Error correction](docs/reference/qec.md) | [gap_calibration](examples/error_correction/gap_calibration.mojo) |
| Hot-path optimizations across compiler/routing (VF2++, `post_layout`, SABRE), OpenQASM 2/3 & QIR, QEC/stabilizer/frame paths, and RL GEMM/PPO (bit-exact where noted) | `qumo.compiler`, `qumo.ir`, `qumo.qec`, `qumo.sim`, `rl/qrl` | [Compiler](docs/reference/compiler.md) | |
| Safety, bounds, NaN/overflow, and spec-compliance hardening across OpenQASM 2/3, QIR, Program IR, QEC/Stim/DEM, and routing | `qumo.ir`, `qumo.qec`, `qumo.compiler` | [Error and warning codes](docs/reference/errors.md) | |
| Hardened paper-to-code example checks (SEM reporting, tightened tolerances) and parallelized PR test shards (`JOBS=4`) | `examples/`, `Makefile` | [Example catalog](examples/CATALOG.md) | [mipt_long_range_qcmi](examples/simulation/mipt_long_range_qcmi.mojo) |

The full list is in the [changelog](CHANGELOG.md).

## From paper to code

Recent examples that check selected formulas or small instances from a research paper, newest first
(see each file's header for what is not reproduced). All the examples are in the
[catalogue](examples/CATALOG.md); [open an issue](https://github.com/ANFAIA/QUMO/issues) to suggest a paper.

| Paper | Authors | Example |
|---|---|---|
| [Nishimori-Calibrated Decoding Cascades for Topological Quantum Codes](https://arxiv.org/abs/2612.20553) | Chen, Deng, Chen | [gap_calibration](examples/error_correction/gap_calibration.mojo) |
| [Quantum computational advantage in random-circuit sampling on IBM superconducting quantum computers](https://arxiv.org/abs/2609.28657) | Sedrakyan et al. | [rcs_patch_xeb](examples/simulation/rcs_patch_xeb.mojo) |
| [Benchmarking the computational power of quantum computers](https://arxiv.org/abs/2609.12146) | Proctor et al. | [quops_polarization_score](examples/noise_and_mitigation/quops_polarization_score.mojo) |
| [Practical Streaming Decoding of Surface Codes on a Single CPU](https://arxiv.org/abs/2612.16049) | Riling Li | [window_paired_shots](examples/error_correction/window_paired_shots.mojo) |
| [Joint Optimization of Shallow Clifford Measurements for Molecular Energy Estimation](https://arxiv.org/abs/2612.17178) | Lu, Liu, Zhu | [shot_allocation](examples/chemistry_and_physics/shot_allocation.mojo) |
| [Quantum conditional mutual information as a probe of measurement-induced entanglement phase transitions](https://arxiv.org/abs/2504.03472) | Otsuka, Seki, Yunoki | [mipt_long_range_qcmi](examples/simulation/mipt_long_range_qcmi.mojo) |
| [Universal dynamics of quantum phase transitions with fractional long-range interactions](https://arxiv.org/abs/2611.05273) | Grabarits, Carr, del Campo | [kibble_zurek_kink_statistics](examples/chemistry_and_physics/kibble_zurek_kink_statistics.mojo) |
| [Identifying Diagonal Clifford-Hierarchy Levels from Stabilizer Rényi Entropy](https://arxiv.org/abs/2612.10212) | Lu, Kuo | [stabilizer_renyi_magic](examples/simulation/stabilizer_renyi_magic.mojo) |
| [Optimal Verification of Graph States with Minimal Measurement Settings](https://arxiv.org/abs/2612.17315) | C. Li, Y. Wu, Z. Li, H. Zhu | [graph_state_verification](examples/algorithms/graph_state_verification.mojo) |
| [Heuristic Quantum Advantage from the Butterfly Effect: OTOCs of Charge-Conserving Circuits on a Trapped-Ion Processor](https://arxiv.org/abs/2612.10163) | Gharibyan et al. | [otoc_charge_conserving](examples/chemistry_and_physics/otoc_charge_conserving.mojo) |
| [Tight Bounds for Magic T-State Preparation](https://arxiv.org/abs/2612.10263) | Gao, Yuan, Yao | [magic_prep_sign_faults](examples/ft/magic_prep_sign_faults.mojo) |

## Results (Apple M5 unless noted)

| Area | Result |
|---|---|
| Qiskit Benchpress (1066 tests) | 1044 pass / 0 fail; 0.863x Qiskit's two-qubit gate count, 2.9x faster (2026-12-10). [Details](docs/benchmarks/benchpress.md) |
| Neutral harness (11 topologies, 4 modalities) | 2Q ratio 0.885 vs Qiskit, 0.877 vs TKET, 0.762 vs Cirq; compiles 4-190x faster (2026-12-10). [Details](docs/benchmarks/neutral.md) |
| State vector, CPU (fp64) | 2.4-6x faster than Qiskit Aer from 20 to 26 qubits on layered and QFT circuits (2026-12-13); at 16 and 18 qubits the result goes from 0.9x (Aer slightly faster) to 4x. [Details](docs/reference/simulation.md) |
| State vector, GPU (fp32) | Apple M5: 26-qubit layered circuit in 0.42 s. NVIDIA/AMD not yet measured with the current engine. [Details](docs/guides/gpu.md) |
| QEC | Detector error model identical to Stim's; MWPM equal to PyMatching; frame sampling 3-4x Stim. [Details](docs/reference/qec.md) |
| VQE | H2 reaches the exact energy (error 1e-14); adjoint gradients 42x faster than parameter shift. [Details](docs/reference/algorithms.md) |

The compiler was tuned on part of these benchmarks and the neutral harness was written by this project; read the disclosure sections of both reports. The Benchpress, neutral-harness and state-vector rows were re-measured on 2026-12-10 to 13 with Mojo 1.2 and Qiskit 2.6.1. The GPU, QEC and VQE rows were measured around 2026-10-13 with Mojo 1.1 and have not been re-measured; each linked report states its own date and versions.

### Benchmark by SDK

The charts below do not come from Benchpress. They come from the neutral harness of this repository (`bench/neutral`: 704 circuit and target pairs at each of two optimization levels, QUMO, Qiskit, TKET and Cirq), mean of four sequential runs of 2026-12-10 on a machine that was not idle (load average 2 to 6), so absolute times are indicative and the ratios are what to read. At the default level QUMO compiles 5.6x faster than Qiskit, 72x faster than Cirq and 190x faster than TKET (geometric mean over the pairs both compiled; 2.8x, 37x and 152x at the max level). Cirq compiled 379 of the 704 pairs, so its figures cover those only. Peak memory includes memory the worker process kept from earlier jobs, so compare SDKs with each other rather than reading it as the cost of one compile. Every figure is on one page, [bench/results/web/index.html](bench/results/web/index.html) (open it in a browser). Read the disclosure section of [Hardware-neutral compiler benchmark](docs/benchmarks/neutral.md): this harness was written by this project.

![Compile throughput per SDK](bench/results/readme/throughput.png)

![Memory per worker](bench/results/readme/memory.png)

Each SDK in its own container, built the way it would ship: a scratch image with only the interpreter or binary, the SDK and its libraries, run as a non-root user. Each run optimizes a Bell circuit for a device and simulates it; this is a measurement of this repository, not a Benchpress test. Time and CPU include starting the interpreter and importing the SDK. The Dockerfiles and the measuring script are in [docker/sdk-bell](docker/sdk-bell).

![Container cost of one SDK run](bench/results/readme/containers.png)

### Against Qiskit Benchpress

[Benchpress](https://github.com/Qiskit/benchpress) is Qiskit's compilation benchmark. These runs are of 2026-12-10, all on Benchpress commit `4c04b38` with its default configuration (`fake_torino` and the all-to-all, square, heavy-hex and linear topologies), on a machine that was not idle. QUMO is called through a Benchpress gym of this repository; Qiskit, TKET and Cirq through Benchpress' own gyms. Ratios are geometric means of QUMO / other over the tests both completed; the charts group them per suite and topology.

| Benchpress gym | Completed, of 1066 | QUMO time | QUMO two-qubit gates |
|---|---:|---:|---:|
| Qiskit | 1044 (22 skipped: circuit too large) | 0.35x | 0.86x |
| TKET | 801 (232 cut at 60 s, 33 without a result) | 0.003x | 0.69x |
| Cirq | 10 (1054 not implemented, 2 fail) | no transpile tests | no transpile tests |

TKET ran with a limit of 60 s per test ([bench/benchpress/run_per_test.py](bench/benchpress/run_per_test.py)); QUMO, Qiskit and Cirq ran without one. The tests TKET did not finish are not in its ratios. The headline numbers are also in [Qiskit Benchpress results](docs/benchmarks/benchpress.md).

![Benchpress transpile time, QUMO against Qiskit](bench/results/charts/benchpress_time_ratio.png)

![Benchpress two-qubit gates, QUMO against Qiskit](bench/results/charts/benchpress_2q_ratio.png)

![Benchpress transpile time, QUMO against TKET](bench/results/charts/benchpress_tket_time_ratio.png)

![Benchpress two-qubit gates, QUMO against TKET](bench/results/charts/benchpress_tket_2q_ratio.png)

Benchpress' Cirq gym implements no transpilation test, so the only comparison with Cirq it allows is over these ten:

![Benchpress tests implemented by the Cirq gym](bench/results/charts/benchpress_cirq_tests.png)

## Documentation

The full map is [docs/README.md](docs/README.md), and every page is readable with search on the web at [qumostack.com/read](https://qumostack.com/read) (website source in [docs/website/](docs/website/)). Common entry points:

- Website: [qumostack.com](https://qumostack.com) · Web documentation reader: [qumostack.com/read](https://qumostack.com/read).
- [Getting started](docs/guides/getting-started.md) ([web](https://qumostack.com/read#d-docs-guides-getting-started)): install, CLI, MCP, Python, GPU, hardware.
- [Tutorial](docs/guides/tutorial.md) ([web](https://qumostack.com/read#d-docs-guides-tutorial)): the first hour, step by step, in the CLI, Python and Mojo.
- [QUMO from Python](docs/guides/python.md) ([web](https://qumostack.com/read#d-docs-guides-python)): the `qumo` package: circuits, simulation, compilation, research drivers.
- [From Qiskit, Cirq or PennyLane](docs/guides/from-qiskit.md) ([web](https://qumostack.com/read#d-docs-guides-from-qiskit)), [From Cirq](docs/guides/from-cirq.md) ([web](https://qumostack.com/read#d-docs-guides-from-cirq)), and [From Amazon Braket](docs/guides/from-braket.md) ([web](https://qumostack.com/read#d-docs-guides-from-braket)): mapping tables and OpenQASM round trips.
- [Extending QUMO](docs/guides/extending.md) ([web](https://qumostack.com/read#d-docs-guides-extending)): custom gates, noise channels, passes, decoders, targets.
- [Examples](examples/CATALOG.md) ([web](https://qumostack.com/read#d-examples-catalog)): every example by category, with its original source.
- [Architecture](docs/reference/architecture.md) ([web](https://qumostack.com/read#d-docs-reference-architecture)) and [framework analysis](docs/research/frameworks.md) ([web](https://qumostack.com/read#d-docs-research-frameworks)).
- [Agent reference](docs/reference/agent-reference.md) ([web](https://qumostack.com/read#d-docs-reference-agent-reference)), [AI-native interface](docs/reference/ai-native.md), [error codes](docs/reference/errors.md), [llms.txt](llms.txt).
- [Agents](docs/guides/agents.md) ([web](https://qumostack.com/read#d-docs-guides-agents)).
- [Contributing](CONTRIBUTING.md) and the [Mojo dialect guide](docs/guides/mojo-guide.md); [changelog](CHANGELOG.md).

## Status

Research prototype (version string 0.8.5, no tagged release yet). APIs are small and documented but may change, and Mojo itself moves quickly. In progress: measuring the GPU engine on NVIDIA/AMD, parity with Qiskit on the densest 100+ qubit circuits, and real-hardware submission (the plugins are tested offline only).

## Citing and contributing

If you use QUMO in research, cite it with the metadata in [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button) and state the commit you used: the project has no tagged release yet. To report a bug, propose a feature or submit a benchmark result, use the issue templates; [CONTRIBUTING.md](CONTRIBUTING.md) explains how to run the tests, add an example and report numbers reproducibly.

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution; third-party benchmark circuits in `bench/neutral/circuits` keep their own licenses.
