# QUMO documentation

Start with [Getting started](GETTING_STARTED.md). Then pick by what you want to do.

## Your first hour

1. [Getting started](GETTING_STARTED.md): install and build (about 850 MB and a few minutes).
2. [Tutorial](TUTORIAL.md): eight steps with the CLI, Mojo and Python (the `qumo` package, [QUMO from Python](PYTHON.md)): Bell pair, drawing, state vector, parameters and expectation values, noise, compiling for a device, Grover and VQE. Every snippet is complete and shows its output.
3. The five "Start here" examples in [examples/README.md](../examples/README.md).
4. Already know Qiskit, Cirq or PennyLane? [Coming from Qiskit, Cirq or PennyLane](FROM_QISKIT.md) maps the calls and moves circuits with OpenQASM.

For research use: the reference by module below, [Extending QUMO](EXTENDING.md), the [benchmarks](#benchmarks), the [reviews](#reviews) and [CITATION.cff](../CITATION.cff).

Read all of it in the browser, with search: `make docs`, then open http://127.0.0.1:8791/read. The public copy, https://qumostack.com, is rebuilt and deployed on every merge to `main` (`.github/workflows/site.yml`).

## I want to use QUMO

| Goal | Read |
|---|---|
| Install, build, run the CLI / MCP server / Python | [Getting started](GETTING_STARTED.md) |
| Learn step by step | [Tutorial](TUTORIAL.md) |
| Use QUMO from Python: circuits, NumPy results, Jupyter | [QUMO from Python](PYTHON.md) |
| Translate from Qiskit, Cirq or PennyLane | [Coming from Qiskit, Cirq or PennyLane](FROM_QISKIT.md) |
| Add a gate, noise channel, compiler pass, decoder or target | [Extending QUMO](EXTENDING.md) |
| Browse runnable examples by topic | [examples/CATALOG.md](../examples/CATALOG.md), [examples/README.md](../examples/README.md) |
| Drive QUMO from an LLM agent (MCP, JSON, error codes) | [Agent reference](AGENT_REFERENCE.md), [AI-native interface](AI_NATIVE.md), [Error and warning codes](ERRORS.md), [llms.txt](../llms.txt) |
| Run on quantum hardware (IBM Quantum, Quantinuum and others) | [Hardware plugins](HARDWARE_PLUGINS.md) |
| Run on NVIDIA, AMD or Apple GPUs | [GPU](GPU.md) |
| Use the AI agents that keep QUMO current | [QUMO agents](AGENTS.md) |

## Reference, by module

| Module | Doc |
|---|---|
| `qumo.ir`, classical variables and `while` | [Control flow](CONTROL_FLOW.md) |
| `qumo.device` (`Target`, `parse_target`) | [Compiler](COMPILER.md#targets-qumodevicetarget), [Extending QUMO](EXTENDING.md#5-a-target) |
| `qumo.compiler` | [Compiler](COMPILER.md), [Compiler passes](PASSES.md) (generated: every pass, alias and argument), [AI transpiler](AI_TRANSPILER.md) |
| `qumo.sim`, noise channels and `#pragma qumo` noise syntax | [Simulation](SIMULATION.md) |
| `qumo.noise` (`NoiseModel`, characterization, readout mitigation, M3) | [Error correction](QEC.md#characterization-qumonoisecharacterization) |
| `qumo.gpu` | [GPU](GPU.md) |
| `qumo.algorithms` | [Algorithms](ALGORITHMS.md), [Quantum machine learning](QML.md) |
| `qumo.qec` | [Error correction](QEC.md) |
| `qumo.ft` | [Fault-tolerant programming](FT.md) |
| `qumo.ai`, CLI, MCP | [AI-native interface](AI_NATIVE.md), [Error and warning codes](ERRORS.md) |

## Design

- [Architecture](ARCHITECTURE.md): layers and design decisions.
- [qilisdk mapping](QILISDK_MAPPING.md): what QUMO implements of qilisdk, and under which names.

## Benchmarks

Reports and guides, all named `BENCHMARK_*.md`. Raw results and generated tables are in [`bench/results/`](../bench/results/).

| Document | What it holds |
|---|---|
| [Benchmark: hardware-neutral compilers](BENCHMARK_NEUTRAL.md) | QUMO, Qiskit, TKET and Cirq on 11 topologies |
| [Benchmark: Benchpress](BENCHMARK_BENCHPRESS.md) | QUMO on Qiskit Benchpress |
| [Benchmark: Benchpress bias audit](BENCHMARK_BENCHPRESS_BIAS.md) | is Benchpress biased toward Qiskit? |
| [Benchmark: Polypus, state vector](BENCHMARK_POLYPUS.md) | CPU state-vector simulation against Polypus |
| [Benchmark: Polypus, distributed shots](BENCHMARK_POLYPUS_DISTRIBUTED.md) | shots over simulated QPUs and QAOA training, against Polypus |
| [Benchmark: cloud GPUs](BENCHMARK_CLOUD_GPUS.md) | how to benchmark on Colab, ROCm and any GPU host |

Simulator and GPU numbers are in the module pages: [Simulation](SIMULATION.md), [GPU](GPU.md). The AI transpiler against IBM's: [bench/ai_vs_ibm](../bench/ai_vs_ibm/README.md).

## Reviews

Reviews of QUMO and of other projects, all named `REVIEW_*.md`.

| Document | What it holds |
|---|---|
| [Review: QUMO project](REVIEW_PROJECT.md) | architecture, ease of use and performance of QUMO (2026-11-12) |
| [Review: reference frameworks](REVIEW_FRAMEWORKS.md) | the 8 frameworks QUMO draws from, and the synthesis |
| [Review: framework updates](REVIEW_FRAMEWORK_UPDATES.md) | features tracked across frameworks: done, deferred, skipped |
| [Review: QuEra](REVIEW_QUERA.md) | QuEra's repositories, and how to support its hardware (a proposal) |

## Plans

Proposals that are not implemented, all named `PLAN_*.md`.

| Document | What it holds |
|---|---|
| [Plan: hardware layer](PLAN_HARDWARE_LAYER.md) | merge the two hardware layers into one |
| [Plan: tsim and bloqade-analog](PLAN_TSIM_BLOQADE.md) | research on both packages and a proposed integration |

## Contributing

- [CONTRIBUTING](../CONTRIBUTING.md): setup, tests, adding an example, reporting benchmark results.
- [Mojo guide](MOJO_GUIDE.md): the Mojo 1.3 dialect QUMO uses.
- [Extending QUMO](EXTENDING.md): where the extension points are and which ones need core edits.
- [CHANGELOG](../CHANGELOG.md): what changed, by pull request.
- Tests: `make test` (Mojo), `make test-python` (the Python package), `make test-py` (every Python test); examples: `make examples`; all targets: `make help`.

## File names and links

- A document is one `UPPER_SNAKE_CASE.md` file in `docs/`. A benchmark starts with `BENCHMARK_`, a review with `REVIEW_`, a plan with `PLAN_`. A guide or module reference has no prefix.
- Add a new document to this page and to the sidebar (`NAV` in `tools/docs_site.html`).
- Link with a relative path and the document's title as text: `[Simulation](SIMULATION.md)`, not the file name.
- After moving or renaming a file or a heading, run `make check-docs`: it finds links to files and headings that do not exist. CI runs it on every pull request.

## Repository layout

```
qumo/
  core/        JSON writer and parser, seeded Rng, complex SVD (imports nothing from QUMO)
  ir/          circuit IR, Program (control flow, classical variables), gates, Param, Pauli, OpenQASM 2/3, circuit and program JSON, QIR export
  device/      Target (data): coupling graph, basis, errors, presets, parse_target
  compiler/    text pass pipelines, routing (VF2 + SABRE), KAK, phase folding
  sim/         state vector, stabilizer tableau + branching, Pauli frames, density matrix, MPS, Pauli propagation, adaptive shot stopping
  noise/       NoiseModel, characterization (RB, T1/Ramsey), readout mitigation, M3
  gpu/         MAX GPU kernels and state vector (opt-in: -D QUMO_GPU)
  exec/        orchestration: PUB primitives, HEFT orchestrator
  algorithms/  QFT, Grover, QPE, ansatze, Trotter and its error bound, UCCSD, gradients, optimizers, VQE/QAOA
  ft/          stabilizer codes, logical programs, encoding passes, gadget verification
  qec/         codes, detector error models, decoders, circuit distance, matching gap, Sinter-style experiments
  ai/          JSON, diagnostics, self-description, tool registry, MCP server
  net/         native HTTP/1.1 + TLS client (used by the vendor clients of plugins/hardware/native)
  bench/       benchmark circuit generators
  testing/     CheckLog: machine-readable CHECK lines for tests and examples
  prelude.mojo the names a first program needs, in one import
cli/           qumo CLI: app.mojo (commands, options, help), main.mojo (entry point)
python/        Python package qumo (python/qumo), its tests, and the CPython extension under it (qumo_py.mojo)
plugins/       hardware providers: Python package qumo_hardware and the native Mojo vendor clients (hardware/native/qumo_hw)
agents/        AI agents: deepagents-based Python package and CLI (agents/qumo_agents), native Mojo harness (agents/mojo)
examples/      runnable examples by category
bench/         benchmarks and harnesses
rl/            research: native Mojo RL stack (package qrl) that trains the AI-transpiler models
models/        research: trained AI-transpiler models, loaded only by the AI transpiler
tests/         one test_<module>.mojo per module
docs/          this documentation
```

The package layering (which package may import which) and where the modules that moved now live are in [Architecture](ARCHITECTURE.md#package-layering).
