# QUMO documentation

Start with [Getting started](guides/getting-started.md). Then pick by what you want to do.

## Your first hour

1. [Getting started](guides/getting-started.md): install and build (about 850 MB and a few minutes).
2. [Tutorial: your first hour](guides/tutorial.md): eight steps with the CLI, Mojo and Python (the `qumo` package, [QUMO from Python](guides/python.md)): Bell pair, drawing, state vector, parameters and expectation values, noise, compiling for a device, Grover and VQE. Every snippet is complete and shows its output.
3. The five "Start here" examples in [examples/README.md](../examples/README.md).
4. Already know Qiskit, Cirq, Braket or PennyLane? [From Qiskit, Cirq or PennyLane](guides/from-qiskit.md), [From Cirq](guides/from-cirq.md), and [From Amazon Braket](guides/from-braket.md) map the calls and move circuits with OpenQASM.

For research use: the reference by module below, [Extending QUMO](guides/extending.md), the benchmark reports, and [CITATION.cff](../CITATION.cff).

Read all of it in the browser, with search: `make docs`, then open http://127.0.0.1:8791/read. The public copy, https://qumostack.com, is rebuilt and deployed on every merge to `main` (`.github/workflows/site.yml`).

## I want to use QUMO

| Goal | Read |
|---|---|
| Install, build, run the CLI / MCP server / Python | [Getting started](guides/getting-started.md) |
| Learn step by step | [Tutorial: your first hour](guides/tutorial.md) |
| Use QUMO from Python: circuits, NumPy results, Jupyter | [QUMO from Python](guides/python.md) |
| Translate from Qiskit, Cirq, Braket or PennyLane | [From Qiskit, Cirq or PennyLane](guides/from-qiskit.md), [From Cirq](guides/from-cirq.md), [From Amazon Braket](guides/from-braket.md) |
| Add a gate, noise channel, compiler pass, decoder or target | [Extending QUMO](guides/extending.md) |
| Browse runnable examples by topic | [examples/CATALOG.md](../examples/CATALOG.md), [examples/README.md](../examples/README.md) |
| Drive QUMO from an LLM agent (MCP, JSON, error codes) | [Agent reference](reference/agent-reference.md), [AI-native interface](reference/ai-native.md), [Error and warning codes](reference/errors.md), [llms.txt](../llms.txt) |
| Run on quantum hardware (IBM Quantum, Quantinuum and others) | [Hardware plugins](guides/hardware-plugins.md) |
| Run on NVIDIA, AMD or Apple GPUs | [GPU](guides/gpu.md) |
| Use the AI agents that keep QUMO current | [QUMO agents](guides/agents.md) |
| Work on QUMO with agents: features, issues, improvements, research, new agents | [Agentic workflow](guides/agentic-workflow.md) |

## Reference, by module

| Module | Doc |
|---|---|
| `qumo.ir`, classical variables and `while` | [Control flow and classical variables](reference/control-flow.md) |
| `qumo.device` (`Target`, `parse_target`) | [Compiler](reference/compiler.md#targets-qumodevicetarget), [Extending QUMO](guides/extending.md#5-a-target) |
| `qumo.compiler` | [Compiler](reference/compiler.md), [Compiler passes](reference/passes.md) (generated: every pass, alias and argument), [AI transpiler](reference/ai-transpiler.md) |
| `qumo.sim`, noise channels and `#pragma qumo` noise syntax | [Simulation](reference/simulation.md) |
| `qumo.noise` (`NoiseModel`, characterization, readout mitigation, M3) | [Error correction](reference/qec.md#characterization-qumonoisecharacterization) |
| `qumo.gpu` | [GPU](guides/gpu.md) |
| `qumo.algorithms` | [Algorithms](reference/algorithms.md), [Quantum machine learning](reference/qml.md) |
| `qumo.qec` | [Error correction](reference/qec.md) |
| `qumo.ft` | [Fault-tolerant programming](reference/ft.md) |
| `qumo.ai`, CLI, MCP | [AI-native interface](reference/ai-native.md), [Error and warning codes](reference/errors.md) |

## Design

- [Architecture](reference/architecture.md): layers and design decisions.
- [Framework analysis](research/frameworks.md): analysis of the 8 reference frameworks and the synthesis.
- [Framework updates](research/framework-updates.md): features tracked across frameworks (done, deferred, skipped).
- [Plan: tsim and bloqade-analog](research/plans/tsim-bloqade.md): research on tsim and bloqade-analog and a proposed integration (nothing implemented).
- [QiliSDK mapping](research/qilisdk-mapping.md): qilisdk to QUMO mapping.
- [Project review](research/project-review.md): review of architecture, ease of use and performance (2026-11-12).
- [QuEra / Bloqade review](research/quera-review.md): review of QuEra's Bloqade stack and what QUMO can learn from it.
- [Plan: hardware layer](research/plans/hardware-layer.md): plan to merge the two hardware layers into one (not implemented).
- [Plan: quantum channels as circuit instructions](research/plans/quantum-channels.md): exploratory SOTA proposal for first-class CPTP channel instructions and compiler lowering (not implemented).

## Benchmarks

- [Qiskit Benchpress results](benchmarks/benchpress.md): QUMO on Qiskit Benchpress.
- [Benchpress bias audit](benchmarks/benchpress-bias.md): audit of Benchpress for bias.
- [Hardware-neutral compiler benchmark](benchmarks/neutral.md): hardware-neutral compiler comparison.
- [Polypus CPU benchmark](benchmarks/polypus.md): CPU state-vector simulation against Polypus.
- [Polypus distributed benchmark](benchmarks/polypus-distributed.md): shots over simulated QPUs and QAOA training, QUMO and Polypus.
- [Simulation](reference/simulation.md), [GPU](guides/gpu.md): simulator and GPU numbers.
- [Benchmarking on cloud GPUs](benchmarks/cloud-gpus.md): Colab, ROCm and any GPU host.

## Contributing

- [CONTRIBUTING](../CONTRIBUTING.md): setup, tests, adding an example, reporting benchmark results.
- [Mojo guide](guides/mojo-guide.md): the Mojo 1.3 dialect QUMO uses.
- [Extending QUMO](guides/extending.md): where the extension points are and which ones need core edits.
- [CHANGELOG](../CHANGELOG.md): what changed, by pull request.
- Tests: `make test` (Mojo), `make test-python` (the Python package), `make test-py` (every Python test); examples: `make examples`; docs link & frontmatter check: `make check-docs`; all targets: `make help`.
- Documentation layout: `docs/` is organised into `guides/`, `reference/`, `benchmarks/`, `research/` (with `research/plans/`), and `website/` (the landing page assets for [qumostack.com](https://qumostack.com)). Every page carries YAML frontmatter (`title`, `section`, `status`, and optional `aliases` for redirects) checked by `make check-docs`.

## File names and links

- Place documents in lowercase `kebab-case.md` under `docs/guides/`, `docs/reference/`, `docs/benchmarks/`, or `docs/research/` (with plans in `docs/research/plans/`). The landing page lives in `docs/website/`.
- Every page under `docs/<section>/` carries YAML frontmatter (`title`, `section`, `status`, and optional `aliases` for old paths that redirect in the web reader and Cloudflare `_redirects`).
- Add a new document to this page and to the sidebar (`NAV` in `tools/docs_site.html`).
- Link with a relative path and the document's title as text: `[Simulation](reference/simulation.md)`, not the file name.
- After moving or renaming a file or heading, run `make check-docs`: it checks relative links, heading anchors, and YAML frontmatter. CI runs it on every pull request.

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

The package layering (which package may import which) and where the modules that moved now live are in [Architecture](reference/architecture.md#package-layering).
