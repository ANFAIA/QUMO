---
title: Agent reference
section: reference
status: reference
aliases: [docs/AGENT_REFERENCE.md]
---

# QUMO for agents

Short reference for an LLM agent that uses QUMO. For depth, follow the links. Contributing to
QUMO itself: [AGENTS.md](../../AGENTS.md). The deepagents harness: [QUMO agents](../guides/agents.md).

## 1. Setup

```bash
make cli                      # build/qumo: CLI + MCP server (CPU)
make py && pip install -e .   # optional: Python package `qumo`
build/qumo version            # qumo 0.8.3
```

MCP client config (stdio, MCP 2025-06-18):

```json
{"mcpServers": {"qumo": {"command": "/abs/path/QUMO/build/qumo", "args": ["mcp"]}}}
```

or `claude mcp add qumo -- /abs/path/QUMO/build/qumo mcp`.

This page as an installable skill: [skills/qumo/SKILL.md](../../skills/qumo/SKILL.md)
(`make install-skills`, or `/plugin install qumo --marketplace ANFAIA/QUMO` in Claude Code).

## 2. Pick an interface

| Need | Use |
|---|---|
| Tool calls from an agent | MCP server, `build/qumo mcp` |
| Shell, scripts | `build/qumo <command> --json` |
| Any MCP tool from the shell | `build/qumo tool <name> '<json>'` |
| Python code | `import qumo` |
| Mojo code | `from qumo import *`, compile with `-I .` |

CLI `--json` output is exactly the MCP tool's `structuredContent`. Same inputs, same seed, same
result everywhere.

## 3. Rules

- **Circuits** are OpenQASM 3.0 text (2.0 accepted). Example:
  `OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] c; h q[0]; cx q[0], q[1]; c = measure q;`
- **Bit order**: qubit k is bit k of the basis index. Bitstrings: leftmost character = highest
  classical bit (Qiskit style).
- **Angles** in radians. Parameters: `input float theta;`, bind with `params` as an array in
  declaration order or `{"theta": 0.1}`.
- **Observables**: `"0.5*Z0 Z1 - 1.2*X0 + 0.3"`, or a dense label `"ZZI"` (leftmost = highest qubit).
- **Determinism**: every random call takes `seed`. Defaults: 1234 for sampling (but `build/qumo run` and `emulate` draw a new seed without `--seed`), 7 for
  transpile / VQE / QAOA, 1 for QEC.
- **Errors**: `QM-Exxx: message (line L, col C). Hint: fix`. Branch on the code, apply the hint,
  look it up with `qumo describe error QM-Exxx` or [Error and warning codes](errors.md). `QM-Wxxx` are warnings.
- **Exact state** (`statevector`, `expectation`) refuses reset, noise or mid-circuit measurement
  (QM-E416). Use `run` (sampling) or `qumo_density`.
- **QUMO-only operations** (noise, detectors) use `#pragma qumo ...` lines.
- **Hardware** submission lives in `plugins/hardware` and needs explicit `--yes`. Never submit
  without the user's approval. No vendor is the default.

## 4. MCP tools

Every tool that takes a circuit accepts exactly one of `qasm`, `circuit` (JSON
`qumo.circuit.v1`), `program` (JSON `qumo.program.v1`); from the CLI also `file`.
Full arguments and an example: `build/qumo tool <name> --help`.

| Tool | Does | Key arguments |
|---|---|---|
| `qumo_validate_qasm` | Parse and lint, every reachable error | `qasm` |
| `qumo_circuit_info` | Depth, gate counts, T-count, flags, lint | `include_lint` |
| `qumo_draw` | Text drawing | `width`, `style` ascii/unicode |
| `qumo_convert` | Re-emit as QASM 3, QASM 2, JSON or QIR | `to` qasm3/qasm2/json/qir |
| `qumo_build_circuit` | Library circuit as QASM | `kind` ghz/qft/iqft/grover/bernstein_vazirani/deutsch_jozsa/qaoa_maxcut/hea/uccsd/h2_ansatz/trotter/..., `args`, `measure` |
| `qumo_run_qasm` | Sample counts | `shots` 1024, `seed`, `params`, `max_qubits` 28 |
| `qumo_run_device` | Sample on CPU or GPU | `device` auto/cpu/gpu, `precision` auto/fp32/fp64 |
| `qumo_statevector` | Exact final state | `max_amplitudes`, `threshold` |
| `qumo_expectation` | Exact Pauli expectation | `observable` (string or array) |
| `qumo_density` | Exact density matrix, noise included, up to 15 qubits | `observable` |
| `qumo_transpile` | Compile for a target | `target` (e.g. `grid:4x4/sc_cz`, `trapped_ion:11`) or `edges` + `num_qubits` + `basis`; `level` 0-3 |
| `qumo_emulate` | Noisy run on a device model | `target`, `compile`, `shots`, `seed` |
| `qumo_estimate_resources` | Logical, NISQ, fault-tolerant cost | `profile`, `physical_error`, `error_budget` |
| `qumo_vqe` | Ground-state energy | `hamiltonian`, `layers`, `optimizer`, `gradient` |
| `qumo_qaoa_maxcut` | MaxCut by QAOA | `graph` (`"0-1,1-2,2-0"`), `p`, `shots` |
| `qumo_qec_memory` | Logical error rate of a code | `code` surface_z/surface_x/repetition, `distance`, `p`, `shots`, `decoder` |
| `qumo_qec_dem` | Stim-format detector error model | `code`, `distance`, `rounds`, `p` |
| `qumo_stim_import` | Read a Stim circuit, find missing detectors | `stim` |
| `qumo_to_pbc` | Pauli-based computation form | `fix_clifford` |
| `qumo_ft_codes` | Fault-tolerant code library | `code` (steane, five_qubit, surface_<d>, ...) |
| `qumo_ft_encode` | Encode a circuit fault-tolerantly | `architecture`, `qec_style` |
| `qumo_ft_verify` | Verify a logical gadget | `semantic_qasm`, `impl_qasm`, `kind` |
| `qumo_gpu_info` | GPU compiled in? Which device, precision | none |
| `qumo_describe` | Gates, errors, capabilities, passes, models | `topic`, `name` |

## 5. Recipes

Validate before running. With one statement per line it lists every error the parser can reach;
`errors_complete` says whether the list is whole (a program written on one line stops at its first error).

```bash
build/qumo validate x.qasm --json
build/qumo run x.qasm --shots 1000 --seed 7 --json
build/qumo expect x.qasm --observable "Z0 Z1" --observable "X0" --json
build/qumo transpile x.qasm --target grid:2x2/sc_cz --level 2 --json
build/qumo emulate x.qasm --target superconducting_grid:2x2 --shots 1000 --json
build/qumo convert x.qasm --to qir -o x.ll
build/qumo tool build_circuit '{"kind":"ghz","args":{"n":3},"measure":true}'
build/qumo tool qaoa_maxcut '{"graph":"0-1,1-2,2-0","p":1}'
build/qumo describe capabilities --json
```

`run` output: `{"counts": {"00": 55, "11": 45}, "shots": 100, "seed": 7, "method": "...", "warnings": [], ...}`.

Validation failure:

```json
{"valid": false, "errors": [{"code": "QM-E510", "message": "unknown gate 'foo'",
  "hint": "run 'qumo describe gates' for the gate set, or define it: ...",
  "line": 1, "col": 27}], "errors_complete": false, "warnings": []}
```

CLI exit codes: 0 ok, 1 failed, 2 usage. Options are strict: an unknown one is QM-E921.

Python:

```python
import qumo
c = qumo.Circuit(2).h(0).cx(0, 1).measure_all()
qumo.sample(c, shots=1024, seed=1234)        # dict of counts, .method
qumo.expectation(qumo.Circuit(2).h(0).cx(0, 1), "Z0 Z1")   # 1.0
qumo.transpile(c, "grid:2x2/sc_cz", level=2).circuit
# failures raise qumo.QumoError with .code, .message, .hint
```

Mojo:

```mojo
from qumo import Circuit, sample_auto

def main() raises:
    var c = Circuit(2)
    c.h(0)
    c.cx(0, 1)
    c.measure_all()
    print(sample_auto(c, 1024, 1234))
```

## 6. Choose a simulator

| Case | Use |
|---|---|
| Up to ~28 qubits, any gates | default state vector (`run`, `statevector`) |
| Clifford circuit, any width | automatic (`sample_auto` picks stabilizer / Pauli frame) |
| Noise, exact | `qumo_density` (15 qubits) |
| Wide, low entanglement | Mojo `qumo.sim.mps.mps_evolve` |
| One observable, wide, shallow | Mojo `qumo.sim.pauli_prop.propagate_pauli` |
| GPU | `qumo_run_device` with `device: "gpu"` (build with `make cli-gpu`) |

The method used is always reported in `method`.

## 7. More

- Full signatures: [llms.txt](../../llms.txt), the root of an `llms.txt` per area (`qumo/ir`, `qumo/sim`, `qumo/compiler`, `qumo/qec`, `qumo/algorithms`, `qumo/ai`, `python`, `plugins/hardware`, `examples`)
- Writing QUMO code efficiently: [qumo/llms.txt](../../qumo/llms.txt)
- Commands and design: [AI-native interface](ai-native.md); Python: [QUMO from Python](../guides/python.md)
- Error codes: [Error and warning codes](errors.md); compiler passes: [Compiler passes](passes.md)
- Runnable examples: [examples/CATALOG.md](../../examples/CATALOG.md)
