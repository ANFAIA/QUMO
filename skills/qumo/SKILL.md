---
name: qumo
description: Build, simulate, compile and analyse quantum circuits with QUMO, the hardware-neutral quantum stack written in Mojo, through its CLI, MCP server, Python package or Mojo API. Use when a task involves quantum circuits or OpenQASM and QUMO is available or asked for, when code has `import qumo` or `from qumo import`, when a command starts with `build/qumo` or `qumo`, or when a `QM-Exxx` error or `QM-Wxxx` warning needs decoding.
---

# QUMO

QUMO is a research project: circuits, compiler, simulators, GPU kernels, error correction and an
MCP server in one Mojo code base. No vendor is a default. This skill is for *using* QUMO. To
change QUMO itself, read `AGENTS.md` at the root of its repository instead.

## Set up

Pick the smallest route that covers the task.

| Route | Commands | Gives |
|---|---|---|
| Python only, no clone | `pip install pyqumo` (or `uv pip install pyqumo`) | `import qumo` |
| CLI and MCP server | `git clone https://github.com/ANFAIA/QUMO.git && cd QUMO && make setup && make cli` | `build/qumo` |
| MCP tools in the agent | `claude mcp add qumo -- /abs/path/to/QUMO/build/qumo mcp` | the `qumo_*` tools |

`make setup` needs [uv](https://docs.astral.sh/uv/), installs about 850 MB into `.venv`, and
runs on macOS 15+ (Apple silicon) or Linux; on Windows use WSL2. `make cli` takes about a minute.
Check with `build/qumo version`.

## Write this

| Write | Not |
|---|---|
| `pip install pyqumo`, then `import qumo` | `pip install qumo`, `import pyqumo` |
| `build/qumo validate x.qasm --json` before running, with one statement per line: it then lists every error it can reach | a whole program on one line: only its first error is listed (`"errors_complete": false`) |
| `--seed 7` on `run` and `emulate` when a result must repeat | relying on the default: the CLI draws a new seed for those two commands |
| Branch on the code in `QM-Exxx`, then apply the `hint` | matching the message text |
| `build/qumo describe error QM-E416` to decode a code | guessing from the number |
| `run` (sampling) or the density matrix when the circuit has a reset, noise or a gate after a measurement | `statevector` or `expect` on it (QM-E416); measurements at the end are fine |
| Bitstring `"01"`: the leftmost character is the highest classical bit; qubit k is bit k | reading bitstrings left to right as qubit 0, 1, ... |
| Observables as `"0.5*Z0 Z1 - 1.2*X0 + 0.3"` or a dense label `"ZZI"` | another SDK's operator objects |
| Targets as data: `grid:4x4/sc_cz`, `heavy_hex:3/sc_cz`, `trapped_ion:11` | a vendor device name as a default |
| Mojo: `from qumo import Circuit, sample_auto`, run with `mojo run -I .` from the repository root | deep imports for a first program |
| Mojo: `var out = r.circuit.copy()` (`Circuit` is not implicitly copyable) | `var out = r.circuit` |
| Hardware: describe the `plugins/hardware` command and wait for the user's explicit approval | submitting a job |

<!-- BEGIN GENERATED: agent-reference -->
## Pick an interface

| Need | Use |
|---|---|
| Tool calls from an agent | MCP server, `build/qumo mcp` |
| Shell, scripts | `build/qumo <command> --json` |
| Any MCP tool from the shell | `build/qumo tool <name> '<json>'` |
| Python code | `import qumo` |
| Mojo code | `from qumo import *`, compile with `-I .` |

CLI `--json` output is exactly the MCP tool's `structuredContent`. Same inputs, same seed, same
result everywhere.

## Rules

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
  look it up with `qumo describe error QM-Exxx` or [Error and warning codes](https://github.com/ANFAIA/QUMO/blob/main/docs/reference/errors.md). `QM-Wxxx` are warnings.
- **Exact state** (`statevector`, `expectation`) refuses reset, noise or mid-circuit measurement
  (QM-E416). Use `run` (sampling) or `qumo_density`.
- **QUMO-only operations** (noise, detectors) use `#pragma qumo ...` lines.
- **Hardware** submission lives in `plugins/hardware` and needs explicit `--yes`. Never submit
  without the user's approval. No vendor is the default.

## MCP tools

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

## Recipes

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

## Choose a simulator

| Case | Use |
|---|---|
| Up to ~28 qubits, any gates | default state vector (`run`, `statevector`) |
| Clifford circuit, any width | automatic (`sample_auto` picks stabilizer / Pauli frame) |
| Noise, exact | `qumo_density` (15 qubits) |
| Wide, low entanglement | Mojo `qumo.sim.mps.mps_evolve` |
| One observable, wide, shallow | Mojo `qumo.sim.pauli_prop.propagate_pauli` |
| GPU | `qumo_run_device` with `device: "gpu"` (build with `make cli-gpu`) |

The method used is always reported in `method`.
<!-- END GENERATED: agent-reference -->

## Where to read next

| Need | Read |
|---|---|
| One command's options | `build/qumo <command> --help`; an unknown option is an error (QM-E921), never ignored |
| One MCP tool's arguments and an example | `build/qumo tool <name> --help` |
| Gates, passes, error codes, capabilities, as JSON | `build/qumo describe gates\|passes\|errors\|capabilities --json` |
| Signatures per area | [llms.txt](https://github.com/ANFAIA/QUMO/blob/main/llms.txt), the root of one `llms.txt` per package |
| Writing Mojo against QUMO | [qumo/llms.txt](https://github.com/ANFAIA/QUMO/blob/main/qumo/llms.txt) |
| Python API | [QUMO from Python](https://github.com/ANFAIA/QUMO/blob/main/docs/guides/python.md) |
| Whole programs that are run and checked | [examples/CATALOG.md](https://github.com/ANFAIA/QUMO/blob/main/examples/CATALOG.md) |
| Coming from Qiskit, Cirq, PennyLane or Braket | [From Qiskit](https://github.com/ANFAIA/QUMO/blob/main/docs/guides/from-qiskit.md) |
