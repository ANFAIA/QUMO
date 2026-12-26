---
title: Hardware plugins
section: guides
status: guide
aliases: [docs/HARDWARE_PLUGINS.md]
---

# Hardware plugins: running QUMO circuits on quantum hardware

`plugins/hardware` (Python package `qumo_hardware`, distribution `qumo-hardware`)
runs circuits compiled by QUMO on real quantum computers. The remote providers
are **IBM Quantum** (Qiskit Runtime / IBM Quantum Compute API),
**Quantinuum** (Quantinuum Nexus: System Model H2 and Helios) and **IonQ**
(IonQ cloud simulator; QPUs are not enabled yet). There are also providers for
**qBraid** (an aggregator) and **SpeQtrum** (section 10). A `local` provider runs
payloads offline, so you can test without an account.

```bash
make py py-hw                                              # build/qumo_py.so (the QUMO compiler) and build/qumo_hw_py.so (the native provider clients)
export PYTHONPATH=plugins/hardware                         # or: pip install -e 'plugins/hardware[ibm,quantinuum]'
python -m qumo_hardware run examples/foundations/bell.qasm             # QUMO simulator, all-to-all
python -m qumo_hardware run examples/foundations/ghz.qasm -p ibm -b fake_torino            # IBM snapshot + Aer noise, no account
python -m qumo_hardware run examples/foundations/ghz.qasm -p quantinuum -b H2-1 --dry-run  # native payload + HQC estimate
python -m qumo_hardware run examples/foundations/ghz.qasm -p ibm -b ibm_fez                # prints the plan, does NOT submit (exit 3)
python -m qumo_hardware run examples/foundations/ghz.qasm -p ibm -b ibm_fez --yes          # submits (credentials needed)
python -m qumo_hardware result <job-id> --wait
```

## 1. Design

QUMO stays hardware neutral: **QUMO compiles for every provider**, and a
provider only describes its devices as data and ships an already-compiled
circuit.

```mermaid
flowchart TD
  Q([OpenQASM 2/3]) --> L["qumo_py.load_qasm"] --> M["measure-all if needed (logical order)"]
  T["provider.target(backend)"] --> TS["TargetSpec: num_qubits, edges, basis, errors,<br/>durations, max_shots, all_to_all"]
  M --> R["select_region (best-calibrated connected qubits, optional)"]
  TS --> R
  R --> X["qumo_py.transpile(circ, n, edges, basis, level, seed)<br/>physical circuit + initial/final layout"]
  X --> CC["CompiledCircuit (OpenQASM 2, measure_map clbit→physical, layouts)"]
  CC --> PR["<b>provider.prepare</b>: 1:1 SDK object<br/>(Qiskit ISA QuantumCircuit, pytket native Circuit or HUGR)"]
  PR --> VA["<b>provider.validate</b>: the provider's own checks<br/>(is_isa_circuit / GatesInBasis, QuantinuumBackend predicates)"]
  VA --> CO["<b>provider.estimate_cost</b>: CostEstimate (QPU-seconds, HQC, eHQC or free)"]
  CO --> G{"Safety gate<br/>remote needs confirm=True / --yes"}
  G --> SU["<b>provider.submit</b>: JobHandle, local job store ($QUMO_HARDWARE_HOME/jobs)"]
  SU --> RE["<b>provider.status / provider.result</b>: counts in the user's clbit order"]
```

Rules every provider follows:

* **No re-optimisation.** `prepare` translates gate-for-gate. The only allowed
  changes are semantics-preserving fixes a device requires, and they are
  reported in the plan (`finishing`): IBM ECR/CX direction (`GateDirection` +
  1q resynthesis) and IBM fractional `rzz` angle folding (`FoldRzzAngle`).
  `--provider-transpile` instead submits the vendor compiler's output (Qiskit
  preset pass manager / TKET `default_compilation_pass`) and prints a side-by-side
  comparison with QUMO.
* **Bit order.** Results are counts keyed by bitstrings over the user's
  classical bits, leftmost character = highest clbit (QUMO/Qiskit convention,
  [Architecture](../reference/architecture.md#7-conventions)). Registers are flattened
  in declaration order. QUMO's compiled circuit measures the physical qubit that
  holds logical qubit *l* into the user's original clbit, so payloads already
  carry the user's classical layout; provider result formats (Qiskit
  `BitArray`, pytket tuples ordered `c[0], c[1], ...`, Helios/Selene register
  strings with `c[0]` first) are normalised by `reorder_counts`. Providers that
  return per-*physical*-qubit data (Braket's `measured_qubits`, IonQ) use
  `physical_counts_to_clbits(counts, measured_qubits, compiled)`.
* **Circuits without measurements** get `measure q[l] -> c[l]` for every
  logical qubit before compilation (`auto_measured: true`), like `measure_all`.
* **Parameters** are bound before compilation (`--params '[0.1, 0.2]'` in
  declaration order, or `{"t0": 0.1, ...}` by OpenQASM 3 `input` name).
  Simulation-only instructions (`#pragma qumo` noise channels, detectors) are
  refused with QM-E954: hardware brings its own noise.
* **Calibration-aware region.** On large coupling-map devices with error data,
  `select_region` picks `n + max(3, n/2)` connected qubits with the lowest
  readout + two-qubit error and QUMO places and routes inside that region
  (`region="none"` disables it, a list pins it). It only uses `TargetSpec` data,
  so any provider that reports errors benefits. On FakeTorino (Aer noise) a GHZ-8
  went from ~6 % to ~76 % correct outcomes with it (Qiskit's noise-aware layout: ~80 %).

## 2. Provider API

`qumo_hardware.base`:

| Type | Content |
|---|---|
| `TargetSpec` | `name, provider, num_qubits, edges` (undirected, a<b; `[]` if `all_to_all`), `basis` (QUMO gate names), `errors` (median `1q`/`2q`/`readout`), `durations` (s), `max_shots`, `directed_edges` (native direction of directional 2q gates, else `None`), `edge_errors`, `readout_errors`, `simulator`, `local`, `extras` |
| `CompiledCircuit` | `qasm` (physical, OpenQASM 2), `source_qasm` (logical), `num_qubits/num_logical/num_clbits`, `initial_layout/final_layout` (physical qubit of logical *l*), `measure_map` (clbit → physical), `ops`, `two_qubit_gates`, `depth`, `region`, `estimated_success()` |
| `CostEstimate` | `unit` (`QPU-seconds`, `HQC`, `eHQC`, `free`), `amount`, `formula`, `usd` (only with a known list price), `breakdown`, `notes` |
| `JobHandle` | `job_id, provider, backend, shots, local, status, meta` (layouts, measure map, provider options; never tokens), `counts` (local runs) |
| `Provider` (protocol) | `name`, `payload_format` (`openqasm2`, or `yaml` for SpeQtrum), `encode(compiled, shots, backend) -> str` (the QASM-to-payload conversion: the text the provider ships; `qumo_payload_yaml` builds the QUMO YAML document), `list_backends(online)`, `target(backend)`, `is_local(backend)`, `prepare(compiled, backend) -> (payload, report)`, `validate(payload, backend)`, `estimate_cost(compiled, shots, backend, payload=None)`, `submit(compiled, shots, backend, seed=None, payload=None, report=None, confirm=False, **opts) -> JobHandle` (refuses remote backends with QM-E957 unless `confirm=True`), `status(job)`, `result(job) -> counts`; optional `provider_compile` / `circuit_stats` (comparison), `public_options()` with the class attribute `JOB_OPTIONS` (the names read back from a job file) |

High-level workflow (`qumo_hardware.runner`), used by the CLI, examples and agents.
This snippet runs from the repository root without any account (`make py` first):

```python
import sys; sys.path.insert(0, "plugins/hardware")
from qumo_hardware import runner, HardwareError

qasm = open("examples/foundations/ghz.qasm").read()
plan = runner.plan(qasm, "quantinuum", "H2-1", shots=200)            # never submits, needs no login
print(plan.to_dict()["cost_summary"], plan.compiled.two_qubit_gates)
out = runner.run(qasm, "local", "qumo-sim:ibm:fake_torino", shots=1000)   # local: runs now
print(out["counts"])
try:
    runner.run(qasm, "quantinuum", "H2-1", shots=200)                 # remote: refused with QM-E957
except HardwareError as e:
    if e.code != "QM-E957":                                             # e.g. QM-E952 (credentials)
        raise
    print(e.details["plan"]["cost_summary"])                            # review, then confirm=True
# After a confirmed remote run (out = runner.run(..., confirm=True, wait=False)):
#   runner.job_status(out["job_id"]); runner.job_result(out["job_id"], wait=True)
```

`runner.run` returns a JSON-ready dict: the plan plus `submitted`, `job_id`,
`status`, `counts`; `warning` and `next` when a waited-for job has no result
(still queued at `timeout`, or ended in `ERROR`/`CANCELLED`);
`server_dry_run`/`mock_results` when the counts are mock data (IBM
`--ibm-dry-run`). `on_submitted=callback` is called with the `JobHandle` right
after submission; if the wait is interrupted (Ctrl-C), the `KeyboardInterrupt`
carries the job id as `exc.qumo_job_id`.

## 3. CLI

`python -m qumo_hardware <command>` (or the `qumo-hardware` script when installed).
Every command takes `--json` (machine output on stdout; failures as
`{"error": {"code", "severity", "message", "hint", "docs"}}` like `build/qumo`).

| Command | Purpose |
|---|---|
| `run CIRCUIT -p PROVIDER -b BACKEND [--shots N] [--level 0-3] [--seed S] [--dry-run] [--yes] [--max-cost X] [--no-wait] [--timeout S] [--provider-transpile] [--fractional] [--ibm-dry-run] [--params JSON] [--show-qasm]` | compile with QUMO, validate, estimate, and run (remote only with `--yes`). `--max-cost` is in the provider's unit (IBM: QPU seconds; Quantinuum: HQC/eHQC) and is also sent as the server-side cap |
| `estimate CIRCUIT -p P -b B --shots N` | plan only, never submits |
| `backends [-p P] [--online]` | static/offline list; `--online` also asks the provider (credentials) |
| `target -p P -b B [--full]` | the neutral `TargetSpec` |
| `status JOB` / `result JOB [--wait]` / `jobs` | job store and provider queries |
| `schedule plan FILE` / `schedule run FILE [--yes] [--wait]` / `schedule status ID` / `schedule resume ID [--wait]` / `schedule result ID` | several jobs over several backends, from one manifest ([Schedules](#schedules)) |
| `errors` | the QM-E95x catalogue |

Exit codes: `0` ok, `1` error (QM-E95x; also when `run` waited for a job that
ended in `ERROR` or `CANCELLED`), `2` usage, `3` **not submitted: confirmation
required**, `130` interrupted (Ctrl-C) while waiting: the job id is printed
and the job keeps running (`result JOB --wait` fetches it later). While `run`
waits for a remote job it prints `submitted job <id>` to stderr first.
Plan notes (for example `--fractional ignored: ...`) are printed as `note`
lines and returned in `notes`.
`CIRCUIT` may be `-` (stdin). IBM options: `--channel`, `--instance`, `--account`;
Quantinuum: `--project` (Nexus project, default `qumo-hardware`).

## Schedules

`schedule` runs several jobs over several backends from one JSON manifest
(`qumo.schedule.v1`). It places each job on a device, compiles it, prices it with the
provider's estimate, and submits in dependency order.

```json
{"format": "qumo.schedule.v1",
 "devices": [{"name": "sim", "provider": "local", "backend": "qumo-sim:line:3/sc_cz"},
             {"name": "h2", "provider": "quantinuum", "backend": "H2-1", "max_cost": 40}],
 "jobs": [{"name": "calib", "circuit": "calib.qasm", "shots": 200, "device": "sim"},
          {"name": "main", "circuit": "main.qasm", "shots": 100, "deps": ["calib"]}]}
```

```bash
python -m qumo_hardware schedule plan examples/hardware/schedule/local_then_noisy.json   # never submits
python -m qumo_hardware schedule run  examples/hardware/schedule/local_then_noisy.json   # local devices: runs now
python -m qumo_hardware schedule result sched-0123456789ab
```

| Key | Meaning |
|---|---|
| device `name`, `provider`, `backend` | a name for the jobs to refer to, and the backend it stands for |
| device `max_cost` | cap on the sum of the estimates placed on the device, in the provider's unit (HQC, QPU-seconds, credits). **Required for every remote device that receives a job** |
| device `queue_s`, `shot_time_s`, `cost_per_task`, `cost_per_shot` | what the planner assumes about a remote device when it places unpinned jobs. They steer placement only; the cost that is checked is the provider's estimate |
| device `options` | `client` and the identifiers the provider accepts (IBM `instance`, Nexus `project`). An endpoint or a credential is refused |
| job `name`, `circuit` (a file, relative to the manifest) or `qasm` (the text), `shots`, `level`, `seed` | as for `run` |
| job `device` | pins the job; without it QUMO's HEFT planner (`qumo.exec.orchestrator`) chooses among the devices the circuit fits |
| job `deps` | names of earlier jobs that must be DONE before this one is submitted |
| `cost_weight` | 0 (default) minimises finish time; larger values trade time for the planner's cost figures |

What it does, and does not:

* `deps` order the submissions. A job whose dependency failed is `skipped`. No result is
  passed from one job to the next: this is a queue with dependencies, not a feed-forward workflow.
* Nothing leaves the machine without `--yes`. Without it `schedule run` prints the plan and
  exits with code 3, and no job runs, local ones included.
* A remote device without `max_cost`, or whose estimates exceed it, stops the schedule
  before anything is sent (QM-E956). So does a provider that gives no estimate (cost
  "unknown"): it cannot be capped, so run those jobs one at a time with `run`. Each
  submission also carries what is left of the cap as the provider's own limit, where
  the provider has one.
* `schedule run` stores a record ($QUMO_HARDWARE_HOME/schedules) with the circuit texts
  and the caps as approved. Remote queues take minutes to hours: `schedule status ID`
  refreshes the states and submits nothing, `schedule resume ID` submits the jobs whose
  dependencies have finished, and `--wait` keeps doing that until every job is final.
* States: `planned`, `submitted`, `done`, `error`, `skipped`. Exit code 1 when a job
  ended in `error` or `skipped`.

From Python: `qumo_hardware.schedule.plan_schedule`, `start`, `advance`, `wait`, `results`.

Tested with the local providers and with a fake remote provider
(`plugins/hardware/tests/test_schedule.py`). No schedule has been submitted to a real
device from this repository.

## 3b. Clients: native Mojo by default, vendor Python SDK as fallback

Each provider has up to two client implementations:

| Provider | `native` (default) | `python` (fallback) |
|---|---|---|
| `ionq` | `plugins/hardware/native/qumo_hw/ionq_api.mojo` | `ionq_sdk.py` (qiskit-ionq) |
| `speqtrum` | `plugins/hardware/native/qumo_hw/speqtrum_api.mojo` | `speqtrum.py` (urllib) |
| `ibm` | `plugins/hardware/native/qumo_hw/ibm_api.mojo` (real backends) | `ibm.py` (qiskit-ibm-runtime) |
| `local` | QUMO's Mojo simulator | none |
| `qbraid` | `plugins/hardware/native/qumo_hw/qbraid_api.mojo` (aggregator: device QRNs, credits) | none |
| `quantinuum` | `plugins/hardware/native/qumo_hw/quantinuum_api.mojo` (H2 devices in Nexus) | `quantinuum.py` (qnexus, pytket, guppylang) |

The native clients are the Mojo package `qumo_hw` in `plugins/hardware/native`
([README](../../plugins/hardware/native/README.md): build commands and environment variables). It is
outside `qumo/` and no core module imports it (`make check-neutrality`); they have their own
CPython extension, `build/qumo_hw_py.so` (`make py-hw`, from `plugins/hardware/native/qumo_hw_py.mojo`), so the core
extension `build/qumo_py.so` is built from `qumo/` alone (`make py` has no `-I plugins/hardware/native`). They share one loopback test
(`qumo_hw.common.loopback_host`: 127.0.0.1, localhost, ::1), the only hosts a client reaches over plain
http. The package also holds a Pasqal Cloud client for analog programs (`pasqal_api`,
`pasqal_pulser`), which has no provider in this plugin and is not bound: it is called from Mojo
(`examples/hardware/pasqal_mis.mojo`).

Native clients run the whole provider protocol inside the `qumo_hw_py` extension
(`make py-hw`): request bodies, QUMO's HTTP/1.1 + TLS stack (`qumo/net`, OpenSSL 3
loaded at run time), JSON parsing (`qumo/core/json.mojo`), and results. Credentials
are read in Mojo, and access tokens never leave the native call.

**No Python dependencies by default.** `pip install qumo-hardware` installs no third-party
package (`dependencies = []`), and the default native path imports none. That covers the
whole default path: planning, compiling, submitting, status, results and offline listings for
every built-in provider (`tests/test_no_python_sdks.py` runs it with those imports blocked).
The vendor SDKs are optional extras, and only these need them:

| Extra | Needed for |
|---|---|
| `ibm` | the `--client python` fallback, `fake_*` snapshots with Aer, Eagle `ecr`, fractional `rzz`, dynamic circuits, `--ibm-dry-run`, `--provider-transpile` |
| `quantinuum` | the `--client python` fallback, Helios (HUGR), TKET comparison mode |
| `ionq` | the `--client python` fallback |
| `helios`, `local-quantinuum` | the Guppy/Selene and `H2-1LE` local emulators |

Pick the client with `--client native|python`, `QUMO_HW_CLIENT=native|python`, or
per provider with `QUMO_HW_CLIENT_<PROVIDER>` (for example `QUMO_HW_CLIENT_IBM=python`).
The order of precedence is the argument, then the per-provider variable, then the
global one. A job records the client that submitted it (`provider_options.client`),
and `status` and `result` use the same client again. Asking for `python` where a
provider has no Python client (`local`) is refused.

## 4. IBM Quantum

**Access.** Create an IBM Cloud account at <https://quantum.cloud.ibm.com>, an
instance and an API key. Plans (IBM pricing page, checked 2026-10-12): Open
Plan, free, "up to 10 minutes of runtime per month" (IBM's documentation
describes it as 10 QPU minutes per 28-day rolling window); Pay-As-You-Go
"starts at $96 USD / minute", billed per second of QPU usage; Flex and
Premium are contracts with lower per-minute prices. Credentials come from
qiskit-ibm-runtime's standard places: the SDK reads them on the `--client python`
path, and the native client reads the same ones in Mojo (below). The plugin never
stores or prints a token:

```bash
export QISKIT_IBM_TOKEN=<api key>              # environment (CI, containers)
export QISKIT_IBM_INSTANCE=<instance CRN or name>
# or once, saved to ~/.qiskit/qiskit-ibm.json:
python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(token='...', instance='...', set_as_default=True)"
```

**Native client (default, `plugins/hardware/native/qumo_hw/ibm_api.mojo`).** It reads the same
credentials itself: `QISKIT_IBM_TOKEN` + `QISKIT_IBM_INSTANCE`, else the account
saved in `~/.qiskit/qiskit-ibm.json` (`--account NAME`, or the default one). The
instance must be a CRN, and `--instance` overrides it. The client then works as follows:
* It exchanges the API key for an IAM token (`iam.cloud.ibm.com`) inside each call.
* It builds the target from `/backends/<name>/configuration` and `/properties`.
  For `ibm_marrakesh` this gave the same qubits, basis, couplings, error and
  duration medians and readout errors as qiskit-ibm-runtime (2026-11-09).
* It checks the compiled circuit against the target and sends it as OpenQASM 3 on
  physical qubits `$n` in one Sampler PUB (`POST /jobs`, `program_id: sampler`),
  with twirling and dynamical decoupling off and `cost` = the
  `max_execution_time` cap.
* It reads the `samples` of `/jobs/<id>/results` into counts.

Every request carries a QUMO `User-Agent`, because IBM's edge refuses requests
without one (Cloudflare error 1010). Some cases are handled by the Python
fallback, automatically or with a refusal and a hint:
* `fake_*` backends need Aer and are delegated automatically.
* Gates outside `stdgates.inc` (`ecr` on Eagle, fractional `rzz`), native-direction
  finishing, dynamic circuits, `--ibm-dry-run`, sampler options and
  `--provider-transpile` are refused with a hint to `--client python`.

**Python fallback (`--client python`).**
`QiskitRuntimeService()` resolves the account (env vars first, then the saved
default; channel `ibm_quantum_platform` unless `QISKIT_IBM_CHANNEL`/`--channel`
says `ibm_cloud`). Missing or rejected credentials raise **QM-E952** with this
hint, never a stack trace. Other IBM SDK failures are mapped too: backend
lookup → QM-E953, job submission → QM-E959 (QM-E955 for input validation
errors, QM-E952 for authorisation errors), job lookup/status/result →
QM-E959. Their message keeps the exception type and a shortened first line in
which anything that looks like a credential is replaced by `<redacted>`.

**Redaction rule (`qumo_hardware.errors.redact_text`).** It is applied to every
SDK exception text above and to the CLI's `QM-E999: unexpected ...` message
(and its `QUMO_HW_DEBUG=1` traceback). It replaces:

- the current value of `QISKIT_IBM_TOKEN`, `IONQ_API_KEY`, `QBRAID_API_KEY`,
  `QUMO_SPEQTRUM_APIKEY` and of any variable named `*_API_KEY`, `*_APIKEY`,
  `*_TOKEN`, `*SECRET*` or `*PASSWORD*`, as it is, URL-encoded and
  JSON-escaped. A value of 8 characters or more is replaced wherever it occurs;
  one of 4 to 7 only as a whole word; one under 4 is not replaced (it would
  mark every occurrence of two or three common characters);
- the value of an `Authorization` header and what follows `Bearer` / `Basic`;
- the value after a credential name (`x-api-key: v`, `access_token=v`,
  `password=v`, `"secret": "v"`); the name stays. After a plain space
  (`key v`) only a word that looks like a key (20 characters or more, or 8 with
  a digit, `+ / =` or mixed case) is replaced, so `the token expired` is kept;
- JSON Web Tokens and words of 40 or more letters, digits, `_`, `-`.

Kept: lower-case hexadecimal digests of 40 or 64 digits (SHA-1, SHA-256),
UUIDs, provider job ids. A credential that is not in the environment (a saved
account file, an option passed in code) and is printed with no name before it
is caught only by the last rule, so a bare key under 40 characters, or one
that is exactly 40 or 64 lower-case hexadecimal digits, would not be replaced.

**Target.** `target_from_qiskit(backend)` reads `backend.target`: basis
`rz, sx, x` + `cz` (Heron: ibm_torino, ibm_fez, ibm_marrakesh, ibm_kingston, ...)
or `ecr` (Eagle); undirected couplings, median errors/durations, per-qubit
readout errors, per-edge 2q errors, `max_shots`, `default_rep_delay`. Directional
gates set `directed_edges`. `--fractional` fetches the backend with
`use_fractional_gates=True` and adds `rzz` and `rx` to the basis (Heron); QUMO
then emits arbitrary-angle `rzz`, folded into IBM's allowed range [0, π/2] by
`wrap_angles` from `TargetSpec.angle_bounds` inside QUMO's own compilation, and
checked here against 0 <= angle <= pi/2, with no private IBM helper; `FoldRzzAngle`
remains the fallback for a circuit compiled without those bounds. If the
backend has no fractional gates, `--fractional` has no effect and the plan says
so in a note (`--fractional ignored: ...`). Offline, the snapshot
`fake_fractional` (5 qubits) has them; `backends --provider ibm` lists it.

**Payload.** QUMO's compiled circuit is an ISA circuit over all device qubits:
`to_qiskit` maps every gate to the Qiskit standard gate class (`ECRGate`,
`RZZGate`, ...); it is validated with `qiskit_ibm_runtime.utils.is_isa_circuit`
and Qiskit's `GatesInBasis(target)`.

**Execution.** qiskit-ibm-runtime 0.50 deprecates the server-side `SamplerV2`;
the plugin uses the replacement client-side
`qiskit_ibm_runtime.executor_sampler.Sampler` (built on `Executor`) in job mode,
with gate/measure twirling and dynamical decoupling **off** (QUMO's circuit runs
as compiled). Every remote job carries a server-side cap,
`SamplerOptions.max_execution_time` (IBM cancels a job whose QPU usage exceeds
it): `--max-cost` (QPU seconds, rounded up) when given, otherwise
`max(30 s, 2 × estimate)`, recorded in the job record as
`max_execution_time`. `--ibm-dry-run` forwards IBM's server-side
`dry_run=True` (job validation and usage estimate; access may be restricted);
its counts are **mock data**, so `run` and `result` mark them with
`"server_dry_run": true, "mock_results": true` and a `warning`.
Results: `PrimitiveResult[0].join_data().get_counts()`.

**Local mode.** Backends named `fake_*` (FakeTorino, FakeFez, FakeKingston,
FakeSherbrooke, ...; calibration snapshots in qiskit-ibm-runtime) run through
the *same* Sampler code path on Qiskit Aer with the snapshot's noise model, no
account. Aer simulates only the active qubits, but with memory exponential in
their number, so payloads with more than 26 active qubits are refused with
QM-E956 before Aer starts. `qumo-sim:ibm:fake_torino` simulates the exact ISA
payload ideally with QUMO (only active qubits are simulated). Loading the
snapshots makes qiskit-ibm-runtime warn that `fake_nighthawk`'s properties are
not typical; the plugin silences that warning and shows it as a note on
`fake_nighthawk` only.

**Cost.** IBM bills QPU time. Estimate (IBM's run-time guide):
`2 s + shots × (rep_delay + circuit_duration)`, with `rep_delay =
backend.default_rep_delay` (250 µs) and `circuit_duration =
QuantumCircuit.estimate_duration(target)`. The USD figure uses the
Pay-As-You-Go list price USD 1.60/s; override with `QUMO_IBM_USD_PER_SECOND`.

**Reported usage.** For completed real IBM jobs, `result JOB_ID` (and `run` when
it waits for the result) shows the estimate saved at submission, the requested
QPU limit, and IBM's finalized QPU charge time in seconds. This usage metric is
neither circuit execution time nor a dollar amount. Both clients read IBM job
metrics (`usage.qpu_charge_time_seconds`); the CLI does not substitute resource
units or a pending zero. In `--json` output these are `qpu_usage.estimated_seconds`,
`qpu_usage.requested_limit_seconds`, and `qpu_usage.reported_seconds`.
An unavailable value is `null` (`unavailable` in text); counts are still returned.
Query the result again if usage is pending. A finalized value, including zero,
is cached in the local job record. Local simulators and server-side dry runs do
not show hardware usage.

## 5. Quantinuum

**Native client (default, `plugins/hardware/native/qumo_hw/quantinuum_api.mojo`), H2 devices.** Nexus has no
published REST reference, so the client speaks the protocol qnexus 0.51 and 0.52 use. Its request
bodies were taken from qnexus itself, and the offline tests compare against qnexus and pytket.
* **Login.** It stays with Quantinuum's own tool: run `qnx login` once (`pip install qnexus`,
  browser and MFA). The native client reads the tokens that tool stores in `~/.qnx/auth`. It
  sends them only as cookies to the Nexus host and refreshes an expired access token in
  memory. It never writes, returns or prints them.
* **Circuit.** The compiled circuit becomes a native pytket circuit 1:1: `Rz(t)`,
  `PhasedX(t, 0)`, `PhasedX(t, 1/2)` and `ZZPhase(t)` in half-turns, plus `Measure`, `Reset`,
  `Barrier`, and `if(c==k)` as pytket `Conditional`. More than 63 classical bits are split
  into `c_0, c_1, ...` exactly like the Python client. A condition over a split register is
  refused. On 200 random circuits it gives the same per-wire gates, angles and HQC counts as
  pytket's rebase.
* **Job.** The client finds or creates the project and uploads the circuit. It then starts
  the execute job with `QuantinuumConfig`: the same fields qnexus 0.52 sends, which differ for
  hardware and for emulators or syntax checkers. `postprocess` is not sent: quantinuum-schemas 8
  deleted it from `QuantinuumConfig` (7.8.2 wrote its default, `false`). The HQC cap goes in `max_cost`. Finally it
  reads the status and decodes the pytket `BackendResult` (packed shots or counts) into
  QUMO's bit order.
* **Python client instead.** Helios devices (HUGR programs) and the local emulators
  (`H2-1LE`, `selene`) use it automatically, and so do jobs submitted by it.
  `--provider-transpile` (TKET comparison) also needs pytket.
* **Live status.** Live validation is pending: no Nexus account was logged in on the
  development machine, and Quantinuum submissions cost HQC.

**Python fallback (`--client python`).**

**Access.** A Quantinuum Nexus account (<https://nexus.quantinuum.com>) with an
organisation that has H-series/Helios quota (HQCs). Log in once; qnexus stores
its refresh/access tokens in `~/.qnx/auth` (about 30 days). The plugin only
calls `qnexus.auth.is_logged_in()`; it never touches the tokens:

```bash
python -c "import qnexus as qnx; qnx.login()"                    # browser flow
python -c "import qnexus as qnx; qnx.login_with_credentials()"   # prompt (email/password)
```

**Devices** (static table in `quantinuum.py`; `backends --online` lists what your account sees):

| Name | Kind | Program format |
|---|---|---|
| `H2-1`, `H2-2` | hardware, 56 qubits | pytket circuit, `QuantinuumConfig(device_name=...)` |
| `H2-1E`, `H2-2E`, `H2-Emulator` | Nexus emulators (eHQC) | pytket circuit |
| `H2-1SC`, `H2-2SC` | syntax checkers (free) | pytket circuit |
| `Helios-1` | hardware, 98 qubits | HUGR, `HeliosConfig(system_name=...)` |
| `Helios-1E`, `Helios-1E-lite` | Nexus emulators (eHQC) | HUGR + `HeliosEmulatorConfig()`; the qubit count goes with the job (`start_execute_job(n_qubits=[...])`; the `HeliosEmulatorConfig.n_qubits` field is deprecated) |
| `Helios-1SC` | syntax checker / cost estimator | HUGR |
| `H2-1LE` | **local**, offline | pytket circuit, pytket-quantinuum local emulator (`[pecos]` extra) |
| `selene` | **local**, offline | HUGR, Guppy + Selene state-vector emulator |

Unknown names that follow Quantinuum's scheme (`…E`, `…SC`, `…LE`) are accepted
and classified accordingly.

**Target and payload.** All-to-all, QUMO basis `rz, rx, ry, rzz`, translated 1:1
to the native gates: `Rx(θ) → PhasedX(θ/π, 0)`, `Ry(θ) → PhasedX(θ/π, ½)`,
`Rz → Rz` (virtual), `rzz(θ) → ZZPhase(θ/π)` (pytket `AutoRebase`). The payload
is validated offline with `QuantinuumBackend(..., data=QuantinuumBackendData(...))`
predicates. H2 jobs upload the circuit (`qnx.circuits.upload`) and run with
`QuantinuumConfig(device_name=..., no_opt=True)` (the default: the server does
not re-optimise QUMO's circuit). Helios jobs wrap the circuit with
`guppy.load_pytket` into a Guppy `main` that allocates the qubits, runs the
circuit, emits `result("c", bits)` and discards the qubits; the HUGR package is
uploaded with `qnx.hugr.upload` and run with `HeliosConfig`. Submission:
`qnx.start_execute_job(programs, n_shots, backend_config, name, project, max_cost, n_qubits)`;
status: `qnx.jobs.status`; results: `qnx.jobs.results(job)[0].download_result()`.

**Classical registers.** QUMO payloads have one register `c` with one bit per
user clbit. pytket's OpenQASM reader limits registers to 32 bits by default;
the bridge raises that limit to the register width. H2 programs allow at most
63 bits per register (`max_classical_register_width` in pytket-quantinuum's
device data), so for H2 a wider `c` is split into `c_0, c_1, ...` of 63 bits
(clbit *k* → `c_{k // 63}[k % 63]`). The plan shows the layout
(`finishing.clbit_registers`), the job record stores it, and results are read
back through it, so counts stay in the user's bit order. Helios and Selene
return bool arrays and keep one register `c` (up to 98 bits on Helios-1).
Conditions (`if(c==k)`) compare a whole register, so a condition on a register
wider than 63 bits cannot run on H2 and is refused with QM-E956.

**Classical conditions on Helios.** Helios programs are HUGR built by
guppylang's `load_pytket`, which cannot lower conditional gates yet (the Selene
HUGR-QIS compiler reports "Pytket op 'Conditional' is not currently
supported"). Such circuits are refused with QM-E955 before anything is
uploaded; run them on an H2 backend (`H2-1`, `H2-1E`, `H2-1SC`, `H2-1LE`).

**Cost.** `HQC = 5 + C (N1q + 10 N2q + 5 Nm) / 5000`, C = shots, computed on the
native payload: N1q = PhasedX gates (Rz is virtual), N2q = ZZPhase/ZZMax/TK2,
Nm = measurements + resets + initial state preparations (one per qubit).
Emulators consume eHQC with the same formula; syntax checkers and local
emulators are free. For Helios the official figure uses per-shot maxima from a
10-shot syntax-checker simulation (identical for static circuits). Every
billable submission carries a server-side `max_cost` cap: `--max-cost` if given,
otherwise `1.25 × estimate + 1`. H2 caps jobs at 10,000 shots. An exact quote
is available from Nexus (`qnx.circuits.cost` / `qnx.hugr.cost`, which run on
the syntax checker). Set `QUMO_QUANTINUUM_USD_PER_HQC` to get a USD figure
(HQC prices depend on your contract).

## 5b. IonQ (`-p ionq`)

**Native client.** The IonQ path has no vendor SDK and no Python HTTP or JSON.
`plugins/hardware/native/qumo_hw/ionq_api.mojo` builds the request, calls the IonQ API v0.4 over QUMO's
own HTTP/1.1 + TLS stack (`qumo/net`, OpenSSL 3 loaded at run time with `dlopen`;
`QUMO_LIBSSL` / `QUMO_LIBCRYPTO` select the library), parses the JSON with
`qumo/core/json.mojo` and samples the counts with QUMO's seeded RNG.
`plugins/hardware/qumo_hardware/ionq.py` only adapts it to the plugin API through
the `qumo_hw_py` extension (`make py-hw`). qiskit-ionq is not needed. The previous
qiskit-ionq client stays as the fallback (`--client python`, `ionq_sdk.py`;
`pip install 'qiskit-ionq>=1.1.1'`); its counts are drawn by the SDK with numpy.
The fallback is checked with qiskit-ionq 1.1.1 and 1.2.0. From 1.2.0 the SDK reads
`GET /backends` with the key when it builds the backend object, so `--dry-run` with
`--client python` contacts the IonQ API (1.1.1 asked for the qubit count without the
key); the native client sends nothing before submission. QUMO uses neither `sharpen`
nor `error_mitigation`, which 1.2.0 deprecates in favour of `aggregation` and `debiasing`.

**Access.** An IonQ Cloud account and API key (create one at
<https://cloud.ionq.com/settings/keys>). The Mojo client reads only the
`IONQ_API_KEY` environment variable, at call time, and puts it only in the
`Authorization: apiKey ...` header of requests to the IonQ API. Redirects are
not followed, so the header never reaches another host. The key is never
returned to Python, printed, logged, or stored in a job record. `IONQ_API_URL`
overrides the API base (default `https://api.ionq.co/v0.4`); it must be https,
plain http is accepted only for a loopback host (the offline tests).

```bash
export IONQ_API_KEY=...          # in the shell that runs QUMO; never commit it
```

**Backends.** The IonQ simulator (API name `simulator`, 29 qubits) takes a noise
model. QUMO names the Aria-1 simulator `ionq_simulator:aria-1`.

| Backend | Kind | Notes |
|---|---|---|
| `ionq_simulator:aria-1` | simulator, remote | Aria-1 noise model; Aria's native two-qubit gate is MS |
| `ionq_simulator:aria-2`, `ionq_simulator:forte-1`, `ionq_simulator:forte-enterprise-1` | simulator, remote | other noise models offered by the API |
| `ionq_qpu.<device>` | QPU | refused by the plugin (`backends --provider ionq --online` lists them) |

`ionq_simulator:ideal` is refused: it returns exact probabilities, not shot-sampled
results.

Live API state on 2026-11-09 (`GET /backends`, read-only, fetched by the native
client): `simulator` available; `qpu.aria-1` and `qpu.aria-2` **retired**;
`qpu.forte-1` available (36 qubits). The listing is public: the key is not sent.

**Payload.** QUMO compiles to IONQ_BASIS (h, x, y, z, s, sdg, t, tdg, sx, rx, ry,
rz, cx, cy, cz, swap, rxx, ryy, rzz) and the Mojo client writes the
`ionq.circuit.v1` body with gateset `qis`: the same circuit list qiskit-ionq 1.1.1
and 1.2.0 write (aliases sdg -> si, tdg -> ti, sx -> v, rxx/ryy/rzz -> xx/yy/zz; CX is an `x`
gate with one control; rotations in radians). IonQ compiles the QIS gates to its
native set (gpi, gpi2, ms for Aria). Measurements become the clbit -> qubit map.
Gates outside the QIS set, resets, classical conditions and mid-circuit
measurements are refused with QM-E955 before anything is sent.

**Results.** IonQ returns a probability histogram (`GET /jobs/<id>/results/probabilities`;
outcome integer, bit q = qubit q). The client maps it through the measurement map
(leftmost character = highest clbit, as everywhere in QUMO) and draws `shots`
samples with QUMO's RNG seeded by `--seed` (0 when not given). The same seed gives
the same counts; they are not the same draws as qiskit-ionq's numpy sampler.
The same seed also goes to IonQ as `noise.seed`, as qiskit-ionq does. (qiskit-ionq
takes `noise.seed` from the backend option `sampler_seed`, not from the `run()`
argument, so the fallback sets both.) Status and
result reads are retried 3 times on 429/502/503/504 and transport errors;
submissions are never retried (the job may already exist), and a failed job
reports IonQ's `failure` code and message.

**Cost.** The unit is `unknown` with amount 0. IonQ publishes no simulator
price: `GET /jobs/estimate` refuses simulator backends ("Cost estimation is only
available for QPU backends"), and the public pricing pages were not retrievable
on 2026-11-09. No number is invented. The simulator is treated as billable, so
submission needs `--yes`.

**Shots.** The plugin caps a job at 10,000 shots (the QPU cap); the limit for
noisy simulators is not published. Confirm it before a large run.

```bash
python -m qumo_hardware run examples/foundations/bell.qasm -p ionq -b ionq_simulator:aria-1 --dry-run  # plan, no submit
python -m qumo_hardware run examples/foundations/bell.qasm -p ionq -b ionq_simulator:aria-1 --yes      # submits (cost unknown)
python -m qumo_hardware backends --provider ionq --online                                             # read-only listing
```

**Test.** `plugins/hardware/tests/test_ionq.py` runs offline against a fake IonQ API
on 127.0.0.1 (`tests/ionq_fake_server.py`), so the native HTTP client, headers,
status mapping, JSON parsing and sampling all run for real. When qiskit-ionq is
installed, the circuit JSON is also compared with that SDK's output (reference only),
and the `--client python` fallback runs with the installed SDK against the same fake
API: backend catalog, submit, status and counts.

## 6. Local emulators (`-p local`)

| Backend | What runs |
|---|---|
| `qumo-sim` | QUMO state vector, all-to-all, any gate (≤ 26 active qubits) |
| `qumo-sim:line:N`, `ring:N`, `grid:RxC`, `all:N` + optional `/basis` (`sc_cz`, `sc_ecr`, `sc_iswap`, `ion_ms`, `ion_zz`, `atom_cz`, or `rz,ry,cz`) | QUMO compile for that topology, ideal QUMO simulation |
| `qumo-sim:ibm:<fake>` / `qumo-sim:quantinuum:<device>` | exact provider TargetSpec, ideal QUMO simulation |
| `fake_<ibm>` | IBM snapshot + Aer noise via the IBM plugin's Sampler path |
| `H2-1LE`, `selene` | Quantinuum local emulators via the Quantinuum plugin |
| any `qumo-sim...` name + `+noise:<modality>` (`superconducting`, `trapped_ion`, `neutral_atom`, `custom(p1,p2,pm)`) | QUMO compile for the target, then a vendor-neutral depolarizing + readout noise model, sampled locally (free) |

### Vendor-neutral noisy emulator (`+noise:<modality>`)

A noise model named after a hardware *modality*, not a vendor, so examples can
show "what a noisy QPU does to this circuit" without picking a company:

```bash
python -m qumo_hardware run examples/foundations/ghz.qasm -p local -b 'qumo-sim:grid:4x4/sc_cz+noise:superconducting' --shots 2000
python -m qumo_hardware run examples/foundations/ghz.qasm -p local -b 'qumo-sim:all:16/ion_zz+noise:trapped_ion'
python -m qumo_hardware run examples/foundations/ghz.qasm -p local -b 'qumo-sim+noise:custom(1e-4,1e-3,2e-2)'
```

| Modality | 1q gate error | 2q gate error | readout error |
|---|---|---|---|
| `superconducting` | 2.5e-4 | 3e-3 | 1e-2 |
| `trapped_ion` | 3e-5 | 1e-3 | 3e-3 |
| `neutral_atom` | 5e-4 | 5e-3 | 1e-2 |
| `custom(p1,p2,pm)` | p1 | p2 | pm (each in [0, 0.75]) |

The rates are QUMO's `HardwareProfile` presets (qumo/compiler/resources.mojo), so
the emulator and `qumo_estimate_resources` agree on what a modality means.
After QUMO compiles the circuit for the target topology and basis, the plugin
inserts `#pragma qumo depolarize1(p1)` after every 1-qubit gate,
`depolarize2(p2)` after every 2-qubit gate (`depolarize1(p2)` per qubit for
wider gates) and `x_error(pm)` before every measurement
(`inject_noise`: native in qumo/ir/noise_inject.mojo, called from plugins/hardware/qumo_hardware/local.py).

Sampling (`sample_noisy`) calls QUMO's Mojo pre-trajectory sampler
(`sample_ptsbe`, qumo/sim/ptsbe.mojo): each shot draws its Pauli error pattern
(gate channels and readout flips) up front, and every distinct pattern is
simulated once. Exact in distribution and seeded. Circuits that are dynamic
after compilation (conditions, resets, gates after a measurement) fall outside
PTSBE (QM-E409) and use QUMO's per-shot trajectories, which are slower. Zero-rate
noise draws no sites and runs as the noise-free backend. The Python-side
planner and its process pool (`QUMO_HW_NOISE_WORKERS`) were removed: the Mojo
sampler is faster and single-process. The pragma transform is Mojo too.

The result carries `noisy: true`, `noise_model` and `noise_sampling` (method,
error-free shots, distinct patterns, noise sites); the cost estimate stays "free, local".
This is a depolarizing approximation, not a device calibration: use
`ibm:fake_<backend>` (calibration snapshot + Aer) or `quantinuum:H2-1LE` for
vendor-specific noise. Tests: plugins/hardware/tests/test_local_noise.py
(Bell fidelity drop within 3 sigma of the analytic value, determinism per
seed, noise-free unchanged, unknown modality refused, plan says local and
free).

## 7. Safety model

* Default is safe: `run` submits to a **remote** backend (anything not local)
  only with `--yes` / `confirm=True`. Without it, it compiles, validates,
  estimates, prints backend, shots and cost, and exits with code 3 / raises
  QM-E957 whose `details.plan` holds the full plan for review. The providers
  enforce the same rule again: `Provider.submit(..., confirm=False)` refuses a
  remote backend with QM-E957, so calling a provider directly is not a way
  around the gate.
* `--dry-run` and `estimate` never submit. `--max-cost` refuses (QM-E956)
  when the estimate is above the limit. It is read in the unit of the estimate
  (Quantinuum HQC/eHQC, IBM QPU seconds, qBraid credits). When there is no
  estimate to compare it with (unit `unknown`: IonQ simulator, SpeQtrum, a qBraid
  device without a quote) the cap cannot be enforced, so the submission is
  refused with QM-E956 as well, by the runner and by `Provider.submit`: drop
  `--max-cost` to accept the unquoted job, or pick a backend with a quote. Every remote job also carries a
  server-side cap: Quantinuum `max_cost` (`--max-cost`, else
  `1.25 × estimate + 1` HQC) and IBM `max_execution_time` (`--max-cost`, else
  `max(30 s, 2 × estimate)` QPU seconds).
* `qumo_py.so` (the QUMO compiler) and `qumo_hw_py.so` (the native provider clients) are loaded from an
  explicit path only: `QUMO_PY_PATH` (a directory that holds both, or the `qumo_py.so` file, whose directory
  is then used for `qumo_hw_py.so`), else `build/` of the checkout that contains the package. The current
  directory and `sys.path` are never searched, so running the CLI inside an
  untrusted directory cannot load a planted extension. A non-editable
  `pip install` of the plugin therefore needs `QUMO_PY_PATH`.
* Credentials only through the providers' standard mechanisms (IBM env vars or
  saved account; qnexus login store; IonQ `IONQ_API_KEY`, which the native client
  reads in Mojo and the fallback passes explicitly to the SDK). The plugins write
  or print no token, and none is
  stored in the repository or in job records
  (`$QUMO_HARDWARE_HOME/jobs`, default `~/.qumo/hardware/jobs`, holds job ids,
  backend names, layouts and counts).
* A job file is data, not configuration. When `status` / `result` build the
  provider again they read from `provider_options` only `client` and the names
  the provider class declares in `JOB_OPTIONS` (IBM: `channel`, `instance`,
  `account_name`, `use_fractional_gates`; Quantinuum: `project`; local:
  `use_fractional_gates`; none for IonQ, SpeQtrum and qBraid), with plain
  values. Other names are ignored, and a name that looks like an endpoint or a
  credential (`url`, `username`, `api_key`, `token`, ...) is refused with
  QM-E959 before any request. The endpoint and the credentials come from the
  current environment (for example `QUMO_SPEQTRUM_URL`), as at submit. A
  third-party provider declares `JOB_OPTIONS` on its class to have its
  `public_options()` read back.
* Job file names are the job id with every character outside `[A-Za-z0-9._-]`
  written as `%XX`, so two ids never share a file.
* Errors are coded (QM-E95x) with hints; no stack traces (set
  `QUMO_HW_DEBUG=1` to see one for an unexpected `QM-E999`).
* The test suite redirects `HOME`, the IBM account file and the job store and
  unsets `QISKIT_IBM_*`, so it can never pick up real credentials or submit.

## Error codes

New range **QM-E950–QM-E959** (inside QUMO's `QM-E9xx` interface range;
`python -m qumo_hardware errors --json`):

| Code | Meaning | Typical fix |
|---|---|---|
| QM-E950 | `build/qumo_py.so` or `build/qumo_hw_py.so` cannot be imported | `make py` / `make py-hw`, or `QUMO_PY_PATH=<dir>` |
| QM-E951 | provider SDK missing | `pip install 'qumo-hardware[ibm]'` / `[quantinuum]` / `[ionq]` / `[helios]` / `[local-quantinuum]` |
| QM-E952 | credentials missing, expired or rejected | IBM: `QISKIT_IBM_TOKEN` + `QISKIT_IBM_INSTANCE` or `save_account`; Quantinuum: `qnx.login()`; IonQ: `export IONQ_API_KEY` |
| QM-E953 | unknown provider/backend, or not available to the account | `backends --provider P [--online]` |
| QM-E954 | cannot compile (parse error, too many qubits, unbound parameters, missing file) | fix the circuit / pick a larger device |
| QM-E955 | payload rejected by the provider's own validation, or it cannot be lowered to the provider's program format (e.g. conditions on Helios) | follow the hint; for a bridge failure report the payload (`--show-qasm`) |
| QM-E956 | shot, size or cost limit exceeded; the hint is specific to the limit | shots: lower `--shots` or split the run; local emulator size: shrink the circuit or use a cloud emulator; cost: raise `--max-cost` only if intended; no quote for the backend: drop `--max-cost` or pick a backend with a quote |
| QM-E957 | not submitted: confirmation required | review the plan, add `--yes` |
| QM-E958 | unknown job id | `jobs` |
| QM-E959 | job failed, cancelled or not finished | `status JOB`, `result JOB --wait` |

These codes live in `qumo_hardware/errors.py`; they are not (yet) part of the
Mojo `error_catalog()` that generates [Error and warning codes](../reference/errors.md).

## 8. Installation and tests

Versions verified on 2026-11-01 (mocked remote paths, no live Nexus or hardware
run): guppylang 1.2.0, selene-sim 0.3.7, qnexus 0.51.2, tket 0.15.13, hugr 0.18.8,
pytket 2.18.5, pytket-quantinuum 0.59.3, pytket-qiskit 0.79.0, Python 3.12. The H2
local emulator needs pre-release quantum-pecos 0.8.0.dev8, which requires
selene-sim < 0.3 while guppylang 1.2 requires >= 0.3.1: install `[helios]` and
`[local-quantinuum]` in separate environments. qiskit-ibm-runtime must be >= 0.50.1
(0.50.0 `FoldRzzAngle` emits a `GlobalPhaseGate`, invalid on IBM hardware), which
matters only on that fallback path. The `[ibm]` extra also requires < 0.54: runtime
releases can break APIs (0.52.0 did). On 2026-11-26 the plugin tests (offline, with
fake backends and local fake servers) passed on 0.51.0 and on 0.52.1, and on 2026-12-21
on 0.53.0 (its REST client modules, `qiskit_ibm_runtime/api/`, are the same as in 0.52.1);
raise the bound after they pass on a newer release. 0.52.0 made the top-level `Sampler` / `Estimator`
client-side; the plugin imports its `Sampler` from `executor_sampler`.

The `[quantinuum]` extra requires `qnexus>=0.51,<0.53`. qnexus 0.51.3 moved to
quantinuum-schemas 8, which deletes fields that 7.8.2 only deprecated: `postprocess`
and `user_group` of `QuantinuumConfig`, `max_cost` of `QuantinuumConfig` and
`HeliosConfig`, and `n_qubits` of the emulator configurations. The plugin set none of
them, but the native client wrote `"postprocess":false` (the 7.8.2 default) and no
longer does. On 2026-12-07 the plugin tests (offline, against the fake Nexus server)
passed on qnexus 0.51.2 with quantinuum-schemas 7.8.2, and on 0.51.4 and 0.52.0 with
8.1.1; raise the bound after they pass on a newer release. No job was sent to Nexus
with either payload, and how the service treats a `postprocess` field from an older
client was not established: the schemas ignore unknown fields (`extra="ignore"`), and
8.1.1 warns that the field "will be ignored in the submission".

```bash
uv pip install --python bench/.venv/bin/python qnexus pytket-quantinuum          # IBM deps already in bench/.venv
uv pip install --python bench/.venv/bin/python "guppylang>=1.2"                  # Helios / Selene path
# or, in another venv, for the H2-1LE emulator:
# uv pip install --prerelease=allow --python <venv>/bin/python "pytket-quantinuum[pecos]==0.59.3" "pytket==2.18.5"
bench/.venv/bin/python -m pytest plugins/hardware/tests -q                        # no accounts; slow tests, and tests whose SDK is missing, skip
QUMO_HW_SLOW=1 bench/.venv/bin/python -m pytest plugins/hardware/tests -q -m slow # only the slow H2-1LE / Selene emulator tests
```

Pin `pytket` when adding the `pecos` extra: an unpinned resolve can downgrade
pytket to 1.x. The tests cover: TargetSpec extraction from five IBM snapshots
(+ fractional, directionality), Quantinuum and local targets; QUMO compilation
→ valid ISA (plugin and qiskit-ibm-runtime checks) and statevector
equivalence up to layout on IBM, Quantinuum and five local topologies; bit
order end to end with non-palindromic expected keys (single X on each qubit,
routed circuits, permuted measurements, auto measure-all, GHZ, noisy
FakeTorino, H2-1LE, Selene); wide classical registers on Quantinuum (33, 63,
64 and 98 clbits: plan, payload registers, and a round trip through a mocked
Nexus whose fake device evaluates the uploaded payload; register split on the
real H2-1LE emulator); conditions refused on Helios and on > 63-bit H2
registers; both OpenQASM 2 exporter styles loading 1:1 into Qiskit and pytket;
native Quantinuum payloads (1:1 gate counts, operator equivalence); HQC and
QPU-time formulas; IBM server-side cap, mock-result flags, SDK errors mapped to
QM-E95x with redaction, the fake-backend size guard and `--fractional` notes;
mocked qnexus and IBM submissions/status/results; provider-level confirmation;
`qumo_py.so` never loaded from the working directory; CLI JSON, exit codes
(including failed jobs and Ctrl-C), refusal without `--yes`, credential errors
without tracebacks, no `fake_nighthawk` warning.

## Weekly provider watch

`.github/workflows/provider-watch.yml` runs every Monday (and on demand). It uses no credentials and submits nothing.

| Provider | Published API spec | Unauthenticated endpoint | Vendor client (release and protocol modules) |
|---|---|---|---|
| IBM Quantum | yes | yes | `qiskit-ibm-runtime` |
| Quantinuum Nexus | yes | yes | `qnexus` |
| qBraid | yes | yes | `qbraid` |
| IonQ | none found | yes, with field names | `qiskit-ionq` |
| Pasqal | none found | yes | `pasqal-cloud` |
| SpeQtrum | none found | no default URL | `qilisdk` |

It also runs the plugin tests against the newest vendor SDKs, ignoring the upper bounds in `pyproject.toml`. A failure opens, or comments on, one issue labelled `provider-watch`.

To handle a report: read the listed change in the reference (spec or SDK source), patch the native client and the Python fallback, add or adjust the fake-server test, then run `make provider-watch` and accept the new state:

```bash
python3 plugins/hardware/watch/provider_watch.py --update
```

What it does not see: behaviour behind authentication (job submission, result formats) is only covered as far as the spec or the vendor client describes it. Nothing here runs against a real account.

## 9. Adding a provider (Braket, IQM, ...)

1. Write a class with the `Provider` methods (copy `quantinuum.py` for an
   all-to-all device or `ibm.py` for a coupling map). `target()` returns a
   `TargetSpec` in QUMO gate names; `prepare()` translates QUMO's OpenQASM 2
   1:1 (`qasm_bridge.to_qiskit` / `to_pytket` or the vendor's OpenQASM 3 import).
2. Map results to the user's clbits: if the service returns per-clbit data use
   `reorder_counts`; if it returns per-physical-qubit data use
   `physical_counts_to_clbits(counts, measured_qubits, compiled)`.
3. `is_local()` must be `False` for anything that leaves the machine (the
   safety gate depends on it); `estimate_cost()` must return the provider's
   billing unit.
4. Register it, either in `registry.BUILTIN` or from a separate package:
   `[project.entry-points."qumo_hardware.providers"] braket = "qumo_braket:BraketProvider"`.
5. Add tests with mocked SDK calls (see `tests/test_quantinuum.py`).

Vendor code goes in `plugins/hardware`, never under `qumo/` (`make check-neutrality`;
[Architecture](../reference/architecture.md#4c-vendor-code-outside-qumo)). A provider that only
calls a vendor SDK needs the steps above and no Mojo. For a built-in provider with a
native Mojo client:

1. Write `plugins/hardware/native/qumo_hw/<vendor>_api.mojo` over `qumo.net`, and use
   `qumo_hw.common.loopback_host` as the only exception to https. The file scan of
   `check-neutrality` takes the vendor names from the `*_api.mojo` files, so the new
   name is covered.
2. Import it in `plugins/hardware/native/qumo_hw_py.mojo` and register its functions there with
   `m.def_function` (`make py-hw`). Nothing of a vendor goes into `python/qumo_py.mojo`.
3. Add the provider class under `qumo_hardware/`, and its loaders in `registry.py`:
   `BUILTIN`, `NATIVE` and, if there is an SDK fallback, `PYTHON`.
4. Test the client against a fake server on 127.0.0.1 (see `tests/test_ionq.py`), and
   add it to the table of [plugins/hardware/native/README.md](../../plugins/hardware/native/README.md).

Notes for the next ones:

* **Amazon Braket** (`amazon-braket-sdk`): `AwsDevice(arn).properties` gives
  the native gate set and connectivity (`paradigm.connectivity`, empty = all-to-all);
  submit OpenQASM 3 `Program` with `disable_qubit_rewiring=True` (verbatim box)
  so QUMO's layout is kept; `result.measurement_counts` are keyed by
  `measured_qubits` order → `physical_counts_to_clbits`. Cost: per task + per
  shot (device pricing table).
* **IonQ QPUs** (`ionq_qpu.*`): the simulator is built in (section 5b). QPU
  submission is not enabled yet. Before enabling it, price the job: the
  `GET /jobs/estimate` endpoint answers for QPU backends only. The native
  gates are `gpi, gpi2, ms/zz`, which the IonQ service compiles to from the
  QIS gates, so no client-side rebase is needed.
* **IQM** (`iqm-client`): coupling map from `DynamicQuantumArchitecture`,
  native `prx` + `cz`; QUMO's `rz, rx, ry, cz` maps with `rz` absorbed into
  `prx` phases.

## 10. Limitations

* SpeQtrum (`-p speqtrum`, `qumo_hardware/speqtrum.py`): the service publishes no
  topology, so targets come from `--targets FILE` (JSON `{device code: target spec}`)
  or `SpeQtrumProvider(targets=...)`. No cost is published, so `--max-cost` is refused
  (QM-E956). `QUMO_SPEQTRUM_URL` is required and has no default. The login audience
  defaults to `urn:qilimanjaro.tech:public-api:pro`, the one qilisdk 0.4.0 sends for its
  default deployment (it was `...:beren` up to qilisdk 0.3.2); set
  `QUMO_SPEQTRUM_AUDIENCE` for a deployment that expects another.
  Acceptance of QUMO's YAML payload by the live service is unverified: the
  provider was tested only against a local fake server. Results that carry YAML tags
  are refused with QM-E955 and an `UnsafeFormatWarning` at the moment they are read,
  and nothing in them is loaded. See `docs/research/qilisdk-mapping.md`.

* Programs: a `while`, classical variables or any other runtime region cannot run on
  hardware yet. The payload here is OpenQASM 2, which has no loops, so text, a file or
  a `qumo_py.Program` with runtime regions is QM-E954 before anything reaches a
  provider. A program without runtime regions is a circuit and compiles
  ([Control flow and classical variables](../reference/control-flow.md)).
* Single circuit per job (no PUB broadcasting / parameter sweeps / sessions or
  batches yet); parameters are bound once before submission.
* Dynamic circuits: mid-circuit measurements and conditions on whole classical
  registers (`if(c==k)`) compile and run locally and on H2 (registers up to 63
  bits); single-bit conditions (e.g. `examples/foundations/teleport.qasm`) are refused
  with QM-E954 because the bridges use OpenQASM 2 (an OpenQASM 3 bridge is the
  fix); Helios refuses conditions (QM-E955, see section 5). Dynamic circuits
  are untested on IBM and Quantinuum hardware.
* Region selection is a greedy heuristic on per-qubit readout and per-edge
  two-qubit errors; QUMO's own layout does not yet consume error rates.
* Cost figures are estimates (IBM: QPU-time heuristic; Quantinuum: HQC formula
  on the static circuit). Use the providers' quotes (`--ibm-dry-run`,
  `qnx.circuits.cost`) for billing-grade numbers.
* Quantinuum device table and nominal error rates are static (verified
  2026-10-12); `backends --online` shows what Nexus offers your account.
* Helios submission depends on guppylang's `load_pytket` (compiled with
  `with_minimal_opt()`, so Guppy does not re-optimise QUMO's output) and on HUGR
  acceptance by Helios; it is exercised locally with Selene
  and with mocked Nexus calls, not on Helios hardware.
* The IBM ECR direction fix and fractional-angle folding use Qiskit passes
  (semantics-preserving and reported); everything else is QUMO's output.
* `qasm_bridge` removes the `gate` definitions of gates the SDK knows natively
  with the same matrix (Qiskit: `ecr`, `iswap`, `iswapdg`, `ryy`, `rzx`, `ccz`
  as built-in classes, the rest via `LEGACY_CUSTOM_INSTRUCTIONS`; pytket:
  `sx, sxdg, swap, cswap, crx, cry, rxx, rzz, ecr`), so each hardware gate
  stays one SDK gate. This started as a workaround for an older exporter that
  defined `ecr` through the undeclared `rzx`; it is also what keeps `rzz` a
  single `ZZPhase` now that the fixed exporter defines every non-qelib1 gate.
  Both exporter styles are covered by tests.
* The IBM fake-backend guard (26 active qubits) and the local emulator limits
  are memory guards, not properties of the devices.
* The IBM server-side cap uses a heuristic estimate; if IBM cancels a job for
  exceeding `max_execution_time`, rerun with a larger `--max-cost`.

## Sources

* qiskit-ionq 1.1.1 source, used as the reference for the native wire format (`ionq_provider.py` backends `ionq_simulator` / `ionq_qpu`,
  `ionq_backend.py` simulator `max_shots=1` and `noise_model` run option,
  `helpers.py` `resolve_credentials` and `native_2q_gate`, `ionq_job.py`
  `map_output`) and README: <https://github.com/qiskit-community/qiskit-ionq>
* IonQ API v0.4, read-only on 2026-11-09: `GET /backends` (simulator noise models,
  QPU status), `GET /backends/simulator`, `GET /jobs/estimate` (QPU only). IonQ
  pricing pages were not retrievable on that date, so the simulator price is unknown.
* qiskit-ibm-runtime release notes (0.47–0.50: Executor, client-side Sampler,
  SamplerV2 deprecation, `dry_run`, `instance="auto"`, fractional-gate fixes):
  <https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/release-notes>
* IBM, "Estimate job run time" (overhead + (rep_delay + circuit length) × executions):
  <https://quantum.cloud.ibm.com/docs/en/guides/estimate-job-run-time>
* IBM Quantum pricing (Open Plan "up to 10 minutes of runtime per month"; Pay-As-You-Go
  "starts at $96 USD / minute", billed per second; checked 2026-10-12): <https://www.ibm.com/quantum/pricing>
* IBM, "Maximum execution time" (`max_execution_time` is QPU usage, jobs over it are cancelled,
  three-hour service maximum; Open Plan 10 minutes per 28-day rolling window):
  <https://quantum.cloud.ibm.com/docs/en/guides/max-execution-time>
* qiskit-ibm-runtime 0.50 source: `accounts/management.py` (QISKIT_IBM_* variables,
  `~/.qiskit/qiskit-ibm.json`), `executor_sampler/sampler.py`, `utils/utils.py`
  (`is_isa_circuit`, rzz angle check), `transpiler/passes/basis/fold_rzz_angle.py`.
* Quantinuum Nexus, getting started (login, projects, `start_execute_job`, results):
  <https://docs.quantinuum.com/nexus/trainings/notebooks/basics/getting_started.html>
* Quantinuum Helios getting started and job costing (HeliosConfig, Helios-1E,
  Helios-1SC, HQC formula with per-shot maxima):
  <https://docs.quantinuum.com/systems/trainings/helios/getting_started/>,
  <https://docs.quantinuum.com/systems/trainings/helios/getting_started/costing.html>
* Quantinuum H2 operation (native gates Rz/PhasedX/ZZMax/ZZPhase/TK2, 10,000 shots per job):
  <https://docs.quantinuum.com/systems/user_guide/hardware_user_guide/h2.html>
* Azure Quantum, Quantinuum provider (HQC/eHQC formula, H2 emulators and syntax checkers):
  <https://learn.microsoft.com/azure/quantum/provider-quantinuum>
* pytket-quantinuum changelog (remote submission removed in 0.56, local emulator kept):
  <https://docs.quantinuum.com/tket/extensions/pytket-quantinuum/changelog.html>
* quantinuum-schemas 8.1.1 source, `models/backend_config.py` (fields deleted from
  `QuantinuumConfig`, `HeliosConfig` and the emulator configurations; `UnknownFieldWarning`),
  compared with 7.8.2; qnexus changelog, v0.51.3 ("Update quantinuum-schemas to v8.0.0"):
  <https://github.com/Quantinuum/qnexus/blob/main/CHANGELOG.md>
* qnexus 0.51.1 and quantinuum-schemas 7.8.2 source (`QuantinuumConfig`,
  `HeliosConfig`, `HeliosEmulatorConfig.n_qubits` deprecation,
  `KNOWN_NEXUS_HELIOS_EMULATORS`, token store `~/.qnx/auth`).
* pytket 2.18.5 `pytket.qasm.circuit_from_qasm_str(..., maxwidth=32)` and
  pytket-quantinuum 0.59.3 `backends/api_wrappers.py`
  (`max_classical_register_width: 63`).
