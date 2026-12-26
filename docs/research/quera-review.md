---
title: QuEra review
section: research
status: review
aliases: [docs/QUERA_REVIEW.md, docs/REVIEW_QUERA.md]
---

# QuEra on GitHub: what QUMO can use, and how to support QuEra hardware

Reviewed on 2026-12-10. **This is a proposal. Nothing here is implemented.** Sources: the GitHub API (metadata, READMEs, LICENSE files, release lists), PyPI, and QuEra, AWS and bloqade documentation pages. No package was installed or run. Statements about QUMO come from reading its source. "Not verified" marks what could not be confirmed. Complements [Plan: tsim and bloqade-analog](plans/tsim-bloqade.md), which covers `tsim` and `bloqade-analog` and is not repeated here.

## 1. The organisation at a glance

Organisation: <https://github.com/QuEraComputing> (the URL with `QueraComputing` is the same account).

| Repo | What it is | Licence | State | Verdict for QUMO |
|---|---|---|---|---|
| bloqade-analog | Analog (Aquila) SDK | Apache-2.0 | 0.16.9, maintenance | planned, see [Plan: tsim and bloqade-analog](plans/tsim-bloqade.md) |
| tsim | Non-Clifford QEC sampler | Apache-2.0 | 1.1.0 | planned, see [Plan: tsim and bloqade-analog](plans/tsim-bloqade.md) |
| bloqade-circuit | Circuit eDSLs on Kirin (squin, native, qasm2/3, stim, cirq, qbraid, jeff) | Apache-2.0 with LLVM exception (GitHub shows NOASSERTION; the LICENSE text was read) | 0.15.9, alpha | test oracle for lowering and QASM |
| bloqade-core | Grid geometry dialect, `Device` and `Task` framework, QLAM submission | Apache-2.0 | 0.7.0 | integration reference |
| bloqade | The Gemini SDK: ArchSpec builders (`gemini_full`), logical devices, Steane kernels | same as bloqade-circuit | 0.38.0 | architecture data, QEC regression cases |
| bloqade-lanes | Zoned neutral-atom compiler: placement, move synthesis (Rust search crate), bytecode, ArchSpec JSON v2.0 | Apache-2.0 (README adds "with LLVM Exceptions") | 0.11.11 on GitHub, 0.13.1 on PyPI | **the most reusable repo**: model and algorithm to reimplement |
| bloqade-decoders | Decoder interface: a Stim DEM in, boolean detector arrays in, observable corrections out | Apache-2.0 | no releases | copy the interface shape |
| ppvm | Pauli propagation and generalised stabiliser tableau, Rust | Apache-2.0 | 0.4.1 | independent oracle |
| kirin | Python compiler framework (SSA, dialects, JSON serialisation) | Apache-2.0 with LLVM exception | 0.23.0 | JSON interchange only; do not adopt the framework |
| vihaco | Rust virtual-ISA framework; lanes' bytecode container | MIT (text) | 0.8.1 | format only; opcodes renumber between releases |
| UnitDiskMapping.jl | Reduce MWIS, QUBO, factoring to MIS on unit-disk grids | not named | 24 stars | algorithm for MIS examples |
| GenericTensorNetworks.jl | Independent-set counting by tensor networks | not named | 118 stars | independent oracle for MIS optima |
| bloqade-python-mis | Greedy and cluster postprocessing of Rydberg bitstrings | Apache-2.0 | research code | neutral postprocessing for examples |
| quera-ahs-utils | Braket AHS helpers; `parallelize` packs small jobs into the field of view | not named | deprecated | idea only |
| QuEra-braket-examples | Aquila program examples | MIT | superseded | fixtures for the AHS export |
| QRC-tutorials | Reservoir computing on Aquila | none stated | notebooks | example idea |
| bloqade-shuttle, Agent-Skills, M-LOOP, vscode-stim, education repos | deprecated, internal, generic, or editor tooling | mixed | - | skip |

Check each repo's own LICENSE before copying anything. A port that follows their code is a derivative work: keep notices and attribute.

## 2. What QUMO already has, and the gap

- `Target.neutral_atom(rows, cols, radius)` and the basis `atom_cz` ({rz, rx, ry, cz}): a flat grid with nearest-neighbour CZ. No zones, no atom movement, no native R gate.
- `qumo.ir.analog` and `qumo.sim.rydberg`: a global drive on a register, noiseless, up to 20 atoms. One export: Pulser (Pasqal plugin).
- `plugins/hardware`: IBM, Quantinuum, IonQ, qBraid, Pasqal, SpeQtrum. qBraid refuses `braket_ahs` payloads.

## 3. What to use or integrate, ranked

1. **Native gate set R / Rz / CZ with virtual-Z elimination** (small, core, vendor-neutral). Gemini-class hardware runs `R(axis, angle)` and `CZ`; subset-addressed Rz is not executable, so Rz folds into the axis of the next R (bloqade-lanes, Rz-elimination spec). Add a basis preset named for the modality (for example `atom_r_cz`) and a pass that folds Rz. Validate against `bloqade-circuit`'s `squin2native` output as an independent oracle.
2. **AHS JSON export and result import for analog programs** (plugin side, already ranked "adopt now" in [Plan: tsim and bloqade-analog](plans/tsim-bloqade.md)). Details in §4.
3. **Zoned architecture model** (medium to large). Add to `Target` a data model of zones (gate and storage), site, word and zone buses, `entangling_pairs`, `blockade_radius`, taken from the ArchSpec v2 JSON of bloqade-lanes as an input format, and reimplement placement and lane scheduling in Mojo as a pass. Reasons not to start here: lanes is early stage (75 open issues), its move-policy DSL is still being designed, and its JSON Schema file was referenced but not found in the tree.
4. **Local detuning** in `qumo.ir.analog` and `qumo.sim.rydberg` (medium). Needed by the AHS export (experimental on Aquila, on request via Braket Direct) and by reservoir-computing examples.
5. **Decoder interface**: take the shape of bloqade-decoders (DEM in, boolean arrays out) for QUMO's decoder API, plus a DEM text importer, if QUMO does not already offer it.
6. **Oracles and fixtures**: ppvm and the lanes bytecode validator as independent checks; QuEra-braket-examples (MIT) as AHS fixtures; GenericTensorNetworks for MIS optima; UnitDiskMapping and the postprocessing of bloqade-python-mis for MIS examples.
7. **Skip**: Kirin as a dependency, vihaco, bloqade-shuttle, Agent-Skills, M-LOOP.

## 4. How to support QuEra hardware

What an outside user can reach today (as of 2026-12-10):

| Machine | Route | Status |
|---|---|---|
| **Aquila** (analog, up to 256 atoms) | Amazon Braket, with the user's own AWS account, device `arn:aws:braket:us-east-1::device/qpu/quera/Aquila`. Pricing per AWS: $0.30 per task and $0.01 per shot. qBraid also lists Aquila access (2023 press release; current device list not verified) | open |
| **Gemini** (digital, 260 qubits) | QuEra Premium Cloud Access or pilot collaborations, by enquiry. Via QLAM for tenants with credentials | gated; eligibility not verified |
| **Libra** (fault tolerant) | announced for Braket in 2028 | not available |

QLAM (QuEra's REST platform) uses OAuth2 and exposes tasks, results and task profiles. Its client is `qlam-core` 0.10.0 on PyPI. The endpoints and task schema are not documented in the pages read. The PyPI licence is stated inconsistently across our two readings (one found none, one found Apache-2.0): confirm before depending on it.

### Phase 1: Aquila through the AWS Braket API, opt-in

1. `ahs_json(AnalogProgram)`: `braket.ir.ahs.program` version 1: register sites in metres, `filling`, driving fields (amplitude, phase, detuning) as time series in rad/s, s and rad, `localDetuning` when present. Units: um to m, ns to s, rad/us to rad/s. Raise on anything it cannot express exactly (a jump between pulses). Limits come from a capabilities JSON given as input; no Aquila number is built in. Lives in `plugins/hardware/native/qumo_hw/`.
2. A **dry run first** (`--dry-run`): write the JSON and the cost estimate ($0.30 + $0.01 per shot) and submit nothing.
3. Submission through boto3 as an optional extra (like the vendor SDK fallbacks), the user's AWS credentials, `--yes` and a maximum cost cap like qBraid's QM-E956. Braket results land in S3, which is why a native client needs AWS request signing (SigV4) for both the API and S3. That is a large piece: defer it until the Python route has been used.
4. Result import: `measurements[].shotResult.preSequence` and `postSequence`. **Trap:** in `postSequence`, 1 means ground state and 0 means Rydberg or empty, the opposite of a Rydberg-density convention. Test this with a fixture.
5. Show the Aquila-specific limits as plugin data (`capabilities.json`), refreshed by the weekly provider watch (add Braket schemas, `qlam-core` and `bloqade-lanes` to it).

Success criterion: the output equals a golden file derived by hand from the published schema; discontinuous input raises; the local Braket AHS simulator, given the same C6, agrees with `simulate_analog` within a total-variation bound fixed in advance (this check is run by the user, since it needs the Braket SDK). The device's own validation rules are server-side and cannot be tested without a paid submission.

### Phase 2: Gemini, offline first

1. With the native gate set (item 1 above), `qumo compile --target neutral_atom:... --basis atom_r_cz` writes OpenQASM in R/Rz/CZ form. QuEra advertises a QASM-level interface for Gemini; this is what an outside user can hand to them in a pilot.
2. When a user has a QLAM tenant: an optional extra wrapping `qlam-core` (`TasksClient.create`, qpu mode, program language). Credentials stay in the user's environment and in QuEra's own config; QUMO never stores tokens. Do this only after someone with access has confirmed the task schema, because QUMO cannot test it offline.
3. Zoned compilation (item 3) only after (1), and only against ArchSpec data a user supplies or QuEra publishes.

### Neutrality rules

No QuEra name under `qumo/`. Core additions are named after the modality (`atom_r_cz`, zones, local detuning). Vendor formats (AHS JSON, QLAM, ArchSpec if kept) live in `plugins/hardware`. QuEra is never a default provider.

## 5. Suggested order of pull requests

| # | Slice | Size | Depends on |
|---|---|---|---|
| 1 | `atom_r_cz` basis and Rz folding, checked against bloqade-circuit output | S | - |
| 2 | AHS export, dry run, limits check, result import with the inversion fixture | S-M | - |
| 3 | boto3 submission extra with cost cap | M | 2 |
| 4 | Local detuning in the analog IR and simulator | M | 2 |
| 5 | QuEra rows in the weekly provider watch | S | 2 |
| 6 | Zoned target model and move scheduling | L | 1 |
| 7 | QLAM extra | S-M | access to a tenant |

## 6. Not verified

Aquila's current availability windows and numeric paradigm limits (the page read defers to the device calibration tab; its example is stamped 2024); qBraid's current QuEra device name; QLAM eligibility, endpoints and task schema; the `qlam-core` licence; whether a physical Gemini QPU is exposed through QLAM; the lanes ArchSpec JSON Schema file; arXiv:2610.18225 (cited by ppvm); the bloqade docs site (returned 404). Performance of anything QuEra publishes is vendor-reported.
