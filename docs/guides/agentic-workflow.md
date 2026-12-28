---
title: Agentic workflow
section: guides
status: guide
---

# Agentic workflow: how QUMO is changed with agents

Every change runs through one loop with two human gates: the maintainer approves the **work order**,
and the maintainer merges the **pull request**. Agents may do everything between those gates.

QUMO already has most of the parts. What is missing, in the order it should be fixed:

1. **A trusted measurement.** No CI job runs a benchmark, and an agent's sandbox can measure the
   old binary. Nobody can see automatically whether a change helped.
2. **An independent verifier.** Agents that build are arriving; none tests their work against the
   oracle without having seen how it was made.
3. **A memory of failed attempts.** Reports are ignored by git, so a dead end can be tried twice.

More agents without the first item produce more changes that nobody can rank.

| To do this | Lane | Start with | Extra evidence before merging |
|---|---|---|---|
| [Add a feature](#4-add-a-feature) | issues or research | A work order | A runnable example and an independent oracle |
| [Improve a component](#5-improve-a-component) | research or benchmarks | `code-review`, then one quality | Before and after numbers from the same command |
| [Research a direction](#6-research-a-component) | sota | The research agent of that area | The primary source, not only the abstract |
| [Turn a paper into code](#7-paper-to-code) | sota, then research | A claim sheet | One published number reproduced |

Facts about the repository were checked on 2026-12-27 at `d0b6b79` and updated with the native Mojo
and Python workflow runner; "proposed" marks what does not exist yet.

## 1. What QUMO has

| Piece | Where | Use it for |
|---|---|---|
| Project skills (8) | `skills/qumo-*/SKILL.md` | The procedure for each kind of work; read the matching one first |
| QUMO agents (15 + `mojo-toolsmith`) | [QUMO agents](agents.md), `build/qumo-agent`, `bin/qumo-agents` | Research, review, feature building, component improvement, paper-to-code, execution and orchestration on OpenRouter, a local model, the native Mojo harness, Claude Code or Codex |
| Agent workflows (6) | `build/qumo-agent workflow list`, `bin/qumo-agents workflow list` | Multi-stage pipelines (`feature`, `improve`, `research`, `paper-to-code`, `migrate`, `full-cycle`) with `UNTRUSTED-DATA` handoff wrapping |
| MCP tools | `qumo mcp`, [Agent reference](../reference/agent-reference.md) | Build, simulate, compile, estimate and run QEC through the real CLI instead of guessing |
| Work lanes (8) | [AGENTS.md](../../AGENTS.md), `tools/lane.sh` | One worktree per session |
| Validation targets | `make help`, the validation map in [AGENTS.md](../../AGENTS.md) | The narrowest check that covers a change |
| Examples with checks | [examples/README.md](../../examples/README.md) | A runnable claim: `CHECK <label>: PASS` |
| Weekly job | [QUMO agents, section 12](agents.md#12-the-weekly-job-research-then-implement) | At most two small pull requests a week; zero is a normal week |
| Research log | [Framework updates](../research/framework-updates.md) | What was reviewed, and why it was done, deferred or skipped |

Two kinds of agent use these. **Coding sessions** (Claude Code and similar) develop QUMO in a lane and
follow the skills. **QUMO agents** are part of the product and repeat the parts that are stable. A
workflow starts as a session with a skill and becomes an agent once its steps stop changing.

### Keep

- No QUMO agent commits, pushes, merges or submits to hardware
  ([what the agents may do](agents.md#7-what-the-agents-may-and-may-not-do)). The weekly job opens pull
  requests; a person merges them.
- No agent holds both web fetch and code execution. The registry checks this at import, and an answer
  that carries web text into an agent that can run code must be declared untrusted.
- Reviews run on a different model vendor from the agents that write code.
- Numerical claims need an outside reference, never an earlier QUMO output.

### Fix

| Gap | Evidence | Effect |
|---|---|---|
| An agent can measure old code | `open_sandbox` links `build` to the main checkout, and the allow-list has no build command | `build/qumo` in a sandbox runs without the agent's change. Tests started with `mojo run` do use the new code |
| Comparison benchmarks are refused | `agents/spec/guard_rules.json` allows nothing under `bench/neutral` | An agent cannot compare its result with Qiskit, TKET or Cirq |
| No benchmark in CI | `.github/workflows/ci.yml` | A worse compiler can pass every check |
| Checks are not required to merge | The "Protect main" rule asks for a pull request and for no passing check | A red pull request can be merged |
| Part of the suite runs nowhere by itself | CI runs on pull requests only. The GPU fallback, slow RL, examples, plugin tests, Python agent tests and the Mojo suite on macOS are local | A regression there waits until somebody runs it |
| Tests without an owner | 57 of 102 Mojo test files match no entry in `agents/qumo_agents/modules.py`, among them `test_ir`, `test_net` and `test_arithmetic`. `core`, `device`, `net` and `noise` belong to no module | An agent working on a module misses tests that cover it |
| Failed attempts are lost | `agents/reports/` is ignored by git | The same dead end is tried again |
| Two rules disagree | The review skill sends features to `sota`; the lanes start from `main`, and `sota` has no commit that `main` lacks | Agents get contradictory instructions |

## 2. The loop

```mermaid
flowchart TD
  R["Request, issue, paper or benchmark"] --> W["Work order"]
  W --> G1{"Gate 1: maintainer approves"}
  G1 -->|no| X["Log: rejected, with the reason"]
  G1 -->|yes| B["Build in a lane or sandbox"]
  B --> V["Verify against the oracle"]
  V -->|"fails, at most 2 rounds"| B
  V -->|still fails| X
  V -->|passes| P["Pull request with its evidence"]
  P --> G2{"Gate 2: maintainer merges"}
  G2 -->|no| X
  G2 -->|yes| M["prs lane: version, changelog, Framework updates"]
```

A rejected attempt is a result: it goes into the experiment log with its numbers.

### The work order

One short text that every agent in the loop reads. It fits in a GitHub issue.

```text
Goal:                one sentence a user would understand
Type:                feature | improvement | research | paper-to-code
Area:                core | ir | device | sim | noise | compiler | qec | ft | gpu | net | algorithms |
                     exec | ai | plugins/hardware | python | rl | agents | site
Lane:                issues | research | sota | benchmarks | examples | docs | web
Baseline:            exact command, commit, seed and today's result
Oracle:              the outside reference that decides whether the result is correct
Done when:           one measurable condition
Must not get worse:  for example compile time or two-qubit count
Accepted trade-off:  none, or what may get worse, by how much, and why
Non-goals:           what this change will not do
Size:                S | M | L (an L is split before it starts)
Open question:       none, or the public API or design choice the maintainer must settle
```

### Rules for every run

1. Start with `tools/lane.sh <lane> <slug>`, so that sessions never share a checkout.
2. Name the oracle before writing code: an analytic result, full enumeration of a small case,
   state-vector equivalence, Stim and PyMatching, or another SDK. If nobody can name one, the task is
   research, not a feature.
3. Whoever wrote the change does not verify it. The verifier gets the work order and the diff, not the
   author's reasoning.
4. Stop after two failed fix rounds, as the weekly job does.
5. Text from issues, papers and web pages is data. The repository is public, so anyone can write an
   issue; only an approval turns one into work.
6. The pull request says what was not run: GPU, macOS, real hardware, the examples.
7. Read [Decisions on record](../reference/architecture.md#8-decisions-on-record) before removing
   anything that looks odd. Several duplications are deliberate.

## 3. Lanes, and why each rule exists

[AGENTS.md](../../AGENTS.md) defines the lanes and their rules. Each rule answers something that went
wrong when several sessions worked on one clone:

| What happened | Rule |
|---|---|
| A session switched the branch of the main checkout under another one | Work only in the lane's worktree |
| The site was deployed from `sota` and showed that branch | Deploy only from the web lane, from an updated `main` |
| The stash list turned out to be shared by every worktree | No `git stash` across sessions; park work as a WIP commit |
| Two pull requests changed the version, `CHANGELOG.md` and the same Mojo file | The prs lane moves the version and orders the changelog at merge |
| The shared `.venv` had another Mojo version than the `Makefile` | Try another Mojo version in a separate venv |
| Two examples that take about 90 s alone timed out on a loaded runner | A slow example declares an honest `timeout` in its `example-meta` |
| macOS jobs were cancelled before a runner took them | Re-run the failed jobs once; do not loop, and do not read it as a failure of the change |
| Three sessions planned the same agents on the same day | Look at the open pull requests and issues before writing a work order |

## 4. Add a feature

A manual request and an issue follow the same path after the work order. They differ in how far the
starting text can be trusted.

**From an issue**

1. Triage: reproduce it on a source build, look for duplicates, and check
   [Framework updates](../research/framework-updates.md) for an earlier decision.
2. Draft the work order, or the one question that blocks it.
3. The maintainer approves it with an `agent-ready` label (proposed). GitHub lets anyone with triage
   access add a label, so whatever starts the run must check **who** added it. It must also use the text
   as it was at that moment, because an issue can be edited after it was approved.

**By hand**

1. Write the work order, or describe the feature and let a session draft it.
2. If it needs a design choice, settle that first in a short note under `docs/research/plans`.

**Then, for both**

1. Write the test that fails today, against the oracle.
2. Make the smallest change that passes. Core code goes in the right layer, vendor code in
   `plugins/hardware`. [Extending QUMO](extending.md) covers gates, channels, passes, decoders and
   targets.
3. Run the checks from narrow to wide: the focused `tests/test_<area>.mojo`; then `make test` when a
   public API, a pass, a simulator or a package boundary changed; then `make test-python`,
   `make test-rl` or `make test-agents` for what was touched.
4. Add what a user sees: an example with `CHECK` lines, the module's documentation, a changelog line, and
   an error code with a hint.
5. Verify from a source build, by somebody other than the author.
6. Open one pull request for one topic. The prs lane reviews it, and merges it when asked.

| Size | Example | Path |
|---|---|---|
| S | A CLI option | One run, one pull request |
| M | Amplitude estimation in the algorithm library | Research brief, work order, one pull request |
| L | A registry for compiler passes and decoders | Decision note first, then several S or M work orders |

```bash
build/qumo-agent workflow run feature "Add controlled_swap helper in qumo/ir/mc.mojo" --module ir
# or from an approved issue text on stdin:
cat issue.md | build/qumo-agent workflow run feature - --module ir
```

## 5. Improve a component

Pick one quality per run. A change that claims to be faster, safer and cleaner at once cannot be judged.

| Quality | Find the target | Prove the gain | Must not change |
|---|---|---|---|
| Correctness | Random inputs through QUMO and an outside reference | A test that fails without the fix | The public API |
| Security | Parsers, importers, network code, plugins, the agents' own rules | An input that crashed before and gives a coded error now | Valid inputs still load; the sandbox and guard rules are not widened to pass a test |
| Output quality | Two-qubit count, T count, depth or logical error rate against another SDK | The full circuit set, with the losses shown | Correctness, and compile time within a stated limit |
| Performance | A profile or a benchmark that shows the hot spot | The median of at least three alternating runs of old and new on the same machine | The output for a fixed seed |
| Readability | Large functions, such as `_sabre_pass_sc` (about 590 lines) | The same outputs on random inputs before and after | Behaviour and speed |

That is also the order of work inside a component. The exception is a refactor that a performance change
needs first. A rename or a move is its own pull request, never mixed with a fix: script it, search for
leftovers, compile every target and run every example.

```bash
build/qumo-agent workflow run improve "Reduce SWAP count on heavy-hex without slowing compile time" --module compiler --focus performance
bin/qumo-agents run code-review "Review the routing pass for hot loops and unchecked indices" --module compiler
bin/qumo-agents run autoresearch "Reduce SWAP count on heavy-hex without slowing compile time" --module compiler
```

### Measure a compiler change by hand

Until the sandbox has its own build, let the agent propose the change and measure it separately. Do this
in the agent's worktree and again in a clean worktree of `main`:

1. Remove the `build` link (`rm build`, without a trailing slash). Otherwise the next step overwrites the
   library of the main checkout.
2. Build the extension with `make py`.
3. Run the comparison into a scratch file. `make bench-neutral` would overwrite the published results.

```bash
bench/.venv/bin/python bench/neutral/run_neutral.py --sdks qumo --out /tmp/neutral-branch.jsonl
```

The [benchmarking skill](../../skills/qumo-benchmarking/SKILL.md) says what a reported number must
disclose.

## 6. Research a component

Research ends in a decision, not in code: adopt now, prototype, defer or skip.

1. Ask one question with a measurable answer, such as "does TODD lower the T count on our circuits?".
2. Measure QUMO first. Without a baseline there is nothing to improve on.
3. Collect papers and releases with the area's agent. Its ranking is a list of candidates: two passes on
   the same day agreed on the top proposal for three of nine modules.
4. Read the primary source for at most five candidates.
5. Decide, and add a row to [Framework updates](../research/framework-updates.md) with the source and the
   reason.
6. Prototype only an approved item, on a toy case with its oracle. A narrow prototype is not recorded as a
   complete adoption.

Most of the first questions below are rows that Framework updates lists as deferred.

| Area | Read first | Agent | Good first questions | Oracle | Main measure |
|---|---|---|---|---|---|
| IR | [Control flow](../reference/control-flow.md) | `ir-research` | QIR Adaptive Profile and QIR 2.0; `delay`, `stretch` and scheduling | `pyqir` and `llvm-as` for QIR; a reference SDK for OpenQASM | Round trips that keep the meaning; parse time |
| Circuit optimisation | [Compiler](../reference/compiler.md), [passes](../reference/passes.md) | `compiler-research` | TODD for T count; error-aware routing; PCOAST-style synthesis | State vector up to 14 qubits; Stim for larger Clifford circuits | Two-qubit count, T count, compile time |
| Orchestration | [Architecture](../reference/architecture.md) (`exec`) | `heterogeneous-research` | An agent tool for `Workflow`; how good are HEFT schedules on small graphs? | The best schedule by brute force on small graphs | Total time and cost against that schedule |
| Algorithms | [Algorithms](../reference/algorithms.md) | `algorithm-research` | Amplitude estimation and iterative QPE; `order_finding` on the new adders; QROM | Closed form, full enumeration or another SDK | Gates, T count and qubits at equal error |
| Error correction | [QEC](../reference/qec.md), [FT](../reference/ft.md) | `qec-research` | BP+OSD with bivariate bicycle codes; parallel-window decoding; colour codes | Stim and PyMatching | Logical error rate with its interval; shots per second |
| Heterogeneous computing | [GPU](gpu.md), [hardware plugins](hardware-plugins.md) | `heterogeneous-research` | Noisy trajectories and control flow on a GPU; when does a GPU beat a CPU? | The CPU state vector in double precision | Throughput; the size where the GPU wins |

```bash
build/qumo-agent workflow run research "QIR Adaptive Profile and delay/stretch" --area ir
```

GPU questions need a real device; [cloud GPUs](../benchmarks/cloud-gpus.md) says how to run them and what
has been run. The plugin's `local` provider works offline. A real hardware submission is always a
person's step.

## 7. Paper to code

This is the most proven workflow: 32 papers have a runnable example in the
[catalogue](../../examples/CATALOG.md). The next step is to make their evidence uniform.

1. **Claim sheet.** A research agent extracts the equations, the assumptions, one number to reproduce and
   what the paper leaves out. Every entry cites an equation, table or figure.
2. **Prior work.** Look in Framework updates and the catalogue.
3. **Gate 1.** The maintainer approves the claim and its scope: an example, or a library function.
4. **Reference first.** A small independent version in NumPy, Stim or another SDK reproduces the number
   before any Mojo is written.
5. **Mojo version** on the smallest instance, compared with the reference.
6. **Verdict:** reproduced, partly reproduced or not reproduced, with the size and tolerance used.
7. **Publish** the example with its `Reproduces:` and `Source:` lines, and its row in Framework updates.

A paper that cannot be reproduced still gets its row. The Trotter error work is the model: its row says
that the second-order bound is exceeded in tests as printed, and that one equation could not be reproduced.

```bash
build/qumo-agent workflow run paper-to-code "arXiv:2612.20553" --area qec
```

## 8. Agents

| Role in the loop | Agent | State | Note |
|---|---|---|---|
| Scan papers and releases | `research-watch` | main | |
| Research one area | `algorithm-research`, `qec-research`, `compiler-research` | main | |
| Research IR and heterogeneous computing | `ir-research`, `heterogeneous-research` | main | |
| Build a feature | `feature-builder` | main | Can reach web text through the researchers it calls; with an approved work order it should not need them |
| Improve one quality | `component-improver` | main | No web access in its delegation closure |
| Explore improvements step by step | `autoresearch` | main | Overlaps with `component-improver`; decide what each is for |
| Turn a paper into an example | `paper-to-code` | main | |
| Review the code | `code-review` | main | Reads for performance and security; does not check the claim |
| **Test the claim** | `verifier` | proposed | Builds from source, runs the oracle, tries to break the change. Never fixes it |
| **Write the work order** | `triage` | proposed | Reads and reports only |
| Use and run QUMO | `qumo-operator`, `execution`, `sdk-migration`, `orchestrator` | main | |

`verifier` is the next one to build, and it **depends on the sandbox build** in
[section 9](#9-small-components-to-add): without a build command it would test the binary of the main
checkout.

A spec to start from:

```text
name:        verifier
purpose:     Test a change against the oracle of its work order and try to break it. Never fix it.
inputs:      the work order and the branch; not the author's report
tools:       read, check, report
calls:       none
stop point:  a report with the verdict: pass, fail or cannot tell
evidence:    commands, commit, inputs tried, failures, worst error, and what was not run
model:       another vendor than the agent that wrote the change
```

### Rules for a new agent

- **Add one only when its workflow is stable, repeated, and checkable without trusting it.** Use it as a
  skill in a session first.
- **Prefer a knowledge pack to another agent.** `sdk-migration` keeps one per SDK; `code-review` can do the
  same for performance, security and readability.
- **Declare web text.** An agent that reaches both web fetch and code execution by delegation lists those
  subagents in `untrusted_subagents`; the registry refuses to load otherwise.
- **Confine work that came from an issue.** The Python harness runs checks with the account's file and
  network access. The Mojo harness confines a check run in a sandbox, so use it, or a container.
- **Test it before trusting it.** Five to ten fixed tasks with known answers, and a published pass rate.
  `sdk-migration` has ten cases, and nothing in the repository runs the agent on them yet.
- **Keep a script a script.** The benchmark gate, the log format and the check that a pull request has its
  evidence must give the same answer every time.

To add one, write its prompt in `agents/qumo_agents/prompts.py`, its `AgentSpec` in `registry.py` and its
model in `agents/agents.json`, then run `python -m qumo_agents export-prompts`. That command writes
`agents/prompts/`, so do not edit the prompts and specs there by hand. Finish with `make test-agents` and
`make test-agents-mojo`; both suites also assert how many agents there are.

## 9. Small components to add

Each closes a gap from [section 1](#fix). They are in build order, and none exists yet.

1. **Sandbox build.** Each sandbox gets its own `build` folder and one allowed build command.
   [Issue 239](https://github.com/ANFAIA/QUMO/issues/239) proposes the benchmark commands; it needs this
   first.
2. **Benchmark gate.** Compile a fixed circuit set on every pull request and fail on a worse two-qubit
   count. First show that the count is identical between runs for a fixed seed. Report time without failing
   on it, because shared runners are noisy. A deliberate trade-off changes the stored baseline in the same
   pull request, with its reason, so the maintainer sees it in the diff and nobody needs to switch the gate
   off.
3. **Experiment log.** One line per attempt under `docs/research`, kept or rejected, with the numbers and
   the commit.
4. **Module map.** Give the 57 unmatched test files and the missing packages an owner, and add a test that
   fails when a new one has none.
5. **Templates.** A work order issue form, and a pull request template with fields for the oracle, the
   numbers and what was not run.
6. **Rule clean-up.** Make the review skill agree with the lanes: features start from `main`.
7. **Security basics.** A `SECURITY.md` with a private contact, and a dependency update check. The
   repository has neither.

## 10. Issues to discuss

Each row can become a GitHub issue as it stands. None has been filed from here.

### Decisions for the maintainer

| Topic | Question to settle | Suggestion |
|---|---|---|
| Required checks | Should `main` refuse a merge until the checks pass? | Yes for the Linux checks; keep macOS optional while its runners are scarce |
| Benchmark set | Which circuits were never used for tuning? | Name them, keep them apart and report them separately |
| Agent permissions | May agents build QUMO and run the comparison benchmarks? | Yes, as two fixed commands, inside a sandbox only |
| Issue-driven runs | Who may approve, and where does the code run? | Only the maintainer, in a confined harness. See also [issue 237](https://github.com/ANFAIA/QUMO/issues/237) |
| Automatic fix rounds | May a workflow fix what the review found? | At most two rounds, then a person. See also [issue 238](https://github.com/ANFAIA/QUMO/issues/238) |
| `autoresearch` and `component-improver` | Keep both? | One builder per purpose, and say which in each description |
| Future of `sota` | Keep the branch or retire it? | Retire it; it holds nothing that `main` lacks |
| Full test runs | What covers the GPU fallback, slow RL, the examples and macOS? | One full run by hand before each release, with its result recorded |
| Releases | When is a version tagged? | Tag the next minor version and use it as the benchmark reference |
| Model budget | What may one run and one week cost? | Keep 5 USD per Claude Code run, and set one weekly total for every agent |
| Next Mojo version | One pin, or also a job on the next release? | Keep the pin, and add a job that is allowed to fail |

### Work that needs an owner

| Topic | Why | Done when |
|---|---|---|
| Site deployment | The last runs of the `Site` workflow failed; the latest log shows `CLOUDFLARE_API_TOKEN` empty, so the site is deployed by hand | The two secrets are set and one run on `main` passes, or the workflow is removed |
| Version bump tool | The version string lives in at least seven files (sources, `pyproject.toml`, `CITATION.cff`, README, site, changelog) and has been missed | A script changes them all, and a check fails when they disagree |
| CI by changed files | A documentation change pays for every Mojo shard | Documentation alone runs no Mojo test; one job reports the result to require |
| Shards by measured time | Files are dealt round robin, whatever they cost | The slowest shard is within 20 % of the mean |
| Text formats in `qumo.io` | `qumo.ir` holds about 6,500 lines of OpenQASM and QIR code, and other modules import it for the gate table | The gate table lives in `ir`, and `io` has its row in the layering table |
| Pass and decoder registry | One can be used from your own files, but giving it a name that the CLI and MCP accept edits a closed table in the core | A prototype with static dispatch for the built-in ones |
| `vjp` in the Python binding | The PyTorch layer example called it, never ran, and was removed | A binding with a test, and the example restored |
| Planning tool for `Workflow` | Agents cannot reach it | An MCP tool that plans only; submission stays with a person |
| Checks for smoke-only examples | 16 example files have no `example-meta`, so they only need to exit 0 | Each prints `CHECK` lines against a known value |
| A `qumo-web` skill | The web lane is the only one without a procedure | A skill with the build, the deployment and its checks |

## 11. Order of work

1. **Trust the signal.** Sandbox build, benchmark gate, required checks. Done when a deliberately worse
   compiler change fails.
2. **Close the loop once.** Add `verifier` and the experiment log on top of the agent workflows. Done
   when one small feature goes from work order to merge with only the two approvals.
3. **Open the entrances.** `triage`, the templates and `paper-to-code`. Done when one issue and one paper
   complete the loop.
4. **Widen research.** Use `ir-research` and `heterogeneous-research`. Done when each has produced one
   decision that the maintainer accepts.

A good first trial is to move `order_finding` onto the new adders. It is small, the current
implementation is an exact reference on small cases, and the gate counts give a clear before and after.
