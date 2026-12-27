---
title: Agentic workflow
section: guides
status: guide
---

# Agentic workflow: how QUMO is changed with agents

How to add features, improve components, run research and build new agents on QUMO with the
tools the repository already has. Everything here is taken from what is in the tree
(skills, agents, MCP tools, Makefile targets, CI) and from what went wrong when several
sessions worked on it at once. Where something does not exist yet it is listed in
[section 8](#8-open-items-to-discuss), not described as if it did.

## 1. Principles

These are the rules every workflow below applies. They come from [AGENTS.md](../../AGENTS.md),
[CONTRIBUTING.md](../../CONTRIBUTING.md) and the skills.

1. **A person merges.** No agent merges, pushes to `main`, deploys, or submits to hardware without
   being asked. An agent's last step is an open pull request or a report.
2. **Claim first, then code.** State the smallest claim: inputs, expected output, baseline, and a
   non-goal. A narrow prototype is not labelled a complete adoption.
3. **Independent oracle.** A numerical or compiler claim is checked against something that is not
   the previous QUMO output: an analytic result, exhaustive enumeration of a small case,
   state-vector equivalence, Stim and PyMatching, or a documented reference SDK.
4. **Say what was not run.** Every report lists what could not be run and why (GPU, hardware,
   Linux, a toolchain). Never substitute a stale binary for a source build.
5. **Layers and neutrality hold.** `make check-layering` and `make check-neutrality` stay green.
   No vendor becomes a default; provider code lives under `plugins/hardware`.
6. **New work leaves evidence.** A new capability ships with a runnable example that has `CHECK`
   lines, an improvement is recorded in the module doc, and both get a `CHANGELOG.md` entry.
7. **Failures are stable.** Public failures use `QM-Exxx` codes with a hint, added in
   `qumo/ai/diagnostics.mojo`. The generated catalogues in `docs/reference` are not edited by hand.
8. **Read the decisions on record** ([Architecture, section 8](../reference/architecture.md#8-decisions-on-record))
   before proposing to remove a duplication or a layering oddity: several are deliberate.

## 2. What QUMO already has

| Piece | Where | Use it for |
|---|---|---|
| Project skills (8) | `skills/qumo-*/SKILL.md` | The procedure for each kind of work; read the matching one first |
| QUMO agents (10) | `agents/`, [QUMO agents](agents.md), `bin/qumo-agents` | Research, review, execution and orchestration run by the project itself, on OpenRouter, a local model, the native Mojo harness, Claude Code or Codex |
| MCP tools | `qumo mcp`, [Agent reference](../reference/agent-reference.md) | Let an agent build, simulate, compile, estimate and run QEC through the real CLI instead of guessing |
| Validation targets | `make help`, the validation map in [AGENTS.md](../../AGENTS.md) | The narrowest check that covers a change |
| Examples with checks | [examples/README.md](../../examples/README.md), `examples/run_examples.py` | A runnable claim: each example prints `CHECK <label>: PASS\|FAIL` |
| Benchmarks | `bench/`, [Neutral benchmark](../benchmarks/neutral.md), the benchmarking skill | A performance claim with disclosed conditions |
| Weekly job | [QUMO agents, section 12](agents.md#12-the-weekly-job-research-then-implement) | Scan papers and SDK releases, open at most two small pull requests |
| Research log | [Framework updates](../research/framework-updates.md) | What was reviewed, what was done, deferred or skipped, and why |
| Work lanes | [AGENTS.md](../../AGENTS.md), `tools/lane.sh` | One worktree per session, so sessions do not collide |
| Issue templates | `.github/ISSUE_TEMPLATE/` | `feature_request`, `bug_report`, `benchmark_result` |
| CI | `.github/workflows/ci.yml` | CI runs on pull requests only (the nightly jobs were removed: no GPU, slow RL, example or macOS Mojo run happens by itself); `provider-watch` follows provider APIs weekly |

### Two kinds of agent

- **Claude Code sessions** (a person talks to one): used for the development of QUMO itself. They
  work in [lanes](#3-lanes-and-worktrees) and use the skills.
- **QUMO agents** (`bin/qumo-agents run <agent> "task"`): part of the product. They drive QUMO
  through MCP and are specified once in `agents/prompts/specs.json`, with the models in
  `agents/agents.json`. They are the target when a workflow below should be repeatable without a
  person typing the task.

A workflow starts as a Claude Code session with a skill. When it has run well several times and its
steps are stable, it becomes a QUMO agent ([section 7](#7-making-new-agents)).

## 3. Lanes and worktrees

Sessions share one clone, one stash list and one deployment, so the lane rules in
[AGENTS.md](../../AGENTS.md) matter more than any single skill.

| Lane | Session title | Skill | Output |
|---|---|---|---|
| prs | `[PRs]` | `qumo-pr-review` | Merge, version, `CHANGELOG`; the only lane that merges |
| issues | `[Issues]` | `qumo-mojo-development` | One pull request per issue |
| sota | `[SOTA]` | `qumo-sota-scout` | A ranked backlog, no code |
| research | `[Research]` | `qumo-research`, `qumo-optimize` | A prototype with an oracle |
| examples | `[Examples]` | `qumo-examples-docs` | Examples with checks |
| docs | `[Docs]` | `qumo-examples-docs` | Guides and catalogues |
| benchmarks | `[Benchmarks]` | `qumo-benchmarking` | A measured, disclosed result |
| web | `[Web]` | none yet | The site and its deployment |

Mechanics:

```bash
tools/lane.sh <lane> <slug>      # .worktrees/<lane>-<slug>, from a fresh origin/main, with the pinned .venv
```

What went wrong before the rules existed, and the rule that fixes each:

| Incident | Rule |
|---|---|
| A session switched the branch of the main checkout under another | Work only in your lane's worktree |
| The site was deployed from `sota`, so the live site showed that branch | Deploy only from the web lane, from `main`, after `git pull --ff-only` |
| A shared stash was popped by the wrong session | No `git stash` across sessions; park work as a WIP commit |
| Two pull requests changed the version, `CHANGELOG.md` and the same `.mojo` files | The prs lane moves the version and orders the changelog at merge |
| The shared `.venv` was on Mojo 1.3 while the `Makefile` pinned 1.2 | One Mojo version per worktree; try another in a separate venv |
| CI restored a cached `.venv` whose Python link was gone, so `uv venv` refused | `uv venv --clear` in the `setup` targets |
| The old nightly failed for two examples that take about 90 s alone | Slow examples carry an honest `timeout` in `example-meta` |
| A macOS job waited for a runner that did not come | Re-run only the failed jobs once; do not loop |

## 4. Adding a feature

### 4.1 By hand

1. Read the module doc ([Architecture](../reference/architecture.md) for the package, then its
   reference page) and [Extending QUMO](extending.md) when it is a gate, noise channel, pass,
   decoder or target.
2. Start a lane: `tools/lane.sh examples <slug>` or `issues`, `research`.
3. Write the claim and pick the oracle ([section 1](#1-principles)).
4. Implement the smallest slice. Mojo follows [Mojo guide](mojo-guide.md); names follow the
   Naming table in `CONTRIBUTING.md`.
5. Test in this order: the focused `tests/test_<area>.mojo`, then `make test` if a public API,
   pass, simulator or package boundary changed, then `make test-python`, `make test-rl` or
   `make test-agents` for what you touched.
6. Add the example (new capability) or the doc paragraph (improvement). Run
   `examples/run_examples.py` for your example and `--check-index`.
7. Add a `CHANGELOG.md` line and open one pull request for one topic. Say how it was checked and
   what was not run.

### 4.2 From an issue

```mermaid
flowchart LR
  I[Issue: template] --> T[Triage: reproduce, size, area]
  T -->|bug, small| F[Issues lane: fix and test]
  T -->|feature| R[Claim and oracle in the issue]
  T -->|needs a decision| D[Owner decides]
  R --> F
  F --> P[Pull request linked to the issue]
  P --> V[prs lane: review, merge, version]
```

Triage is a written outcome in the issue, not a code change:

- **Reproduce** it on a source build; quote the shortest failing line and the version
  (`build/qumo version`).
- **Size** it: S (one file and a test), M (one module), L (touches a public API or layering).
- **Area**: the package from the layering table, so the right skill and reviewer are obvious.
- **Decide**: S and M with a clear oracle go to the issues lane; L, or anything that touches a
  deliberate decision, waits for the owner.

The fix pull request contains the test that failed before and passes now.

## 5. Improving a component

Same lane rules; the skill and the evidence differ per goal.

| Goal | Skill | Evidence the pull request must carry |
|---|---|---|
| Performance | `qumo-optimize`, `qumo-benchmarking` | A baseline and the new number from the same machine, command and seed; semantics unchanged (a state-vector or tableau equivalence test); no isolated best case |
| Quality | `qumo-mojo-development` | A failing test first; for numerics an independent oracle; boundary, invalid-input and determinism cases |
| Readability | `qumo-mojo-development` | A names-only or move-only pull request with no behaviour change, so it is reviewed by diff and by `make test`; never mixed with a fix |
| Security | `qumo-agent-layer`, the `code-review` agent | A failure scenario for each finding (input to wrong output), a regression test, and guard rules kept identical in both agent harnesses (`agents/spec/guard_rules.json`) |

Rules specific to this repository:

- A compiler change keeps unitary semantics up to tracked global phase and is tested
  independently of the pass it changes.
- A rename is its own pull request ([the naming change](../../CONTRIBUTING.md) is the model): script
  it, grep for leftovers, compile every target, run every example.
- A performance pull request names the conditions (machine, threads, shots, seed) and is compared
  with the base branch, not with memory.
- A security fix does not widen the sandbox or the permission rules to make a test pass.

## 6. Research workflows

Research is manual first: a person (or a Claude Code session) picks one direction, and the
`qumo-sota-scout` and `qumo-research` skills structure it. The QUMO agents repeat the parts that
are stable.

### 6.1 The common path

```mermaid
flowchart LR
  S[Scout: papers and SDK releases] --> B[Ranked backlog with sources]
  B --> O[Owner approves a direction]
  O --> C[Claim, baseline, oracle]
  C --> P[Prototype in a research lane]
  P --> V[Validate against the oracle]
  V --> E[Example or doc + framework-updates row]
  E --> PR[Pull request; prs lane merges]
```

Each stage has an output that can be read without the session that made it: a backlog entry with
its source, a claim paragraph, a test, a number, a row in
[Framework updates](../research/framework-updates.md) with status `done`, `deferred` or `skipped`
and the reason.

### 6.2 By component

For each key component: where to read first, who can help, and what to check against. "Agent" is
the QUMO agent that already covers it ([QUMO agents](agents.md)); "none" means a gap, listed in
[section 8](#8-open-items-to-discuss).

| Component | Read first | Agent | Check against | Evidence home |
|---|---|---|---|---|
| IR (`qumo.ir`) | [Control flow](../reference/control-flow.md), [Architecture](../reference/architecture.md) | `compiler-research`, `sdk-migration` | Round trip of circuit and program JSON and OpenQASM; equivalence with a reference SDK on the same input | Tests under `tests/`, examples in `examples/foundations` |
| Circuit optimisation (`qumo.compiler`) | [Compiler](../reference/compiler.md), [Compiler passes](../reference/passes.md) | `compiler-research`, `autoresearch` | State-vector equivalence up to global phase; the gate and depth counts of the current compiler as the baseline; `qumo_transpile` and `qumo_estimate_resources` | Pass catalogue is generated; `examples/compilation` |
| Orchestration (`qumo.exec`) | [Architecture](../reference/architecture.md) (`exec` row) | `orchestrator`, `execution` | The same result as running the stages by hand; the HEFT schedule against a hand-computed small case | `examples/heterogeneous` |
| Algorithm creation and execution (`qumo.algorithms`) | [Algorithms](../reference/algorithms.md) | `algorithm-research`, `execution` | Analytic value, exhaustive enumeration on a toy instance, or a reference SDK; `qumo_vqe`, `qumo_qaoa_maxcut` | `examples/algorithms`, `examples/optimization`, `examples/qml` |
| Error correction (`qumo.qec`, `qumo.ft`) | [QEC](../reference/qec.md), [Fault tolerance](../reference/ft.md) | `qec-research` | Stim and PyMatching for decoding and distance; exact small-case enumeration; `qumo_qec_dem`, `qumo_qec_memory`, `qumo_ft_verify` | `examples/error_correction`, `examples/ft` |
| Heterogeneous computing (`qumo.gpu`, `plugins/hardware`, `exec`) | [GPU](gpu.md), [Hardware plugins](hardware-plugins.md) | `execution`, `orchestrator` | CPU against GPU on the same circuit and seed; the plugin's `local` provider offline; never a real submission without a person | `examples/heterogeneous`, `examples/simulation` |
| Paper to code | The `qumo-sota-scout` and `qumo-research` skills | `research-watch`, `autoresearch` | The paper's own numbers or a derivation; an independent implementation of the same claim | The example header (`Reproduces:` and `Source:` lines), a framework-updates row |

Rules for any research item:

- Start with a toy instance. Reject unsupported scale with a stable error and a hint, not by
  silently approximating.
- If the proposal contradicts a deliberate decision, write the trade-off and stop.
- Record deferred generalisations separately; do not label a prototype as a full adoption.

### 6.3 Paper to code

The steps the weekly job already uses, written as a checklist for a manual run:

1. **Screen.** One module at a time; rate each paper or release high, medium or low with its
   source. No code.
2. **Read the primary source** for the few that matter. Quote what the algorithm needs, not the
   abstract.
3. **Plan** so that a smaller model could follow it without a design decision: files, the function
   signatures, the oracle, the example's checks.
4. **Implement** in its own worktree and branch (`weekly/<date>-<slug>` for the job,
   `research/<date>-<slug>` by hand).
5. **Independent review** by a model that did not write it, with each finding confirmed by running
   code.
6. **Open the pull request** and record the row in Framework updates.

An example reproduces a paper only if its `CHECK` lines compare against the paper's value or an
exact derivation, and the docstring says which.

## 7. Making new agents

An agent is worth adding when a workflow above is stable, repeated, and has an output that can be
checked without trusting the agent. Turn a skill into an agent like this.

### 7.1 The contract

Each agent in `agents/prompts/specs.json` states:

| Field | Question it answers |
|---|---|
| Purpose | One sentence, as in `agents list` |
| Inputs | The task text, `--module`, files it may read |
| Tools | Which MCP tools and which file or shell tools; nothing it does not need |
| Writes | Where it may write (a report, a sandbox branch); never `main`, never hardware |
| Stop point | What it hands back: a report path or a pull request |
| Evidence | The numbers, commands and failing lines it must quote |
| Model | In `agents/agents.json`, per agent; an independent model for review |

The security rules live once, in `agents/spec/guard_rules.json`, and are tested in both the Python
and the native Mojo harness (a deliberate duplication, see Architecture section 8). A new agent
inherits them; it does not get its own exceptions.

### 7.2 Map from workflow to agent

| Workflow | Existing agent | Gap |
|---|---|---|
| Scan papers and SDKs | `research-watch` | none |
| Improve one module in a sandbox | `autoresearch` | Its output is a sandbox branch; a person opens the pull request |
| Review for performance and security | `code-review` | none; keep it on a model different from the author |
| Use QUMO through MCP | `qumo-operator`, `execution` | none |
| Research algorithms, QEC, compilation | `algorithm-research`, `qec-research`, `compiler-research` | No agent for IR or for heterogeneous computing |
| Migrate between SDKs | `sdk-migration` | none |
| Split a hybrid problem | `orchestrator` | none |
| Triage an issue | none | Proposed: `issue-triage` |
| Review and validate a pull request | skill `qumo-pr-review` only | Proposed: `pr-reviewer` (read-only, reports; never merges) |
| Paper to code, end to end | `research-watch` + `autoresearch` by hand | Proposed: `paper-to-code` with the stage models of the weekly job |
| Examples and docs | skill `qumo-examples-docs` only | Proposed: `example-writer` |
| Web | none (no skill either) | Proposed: a skill first |

### 7.3 Template for a new agent

```text
name:        issue-triage
purpose:     Reproduce an issue on a source build, size it S/M/L, name the package, and write the result
             as an issue comment draft. Does not change code.
inputs:      issue number or text; --module optional
tools:       qumo MCP (read), repo read, shell for build/qumo and a focused test; no write tools
writes:      agents/reports/<date>-triage-<n>.md
stop point:  the report; a person posts it
evidence:    version string, the exact command, the shortest failing line, size and area with one reason each
model:       a mid-size model; no judge needed (nothing is changed)
```

### 7.4 How to add one

1. Write the workflow as a skill and use it in Claude Code until it has run cleanly several times.
2. Add the spec to `agents/prompts/specs.json`, the model to `agents/agents.json`, and a line to
   [QUMO agents](agents.md).
3. Add tests: the spec loads, the tools are the allowed ones, the guard rules apply (`make test-agents`;
   `make test-agents-mojo` if the native harness changes).
4. Run it with `--dry-run`, then on a task whose answer you know, and keep that task as a fixture.
5. Open one pull request. A person decides whether it becomes part of the weekly job.

## 8. Open items to discuss

Each is small enough to become an issue. They are proposals, not commitments.

| # | Proposed issue | Why | Done when |
|---|---|---|---|
| 1 | Pull-request CI runs only the jobs a change needs | Documentation-only changes pay for the full Mojo shards | A path filter and one required `gate` job; docs alone run no Mojo shards |
| 2 | Split the Mojo test shards by measured time | A round robin leaves one shard much slower | `tests/test_times.txt` and `make test-times`; the longest shard is within 20 % of the mean |
| 3 | Build `build/qumo` once per pull request | Every job compiles it | One build job and an artifact; wall time per pull request drops, measured |
| 4 | Fix the site deployment workflow | The last runs of `Site` fail with `CLOUDFLARE_API_TOKEN` empty; the site is deployed by hand | The two repository secrets set by the owner, or the workflow removed; one successful run on `main` |
| 5 | Automate the version bump | The version string is in several files (sources, `pyproject.toml`, `CITATION.cff`, docs, `CHANGELOG.md`) and was missed before | `tools/bump_version.py` and a check that all sites agree, run in `make check-docs` or CI |
| 6 | Move text formats out of `qumo.ir` into `qumo.io` | `ir` carries about 6,500 lines of OpenQASM and QIR code, and three modules import it for the gate table | The gate table and number formatting live in `ir`; `qumo.io` exists in the layering table; imports updated in one pull request |
| 7 | A `qumo-web` skill | The web lane has no procedure, and one deploy came from the wrong branch | A skill with the build, the deploy command and the checks |
| 8 | Expose `vjp` in the Python binding | An example for a hybrid PyTorch layer called `qumo_py.vjp`, which the extension does not export, so it was removed | A binding with a test, and the example restored |
| 9 | Give the smoke-only examples real checks | Some examples only need exit 0 | Each prints `CHECK` lines against an exact value |
| 10 | An `issue-triage` agent and a label set | Triage is manual and unrecorded | The agent of [section 7.3](#73-template-for-a-new-agent), labels for size and area |
| 11 | A fixed task set per agent | Agent changes are checked for safety but not for usefulness | A few tasks with known answers per agent, run with `--dry-run` in CI and for real on demand |
| 12 | A research board from `framework-updates.md` | The log is prose; it is hard to see what is `deferred` | A generated table of status by module |
| 13 | A hardware-free test of every plugin path | Plugin tests need SDKs that move weekly | The `local` provider covers each code path; `provider-watch` covers the rest |
| 14 | Decide the policy for a second Mojo version | One pin means upgrades land in one large pull request | Either one pin with a documented upgrade checklist, or a CI job on the next version that is allowed to fail |
| 15 | Decide what covers what the removed nightly covered | GPU fallback, slow RL, the examples and the Mojo suite on macOS no longer run by themselves | A manual full run before each release, or a scheduled job, written down |

## 9. A session, end to end

A feature from an issue, in the repository's own terms:

1. `[Issues]` session: `tools/lane.sh issues cuccaro-carry`; read the issue, reproduce on
   `make cli`, write size and area in a comment.
2. Same session: write the failing test, implement, run the focused test, then `make test`.
3. Add the example with `CHECK` lines and the `CHANGELOG.md` line; run
   `examples/run_examples.py` on the example and `--check-index`.
4. Open the pull request: what changed, how it was checked, what was not run (GPU, Linux, hardware).
   Stop.
5. `[PRs]` session: read the diff, build from source, run the example and the tests on the base
   branch and on the change, resolve the version and `CHANGELOG.md`, merge.
6. The `[Issues]` session removes its worktree (`git worktree remove`) and is archived.

The same shape holds for research: only step 1 changes (a backlog entry instead of an issue) and the
oracle is chosen first.
