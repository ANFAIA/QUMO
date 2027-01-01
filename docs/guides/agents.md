---
title: QUMO agents
section: guides
status: guide
aliases: [docs/AGENTS.md]
---

# QUMO agents: how to use them

QUMO ships fifteen AI agents (plus `mojo-toolsmith` in the native Mojo harness), running
either natively in Mojo (`build/qumo-agent`, zero Python at run time) or through the Python
[deepagents](https://www.langchain.com/deep-agents) harness (`bin/qumo-agents`). They cover
the full engineering and research lifecycle: adding features (manually or from issues),
improving components (performance, quality, readability, security), manual component research
(IR, circuit optimization, orchestration, algorithms, QEC, heterogeneous computing, paper to
code), SDK migration, MCP execution, and multi-stage workflows.

No agent merges, pushes to `main` or submits to quantum hardware. A person starts each run, with
one exception the owner set up: a weekly job (section 12) that researches the nine modules and
opens pull requests for at most two small changes. A person reviews and merges them. For the
two-gate engineering loop, worktree lanes (`tools/lane.sh`), work orders, and oracle discipline,
see [Agentic workflow](agentic-workflow.md).

## 1. Quick start

```bash
make cli                         # build/qumo: the MCP server the agents call
make setup-agents                # agents/.venv with deepagents and the MCP adapters
export OPENROUTER_API_KEY=...    # default back end
bin/qumo-agents doctor           # what is ready, what is missing
bin/qumo-agents run qumo-operator "Build a 3-qubit GHZ, simulate 1000 shots with seed 7, check the counts"
```

`bin/qumo-agents` works from any directory. On its first run it creates
`agents/.venv` by itself if `make setup-agents` was not run.

The path `bin/qumo-agents` is relative to the repository root: from `agents/`, run
`../bin/qumo-agents`. With `agents/.venv` activated, the installed command
`qumo-agents` works from anywhere (`qumo-agents doctor`).

## 2. Commands

| Command | Does |
|---|---|
| `bin/qumo-agents list` | Agents, their model, what they delegate to, modules, back ends, alphaXiv status |
| `bin/qumo-agents run AGENT "TASK"` | Run one agent on a task |
| `build/qumo-agent workflow list \| show \| run` | Run a multi-stage workflow natively in Mojo (also available via `bin/qumo-agents workflow ...`) |
| `bin/qumo-agents doctor` | Check build/qumo, API keys (by name, never their values) and the Claude Code / Codex CLIs. Exit code 1 when nothing can run |
| `bin/qumo-agents reports` | List saved reports, newest first; `--show watch-ir` prints one |

Options of `run`:

| Option | Meaning |
|---|---|
| `--module NAME` | Focus on one QUMO module: `ir`, `sim`, `gpu`, `compiler`, `algorithms`, `qec`, `ft`, `exec`, `ai` |
| `--backend NAME` | The harness: `openrouter` (default), `local`, `mojo`, `claude-code` or `codex` |
| `--model ID` | Model for this run: an OpenRouter id (`anthropic/claude-sonnet-5.5`), a local model name (`qwen3-coder`) or the CLI's own model name (`opus`) |
| `--dry-run` | Show the model, tools and subagents (or the CLI command line) and call nothing |
| `TASK` = `-` | Read the task from stdin: `cat task.md \| bin/qumo-agents run orchestrator -` |

## 3. The agents

| Agent | Use it to | Delegates to |
|---|---|---|
| `research-watch` | Find new papers and SDK releases for one module and rank what QUMO should adopt | |
| `code-review` | Get a performance and security review of a module from a second, independent model | |
| `autoresearch` | Improve a module step by step in a sandbox branch, with measurements | research-watch, code-review, algorithm-research, qec-research, compiler-research, ir-research, heterogeneous-research |
| `qumo-operator` | Use QUMO in plain language: algorithms, simulation, compilation, QEC, error codes | |
| `algorithm-research` | Explore new quantum algorithms and prototype toy instances on QUMO | |
| `qec-research` | Explore new error-correcting codes and decoders against QUMO's QEC baseline | |
| `compiler-research` | Explore new optimisation and compilation methods against QUMO's compiler | |
| `ir-research` | Research quantum IRs (OpenQASM 2/3, QIR, control flow, analog IR) against `qumo/ir` | |
| `heterogeneous-research` | Research CPU/GPU/QPU orchestration, scheduling, and GPU kernels against `qumo/exec` and `qumo/gpu` | |
| `execution` | Run circuits the best way available: simulator, GPU, noisy emulation of a target | |
| `sdk-migration` | Migrate quantum programs between SDKs (Qiskit, Cirq, PennyLane, Braket, QUMO) using modular packs in `agents/prompts/sdk_packs/`, with limitation reports and equivalence checks | |
| `feature-builder` | Implement a new feature from a manual spec or issue text in a sandbox branch with tests and review | code-review, the five research agents |
| `component-improver` | Improve a component for performance, quality, readability, or security in a sandbox branch | code-review |
| `paper-to-code` | Reproduce a research paper as a runnable, CheckLog-verified example in a sandbox branch | research-watch, the five research agents, code-review |
| `orchestrator` | Split a problem into classical, AI and quantum stages and run them | all of the above |

### Agentic workflows (native Mojo & Python)

Multi-stage workflows compose the agents above into repeatable pipelines, automatically
wrapping any handoff from a web-reaching research stage into a code-executing stage with
`UNTRUSTED-DATA`:

| Workflow | Stages | Use it for |
|---|---|---|
| `feature` | `feature-builder` -> `code-review` | Add a new feature from a manual spec or GitHub issue text (`-` reads stdin) |
| `improve` | `code-review` -> `component-improver` -> `code-review` | Improve a module with `--focus performance \| quality \| readability \| security` |
| `research` | `research-watch` -> specialist researcher | Manual research with `--area ir \| compiler \| orchestration \| algorithms \| qec \| heterogeneous` |
| `paper-to-code` | specialist researcher -> `paper-to-code` -> `code-review` | Turn an arXiv paper into a runnable, machine-checked example under `examples/` |
| `migrate` | `sdk-migration` -> `execution` | Migrate a circuit/program from another SDK and verify QUMO outputs via MCP |
| `full-cycle` | specialist researcher -> `feature-builder` -> `code-review` | End-to-end research, sandbox implementation, and independent review |

```bash
# Native Mojo workflow runner (no Python at run time)
build/qumo-agent workflow list
build/qumo-agent workflow run feature "Add controlled_swap helper in qumo/ir/mc.mojo" --module ir --dry-run
build/qumo-agent workflow run improve "Harden OpenQASM lexer bounds" --module ir --focus security --dry-run
build/qumo-agent workflow run research "HEFT multi-GPU scheduling" --area orchestration --dry-run
build/qumo-agent workflow run paper-to-code "arXiv:2612.20553" --area qec --dry-run

# Same workflows through the Python harness (supports --backend openrouter|local|mojo|claude-code|codex)
bin/qumo-agents workflow list
bin/qumo-agents workflow run improve "Reduce SABRE allocations" --module compiler --focus performance --dry-run
```

### Example tasks

```bash
# What changed for the compiler in the last 90 days, in papers and in Qiskit / TKET / BQSKit?
bin/qumo-agents run research-watch "Last 90 days, focus on routing and synthesis" --module compiler

# Independent review of the OpenQASM parser
bin/qumo-agents run code-review "Review qumo/ir/qasm.mojo for untrusted-input risks and hot loops" --module ir

# Try to improve the router; changes land on a branch agents/<topic>-<time>
bin/qumo-agents run autoresearch "Reduce SWAP count on heavy-hex without slowing compile time" --module compiler

# Use QUMO, explain and fix an error code
bin/qumo-agents run qumo-operator "Why does this fail? OPENQASM 2.0; include \"qelib1.inc\"; qreg q[2]; cx q[0],q[2];"

# Research
bin/qumo-agents run algorithm-research "Recent quantum linear-system algorithms worth a toy reproduction"
bin/qumo-agents run qec-research "Compare bivariate bicycle codes with QUMO's surface code at d=6"
bin/qumo-agents run compiler-research "ZX-based T-count reduction methods since 2025"

# Run circuits
(echo "Run this circuit on a 5x5 grid with sc_cz basis and device noise:"; cat circuit.qasm) \
  | bin/qumo-agents run execution -

# Migrate a program between quantum SDKs
bin/qumo-agents run sdk-migration "Migrate path/to/vqe_qiskit.py from Qiskit to QUMO Python"

# Hybrid workflow
bin/qumo-agents run orchestrator "MaxCut on a 12-node 3-regular graph: classical warm start, QAOA on QUMO, compare with brute force"
```

## 4. Outputs

* **Answer**: printed on stdout when the run ends.
* **Reports**: research, review, autoresearch and orchestration runs save
  `agents/reports/<date>-<name>.md`. Reports are ignored by git; copy the ones you want to keep.
* **Sandbox branches** (`autoresearch`, `feature-builder`, `component-improver`, `paper-to-code`): each run opens a worktree in
  `.worktrees/agent-<topic>-<time>` on branch `agents/<topic>-<time>`. Review it like any
  contribution:

```bash
git -C .worktrees/agent-<topic>-<time> diff
make -C .worktrees/agent-<topic>-<time> test
git worktree remove .worktrees/agent-<topic>-<time>   # when you are done with it
```

## 5. Back ends and models

| Back end | How it runs | Needs |
|---|---|---|
| `openrouter` (default) | A deepagents graph; delegation nests (orchestrator, then autoresearch, then research-watch) | `OPENROUTER_API_KEY` |
| `local` | The same deepagents graph on your own OpenAI-compatible server: Ollama, LM Studio, llama.cpp or vLLM | A running server and a model name. A key is sent only if you set `QUMO_AGENTS_LOCAL_API_KEY`. Not run end to end yet |
| `mojo` | QUMO's own harness, `build/qumo-agent` ([agents/mojo](../../agents/mojo/README.md)): no Python at run time. Its LLM is the OpenAI-compatible endpoint of `agents.json`, OpenRouter by default, with the same model ids as the `openrouter` back end | `make agents-mojo`, `make cli`, `OPENROUTER_API_KEY` |
| `claude-code` | `claude -p` with the agent's prompt appended, QUMO's MCP server (and alphaXiv's) attached, and an allow-list of tools; `git commit`, `git push` and `gh` are blocked; a budget cap from `agents.json` | Claude Code installed and signed in |
| `codex` | `codex exec`, read-only sandbox, workspace-write only for `autoresearch` inside its worktree | Codex CLI. Not tested yet: it was not installed when this layer was written |

### Choosing the harness and the model

Both are chosen in three places. The first one that is set wins.

| | Harness (back end) | Model |
|---|---|---|
| One run | `--backend NAME` | `--model ID` |
| Your shell | `QUMO_AGENTS_BACKEND` | `QUMO_AGENTS_MODEL` (API back ends only: `openrouter`, `local`) |
| One agent, in `agents/agents.json` | `"backends": {"code-review": "claude-code"}` | `"models"` inside the back end's section, for example `"claude_code": {"models": {"code-review": "opus"}}` |
| Everything else | `"default_backend"` | The back end's `"model"`; for `openrouter`, the top-level `"models"` and `"default_model"` |

```bash
bin/qumo-agents list                         # the harness and model each agent would run on
bin/qumo-agents list --backend claude-code   # the same table for another harness
bin/qumo-agents run code-review "Review the parser" --module ir --backend claude-code --model opus
bin/qumo-agents run execution "Sample a 5-qubit GHZ" --backend local --model qwen3-coder
QUMO_AGENTS_LOCAL_URL=http://localhost:1234/v1 bin/qumo-agents run execution "..." --backend local --model my-model
```

The native harness is chosen like any other: `--backend mojo`, or one agent on it with
`"backends": {"code-review": "mojo"}` in `agents.json`. Its model comes from the `mojo` section
(`"models"`, `"model"`), then the `openrouter` ones, so by default both harnesses run an agent
on the same OpenRouter id. To point the native harness at another OpenAI-compatible server,
change `openrouter.base_url` in `agents.json`; it has no separate `local` mode yet. The native harness sends the model key and an MCP bearer token over plain `http://` only to this
machine (`localhost`, a name ending in `.localhost`, a literal `127.x.y.z` address or `[::1]`); any
other `http://` URL is refused with `QA-E140`, so a model server on another machine needs `https`.
The Python `openrouter`, `local`, and `alphaXiv` paths enforce the same plain-HTTP key check.

### Your machine, your choices: `agents/agents.local.json`

`agents/agents.json` is shared and keeps defaults that work for anyone: OpenRouter, one model id
per agent. To use another harness or other models on your own machine, do not edit it. Copy
`agents/agents.local.example.json` to `agents/agents.local.json` and keep only the keys you want
to change. Git ignores that file, it is laid over the shared one key by key, and `--backend`,
`--model` and the environment variables still win over it. `bin/qumo-agents list` prints the
file when one is in use. `QUMO_AGENTS_LOCAL_CONFIG` names another file; set it to an empty
string to use none.

The example runs everything on Claude Code with the signed-in subscription:

```json
{
  "default_backend": "claude-code",
  "claude_code": {
    "auth": "subscription",
    "model": "claude-sonnet-5-5",
    "models": {"autoresearch": "claude-fable-5-2"}
  }
}
```

`"auth": "subscription"` matters if your shell exports `ANTHROPIC_API_KEY`: Claude Code bills
that key when it is set, and the signed-in subscription when it is not. With this setting the
key is removed from the environment of the `claude` child process only. The default,
`"inherit"`, changes nothing. The native Mojo harness does not read the local file.

A CLI back end with no model set uses the CLI's own default model. The `local` back end
has no default: name a model, or the run stops with an error. Subagents with no local
model of their own run on the model of the run that delegates to them. `QUMO_AGENTS_MODEL` never
reaches a CLI back end, because an OpenRouter id is not a name those CLIs know.
`code-review` uses a different vendor from the agents that write code, so the review is
independent; keep that when you change models. A small local model may not manage the
tool calls these agents need, so check a local run's report before trusting it.

## 6. Keys and environment

| Variable | Needed for |
|---|---|
| `OPENROUTER_API_KEY` | The `openrouter` back end |
| `ALPHAXIV_API_KEY` | Paper research through [alphaXiv](https://www.alphaxiv.org)'s MCP server (alphaxiv.org, Settings > API Keys). Without it, agents use the arXiv API |
| `GITHUB_TOKEN` | Optional: higher rate limit for release notes |
| `QUMO_BIN` | Optional: another QUMO binary for the MCP server (default `build/qumo`) |
| `QUMO_AGENTS_CONFIG` | Optional: another `agents.json` |

Keys are read from the environment only. They are never written to files, logs, reports
or command lines; the Claude Code MCP config refers to `${ALPHAXIV_API_KEY}` instead of
the value.

## 7. What the agents may and may not do

The rules below are written once, in [`agents/spec/guard_rules.json`](../../agents/spec/guard_rules.json):
the lists (skip directories, secret-looking names, allowed commands and options, API hosts,
environment-name patterns) and a table of test vectors (an input, and whether it is allowed
or refused and why). The Python harness and the native Mojo harness both load the lists from
that file and both run every vector through their own functions (`make test-agents`,
`make test-agents-mojo`), so the two cannot drift apart.
[`agents/spec/README.md`](../../agents/spec/README.md) describes the file and lists the
differences that remain between the harnesses, with the reason for each.

* Read the repository, except `.venv`, `build`, `.git`, `.worktrees` and the other skip directories (in any letter case: `.GIT/config` is refused) and secret-looking files (file or directory names; `read_file`, `list_files` and `search_code` share one rule, and symlinks leaving the repository are skipped; both harnesses apply the same rule to every path component).
* Run only allow-listed commands, without a shell: one Mojo test or example, one example
  through `examples/run_examples.py`, the hardware plugin tests, `build/qumo`, `git diff`
  and `git status`. Arguments are path-like only (ASCII letters, digits and `_./:=,@+-`), never absolute, and `git` takes only
  `--stat --name-only --name-status --cached --staged --`. `build/qumo` takes the `run`,
  `statevector`, `expect`, `transpile`, `emulate`, `validate`, `info`, `draw`, `convert`, `vqe`
  and `describe` subcommands (not `tool` or `mcp`) and the options listed in
  `agents/spec/guard_rules.json`; every file argument follows the `read_file` rules (so
  `validate .env` is refused), and `-o` / `--output` is refused unless a sandbox is open and the
  path is inside it. This holds in the Python tool and in the native Mojo harness.
* On the `claude-code` back end a read-only agent may run `build/qumo` only with the
  subcommands that cannot write a file (`run`, `statevector`, `expect`, `emulate`, `validate`,
  `info`, `draw`, `vqe`, `describe`). `convert` and `transpile` are not allowed there, because
  a Claude Code rule can only match a command prefix and cannot refuse `-o`; the `qumo` MCP
  tools do both without writing a file. Claude Code's own `Read` tool is not limited by these
  rules.
* Checks run on the `openrouter`, `local` and `mojo` back ends get an environment without
  variables named like `TOKEN`, `SECRET`, `KEY`, `PASSWORD`, `CREDENTIAL`, `AUTH`, `COOKIE` or
  `SESSION`. The `claude-code` and `codex` CLIs run with your whole environment by default,
  and so does every command an agent runs through them. `"claude_code": {"env": "scrub"}` and
  `"codex": {"env": "scrub"}` (in `agents.local.json`) remove variables of other services
  named like `TOKEN`, `SECRET`, `KEY`, `PASSWORD`, `CREDENTIAL` or `COOKIE`
  (`OPENROUTER_API_KEY`, `GITHUB_TOKEN`, cloud and quantum-vendor tokens) and keep the CLI's own
  `ANTHROPIC_` / `CLAUDE_` (or `OPENAI_` / `CODEX_`) variables and `ALPHAXIV_API_KEY`, which the MCP config names. The subscription login is not an
  environment variable (it is in the CLI's home directory config or the keychain), but this
  has not been tried against the real login, so `scrub` is opt-in. With a Bedrock or Vertex
  setup keep `"inherit"`: the CLI needs its `AWS_` or `GOOGLE_` variables. The trade-off: a
  run that does not need your other credentials no longer holds them, and a run that does
  (for example a hardware plugin test with a vendor token) fails until you go back to `"inherit"`.
* Fetch only `https` URLs on port 443, without credentials, whose host resolves to public
  addresses only: loopback, private, link-local (cloud metadata), IPv4-compatible and
  multicast addresses are refused, and an address that embeds an IPv4 address (IPv4-mapped,
  NAT64 `64:ff9b::/96`) is judged as that address. The API tools reach `export.arxiv.org`,
  `pypi.org` and `api.github.com` only. Every redirect target passes the same checks, at
  most three times.
* Send a model or alphaXiv key over plain `http` only to this machine (`localhost`,
  `*.localhost`, `127.0.0.0/8`, `::1`). `"local": {"base_url": "http://192.168.1.20:11434/v1"}`
  works without `QUMO_AGENTS_LOCAL_API_KEY`; with the key set it is refused, use `https`.
* Write only `agents/reports/`, and (autoresearch) files inside its own sandbox worktree.
* Use only alphaXiv's read tools. Its library, folder and follow tools are never loaded.
* Treat fetched papers, release notes and pages as data. The prompts tell every agent to
  ignore instructions found in them and to report them.
* Web text and code execution, enforced in `agents/qumo_agents/registry.py` at import and in
  the Mojo harness when its registry loads (`check_web_exec` in `tools/config.mojo`):
  no agent has both `research` (web fetch) and `check` (`run_check`) tools; and every agent
  that reaches both through delegation (today `autoresearch` and `orchestrator`) must list,
  in `untrusted_subagents`, each subagent that reaches web fetch, and nothing else. In the
  openrouter, local and mojo back ends the answer of a listed subagent is replaced by a copy cut to
  6000 characters inside an `UNTRUSTED-DATA` block with a random closing token. Reports copied
  into a sandbox by `open_sandbox`, and reports read from `agents/reports/` with `read_file`,
  are wrapped the same way (cut at 60000 characters). What this does not do: the field format
  (source URL, claim, proposed change) is asked for in the prompts, not checked; a model can
  still obey wrapped text; `search_code` over `agents/reports/` returns raw lines; the task
  text an agent writes for a subagent is not wrapped; the Claude Code and Codex back ends
  do not apply the wrapper, and the Mojo harness wraps subagent answers but not reports.
* What `run_check` does not confine in the Python harness (the Mojo harness confines a check
  run inside a sandbox with the operating system's sandbox, by design): the command list is fixed and runs without a shell and
  without credential-looking environment variables, but a test or example it runs is ordinary
  Python or Mojo code in your user account. It can read any file you can read, write outside
  the sandbox and open network connections. A sandbox worktree limits what the file tools
  write, not what a program run there does.
* Never commit, push, open pull requests or submit jobs to real hardware. The execution
  agent describes the hardware plugin command for a person to run.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `build/qumo not found` | `make cli` |
| `set OPENROUTER_API_KEY ...` | Export the key, or use `--backend claude-code` |
| `'codex' is not on PATH` | Install the Codex CLI, or choose another back end |
| A research report says the paper search timed out | Network or arXiv rate limit; rerun later, or set `ALPHAXIV_API_KEY` |
| The run stops with a recursion limit | The task is too broad; split it, or name a module with `--module` |

## 9. Extending

* **A module**: add a `Module` to `agents/qumo_agents/modules.py` (paths, docs, tests,
  SDKs, paper queries, MCP tools). `make test-agents` checks that its paths exist.
* **An agent**: write its prompt in `prompts.py`, add an `AgentSpec` to `registry.py`
  (tool groups, MCP tools, subagents) and a model in `agents.json`.
* **An MCP tool guide**: add an entry to `TOOL_GUIDE` in `tools/qumo_mcp.py` when the
  QUMO MCP server gains a tool.

## 10. Tests

```bash
make test-agents
```

The tests run offline. They run every vector of `agents/spec/guard_rules.json` through the
Python tools (`tests/test_guard_spec.py`), and check the module table, the safety limits of the tools, the
Claude Code and Codex command lines (keys never appear), the arXiv parser, network
failures, and that every agent compiles. A scripted model also drives the operator through
QUMO's real MCP server.

## 11. Mojo agents (native harness)

All eleven agents (the ten above and `mojo-toolsmith`) also exist as one native Mojo
executable, `build/qumo-agent`, with no Python, `curl` or shell at run time. It ports the
minimum of deepagents (virtual file system, large-result eviction, subagents, summarization,
tool-call patching) to Mojo and calls the same QUMO MCP server. Models, prompts and tool
guides come from `agents/agents.json` and `agents/prompts/`, so the two implementations
share one source of truth.

```bash
make cli && make agents-mojo
build/qumo-agent doctor
build/qumo-agent run qumo-operator "Build a 3-qubit GHZ, simulate 1000 shots with seed 7, check the counts"
build/qumo-agent serve qumo-operator     # an MCP server with one tool, run {task}
build/qumo-agent call  qumo-operator "..."   # start `serve` as a child and call it like a library
make test-agents-mojo                    # offline tests
```

* **Same commands and options** as `bin/qumo-agents` where they apply: `list`, `run`
  (`--module`, `--model`, `--dry-run`, `-` for stdin), `doctor`, `reports`; plus `serve`,
  `call`, `tools` and `--replay FILE` (an offline recorded model).
* **Parallel subagents.** `--parallel N` (default 4) runs the `task` calls of one turn in
  child processes at once.
* **The toolsmith.** `build/qumo-agent run mojo-toolsmith "Build gen_x: ..."` writes,
  compiles and tests a new native tool in a sandbox branch and publishes it as not reviewed.
  Nobody can call it until you run `build/qumo-agent tools review gen_x`, which shows the
  code, rebuilds the binary from exactly that source and re-runs the tests. Tools run
  confined (no network, empty environment, temporary directory only). See
  [agents/mojo/tools/README.md](../../agents/mojo/tools/README.md).
* **Not ported:** the Claude Code and Codex back ends (OpenAI-compatible HTTP endpoints
  only), proxies, and the macOS Keychain trust store (set `SSL_CERT_FILE` for a corporate CA).
  Linux is untested. Error codes: `QA-E1xx` in [Error and warning codes](../reference/errors.md#qa-e1xx--agent-harness-agentsmojo).

Design, limits and the review gate: [agents/mojo/README.md](../../agents/mojo/README.md) and
[agents/mojo/DESIGN.md](../../agents/mojo/DESIGN.md).

## 12. The weekly job: research, then implement

One scheduled job keeps QUMO current. Every Monday morning it:

1. updates the local checkout and runs `research-watch` for the nine modules: new quantum
   algorithms, papers of the last week, and new releases of the SDKs each module tracks;
2. picks at most two proposals that are small (size S), new, vendor-neutral, and checkable on the
   machine against an independent reference, and that need no design decision from a person;
3. implements each in its own worktree and branch (`weekly/<date>-<slug>`), with the rule of
   [CONTRIBUTING](../../CONTRIBUTING.md): a new capability ships with a runnable example, an
   improvement is recorded in the docs, both get a changelog entry and a row in
   [Framework updates](../research/framework-updates.md); runs the affected tests and `make test`; has the diff
   reviewed by an independent agent and fixes what is confirmed;
4. opens a pull request for each change that passed, and writes
   `agents/reports/<date>-weekly-watch.md` with what it found, what it built and what it left.

Each stage runs on the model the owner assigned to it, all through Claude Code on the
subscription of that machine:

| Stage | Model | Output |
|---|---|---|
| Screening of papers and SDK releases | Sonnet | a report per module, each item rated high, medium or low |
| Deep review of the relevant ones (at most five) | Fable | the implementation points, from the primary source |
| Plan | Opus | a plan a smaller model can follow without design decisions |
| Implementation | Haiku | the change, in its own worktree and branch |
| Final review | Sonnet, or Opus for a complex change | findings, each confirmed by running code |

The coordinating session reruns every test itself, whatever a stage reports. A change that still
fails after two fix rounds gets no pull request. "Complex" means more than about 300 changed
lines, the parser, the compiler, a simulator kernel, network or agent code, a changed public
behaviour, or a change that needed a fix round.

What it never does: merge, push to `main`, force-push, submit to hardware, or turn off signing,
tests or CI. A person reviews and merges every pull request. Zero pull requests is a normal week.

* It is a scheduled task of the Claude desktop app on the owner's machine
  (`qumo-agents-weekly-watch`), not a CI job: it needs the local checkout, the Mojo toolchain,
  `bin/qumo-agents` and the back end's credentials. It runs when the app is open; a missed run
  starts at the next launch.
* Commits are signed with the owner's key, so the key must be loaded in the SSH agent
  (`ssh-add --apple-use-keychain`). If a commit cannot be signed the job stops and says so; it
  does not commit unsigned.
* Cost: each `research-watch` run is capped by `claude_code.max_budget_usd` in `agents/agents.json`
  (5 USD), so at most 45 USD a week for the research, plus the session that implements.
* Rankings are not stable between runs: two passes on the same day agreed on the top proposal
  for three of nine modules. The job reads a report as a list of candidates and goes back to the
  primary source before building anything; the reports work from abstracts.
* To run only the research for one module by hand:
  `bin/qumo-agents run research-watch "What changed in the last 7 days?" --module compiler`.
