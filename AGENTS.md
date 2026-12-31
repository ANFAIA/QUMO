# QUMO agent guide

QUMO is a hardware-neutral quantum stack written primarily in Mojo. Treat it as a research
prototype: preserve numerical correctness, reproducibility, and the vendor-neutral design before
optimising for feature breadth.

## Start here

1. Read the task-relevant documentation in `docs/`; for Mojo work, read `docs/guides/mojo-guide.md`.
   Before proposing to remove a duplication or a layering oddity, read
   [Decisions on record](docs/reference/architecture.md#8-decisions-on-record): several are deliberate.
2. Inspect the smallest relevant module and its existing test before changing code.
3. Keep the change scoped. Do not alter generated reports, benchmark artefacts, model weights, or
   unrelated local/untracked work.
4. Run the narrowest meaningful check, then expand validation when the change crosses a public API,
   compiler pass, simulator, or package boundary.

`make help` lists supported entry points. The normal local loop is `make cli`, a focused Mojo test
(`.venv/bin/mojo run -I . tests/test_<area>.mojo`), and the relevant Python or example check.

## Project invariants

- Mojo is pinned by the root `Makefile`. Write to the dialect documented in `docs/guides/mojo-guide.md`.
- Preserve package layering from `docs/reference/architecture.md`. In particular, low-level packages must not
  import compiler, QEC, algorithms, execution, or AI layers.
- Public failures use stable `QM-Exxx` codes with actionable hints. Add codes in
  `qumo/ai/diagnostics.mojo`; generated `docs/reference/errors.md` and `docs/reference/passes.md` are not hand-edited.
- Compiler changes must retain unitary semantics (up to tracked global phase) and be independently
  tested. Numerical claims need an independent oracle or reference, not a previous QUMO output.
- Never make a vendor the default. Keep provider-specific integration under `plugins/hardware`.
- Do not commit or expose credentials, generated build products, virtual environments, reports, or
  worktrees.

## Use the project skills

Read the matching skill before undertaking a substantial task:

| Work | Skill |
|---|---|
| Mojo core, compiler, simulator, Python binding | `skills/qumo-mojo-development/SKILL.md` |
| Runnable examples, docs, generated indexes or error/pass catalogues | `skills/qumo-examples-docs/SKILL.md` |
| Performance claims and benchmark changes | `skills/qumo-benchmarking/SKILL.md` |
| Python/Mojo agent harness, prompts, tools, or sandbox policy | `skills/qumo-agent-layer/SKILL.md` |
| SOTA scans, paper/framework triage, and a ranked research backlog | `skills/qumo-sota-scout/SKILL.md` |
| Investigating or implementing an approved research direction | `skills/qumo-research/SKILL.md` |
| Optimising correctness-preserving code, compilation output, or runtime behaviour | `skills/qumo-optimize/SKILL.md` |
| Reviewing, validating or merging a pull request | `skills/qumo-pr-review/SKILL.md` |

To use QUMO rather than change it, read `skills/qumo/SKILL.md`. `make check-skills` validates every
skill; `python3 tools/skills.py sync` rewrites their generated blocks.

## Work lanes

Several sessions work on this repository at once. Each one takes a lane, so that they do not
share a checkout, a stash or a branch.

| Lane | Work | Branch prefix | Skill |
|---|---|---|---|
| prs | Review, validate and merge pull requests. The only lane that merges | none (detached) | `skills/qumo-pr-review/SKILL.md` |
| issues | Triage issues and fix them | `fix/` | `skills/qumo-mojo-development/SKILL.md` |
| sota | Scan papers and SDKs, keep the ranked backlog | `weekly/` | `skills/qumo-sota-scout/SKILL.md` |
| research | Implement an approved direction | `research/` | `skills/qumo-research/SKILL.md`, `skills/qumo-optimize/SKILL.md` |
| examples | Add runnable examples | `examples/` | `skills/qumo-examples-docs/SKILL.md` |
| docs | README, `docs/`, catalogues | `docs/` | `skills/qumo-examples-docs/SKILL.md` |
| benchmarks | Measure and publish numbers | `bench/` | `skills/qumo-benchmarking/SKILL.md` |
| web | `qumostack.com` and its deployment | `web/` | none yet |

Rules:

1. Start with `tools/lane.sh <lane> <slug>`. It creates `.worktrees/<lane>-<slug>` from a freshly
   fetched `origin/main` and links the pinned `.venv`. Do not work in the main checkout: it stays
   on `main` and is used only to deploy the site.
2. Deploy the site only from the web lane, with
   `git switch main && git pull --ff-only && python3 tools/build_site.py && npx -y wrangler@4 deploy`
   run in the main checkout. A deploy from any other branch publishes that branch.
3. Do not use `git stash` across sessions: the stash list is shared by every worktree. Park work
   as a WIP commit on its own branch.
4. Only the prs lane merges. Other lanes open the pull request and stop.
5. The prs lane moves the version (see `CONTRIBUTING.md`) and resolves `CHANGELOG.md` in merge
   order. If `examples/README.md` conflicts, regenerate it with `examples/run_examples.py
   --write-index`; do not edit it by hand.
6. Use the Mojo version the `Makefile` pins. Test another version (for example a nightly) in a separate
   venv, never in the shared `.venv`.
7. A session ends with its pull request: remove its worktree (`git worktree remove`) once the
   branch is merged.

## Validation map

- Core Mojo: focused `tests/test_*.mojo`; use `make test` for broad core changes. After editing an
  `__init__`, `make check-constructors` takes seconds.
- Python binding/package: `make test-python`; use `make test-py` when examples or hardware plugins
  are affected.
- RL / AI-transpiler: `make test-rl`; preserve the standalone `rl/` boundary with
  `make check-independence` when it is touched.
- Agents: `make test-agents`; native harness changes additionally need `make test-agents-mojo`.
- GPU: `make gpu-check` for kernel/build changes; GPU execution tests require a device.

When validation is blocked by an unavailable toolchain, dependency, hardware device, or credential,
state exactly what could not be run and why. Do not substitute stale binaries for a source build.
