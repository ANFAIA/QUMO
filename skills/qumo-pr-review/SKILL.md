---
name: qumo-pr-review
description: Review, validate and merge a QUMO pull request - read the diff, build from source, test it against an independent oracle or the base branch, report what was and was not run, and keep main's version and changelog consistent when it lands. Use when asked to review, check, validate or merge a pull request, or to find out why its CI is red.
---

# QUMO pull request review

Use this skill when asked to review, check, validate or merge a pull request, or to find out why
its CI is red. A review here ends in evidence: what was read, what was run on which commit, what
it showed, and what was not run. An opinion on the diff alone is not a review.

## Before reading the code

- Record the head commit you review. Look again before you comment or merge: authors push while
  you work, and a comment written against an older commit must say so or be corrected.
- Check the base branch. Feature work targets `sota`; `main` takes releases and hot fixes. Say so
  when a feature targets `main`, and let the maintainer decide.
- Read the description as a list of claims to verify, not as facts. Note every number in it.
- Look at the checks before blaming the change. A job that was cancelled or "not acquired by
  Runner" is infrastructure: rerun it. A red lint or test step may come from `main`: reproduce it
  on `main` with the same command before asking the author for anything.

## Read

Read the whole diff of every source file, not excerpts. For each change ask what input makes it
wrong, and check the neighbours it relies on (the helper it calls, the caller that must
invalidate a cache or an index, the sentinel a binding converts). Work arithmetic by hand where
the change is arithmetic (signs of a pair update, a rounding rule, an index bound).

Check the documentation the change makes false: module docstrings, `qumo/*/__init__.mojo`,
`docs/reference/architecture.md`, the page of the area, error text in `qumo/ai/diagnostics.mojo`, and
measured figures quoted in docs. A changed algorithm with unchanged docs is a finding.

## Validate

Build from the pull request's source in its own worktree (`make cli`, `make py`); never test a
binary built from another commit. In a new worktree, link `.venv` and `bench/.venv` from the main
checkout without committing the links.

Run the tests the change touches, then test it yourself. Pick the method by the kind of change:

| Change | Independent check |
|---|---|
| Performance work that claims the same output | Differential run: build the merge base and the branch, run many random inputs through both, and compare every output field except timings. Run the branch twice to check determinism. |
| A numerical kernel | An outside reference: LAPACK through numpy, mpmath, a closed form, the state vector. Include hard inputs (rank-deficient, graded, subnormal and huge scales, zeros on a diagonal), not only random ones. |
| A parser, an importer or error handling | Fuzz with mutated valid inputs, one process per case so that a crash is seen as an exit code. Include raw bytes that are not UTF-8 through the CLI (`qumo tool <name> -`); a Python `str` cannot carry them. |
| An export format | The format's own tools (pyqir, llvm-as, the reference OpenQASM parser, Stim) on random circuits, and the other entry points (CLI, MCP, Python) for the same text. |
| Text that must not be forged or injected | Probe every field with a fake value in arguments, keys, names and comments, and search the code for sites the rule does not cover. |
| Documentation only | Check each statement against the tree and run the generated-index check. |

A test that the pull request adds must fail without the fix; check that when the fix is small.
When your own detector flags something, look at the case before reporting it: several findings in
past reviews were the detector misreading a legitimate output.

Machine load changes timings. Do not confirm a speedup table you did not measure under the
conditions of `skills/qumo-benchmarking/SKILL.md`; say "confirmed in order of magnitude" or "not
measured".

## Report

State the verdict first, then what supports it. Give counts (inputs tried, failures, worst error)
and the platform. Separate findings that block, findings that should change, and notes. Always
end with what was not run and why (the full `make test`, Linux, a GPU, real hardware, sizes the
random set did not reach). Do not repeat the author's figures as your own.

Post to GitHub only when asked. A review comment says which commit it covers, quotes input and
commands exactly, and does not say which tool or model did the work.

## Merge

Merge only when asked, and only the commit you validated.

- If the branch conflicts with `main`, merge `main` into it, resolve, rerun the touched tests and
  push; do not resolve conflicts in the web editor. Most conflicts are in `CHANGELOG.md`, where
  both sides added an entry at the top of a section: keep both.
- Run git commands from the worktree you mean. In a shell loop, a failed `cd` followed by `;`
  runs the next command in the wrong checkout; chain with `&&`.
- A branch may be checked out in another worktree; work on a local review branch and push it to
  the pull request's branch name.
- Two pull requests that touch the same files are merged one at a time, with the second one
  updated and retested on the new `main`.
- Every change that lands on `main` changes the version string, in `X.Y.Z` form: the patch
  number for fixes, documentation and performance work with unchanged output, the minor number
  for a new capability. The string is in `qumo/ai/describe.mojo`, `python/qumo_py.mojo`,
  `pyproject.toml`, `CITATION.cff`, `README.md`, `CONTRIBUTING.md`, `docs/reference/agent-reference.md`,
  `docs/reference/ai-native.md`, `docs/website/index.html` and the header of `CHANGELOG.md`; search for the old
  number to find any other place.
- After merging, say which branches are now behind (`sota` after a merge into `main`) and which
  open pull requests the merge puts in conflict.
