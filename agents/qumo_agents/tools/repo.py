"""Repository tools with hard limits.

* Reading is confined to the repository (no .venv, build, .git or secrets files).
* Writing goes to agents/reports/, or into a sandbox git worktree that the agent opens
  with open_sandbox on a fresh branch. The main checkout is never written.
* Commands come from an allow-list and run without a shell. Nothing commits or pushes:
  a human reviews the sandbox branch.
"""

from __future__ import annotations

import datetime as _dt
import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
from pathlib import Path

from langchain_core.tools import tool

from qumo_agents import guard_spec, untrusted
from qumo_agents.config import REPO_ROOT, REPORTS_DIR

# The lists of this module come from agents/spec/guard_rules.json (guard_spec), the one
# specification the Mojo harness reads too.
SKIP_DIRS = set(guard_spec.REPO["skip_dirs"])
SECRET_NAMES = re.compile(guard_spec.secret_names_pattern(), re.I)
# Skip directories are compared case-folded: on a case-insensitive file system (macOS)
# `.GIT/config` is `.git/config`, and so are `model\u017f` and `.wor\u212atrees`.
_SKIP_FOLDED = frozenset(d.casefold() for d in SKIP_DIRS)
MAX_READ = 60_000
MAX_OUTPUT = 12_000
SANDBOX_ROOT = REPO_ROOT / ".worktrees"

_state = {"sandbox": None}  # Path of the sandbox worktree opened in this process


def _forbidden(parts) -> bool:
    """True when any path component is a skipped directory (in any letter case) or a
    secret-looking name.
    The one rule behind _resolve, list_files and search_code, so they cannot drift."""
    return any(part.casefold() in _SKIP_FOLDED or SECRET_NAMES.search(part) for part in parts)


def _walkable(p: Path, root: Path) -> bool:
    """A file found while walking: regular, with nothing forbidden in its root-relative
    path or in where it really points (a symlink must not leave the root or reach a secret)."""
    try:
        if _forbidden(p.relative_to(root).parts) or not p.is_file():
            return False
        real = p.resolve()
        return real == root.resolve() or not _forbidden(real.relative_to(root.resolve()).parts)
    except (OSError, ValueError):
        return False


def _resolve(path: str, root: Path) -> Path:
    # The path as written is checked first, so a forbidden directory is refused by its own
    # rule even when it is a symlink that resolves outside the repository (.venv often is).
    lexical = Path(os.path.normpath(path))
    if _forbidden(lexical.parts):
        raise ValueError(f"{path} is not readable by agents")
    p = (root / path).resolve()
    if p != root and root not in p.parents:
        raise ValueError(f"{path} is outside {root}")
    if _forbidden(p.relative_to(root).parts):
        raise ValueError(f"{path} is not readable by agents")
    return p


def _root() -> Path:
    return _state["sandbox"] or REPO_ROOT


@tool
def read_file(path: str, start_line: int = 1, max_lines: int = 400) -> str:
    """Read a text file of the QUMO repository (or of the open sandbox), with line
    numbers. Paths are relative to the repository root."""
    try:
        p = _resolve(path, _root())
        lines = p.read_text(errors="replace").splitlines()
    except (OSError, ValueError) as e:
        return f"error: {e}"
    chunk = lines[max(0, start_line - 1): start_line - 1 + max(1, min(max_lines, 2000))]
    out = "\n".join(f"{start_line + i}\t{line}" for i, line in enumerate(chunk))
    out = out[:MAX_READ] + (f"\n... ({len(lines)} lines total)" if len(lines) > start_line - 1 + len(chunk) else "")
    # Reports are written by agents that read web pages: a reader gets them labelled. (A
    # sandbox copy was wrapped when it was made.) Compare case-folded so `agents/REPORTS/...`
    # on macOS cannot bypass wrapping.
    reports_folded = str(REPORTS_DIR.resolve()).casefold()
    p_folded = str(p).casefold()
    if p_folded.startswith(reports_folded + os.sep):
        out = untrusted.wrap(out, f"report {p.name}", untrusted.MAX_REPORT_CHARS)
    return out


@tool
def list_files(path: str = ".", pattern: str = "*") -> str:
    """List files under a repository directory whose names match a glob pattern
    (e.g. path='qumo/compiler', pattern='*.mojo'). At most 300 entries."""
    try:
        base = _resolve(path, _root())
    except ValueError as e:
        return f"error: {e}"
    out = []
    for p in sorted(base.rglob("*")):
        if not fnmatch.fnmatch(p.name, pattern) or not _walkable(p, _root()):
            continue
        rel = p.relative_to(_root())
        out.append(str(rel))
        if len(out) >= 300:
            out.append("... truncated")
            break
    return "\n".join(out)


@tool
def search_code(regex: str, path: str = ".", glob: str = "*.mojo") -> str:
    """Search the repository with a regular expression; returns file:line: text,
    at most 200 matches. Default glob is Mojo sources."""
    try:
        rx = re.compile(regex)
        base = _resolve(path, _root())
    except (re.error, ValueError) as e:
        return f"error: {e}"
    hits = []
    for p in sorted(base.rglob(glob)):
        if not _walkable(p, _root()):
            continue
        rel = p.relative_to(_root())
        for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if rx.search(line):
                hits.append(f"{rel}:{i}: {line.strip()[:200]}")
                if len(hits) >= 200:
                    return "\n".join(hits + ["... truncated"])
    return "\n".join(hits) or "no matches"


# ----------------------------------------------------------------------------- commands
# (description, argv prefix pattern); every argument after the prefix is checked below.
ALLOWED = [(desc, list(prefix)) for desc, prefix in guard_spec.REPO["run_check_allowed"]]
# ASCII only, and the whole argument (fullmatch): `\w` took any Unicode letter or digit, and
# `$` let a trailing newline through.
ARG_OK = re.compile("[" + "".join(guard_spec.REPO["arg_chars"]["ranges"])
                    + re.escape(guard_spec.REPO["arg_chars"]["others"]) + "]+")
GIT_FLAGS = frozenset(guard_spec.REPO["git_flags"])
# `build/qumo` takes subcommands and options from these lists only. `tool` and `mcp` are left
# out (they call any registered tool). Output options write a file, so they are refused unless
# a sandbox is open and the path resolves inside it.
QUMO_SUBCOMMANDS = frozenset(guard_spec.REPO["qumo_subcommands"])
QUMO_OUTPUT_OPTIONS = frozenset(guard_spec.REPO["qumo_output_options"])
QUMO_OPTIONS = frozenset(guard_spec.REPO["qumo_options"])
# Checks run code the agent may have written, so they do not inherit credentials.
SECRET_ENV = re.compile(guard_spec.substrings_pattern(
    guard_spec.ENV["secret_name_substrings"] + guard_spec.ENV["check_env_extra_substrings"]), re.I)


# Git configuration passed through the environment comes as a group (GIT_CONFIG_COUNT with
# GIT_CONFIG_KEY_n / GIT_CONFIG_VALUE_n, or GIT_CONFIG_PARAMETERS). The secret pattern removes
# the KEY_n names only, and git then stops with "missing config key GIT_CONFIG_KEY_0"; the
# values can also carry credentials (http.extraheader). The whole group is dropped.
GIT_INJECTED_ENV = re.compile(guard_spec.git_injected_pattern())


def _check_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items()
            if not SECRET_ENV.search(k) and not GIT_INJECTED_ENV.match(k)}


def _qumo_refusal(args: list[str]) -> str:
    """Why `build/qumo <args>` is refused, or "" when it may run.

    Every file argument passes the same rule as read_file (`_resolve`: inside the root, no
    skipped directory, no secret-looking name), so `validate .env` is refused, and an output
    option is accepted only with an open sandbox and a path inside it."""
    if not args or args[0] not in QUMO_SUBCOMMANDS:
        return "refused: build/qumo subcommands allowed here: " + " ".join(sorted(QUMO_SUBCOMMANDS))
    sandbox = _state["sandbox"]
    i = 1
    while i < len(args):
        a = args[i]
        i += 1
        if a.startswith("-") and a != "-":
            name, eq, value = a.partition("=")
            if name in QUMO_OUTPUT_OPTIONS:
                if not eq:
                    value = args[i] if i < len(args) else ""
                    i += 1
                if sandbox is None:
                    return ("refused: build/qumo output options write a file; open_sandbox first "
                            "(the main checkout is read-only for agents)")
                if not value:
                    return f"refused: {name} needs a path"
                try:
                    _resolve(value, sandbox)
                except ValueError as e:
                    return f"refused: {e}"
                continue
            if name not in QUMO_OPTIONS:
                return f"refused: build/qumo option {name} is not allowed here"
            if not eq:
                continue
            a = value  # an `--opt=value` value is checked like a positional argument
        if a == "-":
            continue
        try:
            _resolve(a, _root())
        except ValueError as e:
            return f"refused: {e}"
    return ""


@tool
def run_check(argv: list[str], timeout_s: int = 600) -> str:
    """Run one allow-listed command (no shell) in the sandbox if open, else in the
    repository: `.venv/bin/mojo run -I . tests/test_x.mojo`, `bench/.venv/bin/python
    examples/run_examples.py --only <file>`, the plugin pytest, `build/qumo ...`,
    `git diff`, `git status --short`. `build/qumo` takes the run, statevector, expect, transpile,
    emulate, validate, info, draw, convert, vqe and describe subcommands; its file arguments follow
    the read_file rules, and -o/--output needs an open sandbox and a path inside it.
    Returns exit code and the output tail."""
    why = _run_check_refusal(argv)
    if why:
        return why
    limit = max(10, min(timeout_s, 1800))
    try:
        proc = subprocess.Popen(
            argv, cwd=_root(), env=_check_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True,
        )
    except OSError as e:
        return f"error: {e}"
    try:
        stdout, stderr = proc.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.wait()
        return f"timeout after {limit}s"
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.wait()
        raise
    out = (stdout + stderr)[-MAX_OUTPUT:]
    return f"exit {proc.returncode}\n{out}"


def _run_check_refusal(argv: list[str]) -> str:
    """Why run_check refuses argv, or "" when it may run (the whole decision, no side effect)."""
    if not any(argv[:len(prefix)] == prefix for _, prefix in ALLOWED):
        return "refused: not on the allow-list. Allowed: " + "; ".join(" ".join(p) for _, p in ALLOWED)
    if any(not ARG_OK.fullmatch(a) or ".." in a for a in argv):
        return "refused: arguments may only hold path-like characters"
    # Paths stay inside the working tree: no absolute path, bare or as an option value.
    if any(a.startswith("/") or "=/" in a for a in argv):
        return "refused: absolute paths are not allowed"
    if argv[0] == "build/qumo":
        why = _qumo_refusal(argv[1:])
        if why:
            return why
    if argv[0] == "git":
        # `git diff` reads any two files with --no-index and writes one with --output.
        extra = argv[2:] if argv[1] == "diff" else argv[3:]
        if any(a.startswith("-") and a not in GIT_FLAGS for a in extra):
            return "refused: git options allowed here: " + " ".join(sorted(GIT_FLAGS))
    return ""


# ----------------------------------------------------------------------------- writing
@tool
def write_report(name: str, markdown: str) -> str:
    """Save a markdown report under agents/reports/ as <date>-<name>.md and return
    its path. Use it for every finding list, research digest or plan."""
    slug = re.sub(r"[^\w-]+", "-", name).strip("-")[:80] or "report"
    try:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        path = REPORTS_DIR / f"{_dt.date.today().isoformat()}-{slug}.md"
        path.write_text(markdown)
    except OSError as e:
        return f"error: {e}"
    return str(path.relative_to(REPO_ROOT))


@tool
def open_sandbox(topic: str) -> str:
    """Create an isolated git worktree on a new branch agents/<topic>-<time> from the
    current HEAD, and route read/write/run tools into it. Call it once before any
    code change. Nothing is committed or pushed; a human reviews the branch."""
    if _state["sandbox"]:
        return f"sandbox already open: {_state['sandbox']}"
    slug = re.sub(r"[^\w-]+", "-", topic).strip("-")[:40] or "change"
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    branch = f"agents/{slug}-{stamp}"
    path = SANDBOX_ROOT / f"agent-{slug}-{stamp}"
    r = subprocess.run(["git", "worktree", "add", "-b", branch, str(path), "HEAD"],
                       cwd=REPO_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        return f"error: {r.stderr.strip()[-500:]}"
    for link in (".venv", "build", "bench/.venv"):
        src = REPO_ROOT / link
        if src.exists() and not (path / link).exists():
            (path / link).symlink_to(src)
    # Reports are git-ignored, so the new worktree has none: copy them, or an agent told to
    # implement a proposal cannot read the report it comes from.
    for src in sorted((REPO_ROOT / "agents" / "reports").glob("*.md")):
        dst = path / "agents" / "reports" / src.name
        # regular files of report size only: a symlink would copy whatever it points to
        if src.is_symlink() or not src.is_file() or src.stat().st_size > 1_000_000:
            continue
        if not dst.exists() and not dst.is_symlink():
            dst.parent.mkdir(parents=True, exist_ok=True)
            # Reports can hold text fetched from the web: the coding agent in the sandbox reads
            # a bounded copy inside the untrusted-data wrapper, not the raw file.
            text = src.read_text(errors="replace")
            dst.write_text(untrusted.wrap(text, f"report {src.name}", untrusted.MAX_REPORT_CHARS))
    _state["sandbox"] = path
    return json.dumps({"sandbox": str(path), "branch": branch})


@tool
def write_file(path: str, content: str) -> str:
    """Write a whole file inside the open sandbox (open_sandbox first). Paths are
    relative to the sandbox root. Refused when no sandbox is open."""
    root = _state["sandbox"]
    if root is None:
        return "refused: call open_sandbox first; the main checkout is read-only for agents"
    try:
        p = _resolve(path, root)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    except (OSError, ValueError) as e:
        return f"error: {e}"
    return f"wrote {path} ({len(content)} chars)"


@tool
def edit_file(path: str, old: str, new: str) -> str:
    """Replace one exact, unique occurrence of `old` with `new` in a sandbox file."""
    root = _state["sandbox"]
    if root is None:
        return "refused: call open_sandbox first; the main checkout is read-only for agents"
    try:
        p = _resolve(path, root)
        text = p.read_text()
    except (OSError, ValueError) as e:
        return f"error: {e}"
    n = text.count(old)
    if n != 1:
        return f"refused: `old` occurs {n} times; it must occur exactly once"
    p.write_text(text.replace(old, new))
    return f"edited {path}"


READ_TOOLS = [read_file, list_files, search_code]
CHECK_TOOLS = [run_check]
REPORT_TOOLS = [write_report]
SANDBOX_TOOLS = [open_sandbox, write_file, edit_file]
