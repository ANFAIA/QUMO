"""Tests for tools/repo.mojo (DESIGN.md 2.8.3, 5.4, 8.2).

1. Golden: tests/fixtures/tools/repo_golden.json holds a file tree (with CRLF, form feeds,
   U+2028, invalid UTF-8, secret names, skip directories, symlinks inside and outside the
   root) and Python's repo.py outputs for read_file, list_files, search_code, write_file,
   edit_file and run_check refusals on it (gen_repo_golden.py). The test builds the same
   tree and compares every text; calls where the port deliberately differs (X5, X14) carry
   the expected Mojo text.
2. Mojo-only behaviour: run_check with injected allow-lists (minimal environment without
   secrets, timeout, universal newlines per stream, a spawn error, git status in a temp
   repository, the CONF_CHECK confinement of a sandbox), secret names, report slugs,
   write_report, open_sandbox in a temp git repository, replace_all edits.

The confinement check needs a binary that runs `__confine` (tests/fixtures/tools/
confine_trampoline.mojo); it is built on demand into build/test-fixtures/."""

from std.os import getenv, setenv, unsetenv, stat
from std.testing import assert_equal, assert_true, assert_false

from qumo.core.json import JsonValue, parse_json
from qumo_agent.native.clock import local_date, monotonic_ms
from qumo_agent.native.fs import (
    exists,
    file_mode,
    is_symlink,
    make_dirs,
    make_temp_dir,
    read_text_lossy,
    realpath_strict,
    remove_tree,
    symlink,
    write_text,
)
from qumo_agent.native.libc import is_macos
from qumo_agent.native.sandbox import sandbox_kind
from qumo_agent.native.spawn import STDIO_NULL, STDIO_PIPE, SpawnSpec, minimal_child_env, run_capture
from qumo_agent.tools.repo import (
    RepoState,
    REFUSED_ABSOLUTE,
    REFUSED_GIT_OPTIONS,
    REFUSED_NO_SANDBOX,
    REFUSED_QUMO_OUTPUT,
    REFUSED_QUMO_SUBCOMMANDS,
    REFUSED_UNSANDBOXED,
    run_check_refusal,
    is_secret_name,
    report_slug,
    resolve_repo_path,
    tool_list_files,
    tool_open_sandbox,
    tool_read_file,
    tool_run_check,
    tool_sandbox_edit,
    tool_sandbox_write,
    tool_search_code,
    tool_write_report,
)

comptime FX = "agents/mojo/tests/fixtures/tools"
comptime TRAMPOLINE_SRC = "agents/mojo/tests/fixtures/tools/confine_trampoline.mojo"
comptime TRAMPOLINE_BIN = "build/test-fixtures/tools_confine_trampoline"


def write_bytes(path: String, data: List[UInt8]) raises:
    with open(path, "w") as f:
        f.write_bytes(Span(data))


def _hexval(c: Int) -> Int:
    if c >= 0x30 and c <= 0x39:
        return c - 0x30
    return (c | 0x20) - 0x61 + 10


def hex_bytes(h: String) raises -> List[UInt8]:
    var out = List[UInt8]()
    var bs = h.as_bytes()
    for i in range(0, len(bs), 2):
        out.append(UInt8(_hexval(Int(bs[i])) * 16 + _hexval(Int(bs[i + 1]))))
    return out^


def parent_of(p: String) -> String:
    var k = p.rfind("/").or_else(-1)
    return String(p[byte=0:k])


def string_list(v: JsonValue) raises -> List[String]:
    var out = List[String]()
    for i in range(len(v)):
        out.append(v.at(i).as_string())
    return out^


def state(root: String, skip: List[String], allowed: List[List[String]]) -> RepoState:
    return RepoState(root, String(), skip.copy(), 60000, 12000, allowed.copy(), String(), String("none"), False)


def default_allowed() -> List[List[String]]:
    var a = List[List[String]]()
    a.append([".venv/bin/mojo", "run", "-I", "."])
    a.append(["bench/.venv/bin/python", "examples/run_examples.py", "--only"])
    a.append(["bench/.venv/bin/python", "-m", "pytest", "-q", "plugins/hardware/tests"])
    a.append(["build/qumo"])
    a.append(["git", "diff"])
    a.append(["git", "status", "--short"])
    return a^


def run(argv: List[String], cwd: String) raises -> Int:
    var r = run_capture(SpawnSpec(argv[0], argv.copy(), minimal_child_env(), cwd, STDIO_NULL, STDIO_PIPE, STDIO_PIPE, True), 120000, 1 << 20, "")
    if r.exit_code != 0:
        print("command failed:", String(" ").join(argv), r.stdout, r.stderr)
    return r.exit_code


# --------------------------------------------------------------------------- golden
def build_tree(g: JsonValue, root: String, outside_dir: String) raises:
    var files = g.get("files")
    for i in range(len(files)):
        var p = root + "/" + files.key_at(i)
        make_dirs(parent_of(p))
        write_text(p, files.at(i).as_string())
    var raw = g.get("bytes")
    for i in range(len(raw)):
        write_bytes(root + "/" + raw.key_at(i), hex_bytes(raw.at(i).as_string()))
    var outside = g.get("outside")
    for i in range(len(outside)):
        write_text(outside_dir + "/" + outside.key_at(i), outside.at(i).as_string())
    var links = g.get("links")
    for i in range(len(links)):
        symlink(links.at(i).as_string().replace("<OUT>", outside_dir), root + "/" + links.key_at(i))


def arg_s(args: JsonValue, key: String, default: String, root: String) raises -> String:
    return args.get_string(key, default).replace("<ROOT>", root)


def call(mut st: RepoState, tool: String, args: JsonValue, root: String) raises -> String:
    if tool == "read_file":
        return tool_read_file(st, arg_s(args, "path", "", root), args.get_int("start_line", 1), args.get_int("max_lines", 400))
    if tool == "list_files":
        return tool_list_files(st, arg_s(args, "path", ".", root), arg_s(args, "pattern", "*", root))
    if tool == "search_code":
        return tool_search_code(st, arg_s(args, "regex", "", root), arg_s(args, "path", ".", root), arg_s(args, "glob", "*.mojo", root))
    if tool == "write_file":
        return tool_sandbox_write(st, arg_s(args, "path", "", root), arg_s(args, "content", "", root))
    if tool == "edit_file":
        return tool_sandbox_edit(st, arg_s(args, "path", "", root), arg_s(args, "old", "", root), arg_s(args, "new", "", root), False)
    if tool == "run_check":
        return tool_run_check(st, string_list(args.get("argv")), args.get_int("timeout_s", 600))
    raise Error("unknown tool " + tool)


def test_golden(base: String) raises:
    var g = parse_json(read_text_lossy(FX + "/repo_golden.json"))
    var root = base + "/root"
    var out = base + "/outside"
    make_dirs(root)
    make_dirs(out)
    build_tree(g, root, out)
    var st = state(root, string_list(g.get("skip_dirs")), default_allowed())
    st.sandbox = root     # as the generator does: _state["sandbox"] = root
    var calls = g.get("calls")
    var checked = 0
    for i in range(len(calls)):
        var c = calls.at(i)
        var tool = c.get_string("tool", "")
        var want = c.get_string("mojo", c.get_string("python", ""))
        var got = call(st, tool, c.get("args"), root).replace(root, "<ROOT>").replace(out, "<OUT>")
        assert_equal(got, want, "call " + String(i) + " " + tool + " " + c.get("args").to_json())
        checked += 1
    assert_true(checked >= 70)


# --------------------------------------------------------------------------- resolve
def expect_error(path: String, root: String, skip: List[String], want: String) raises:
    try:
        _ = resolve_repo_path(path, root, skip)
        assert_true(False, "accepted " + path)
    except e:
        assert_equal(String(e), want)


def test_resolve(base: String) raises:
    var root = base + "/resolve"
    make_dirs(root + "/sub/.GIT")
    make_dirs(root + "/BUILD")
    var skip: List[String] = [".git", ".venv", "build", "models"]
    expect_error("../x", root, skip, "../x is outside " + root)
    expect_error(".env", root, skip, ".env is not readable by agents")
    expect_error(".ENV.local", root, skip, ".ENV.local is not readable by agents")
    expect_error(".git/HEAD", root, skip, ".git/HEAD is not readable by agents")
    expect_error(".GIT/config", root, skip, ".GIT/config is not readable by agents")
    expect_error("sub/.Git/HEAD", root, skip, "sub/.Git/HEAD is not readable by agents")
    expect_error("Build/x", root, skip, "Build/x is not readable by agents")
    expect_error(".Venv/x", root, skip, ".Venv/x is not readable by agents")
    expect_error("/etc/passwd", root, skip, "/etc/passwd is outside " + root)
    # A symlink inside the root that leads to a skip directory is refused by its real path.
    symlink(root + "/BUILD", root + "/innocent")
    expect_error("innocent", root, skip, "innocent is not readable by agents")
    assert_equal(resolve_repo_path("sub", root, skip), root + "/sub")
    assert_equal(resolve_repo_path(".", root, skip), root)
    assert_equal(resolve_repo_path("", root, skip), root)
    assert_equal(resolve_repo_path("sub/../new.txt", root, skip), root + "/new.txt")


def test_search_errors(base: String) raises:
    """Patterns POSIX ERE cannot express are refused with the translator's text."""
    var root = base + "/search"
    make_dirs(root)
    write_text(root + "/a.mojo", "alpha\n")
    var st = state(root, [".git"], default_allowed())
    var look = tool_search_code(st, "(?=x)alpha", ".", "*.mojo")
    assert_true(look.startswith("error: unsupported in POSIX ERE: "), look)
    var bad = tool_search_code(st, "a(", "../nowhere", "*.mojo")
    assert_true(bad.startswith("error: ") and "outside" not in bad, bad)
    assert_equal(tool_search_code(st, "\\balpha\\b", ".", "*.mojo"), "a.mojo:1: alpha")
    assert_equal(tool_search_code(st, "ALPHA", ".", "*.mojo"), "no matches")


def test_secret_names() raises:
    var yes: List[String] = [".env", ".env.local", ".ENVIRONMENT", "my_secret.txt", "SECRET", "aws-credentials",
                             "server.pem", "x.PEM", "x.pem\n", "a.key", "id_rsa.pub", "\u017fecret", "x.\u212aey",
                             "credent\u0130al"]
    var no: List[String] = ["my.env", "x.pem.txt", "keys", "README.md", "secre", "x.pem\n\n", "idrsa"]
    for n in yes:
        assert_true(is_secret_name(n), "should be secret: " + n)
    for n in no:
        assert_false(is_secret_name(n), "should not be secret: " + n)


def test_secret_components(base: String) raises:
    """A secret-looking name in ANY path component is refused by read_file and hidden from
    list_files and search_code, as repo.py `_forbidden` / `_walkable` do (the tree of
    agents/tests/test_security.py `_secret_tree`, plus `..` spellings)."""
    var root = base + "/secret_tree/repo"
    var outside = base + "/secret_tree/outside.txt"
    make_dirs(root + "/sub")
    make_dirs(root + "/secrets_dir/deep")
    make_dirs(root + "/secrets")
    make_dirs(root + "/ok")
    write_text(root + "/.env", "TOKEN=fake-env-value\n")
    write_text(root + "/sub/secrets.yaml", "key: fake-yaml-value\n")
    write_text(root + "/x.pem", "fake-pem-value\n")
    write_text(root + "/secrets_dir/plain.txt", "fake-in-secret-dir\n")
    write_text(root + "/secrets_dir/deep/more.txt", "fake-deep-value\n")
    write_text(root + "/secrets/a.txt", "fake-a-value\n")
    write_text(root + "/normal.txt", "normal line\n")
    write_text(root + "/ok/fine.txt", "fine line\n")
    write_text(outside, "fake-outside-value\n")
    symlink(outside, root + "/link.txt")
    symlink(root + "/.env", root + "/link_to_env.txt")
    symlink(root + "/secrets/a.txt", root + "/alias.txt")
    symlink(root + "/normal.txt", root + "/same.txt")
    var st = state(root, [".git"], default_allowed())
    var found = tool_search_code(st, ".", ".", "*")
    var listed = tool_list_files(st, ".", "*")
    assert_equal(listed, "normal.txt\nok/fine.txt\nsame.txt")
    assert_equal(found, "normal.txt:1: normal line\nok/fine.txt:1: fine line\nsame.txt:1: normal line")
    var bad: List[String] = [".env", "secrets.yaml", "x.pem", "secrets_dir", "plain.txt", "link.txt",
                             "link_to_env", "secrets/", "alias.txt", "fake-"]
    for b in bad:
        assert_true(b not in found, "search_code shows " + b + ": " + found)
        assert_true(b not in listed, "list_files shows " + b + ": " + listed)
    var refused: List[String] = [".env", "sub/secrets.yaml", "x.pem", "secrets_dir/plain.txt", "link_to_env.txt",
                                 "secrets/a.txt", "ok/../secrets/a.txt", "./secrets/./a.txt", "SECRETS/a.txt",
                                 "secrets_dir/deep/more.txt", "alias.txt", "secrets", "secrets_dir/deep"]
    for p in refused:
        assert_equal(tool_read_file(st, p, 1, 400), "error: " + p + " is not readable by agents")
        assert_equal(tool_list_files(st, p, "*"), "error: " + p + " is not readable by agents")
        assert_equal(tool_search_code(st, ".", p, "*"), "error: " + p + " is not readable by agents")
    # The sandbox write and edit tools resolve paths with the same rule.
    var sb = state(root, [".git"], default_allowed())
    sb.sandbox = root
    assert_equal(tool_sandbox_write(sb, "secrets/new.txt", "x"), "error: secrets/new.txt is not readable by agents")
    assert_equal(tool_sandbox_write(sb, "ok/../secrets/new.txt", "x"), "error: ok/../secrets/new.txt is not readable by agents")
    assert_false(exists(root + "/secrets/new.txt"))
    assert_equal(tool_sandbox_edit(sb, "secrets/a.txt", "fake", "real", False), "error: secrets/a.txt is not readable by agents")
    assert_equal(read_text_lossy(root + "/secrets/a.txt"), "fake-a-value\n")
    # run_check: a build/qumo file argument follows the same rule.
    assert_equal(run_check_refusal(["build/qumo", "validate", "secrets/a.txt"], default_allowed(), root, "", [".git"]),
                 "refused: secrets/a.txt is not readable by agents")
    # A name that only passes through a secret-looking directory with `..` is fine.
    assert_equal(tool_read_file(st, "secrets/../normal.txt", 1, 400), "1\tnormal line")


def test_report_slug() raises:
    # Python: re.sub(r"[^\w-]+", "-", name).strip("-")[:n] or fallback (ASCII inputs).
    assert_equal(report_slug("Hello World!", 80, "report"), "Hello-World")
    assert_equal(report_slug("--a--b--", 80, "report"), "a--b")
    assert_equal(report_slug("", 80, "report"), "report")
    assert_equal(report_slug("!!!", 80, "report"), "report")
    assert_equal(report_slug("a/b\\c..d", 80, "report"), "a-b-c-d")
    var long = String()
    for _ in range(100):
        long += "x"
    assert_equal(report_slug(long, 80, "report").byte_length(), 80)
    assert_equal(report_slug("abc def ghi", 5, "change"), "abc-d")
    assert_equal(report_slug("abcd ef", 5, "change"), "abcd-")
    # X10: non-ASCII letters become '-'
    assert_equal(report_slug("ñandú report", 80, "report"), "and-report")
    assert_equal(report_slug("éé", 40, "change"), "change")


# --------------------------------------------------------------------------- run_check
def test_run_check(base: String) raises:
    var root = base + "/check"
    make_dirs(root)
    var skip: List[String] = [".git"]
    var allowed = List[List[String]]()
    allowed.append(["/usr/bin/env"])
    allowed.append(["/bin/sleep"])
    allowed.append(["/bin/sh", "crlf.sh"])
    allowed.append(["./nope"])
    var st = state(root, skip, allowed)

    # minimal environment: no secrets reach the child (D2b)
    _ = setenv("X_API_KEY", "k-123")
    _ = setenv("GITHUB_TOKEN", "t-123")
    _ = setenv("MY_SECRET", "s-123")
    var env_out = tool_run_check(st, ["/usr/bin/env"], 30)
    assert_true(env_out.startswith("exit 0\n"), env_out)
    assert_true("PATH=" in env_out, env_out)
    assert_true("X_API_KEY" not in env_out and "GITHUB_TOKEN" not in env_out and "MY_SECRET" not in env_out, env_out)
    assert_true("k-123" not in env_out and "t-123" not in env_out and "s-123" not in env_out, env_out)
    _ = unsetenv("X_API_KEY")
    _ = unsetenv("GITHUB_TOKEN")
    _ = unsetenv("MY_SECRET")

    # universal newlines per stream, stdout then stderr
    write_text(root + "/crlf.sh", "printf 'a\\r\\nb\\rc'\nprintf 'x\\r\\ny' >&2\nexit 3\n")
    assert_equal(tool_run_check(st, ["/bin/sh", "crlf.sh"], 30), "exit 3\na\nb\ncx\ny")
    st.max_output = 4
    assert_equal(tool_run_check(st, ["/bin/sh", "crlf.sh"], 30), "exit 3\ncx\ny")
    st.max_output = 12000

    # spawn failure: Python's OSError text
    assert_equal(tool_run_check(st, ["./nope"], 30), "error: [Errno 2] No such file or directory: './nope'")

    # timeout: clamped to at least 10 s, reported with the clamped value
    var t0 = monotonic_ms()
    assert_equal(tool_run_check(st, ["/bin/sleep", "60"], 1), "timeout after 10s")
    var took = monotonic_ms() - t0
    assert_true(took >= 9000 and took < 20000, "timeout took " + String(took) + " ms")

    # the sandbox needs an OS sandbox unless a human allowed running without one
    st.sandbox = root
    st.sandbox_kind = "none"
    assert_equal(tool_run_check(st, ["/usr/bin/env"], 30), REFUSED_UNSANDBOXED)
    st.allow_unsandboxed = True
    var unconfined = tool_run_check(st, ["/usr/bin/env"], 30)
    assert_true(unconfined.startswith("exit 0\n") and "TMPDIR=" in unconfined and "MODULAR_CACHE_DIR=" + root + "/build/agent-sandbox-cache" in unconfined, unconfined)


def test_run_check_rules(base: String) raises:
    """The Python run_check rules, mirrored: absolute paths, the git flag allow-list, and the
    build/qumo subcommand, option and file rules. Refusals only: nothing is run."""
    var root = realpath_strict(base) + "/rules"
    var sandbox = root + "/.worktrees/agent-x"
    make_dirs(root + "/examples")
    make_dirs(sandbox + "/examples")
    write_text(root + "/examples/bell.qasm", "OPENQASM 3.0;\n")
    write_text(root + "/.env", "TOPSECRET=1\n")
    var allowed = default_allowed()
    var skip: List[String] = [".git", ".venv", "build", ".worktrees"]

    # absolute paths: bare, or as an option value
    assert_equal(run_check_refusal(["git", "diff", "/etc/hosts", "/dev/null"], allowed, root, "", skip), REFUSED_ABSOLUTE)
    assert_equal(run_check_refusal(["git", "diff", "--stat=/x"], allowed, root, "", skip), REFUSED_ABSOLUTE)
    assert_equal(run_check_refusal([".venv/bin/mojo", "run", "-I", ".", "/tmp/x.mojo"], allowed, root, "", skip), REFUSED_ABSOLUTE)
    assert_equal(run_check_refusal(["build/qumo", "run", "/etc/hosts"], allowed, root, "", skip), REFUSED_ABSOLUTE)

    # git options are an allow-list, not a deny-list
    var bad_flags: List[String] = ["--no-index", "--output=x", "--output", "--ext-diff", "--textconv", "-O", "--stat=5", "-p"]
    for f in bad_flags:
        assert_equal(run_check_refusal(["git", "diff", f], allowed, root, "", skip), REFUSED_GIT_OPTIONS, f)
    assert_equal(run_check_refusal(["git", "status", "--short", "--output=x"], allowed, root, "", skip), REFUSED_GIT_OPTIONS)
    assert_equal(run_check_refusal(["git", "diff", "--stat", "--name-only", "HEAD", "--", "agents"], allowed, root, "", skip), "")
    assert_equal(run_check_refusal(["git", "diff", "--cached", "--name-status"], allowed, root, "", skip), "")
    assert_equal(run_check_refusal(["git", "status", "--short"], allowed, root, "", skip), "")

    # build/qumo: output options need an open sandbox and a path inside it
    var out_cases: List[List[String]] = [
        ["build/qumo", "convert", "examples/bell.qasm", "-o", "README.md"],
        ["build/qumo", "convert", "examples/bell.qasm", "--output", "README.md"],
        ["build/qumo", "convert", "examples/bell.qasm", "--output=README.md"],
        ["build/qumo", "transpile", "examples/bell.qasm", "-o", "x.qasm"],
    ]
    for c in out_cases:
        assert_equal(run_check_refusal(c, allowed, root, "", skip), REFUSED_QUMO_OUTPUT, c[3])
    var ok_out: List[String] = ["build/qumo", "convert", "examples/bell.qasm", "-o", "out.qasm"]
    assert_equal(run_check_refusal(ok_out, allowed, sandbox, sandbox, skip), "")
    var env_out: List[String] = ["build/qumo", "convert", "examples/bell.qasm", "-o", ".env"]
    assert_equal(run_check_refusal(env_out, allowed, sandbox, sandbox, skip), "refused: .env is not readable by agents")
    var git_out: List[String] = ["build/qumo", "convert", "examples/bell.qasm", "-o", ".git/hooks/x"]
    assert_equal(run_check_refusal(git_out, allowed, sandbox, sandbox, skip), "refused: .git/hooks/x is not readable by agents")
    # a symlink in the sandbox pointing at the main checkout does not lead out
    symlink(root, sandbox + "/link")
    var via_link: List[String] = ["build/qumo", "convert", "examples/bell.qasm", "-o", "link/README.md"]
    assert_true(run_check_refusal(via_link, allowed, sandbox, sandbox, skip).startswith("refused: "), "symlink escape")
    var missing: List[String] = ["build/qumo", "convert", "examples/bell.qasm", "-o"]
    assert_true(run_check_refusal(missing, allowed, sandbox, sandbox, skip).startswith("refused: "))

    # build/qumo: file arguments follow the read_file rule, options and subcommands are listed
    assert_equal(run_check_refusal(["build/qumo", "validate", ".env"], allowed, root, "", skip), "refused: .env is not readable by agents")
    assert_equal(run_check_refusal(["build/qumo", "run", "build/qumo"], allowed, root, "", skip), "refused: build/qumo is not readable by agents")
    assert_equal(run_check_refusal(["build/qumo", "tool", "list"], allowed, root, "", skip), REFUSED_QUMO_SUBCOMMANDS)
    assert_equal(run_check_refusal(["build/qumo", "mcp"], allowed, root, "", skip), REFUSED_QUMO_SUBCOMMANDS)
    assert_equal(run_check_refusal(["build/qumo"], allowed, root, "", skip), REFUSED_QUMO_SUBCOMMANDS)
    assert_equal(run_check_refusal(["build/qumo", "run", "examples/bell.qasm", "--bogus"], allowed, root, "", skip), "refused: build/qumo option --bogus is not allowed here")
    assert_true(run_check_refusal(["build/qumo", "convert", "examples/bell.qasm", "-oREADME.md"], allowed, root, "", skip).startswith("refused: "))

    # read-only uses still pass
    var fine: List[List[String]] = [
        ["build/qumo", "validate", "examples/bell.qasm"],
        ["build/qumo", "run", "examples/bell.qasm", "--shots", "100", "--seed", "3", "--json"],
        ["build/qumo", "transpile", "examples/bell.qasm", "--target", "grid:2x2/sc_cz", "--level", "2"],
        ["build/qumo", "convert", "examples/bell.qasm", "--to", "qasm2"],
        ["build/qumo", "expect", "examples/bell.qasm", "ZZ"],
        ["build/qumo", "info", "-", "--qasm"],
        ["build/qumo", "describe", "gates"],
        ["build/qumo", "version"],
    ]
    for c in fine:
        assert_equal(run_check_refusal(c, allowed, root, "", skip), "", String(" ").join(c))


def test_git_status(base: String) raises:
    var g = base + "/gitrepo"
    make_dirs(g)
    assert_equal(run(["git", "init", "-q", "."], g), 0)
    write_text(g + "/f.txt", "x\n")
    var st = state(realpath_strict(g), [".git"], default_allowed())
    assert_equal(tool_run_check(st, ["git", "status", "--short"], 60), "exit 0\n?? f.txt\n")


def mtime(path: String) raises -> Int:
    return Int(stat(path).st_mtimespec.tv_sec)


def ensure_trampoline() raises -> String:
    """The binary at TRAMPOLINE_BIN, built when missing or older than its sources."""
    if exists(TRAMPOLINE_BIN):
        var built = mtime(TRAMPOLINE_BIN)
        var fresh = True
        var sources: List[String] = [TRAMPOLINE_SRC, "agents/mojo/qumo_agent/native/sandbox.mojo",
                                     "agents/mojo/qumo_agent/native/spawn.mojo", "agents/mojo/qumo_agent/native/libc.mojo"]
        for src in sources:
            if mtime(src) > built:
                fresh = False
        if fresh:
            return realpath_strict(TRAMPOLINE_BIN)
    make_dirs("build/test-fixtures")
    var argv: List[String] = [".venv/bin/mojo", "build", "-I", ".", "-I", "agents/mojo", "-o", TRAMPOLINE_BIN, TRAMPOLINE_SRC]
    var env = minimal_child_env()
    var r = run_capture(SpawnSpec(argv[0], argv.copy(), env^, String(), STDIO_NULL, STDIO_PIPE, STDIO_PIPE, True), 600000, 1 << 20, "")
    if r.exit_code != 0:
        raise Error("building the confinement trampoline failed: " + r.stdout + r.stderr)
    return realpath_strict(TRAMPOLINE_BIN)


def test_confined_check(base: String) raises:
    var tramp = ensure_trampoline()
    var kind = sandbox_kind(tramp)
    if kind == "none":
        print("test_tools_repo: no OS sandbox on this machine; confined run_check not checked")
        return
    var repo_root = base + "/confined_repo"
    var sandbox = repo_root + "/.worktrees/agent-x"
    make_dirs(sandbox)
    var outside = base + "/confined_outside.txt"
    var allowed = List[List[String]]()
    allowed.append(["/usr/bin/touch"])
    allowed.append(["/bin/sh", "escape.sh"])
    allowed.append(["/usr/bin/env"])
    var st = RepoState(realpath_strict(repo_root), realpath_strict(sandbox), [".git"], 60000, 12000, allowed^, tramp, kind, False)
    var inside = tool_run_check(st, ["/usr/bin/touch", "inside.txt"], 30)
    assert_equal(inside, "exit 0\n")
    assert_true(exists(sandbox + "/inside.txt"))
    # an absolute path is refused as an argument; a script inside the sandbox still tries the write
    assert_equal(tool_run_check(st, ["/usr/bin/touch", outside], 30), REFUSED_ABSOLUTE)
    write_text(sandbox + "/escape.sh", "touch " + outside + "\n")
    var denied = tool_run_check(st, ["/bin/sh", "escape.sh"], 30)
    # EPERM from sandbox-exec, EACCES from Landlock
    var refusal = String("Operation not permitted") if is_macos() else String("Permission denied")
    assert_true(denied.startswith("exit 1\n") and refusal in denied, denied)
    assert_false(exists(outside))
    var env_out = tool_run_check(st, ["/usr/bin/env"], 30)
    assert_true("MODULAR_CACHE_DIR=" + st.repo_root + "/build/agent-sandbox-cache" in env_out, env_out)
    assert_true("TMPDIR=" in env_out, env_out)
    test_confined_mojo_run(tramp, kind)


def test_confined_mojo_run(tramp: String, kind: String) raises:
    """A real `.venv/bin/mojo run` from a sandbox of this checkout: the toolchain is
    readable, the files of the main checkout and the rest of $HOME are not (macOS; the
    Linux rule is not run here)."""
    if kind != "sandbox-exec":
        return
    var real_root = realpath_strict(".")
    var home = realpath_strict(getenv("HOME", "/"))
    if not real_root.startswith(home + "/"):
        print("test_tools_repo: repository not under $HOME; confined mojo run not checked")
        return
    var sandbox = real_root + "/build/test-fixtures/confined-sandbox"
    if exists(sandbox):
        remove_tree(sandbox)
    make_dirs(sandbox)
    symlink(real_root + "/.venv", sandbox + "/.venv")
    write_text(sandbox + "/ok.mojo", "def main():\n    print(\"mojo ran\")\n")
    var peek = String("def peek(path: String):\n    try:\n        with open(path, \"r\") as f:\n            print(\"LEAK\", f.read().byte_length())\n    except:\n        print(\"denied\")\n\n\n")
    peek += "def main():\n    peek(\"" + real_root + "/CHANGELOG.md\")\n    peek(\"" + real_root + "/agents/agents.json\")\n"
    write_text(sandbox + "/peek.mojo", peek)
    var allowed = List[List[String]]()
    allowed.append([".venv/bin/mojo", "run", "-I", "."])
    var st = RepoState(real_root, sandbox, [".git"], 60000, 12000, allowed^, tramp, kind, False)
    var ok = tool_run_check(st, [".venv/bin/mojo", "run", "-I", ".", "ok.mojo"], 300)
    assert_true(ok.startswith("exit 0\n") and "mojo ran\n" in ok, ok)
    var out = tool_run_check(st, [".venv/bin/mojo", "run", "-I", ".", "peek.mojo"], 300)
    assert_true(out.startswith("exit 0\n") and "denied\ndenied\n" in out and "LEAK" not in out, out)
    remove_tree(sandbox)


# --------------------------------------------------------------------------- writing
def test_write_report(base: String) raises:
    var root = base + "/reports_repo"
    make_dirs(root)
    var st = state(root, [".git"], default_allowed())
    st.sandbox = root + "/elsewhere"   # reports always go to the main repository
    var rel = tool_write_report(st, "Weekly digest: routing!", "# Report\n")
    assert_equal(rel, "agents/reports/" + local_date() + "-Weekly-digest-routing.md")
    assert_equal(read_text_lossy(root + "/" + rel), "# Report\n")
    assert_equal(tool_write_report(st, "Weekly digest: routing!", "# Second\n"), rel)
    assert_equal(read_text_lossy(root + "/" + rel), "# Second\n")
    write_text(root + "/blocker", "file, not a directory")
    var st2 = state(root + "/blocker", [".git"], default_allowed())
    assert_true(tool_write_report(st2, "x", "y").startswith("error: [Errno "))


def test_sandbox_edit_and_refusals(base: String) raises:
    var root = base + "/edit"
    make_dirs(root)
    var st = state(root, [".git"], default_allowed())
    assert_equal(tool_sandbox_write(st, "a.txt", "x"), REFUSED_NO_SANDBOX)
    assert_equal(tool_sandbox_edit(st, "a.txt", "x", "y", False), REFUSED_NO_SANDBOX)
    assert_equal(REFUSED_NO_SANDBOX, "refused: call open_sandbox first; the main checkout is read-only for agents")
    st.sandbox = root
    assert_equal(tool_sandbox_write(st, "a.txt", "one two one"), "wrote a.txt (11 chars)")
    assert_equal(tool_sandbox_edit(st, "a.txt", "one", "1", False), "refused: `old` occurs 2 times; it must occur exactly once")
    assert_equal(tool_sandbox_edit(st, "a.txt", "zzz", "1", True), "refused: `old` occurs 0 times; it must occur at least once")
    assert_equal(tool_sandbox_edit(st, "a.txt", "one", "1", True), "edited a.txt")
    assert_equal(read_text_lossy(root + "/a.txt"), "1 two 1")
    assert_equal(tool_sandbox_edit(st, "a.txt", "two", "2", False), "edited a.txt")
    assert_equal(read_text_lossy(root + "/a.txt"), "1 2 1")


def test_open_sandbox(base: String) raises:
    var g = base + "/sandbox_repo"
    make_dirs(g + "/bench")
    write_text(g + "/README.md", "hello\n")
    write_text(g + "/bench/README.md", "bench\n")
    write_text(g + "/.gitignore", ".venv\nbuild\nbench/.venv\n.worktrees\n")
    assert_equal(run(["git", "init", "-q", "."], g), 0)
    assert_equal(run(["git", "add", "-A"], g), 0)
    assert_equal(run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "init"], g), 0)
    make_dirs(g + "/.venv")
    make_dirs(g + "/build")
    make_dirs(g + "/bench/.venv")
    make_dirs(g + "/agents/reports")
    write_text(g + "/agents/reports/2026-12-17-note.md", "finding from web\n")
    write_text(g + "/agents/reports/secret_outside.txt", "do not copy")
    symlink(g + "/agents/reports/secret_outside.txt", g + "/agents/reports/2026-12-17-link.md")
    var real = realpath_strict(g)
    var st = state(real, [".git"], default_allowed())
    # Reading a report from the main repo wraps it in UNTRUSTED-DATA (case-insensitively on macOS)
    var raw_read = tool_read_file(st, "agents/reports/2026-12-17-note.md", 1, 400)
    assert_true(raw_read.startswith("<<<UNTRUSTED-DATA "), raw_read)
    assert_true("source=report 2026-12-17-note.md>>>" in raw_read, raw_read)
    assert_true("finding from web" in raw_read, raw_read)
    var upper_read = tool_read_file(st, "agents/REPORTS/2026-12-17-note.md", 1, 400)
    if not upper_read.startswith("error:"):
        assert_true(upper_read.startswith("<<<UNTRUSTED-DATA "), upper_read)
    var res = parse_json(tool_open_sandbox(st, "Speed up routing!"))
    var path = res.get_string("sandbox", "")
    var branch = res.get_string("branch", "")
    assert_true(path.startswith(real + "/.worktrees/agent-Speed-up-routing-"), path)
    assert_true(branch.startswith("agents/Speed-up-routing-"), branch)
    # the stamp is %Y%m%d-%H%M%S
    assert_equal(String(path[byte=path.byte_length() - 15:]), String(branch[byte=branch.byte_length() - 15:]))
    assert_equal(st.sandbox, path)
    assert_equal(st.root(), path)
    assert_true(exists(path + "/README.md"))
    assert_true(is_symlink(path + "/.venv") and is_symlink(path + "/build") and is_symlink(path + "/bench/.venv"))
    assert_equal(realpath_strict(path + "/build"), real + "/build")
    # Regular .md reports are copied wrapped into the sandbox; symlinks are skipped
    assert_true(exists(path + "/agents/reports/2026-12-17-note.md"))
    assert_true(not exists(path + "/agents/reports/2026-12-17-link.md"))
    var copied = read_text_lossy(path + "/agents/reports/2026-12-17-note.md")
    assert_true(copied.startswith("<<<UNTRUSTED-DATA ") and "finding from web" in copied, copied)
    assert_equal(tool_open_sandbox(st, "again"), "sandbox already open: " + path)
    var r = run_capture(SpawnSpec("git", ["git", "branch", "--list", branch], minimal_child_env(), real, STDIO_NULL, STDIO_PIPE, STDIO_PIPE, True), 60000, 1 << 20, "")
    assert_true(branch in r.stdout, r.stdout)
    # read and write now go to the sandbox
    assert_equal(tool_sandbox_write(st, "new.txt", "n"), "wrote new.txt (1 chars)")
    assert_true(exists(path + "/new.txt") and not exists(real + "/new.txt"))
    assert_equal(tool_read_file(st, "new.txt", 1, 400), "1\tn")
    # not a git repository: git's own message
    var plain = base + "/not_git"
    make_dirs(plain)
    var st2 = state(realpath_strict(plain), [".git"], default_allowed())
    var err = tool_open_sandbox(st2, "x")
    assert_true(err.startswith("error: fatal: not a git repository"), err)
    assert_equal(st2.sandbox, "")


def main() raises:
    var base = realpath_strict(make_temp_dir("qumo-tools-repo-"))
    test_golden(base)
    test_resolve(base)
    test_search_errors(base)
    test_secret_names()
    test_secret_components(base)
    test_report_slug()
    test_run_check(base)
    test_run_check_rules(base)
    test_git_status(base)
    test_confined_check(base)
    test_write_report(base)
    test_sandbox_edit_and_refusals(base)
    test_open_sandbox(base)
    remove_tree(base)
    print("test_tools_repo OK")
