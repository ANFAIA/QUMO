#!/bin/sh
# make check-layering (part of `make test` and of the CI checks job): enforce the package DAG of docs/reference/architecture.md.
#
#   tests/check_layering.sh
#
# Rules enforced on every `qumo/<pkg>/*.mojo` file:
#   1. Known packages: every subdirectory of `qumo/` with .mojo files has an assigned row (0..5, or util).
#   2. Strict downward imports: a package on row R may import only from packages on rows < R (no upward or
#      same-row imports, hence no cycles).
#   3. Isolated packages:
#      - `core`, `net`, `testing` import nothing from `qumo.*`.
#      - Nothing inside `qumo/` imports `qumo.net`, `qumo.testing`, `qumo.bench`, or the root `qumo` package.
#      - `bench` imports only `core` and `ir`.
#   4. Compiler verification-only `sim` rule (docs/reference/architecture.md): within `qumo/compiler/`, only
#      `program_compile.mojo` and `resynth.mojo` may import `qumo.sim`.
#
# Exit status 0 only when every check passes.

set -u
cd "$(dirname "$0")/.." || exit 2

awk '
BEGIN {
    # Row assignments matching docs/reference/architecture.md ("Package layering")
    row["core"]       = 0
    row["ir"]         = 1
    row["device"]     = 2
    row["sim"]        = 2
    row["noise"]      = 3
    row["compiler"]   = 3
    row["qec"]        = 3
    row["gpu"]        = 3
    row["net"]        = 3
    row["algorithms"] = 4
    row["exec"]       = 4
    row["ft"]         = 4
    row["ai"]         = 5
    row["bench"]      = -1
    row["testing"]    = -2

    # Only these compiler modules may import qumo.sim (verification only)
    compiler_sim_ok["qumo/compiler/program_compile.mojo"] = 1
    compiler_sim_ok["qumo/compiler/resynth.mojo"] = 1

    fail = 0
    files = 0
    edges = 0
}

FNR == 1 {
    files++
    in_dq = 0
    in_sq = 0
    n = split(FILENAME, parts, "/")
    pkg = parts[2]
    if (!(pkg in row)) {
        printf "check-layering: FAIL unknown package %s (%s) — assign a row in tests/check_layering.sh and docs/reference/architecture.md\n", pkg, FILENAME
        fail = 1
        unknown_pkg[pkg] = 1
    }
}

{
    line = $0

    # Track triple-quoted docstrings/strings so example imports inside them are ignored.
    if (in_dq) {
        if (index(line, "\"\"\"") > 0) {
            c = gsub(/"""/, "&", line)
            if (c % 2 == 1) in_dq = 0
        }
        next
    }
    if (in_sq) {
        if (index(line, "\047\047\047") > 0) {
            c = gsub(/\047\047\047/, "&", line)
            if (c % 2 == 1) in_sq = 0
        }
        next
    }

    # Strip leading whitespace
    sub(/^[[:space:]]+/, "", line)
    if (line ~ /^#/ || line == "") next

    # Enter triple-quoted string if an odd number of triple-quotes appear before any comment
    code = line
    sub(/[[:space:]]*#.*$/, "", code)
    if (index(code, "\"\"\"") > 0) {
        tmp = code
        if (gsub(/"""/, "&", tmp) % 2 == 1) in_dq = 1
        next
    }
    if (index(code, "\047\047\047") > 0) {
        tmp = code
        if (gsub(/\047\047\047/, "&", tmp) % 2 == 1) in_sq = 1
        next
    }

    line = code

    # Match `from qumo...`
    if (line ~ /^from[[:space:]]+qumo([.[:space:]]|$)/) {
        rest = line
        sub(/^from[[:space:]]+/, "", rest)
        sub(/[[:space:]].*$/, "", rest)
        check_target(FILENAME, FNR, pkg, rest)
        next
    }

    # Match `import ...` (handles multi-module `import a, qumo.b as c`)
    if (line ~ /^import[[:space:]]+/) {
        rest = line
        sub(/^import[[:space:]]+/, "", rest)
        m = split(rest, items, ",")
        for (i = 1; i <= m; i++) {
            item = items[i]
            sub(/^[[:space:]]+/, "", item)
            sub(/[[:space:]].*$/, "", item)
            if (item ~ /^qumo(\.|$)/) {
                check_target(FILENAME, FNR, pkg, item)
            }
        }
    }
}

function check_target(file, lineno, src, mod,    segs, dst) {
    if (src in unknown_pkg) return
    split(mod, segs, ".")
    if (segs[1] != "qumo") return

    # Root `from qumo import ...` or `import qumo` inside qumo/<pkg>/
    if (length(segs) < 2 || segs[2] == "") {
        printf "check-layering: FAIL %s:%d: %s imports root package `qumo` (import a specific subpackage)\n", file, lineno, src
        fail = 1
        return
    }

    dst = segs[2]
    if (dst == src) return

    edges++

    if (!(dst in row)) {
        printf "check-layering: FAIL %s:%d: %s imports unknown package qumo.%s\n", file, lineno, src, dst
        fail = 1
        return
    }

    # Isolated packages: nothing in qumo/ may import net, testing, or bench
    if (dst == "net" || dst == "testing" || dst == "bench") {
        printf "check-layering: FAIL %s:%d: %s must not import isolated package qumo.%s\n", file, lineno, src, dst
        fail = 1
        return
    }

    # Zero-QUMO-import packages
    if (src == "core" || src == "net" || src == "testing") {
        printf "check-layering: FAIL %s:%d: %s must not import any qumo.* package (found qumo.%s)\n", file, lineno, src, dst
        fail = 1
        return
    }

    # Utility package `bench` may import only `core` and `ir`
    if (src == "bench") {
        if (dst != "core" && dst != "ir") {
            printf "check-layering: FAIL %s:%d: bench may import only core/ir (found qumo.%s)\n", file, lineno, dst
            fail = 1
        }
        return
    }

    # Compiler -> sim verification-only rule
    if (src == "compiler" && dst == "sim" && !(file in compiler_sim_ok)) {
        printf "check-layering: FAIL %s:%d: only program_compile.mojo and resynth.mojo in compiler/ may import qumo.sim\n", file, lineno
        fail = 1
        return
    }

    # Strict downward row rule
    if (row[dst] >= row[src]) {
        printf "check-layering: FAIL %s:%d: %s (row %d) must not import qumo.%s (row %d)\n", file, lineno, src, row[src], dst, row[dst]
        fail = 1
        return
    }
}

END {
    if (fail == 0) {
        printf "check-layering: PASS %d .mojo files under qumo/*/, %d cross-package imports satisfy docs/reference/architecture.md\n", files, edges
        print "check-layering: OK"
        exit 0
    }
    exit 1
}
' $(find qumo -mindepth 2 -name '*.mojo' | LC_ALL=C sort)
