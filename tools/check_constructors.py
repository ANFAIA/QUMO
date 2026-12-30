#!/usr/bin/env python3
"""Check the "Constructors" rule of docs/guides/mojo-guide.md in every .mojo file.

    python3 tools/check_constructors.py      # make check-constructors

`__init__(out self, ...)` must set every field before its first loop that uses `self`, in the header or in the body,
to read or to write. A comprehension is a loop too. Prints one line per constructor that breaks the rule, for its
first such loop. The guide says why.

This reads indentation, brackets and keywords, not types. A statement that names `self.x` is taken to set x: Mojo
refuses to read a field that is not set. After `if`, `match` or `try` a field counts as set only if every branch that
goes on sets it. An `if` with no `else` has a branch that sets nothing, and a branch that ends in `abort()` counts as
one that goes on. A `match` is taken to cover every value: Mojo warns if it does not. A loop that is safe can still be
reported: a placeholder before it is a correct fix there too.

Known misses: a field named without being set (`type_of(self.x)`, `self.x.y = ...`), a loop that uses `self` only
through another name (a pointer, a `ref` or a closure made before it), a comprehension in an `elif` or `case` line,
a constructor whose argument has another name than `self`. It can misread a t-string with a quote or braces
inside its braces.

Every run first checks the good and bad samples in tests/fixtures/constructors.txt. Standard library only.
"""
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SAMPLES = "tests/fixtures/constructors.txt"
# a string (group 1: the prefix of a t-string), a name in backticks or a comment
QUOTED = re.compile(
    r'(\b[rR]?[tT][rR]?)?(?:"""(?:\\.|[^\\])*?"""|\'\'\'(?:\\.|[^\\])*?\'\'\'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\')|`[^`\n]*`|#[^\n]*', re.S)
BLOCK = re.compile(r"(?:comptime\s+)?(if|elif|else|for|while|try|except|finally|with|match|case|guard|def|struct)\b")
FOLLOW = {"if": ("elif", "else"), "try": ("except", "else")}


class Statement:
    """A statement: its line, its text (of a block: the header), its keyword if it is a block, and its body."""

    def __init__(self, line, text, kind=""):
        self.line, self.text, self.kind, self.body = line, text, kind, []

    def uses_self(self, loop):
        """In a loop, `self` counts in the header and the body. In another statement it counts in its own text, but
        not as the target of `self.x = f([... for ...])`: only a comprehension that is itself the value is built in x."""
        if loop:
            return bool(re.search(r"\bself\b", self.text)) or any(s.uses_self(True) for s in self.body)
        return bool(re.search(r"\bself\b", re.sub(r"^self\.\w+\s*=\s*(?![\[({\s])", "", self.text)))


class Broken(Exception):
    """Broken(line, fields): the loop at `line` uses `self` while `fields` are not set."""


def blank(quoted):
    """What a string or a comment leaves: `self` if a t-string uses it, and line breaks, as continuations."""
    used = quoted[1] and re.search(r"\{[^{}]*\bself\b", quoted[0].replace("{{", ""))
    return (" self " if used else " ") + "\\\n" * quoted[0].count("\n")


def add(body, line, text):
    """Append a logical line to `body`; return its last statement. What follows a header on its line is its body."""
    block = BLOCK.match(text)
    if not block:
        body.extend(Statement(line, part.strip()) for part in text.split(";") if part.strip())
        return body[-1]
    outer, found = text, 1
    while found:  # blank what is inside brackets, to find the colon that ends the header
        outer, found = re.subn(r"[(\[{][^()\[\]{}]*[)\]}]", lambda m: " " * len(m[0]), outer)
    end = re.search(r":(?!=)|$", outer).end()
    body.append(Statement(line, text[:end], block[1]))
    if text[end:].strip():
        add(body[-1].body, line, text[end:].strip())
    return body[-1]


def parse(source):
    """The statements of a file, nested by indentation."""
    top = []
    blocks, depth, parts = [(-1, top)], 0, []
    for number, line in enumerate(QUOTED.sub(blank, source).split("\n"), 1):
        if not parts:
            first, indent = number, len(line) - len(line.lstrip())
        parts.append(line.strip())
        depth += sum(map(line.count, "([{")) - sum(map(line.count, ")]}"))
        if depth or line.endswith("\\"):
            continue
        logical = " ".join(parts).replace("\\", "").strip()
        parts = []
        if logical:
            while blocks[-1][0] >= indent:
                blocks.pop()
            blocks.append((indent, add(blocks[-1][1], first, logical).body))
    if parts:
        raise ValueError(f"line {first}: a bracket or a string is not closed")
    return top


def constructors(body):
    """(struct name, fields, `__init__` statement) of every constructor. Mojo 1.3.0 has no nested structs."""
    for struct in (node for node in body if node.kind == "struct"):
        fields = [m[1] for m in (re.match(r"var\s+(\w+)\s*:", s.text) for s in struct.body) if m]
        for node in struct.body:
            if re.match(r"def\s+__init__\b.*?\bout\s+self\b", node.text):
                yield re.match(r"struct\s+(\w+)", struct.text)[1], fields, node


def follow(body, unset):
    """The fields still unset after the statements of `body`, or None if every path returns or raises."""
    at = 0
    while at < len(body) and unset:
        node = body[at]
        at += 1
        unset = unset - set(re.findall(r"\bself\.(\w+)", node.text))
        if re.match(r"self\s*=", node.text):
            return set()
        loop = node.kind in ("for", "while")
        if unset and (loop or re.search(r"\bfor\b", node.text)) and node.uses_self(loop):
            raise Broken(node.line, unset)
        if not node.kind and not node.body:
            unset = None if re.match(r"(return|raise)\b", node.text) else unset
            continue
        if node.kind in ("with", "finally"):
            unset = follow(node.body, unset)
            continue
        branches, complete = [node.body], node.kind in ("try", "match")  # complete: one of the branches always runs
        if node.kind == "match":
            branches = [case.body for case in node.body]
        while at < len(body) and body[at].kind in FOLLOW.get(node.kind, ()):
            clause = body[at]
            at += 1
            if node.kind == "try" and clause.kind == "else":
                branches[0] = branches[0] + clause.body  # it runs after the whole `try` body
            else:
                branches.append(clause.body)
            complete = complete or (node.kind == "if" and clause.kind == "else")
        ends = [follow(branch, unset) for branch in branches]
        if not complete:
            ends.append(unset)
        ends = [end for end in ends if end is not None]
        unset = set().union(*ends) if ends else None
    return unset


def check(source):
    """(struct name, line, fields not set) of every constructor of a file; line 0 if it keeps the rule."""
    for name, fields, init in constructors(parse(source)):
        try:
            follow(init.body, set(fields))
            yield name, 0, []
        except Broken as broken:
            line, unset = broken.args
            yield name, line, [f for f in fields if f in unset]


def check_samples():
    """Whether the check finds in the samples exactly the loops marked `# BAD <fields not set>`."""
    source = (ROOT / SAMPLES).read_text(encoding="utf-8")
    marked = {source[:m.start()].count("\n") + 1: m[1].split() for m in re.finditer(r"  # BAD ([\w ]+)$", source, re.M)}
    found = {line: unset for _, line, unset in check(source) if line}
    for line in sorted(set(marked) | set(found)):
        if marked.get(line) != found.get(line):
            print(f"check-constructors: FAIL self-test, {SAMPLES}:{line}: expected {marked.get(line)}, found {found.get(line)}")
    return bool(marked) and marked == found


def main():
    if not check_samples():
        return 1
    files = total = broken = 0
    for folder, folders, names in os.walk(ROOT):
        # .venv, .worktrees and build/ hold no source of this repository
        folders[:] = sorted(d for d in folders if d != "build" and not d.startswith("."))
        for path in (pathlib.Path(folder, n) for n in sorted(names) if n.endswith(".mojo")):
            files += 1
            name = path.relative_to(ROOT).as_posix()
            try:
                results = list(check(path.read_text(encoding="utf-8")))
            except ValueError as error:
                broken += 1
                print(f"check-constructors: FAIL {name}: cannot read it: {error}")
                continue
            total += len(results)
            for struct, line, unset in results:
                if line:
                    broken += 1
                    print(f"check-constructors: FAIL {name}:{line}: {struct}.__init__: this loop uses `self` before these fields are set: {', '.join(unset)}")
    if not total:
        print("check-constructors: FAIL no constructor found")
        return 1
    if broken:
        print("check-constructors: set them before the loop, to a cheap placeholder if the value comes later "
              "(self.xs = List[Int]()); docs/guides/mojo-guide.md, \"Constructors\"")
        return 1
    print(f"check-constructors: PASS {total} constructors in {files} .mojo files set every field before their first loop that uses `self`")
    print("check-constructors: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
