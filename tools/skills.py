#!/usr/bin/env python3
"""Check, regenerate and install QUMO's agent skills (skills/<name>/SKILL.md).

    python3 tools/skills.py check              # make check-skills
    python3 tools/skills.py sync               # rewrite the generated blocks
    python3 tools/skills.py list
    python3 tools/skills.py install            # make install-skills: the user skill `qumo`
    python3 tools/skills.py install --all      # also the contributor skills
    python3 tools/skills.py install --dest DIR --copy
    python3 tools/skills.py recipes            # make check-skill-recipes: run the skill's commands (needs build/qumo)

`check` fails when a skill breaks the Agent Skills format (frontmatter `name` equal to its
folder, lowercase letters, digits and hyphens, at most 64 characters; `description` of at most
1024 characters), when the description does not say when to use the skill ("Use when ..."),
when the body is longer than 500 lines, when a generated block differs from its source, or when
a skill is missing from AGENTS.md or from the plugin marketplace file.

A generated block is the text between `<!-- BEGIN GENERATED: <id> -->` and
`<!-- END GENERATED: <id> -->`. Its content has one source of truth elsewhere in the repository
(GENERATORS below), so a skill that is installed outside the repository stays readable on its
own and cannot drift from the documentation. Standard library only.
"""
import argparse
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKILLS = ROOT / "skills"
MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
REPO_URL = "https://github.com/ANFAIA/QUMO/blob/main/"
USER_SKILLS = ["qumo"]  # what a user of QUMO installs; the others are for contributors
NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
BLOCK = re.compile(r"(<!-- BEGIN GENERATED: ([a-z0-9-]+) -->\n)(.*?)(<!-- END GENERATED: \2 -->)", re.S)
LINK = re.compile(r"(\]\()([^)\s]+)(\))")
MAX_BODY_LINES = 500


def frontmatter(text):
    """(dict of the leading YAML frontmatter, body) or (None, text)."""
    if not text.startswith("---\n"):
        return None, text
    end = text.find("\n---\n", 4)
    if end < 0:
        return None, text
    meta = {}
    for line in text[4:end].splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() and not key.startswith((" ", "#")):
            meta[key.strip()] = value.strip().strip("\"'")
    return meta, text[end + 5:]


def absolute_links(markdown, source):
    """Rewrite the relative links of `markdown` (a part of the tracked file `source`) to web addresses."""
    base = source.parent

    def fix(match):
        target = match[2]
        if re.match(r"^([a-z][a-z0-9+.-]*:|#)", target):
            return match[0]
        path, _, fragment = target.partition("#")
        resolved = os.path.normpath(base / path)
        relative = pathlib.Path(resolved).relative_to(ROOT).as_posix()
        return match[1] + REPO_URL + relative + ("#" + fragment if fragment else "") + match[3]

    out, fence = [], False
    for line in markdown.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            fence = not fence
        out.append(line if fence else LINK.sub(fix, line))
    return "".join(out)


def gen_agent_reference():
    """Sections 2 to 6 of docs/reference/agent-reference.md, links made absolute."""
    source = ROOT / "docs" / "reference" / "agent-reference.md"
    _, body = frontmatter(source.read_text())
    start = body.index("\n## 2. ")
    end = body.index("\n## 7. ")
    section = re.sub(r"(?m)^## \d+\. ", "## ", body[start + 1:end])
    return absolute_links(section.strip() + "\n", source)


GENERATORS = {"agent-reference": gen_agent_reference}


def regenerate(text):
    def fill(match):
        ident = match[2]
        if ident not in GENERATORS:
            raise SystemExit(f"skills.py: unknown generated block '{ident}'")
        return match[1] + GENERATORS[ident]() + match[4]

    return BLOCK.sub(fill, text)


def skill_dirs():
    return sorted(p for p in SKILLS.iterdir() if (p / "SKILL.md").is_file())


def check():
    problems = []
    agents_md = (ROOT / "AGENTS.md").read_text()
    names = []
    for folder in skill_dirs():
        path = folder / "SKILL.md"
        where = path.relative_to(ROOT).as_posix()
        text = path.read_text()
        meta, body = frontmatter(text)
        names.append(folder.name)
        if meta is None:
            problems.append(f"{where}: no YAML frontmatter")
            continue
        name, description = meta.get("name", ""), meta.get("description", "")
        if name != folder.name:
            problems.append(f"{where}: name '{name}' is not the folder name '{folder.name}'")
        if not NAME.match(name) or len(name) > 64:
            problems.append(f"{where}: name must be lowercase letters, digits and hyphens, at most 64 characters")
        if not description or len(description) > 1024:
            problems.append(f"{where}: description must have 1 to 1024 characters (has {len(description)})")
        if "use when" not in description.lower():
            problems.append(f"{where}: description does not say when to use the skill (add 'Use when ...')")
        if body.count("\n") > MAX_BODY_LINES:
            problems.append(f"{where}: body has {body.count(chr(10))} lines, more than {MAX_BODY_LINES}")
        if regenerate(text) != text:
            problems.append(f"{where}: a generated block is out of date (run: python3 tools/skills.py sync)")
        if f"skills/{folder.name}/SKILL.md" not in agents_md:
            problems.append(f"AGENTS.md: does not mention skills/{folder.name}/SKILL.md")
    for wanted in USER_SKILLS:
        if wanted not in names:
            problems.append(f"skills/{wanted}/SKILL.md: missing (listed in USER_SKILLS)")
    problems += check_marketplace(names)
    return problems, names


def check_marketplace(names):
    where = MARKETPLACE.relative_to(ROOT).as_posix()
    if not MARKETPLACE.is_file():
        return [f"{where}: missing"]
    try:
        data = json.loads(MARKETPLACE.read_text())
    except ValueError as error:
        return [f"{where}: not valid JSON ({error})"]
    problems, listed = [], []
    for plugin in data.get("plugins", []):
        source = ROOT / plugin.get("source", "./")  # skill paths are relative to the plugin's source folder
        for entry in plugin.get("skills", []):
            listed.append(pathlib.PurePosixPath(entry).name)
            if not (source / entry / "SKILL.md").is_file():
                problems.append(f"{where}: plugin '{plugin.get('name')}' lists {entry}, which has no SKILL.md")
    for name in names:
        if listed.count(name) != 1:
            problems.append(f"{where}: skill '{name}' is listed {listed.count(name)} times (expected once)")
    return problems


def sync():
    changed = []
    for folder in skill_dirs():
        path = folder / "SKILL.md"
        text = path.read_text()
        new = regenerate(text)
        if new != text:
            path.write_text(new)
            changed.append(path.relative_to(ROOT).as_posix())
    return changed


def install(dest, names, copy, force):
    dest = pathlib.Path(dest).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = SKILLS / name
        if not (source / "SKILL.md").is_file():
            raise SystemExit(f"skills.py: no skill named '{name}'")
        target = dest / name
        if target.is_symlink():
            target.unlink()
        elif target.exists():
            if not force:
                raise SystemExit(f"skills.py: {target} exists and is not a link; remove it or pass --force")
            shutil.rmtree(target)
        if copy:
            shutil.copytree(source, target)
        else:
            target.symlink_to(source, target_is_directory=True)
        print(f"{'copied' if copy else 'linked'} {name} -> {target}")


BELL = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;\n'


def recipes(binary):
    """Run every `build/qumo ...` line of the bash blocks of the user skills; each must exit 0.

    `x.qasm` stands for a Bell circuit and `x.ll` for an output file, both in a temporary folder.
    Returns (number of commands run, list of failures)."""
    binary = pathlib.Path(binary)
    if not binary.is_file():
        raise SystemExit(f"skills.py: {binary} not found (run: make cli)")
    ran, failures = 0, []
    with tempfile.TemporaryDirectory() as tmp:
        qasm = pathlib.Path(tmp) / "x.qasm"
        qasm.write_text(BELL)
        swap = {"x.qasm": str(qasm), "x.ll": str(pathlib.Path(tmp) / "x.ll")}
        for name in USER_SKILLS:
            fence = None
            for line in (SKILLS / name / "SKILL.md").read_text().splitlines():
                if line.startswith("```"):
                    fence = None if fence is not None else line[3:].strip()
                    continue
                if fence != "bash" or not line.startswith("build/qumo "):
                    continue
                words = [swap.get(w, w) for w in shlex.split(line, comments=True)]
                done = subprocess.run([str(binary)] + words[1:], capture_output=True, text=True, timeout=300)
                ran += 1
                if done.returncode != 0:
                    failures.append(f"skills/{name}/SKILL.md: `{line}` exited {done.returncode}: {(done.stderr or done.stdout).strip()[:200]}")
    return ran, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("check", help="validate every skill (the default)")
    sub.add_parser("sync", help="rewrite the generated blocks from their sources")
    sub.add_parser("list", help="print each skill and its description")
    rec = sub.add_parser("recipes", help="run the commands of the user skill against a built CLI")
    rec.add_argument("--binary", default=str(ROOT / "build" / "qumo"))
    inst = sub.add_parser("install", help="link or copy skills into an agent's skills folder")
    inst.add_argument("--dest", default="~/.claude/skills", help="skills folder of the agent (default: %(default)s)")
    inst.add_argument("--all", action="store_true", help="also install the contributor skills")
    inst.add_argument("--copy", action="store_true", help="copy instead of linking to this checkout")
    inst.add_argument("--force", action="store_true", help="replace an existing folder that is not a link")
    args = parser.parse_args()

    if args.command == "sync":
        changed = sync()
        print("\n".join(f"updated {p}" for p in changed) or "skills: generated blocks already current")
        return 0
    if args.command == "list":
        for folder in skill_dirs():
            meta, _ = frontmatter((folder / "SKILL.md").read_text())
            kind = "user" if folder.name in USER_SKILLS else "contributor"
            print(f"{folder.name} ({kind}): {(meta or {}).get('description', '')}")
        return 0
    if args.command == "recipes":
        ran, failures = recipes(args.binary)
        if failures or ran == 0:
            print("\n".join(failures) or "skills: no recipe command found", file=sys.stderr)
            return 1
        print(f"skill recipes OK ({ran} commands)")
        return 0
    if args.command == "install":
        names = [p.name for p in skill_dirs()] if args.all else USER_SKILLS
        install(args.dest, names, args.copy, args.force)
        return 0
    problems, names = check()
    if problems:
        print("\n".join(problems), file=sys.stderr)
        print(f"skills: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    print(f"skills OK ({len(names)} skills, {len(USER_SKILLS)} for users)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
