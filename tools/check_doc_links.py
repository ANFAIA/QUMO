#!/usr/bin/env python3
"""Check relative links, heading anchors, and docs/ frontmatter metadata.

    python3 tools/check_doc_links.py      # make check-docs

A link fails when its file does not exist, or when its #fragment is not a heading
(GitHub's anchor rule) or an HTML id of the target. Web addresses are not fetched.
Code blocks and code spans are ignored. Every Markdown file under docs/<section>/
must carry YAML frontmatter with title, section, and status. Standard library only.
"""
import functools
import pathlib
import re
import subprocess
import sys
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIP = re.compile(r"(/fixtures/|/LICENSES/)")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)|(?:href|src)=\"([^\"]+)\"")
VALID_SECTIONS = {"guides", "reference", "benchmarks", "research"}
VALID_STATUSES = {"guide", "reference", "generated", "report", "review", "proposal"}


def parse_frontmatter(text):
    """Return (metadata_dict, body_start_line) for leading YAML frontmatter, or (None, 1)."""
    if not text.startswith("---\n"):
        return None, 1
    end = text.find("\n---\n", 4)
    if end < 0:
        return None, 1
    meta = {}
    block = text[4:end]
    for raw in block.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, _, v = line.partition(":")
        k = k.strip()
        v = v.strip()
        if v.startswith("[") and v.endswith("]"):
            items = [x.strip().strip("\"'") for x in v[1:-1].split(",") if x.strip()]
            meta[k] = items
        else:
            meta[k] = v.strip("\"'")
    body_start = text[: end + 5].count("\n") + 1
    return meta, body_start


def prose_lines(text):
    """(line number, line) of the lines outside YAML frontmatter and fenced code blocks."""
    _, start = parse_frontmatter(text)
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        if number < start:
            continue
        mark = FENCE.match(line)
        if fence:
            if mark and mark[1].startswith(fence):
                fence = None
        elif mark:
            fence = mark[1]
        else:
            yield number, line


@functools.lru_cache(maxsize=None)
def anchors(path):
    found, seen = set(), {}
    for _, line in prose_lines(path.read_text(encoding="utf-8")):
        found.update(re.findall(r"(?:id|name)=\"([^\"]+)\"", line))
        heading = re.match(r"#{1,6}\s+(.*?)\s*#*$", line)
        if heading:
            text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading[1])
            slug = re.sub(r"[^\w\s-]", "", text.lower()).replace(" ", "-")
            count = seen.get(slug, 0)
            seen[slug] = count + 1
            found.add(f"{slug}-{count}" if count else slug)
    return found


def problem(source, link):
    """Why the link is broken, or None."""
    if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:|//", link):
        return None
    name, _, fragment = link.partition("#")
    name = urllib.parse.unquote(name)
    target = source if not name else ROOT / name[1:] if name.startswith("/") else source.parent / name
    if not target.exists():
        return "no such file"
    if fragment and target.suffix == ".md" and urllib.parse.unquote(fragment) not in anchors(target.resolve()):
        return "no such heading"
    return None


def check_frontmatter(name, text):
    """Validate YAML frontmatter for docs/<section>/**/*.md."""
    parts = pathlib.PurePosixPath(name).parts
    if len(parts) < 3 or parts[0] != "docs":
        return []
    errs = []
    meta, _ = parse_frontmatter(text)
    if meta is None:
        return [f"{name}:1: missing YAML frontmatter (title, section, status)"]
    for key in ("title", "section", "status"):
        if not meta.get(key):
            errs.append(f"{name}:1: frontmatter missing '{key}'")
    sec = meta.get("section", "")
    if sec and sec != parts[1]:
        errs.append(f"{name}:1: frontmatter section '{sec}' does not match directory '{parts[1]}'")
    if sec and sec not in VALID_SECTIONS:
        errs.append(f"{name}:1: invalid section '{sec}'")
    st = meta.get("status", "")
    if st and st not in VALID_STATUSES:
        errs.append(f"{name}:1: invalid status '{st}'")
    for alias in meta.get("aliases", []):
        if (ROOT / alias).exists():
            errs.append(f"{name}:1: alias '{alias}' is an existing file: its redirect would hide it or loop")
    return errs


def main():
    names = subprocess.check_output(["git", "ls-files", "-z", "*.md", "*llms.txt"], cwd=ROOT, text=True).split("\0")
    files = [n for n in names if n and not SKIP.search(n) and (ROOT / n).is_file()]
    links = broken = meta_errors = 0
    for name in files:
        source = ROOT / name
        text = source.read_text(encoding="utf-8")
        for err in check_frontmatter(name, text):
            meta_errors += 1
            print(err)
        for number, line in prose_lines(text):
            for match in LINK.finditer(re.sub(r"(`+)(?!`).*?(?<!`)\1(?!`)", "code", line)):
                link = match[1] or match[2]
                links += 1
                why = problem(source, link)
                if why:
                    broken += 1
                    print(f"{name}:{number}: {link}: {why}")
    ok = broken == 0 and meta_errors == 0
    print(f"check-docs: {'PASS' if ok else 'FAIL'} {links} links in {len(files)} files, {broken} broken, {meta_errors} metadata errors")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
