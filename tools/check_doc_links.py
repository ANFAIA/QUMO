#!/usr/bin/env python3
"""Check the relative links of every tracked Markdown file and llms.txt.

    python3 tools/check_doc_links.py      # make check-docs

A link fails when its file does not exist, or when its #fragment is not a heading
(GitHub's anchor rule) or an HTML id of the target. Web addresses are not fetched.
Code blocks and code spans are ignored. Standard library only.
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


def prose_lines(text):
    """(line number, line) of the lines outside fenced code blocks."""
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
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


def main():
    names = subprocess.check_output(["git", "ls-files", "-z", "*.md", "*llms.txt"], cwd=ROOT, text=True).split("\0")
    files = [n for n in names if n and not SKIP.search(n) and (ROOT / n).is_file()]
    links = broken = 0
    for name in files:
        source = ROOT / name
        for number, line in prose_lines(source.read_text(encoding="utf-8")):
            for match in LINK.finditer(re.sub(r"(`+)(?!`).*?(?<!`)\1(?!`)", "code", line)):
                link = match[1] or match[2]
                links += 1
                why = problem(source, link)
                if why:
                    broken += 1
                    print(f"{name}:{number}: {link}: {why}")
    print(f"check-docs: {'FAIL' if broken else 'PASS'} {links} links in {len(files)} files, {broken} broken")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
