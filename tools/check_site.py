#!/usr/bin/env python3
"""Check the built site (build/web/) for broken links before it is deployed.

    python3 tools/check_site.py      # tools/build_site.py runs it on every build

It fails on a redirect that loops or hides a served file, on a redirect or a
local href/src that leads nowhere, on a `read#d-...` link to a document the
reader does not have, and on a sidebar entry with no file. Web addresses are not
fetched. Standard library only.
"""
import json
import pathlib
import re
import sys

OUT = pathlib.Path(__file__).resolve().parent.parent / "build" / "web"


def doc_id(path):
    """The reader's document id (docId in tools/docs_site.html)."""
    return "d-" + re.sub(r"[^a-z0-9]+", "-", re.sub(r"\.md$", "", path.lower())).strip("-")


def exists(path):
    path = path.lstrip("/")
    return path in ("", "read") or (OUT / path).is_file() or (OUT / path / "index.html").is_file()


def problems():
    out = []
    files = json.loads((OUT / "files.json").read_text())
    out += [f"files.json: {f}: not in the build" for f in files if not (OUT / f).is_file()]

    redirects = dict(line.split()[:2] for line in (OUT / "_redirects").read_text().splitlines())
    for source, target in redirects.items():
        if (OUT / source.lstrip("/")).is_file():
            out.append(f"_redirects: {source}: redirects a file the site serves")
        seen = {source}
        while target in redirects and target not in seen:
            seen.add(target)
            target = redirects[target]
        if target in seen:
            out.append(f"_redirects: {source}: redirect loop")
        elif not exists(target):
            out.append(f"_redirects: {source}: leads to {target}, which does not exist")

    ids = {doc_id(f) for f in files} | {doc_id(a) for a in json.loads((OUT / "aliases.json").read_text())}
    for page in ("index.html", "read.html"):
        html = (OUT / page).read_text(encoding="utf-8")
        markup = re.sub(r"<script\b[^>]*>.*?</script>", "", html, flags=re.S)
        links = re.findall(r"""\b(?:href|src|srcset)="([^"]*)\"""", markup + "".join(re.findall(r"<script\b[^>]*src=\"[^\"]*\"", html)))
        anchors = set(re.findall(r"""\bid="([^"]+)\"""", markup))
        for link in links:
            if re.match(r"[a-z][a-z0-9+.-]*:|//", link):
                continue
            path, _, fragment = link.partition("#")
            if path and not exists(path.removeprefix("./")):
                out.append(f"{page}: {link}: no such file")
            elif fragment.startswith("d-") and fragment not in ids:
                out.append(f"{page}: {link}: no such document")
            elif fragment and not path and not fragment.startswith("d-") and fragment not in anchors:
                out.append(f"{page}: {link}: no such anchor")

    reader = (OUT / "read.html").read_text(encoding="utf-8")
    nav = reader[reader.index("const NAV = ["):reader.index("const NAV_INDEX")]
    out += [f"read.html: sidebar entry {p}: no such document"
            for p in re.findall(r"'([\w./-]+(?:\.md|llms\.txt))'", nav) if p not in files]
    return out


def main():
    found = problems()
    for line in found:
        print(line)
    print(f"check-site: {'FAIL' if found else 'PASS'}, {len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
