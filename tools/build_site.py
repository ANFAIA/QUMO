#!/usr/bin/env python3
"""Write the public site to build/web/: the landing page at /, the documentation at /read.

    python3 tools/build_site.py && npx wrangler@4 deploy

Static files only: the same pages tools/serve_docs.py serves locally, plus the
file list (files.json) and the Markdown files and images they read. Standard library only.
"""
import json
import pathlib
import re
import shutil

import docs_meta
import check_site
import papers
from serve_docs import ROOT, served_files

OUT = ROOT / "build" / "web"
# Left out, as in the reader: test fixtures, third-party licences, issue templates and agent prompts.
SKIP = re.compile(r"(^\.github/|/fixtures/|/LICENSES/|/prompts/)")


def replace(text, old, new):
    if old not in text:
        raise SystemExit(f"expected {old!r} in the page")
    return text.replace(old, new)


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    files = [name for name in served_files() if not SKIP.search(name)]
    for name in files:
        target = OUT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)

    # the landing page lives in docs/website/ in the repository and at / on the web
    landing = (ROOT / "docs" / "website" / "index.html").read_text(encoding="utf-8")
    for old, new in (('href="logo.svg"', 'href="docs/website/logo.svg"'), ('src="logo-light.svg"', 'src="docs/website/logo-light.svg"'),
                     ('srcset="logo-dark.svg"', 'srcset="docs/website/logo-dark.svg"'), ('srcset="icons/', 'srcset="docs/website/icons/'),
                     ('src="icons/', 'src="docs/website/icons/'), ('src="highlight.js"', 'src="docs/website/highlight.js"'), ('href="../../read', 'href="read')):
        landing = replace(landing, old, new)
    (OUT / "index.html").write_text(landing, encoding="utf-8")

    reader = (ROOT / "tools" / "docs_site.html").read_text(encoding="utf-8")
    (OUT / "read.html").write_text(replace(reader, 'href="docs/website/"', 'href="./"'), encoding="utf-8")
    aliases = docs_meta.alias_map()
    (OUT / "papers.json").write_text(json.dumps(papers.latest()), encoding="utf-8")
    (OUT / "files.json").write_text(json.dumps(files), encoding="utf-8")
    (OUT / "aliases.json").write_text(json.dumps(aliases, sort_keys=True), encoding="utf-8")
    redirects = ["/docs/website/ / 301", "/docs/site/ / 301", "/site/ / 301", "/landing / 301"]
    for old_path, new_path in sorted(aliases.items()):
        redirects.append(f"/{old_path} /{new_path} 301")
    (OUT / "_redirects").write_text("\n".join(redirects) + "\n", encoding="utf-8")
    print(f"{OUT}: {len(files)} files, {len(aliases)} redirects")
    if check_site.main():
        raise SystemExit("not deployable: fix the problems above")


if __name__ == "__main__":
    main()
