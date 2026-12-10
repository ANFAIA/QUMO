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

    # the landing page lives in site/ in the repository and at / on the web
    landing = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    for old, new in (('href="logo.svg"', 'href="site/logo.svg"'), ('src="logo-light.svg"', 'src="site/logo-light.svg"'),
                     ('srcset="logo-dark.svg"', 'srcset="site/logo-dark.svg"'), ('srcset="icons/', 'srcset="site/icons/'),
                     ('src="icons/', 'src="site/icons/'), ('src="highlight.js"', 'src="site/highlight.js"'), ('href="../read', 'href="read')):
        landing = replace(landing, old, new)
    (OUT / "index.html").write_text(landing, encoding="utf-8")

    reader = (ROOT / "tools" / "docs_site.html").read_text(encoding="utf-8")
    (OUT / "read.html").write_text(replace(reader, 'href="site/"', 'href="./"'), encoding="utf-8")
    (OUT / "papers.json").write_text(json.dumps(papers.latest()), encoding="utf-8")
    (OUT / "files.json").write_text(json.dumps(files), encoding="utf-8")
    (OUT / "_redirects").write_text("/site/ / 301\n/landing / 301\n", encoding="utf-8")
    print(f"{OUT}: {len(files)} files")


if __name__ == "__main__":
    main()
