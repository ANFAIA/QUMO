#!/usr/bin/env python3
"""Serve the landing page (docs/website/) and the Markdown documentation.

    python3 tools/serve_docs.py [port]      # landing at /, documentation at /read

tools/docs_site.html reads the .md files in the browser and renders them, so an
edit shows up on reload. Only Markdown, llms.txt and images that git tracks or
would track are served; ignored files such as .env are never reachable.
Standard library only.
"""
import http.server
import json
import pathlib
import subprocess
import sys
import urllib.parse

import docs_meta
import papers

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / "tools" / "docs_site.html"
TYPES = {".md": "text/markdown; charset=utf-8", ".txt": "text/plain; charset=utf-8",
         ".png": "image/png", ".svg": "image/svg+xml", ".jpg": "image/jpeg", ".gif": "image/gif", ".js": "text/javascript; charset=utf-8"}


SCRIPTS = ("docs/website/highlight.js",)


def served_files():
    out = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT, text=True)
    return sorted(n for n in out.split("\0")
                  if (n.endswith(".md") or n == "llms.txt" or n.endswith("/llms.txt") or n in SCRIPTS
                      or pathlib.PurePath(n).suffix in TYPES.keys() - {".txt", ".js"})
                  and (ROOT / n).is_file() and not (ROOT / n).is_symlink())


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path).lstrip("/")
        if path == "read":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path in ("", "index.html", "landing", "site", "site/", "docs/site", "docs/site/", "website", "website/"):
            self.send_response(302)
            self.send_header("Location", "/docs/website/")
            self.end_headers()
        elif path in ("docs/website/", "docs/website/index.html"):
            self.reply((ROOT / "docs" / "website" / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "docs/website/papers.json":
            self.reply(json.dumps(papers.latest()).encode(), "application/json")
        elif path == "files.json":
            self.reply(json.dumps(served_files()).encode(), "application/json")
        elif path == "aliases.json":
            self.reply(json.dumps(docs_meta.alias_map()).encode(), "application/json")
        elif path in served_files():
            self.reply((ROOT / path).read_bytes(), TYPES[pathlib.PurePath(path).suffix])
        else:
            self.send_error(404)

    def reply(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8791
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"documentation at http://127.0.0.1:{port}  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
