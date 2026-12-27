#!/usr/bin/env python3
"""Collect docs/ metadata (title, section, status, aliases) for the site and index."""
import pathlib
from check_doc_links import ROOT, parse_frontmatter


def collect_docs():
    """Return list of dicts for all docs/<section>/**/*.md files."""
    docs = []
    docs_root = ROOT / "docs"
    for p in sorted(docs_root.rglob("*.md")):
        rel = p.relative_to(ROOT).as_posix()
        if rel == "docs/README.md":
            continue
        meta, _ = parse_frontmatter(p.read_text(encoding="utf-8"))
        meta = meta or {}
        docs.append({
            "path": rel,
            "title": meta.get("title", p.stem),
            "section": meta.get("section", p.relative_to(docs_root).parts[0]),
            "status": meta.get("status", ""),
            "aliases": meta.get("aliases", []),
        })
    return docs


def alias_map():
    """Return {old_path: new_path} from frontmatter aliases."""
    out = {}
    for d in collect_docs():
        for a in d["aliases"]:
            out[a] = d["path"]
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(collect_docs(), indent=2))
