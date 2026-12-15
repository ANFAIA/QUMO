#!/usr/bin/env python3
"""The newest research-paper examples, for the landing page.

Reads examples/CATALOG.md (generated from the example headers by examples/run_examples.py): an example counts
as a paper example when QUMO is its origin and one of its sources is an arXiv page. The date is the day git first
saw the file. Standard library only.
"""
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = "https://github.com/ANFAIA/QUMO/blob/main/examples/"
ROW = re.compile(r"\[`([^`]+)`\]\(([^)]+)\) — (.*)")


def added(path):
    days = subprocess.run(["git", "log", "--diff-filter=A", "--format=%as", "--", "examples/" + path],
                          cwd=ROOT, capture_output=True, text=True).stdout.split()
    return days[-1] if days else ""


def latest(count=6):
    papers = []
    for line in (ROOT / "examples" / "CATALOG.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("| [`"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        row = ROW.match(cells[0])
        arxiv = [u for u in re.findall(r"\]\((https?://[^)]+)\)", cells[-1]) if "arxiv.org/abs/" in u]
        if not row or "QUMO" not in cells[1] or not arxiv:
            continue
        authors, _, what = cells[2].partition(" - ")
        papers.append({
            "date": added(row.group(2)), "file": row.group(1), "title": row.group(3).replace("`", ""),
            "authors": authors.strip(), "what": re.sub(r"\s*\([^)]*\)\s*$", "", what).strip(),
            "paper": arxiv[0], "example": REPO + row.group(2)})
    # newest first; several examples of one paper (a Mojo and a Stim version) count once
    seen, out = set(), []
    # within a day the example itself comes before its independent reference (*_ref.py)
    for p in sorted(papers, key=lambda p: (p["date"], "_ref." not in p["file"], p["file"]), reverse=True):
        if p["paper"] not in seen:
            seen.add(p["paper"])
            out.append(p)
    return out[:count]


if __name__ == "__main__":
    import json
    print(json.dumps(latest(), indent=1, ensure_ascii=False))
