"""Build the self-contained macOS wheel of the Python package (`make wheel`).

The wheel carries python/qumo and the compiled extension. It carries no Modular
library: the extension's run path points at the `modular` package that the
pinned `max-core` and `mojo-compiler` dependencies install next to `qumo`.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# the oldest macOS the Modular wheels are tagged for
MACOS_TARGET = "13.0"

PYPROJECT = """\
[build-system]
requires = ["setuptools>=70.1"]
build-backend = "setuptools.build_meta"

[project]
name = "{name}"
version = "{version}"
description = "QUMO quantum software stack: circuits, simulators and compiler, written in Mojo"
readme = "README.md"
requires-python = ">=3.10"
license = {{ text = "Apache-2.0" }}
dependencies = ["numpy>=1.26", "max-core=={max_version}", "mojo-compiler=={mojo_version}"]

[project.urls]
Repository = "https://github.com/ANFAIA/QUMO"

[tool.setuptools]
package-dir = {{ "" = "src" }}
packages = ["qumo"]

[tool.setuptools.package-data]
qumo = ["qumo_py.so"]
"""


def run(*cmd: str, **kw) -> str:
    return subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, **kw).stdout


def rpaths(lib: Path) -> list[str]:
    lines = run("otool", "-l", str(lib)).splitlines()
    return [lines[i + 2].split()[1] for i, line in enumerate(lines) if line.split()[-1:] == ["LC_RPATH"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="distribution name on the package index")
    ap.add_argument("--mojo", default=str(ROOT / ".venv/bin/mojo"))
    ap.add_argument("--mojo-version", required=True)
    ap.add_argument("--max-version", required=True)
    args = ap.parse_args()
    args.mojo = os.path.abspath(args.mojo)  # the build runs in a temporary directory

    if sys.platform != "darwin" or platform.machine() != "arm64":
        sys.exit("build_wheel.py builds the macOS arm64 wheel only")

    version = next(
        line.split('"')[1]
        for line in (ROOT / "pyproject.toml").read_text().splitlines()
        if line.startswith("version = ")
    )
    stage = ROOT / "build/wheel"
    shutil.rmtree(stage, ignore_errors=True)
    pkg = stage / "src/qumo"
    shutil.copytree(ROOT / "python/qumo", pkg, ignore=shutil.ignore_patterns("__pycache__", "*.so"))

    so = pkg / "qumo_py.so"
    env = dict(os.environ, MACOSX_DEPLOYMENT_TARGET=MACOS_TARGET)
    # the binary records the path of its source: compile a copy, so that a published
    # wheel does not name the build machine's directories or user
    with tempfile.TemporaryDirectory(prefix="qumo-wheel-") as tmp:
        src = Path(tmp)
        skip = shutil.ignore_patterns("__pycache__", "*.py", "*.so")
        shutil.copytree(ROOT / "qumo", src / "qumo", ignore=skip)
        (src / "python").mkdir()
        shutil.copy(ROOT / "python/qumo_py.mojo", src / "python")
        run(args.mojo, "build", "-I", ".", "--emit", "shared-lib", "-o", str(so), "python/qumo_py.mojo", cwd=src, env=env)
    # replace the build machine's .venv path with one relative to the installed package
    for old in rpaths(so):
        run("install_name_tool", "-delete_rpath", old, str(so))
    run("install_name_tool", "-add_rpath", "@loader_path/../modular/lib", "-id", "@rpath/qumo_py.so", str(so))
    run("codesign", "--force", "--sign", "-", str(so))
    home = str(Path.home()).encode()
    if home in so.read_bytes():
        sys.exit("qumo_py.so still contains the home directory path; not packaging it")

    (stage / "pyproject.toml").write_text(
        PYPROJECT.format(
            name=args.name, version=version, max_version=args.max_version, mojo_version=args.mojo_version
        )
    )
    tag = f"macosx_{MACOS_TARGET.replace('.', '_')}_arm64"
    (stage / "setup.cfg").write_text(f"[bdist_wheel]\npython_tag = py3\nplat_name = {tag}\n")
    shutil.copy(ROOT / "tools/pypi_README.md", stage / "README.md")
    for f in ("LICENSE", "NOTICE"):
        shutil.copy(ROOT / f, stage / f)
    run("uv", "build", "--wheel", "--out-dir", str(ROOT / "build/dist"), str(stage))


if __name__ == "__main__":
    main()
