"""Build the wheel of the Python package for this platform (`make wheel`).

The wheel carries python/qumo and the compiled extension. It carries no Modular
library: the extension's run path points at the `modular` package that the
pinned `max-core` and `mojo-compiler` dependencies install next to `qumo`.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# the oldest macOS and glibc the Modular wheels are tagged for
MACOS_TARGET = "13.0"
GLIBC = (2, 34)
# Mojo compiles for the build machine's CPU unless told otherwise: name a baseline,
# so that a wheel runs on older processors than the one that built it
TARGET_CPU = {
    ("darwin", "arm64"): "apple-m1",
    ("linux", "aarch64"): "generic",
    ("linux", "x86_64"): "x86-64-v3",  # AVX2: Intel Haswell (2013), AMD Excavator and later
}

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


def compile_extension(args, so: Path, src: Path, cpu: str, env: dict) -> None:
    """Build qumo_py.so for `args.arch`, from the copy of the sources in `src`."""
    mojo = [args.mojo, "build", "-I", ".", "--target-cpu", cpu]
    source = "python/qumo_py.mojo"
    if args.arch == platform.machine():
        run(*mojo, "--emit", "shared-lib", "-o", str(so), source, cwd=src, env=env)
        return
    # cross build (Linux only): Mojo emits the object, the cross gcc links it against
    # the target's Modular runtime libraries
    obj = src / "qumo_py.o"
    triple = f"{args.arch}-unknown-linux-gnu"
    run(*mojo, "--target-triple", triple, "--emit", "object", "-o", str(obj), source, cwd=src, env=env)
    libs = Path(args.runtime_libs).resolve()
    run(
        f"{args.arch}-linux-gnu-gcc", "-shared", "-o", str(so), str(obj),
        f"-L{libs}", "-lKGENCompilerRTShared", "-lAsyncRTMojoBindings", "-lm",
        "-Wl,--allow-shlib-undefined",
    )  # fmt: skip


def relocate(so: Path, arch: str) -> str:
    """Point the run path at the installed `modular` package; return the wheel's platform tag."""
    if sys.platform == "darwin":
        # the build machine's .venv path becomes one relative to the installed package
        for old in rpaths(so):
            run("install_name_tool", "-delete_rpath", old, str(so))
        run("install_name_tool", "-add_rpath", "@loader_path/../modular/lib", "-id", "@rpath/qumo_py.so", str(so))
        run("codesign", "--force", "--sign", "-", str(so))
        return f"macosx_{MACOS_TARGET.replace('.', '_')}_{arch}"
    run("patchelf", "--set-rpath", "$ORIGIN/../modular/lib", str(so))
    needed = {tuple(map(int, v.split("."))) for v in re.findall(r"GLIBC_([0-9.]+)", run(f"{arch}-linux-gnu-objdump", "-T", str(so)))}
    if max(needed) > GLIBC:
        sys.exit(f"qumo_py.so needs glibc {max(needed)}, newer than {GLIBC}: build it with `make wheel-linux`")
    return f"manylinux_{GLIBC[0]}_{GLIBC[1]}_{arch}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="distribution name on the package index")
    ap.add_argument("--mojo", default=str(ROOT / ".venv/bin/mojo"))
    ap.add_argument("--mojo-version", required=True)
    ap.add_argument("--max-version", required=True)
    ap.add_argument("--arch", default=platform.machine(), help="Linux only: x86_64 or aarch64")
    ap.add_argument("--runtime-libs", help="cross build: directory with the target's Modular .so files")
    args = ap.parse_args()
    if args.arch != platform.machine() and (sys.platform != "linux" or not args.runtime_libs):
        sys.exit("a cross build needs Linux and --runtime-libs")
    args.mojo = os.path.abspath(args.mojo)  # the build runs in a temporary directory

    cpu = TARGET_CPU.get((sys.platform, args.arch))
    if cpu is None:
        sys.exit(f"no wheel for {sys.platform} {args.arch}: the Modular wheels do not cover it")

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
        compile_extension(args, so, src, cpu, env)
    tag = relocate(so, args.arch)
    home = str(Path.home()).encode()
    if home in so.read_bytes():
        sys.exit("qumo_py.so still contains the home directory path; not packaging it")

    (stage / "pyproject.toml").write_text(
        PYPROJECT.format(
            name=args.name, version=version, max_version=args.max_version, mojo_version=args.mojo_version
        )
    )
    (stage / "setup.cfg").write_text(f"[bdist_wheel]\npython_tag = py3\nplat_name = {tag}\n")
    shutil.copy(ROOT / "tools/pypi_README.md", stage / "README.md")
    for f in ("LICENSE", "NOTICE"):
        shutil.copy(ROOT / f, stage / f)
    run(sys.executable, "-m", "pip", "wheel", "--quiet", "--no-deps", "--wheel-dir", str(ROOT / "build/dist"), str(stage))


if __name__ == "__main__":
    main()
