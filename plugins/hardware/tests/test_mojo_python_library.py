"""The extension loader points the Mojo runtime at the running interpreter's libpython.

Without MOJO_PYTHON_LIBRARY and without a `python3` on PATH (a minimal Linux image with a
uv-managed Python), the Mojo runtime aborts the process while creating the module.
test_no_python_sdks.py runs a child with PATH=/usr/bin:/bin and covers the end-to-end case.
"""

from __future__ import annotations

import os
import sysconfig
from pathlib import Path

from qumo_hardware import compile as qcompile


def test_unset_variable_is_set_to_this_interpreters_libpython(monkeypatch):
    monkeypatch.delenv("MOJO_PYTHON_LIBRARY", raising=False)
    qcompile._point_mojo_at_this_python()
    lib = Path(sysconfig.get_config_var("LIBDIR") or "") / (sysconfig.get_config_var("LDLIBRARY") or "")
    if lib.is_file():
        assert os.environ["MOJO_PYTHON_LIBRARY"] == str(lib)
    else:  # a statically linked interpreter: nothing to point at, leave it unset
        assert "MOJO_PYTHON_LIBRARY" not in os.environ


def test_an_explicit_variable_is_kept(monkeypatch):
    monkeypatch.setenv("MOJO_PYTHON_LIBRARY", "/custom/libpython3.so")
    qcompile._point_mojo_at_this_python()
    assert os.environ["MOJO_PYTHON_LIBRARY"] == "/custom/libpython3.so"
