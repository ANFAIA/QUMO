"""The execution side: `qumo_hardware`, QUMO's vendor-neutral provider plugin. Not reachable by the AI.

Offline targets run here and cost nothing. A remote target is submitted only when all of these hold:
the server was started with `--allow-hardware`, the plan it returned was reviewed, and the person
typed the backend name to confirm it. The plugin enforces its own `confirm` gate on top.

From the web server each operation runs in its own short process (`IsolatedHardware`): calling the
compiler extension from successive server threads crashes the interpreter, and a separate process
also keeps any vendor SDK failure from taking the page down in the middle of a talk.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from qumo_hardware import runner
from qumo_hardware.errors import HardwareError, redact_text

MAX_SHOTS = 4096
WORKER_TIMEOUT = 180
_WORKER = "import sys; sys.path[:0] = sys.argv[1:]; from hardware import serve_one; serve_one()"
OFFLINE_TARGETS = [
    {"id": "ibm-fake-torino", "provider": "ibm", "backend": "fake_torino",
     "label": "IBM · fake_torino (snapshot of the real chip, Aer noise, offline)"},
    {"id": "local-grid", "provider": "local", "backend": "qumo-sim:grid:4x4/sc_cz+noise:superconducting",
     "label": "QUMO emulator · noisy 4x4 grid (no vendor)"},
    {"id": "local-ions", "provider": "local", "backend": "qumo-sim:all:11/ion_zz+noise:trapped_ion",
     "label": "QUMO emulator · noisy trapped ions (no vendor)"},
]
_NAME = re.compile(r"[A-Za-z0-9_.:\-]{1,80}\Z")


class DemoError(ValueError):
    pass


class Hardware:
    def __init__(self, allow_remote: bool = False, max_cost: float = 30.0):
        self.allow_remote = allow_remote
        self.max_cost = max_cost

    @staticmethod
    def _target(target: str, provider: str, backend: str) -> tuple[str, str]:
        for known in OFFLINE_TARGETS:
            if known["id"] == target:
                return known["provider"], known["backend"]
        if target != "remote":
            raise DemoError("unknown target")
        if not (_NAME.match(provider or "") and _NAME.match(backend or "")):
            raise DemoError("provider and backend must be short names (letters, digits, _ . : -)")
        return provider, backend

    def execute(self, qasm: str, target: str, shots: int, submit: bool = False, confirm_text: str = "",
                provider: str = "", backend: str = "") -> dict:
        """`submit=False` only plans (compile, validate, estimate the cost)."""
        if not 1 <= shots <= MAX_SHOTS:
            raise DemoError(f"shots must be in 1..{MAX_SHOTS} in this demo")
        provider, backend = self._target(target, provider, backend)
        remote = target == "remote"
        if submit and remote:
            if not self.allow_remote:
                raise DemoError("remote submission is off: restart the server with --allow-hardware")
            if confirm_text != backend:
                raise DemoError(f"to confirm, type the backend name exactly: {backend}")
        try:
            return runner.run(qasm, provider, backend, shots=shots, seed=1, dry_run=not submit,
                              confirm=submit and remote, max_cost=self.max_cost if remote else None,
                              wait=False, include_qasm=True)
        except HardwareError as exc:
            raise DemoError(redact_text(str(exc))) from None
        except Exception as exc:  # an SDK may raise anything; never pass a credential to the page
            raise DemoError(redact_text(f"{type(exc).__name__}: {exc}")[:400]) from None

    def result(self, job_id: str) -> dict:
        if not _NAME.match(job_id or ""):
            raise DemoError("bad job id")
        try:
            return runner.job_result(job_id, wait=False)
        except HardwareError as exc:
            raise DemoError(redact_text(str(exc))) from None
        except Exception as exc:
            raise DemoError(redact_text(f"{type(exc).__name__}: {exc}")[:400]) from None


class IsolatedHardware(Hardware):
    """`Hardware` with every call made in a fresh interpreter."""

    def execute(self, qasm: str, target: str, shots: int, submit: bool = False, confirm_text: str = "",
                provider: str = "", backend: str = "") -> dict:
        return self._worker("execute", {"qasm": qasm, "target": target, "shots": shots, "submit": submit,
                                        "confirm_text": confirm_text, "provider": provider, "backend": backend})

    def result(self, job_id: str) -> dict:
        return self._worker("result", {"job_id": job_id})

    def _worker(self, method: str, kwargs: dict) -> dict:
        here = Path(__file__).resolve().parent
        paths = [str(here), str(here.parents[2] / "plugins" / "hardware")]
        request = {"allow_remote": self.allow_remote, "max_cost": self.max_cost, "method": method, "kwargs": kwargs}
        try:
            done = subprocess.run([sys.executable, "-c", _WORKER, *paths], input=json.dumps(request),
                                  capture_output=True, text=True, timeout=WORKER_TIMEOUT)
            reply = json.loads(done.stdout)
        except (subprocess.TimeoutExpired, ValueError):
            raise DemoError("the execution process did not answer. If this was a remote submit, check "
                            "`python -m qumo_hardware jobs` before sending it again") from None
        if "error" in reply:
            raise DemoError(reply["error"])
        return reply["value"]


def serve_one() -> None:
    """The worker: one JSON request on stdin, one JSON reply on stdout. SDK chatter goes to stderr."""
    reply_to = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    request = json.load(sys.stdin)
    hardware = Hardware(request["allow_remote"], request["max_cost"])
    method = {"execute": hardware.execute, "result": hardware.result}[request["method"]]
    try:
        reply = {"value": method(**request["kwargs"])}
    except DemoError as exc:
        reply = {"error": str(exc)}
    json.dump(reply, reply_to)
    reply_to.flush()
