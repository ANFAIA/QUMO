"""The compiler's intermediate stage: the circuit in the chip's native gates, before optimization.

`qumo_transpile` returns only the final circuit. This asks it again with the same pipeline cut after
its `basis` pass, and hands the result out only if its numbers equal that pass's row in the full
report, so the page never shows a circuit that is not the one in the chart.
"""

from __future__ import annotations

import re
from typing import Callable

_GATE = re.compile(r"^\s*(?:if\s*\(.*?\)\s*)?([a-z][a-z0-9_]*)\b")
_NOT_GATES = {"include", "qubit", "bit", "input", "gphase", "barrier", "pragma", "gate"}


def gate_counts(qasm: str) -> dict[str, int]:
    """How often each gate appears in compiler output (one statement per line), most used first."""
    counts: dict[str, int] = {}
    for line in qasm.splitlines():
        if line.startswith("OPENQASM"):
            continue
        if "measure" in line:
            name = "measure"
        else:
            found = _GATE.match(line)
            if not found or found.group(1) in _NOT_GATES:
                continue
            name = found.group(1)
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (kv[1] * -1, kv[0])))


def native_stage(call: Callable[[dict], dict], qasm: str, target: str, result: dict, seed: int) -> dict | None:
    """`call(arguments)` runs qumo_transpile and returns the MCP result; `result` is the full run."""
    passes = result.get("report", {}).get("passes", [])
    names = [p["pass"] for p in passes]
    cut = result.get("pipeline", "").find(",basis")
    if "basis" not in names or cut < 0:
        return None
    index = names.index("basis")
    reply = call({"qasm": qasm, "target": target, "pipeline": result["pipeline"][:cut] + ",basis", "seed": seed})
    part = reply.get("structuredContent", {})
    if reply.get("isError") or not part.get("report", {}).get("passes"):
        return None
    want, got = passes[index], part["report"]["passes"][-1]
    if any(want[key][1] != got[key][1] for key in ("gates", "2q", "depth", "2q_depth")):
        return None
    return {"pass_index": index, "qasm": part["qasm"], "gate_counts": gate_counts(part["qasm"])}
