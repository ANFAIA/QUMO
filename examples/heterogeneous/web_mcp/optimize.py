"""Compilation methods of step 2, from the standard preset to a search over heuristic and AI passes.

Every method is `qumo_transpile` through MCP. "search" compiles many times (heuristic level 3 and
AI level 3 over several seeds, plus the three defaults) and keeps the best by `SCORE`: fewest
2-qubit gates, then CX layers, then depth, then gates. It is the best of what was tried, not a
proof of optimality, and a lower 2-qubit count can come with a deeper circuit.

The chosen circuit is then compared with the original on the ideal simulator.
"""

from __future__ import annotations

import re
import time
from typing import Callable

from explain import ExplainError, analyse, clean_counts

SEEDS = range(1, 9)
CHECK_SHOTS = 20_000
DEFAULT_SEED = 7  # qumo_transpile's own default

STANDARD = ("Heuristic, level 2", {"level": 2})
METHODS = {
    "standard": ("Standard (heuristic, level 2)", [STANDARD]),
    "heuristic": ("Maximum heuristic (level 3)", [("Heuristic, level 3", {"level": 3})]),
    "ai": ("AI hybrid (AI level 3)", [("AI + heuristic, level 3", {"ai": True, "ai_level": 3})]),
}
SEARCH = [STANDARD, METHODS["heuristic"][1][0], METHODS["ai"][1][0]] + [
    (f"{name}, seed {seed}", {**options, "seed": seed})
    for seed in SEEDS for name, options in (METHODS["heuristic"][1][0], METHODS["ai"][1][0])]
METHODS["search"] = (f"Maximum search: best of {len(SEARCH)} heuristic and AI compilations", SEARCH)


def metrics(result: dict) -> dict:
    return {"twoq": result["two_qubit_after"], "layers": result["report"]["passes"][-1]["2q_depth"][1],
            "depth": result["depth_after"], "gates": result["gates_after"], "swaps": result["swaps"]}


def score(values: dict) -> tuple:
    return values["twoq"], values["layers"], values["depth"], values["gates"]


def ai_evidence(result: dict) -> list[str]:
    """What the learned and resynthesis passes did, in the compiler's own notes."""
    keys = ("route", "linear_synth", "clifford_synth", "perm_synth", "pauli_network", "fixpoint(linear_synth")
    return [f"{p['pass'].split('(')[0]}: {p['note']}" for p in result["report"]["passes"]
            if p["pass"].startswith(keys)]


class Failed(Exception):
    def __init__(self, structured: dict):
        super().__init__(structured.get("error", {}).get("message", "compilation failed"))
        self.structured = structured


def compile_best(call: Callable[[dict, bool], dict], qasm: str, target: str, method: str) -> tuple[dict, dict]:
    """`call(arguments, show)` runs qumo_transpile; `show` says whether to put it in the traffic panel.

    Returns the chosen full result and a summary of every candidate.
    """
    label, candidates = METHODS[method]
    entries = list(candidates)
    if method != "standard" and method != "search":
        entries.insert(0, STANDARD)  # always show what the choice is being compared with
    rows, started = [], time.perf_counter()
    for index, (name, options) in enumerate(entries):
        before = time.perf_counter()
        reply = call({"qasm": qasm, "target": target, "include_qasm": False, **options}, False)
        if reply.get("isError"):
            if index == 0:
                raise Failed(reply.get("structuredContent", {}))
            continue
        rows.append({"name": name, "options": options, "seconds": time.perf_counter() - before,
                     **metrics(reply["structuredContent"])})
    if method == "search":
        chosen = min(rows, key=score)  # a tie keeps the earlier, simpler candidate
    else:
        chosen = rows[-1]
    # Compile the winner again, with its circuit: same seed, so the same result. This call is shown.
    reply = call({"qasm": qasm, "target": target, **chosen["options"]}, True)
    result = reply.get("structuredContent", {})
    if reply.get("isError") or score(metrics(result)) != score(rows[rows.index(chosen)]):
        raise Failed({"error": {"code": "", "message": "the chosen compilation did not reproduce"}})
    summary = {"method": method, "label": label, "tried": len(rows), "seconds": time.perf_counter() - started,
               "chosen": rows.index(chosen), "baseline": 0, "candidates": rows,
               "seed": chosen["options"].get("seed", DEFAULT_SEED), "evidence": ai_evidence(result)}
    return result, summary


_QUBIT = re.compile(r"\bq\[(\d+)\]")
_MEASURE = re.compile(r"^\s*(\S+) = measure q\[(\d+)\];$")


def for_simulation(qasm: str) -> tuple[str, int]:
    """Compiler output rewritten so that it simulates quickly and measures the same distribution.

    Returns the rewritten source and how many measurements are followed by more gates on the same
    qubit (a device must support mid-circuit measurement to run those). Unused chip qubits are
    dropped and every measurement moves to the end. Where the qubit is used again, the deferred
    measurement principle applies: a CNOT copies it onto a fresh qubit, which is measured at the end.
    Anything this does not understand (reset, conditions, other registers) is returned unchanged.
    """
    lines = qasm.splitlines()
    registers = [ln for ln in lines if ln.startswith("qubit")]
    if len(registers) != 1 or not re.fullmatch(r"qubit\[\d+\] q;", registers[0]) or any(
            re.match(r"\s*(if|reset|for|while|switch)\b", ln) or (re.search(r"\bq\b(?!\[)", ln)
                                                                 and not ln.startswith("qubit")) for ln in lines):
        return qasm, 0
    body = [ln for ln in lines if not ln.startswith("qubit")]
    used = sorted({int(q) for ln in body for q in _QUBIT.findall(ln)})
    compact = {q: i for i, q in enumerate(used)}
    header, gates, final, copies = [], [], [], 0
    for position, line in enumerate(body):
        found = _MEASURE.match(line)
        if found:
            target, qubit = found.group(1), int(found.group(2))
            again = any(str(qubit) in _QUBIT.findall(later) and not _MEASURE.match(later)
                        for later in body[position + 1:])
            if again:
                spare = len(used) + copies
                copies += 1
                gates.append(f"cx q[{compact[qubit]}], q[{spare}];")
                final.append(f"{target} = measure q[{spare}];")
            else:
                final.append(f"{target} = measure q[{compact[qubit]}];")
            continue
        text = _QUBIT.sub(lambda m: f"q[{compact[int(m.group(1))]}]", line)
        (header if line.startswith(("OPENQASM", "include", "bit", "input")) else gates).append(text)
    width = max(1, len(used) + copies)
    return "\n".join(header + [f"qubit[{width}] q;"] + gates + final) + "\n", copies


def same_distribution(run: Callable[[str], dict], original: str, compiled: str) -> dict:
    """Do the two circuits give the same measured distribution on the ideal simulator?

    A sampling test of the computational-basis outcomes, not a proof of equal unitaries.
    """
    rewritten, reused = for_simulation(compiled)
    counts = []
    for source in (original, rewritten):
        reply = run(source)
        if reply.get("isError"):
            return {"checked": False, "reason": reply.get("structuredContent", {}).get("error", {}).get(
                "message", "the simulation failed")}
        counts.append(clean_counts(reply["structuredContent"]["counts"]))
    try:
        facts = analyse(counts[0], counts[1])
    except ExplainError:
        return {"checked": False, "reason": "the circuit has no measurements, so the outputs cannot be matched"}
    # Both sides are samples, so allow for the noise of two of them.
    limit = 3 * facts["sampling_distance"] + 0.005
    return {"checked": True, "same": facts["distance"] <= limit, "distance": facts["distance"], "limit": limit,
            "shots": CHECK_SHOTS, "reused_after_measure": reused}
