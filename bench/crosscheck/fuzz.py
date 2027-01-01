#!/usr/bin/env python
"""Random search for wrong results: QUMO against a small exact simulator written here in numpy.

Each round builds a random circuit (34 gates, special and random angles; with mid-circuit
measurement, reset, conditions on bits and registers, and noise in the dynamic modes), runs it
through QUMO and compares with the exact result. The reference shares no code with QUMO and reads
QUMO's OpenQASM 3 output with its own reader.

  state      state vector with its global phase, to_qasm3 round trip, circuit times its inverse
  density    exact evolution of each classical register value, for to_qasm3
  sample     4,000 shots against the exact distribution (6 standard deviations per bitstring)
  compile    transpile at a random level on a random target: same state, or same density matrix for
             every register value, from a random input and through the reported layouts
  estimate   expectation of a random observable, and adjoint gradient against finite differences
             of the reference

A failure is reduced: instructions are removed while the same check still fails. The report prints
the seed and the smallest circuit, and the exit status is 1. Every round depends on --seed and its
number only, so `--seed S --start K --rounds 1` repeats one.

    make py && bench/.venv/bin/python bench/crosscheck/fuzz.py --seconds 60 [--seed 1] [--checks compile]
"""
from __future__ import annotations

import argparse
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "build"), str(ROOT / "python")]
import qumo  # noqa: E402

# --------------------------------------------------------------------------- reference simulator
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1]).astype(complex)
H = np.array([[1, 1], [1, -1]], complex) / math.sqrt(2)
SX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
SWAP = np.eye(4, dtype=complex)[[0, 2, 1, 3]]
ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])
PAULIS = [I2, X, Y, Z]


def on2(a, b):
    """a on the first operand (low bit), b on the second."""
    return np.kron(b, a)


def rot(p, t):
    return math.cos(t / 2) * np.eye(len(p)) - 1j * math.sin(t / 2) * p


def controlled(u, k=1):
    """Controls are the first (low) k operands."""
    m = np.eye(len(u) << k, dtype=complex)
    idx = [(1 << k) - 1 + (j << k) for j in range(len(u))]
    m[np.ix_(idx, idx)] = u
    return m


def phase(t):
    return np.diag([1, np.exp(1j * t)])


def u3(t, p, l):
    return np.array([[math.cos(t / 2), -np.exp(1j * l) * math.sin(t / 2)],
                     [np.exp(1j * p) * math.sin(t / 2), np.exp(1j * (p + l)) * math.cos(t / 2)]])


# name: (qubits, angles, matrix)
GATES = {
    "id": (1, 0, lambda: I2), "x": (1, 0, lambda: X), "y": (1, 0, lambda: Y), "z": (1, 0, lambda: Z),
    "h": (1, 0, lambda: H), "s": (1, 0, lambda: phase(math.pi / 2)), "sdg": (1, 0, lambda: phase(-math.pi / 2)),
    "t": (1, 0, lambda: phase(math.pi / 4)), "tdg": (1, 0, lambda: phase(-math.pi / 4)),
    "sx": (1, 0, lambda: SX), "sxdg": (1, 0, lambda: SX.conj().T),
    "rx": (1, 1, lambda t: rot(X, t)), "ry": (1, 1, lambda t: rot(Y, t)), "rz": (1, 1, lambda t: rot(Z, t)),
    "p": (1, 1, phase), "u": (1, 3, u3),
    "cx": (2, 0, lambda: controlled(X)), "cy": (2, 0, lambda: controlled(Y)), "cz": (2, 0, lambda: controlled(Z)),
    "ch": (2, 0, lambda: controlled(H)), "swap": (2, 0, lambda: SWAP), "iswap": (2, 0, lambda: ISWAP),
    "iswapdg": (2, 0, lambda: ISWAP.conj().T), "ecr": (2, 0, lambda: (on2(X, I2) - on2(Y, X)) / math.sqrt(2)),
    "cp": (2, 1, lambda t: controlled(phase(t))), "crx": (2, 1, lambda t: controlled(rot(X, t))),
    "cry": (2, 1, lambda t: controlled(rot(Y, t))), "crz": (2, 1, lambda t: controlled(rot(Z, t))),
    "rxx": (2, 1, lambda t: rot(on2(X, X), t)), "ryy": (2, 1, lambda t: rot(on2(Y, Y), t)),
    "rzz": (2, 1, lambda t: rot(on2(Z, Z), t)),
    "ccx": (3, 0, lambda: controlled(X, 2)), "cswap": (3, 0, lambda: controlled(SWAP)),
    "ccz": (3, 0, lambda: controlled(Z, 2)),
}


def kraus(name, p):
    if name in ("x_error", "y_error", "z_error"):
        return [math.sqrt(1 - p[0]) * I2, math.sqrt(p[0]) * PAULIS["xyz".index(name[0]) + 1]]
    if name == "depolarize1":
        return [math.sqrt(1 - p[0]) * I2] + [math.sqrt(p[0] / 3) * m for m in PAULIS[1:]]
    if name == "pauli_channel_1":
        return [math.sqrt(1 - sum(p)) * I2] + [math.sqrt(a) * m for a, m in zip(p, PAULIS[1:])]
    if name == "depolarize2":
        return [math.sqrt(1 - p[0] if i + j == 0 else p[0] / 15) * on2(PAULIS[i], PAULIS[j])
                for i in range(4) for j in range(4)]
    if name == "kraus1":
        a = np.array(p).reshape(-1, 2, 2, 2)
        return list(a[..., 0] + 1j * a[..., 1])
    raise KeyError(name)


def act(m, psi, qs):
    """Matrix on axes qs of a tensor whose axis k is qubit k."""
    k = len(qs)
    axes = list(qs)[::-1]
    out = np.tensordot(m.reshape((2,) * (2 * k)), psi, axes=(list(range(k, 2 * k)), axes))
    return np.moveaxis(out, list(range(k)), axes)


def zero(n):
    v = np.zeros((2,) * n, complex)
    v[(0,) * n] = 1
    return v


# an instruction is (name, params, qubits, clbit, condition), condition None or [(bit, value), ...]
def run_state(ops, v):
    total = 0.0
    for name, p, qs, _, _ in ops:
        if name == "gphase":
            total += p[0]
        elif name in GATES:
            v = act(GATES[name][2](*p), v, qs)
    return v * np.exp(1j * total)


def run_density(ops, v):
    """{classical register: unnormalised density tensor}, exact."""
    n = v.ndim
    states = {0: np.multiply.outer(v, v.conj())}

    def both(m, r, qs):
        return act(m.conj(), act(m, r, qs), [q + n for q in qs])

    for name, p, qs, cb, cond in ops:
        if name in ("barrier", "gphase"):
            continue
        new: dict = {}

        def add(c, r):
            if np.abs(r).max() > 1e-15:
                new[c] = new[c] + r if c in new else r

        for c, r in states.items():
            if cond is not None and not all((c >> b) & 1 == val for b, val in cond):
                add(c, r)
            elif name == "measure":
                for b in (0, 1):
                    add(c & ~(1 << cb) | b << cb, both(np.diag([1 - b, b]).astype(complex), r, qs))
            elif name == "reset":
                add(c, both(np.array([[1, 0], [0, 0]], complex), r, qs) + both(np.array([[0, 1], [0, 0]], complex), r, qs))
            elif name in GATES:
                add(c, both(GATES[name][2](*p), r, qs))
            else:
                add(c, sum(both(k, r, qs) for k in kraus(name, p)))
        states = new
    return states


def read_qasm(text):
    """The flat OpenQASM 3 that QUMO writes -> (ops, qubits)."""
    ops, qregs, cregs, nq, nc = [], {}, {}, 0, 0

    def index(s, regs):
        m = re.fullmatch(r"(\w+)\[(\d+)\]", s.strip())
        return regs[m[1]][0] + int(m[2])

    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("OPENQASM", "include", "gate ", "//")):
            continue
        if m := re.match(r"qubit\[(\d+)\] (\w+);", line):
            qregs[m[2]] = (nq, int(m[1]))
            nq += int(m[1])
            continue
        if m := re.match(r"bit\[(\d+)\] (\w+);", line):
            cregs[m[2]] = (nc, int(m[1]))
            nc += int(m[1])
            continue
        cond = None
        if line.startswith("if"):
            m = re.match(r"if \((.*?)\) \{?\s*(.*?)\s*\}?$", line)
            expr, line, cond = m[1], m[2], []
            for part in expr.split("&&"):
                m = re.fullmatch(r"(\w+(?:\[\d+\])?) == (\d+)", part.strip().strip("()"))
                if "[" in m[1]:
                    cond.append((index(m[1], cregs), int(m[2])))
                else:
                    off, width = cregs[m[1]]
                    cond += [(off + i, (int(m[2]) >> i) & 1) for i in range(width)]
        if m := re.match(r"(\w+\[\d+\]) = measure (\S+);", line):
            ops.append(("measure", [], [index(m[2], qregs)], index(m[1], cregs), cond))
            continue
        line = line.replace("#pragma qumo ", "")
        if line.startswith("barrier"):
            ops.append(("barrier", [], [], None, cond))
            continue
        inverse = line.startswith("inv @ ")
        m = re.match(r'(\w+)\s*(?:"[^"]*"\s*)?(?:\((.*?)\))?\s*((?:\w+\[\d+\](?:,\s*)?)*);$', line.removeprefix("inv @ "))
        if not m:
            raise ValueError(f"reference reader: {line}")
        name = m[1].lower() + ("dg" if inverse else "")
        params = [float(eval(a, {"__builtins__": {}}, {"pi": math.pi})) for a in m[2].split(",")] if m[2] else []
        ops.append((name, params, [index(a, qregs) for a in m[3].split(",")] if m[3] else [], None, cond))
    return ops, nq


# --------------------------------------------------------------------------- random circuits
SPECIAL = [0, 1e-9, 1e-5, math.pi + 1e-10] + [s * k * math.pi / 8 for k in (1, 2, 4, 6, 8, 12, 16, 24, 32) for s in (1, -1)]


def random_circuit(r, n, m, nc, dynamic, noise):
    ops = []
    names = [g for g, (a, _, _) in GATES.items() if a <= n]
    for _ in range(m):
        x = r.random()
        if x < 0.03:
            ops.append(("barrier", [], [], None, None))
            continue
        cb = None
        if dynamic and x < 0.2:
            name, p, qs, cb = "measure", [], [r.randrange(n)], r.randrange(nc)
        elif dynamic and x < 0.27:
            name, p, qs = "reset", [], [r.randrange(n)]
        elif noise and x < 0.4:
            name = r.choice(["x_error", "y_error", "z_error", "depolarize1", "pauli_channel_1", "kraus1"]
                            + ["depolarize2"] * (n > 1))
            p = [r.random()]
            if name == "kraus1":  # amplitude damping
                p = [1, 0, 0, 0, 0, 0, math.sqrt(1 - p[0]), 0, 0, 0, math.sqrt(p[0]), 0, 0, 0, 0, 0]
            elif name == "pauli_channel_1":
                p = [r.random() / 3 for _ in range(3)]
            ops.append((name, p, r.sample(range(n), 2 if name == "depolarize2" else 1), None, None))
            continue
        else:
            name = r.choice(names)
            p = [r.choice(SPECIAL) if r.random() < 0.6 else r.uniform(-7, 7) for _ in range(GATES[name][1])]
            qs = r.sample(range(n), GATES[name][0])
        cond = None
        if dynamic and r.random() < 0.3:
            bits = [r.randrange(nc)] if r.random() < 0.5 else range(nc)
            cond = [(b, r.randrange(2)) for b in bits]
        ops.append((name, p, qs, cb, cond))
    return ops


def write_qasm(ops, n, nc):
    out = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;"] + [f"bit[{nc}] c;"] * (nc > 0)
    for name, p, qs, cb, cond in ops:
        args = ", ".join(f"q[{q}]" for q in qs)
        pre = ""
        if cond is not None and len(cond) == 1:
            pre = f"if (c[{cond[0][0]}] == {cond[0][1]}) "
        elif cond is not None:
            pre = f"if (c == {sum(v << b for b, v in cond)}) "
        ps = "(" + ", ".join(repr(float(x)) for x in p) + ")" if p else ""
        if name == "measure":
            out.append(f"{pre}c[{cb}] = measure {args};")
        elif name == "barrier":
            out.append("barrier q;")
        elif name in GATES or name == "reset":
            spelled = {"u": "U", "iswapdg": "inv @ iswap", "sxdg": "inv @ sx"}.get(name, name)
            out.append(f"{pre}{spelled}{ps} {args};")
        else:
            label = ' "a" ' if name == "kraus1" else ""
            out.append(f"#pragma qumo {name}{label}{ps} {args};")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- checks
TARGETS = ["line:{}/sc_cz", "line:{}/rz,sx,x,ecr", "ring:{}/sc_iswap", "line:{}/ion_ms", "line:{}/ion_zz",
           "all_to_all:{}/sc_cx", "all_to_all:{}/ion_ms", "all_to_all:{}/atom_cz", "line:{}/generic",
           "all_to_all:{}/any", "all_to_all:{}/u,rzz", "all_to_all:{}/rz,ry,cx"]


SKIP = "skip"  # the check does not apply to this circuit


def density_gap(a, b):
    return max([np.abs(a.get(x, 0) - b.get(x, 0)).max() for x in set(a) | set(b)] + [0.0])


def check_state(ops, n, nc, r):
    if nc:
        return SKIP
    c = qumo.load(write_qasm(ops, n, nc))
    want = run_state(ops, zero(n))
    if np.abs(qumo.statevector(c) - want.transpose().reshape(-1)).max() > 1e-9:
        return "statevector differs"
    back, _ = read_qasm(c.to_qasm3())
    if np.abs(run_state(back, zero(n)) - want).max() > 1e-9:
        return "to_qasm3 differs"
    if abs(qumo.statevector(c.compose(c.inverse()))[0] - 1) > 1e-9:
        return "circuit times inverse is not the identity"


def check_density(ops, n, nc, r):
    if not nc:
        return SKIP
    back, _ = read_qasm(qumo.load(write_qasm(ops, n, nc)).to_qasm3())
    if density_gap(run_density(ops, zero(n)), run_density(back, zero(n))) > 1e-9:
        return "to_qasm3 differs"


def check_sample(ops, n, nc, r):
    if not any(o[0] == "measure" for o in ops):
        return SKIP
    shots = 4000
    counts = qumo.sample(qumo.load(write_qasm(ops, n, nc)), shots, seed=r.randrange(1 << 30))
    exact = {format(c, f"0{nc}b"): np.einsum("ii", rho.reshape(1 << n, 1 << n)).real
             for c, rho in run_density(ops, zero(n)).items()}
    for key in set(counts) | set(exact):
        p = exact.get(key, 0.0)
        if abs(counts.get(key, 0) - p * shots) > 6 * math.sqrt(max(0.0, p * (1 - p) * shots)) + 3:
            return f"{counts.method}: P({key}) = {counts.get(key, 0) / shots}, exact {p:.5f}"


def check_compile(ops, n, nc, r):
    wide = max(n, 3) if nc else r.randint(max(n, 3), 5)
    target = r.choice(TARGETS).format(wide)
    level = r.randrange(4)
    res = qumo.transpile(qumo.load(write_qasm(ops, n, nc)), target, level=level, seed=r.randrange(1000))
    got, m = read_qasm(res.circuit.to_qasm3())
    first, last = list(res.initial_layout)[:n], list(res.final_layout)[:n]
    g = np.random.default_rng(r.randrange(1 << 30))
    v = g.normal(size=(2,) * n) + 1j * g.normal(size=(2,) * n)
    v /= np.linalg.norm(v)

    def embed(state, layout):
        rest = [p for p in range(m) if p not in layout]
        return np.moveaxis(np.multiply.outer(state, zero(m - n)), range(m), layout + rest)

    if not nc:
        gap = np.abs(run_state(got, embed(v, first)) - embed(run_state(ops, v), last)).max()
    else:
        traced = {}
        for c, rho in run_density(got, embed(v, first)).items():
            rho = np.moveaxis(rho, last + [p + m for p in last], range(2 * n))
            traced[c] = np.einsum(rho.reshape((2,) * (2 * n) + (1 << m - n,) * 2), [*range(2 * n), 40, 40], [*range(2 * n)])
        gap = density_gap(run_density(ops, v), traced)
    if gap > 1e-7:
        return f"transpile to {target} at level {level} differs by {gap:.2e}"


def check_estimate(ops, n, nc, r):
    ops = [o for o in ops if o[0] in GATES]
    if nc or not ops:
        return SKIP
    terms = [("".join(r.choice("IXYZ") for _ in range(n)), r.uniform(-1, 1)) for _ in range(3)]

    def energy(seq):
        psi = run_state(seq, zero(n))
        e = 0.0
        for label, w in terms:
            phi = psi
            for q in range(n):
                phi = act(PAULIS["IXYZ".index(label[n - 1 - q])], phi, [q])
            e += w * np.vdot(psi, phi).real
        return e

    c = qumo.load(write_qasm(ops, n, 0))
    if abs(qumo.expectation(c, terms) - energy(ops)) > 1e-9:
        return "expectation differs"
    sites = [(i, j) for i, o in enumerate(ops) for j in range(len(o[1]))]
    if not sites:
        return None
    i, j = r.choice(sites)
    name, p, qs, _, _ = ops[i]
    head, tail = qumo.load(write_qasm(ops[:i], n, 0)), qumo.load(write_qasm(ops[i + 1:], n, 0))
    args = list(p)
    args[j] = qumo.Parameter("a")
    sym = head.compose(getattr(qumo.Circuit(n), name)(*args, *qs)).compose(tail)
    _, grad = qumo.value_and_gradient(sym, terms, [p[j]])

    def shifted(d):
        q = list(p)
        q[j] += d
        return energy(ops[:i] + [(name, q, qs, None, None)] + ops[i + 1:])

    h = 1e-3
    want = (8 * (shifted(h) - shifted(-h)) - shifted(2 * h) + shifted(-2 * h)) / (12 * h)
    if abs(grad[0] - want) > 1e-7:
        return f"gradient of {name} angle {j} is {grad[0]}, reference {want}"


CHECKS = {"state": check_state, "density": check_density, "sample": check_sample, "compile": check_compile,
          "estimate": check_estimate}


def verdict(name, ops, n, nc, seed):
    """None, SKIP, or what is wrong; an exception of QUMO counts as a failure."""
    try:
        return CHECKS[name](ops, n, nc, random.Random(seed))
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e).splitlines()[0]}"


def reduce(name, ops, n, nc, seed):
    """Drop instructions, in halves and then one at a time, while the check still fails."""
    size = max(1, len(ops) // 2)
    while True:
        i = 0
        while i < len(ops):
            shorter = ops[:i] + ops[i + size:]
            if verdict(name, shorter, n, nc, seed) not in (None, SKIP):
                ops = shorter
            else:
                i += size
        if size == 1:
            return ops
        size //= 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rounds", type=int, default=None, help="stop after this many rounds")
    ap.add_argument("--start", type=int, default=0, help="number of the first round")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--checks", nargs="+", choices=list(CHECKS), default=list(CHECKS))
    a = ap.parse_args()
    t0, k, done, found = time.time(), a.start, dict.fromkeys(a.checks, 0), 0
    while time.time() - t0 < a.seconds and (a.rounds is None or k < a.start + a.rounds) and found < 5:
        seed = a.seed * 1_000_003 + k
        r = random.Random(seed)
        dynamic, noise = r.choice([(False, False), (False, False), (True, False), (True, True)])
        n, nc = r.randint(1, 4), r.randint(1, 3) if dynamic else 0
        ops = random_circuit(r, n, r.choice([2, 4, 8, 16, 30]), nc, dynamic, noise)
        for name in a.checks:
            wrong = verdict(name, ops, n, nc, seed)
            done[name] += wrong != SKIP
            if wrong not in (None, SKIP):
                found += 1
                small = reduce(name, ops, n, nc, seed)
                print(f"FAIL {name} --seed {a.seed} --start {k}: {verdict(name, small, n, nc, seed)}")
                print(write_qasm(small, n, nc), flush=True)
        k += 1
    print(f"{k - a.start} circuits, {sum(done.values())} checks, {found} failures, {time.time() - t0:.0f} s")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
