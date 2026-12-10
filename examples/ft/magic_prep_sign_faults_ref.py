#!/usr/bin/env python3
"""Exact sign-fault counts of three magic-state preparations, computed with numpy alone.

Reproduces: Gao, Yuan, Yao - Tight Bounds for Magic T-State Preparation (input-noise model of Theorem 3), independent reference for examples/ft/magic_prep_sign_faults.mojo
Source: https://arxiv.org/abs/2612.10263
Framework: QUMO - https://github.com/ANFAIA/QUMO

Model: after every T-type gate (T, T^dag, or RY by an odd multiple of pi/4) the Pauli along its
rotation axis is applied (Z after T and T^dag, Y after RY). Clifford gates, measurements and resets
are ideal. Every measurement is post-selected on 0 without renormalisation, so the norm of the final
state is the acceptance probability. The final projection onto the code, (I + g)/2 for each generator,
is ideal. The target is T|+>_L for the Steane gadgets and T|+> for the 15-to-1 output.

Method: a numpy state-vector simulator, little-endian (bit q of the basis index is qubit q). The
Steane gate lists are transcribed by reading qumo/ft/gadgets.mojo (lines 109-241) and the Steane
generators by reading qumo/ft/code.mojo (steane_code). The 15-to-1 protocol is written from its
description (Bravyi and Kitaev, arXiv:quant-ph/0403025). Fidelity is taken by overlap with an
explicitly built logical target. The logical Bloch vector is computed as an internal cross-check.

Checks: the 15-to-1 counts against the textbook values (0, 0, 35, coefficient 35), the one-gate
preparation against the analytic value (1 harmful single fault, coefficient 1), the fault-free
fidelity of each circuit, and agreement of the two fidelity formulas on every accepted set. The
counts of steane_prep_t_ft are printed for the Mojo example and test. Independence: this script shares the fault MODEL with qumo.ft.magic_faults (which Pauli, every measurement post-selected on 0, the definition of harmful); it is independent only as a simulator. The 15-to-1 count of 35 is the one value checked against an outside source.

Run: bench/.venv/bin/python examples/ft/magic_prep_sign_faults_ref.py
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 120, "requires": ["numpy"], "args": []}
"""

from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _checks import CheckLog  # noqa: E402

ACCEPT_TOL = 1e-12
HARM_TOL = 1e-9
PI4 = math.pi / 4
THETA = PI4
SQ2 = math.sqrt(2.0)
MAX_W = 3

PAULI = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
H = np.array([[1, 1], [1, -1]], dtype=complex) / SQ2
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * PI4)]], dtype=complex)
TDG = T.conj()

# Steane generators, transcribed from qumo/ft/code.mojo (steane_code), character q acts on qubit q.
STEANE_GENS = ["XXXXIII", "IXXIXXI", "IIXXIXX", "ZZZZIII", "IZZIZZI", "IIZZIZZ"]
STEANE_LX = "XXXXXXX"


# ---------------------------------------------------------------------------
# State-vector primitives (little-endian)
# ---------------------------------------------------------------------------
def ry_matrix(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def apply_1q(psi, q, m):
    idx = np.arange(psi.size)
    lo = idx[((idx >> q) & 1) == 0]
    hi = lo | (1 << q)
    a = psi[lo].copy()
    b = psi[hi].copy()
    psi[lo] = m[0, 0] * a + m[0, 1] * b
    psi[hi] = m[1, 0] * a + m[1, 1] * b


def apply_cx(psi, c, t):
    idx = np.arange(psi.size)
    src = idx[(((idx >> c) & 1) == 1) & (((idx >> t) & 1) == 0)]
    dst = src | (1 << t)
    tmp = psi[src].copy()
    psi[src] = psi[dst]
    psi[dst] = tmp


def apply_cz(psi, a, b):
    idx = np.arange(psi.size)
    both = (((idx >> a) & 1) == 1) & (((idx >> b) & 1) == 1)
    psi[both] *= -1.0


def measure0(psi, q):
    """Projection onto 0 without renormalisation."""
    idx = np.arange(psi.size)
    psi[((idx >> q) & 1) == 1] = 0.0


def reset(psi, q):
    """Reset of a qubit that is in a basis state: an X when it is in |1>."""
    idx = np.arange(psi.size)
    bit1 = ((idx >> q) & 1) == 1
    p1 = float(np.sum(np.abs(psi[bit1]) ** 2))
    tot = float(np.sum(np.abs(psi) ** 2))
    p0 = tot - p1
    if p1 > ACCEPT_TOL * tot:
        if p0 > ACCEPT_TOL * tot:
            raise ValueError(f"reset of qubit {q} in a superposition")
        apply_1q(psi, q, PAULI["X"])


def pauli_apply(psi, xm, zm, n):
    """(X^xm Z^zm) psi: the Z bits act first, then the X bits (masks little-endian)."""
    idx = np.arange(psi.size)
    src = idx ^ xm
    par = np.zeros(psi.size, dtype=np.int64)
    for q in range(n):
        if (zm >> q) & 1:
            par ^= (src >> q) & 1
    return psi[src] * (1 - 2 * par)


def masks(s):
    xm = zm = 0
    for q, ch in enumerate(s):
        if ch == "X":
            xm |= 1 << q
        elif ch == "Z":
            zm |= 1 << q
        elif ch != "I":
            raise ValueError(f"unsupported Pauli character {ch}")
    return xm, zm


# ---------------------------------------------------------------------------
# Circuits: lists of tuples. ("h", q) ("s", q) ("t", q) ("tdg", q) ("ry", q, angle)
# ("cx", c, t) ("cz", a, b) ("measure", q) ("reset", q)
# ---------------------------------------------------------------------------
def run_ops(ops, n, faults):
    """Run `ops` on |0^n>. faults maps an op index to the Pauli 'X', 'Y' or 'Z' applied right after it."""
    psi = np.zeros(1 << n, dtype=complex)
    psi[0] = 1.0
    for i, op in enumerate(ops):
        k = op[0]
        if k == "h":
            apply_1q(psi, op[1], H)
        elif k == "s":
            apply_1q(psi, op[1], S)
        elif k == "t":
            apply_1q(psi, op[1], T)
        elif k == "tdg":
            apply_1q(psi, op[1], TDG)
        elif k == "ry":
            apply_1q(psi, op[1], ry_matrix(op[2]))
        elif k == "cx":
            apply_cx(psi, op[1], op[2])
        elif k == "cz":
            apply_cz(psi, op[1], op[2])
        elif k == "measure":
            measure0(psi, op[1])
        elif k == "reset":
            reset(psi, op[1])
        else:
            raise ValueError(k)
        if i in faults:
            apply_1q(psi, op[1], PAULI[faults[i]])
    return psi


def axis_of(op):
    """Axis of the sign fault after a T-type gate, None for every other op."""
    k = op[0]
    if k in ("t", "tdg"):
        return "Z"
    if k == "ry":
        r = op[2] / PI4
        m = round(r)
        if abs(r - m) < 1e-12 and int(m) % 2 == 1:
            return "Y"
        raise ValueError(f"RY({op[2]}) is not an odd multiple of pi/4")
    return None


def project_code(psi, gens, n):
    for xm, zm in gens:
        psi = 0.5 * (psi + pauli_apply(psi, xm, zm, n))
    return psi


def steane_gens(n):
    pad = "I" * (n - 7)
    return [masks(g + pad) for g in STEANE_GENS]


def steane_lx(n):
    return masks(STEANE_LX + "I" * (n - 7))[0]


def target_state(n, gens, lx):
    """(|0_L> + e^{i theta} |1_L>)/sqrt2 with |0_L> the normalised projection of |0^n>, |1_L> = X_L |0_L>."""
    e0 = np.zeros(1 << n, dtype=complex)
    e0[0] = 1.0
    zero = project_code(e0, gens, n)
    zero = zero / np.linalg.norm(zero)
    one = pauli_apply(zero, lx, 0, n)
    return (zero + np.exp(1j * THETA) * one) / SQ2


def evaluate(ops, n, faults, gens, lx, target):
    """(a, F_overlap, F_bloch): a = acceptance (squared norm after projection), fidelities of the
    accepted branch with the target. Fidelities are None when the set is rejected."""
    psi = run_ops(ops, n, faults)
    psi = project_code(psi, gens, n)
    a = float(np.vdot(psi, psi).real)
    if a < ACCEPT_TOL:
        return a, None, None
    f_overlap = float(abs(np.vdot(target, psi)) ** 2 / a)
    ex = float(np.vdot(psi, pauli_apply(psi, lx, 0, n)).real / a)
    # Y_L = i X_L Z_L (not Y^7: for Steane Y_L = -Y^7)
    ey = float((1j * np.vdot(psi, pauli_apply(psi, lx, lx, n))).real / a)
    f_bloch = 0.5 * (1.0 + ex * math.cos(THETA) + ey * math.sin(THETA))
    return a, f_overlap, f_bloch


def analyse(name, ops, n, gens, lx):
    target = target_state(n, gens, lx)
    locs = [i for i, op in enumerate(ops) if axis_of(op) is not None]
    axes = [axis_of(ops[i]) for i in locs]
    a0, f0, fb0 = evaluate(ops, n, {}, gens, lx, target)
    if f0 is None:
        raise RuntimeError(f"{name}: the fault-free run is never accepted")
    accepted = [1] + [0] * MAX_W
    harmful = [0] * (MAX_W + 1)
    harm = [0.0] * (MAX_W + 1)
    max_disc = 0.0
    for w in range(1, MAX_W + 1):
        for combo in itertools.combinations(range(len(locs)), w):
            faults = {locs[j]: axes[j] for j in combo}
            a, f, fb = evaluate(ops, n, faults, gens, lx, target)
            if f is None:
                continue
            accepted[w] += 1
            max_disc = max(max_disc, abs(f - fb))
            if 1.0 - f > HARM_TOL:
                harmful[w] += 1
                harm[w] += a * (1.0 - f)
    order = next((w for w in range(1, MAX_W + 1) if harmful[w] > 0), 0)
    coeff = harm[order] / a0 if order else 0.0
    return {
        "name": name, "L": len(locs), "a0": a0, "f0": f0, "fb0": fb0,
        "accepted": accepted, "harmful": harmful, "order": order, "coeff": coeff,
        "max_disc": max_disc,
    }


# ---------------------------------------------------------------------------
# The three circuits
# ---------------------------------------------------------------------------
def rm15_ops():
    """15-to-1: qubit 0 output, qubits 1..4 checks, all in |+>. TDG on each parity u.a xor o
    (u in F2^4 minus 0), the parity computed into qubit 0 by CX and uncomputed afterwards. Checks
    are read in X and measured."""
    ops = [("h", q) for q in range(5)]
    for u in range(1, 16):
        for i in range(4):
            if ((u >> i) & 1) == 1:
                ops.append(("cx", 1 + i, 0))
        ops.append(("tdg", 0))
        for i in range(4):
            if ((u >> i) & 1) == 1:
                ops.append(("cx", 1 + i, 0))
    for i in range(4):
        ops.append(("h", 1 + i))
        ops.append(("measure", 1 + i))
    return ops


STEANE_RELABEL = [1, 0, 4, 5, 2, 6, 3]  # qumo/ft/gadgets.mojo _steane_relabel


def prep_h_nonft_ops():
    """Non-FT |H>_L = Ry(pi/4)|0>_L: qumo/ft/gadgets.mojo steane_prep_h_nonft (lines 115-126)."""
    r = STEANE_RELABEL
    ops = [("ry", r[0], PI4), ("h", r[1]), ("h", r[2]), ("h", r[5])]
    pairs = [0, 6, 0, 3, 1, 0, 5, 4, 2, 3, 1, 6, 2, 4, 5, 3, 1, 4, 2, 0, 5, 6]
    for i in range(11):
        ops.append(("cx", r[pairs[2 * i]], r[pairs[2 * i + 1]]))
    return ops


def logical_sdg_h_ops(off=0):
    """Logical S^dag then H, transversal: gadgets.mojo _logical_sdg_h (lines 129-134)."""
    ops = [("s", off + q) for q in range(7)]
    ops += [("h", off + q) for q in range(7)]
    return ops


def prep_t_nonft_ops():
    """gadgets.mojo steane_prep_t_nonft (lines 137-142)."""
    return prep_h_nonft_ops() + logical_sdg_h_ops(0)


def controlled_h_ops(ctl, tgt):
    """gadgets.mojo _controlled_h (lines 145-149): Ry(-pi/4) CZ Ry(pi/4) on the target."""
    return [("ry", tgt, -PI4), ("cz", ctl, tgt), ("ry", tgt, PI4)]


def syndrome_cx3_ops(a0, a1, a2, d0, d1, d2, reverse):
    """gadgets.mojo _syndrome_cx3 (lines 152-160)."""
    if reverse:
        return [("cx", d0, a0), ("cx", a1, d1), ("cx", a2, d2)]
    return [("cx", a0, d0), ("cx", d1, a1), ("cx", d2, a2)]


def flagged_syndromes_ops(off, a0, a1, a2):
    """gadgets.mojo steane_flagged_syndromes (lines 163-195), Reichardt arXiv:1804.06995 Fig. 5."""
    rl = [0, 4, 1, 6, 3, 5, 2]
    ops = [("h", a0)]
    ops += syndrome_cx3_ops(a0, a1, a2, off + rl[4], off + rl[6], off + rl[5], False)
    ops += [("cx", a0, a2)]
    ops += syndrome_cx3_ops(a0, a1, a2, off + rl[0], off + rl[4], off + rl[1], False)
    ops += syndrome_cx3_ops(a0, a1, a2, off + rl[2], off + rl[3], off + rl[6], False)
    ops += [("cx", a0, a1)]
    ops += syndrome_cx3_ops(a0, a1, a2, off + rl[6], off + rl[5], off + rl[2], False)
    ops += [("h", a0), ("measure", a0), ("measure", a1), ("measure", a2)]
    ops += [("reset", a0), ("reset", a1), ("reset", a2)]
    ops += [("h", a1), ("h", a2)]
    ops += syndrome_cx3_ops(a0, a1, a2, off + rl[4], off + rl[6], off + rl[5], True)
    ops += [("cx", a2, a0)]
    ops += syndrome_cx3_ops(a0, a1, a2, off + rl[0], off + rl[4], off + rl[1], True)
    ops += syndrome_cx3_ops(a0, a1, a2, off + rl[2], off + rl[3], off + rl[6], True)
    ops += [("cx", a1, a0)]
    ops += syndrome_cx3_ops(a0, a1, a2, off + rl[6], off + rl[5], off + rl[2], True)
    ops += [("h", a1), ("h", a2), ("measure", a0), ("measure", a1), ("measure", a2)]
    return ops


def prep_t_ft_ops():
    """gadgets.mojo steane_prep_t_ft (lines 222-241): |H> encoder, cat-ancilla logical H measurement
    with alternating controls 7 and 8, flagged syndromes on ancillas 7..9, then logical S^dag H."""
    ops = prep_h_nonft_ops()
    ops += [("h", 7), ("cx", 7, 8)]
    for t in range(7):
        ops += controlled_h_ops(7 + (t % 2), t)
    ops += [("cx", 7, 8), ("h", 7), ("measure", 7), ("measure", 8), ("reset", 7), ("reset", 8)]
    ops += flagged_syndromes_ops(0, 7, 8, 9)
    ops += logical_sdg_h_ops(0)
    return ops


# ---------------------------------------------------------------------------
# Output and checks
# ---------------------------------------------------------------------------
def print_row(r):
    print(
        f"{r['name']} locations={r['L']} accept_clean={r['a0']:.12f} "
        f"accepted_by_weight={r['accepted']} harmful_by_weight={r['harmful']} "
        f"order={r['order']} leading_coefficient={r['coeff']:.12f}"
    )


def main():
    log = CheckLog("ft/magic_prep_sign_faults_ref")

    r15 = analyse("15-to-1", rm15_ops(), 5, [], masks("X")[0])
    rnon = analyse("prep_t_nonft", prep_t_nonft_ops(), 7, steane_gens(7), steane_lx(7))
    rft = analyse("prep_t_ft", prep_t_ft_ops(), 10, steane_gens(10), steane_lx(10))

    for r in (r15, rnon, rft):
        print_row(r)

    h = r15["harmful"]
    log.check("15-to-1 has 15 T-type locations", r15["L"] == 15, str(r15["L"]))
    log.check("15-to-1 harmful sets at weights 1 and 2 are 0", h[1] == 0 and h[2] == 0, f"{h[1]} {h[2]}")
    log.check("15-to-1 harmful sets at weight 3 = 35 (Bravyi-Kitaev)", h[3] == 35, str(h[3]))
    log.close("15-to-1 leading coefficient = 35", r15["coeff"], 35.0, 1e-9)

    log.check("prep_t_nonft has 1 location and 1 harmful single fault",
              rnon["L"] == 1 and rnon["harmful"][1] == 1, str(rnon["harmful"]))
    log.close("prep_t_nonft leading coefficient = 1", rnon["coeff"], 1.0, 1e-9)

    # Pinned here so that a change on either side (this script or the Mojo constants) is noticed.
    log.check("prep_t_ft accepted sets by weight = [1, 0, 0, 35]", rft["accepted"] == [1, 0, 0, 35], str(rft["accepted"]))
    log.check("prep_t_ft harmful sets by weight = [0, 0, 0, 35]", rft["harmful"] == [0, 0, 0, 35], str(rft["harmful"]))
    log.check("prep_t_ft suppression order = 3", rft["order"] == 3, str(rft["order"]))
    log.close("prep_t_ft leading coefficient = 35", rft["coeff"], 35.0, 1e-9)
    log.check("prep_t_ft has 15 T-type locations", rft["L"] == 15, str(rft["L"]))

    for r in (r15, rnon, rft):
        log.close(f"{r['name']} fault-free fidelity = 1", r["f0"], 1.0, 1e-9)
        log.check(f"{r['name']} fault-free acceptance > 0", r["a0"] > 0.0, f"a0={r['a0']:.12f}")

    max_disc = max(r["max_disc"] for r in (r15, rnon, rft))
    log.check("overlap and Bloch fidelities agree on every accepted set", max_disc < 1e-9,
              f"max_diff={max_disc:.3e}")

    log.finish()


if __name__ == "__main__":
    main()
