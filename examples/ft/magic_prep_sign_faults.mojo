"""Exact sign-fault enumeration of magic-state preparations: suppression order and harmful sets.

Reproduces: Gao, Yuan, Yao - Tight Bounds for Magic T-State Preparation (input-noise model of Theorem 3, applied to three circuits; none of the paper's theorems is re-proved)
Source: https://arxiv.org/abs/2612.10263
Framework: QUMO - https://github.com/ANFAIA/QUMO

After every T-type gate the Pauli along its rotation axis is inserted (Z after T, TDG and RZ/P by an odd multiple of pi/4; Y after RY), each fault set is run on the state vector with every measurement post-selected on 0, and the final projection onto the code is ideal. Theorem 3 of the paper states that suppression order 3 against independently noisy T inputs needs 15 of them (its lower bound is computer-assisted); the order-2 threshold of 9 is prior work the paper cites; the count of 35 harmful triples is Theorem 1's statement for the paper's circuit class C and, for the 15-to-1 protocol, the textbook value. magic_state_sign_faults enumerates every set of 1 to 3 sign faults on a state vector for three circuits: the 15-to-1 Reed-Muller protocol written here as its own circuit, QUMO's steane_prep_t_nonft and steane_prep_t_ft. The 15-to-1 counts are checked against the textbook values (Bravyi and Kitaev, arXiv:quant-ph/0403025: 35 p^3), the one-gate preparation against the analytic value, and steane_prep_t_ft against the independent numpy reference examples/ft/magic_prep_sign_faults_ref.py, which does not import QUMO.

Not checked: the class-C thresholds (1, 14, 15) and coefficients B of Theorems 1 and 2 (QUMO's gadget is not in class C: it uses H, S, CZ and a cat ancilla), the circuit-level order (Clifford, preparation, readout and idle faults are not modelled), and the paper's computer-assisted proofs.

Checks: the 15-to-1 counts (15 locations, no harmful single or double fault, 35 harmful triples, order 3, coefficient 35), the one-gate preparation (order 1, coefficient 1), and the steane_prep_t_ft counts (15 locations, accepted and harmful sets by weight, order, coefficient, fault-free acceptance) against the values printed by the numpy reference, and that these circuits are consistent with Theorem 3 (order 3 is reached only with 15 T-type gates; this does not test the theorem).

Run: .venv/bin/mojo run -I . examples/ft/magic_prep_sign_faults.mojo
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 120, "requires": [], "args": []}
"""

from qumo.ir.circuit import Circuit
from qumo.ft.code import steane_code, identity_code
from qumo.ft.gadgets import steane_prep_t_nonft, steane_prep_t_ft
from qumo.ft.magic_faults import MagicFaultReport, magic_state_sign_faults
from qumo.testing.checks import CheckLog

# Printed by examples/ft/magic_prep_sign_faults_ref.py (numpy, no QUMO), for steane_prep_t_ft.
comptime REF_FT_ORDER = 3
comptime REF_FT_COEFF = 35.0
comptime REF_FT_ACCEPT_CLEAN = 1.0


def _rm15() -> Circuit:
    """15-to-1: qubit 0 output, qubits 1..4 checks, all in |+>; TDG on each parity u.a xor o
    (u in F2^4 minus 0): the phases sum to T on o and the identity on a. Checks read + in X."""
    var c = Circuit(5, 4, "rm15")
    for q in range(5):
        c.h(q)
    for u in range(1, 16):
        for i in range(4):
            if ((u >> i) & 1) == 1:
                c.cx(1 + i, 0)
        c.tdg(0)
        for i in range(4):
            if ((u >> i) & 1) == 1:
                c.cx(1 + i, 0)
    for i in range(4):
        c.h(1 + i)
        c.measure(1 + i, i)
    return c^


def _list(xs: List[Int]) -> String:
    var s = String("[")
    for i in range(len(xs)):
        s += ("" if i == 0 else ", ") + String(xs[i])
    return s + "]"


def _table(name: String, r: MagicFaultReport) raises:
    print(name, ":", r)
    for k in range(r.max_weight + 1):
        print("  w=" + String(k) + " sets=" + String(r.sets_by_weight[k])
              + " accepted=" + String(r.accepted_by_weight[k])
              + " harmful=" + String(r.harmful_by_weight[k]))
    print(r.to_json())


def main() raises:
    var log = CheckLog("ft/magic_prep_sign_faults")
    # Printed by examples/ft/magic_prep_sign_faults_ref.py (weights 0..3).
    var ref_acc: List[Int] = [1, 0, 0, 35]
    var ref_harm: List[Int] = [0, 0, 0, 35]

    # 15-to-1: textbook values (Bravyi and Kitaev)
    var r15 = magic_state_sign_faults(_rm15(), identity_code(1))
    _table("15-to-1 Reed-Muller protocol", r15)
    var h = r15.harmful_by_weight.copy()
    _ = log.check("15-to-1 has 15 T-type locations", r15.non_clifford == 15, String(r15.non_clifford))
    _ = log.check("15-to-1 no harmful set of 1 or 2 sign faults", h[1] == 0 and h[2] == 0)
    _ = log.check("15-to-1 harmful triples = 35 (Bravyi-Kitaev)", h[3] == 35, String(h[3]))
    _ = log.check("15-to-1 suppression order = 3", r15.order == 3)
    _ = log.close("15-to-1 leading coefficient = 35", r15.leading_coefficient, 35.0, 1e-9)

    # one-gate preparation: analytic value
    var rn = magic_state_sign_faults(steane_prep_t_nonft(), steane_code())
    _table("steane_prep_t_nonft", rn)
    _ = log.check("prep_t_nonft has 1 location and order 1", rn.non_clifford == 1 and rn.order == 1)
    _ = log.close("prep_t_nonft leading coefficient = 1", rn.leading_coefficient, 1.0, 1e-9)

    # QUMO's flag-verified gadget: the numpy reference is the source of the counts
    var rf = magic_state_sign_faults(steane_prep_t_ft(), steane_code())
    _table("steane_prep_t_ft", rf)
    _ = log.check("prep_t_ft has 15 T-type locations", rf.non_clifford == 15, String(rf.non_clifford))
    var acc_got = List[Int]()
    var harm_got = List[Int]()
    for w in range(4):
        acc_got.append(rf.accepted_by_weight[w])
        harm_got.append(rf.harmful_by_weight[w])
    _ = log.check("prep_t_ft accepted sets by weight match the numpy reference", acc_got == ref_acc, _list(acc_got))
    _ = log.check("prep_t_ft harmful sets by weight match the numpy reference", harm_got == ref_harm, _list(harm_got))
    _ = log.check("prep_t_ft suppression order matches the numpy reference", rf.order == REF_FT_ORDER, String(rf.order))
    _ = log.close("prep_t_ft leading coefficient matches the numpy reference", rf.leading_coefficient, REF_FT_COEFF, 1e-9)
    _ = log.close("prep_t_ft fault-free acceptance matches the numpy reference", rf.accept_clean, REF_FT_ACCEPT_CLEAN, 1e-9)

    # consistency with Theorem 3 (this does not test the theorem)
    _ = log.check("consistent with Theorem 3: order 3 here has 15 T-type gates",
                  (rn.order < 3 or rn.non_clifford >= 15) and (rf.order < 3 or rf.non_clifford >= 15))

    log.finish()
