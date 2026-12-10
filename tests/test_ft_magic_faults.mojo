"""Tests for qumo.ft.magic_faults: exact sign-fault enumeration of magic-state preparations.

Independent oracles: the 15-to-1 Reed-Muller protocol written here as its own circuit (15 T-type
gates, no harmful set of 1 or 2 sign faults, 35 harmful triples: Bravyi and Kitaev,
arXiv:quant-ph/0403025), analytic single-gate cases, and the counts of steane_prep_t_ft printed by
the numpy reference examples/ft/magic_prep_sign_faults_ref.py (which does not import QUMO).
"""

from std.math import pi
from std.testing import assert_equal, assert_true, assert_almost_equal

from qumo.ir.circuit import Circuit
from qumo.ft.code import steane_code, identity_code
from qumo.ft.gadgets import steane_prep_t_nonft, steane_prep_t_ft
from qumo.ft.magic_faults import MagicFaultReport, magic_state_sign_faults, non_clifford_locations

# Printed by `bench/.venv/bin/python examples/ft/magic_prep_sign_faults_ref.py` (weights 0..3).
comptime REF_FT_ORDER = 3          # order from the reference output
comptime REF_FT_COEFF = 35.0       # leading_coefficient from the reference output
comptime REF_FT_ACCEPT_CLEAN = 1.0 # accept_clean from the reference output


def _rm15(check: Bool = True) -> Circuit:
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
    if check:
        for i in range(4):
            c.h(1 + i)
            c.measure(1 + i, i)
    return c^


def test_rm15_oracle() raises:
    var r = magic_state_sign_faults(_rm15(), identity_code(1))
    assert_equal(r.non_clifford, 15)
    assert_equal(r.order, 3)
    assert_equal(r.sets_by_weight[3], 455)
    assert_equal(r.harmful_by_weight[1], 0)
    assert_equal(r.harmful_by_weight[2], 0)
    assert_equal(r.harmful_by_weight[3], 35)
    assert_equal(r.accepted_by_weight[1], 0)
    assert_equal(r.accepted_by_weight[2], 0)
    assert_equal(r.accepted_by_weight[3], 35)
    assert_almost_equal(r.accept_clean, 1.0, atol=1e-9)
    assert_almost_equal(r.leading_coefficient, 35.0, atol=1e-9)


def test_rm15_without_checks() raises:
    """Negative control: without the X checks every single sign fault reaches the output (Z on
    qubit 0); two faults cancel on qubit 0. Order 1, 15 harmful singles, coefficient 15."""
    var r = magic_state_sign_faults(_rm15(False), identity_code(1), pi / 4, 2)
    assert_equal(r.order, 1)
    assert_equal(r.harmful_by_weight[1], 15)
    assert_equal(r.harmful_by_weight[2], 0)
    assert_almost_equal(r.leading_coefficient, 15.0, atol=1e-9)


def test_single_gates() raises:
    var c = Circuit(1)
    c.h(0)
    c.rz(pi / 4, 0)
    var r = magic_state_sign_faults(c, identity_code(1))
    assert_equal(r.non_clifford, 1)
    assert_equal(r.order, 1)
    assert_almost_equal(r.leading_coefficient, 1.0, atol=1e-9)
    # T^dag target, and rz(+-pi/2) are Clifford: not locations
    var d = Circuit(1)
    d.h(0)
    d.tdg(0)
    d.rz(pi / 2, 0)
    d.rz(-pi / 2, 0)
    var rd = magic_state_sign_faults(d, identity_code(1), -pi / 4)
    assert_equal(rd.non_clifford, 1)
    assert_equal(rd.order, 1)
    assert_almost_equal(rd.leading_coefficient, 1.0, atol=1e-9)
    assert_equal(len(non_clifford_locations(d)), 1)
    assert_equal(non_clifford_locations(d)[0], 1)


def test_no_t_gate() raises:
    """A Clifford-only preparation (S|+> = Rz(pi/2)|+>) has no location: order 0 means no harmful set
    up to max_weight (not order zero), and the leading coefficient is 0."""
    var c = Circuit(1)
    c.h(0)
    c.s(0)
    var r = magic_state_sign_faults(c, identity_code(1), pi / 2)
    assert_equal(r.non_clifford, 0)
    assert_equal(r.order, 0)
    assert_almost_equal(r.leading_coefficient, 0.0, atol=1e-9)


def test_half_acceptance() raises:
    """Analytic: qubit 1 is |+> and is measured on 0, so the accept branch keeps amplitude 1/sqrt2
    on |0>: A(0) = 1/2. Qubit 0 is T|+>, the target. The only location is the T; Z after it gives
    the orthogonal state (F = 0), with accepted weight 1/2, so the coefficient is (1/2 * 1)/(1/2) = 1."""
    var c = Circuit(2, 1, "half")
    c.h(0)
    c.t(0)
    c.h(1)
    c.measure(1, 0)
    var r = magic_state_sign_faults(c, identity_code(1))
    assert_equal(r.non_clifford, 1)
    assert_almost_equal(r.accept_clean, 0.5, atol=1e-9)
    assert_equal(r.order, 1)
    assert_equal(r.harmful_by_weight[1], 1)
    assert_almost_equal(r.leading_coefficient, 1.0, atol=1e-9)


def test_partial_infidelity() raises:
    """Analytic: Z after T gives infidelity 1. RX(pi/4) and RX(-pi/4) cancel, so an X after either
    one gives the state X T|+> with Bloch vector (cos pi/4, -sin pi/4, 0), fidelity cos^2(pi/4) = 1/2,
    infidelity 1/2 each. The sum is 1 + 1/2 + 1/2 = 2 and acceptance is 1 (no measurements)."""
    var c = Circuit(1, 0, "partial")
    c.h(0)
    c.t(0)
    c.rx(pi / 4, 0)
    c.rx(-pi / 4, 0)
    var r = magic_state_sign_faults(c, identity_code(1))
    assert_equal(r.non_clifford, 3)
    assert_almost_equal(r.accept_clean, 1.0, atol=1e-9)
    assert_equal(r.order, 1)
    assert_equal(r.harmful_by_weight[1], 3)
    assert_almost_equal(r.leading_coefficient, 2.0, atol=1e-9)


def test_steane_nonft() raises:
    var r = magic_state_sign_faults(steane_prep_t_nonft(), steane_code())
    assert_equal(r.non_clifford, 1)
    assert_equal(r.order, 1)
    assert_equal(r.harmful_by_weight[1], 1)
    assert_almost_equal(r.leading_coefficient, 1.0, atol=1e-9)


def test_steane_ft() raises:
    var r = magic_state_sign_faults(steane_prep_t_ft(), steane_code())
    assert_equal(r.non_clifford, 15)
    var acc: List[Int] = [1, 0, 0, 35]   # accepted_by_weight from the reference output
    var harm: List[Int] = [0, 0, 0, 35]  # harmful_by_weight from the reference output
    for w in range(4):
        assert_equal(r.accepted_by_weight[w], acc[w])
        assert_equal(r.harmful_by_weight[w], harm[w])
    assert_equal(r.order, REF_FT_ORDER)
    assert_almost_equal(r.leading_coefficient, REF_FT_COEFF, atol=1e-9)
    assert_almost_equal(r.accept_clean, REF_FT_ACCEPT_CLEAN, atol=1e-9)


def test_consistent_with_theorem_3() raises:
    """Consistency only: the two library gadgets do not contradict Theorem 3 of arXiv:2612.10263 (order 3 needs >= 15 T-type gates; order 2 needs >= 9, prior work cited there). Two fixed circuits cannot test the theorem."""
    var rs = List[MagicFaultReport]()
    rs.append(magic_state_sign_faults(steane_prep_t_nonft(), steane_code()))
    rs.append(magic_state_sign_faults(steane_prep_t_ft(), steane_code()))
    for r in rs:
        if r.order >= 3:
            assert_true(r.non_clifford >= 15)
        if r.order >= 2:
            assert_true(r.non_clifford >= 9)


def _raises(c: Circuit, k: Int = 1, theta: Float64 = pi / 4, max_weight: Int = 3, max_sets: Int = 200_000) -> String:
    try:
        _ = magic_state_sign_faults(c, identity_code(k), theta, max_weight, max_sets)
    except e:
        return String(e)
    return String("")


def test_errors() raises:
    var a = Circuit(1)          # unsupported angle
    a.h(0)
    a.ry(0.3, 0)
    assert_true(_raises(a).startswith("QM-E743"), _raises(a))
    var b = Circuit(2)          # k != 1
    b.h(0)
    b.t(0)
    assert_true(_raises(b, 2).startswith("QM-E743"))
    var c = Circuit(1, 1)       # conditioned gate
    c.h(0)
    c.t(0)
    c.c_if(0, 1)
    assert_true(_raises(c).startswith("QM-E743"))
    assert_true(_raises(_rm15(), 1, pi / 4, 3, 100).startswith("QM-E743"))  # 575 sets > 100
    var d = Circuit(1)
    d.h(0)
    d.t(0)
    assert_true(_raises(d, 1, -pi / 4).startswith("QM-E743"))  # fault-free output is not the target
    assert_true(_raises(d, 1, pi / 4, 0).startswith("QM-E743"))  # max_weight < 1


def main() raises:
    test_rm15_oracle()
    test_rm15_without_checks()
    test_single_gates()
    test_no_t_gate()
    test_half_acceptance()
    test_partial_infidelity()
    test_steane_nonft()
    test_steane_ft()
    test_consistent_with_theorem_3()
    test_errors()
    print("test_ft_magic_faults OK")
