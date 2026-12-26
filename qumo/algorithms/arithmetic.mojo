"""Reversible integer adders: b := a + b on little-endian registers.

| Adder | ancillas | Toffoli-type gates (no carry out) | origin |
|---|---|---|---|
| `append_cuccaro_adder` | 1 clean (the incoming carry) | 2(n-1) Toffolis | Cuccaro et al. quant-ph/0410184 |
| `append_gidney_adder` | n-1 clean | n-1 temporary ANDs, 4 T each | Gidney arXiv:1709.06648 |

Both leave `a` unchanged, return every ancilla to |0>, and add exactly: basis
states map to basis states with phase 1. Subtraction b := b - a is the
`inverse()` of a unitary adder (`cuccaro_adder(n).inverse()`).

`append_gidney_adder` erases each AND by an X measurement and a conditioned CZ,
which costs no T gate but makes the circuit dynamic (no `inverse()`, no
`controlled()`). With `clbit = -1` it erases them unitarily instead: 8 T per AND.

Error code: QM-E802 (register sizes, repeated or negative qubits).
"""

from qumo.ir.circuit import Circuit


def _check_registers(a: List[Int], b: List[Int], ancillas: List[Int], needed: Int, carry_out: Int, what: String) raises:
    if len(a) == 0 or len(a) != len(b):
        raise Error("QM-E802: " + what + " needs two registers of the same size n >= 1, got " + String(len(a))
                    + " and " + String(len(b)) + " qubits. Hint: pad the shorter one with qubits in |0>.")
    if len(ancillas) < needed:
        raise Error("QM-E802: " + what + " on " + String(len(a)) + " bits needs " + String(needed)
                    + " clean ancillas, got " + String(len(ancillas)) + ". Hint: pass more qubits in |0>.")
    var all = a.copy()
    all.extend(b.copy())
    for i in range(needed):
        all.append(ancillas[i])
    if carry_out != -1:
        all.append(carry_out)
    for i in range(len(all)):
        if all[i] < 0:
            raise Error("QM-E802: " + what + " got the negative qubit index " + String(all[i]) + ". Hint: qubits are numbered from 0.")
        for j in range(i):
            if all[i] == all[j]:
                raise Error("QM-E802: " + what + " uses qubit " + String(all[i])
                            + " twice. Hint: a, b, the ancillas and carry_out must be disjoint.")


# ---------------------------------------------------------------------------
# Cuccaro, Draper, Kutin, Moulton: ripple carry with one ancilla
# ---------------------------------------------------------------------------
def append_cuccaro_adder(mut c: Circuit, a: List[Int], b: List[Int], carry_in: Int, carry_out: Int = -1) raises:
    """b := a + b + carry_in mod 2^n; `carry_out` (optional) is XORed with the final carry.

    a[i], b[i] = bit i. `carry_in` is a real input bit: leave it in |0> for a
    plain sum. Its value is restored. Toffolis: 2(n-1), or 2n with `carry_out`.
    """
    _check_registers(a, b, [carry_in], 1, carry_out, "append_cuccaro_adder")
    var n = len(a)
    # MAJ ripples the carry upwards: a[i] ends up holding carry i+1
    var ripple = n if carry_out >= 0 else n - 1
    for i in range(ripple):
        var low = carry_in if i == 0 else a[i - 1]
        c.cx(a[i], b[i])
        c.cx(a[i], low)
        c.ccx(low, b[i], a[i])
    if carry_out >= 0:
        c.cx(a[n - 1], carry_out)
    else:  # the top bit needs its sum only, not its carry
        c.cx(a[n - 1], b[n - 1])
        c.cx(carry_in if n == 1 else a[n - 2], b[n - 1])
    # UMA undoes each carry and writes the sum bit
    var i = ripple - 1
    while i >= 0:
        var low = carry_in if i == 0 else a[i - 1]
        c.ccx(low, b[i], a[i])
        c.cx(a[i], low)
        c.cx(low, b[i])
        i -= 1


def cuccaro_adder(n: Int, carry_out: Bool = False) raises -> Circuit:
    """Cuccaro adder on a = 0..n-1, b = n..2n-1, carry in 2n, optional carry out 2n+1."""
    _check_width(n, "cuccaro_adder")
    var c = Circuit(2 * n + 1 + Int(carry_out), 0, "cuccaro_adder_" + String(n))
    append_cuccaro_adder(c, _register(0, n), _register(n, n), 2 * n, 2 * n + 1 if carry_out else -1)
    return c^


# ---------------------------------------------------------------------------
# Gidney: temporary logical ANDs
# ---------------------------------------------------------------------------
def _append_and(mut c: Circuit, a: Int, b: Int, t: Int):
    """t := a AND b for t in |0>, with 4 T gates (Gidney arXiv:1709.06648)."""
    c.h(t)
    c.t(t)
    c.cx(a, t)
    c.cx(b, t)
    c.cx(t, a)
    c.cx(t, b)
    c.tdg(a)
    c.tdg(b)
    c.t(t)
    c.cx(t, a)
    c.cx(t, b)
    c.h(t)
    c.s(t)


def _append_and_inverse(mut c: Circuit, a: Int, b: Int, t: Int):
    c.sdg(t)
    c.h(t)
    c.cx(t, b)
    c.cx(t, a)
    c.tdg(t)
    c.t(b)
    c.t(a)
    c.cx(t, b)
    c.cx(t, a)
    c.cx(b, t)
    c.cx(a, t)
    c.tdg(t)
    c.h(t)


def _append_erase_and(mut c: Circuit, a: Int, b: Int, t: Int, clbit: Int):
    """Return t = a AND b to |0>: measured (no T gate) when clbit >= 0."""
    if clbit < 0:
        _append_and_inverse(c, a, b, t)
        return
    c.h(t)
    c.measure(t, clbit)
    c.cz(a, b)  # outcome 1 leaves the phase (-1)^(a b)
    c.c_if(clbit, 1)
    c.x(t)
    c.c_if(clbit, 1)


def append_gidney_adder(mut c: Circuit, a: List[Int], b: List[Int], ancillas: List[Int], clbit: Int = -1, carry_out: Int = -1) raises:
    """b := a + b mod 2^n with n-1 clean ancillas; `carry_out` (optional, clean) receives the carry.

    a[i], b[i] = bit i. `clbit >= 0`: ANDs are erased by measurement, reusing that
    one classical bit, 4(n-1) T in total; `clbit = -1`: unitary, 8(n-1) T.
    `carry_out` adds one AND that stays (4 T) and must start in |0>.
    """
    var n = len(a)
    _check_registers(a, b, ancillas, max(n - 1, 0), carry_out, "append_gidney_adder")
    if clbit < -1:
        raise Error("QM-E802: append_gidney_adder got clbit " + String(clbit) + ". Hint: pass a classical bit >= 0, or -1 for the unitary form.")
    # ancillas[i] holds the carry into bit i+1
    for i in range(n - 1):
        if i > 0:
            c.cx(ancillas[i - 1], a[i])
            c.cx(ancillas[i - 1], b[i])
        _append_and(c, a[i], b[i], ancillas[i])
        if i > 0:
            c.cx(ancillas[i - 1], ancillas[i])
    var top = n - 1
    if carry_out >= 0:
        if top > 0:
            c.cx(ancillas[top - 1], a[top])
            c.cx(ancillas[top - 1], b[top])
        _append_and(c, a[top], b[top], carry_out)
        if top > 0:
            c.cx(ancillas[top - 1], carry_out)
            c.cx(ancillas[top - 1], a[top])
    elif top > 0:
        c.cx(ancillas[top - 1], b[top])
    var i = n - 2
    while i >= 0:
        if i > 0:
            c.cx(ancillas[i - 1], ancillas[i])
        _append_erase_and(c, a[i], b[i], ancillas[i], clbit)
        if i > 0:
            c.cx(ancillas[i - 1], a[i])
        i -= 1
    for j in range(n):
        c.cx(a[j], b[j])


def gidney_adder(n: Int, measured: Bool = True, carry_out: Bool = False) raises -> Circuit:
    """Gidney adder on a = 0..n-1, b = n..2n-1, ancillas 2n..3n-2, optional carry out 3n-1."""
    _check_width(n, "gidney_adder")
    var uses_clbit = measured and n > 1
    var c = Circuit(3 * n - 1 + Int(carry_out), Int(uses_clbit), "gidney_adder_" + String(n))
    append_gidney_adder(c, _register(0, n), _register(n, n), _register(2 * n, n - 1),
                        0 if uses_clbit else -1, 3 * n - 1 if carry_out else -1)
    return c^


def _check_width(n: Int, what: String) raises:
    if n < 1:
        raise Error("QM-E802: " + what + " needs n >= 1 bits, got " + String(n) + ". Hint: n is the size of each register.")


def _register(start: Int, n: Int) -> List[Int]:
    var out = List[Int](capacity=n)
    for i in range(n):
        out.append(start + i)
    return out^
