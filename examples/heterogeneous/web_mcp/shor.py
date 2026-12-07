"""Shor's algorithm for N = 15 with a = 7: the circuit, and the classical step that gives the factors.

Quantum part (order finding, 8 qubits): 4 counting qubits control multiplications of the work register
by a^(2^k) mod 15, then an inverse Fourier transform. Those multipliers are 7, 4, 1 and 1, found by
repeated squaring on a normal computer, as in the full algorithm; multiplying by 1 needs no gates.
The gates that multiply by 7 and by 4 are written by hand and work only for 15: a general Shor
needs modular arithmetic circuits, which are far larger.

Classical part: a measured m estimates the phase m/16 = s/r. Continued fractions give a candidate
order r; if r is even and passes the tests below, gcd(a^(r/2) ± 1, N) are the factors.
"""

from __future__ import annotations

from fractions import Fraction
from math import gcd

N, A, COUNTING = 15, 7, 4

_HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'


def multiply(a: int, control: str, work: str = "w") -> list[str]:
    """Controlled multiplication by `a` modulo 15 of a 4-qubit register (values 1..14), a in {1, 4, 7}."""
    if a == 1:
        return []
    if a == 4:
        return [f"cswap {control}, {work}[1], {work}[3];", f"cswap {control}, {work}[0], {work}[2];"]
    if a == 7:  # rotate the bits, then flip all four
        return ([f"cswap {control}, {work}[{i}], {work}[{i + 1}];" for i in range(3)]
                + [f"cx {control}, {work}[{i}];" for i in range(4)])
    raise ValueError(f"no circuit for multiplication by {a}")


def _inverse_qft(register: str, n: int) -> list[str]:
    ops = [f"swap {register}[{i}], {register}[{n - 1 - i}];" for i in range(n // 2)]
    for j in range(n):
        ops += [f"cp(-pi/{2 ** (j - k)}) {register}[{k}], {register}[{j}];" for k in range(j)]
        ops.append(f"h {register}[{j}];")
    return ops


def circuit() -> str:
    lines = [f"qubit[{COUNTING}] k;", "qubit[4] w;", f"bit[{COUNTING}] c;", "// work register starts at 1", "x w[0];",
             "// every exponent at once"] + [f"h k[{i}];" for i in range(COUNTING)]
    for j in range(COUNTING):
        factor = pow(A, 2 ** j, N)
        lines.append(f"// k[{j}]: multiply by {A}^{2 ** j} mod {N} = {factor}")
        lines += multiply(factor, f"k[{j}]")
    lines += ["// inverse Fourier transform"] + _inverse_qft("k", COUNTING) + ["c = measure k;"]
    return _HEAD + "\n".join(lines) + "\n"


SHOR = circuit()


def read_outcome(m: int) -> dict:
    """The classical step for one measured value."""
    phase = Fraction(m, 2 ** COUNTING)
    best = phase.limit_denominator(N - 1)
    r = best.denominator
    out = {"m": m, "phase": f"{m}/{2 ** COUNTING}", "fraction": f"{best.numerator}/{r}", "r": r, "factors": None}
    if m == 0:
        out["why"] = "phase 0 says nothing about r"
    elif pow(A, r, N) != 1:
        out["why"] = f"{A}^{r} mod {N} is not 1, so {r} is not the order"
    elif r % 2:
        out["why"] = "r is odd"
    elif pow(A, r // 2, N) == N - 1:
        out["why"] = "a^(r/2) = -1 mod N"
    else:
        half = pow(A, r // 2)
        factors = sorted({gcd(half - 1, N), gcd(half + 1, N)})
        if all(1 < f < N for f in factors):
            out["factors"], out["why"] = factors, f"gcd({half} ± 1, {N})"
        else:
            out["why"] = "only trivial factors"
    return out


def success_share(counts: dict[str, int]) -> float:
    """The share of shots whose single outcome yields the factors."""
    good = sum(n for bits, n in counts.items() if read_outcome(int(bits, 2))["factors"])
    return good / sum(counts.values())


# What a source of uniformly random 4-bit values would score: the bar a run has to clear.
RANDOM_SHARE = sum(bool(read_outcome(m)["factors"]) for m in range(2 ** COUNTING)) / 2 ** COUNTING


def table(outcomes: list[tuple[str, str]]) -> str:
    """Markdown: each (bitstring, share) with what the classical step makes of it."""
    lines = ["| Measured | Share | Phase ≈ s/r | Order r | Result |", "|---|--:|---|--:|---|"]
    for bits, share in outcomes:
        read = read_outcome(int(bits, 2))
        result = (f"**{N} = {read['factors'][0]} × {read['factors'][1]}**" if read["factors"]
                  else f"fails: {read['why']}")
        lines.append(f"| `{bits}` | {share} | {read['phase']} ≈ {read['fraction']} | {read['r']} | {result} |")
    return "\n".join(lines)


def run_report(counts: dict[str, int]) -> str:
    """The Shor section of the result explanation, computed from one run's counts."""
    total = sum(counts.values())
    top = sorted(counts, key=lambda bits: -counts[bits])[:5]
    return "\n".join([
        f"## Shor: the factors of {N} from this run",
        "",
        f"**{100 * success_share(counts):.1f}% of the shots** give the factors on their own. A perfect machine "
        f"gives about 50%, and random numbers would give {100 * RANDOM_SHARE:.1f}%. One good shot is enough: "
        "the factors are checked by multiplying them.",
        "",
        table([(bits, f"{100 * counts[bits] / total:.1f}%") for bits in top]),
    ])
