"""Choosing two of four stocks with QAOA: the portfolio script of the web demo.

The figures are illustrative, not market data: the demo has no market-data tool, and Anthropic is not
listed on a stock exchange, so it has no share price. The point is the method: write the choice as an
energy, let a quantum circuit favour low energies, and check the answer by trying every choice.

Score of a portfolio (equal weights w): expected return minus risk aversion times variance,
    score(x) = mu . w - RISK_AVERSION * w^T Sigma w,   w = x / BUDGET,
and the circuit minimises cost(x) = -score(x) + PENALTY * (sum(x) - BUDGET)^2, where x_i = 1 picks
stock i. With x_i = (1 - Z_i) / 2 the cost is a sum of Z and ZZ terms (`hamiltonian`), and qubit i
is stock i: the rightmost bit of a measured bitstring is the first stock.
"""

from __future__ import annotations

import itertools
import math

HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'

NAMES = ("Microsoft", "Google", "Amazon", "Anthropic")
# Illustrative yearly figures, in percent. Not forecasts and not market data.
RETURNS = (12.0, 14.0, 16.0, 30.0)
VOLATILITY = (25.0, 28.0, 32.0, 60.0)
CORRELATION = ((1.00, 0.70, 0.65, 0.10),
               (0.70, 1.00, 0.65, 0.35),
               (0.65, 0.65, 1.00, 0.45),
               (0.10, 0.35, 0.45, 1.00))
BUDGET = 2
RISK_AVERSION = 1.0  # per percent: variance is in percent squared, divided by 100
PENALTY = 4.0
N = len(NAMES)
# QAOA depth 2. The angles come from a search done before the demo, on a classical simulation of this
# circuit, for the largest chance of measuring the best portfolio.
GAMMAS = (1.0088, -0.8142)
BETAS = (0.6997, -0.5552)


def _covariance(i: int, j: int) -> float:
    """In percent squared, divided by 100 so that it is in the same units as the returns."""
    return VOLATILITY[i] * VOLATILITY[j] * CORRELATION[i][j] / 100


def stats(picks: tuple[int, ...]) -> tuple[float, float, float]:
    """Expected return, volatility (both in %) and score of an equal-weight portfolio of `picks`."""
    w = 1 / len(picks)
    ret = sum(RETURNS[i] * w for i in picks)
    var = sum(_covariance(i, j) * w * w for i in picks for j in picks)
    return ret, math.sqrt(100 * var), ret - RISK_AVERSION * var


def cost(bits: tuple[int, ...]) -> float:
    """The energy of a selection, bits[i] = 1 for stock i, including the budget penalty."""
    w = [b / BUDGET for b in bits]
    ret = sum(RETURNS[i] * w[i] for i in range(N))
    var = sum(_covariance(i, j) * w[i] * w[j] for i in range(N) for j in range(N))
    return -(ret - RISK_AVERSION * var) + PENALTY * (sum(bits) - BUDGET) ** 2


def _bits(k: int) -> tuple[int, ...]:
    return tuple(k >> i & 1 for i in range(N))


def _coefficients() -> tuple[float, dict[int, float], dict[tuple[int, int], float]]:
    """The cost as constant + sum c_i Z_i + sum c_ij Z_i Z_j, by projecting it on each Pauli term."""
    costs = [cost(_bits(k)) for k in range(2 ** N)]
    z = lambda k, i: 1 - 2 * (k >> i & 1)  # noqa: E731
    size = 2 ** N
    const = sum(costs) / size
    single = {i: sum(c * z(k, i) for k, c in enumerate(costs)) / size for i in range(N)}
    pair = {(i, j): sum(c * z(k, i) * z(k, j) for k, c in enumerate(costs)) / size
            for i, j in itertools.combinations(range(N), 2)}
    return const, single, pair


CONST, SINGLE, PAIR = _coefficients()


def hamiltonian() -> str:
    """The cost as a Pauli sum in QUMO's syntax, e.g. '0.5*Z0 Z1 - 1.2*Z0 + 0.3'."""
    terms = [(c, f"Z{i}") for i, c in SINGLE.items()] + [(c, f"Z{i} Z{j}") for (i, j), c in PAIR.items()]
    text = f"{CONST:.6f}"
    for c, op in terms:
        text += f" {'-' if c < 0 else '+'} {abs(c):.6f}*{op}"
    return text


def circuit(measure: bool = True) -> str:
    """QAOA of depth 2: a phase for the cost, then a mixer, twice. A ZZ phase is CX, RZ, CX."""
    lines = [f"qubit[{N}] q;", f"bit[{N}] c;", "// every selection equally likely"]
    lines += [f"h q[{i}];" for i in range(N)]
    for layer, (gamma, beta) in enumerate(zip(GAMMAS, BETAS), start=1):
        lines.append(f"// layer {layer}: phase by cost, gamma = {gamma}")
        lines += [f"rz({2 * gamma * c:.6f}) q[{i}];" for i, c in SINGLE.items()]
        for (i, j), c in PAIR.items():
            lines += [f"cx q[{i}], q[{j}];", f"rz({2 * gamma * c:.6f}) q[{j}];", f"cx q[{i}], q[{j}];"]
        lines.append(f"// layer {layer}: mixer, beta = {beta}")
        lines += [f"rx({2 * beta:.6f}) q[{i}];" for i in range(N)]
    if measure:
        lines.append("c = measure q;")
    return HEAD + "\n".join(lines) + "\n"


PORTFOLIO = circuit()


def label(bitstring: str) -> str:
    """'1001' -> 'Microsoft + Anthropic'. The rightmost bit is qubit 0."""
    picks = [NAMES[i] for i, b in enumerate(reversed(bitstring)) if b == "1"]
    return " + ".join(picks) if picks else "nothing"


def ranking() -> list[dict]:
    """Every portfolio of BUDGET stocks, best score first: the check by trying every choice."""
    rows = []
    for picks in itertools.combinations(range(N), BUDGET):
        ret, vol, score = stats(picks)
        bitstring = "".join("1" if i in picks else "0" for i in reversed(range(N)))
        rows.append({"bits": bitstring, "name": label(bitstring), "return": ret, "volatility": vol, "score": score})
    return sorted(rows, key=lambda r: -r["score"])


BEST = ranking()[0]


def table() -> str:
    """The six portfolios as a Markdown table."""
    lines = ["| Portfolio | Bits | Return | Risk (volatility) | Score |", "|---|---|--:|--:|--:|"]
    lines += [f"| {'**' + r['name'] + '**' if r is BEST or r['bits'] == BEST['bits'] else r['name']} | `{r['bits']}` "
              f"| {r['return']:.1f}% | {r['volatility']:.1f}% | {r['score']:.2f} |" for r in ranking()]
    return "\n".join(lines)


def inputs() -> str:
    """The figures the script uses, as a Markdown table."""
    lines = ["| Stock | Return | Volatility |", "|---|--:|--:|"]
    lines += [f"| {n} | {r:.0f}% | {v:.0f}% |" for n, r, v in zip(NAMES, RETURNS, VOLATILITY)]
    return "\n".join(lines)


def run_report(counts: dict[str, int]) -> str:
    """The portfolio section of the result explanation, computed from one run's counts."""
    total = sum(counts.values())
    valid = {bits: n for bits, n in counts.items() if bits.count("1") == BUDGET}
    scores = {r["bits"]: r["score"] for r in ranking()}
    found = max(valid, key=lambda bits: scores[bits]) if valid else None
    top = sorted(counts, key=lambda bits: -counts[bits])[:5]
    lines = [f"## Portfolio: what this run picked", ""]
    lines.append(f"**{100 * counts.get(BEST['bits'], 0) / total:.1f}% of the shots** are the best portfolio, "
                 f"{BEST['name']} (`{BEST['bits']}`). Picking one of the six pairs at random gives 16.7%; a perfect run of "
                 f"this depth-2 circuit gives about 60%. {100 * sum(valid.values()) / total:.1f}% of the shots keep "
                 f"to the budget of {BUDGET} stocks.")
    if found:
        lines += [""]
        lines.append(f"Scoring every sampled portfolio that keeps the budget, the best is **{label(found)}**"
                     + (": the right answer." if found == BEST["bits"] else ", not the best one: more shots would help."))
    lines += ["", "| Outcome | Portfolio | Shots |", "|---|---|--:|"]
    lines += [f"| `{bits}` | {label(bits)}{'' if bits.count('1') == BUDGET else ' (breaks the budget)'} "
              f"| {100 * counts[bits] / total:.1f}% |" for bits in top]
    lines += ["", "Illustrative figures, not market data and not investment advice."]
    return "\n".join(lines)
