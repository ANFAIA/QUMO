#!/usr/bin/env python3
"""Write the random inputs of ../quantum_reservoir.mojo (NumPy only; not run by the example).

Source: https://qilimanjaro.tech/simulating-a-quantum-reservoir-with-qilisdk/

The article draws both its couplings and its NARMA input stream from
numpy.random.default_rng(seed). QUMO has its own generator, so these draws are
committed to reproduce the article's numbers: five input streams U(0, 0.5) of
1500 steps (seeds 0..4) as CSV columns, and the ten couplings of seed 0 printed
for the constants in the example.

    bench/.venv/bin/python examples/qml/reference/quantum_reservoir_data.py
"""

from itertools import combinations
from pathlib import Path

import numpy as np

SEEDS, STEPS, J_S = 5, 1500, 1.0

u = np.column_stack([np.random.default_rng(s).uniform(0.0, 0.5, size=STEPS) for s in range(SEEDS)])
out = Path(__file__).resolve().parent.parent / "data" / "quantum_reservoir_inputs.csv"
with out.open("w") as f:
    f.write(",".join(f"u_seed{s}" for s in range(SEEDS)) + "\n")
    for row in u:
        f.write(",".join(repr(float(x)) for x in row) + "\n")

rng = np.random.default_rng(seed=0)
for i, j in combinations(range(5), 2):
    print(f"J{i}{j} = {float(rng.uniform(-J_S / 2, J_S / 2))!r}")
