#!/usr/bin/env python3
"""PyMatching reference for the full-matching side of examples/error_correction/window_paired_shots.mojo.

Reproduces: Li - Practical Streaming Decoding of Surface Codes on a Single CPU (full-matching baseline of Table 1), independent reference for examples/error_correction/window_paired_shots.mojo
Source: https://arxiv.org/abs/2612.16049
Framework: QUMO - https://github.com/ANFAIA/QUMO

QUMO samples the same shots as the Mojo example (qumo_py.qec_memory(...).sample(200000, 7):
the same circuit, Pauli-frame sampler and seed as FrameSimulator(...).sample_detectors(200000, 7)).
PyMatching 2.4.0 decodes them on the graph-like detector error model QUMO exports (dem_text()),
and its predictions are compared with QUMO's sparse blossom shot by shot. Equal-weight ties may be
broken differently by the two matchers, so up to 5 shots per row may differ; the run saw 0. The window side has no outside reference: PyMatching has no
sliding window, and QUMO's window is not exposed in qumo_py.

Checks:
- per (d, p): QUMO and PyMatching predict the same observable on all but at most 5 shots;
- per (d, p): QUMO's and PyMatching's failure counts agree within 5 failures;
- per (d, p): PyMatching's failure count equals the value committed in window_paired_shots.mojo.

Run: bench/.venv/bin/python examples/error_correction/window_paired_shots_ref.py
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 180, "requires": ["qumo_py", "stim", "pymatching", "numpy"], "args": []}
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from _checks import CheckLog  # noqa: E402

SHOTS = 200_000
SEED = 7
PS = (0.001, 0.002, 0.003, 0.005)
# the lists pm3 / pm5 of window_paired_shots.mojo
COMMITTED = {3: (830, 3216, 7059, 17381), 5: (162, 1298, 4052, 16437)}


def _bits(hexstr: str, shots: int, width: int) -> np.ndarray:
    raw = np.frombuffer(bytes.fromhex(hexstr), dtype=np.uint8).reshape(shots, -1)
    return np.unpackbits(raw, axis=1, bitorder="little")[:, :width]


def main() -> None:
    try:
        import qumo_py
    except ImportError:
        sys.path.insert(0, str(REPO / "build"))
        import qumo_py
    import pymatching
    import stim

    log = CheckLog("error_correction/window_paired_shots_ref")
    print(f"stim {stim.__version__}, pymatching {pymatching.__version__}; {SHOTS} shots, seed {SEED}")
    print("d p qumo_failures pymatching_failures differing_shots")
    for d in (3, 5):
        rounds = 6 * d - 1
        for i, p in enumerate(PS):
            m = qumo_py.qec_memory("surface_z", d, rounds, p)
            dh, oh, *_ = m.sample(SHOTS, SEED, "cpu", 0)
            dem = stim.DetectorErrorModel(m.dem_text())
            dets = _bits(dh, SHOTS, dem.num_detectors)
            obs = _bits(oh, SHOTS, 1)
            ph, _, _ = m.decode(dh, SHOTS, 0)
            ours = _bits(ph, SHOTS, 1)
            theirs = pymatching.Matching.from_detector_error_model(dem).decode_batch(dets)[:, :1]
            fq = int((ours != obs).any(axis=1).sum())
            fp = int((theirs != obs).any(axis=1).sum())
            diff = int((ours != theirs).any(axis=1).sum())
            print(d, p, fq, fp, diff)
            tag = f"d={d} p={p}"
            # equal-weight ties may be broken differently by the two matchers: at most 5 shots may differ
            log.close(f"{tag} qumo vs pymatching differing shots", diff, 0, 5)
            log.close(f"{tag} qumo vs pymatching failures", fq, fp, 5)
            log.close(f"{tag} pymatching failures vs window_paired_shots.mojo", fp, COMMITTED[d][i], 0)
    log.finish()


if __name__ == "__main__":
    main()
