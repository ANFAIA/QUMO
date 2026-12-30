"""Tests for qaoa_escalation/ws_qaoa_escalation.py (offline; local emulators only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO / "plugins" / "hardware"))

import kernels as K  # noqa: E402
import ws_qaoa_escalation as W  # noqa: E402

HAVE = (REPO / "build" / "qumo_py.so").is_file() or (REPO / "build" / "gpu" / "qumo_py.so").is_file()
needs_qumo = pytest.mark.skipif(not HAVE, reason="build/qumo_py.so missing (make py)")


@pytest.fixture(autouse=True)
def hw_home(tmp_path, monkeypatch):
    monkeypatch.setenv("QUMO_HARDWARE_HOME", str(tmp_path / "hw"))


def test_gw_bound_and_local_search():
    for seed in (1, 2, 3):
        e = W.random_graph(10, seed)
        opt, _ = W.brute_force(10, e)
        gw = W.goemans_williamson(10, e, seed)
        assert gw["sdp_value"] >= opt - 1e-6 and gw["cut"] <= opt + 1e-9
        b, v = W.local_search(gw["bits"], e)
        assert v >= gw["cut"] - 1e-12
        for i in range(10):  # 1-flip local optimum
            b2 = b.copy()
            b2[i] ^= 1
            assert W.cut_value(b2, e) <= v + 1e-12


def test_equal_restarts_are_chosen_by_order_not_by_round_off():
    a, b = 22.3084, float(np.nextafter(22.3084, 23))
    assert W.first_best([a, b, a], 1e-9) == W.first_best([b, a, b], 1e-9) == 0
    assert W.first_best([a, b, a + 1e-6], 1e-9) == 2  # a real improvement still wins


def test_warm_start_does_not_depend_on_round_off(monkeypatch):
    # Graph 7: the five restarts reach the same SDP value, but restarts 1 and 3 round to 21.201 and the others to
    # 21.739. Raise one value at a time by 1e-12, more than round-off, so that each restart has the largest one once.
    first_best, e, raised, cuts = W.first_best, W.random_graph(12, 7), [], set()
    for k in range(5):
        def nudged(values, tol, k=k):
            raised.append(k)
            return first_best([v + 1e-12 * (i == k) for i, v in enumerate(values)], tol)

        monkeypatch.setattr(W, "first_best", nudged)
        cuts.add(W.goemans_williamson(12, e, 7)["cut"])
    assert raised == [0, 1, 2, 3, 4] and len(cuts) == 1


def test_warm_start_alone_misses_the_optimum_on_the_default_graph():
    # The problem file holds the same graph; ai_gpu_qpu.py runs it with seed 7.
    a = W.parse_args([])
    e = W.random_graph(a.nodes, a.seed)
    problem = json.loads((HERE.parent / "problems" / "maxcut_ws_escalation.json").read_text())
    assert sorted(K.parse_edges(problem["data"]["graph"])) == e
    opt, _ = W.brute_force(a.nodes, e)
    for seed in (a.seed, 7):
        _, polished = W.local_search(W.goemans_williamson(a.nodes, e, seed)["bits"], e)
        assert polished < opt - 0.5


def test_training_does_not_choose_between_mirrored_optima_by_round_off():
    class Stub:  # E(x) = E(-x), as in QAOA, plus a tilt far below the optimiser's tolerance
        def __init__(self, tilt):
            self.tilt = tilt

        def value_and_gradient(self, circ, obs, x, device):
            return (x[0] ** 2 - 1) ** 2 + self.tilt * x[0], [4 * x[0] * (x[0] ** 2 - 1) + self.tilt], "stub", ""

    for tilt in (-1e-8, 1e-8):
        assert W.train(Stub(tilt), None, "", 1, "cpu", [[0.5], [-0.5]], 100)["x"][0] == pytest.approx(1, abs=1e-3)


@needs_qumo
def test_gradients_match_finite_differences():
    import hetero_common as H

    q = H.load_qumo()
    e = W.random_graph(6, 4)
    th = 2 * np.arcsin(np.sqrt(np.array([0.25, 0.75] * 3)))
    c = q.load_qasm(W.qaoa_qasm(6, e, 2, th))
    obs = W.cost_observable(e)
    x = [0.3, -0.2, 0.4, 0.1]
    v, g, method, _ = q.value_and_gradient(c, obs, x, device="cpu")
    assert method == "cpu:adjoint:fp64"
    for k in range(4):
        xp, xm = list(x), list(x)
        xp[k] += 1e-5
        xm[k] -= 1e-5
        fd = (q.expectation(c.bind(xp), obs) - q.expectation(c.bind(xm), obs)) / 2e-5
        assert abs(fd - g[k]) < 1e-6
    vg, gg, mg, note = q.value_and_gradient(c, obs, x, device="gpu")
    assert abs(vg - v) < 1e-4 and max(abs(a - b) for a, b in zip(gg, g)) < 1e-4
    assert ("gpu" in mg) or note  # GPU ran, or the CPU fallback says why


@needs_qumo
def test_run_passes_and_escalates(tmp_path):
    rep = W.run(["--quiet", "--out", str(tmp_path)])
    assert rep["_all_passed"], rep["checks"]
    r = rep["results"]
    assert r["final_cut"] == pytest.approx(r["max_cut"]) and r["gw"]["cut"] < r["max_cut"]
    assert [j["modality"] for j in rep["qpu_jobs"]] == ["superconducting", "trapped_ion"]
    assert rep["qpu_jobs"][1]["shots"] < rep["qpu_jobs"][0]["shots"]
