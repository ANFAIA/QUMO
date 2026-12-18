"""Tests of the runner's GPU-use check (bench/run_benchmarks.py: GpuWatch and its wiring).

No GPU is needed: a stand-in `nvidia-smi` on PATH plays the driver. It answers the two calls the
check makes (one query, then the same query in loop mode with `-lms`) and reports either growing
GPU memory, flat GPU memory, or an error. It does not flush its output, which is the case the
check's pseudo-terminal exists for.

    bench/.venv/bin/python -m pytest -q bench/test_gpu_use_check.py
"""
import importlib.util
import os
import stat
import sys
import time
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("run_benchmarks", os.path.join(HERE, "run_benchmarks.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)

FAKE_SMI = """#!{python}
# stand-in for nvidia-smi: CSV rows "index, memory.used, utilization.gpu". It never flushes, so on a
# pipe its rows would sit in a buffer and be lost when the watch stops it.
import os, sys, time
mode = os.environ.get("FAKE_SMI_MODE", "flat")
if mode == "fail":
    sys.exit("NVIDIA-SMI has failed")
if "-lms" not in sys.argv:
    print("0, 3, 0")
    sys.exit(0)
i = 0
while True:
    print("0, 815, 97" if mode == "grow" and i >= 1 else "0, 3, 0")
    i += 1
    time.sleep(0.1)
"""


@pytest.fixture
def fake_smi(tmp_path, monkeypatch):
    """Put the stand-in nvidia-smi first on PATH; returns a function that selects its behaviour."""
    exe = tmp_path / "nvidia-smi"
    exe.write_text(FAKE_SMI.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(rb, "GPU_USE_INTERVAL_MS", 100)  # the stand-in prints every 0.1 s
    return lambda mode: monkeypatch.setenv("FAKE_SMI_MODE", mode)


def watch(seconds):
    with rb.GpuWatch("nvidia") as w:
        time.sleep(seconds)
    return w.summary()


def test_growing_memory_is_confirmed(fake_smi):
    fake_smi("grow")
    use = watch(0.6)
    assert use["verdict"] == "confirmed"
    assert use["memory_before_mib"] == 3 and use["memory_peak_mib"] == 815 and use["memory_growth_mib"] == 812
    assert use["utilization_peak_pct"] == 97 and use["samples"] >= 2


def test_flat_memory_is_not_observed(fake_smi):
    fake_smi("flat")
    use = watch(0.6)
    assert use["verdict"] == "not observed" and use["memory_growth_mib"] == 0


def test_a_run_shorter_than_two_periods_is_unknown(fake_smi):
    fake_smi("flat")
    use = watch(0.05)
    assert use["verdict"] == "unknown"


def test_no_nvidia_smi_process_is_left_behind(fake_smi):
    fake_smi("grow")
    with rb.GpuWatch("nvidia") as w:
        time.sleep(0.3)
    assert w.proc.poll() is not None and not w.thread.is_alive()


def test_failing_nvidia_smi_is_unknown_and_does_not_raise(fake_smi):
    fake_smi("fail")
    use = watch(0.3)
    assert use["verdict"] == "unknown" and use["samples"] == 0 and use["why"]


def test_inactive_without_an_nvidia_gpu_or_when_disabled(fake_smi):
    fake_smi("grow")
    for w in (rb.GpuWatch("apple"), rb.GpuWatch("amd"), rb.GpuWatch("none"), rb.GpuWatch("nvidia", enabled=False)):
        with w:
            pass
        assert w.summary() is None


def test_na_fields_are_ignored():
    assert rb.GpuWatch._parse("0, [N/A], [N/A]") == (0, None, None)
    assert rb.GpuWatch._parse("1, 15102, 100") == (1, 15102.0, 100.0)
    assert rb.GpuWatch._parse("Failed to initialize NVML") is None


def _ctx(log):
    return types.SimpleNamespace(vendor="nvidia", log=log.append,
                                 gpu_watch=lambda on=True: rb.GpuWatch("nvidia", on))


def _aer_cpu_params():
    return {"qubits": [16], "reps": 1, "depth": 10, "precision": "fp64", "device": "cpu", "verify_qubits": 8,
            "families": ["layered"]}


def test_a_gpu_series_that_runs_on_the_cpu_is_reported(fake_smi):
    """The failure the check exists for: a series labelled GPU returns rows, and the driver saw no
    GPU memory. Here Aer really runs on the CPU while the combination is labelled `gpu`."""
    pytest.importorskip("qiskit_aer")
    fake_smi("flat")
    log = []
    res = rb._baseline_suite(_ctx(log), {"timeout_s": 300}, "aer", [("gpu", "fp64", sys.executable, _aer_cpu_params())])
    assert res["rows"], res
    assert res["status"] == "partial" and "QM-E967" in res["reason"] and "no GPU memory" in res["reason"]
    assert {r["gpu_use"] for r in res["rows"]} == {"not observed"}
    assert res["gpu_use"][0]["verdict"] == "not observed" and res["gpu_use"][0]["engine"] == "aer"
    assert any("GPU use, aer gpu fp64 (nvidia-smi): not observed" in line for line in log)


def test_a_gpu_series_with_gpu_memory_stays_ok(fake_smi):
    pytest.importorskip("qiskit_aer")
    fake_smi("grow")
    log = []
    res = rb._baseline_suite(_ctx(log), {"timeout_s": 300}, "aer", [("gpu", "fp64", sys.executable, _aer_cpu_params())])
    assert res["status"] == "ok" and not res.get("reason")
    assert {r["gpu_use"] for r in res["rows"]} == {"confirmed"}


def test_a_cpu_series_is_not_watched(fake_smi):
    pytest.importorskip("qiskit_aer")
    fake_smi("flat")
    res = rb._baseline_suite(_ctx([]), {"timeout_s": 300}, "aer", [("cpu", "fp64", sys.executable, _aer_cpu_params())])
    assert res["status"] == "ok" and res["gpu_use"] == [] and "gpu_use" not in res["rows"][0]


def test_qumo_and_qiskit_run_first():
    order = list(rb.SUITES)
    assert order.index("sv_gpu") < order.index("baseline_aer") < order.index("sv_gpu_probe")
    assert all(order.index("baseline_aer") < order.index(k) for k in order if k.startswith("baseline_") and k != "baseline_aer")
