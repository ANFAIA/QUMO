"""Tests of the runner's GPU-use check (bench/run_benchmarks.py: GpuWatch and its wiring).

No GPU is needed: a stand-in `nvidia-smi` on PATH plays the driver. It answers the two calls the
check makes (one query, then the same query in loop mode with `-lms`) and reports either growing
GPU memory, flat GPU memory, or an error. It does not flush its output, which is the case the
check's pseudo-terminal exists for.

    bench/.venv/bin/python -m pytest -q bench/test_gpu_use_check.py
"""
import importlib.util
import json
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


def _probe_suite(monkeypatch, log):
    """`suite_sv_gpu_probe` with the build and the probe binary replaced: the stand-in run prints two
    PROBE lines and lasts long enough for the watch to read the driver twice."""
    def run_cmd(args, timeout=None, env=None):
        time.sleep(0.6)
        return {"rc": 0, "timed_out": False, "cmd": " ".join(args), "stderr": "",
                "stdout": "PROBE,-,0,device,fake,\nPROBE,fp32,24,sweep_floor,1.5,ms\n"}
    monkeypatch.setattr(rb, "gpu_gate", lambda ctx, s: None)
    monkeypatch.setattr(rb, "bench_gpu_features", lambda: {"probe": True, "probe_file": False, "probe_precisions": True})
    monkeypatch.setattr(rb, "suite_gpu_precisions", lambda ctx, s, key: (["fp32"], "test"))
    monkeypatch.setattr(rb, "_probe_build_precision", lambda ctx, s: "fp32")
    monkeypatch.setattr(rb, "_bench_gpu_binary", lambda *a: (True, "bench_gpu", [], {"binary": "bench_gpu"}))
    monkeypatch.setattr(rb, "run_cmd", run_cmd)
    ctx = _ctx(log)
    ctx.gpu_budget = lambda: 16 << 30
    return rb.suite_sv_gpu_probe(ctx, {"qubits": [20, 20], "reps": 1})


def test_the_probe_suite_records_gpu_use(fake_smi, monkeypatch):
    """The probe suite appended to a list it never created (NameError as soon as the watch gave a
    verdict), so on an NVIDIA GPU the suite failed after its run."""
    fake_smi("grow")
    res = _probe_suite(monkeypatch, [])
    assert res["status"] == "ok", res
    assert [u["verdict"] for u in res["gpu_use"]] == ["confirmed"] and res["gpu_use"][0]["engine"] == "qumo probe"
    assert {r["kind"] for r in res["rows"]} == {"gpu_probe"}


def test_a_probe_that_runs_on_the_cpu_is_reported(fake_smi, monkeypatch):
    fake_smi("flat")
    res = _probe_suite(monkeypatch, [])
    assert res["rows"] and res["status"] == "partial" and "QM-E967" in res["reason"], res
    assert res["gpu_use"][0]["verdict"] == "not observed"


def test_qumo_and_qiskit_run_first():
    order = list(rb.SUITES)
    assert order.index("sv_gpu") < order.index("baseline_aer") < order.index("sv_gpu_probe")
    assert all(order.index("baseline_aer") < order.index(k) for k in order if k.startswith("baseline_") and k != "baseline_aer")


def test_gpu_only_drops_the_cpu_work_of_every_preset():
    for name in ("colab_l4", "colab_a100", "colab_h100", "colab_t4", "colab_g4", "nvidia_generic"):
        cfg = rb.load_config(os.path.join(rb.CONFIG_DIR, name + ".json"))
        before = json.dumps(cfg)
        out = rb.gpu_only_config(cfg)["suites"]
        on = {k for k, s in out.items() if s.get("enabled", True)}
        assert not on & set(rb.CPU_SUITES) and {"sv_gpu", "baseline_aer", "baseline_cudaq"} <= on
        assert out["baseline_aer"]["devices"] == ["gpu"] and out["baseline_lightning"]["devices"] == ["lightning.gpu"]
        assert out["sv_gpu"]["cpu_max"] == rb.GPU_ONLY_CHECK_QUBITS and not out["baseline_cudaq"]["cpu"]
        assert "tests/test_gpu.mojo" in out["tests"]["files_gpu"]  # not `make test-gpu`: it adds CPU emulation runs
        assert json.dumps(cfg) == before  # the caller's config is not changed


def test_rows_are_checkpointed_while_the_worker_runs(tmp_path, monkeypatch, capsys):
    """A row must be on disk and in the log before the worker ends: here the worker is killed by its
    timeout after its first row."""
    worker = tmp_path / "worker.py"
    worker.write_text("import json, time\n"
                      f"print({rb.WORKER_TAG!r} + json.dumps({{'type': 'row', 'row': {{'series': 's', 'qubits': 16, "
                      "'seconds': 0.5}}), flush=True)\ntime.sleep(60)\n")
    monkeypatch.setattr(rb, "__file__", str(worker))
    ctx = rb.Ctx.__new__(rb.Ctx)
    ctx.out_json = str(tmp_path / "result.json")
    msgs, info = rb.run_worker(ctx, "x", sys.executable, {}, timeout=2)
    assert info["timed_out"] and [m["row"]["qubits"] for m in msgs] == [16]
    rows = [json.loads(line) for line in (tmp_path / "result_rows.jsonl").read_text().splitlines()]
    assert rows == [{"series": "s", "qubits": 16, "seconds": 0.5}]
    assert 'CHECKPOINT {"series": "s", "qubits": 16, "seconds": 0.5}' in capsys.readouterr().out


def test_run_cmd_streams_and_returns_the_same_output():
    seen = []
    code = "import sys; print('a'); print('b'); print('e', file=sys.stderr)"
    r = rb.run_cmd([sys.executable, "-c", code], timeout=30, on_line=seen.append)
    assert seen == ["a", "b"] and r["stdout"] == "a\nb\n" and r["stderr"] == "e\n" and r["rc"] == 0


def test_the_report_of_one_run_with_an_identified_engine_is_plotted(tmp_path):
    """matplotlib rejects a title colour of None, so step 6 of the notebook failed for such a run."""
    pytest.importorskip("matplotlib")
    report = os.path.join(rb.ROOT, "examples", "colab", "compare_results.py")
    rows = [{"kind": "statevector", "engine": "qumo", "device": "gpu", "precision": "fp32", "family": "layered",
             "series": "QUMO GPU fp32", "qubits": n, "gates": 395, "seconds": 0.001 * n} for n in (16, 18)]
    doc = {"schema": rb.SCHEMA, "config": {"name": "test"}, "suites": {"sv_gpu": {"status": "ok", "rows": rows}},
           "environment": {"gpus": [{"name": "GPU", "vendor": "nvidia"}], "loadavg_start": None,
                           "git": {"commit": "0" * 40, "dirty_files": 0}}}
    (tmp_path / "run.json").write_text(json.dumps(doc))
    r = rb.run_cmd([sys.executable, report, str(tmp_path / "run.json"), "--out", str(tmp_path / "r.md"),
                    "--plot", str(tmp_path / "r.png")], timeout=120, env=dict(os.environ, MPLBACKEND="Agg"))
    assert r["rc"] == 0, r["stderr"]
    assert (tmp_path / "r_qumo_gpu.png").exists()
