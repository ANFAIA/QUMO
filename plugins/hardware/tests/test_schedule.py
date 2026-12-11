"""Schedules: placement, cost caps, confirmation, dependency order, failures, the CLI.

The remote device here is a fake provider built on the local simulator: it reports
itself as remote and billable, and its jobs finish only when the test says so.
Nothing in this file can reach a real backend (conftest removes every credential).
"""

from __future__ import annotations

import json

import pytest
from conftest import BELL, ghz

from qumo_hardware import jobs as job_store
from qumo_hardware import schedule as sched
from qumo_hardware.base import DONE, ERROR, QUEUED, CostEstimate, JobHandle, check_confirmed
from qumo_hardware.cli import EXIT_CONFIRM, EXIT_ERR, EXIT_OK, main
from qumo_hardware.errors import E_COMPILE, E_CONFIRM, E_LIMIT, E_UNKNOWN_BACKEND, E_UNKNOWN_JOB, HardwareError
from qumo_hardware.local import LocalEmulatorProvider

LINE3 = "qumo-sim:line:3/sc_cz"


class FakeRemote(LocalEmulatorProvider):
    """A billable remote backend: 0.01 credits per shot, jobs stay QUEUED until released."""

    name = "fake"

    def __init__(self, unit="credits"):
        super().__init__()
        self.unit = unit
        self.submitted: list[dict] = []
        self.state: dict[str, str] = {}

    def is_local(self, backend):
        return False

    def estimate_cost(self, compiled, shots, backend, payload=None):
        amount = 0.0 if self.unit == "unknown" else 0.01 * shots
        return CostEstimate(self.name, backend, shots, self.unit, amount, "0.01 per shot")

    def submit(self, compiled, shots, backend, seed=None, payload=None, report=None, confirm=False, **opts):
        check_confirmed(self, backend, confirm)
        job = super().submit(compiled, shots, backend, seed=seed, payload=payload, report=report)
        self.submitted.append({"job_id": job.job_id, "shots": shots, "max_cost": opts.get("max_cost")})
        self.state[job.job_id] = QUEUED
        self._counts = getattr(self, "_counts", {})
        self._counts[job.job_id] = job.counts
        return JobHandle(job.job_id, self.name, backend, shots, False, QUEUED, meta=job.meta)

    def status(self, job):
        return self.state[job.job_id]

    def result(self, job):
        return dict(self._counts[job.job_id])

    def finish(self, job_id, state=DONE):
        self.state[job_id] = state


def manifest(**remote):
    dev = {"name": "qpu", "provider": "local", "backend": LINE3}
    dev.update(remote)
    return {"devices": [{"name": "sim", "provider": "local", "backend": LINE3}, dev],
            "jobs": [{"name": "calib", "qasm": BELL, "shots": 100, "device": "sim"},
                     {"name": "main", "qasm": ghz(3), "shots": 200, "device": "qpu", "deps": ["calib"]},
                     {"name": "check", "qasm": BELL, "shots": 300, "device": "qpu", "deps": ["main"]}]}


def states(record):
    return {j["name"]: j["state"] for j in record["jobs"]}


def test_local_schedule_runs_in_dependency_order():
    m = {"devices": [{"name": "sim", "provider": "local", "backend": LINE3}],
         "jobs": [{"name": "a", "qasm": BELL, "shots": 50}, {"name": "b", "qasm": ghz(3), "shots": 60, "deps": ["a"]}]}
    record = sched.start(m)  # no confirmation needed: nothing leaves this machine
    assert states(record) == {"a": "done", "b": "done"} and sched.is_final(record)
    assert not record["requires_confirmation"]
    res = sched.results(sched.load_record(record["schedule_id"]))
    assert [sum(r["counts"].values()) for r in res["jobs"]] == [50, 60]
    assert set(res["jobs"][1]["counts"]) <= {"000", "111"}


def test_plan_places_unpinned_jobs_and_prices_them():
    m = {"devices": [{"name": "small", "provider": "local", "backend": "qumo-sim:line:2/sc_cz"},
                     {"name": "big", "provider": "local", "backend": "qumo-sim:line:5/sc_cz"}],
         "jobs": [{"name": "wide", "qasm": ghz(4), "shots": 10}, {"name": "pinned", "qasm": BELL, "device": "small"}]}
    plan = sched.plan_schedule(m)
    by = {j["name"]: j for j in plan["jobs"]}
    assert by["wide"]["device"] == "big" and not by["wide"]["pinned"]  # 4 qubits do not fit the 2-qubit device
    assert by["pinned"]["device"] == "small" and by["pinned"]["pinned"]
    assert all(j["state"] == "planned" and j["job_id"] is None for j in plan["jobs"])
    assert "qasm" not in sched.public(plan)["jobs"][0]
    assert not list(sched.store_dir().iterdir()), "a plan writes no record"


def test_remote_needs_confirmation_and_submits_nothing_without_it():
    fake = FakeRemote()
    with pytest.raises(HardwareError) as err:
        sched.start(manifest(max_cost=10), providers={"qpu": fake})
    assert err.value.code == E_CONFIRM
    assert [j["name"] for j in err.value.details["plan"]["jobs"] if j["remote"]] == ["main", "check"]
    assert fake.submitted == [] and not list(sched.store_dir().iterdir())
    assert job_store.list_jobs() == [], "not even the local job ran"


@pytest.mark.parametrize("remote, text", [
    ({}, "has no max_cost"),
    ({"max_cost": 4.99}, "above its max_cost"),  # 200 + 300 shots at 0.01 = 5 credits
])
def test_remote_caps_are_enforced_before_anything_is_sent(remote, text):
    fake = FakeRemote()
    with pytest.raises(HardwareError) as err:
        sched.start(manifest(**remote), confirm=True, providers={"qpu": fake})
    assert err.value.code == E_LIMIT and text in str(err.value)
    assert fake.submitted == [] and job_store.list_jobs() == []


def test_a_provider_without_estimates_cannot_be_capped():
    fake = FakeRemote(unit="unknown")
    with pytest.raises(HardwareError) as err:
        sched.start(manifest(max_cost=1000), confirm=True, providers={"qpu": fake})
    assert err.value.code == E_LIMIT and "no cost estimate" in str(err.value)
    assert fake.submitted == []


def test_remote_jobs_wait_for_their_dependencies():
    fake = FakeRemote()
    provs = {"qpu": fake}
    record = sched.start(manifest(max_cost=5), confirm=True, providers=provs)
    assert states(record) == {"calib": "done", "main": "submitted", "check": "planned"}
    assert len(fake.submitted) == 1 and fake.submitted[0]["max_cost"] == pytest.approx(5.0)

    record = sched.advance(sched.load_record(record["schedule_id"]), providers=provs)
    assert states(record)["check"] == "planned" and len(fake.submitted) == 1  # main is still queued

    fake.finish(fake.submitted[0]["job_id"])
    record = sched.advance(record, submit=False, providers=provs)  # `status`: refreshes, submits nothing
    assert states(record) == {"calib": "done", "main": "done", "check": "planned"} and len(fake.submitted) == 1

    record = sched.advance(record, providers=provs)  # `resume`
    assert states(record)["check"] == "submitted"
    assert fake.submitted[1]["max_cost"] == pytest.approx(3.0)  # 5 minus the 2 credits of `main`
    fake.finish(fake.submitted[1]["job_id"])
    record = sched.wait(record, timeout=5, poll=0.01, providers=provs)
    assert sched.is_final(record) and set(states(record).values()) == {"done"}
    res = sched.results(record, providers=provs)
    assert sum(res["jobs"][1]["counts"].values()) == 200


def test_a_failed_job_skips_what_depends_on_it():
    fake = FakeRemote()
    provs = {"qpu": fake}
    record = sched.start(manifest(max_cost=5), confirm=True, providers=provs)
    fake.finish(fake.submitted[0]["job_id"], ERROR)
    record = sched.advance(record, providers=provs)
    assert states(record) == {"calib": "done", "main": "error", "check": "skipped"}
    assert "dependency main is error" in record["jobs"][2]["message"]
    assert len(fake.submitted) == 1 and sched.is_final(record)


def test_the_record_holds_what_was_approved(tmp_path):
    (tmp_path / "c.qasm").write_text(BELL)
    m = {"devices": [{"name": "qpu", "provider": "local", "backend": LINE3, "max_cost": 5}],
         "jobs": [{"name": "first", "circuit": "c.qasm", "shots": 100},
                  {"name": "second", "circuit": "c.qasm", "shots": 100, "deps": ["first"]}]}
    fake = FakeRemote()
    record = sched.start(m, confirm=True, base_dir=tmp_path, providers={"qpu": fake})
    (tmp_path / "c.qasm").write_text(ghz(3))  # the file changes after approval
    fake.finish(fake.submitted[0]["job_id"])
    record = sched.advance(sched.load_record(record["schedule_id"]), providers={"qpu": fake})
    assert record["jobs"][1]["qasm"] == BELL and record["jobs"][1]["compiled"]["num_logical"] == 2


@pytest.mark.parametrize("change, code, text", [
    (lambda m: m.update(extra=1), E_COMPILE, "unknown key"),
    (lambda m: m["jobs"][0].update(deps=["main"]), E_COMPILE, "not an earlier job"),
    (lambda m: m["jobs"][1].update(device="nope"), E_UNKNOWN_BACKEND, "does not define"),
    (lambda m: m["jobs"][0].update(shots=0), E_COMPILE, "shots"),
    (lambda m: m["jobs"][0].update(circuit="x.qasm"), E_COMPILE, "exactly one of"),
    (lambda m: m["jobs"].append(dict(m["jobs"][0])), E_COMPILE, "used twice"),
    (lambda m: m["devices"][1].update(max_cost=-1), E_COMPILE, "max_cost"),
    (lambda m: m["devices"][1].update(options={"api_url": "https://example.invalid"}), E_COMPILE, "not allowed"),
    (lambda m: m.update(jobs=[]), E_COMPILE, "non-empty"),
])
def test_manifest_errors(change, code, text):
    m = manifest(max_cost=5)
    change(m)
    with pytest.raises(HardwareError) as err:
        sched.load_manifest(m)
    assert err.value.code == code and text in str(err.value)


def test_unknown_schedule_ids():
    for bad in ("sched-000000000000", "../../etc/passwd", "local-123"):
        with pytest.raises(HardwareError) as err:
            sched.load_record(bad)
        assert err.value.code == E_UNKNOWN_JOB


def test_cli(capsys, tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"devices": [{"name": "sim", "provider": "local", "backend": LINE3}],
                                "jobs": [{"name": "a", "qasm": BELL, "shots": 40}]}))
    assert main(["schedule", "plan", str(path)]) == EXIT_OK
    assert "plan only: nothing submitted" in capsys.readouterr().out
    assert main(["schedule", "run", str(path), "--json"]) == EXIT_OK
    record = json.loads(capsys.readouterr().out)
    assert record["jobs"][0]["state"] == "done" and "qasm" not in record["jobs"][0]
    assert main(["schedule", "result", record["schedule_id"], "--json"]) == EXIT_OK
    assert sum(json.loads(capsys.readouterr().out)["jobs"][0]["counts"].values()) == 40
    assert main(["schedule", "status", "sched-ffffffffffff"]) == EXIT_ERR
    assert "QM-E958" in capsys.readouterr().err


def test_cli_refuses_a_remote_schedule_without_yes(capsys, tmp_path, monkeypatch):
    fake = FakeRemote()
    monkeypatch.setattr(sched, "get_provider", lambda name, **options: fake if name == "fake" else LocalEmulatorProvider())
    monkeypatch.setattr(sched, "provider_class", lambda name, client=None: (FakeRemote, None))
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"devices": [{"name": "qpu", "provider": "fake", "backend": LINE3, "max_cost": 5}],
                                "jobs": [{"name": "a", "qasm": BELL, "shots": 100}]}))
    assert main(["schedule", "run", str(path)]) == EXIT_CONFIRM
    out = capsys.readouterr()
    assert "QM-E957" in out.err and "REMOTE" in out.out and fake.submitted == []
    assert main(["schedule", "run", str(path), "--yes", "--json"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["jobs"][0]["state"] == "submitted" and len(fake.submitted) == 1
