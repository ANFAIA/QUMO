"""Several jobs over several backends: place them, price them, then (maybe) submit them.

    plan_schedule()   place every job on a device, compile it, estimate its cost. Never submits.
    start()           plan + safety gates + a stored schedule record + the first submissions
    advance()         refresh job states; submit the jobs whose dependencies are done
    wait()            advance until every job is final or the timeout passes
    results()         counts of the jobs that finished

A manifest (`qumo.schedule.v1`, JSON) names devices and jobs:

    {"format": "qumo.schedule.v1",
     "devices": [{"name": "sim", "provider": "local", "backend": "qumo-sim:line:3/sc_cz"},
                 {"name": "h2", "provider": "quantinuum", "backend": "H2-1", "max_cost": 40}],
     "jobs": [{"name": "calib", "circuit": "calib.qasm", "shots": 200, "device": "sim"},
              {"name": "main", "circuit": "main.qasm", "shots": 100, "deps": ["calib"]}]}

Placement is QUMO's HEFT scheduler (`qumo_py.schedule`, the planner of
`qumo.exec.orchestrator`): a job with "device" is pinned there, the others go where
HEFT puts them given each device's `queue_s`, `shot_time_s`, `cost_per_task` and
`cost_per_shot`. Those four numbers only steer placement. What a job costs is the
provider's own estimate (`Provider.estimate_cost`), and that is what the caps check.

`deps` order the submissions: a job is sent only when the jobs it names are DONE, and
it is skipped when one of them failed. No result is passed from one job to the next.

Safety model, on top of `runner.run`'s:

* nothing leaves this machine without `confirm=True` (CLI: `--yes`); without it
  `start()` raises QM-E957 carrying the whole plan;
* every remote device that receives a job needs a `max_cost`, in that provider's unit,
  and the sum of the estimates placed on it must not exceed it (QM-E956). A device whose
  provider gives no estimate cannot be capped, so nothing is sent to it;
* the caps and the circuit texts are stored in the schedule record at `start()`:
  a later `advance()` submits what was planned then, not what the files say now.

Records live next to the job store ($QUMO_HARDWARE_HOME/schedules, default
~/.qumo/hardware/schedules) and hold no credentials.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from . import jobs as job_store
from . import runner
from .base import CANCELLED, DONE, ERROR
from .compile import _load_circuit, load_qumo_py
from .errors import E_COMPILE, E_CONFIRM, E_JOB, E_LIMIT, E_UNKNOWN_BACKEND, E_UNKNOWN_JOB, HardwareError
from .registry import get_provider, provider_class

SCHEDULE_FORMAT = "qumo.schedule.v1"

# job states of a schedule record
PLANNED = "planned"  # not submitted yet
SUBMITTED = "submitted"  # at the provider, no result yet
FINISHED = "done"
FAILED = "error"  # the submission was refused, or the provider reported ERROR / CANCELLED
SKIPPED = "skipped"  # a dependency failed or was skipped
FINAL = (FINISHED, FAILED, SKIPPED)

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_DEVICE_KEYS = {"name", "provider", "backend", "max_cost", "queue_s", "shot_time_s", "cost_per_task",
                "cost_per_shot", "options"}
_JOB_KEYS = {"name", "circuit", "qasm", "shots", "device", "deps", "level", "seed"}
_TOP_KEYS = {"format", "devices", "jobs", "cost_weight"}
MAX_JOBS = 256


def _bad(message: str, hint: str = "see docs/guides/hardware-plugins.md#schedules for the manifest format") -> HardwareError:
    return HardwareError(E_COMPILE, f"schedule manifest: {message}", hint)


def _number(where: str, value: Any, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value < minimum:
        raise _bad(f"{where} must be a number >= {minimum:g}, got {value!r}")
    return float(value)


def _integer(where: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _bad(f"{where} must be an integer >= {minimum}, got {value!r}")
    return value


def _device_options(dev: dict) -> dict:
    """Provider options a manifest may set: `client` and the identifiers the provider
    class declares in JOB_OPTIONS (IBM instance, Nexus project, ...). Never an endpoint
    or a credential: those come from the environment, as for a single job."""
    given = dev.get("options") or {}
    if not isinstance(given, dict):
        raise _bad(f"device '{dev['name']}': options must be an object")
    client = given.get("client")
    if client is not None and not isinstance(client, str):
        raise _bad(f"device '{dev['name']}': options.client must be a string")
    cls, _ = provider_class(dev["provider"], client)
    allowed = {"client", *getattr(cls, "JOB_OPTIONS", ())}
    out = {}
    for key, value in given.items():
        if key not in allowed:
            raise _bad(f"device '{dev['name']}': option '{key}' is not allowed here",
                       f"provider '{dev['provider']}' takes: {', '.join(sorted(allowed))}; endpoints and "
                       "credentials come from the environment")
        if value is not None and not isinstance(value, (str, bool, int, float)):
            raise _bad(f"device '{dev['name']}': option '{key}' must be a plain value")
        out[key] = value
    return out


def load_manifest(source: Any, base_dir: str | os.PathLike | None = None) -> dict:
    """Validate a manifest (a dict, JSON text, or a path) and return it normalised:
    every job carries its circuit text in "qasm" and its dependencies as indices."""
    if isinstance(source, (str, os.PathLike)) and not str(source).lstrip().startswith("{"):
        path = Path(source)
        if not path.is_file():
            raise _bad(f"no such file: {path}")
        base_dir = path.parent if base_dir is None else base_dir
        source = path.read_text()
    if isinstance(source, str):
        try:
            source = json.loads(source)
        except ValueError as exc:
            raise _bad(f"not valid JSON ({exc})") from None
    if not isinstance(source, dict):
        raise _bad("the document must be a JSON object")
    unknown = set(source) - _TOP_KEYS
    if unknown:
        raise _bad(f"unknown key(s) {sorted(unknown)}; known: {sorted(_TOP_KEYS)}")
    if source.get("format", SCHEDULE_FORMAT) != SCHEDULE_FORMAT:
        raise _bad(f"format must be \"{SCHEDULE_FORMAT}\", got {source.get('format')!r}")
    devices_in, jobs_in = source.get("devices"), source.get("jobs")
    if not isinstance(devices_in, list) or not devices_in:
        raise _bad("\"devices\" must be a non-empty list")
    if not isinstance(jobs_in, list) or not jobs_in:
        raise _bad("\"jobs\" must be a non-empty list")
    if len(jobs_in) > MAX_JOBS:
        raise _bad(f"{len(jobs_in)} jobs; at most {MAX_JOBS} per schedule")

    devices: list[dict] = []
    for d in devices_in:
        if not isinstance(d, dict) or not isinstance(d.get("name"), str) or not _NAME.match(d["name"]):
            raise _bad("every device needs a \"name\" of letters, digits, '.', '_' or '-' (at most 64)")
        unknown = set(d) - _DEVICE_KEYS
        if unknown:
            raise _bad(f"device '{d['name']}': unknown key(s) {sorted(unknown)}")
        if any(x["name"] == d["name"] for x in devices):
            raise _bad(f"device name '{d['name']}' is used twice")
        if not isinstance(d.get("provider"), str) or not isinstance(d.get("backend"), str):
            raise _bad(f"device '{d['name']}' needs \"provider\" and \"backend\" strings")
        dev = {"name": d["name"], "provider": d["provider"], "backend": d["backend"],
               "max_cost": None if d.get("max_cost") is None else _number(f"device '{d['name']}': max_cost",
                                                                           d["max_cost"]),
               "queue_s": _number(f"device '{d['name']}': queue_s", d.get("queue_s", 0.0)),
               "shot_time_s": _number(f"device '{d['name']}': shot_time_s", d.get("shot_time_s", 1e-4)),
               "cost_per_task": _number(f"device '{d['name']}': cost_per_task", d.get("cost_per_task", 0.0)),
               "cost_per_shot": _number(f"device '{d['name']}': cost_per_shot", d.get("cost_per_shot", 0.0))}
        dev["options"] = _device_options({**d, **dev})
        devices.append(dev)

    base = Path(base_dir) if base_dir is not None else Path.cwd()
    jobs: list[dict] = []
    index: dict[str, int] = {}
    for j in jobs_in:
        if not isinstance(j, dict) or not isinstance(j.get("name"), str) or not _NAME.match(j["name"]):
            raise _bad("every job needs a \"name\" of letters, digits, '.', '_' or '-' (at most 64)")
        name = j["name"]
        unknown = set(j) - _JOB_KEYS
        if unknown:
            raise _bad(f"job '{name}': unknown key(s) {sorted(unknown)}")
        if name in index:
            raise _bad(f"job name '{name}' is used twice")
        if ("circuit" in j) == ("qasm" in j):
            raise _bad(f"job '{name}' needs exactly one of \"circuit\" (a file) or \"qasm\" (the text)")
        if "qasm" in j:
            if not isinstance(j["qasm"], str):
                raise _bad(f"job '{name}': \"qasm\" must be a string")
            text = j["qasm"]
        else:
            if not isinstance(j["circuit"], str):
                raise _bad(f"job '{name}': \"circuit\" must be a path")
            path = Path(j["circuit"])
            path = path if path.is_absolute() else base / path
            if not path.is_file():
                raise _bad(f"job '{name}': no such circuit file: {path}")
            text = path.read_text()
        pin = j.get("device")
        if pin is not None and not any(d["name"] == pin for d in devices):
            raise HardwareError(E_UNKNOWN_BACKEND, f"schedule manifest: job '{name}' is pinned to device '{pin}', "
                                "which the manifest does not define",
                                f"devices: {', '.join(d['name'] for d in devices)}")
        deps = j.get("deps", [])
        if not isinstance(deps, list):
            raise _bad(f"job '{name}': \"deps\" must be a list of job names")
        dep_idx = []
        for dep in deps:
            if dep not in index:
                raise _bad(f"job '{name}' depends on '{dep}', which is not an earlier job",
                           "list the jobs so that every dependency comes before the job that needs it")
            dep_idx.append(index[dep])
        index[name] = len(jobs)
        jobs.append({"name": name, "qasm": text, "shots": _integer(f"job '{name}': shots", j.get("shots", 1000), 1),
                     "device": pin, "deps": sorted(set(dep_idx)),
                     "level": _integer(f"job '{name}': level", j.get("level", 2), 0),
                     "seed": _integer(f"job '{name}': seed", j.get("seed", 1), 0)})
    return {"format": SCHEDULE_FORMAT, "devices": devices, "jobs": jobs,
            "cost_weight": _number("cost_weight", source.get("cost_weight", 0.0))}


def _place(manifest: dict, providers: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Device name of every job, from QUMO's HEFT planner, and the planner's notes."""
    q = load_qumo_py()
    pool = []
    for d in manifest["devices"]:
        prov = providers[d["name"]]
        width = int(prov.target(d["backend"]).num_qubits)
        if prov.is_local(d["backend"]):
            pool.append({"name": d["name"], "kind": "cpu", "max_qubits": width})
        else:
            pool.append({"name": d["name"], "kind": "qpu", "max_qubits": width, "queue_s": d["queue_s"],
                         "shot_time_s": d["shot_time_s"], "cost_per_task": d["cost_per_task"],
                         "cost_per_shot": d["cost_per_shot"]})
    jobs = []
    for j in manifest["jobs"]:
        circuit, _ = _load_circuit(j["qasm"])
        entry = {"name": j["name"], "circuit": circuit, "kind": "sample", "shots": j["shots"], "deps": j["deps"]}
        if j["device"]:
            entry["device"] = j["device"]
        jobs.append(entry)
    try:
        plan = dict(q.schedule(jobs, pool, cost_weight=manifest["cost_weight"]))
    except HardwareError:
        raise
    except Exception as exc:  # QM-E46x from the planner: nothing fits, bad pin
        text, _, hint = str(exc).partition(" Hint: ")
        raise HardwareError(E_LIMIT, f"the jobs cannot be placed on these devices: {text.rstrip('.')}",
                            hint or "check each device's qubit count against the circuits, and the pinned devices"
                            ) from None
    return [str(x) for x in plan["device_of"]], [str(x) for x in plan["notes"]]


def plan_schedule(manifest: Any, base_dir: str | os.PathLike | None = None, providers: dict[str, Any] | None = None) -> dict:
    """Place, compile and price every job. Never submits and needs no confirmation.

    `providers` maps a device name to a provider instance, for tests and for callers that
    already hold one; by default each device's provider is built from the registry."""
    m = load_manifest(manifest, base_dir)
    provs: dict[str, Any] = {}
    for d in m["devices"]:
        provs[d["name"]] = (providers or {}).get(d["name"]) or get_provider(d["provider"], **d["options"])
    placed, notes = _place(m, provs)
    by_name = {d["name"]: d for d in m["devices"]}
    jobs_out = []
    totals: dict[str, dict] = {}
    for j, dev_name in zip(m["jobs"], placed):
        dev, prov = by_name[dev_name], provs[dev_name]
        p = runner.plan(j["qasm"], prov, dev["backend"], j["shots"], j["level"], j["seed"])
        remote = p.requires_confirmation
        t = totals.setdefault(dev_name, {"device": dev_name, "provider": dev["provider"], "backend": dev["backend"],
                                         "remote": remote, "jobs": 0, "unit": p.cost.unit, "amount": 0.0,
                                         "max_cost": dev["max_cost"], "priced": True})
        t["jobs"] += 1
        if p.cost.unit == "unknown":
            t["priced"] = False
        elif p.cost.unit != "free":
            t["unit"] = p.cost.unit
            t["amount"] += float(p.cost.amount)
        jobs_out.append({"name": j["name"], "device": dev_name, "provider": dev["provider"], "backend": dev["backend"],
                         "pinned": j["device"] is not None, "remote": remote, "shots": j["shots"],
                         "deps": [m["jobs"][k]["name"] for k in j["deps"]], "level": j["level"], "seed": j["seed"],
                         "cost": p.cost.to_dict(), "cost_summary": p.cost.summary(), "compiled": p.compiled.summary(),
                         "state": PLANNED, "job_id": None, "message": None, "qasm": j["qasm"]})
    return {"format": SCHEDULE_FORMAT, "jobs": jobs_out, "devices": m["devices"], "totals": list(totals.values()),
            "placement_notes": notes, "requires_confirmation": any(j["remote"] for j in jobs_out)}


def check_caps(plan: dict) -> None:
    """QM-E956 unless every remote device that got a job has a cap its estimates fit under."""
    for t in plan["totals"]:
        if not t["remote"]:
            continue
        where = f"device '{t['device']}' ({t['provider']} / {t['backend']})"
        if t["max_cost"] is None:
            raise HardwareError(E_LIMIT, f"{where} is remote and has no max_cost: {t['jobs']} job(s) would be "
                                "submitted without a cost cap",
                                "add \"max_cost\" to that device, in the provider's unit (the plan shows the estimate)",
                                details={"plan": public(plan)})
        if not t["priced"]:
            raise HardwareError(E_LIMIT, f"max_cost cannot be enforced for {where}: the provider gives no cost "
                                "estimate to compare it with",
                                "run those jobs one at a time with `run`, where the provider's own limits apply",
                                details={"plan": public(plan)})
        if t["amount"] > t["max_cost"]:
            raise HardwareError(E_LIMIT, f"the jobs placed on {where} are estimated at {t['amount']:.4g} "
                                f"{t['unit']}, above its max_cost {t['max_cost']:g}",
                                "lower the shots, move jobs to another device, or raise max_cost only if that "
                                "cost is intended", details={"plan": public(plan)})


def public(record: dict) -> dict:
    """A record or plan without the circuit texts (what the CLI prints)."""
    out = {k: v for k, v in record.items() if k != "jobs"}
    out["jobs"] = [{k: v for k, v in j.items() if k != "qasm"} for j in record["jobs"]]
    return out


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------
def store_dir() -> Path:
    d = job_store.store_dir().parent / "schedules"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _record_path(schedule_id: str) -> Path:
    if not re.fullmatch(r"sched-[0-9a-f]{12}", schedule_id):
        raise HardwareError(E_UNKNOWN_JOB, f"'{schedule_id}' is not a schedule id",
                            "schedule ids look like sched-0123456789ab; `schedule run` prints one")
    return store_dir() / f"{schedule_id}.json"


def save_record(record: dict) -> Path:
    path = _record_path(record["schedule_id"])
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(record, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return path


def load_record(schedule_id: str) -> dict:
    path = _record_path(schedule_id)
    if not path.exists():
        raise HardwareError(E_UNKNOWN_JOB, f"no schedule '{schedule_id}' in the local store ({path.parent})")
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------
def _provider(record: dict, job: dict, providers: dict[str, Any] | None):
    if providers and job["device"] in providers:
        return providers[job["device"]]
    dev = next(d for d in record["devices"] if d["name"] == job["device"])
    return get_provider(dev["provider"], **dev["options"])


def _spent(record: dict, device: str) -> float:
    """Estimated cost already committed on `device`: jobs submitted or finished."""
    return sum(float(j["cost"]["amount"]) for j in record["jobs"]
               if j["device"] == device and j["state"] in (SUBMITTED, FINISHED) and j["cost"]["unit"] != "free")


def advance(record: dict, submit: bool = True, providers: dict[str, Any] | None = None) -> dict:
    """Refresh the states of submitted jobs, then (if `submit`) send every planned job
    whose dependencies are done. A remote job is sent only if the record is confirmed.
    Saves and returns the record."""
    by_name = {j["name"]: j for j in record["jobs"]}
    caps = {d["name"]: d["max_cost"] for d in record["devices"]}
    for job in record["jobs"]:
        if job["state"] != SUBMITTED:
            continue
        try:
            st = runner.job_status(job["job_id"], provider=_provider(record, job, providers))["status"]
        except HardwareError as exc:
            job["message"] = str(exc)  # cannot be read now: still counted as submitted
            continue
        if st == DONE:
            job["state"] = FINISHED
        elif st in (ERROR, CANCELLED):
            job["state"], job["message"] = FAILED, f"the provider reports {st}"
    changed = True
    while changed:
        changed = False
        for job in record["jobs"]:
            if job["state"] != PLANNED:
                continue
            deps = [by_name[n] for n in job["deps"]]
            failed = [d["name"] for d in deps if d["state"] in (FAILED, SKIPPED)]
            if failed:
                job["state"], job["message"] = SKIPPED, f"not submitted: dependency {failed[0]} is {by_name[failed[0]]['state']}"
                changed = True
                continue
            if not submit or any(d["state"] != FINISHED for d in deps):
                continue
            if job["remote"] and not record["confirmed"]:
                continue
            cap = caps.get(job["device"])
            remaining = None if cap is None else max(cap - _spent(record, job["device"]), 0.0)
            try:
                out = runner.run(job["qasm"], _provider(record, job, providers), job["backend"], job["shots"],
                                 job["level"], job["seed"], confirm=bool(record["confirmed"]),
                                 max_cost=remaining if job["remote"] else None, wait=False)
            except HardwareError as exc:
                job["state"], job["message"] = FAILED, str(exc)
                changed = True
                continue
            job["job_id"] = out["job_id"]
            job["state"] = FINISHED if out.get("counts") is not None or out.get("status") == DONE else SUBMITTED
            if out.get("status") in (ERROR, CANCELLED):
                job["state"], job["message"] = FAILED, f"the provider reports {out['status']}"
            changed = True
    record["updated_at"] = time.time()
    save_record(record)
    return record


def start(manifest: Any, confirm: bool = False, base_dir: str | os.PathLike | None = None,
          providers: dict[str, Any] | None = None) -> dict:
    """Plan, check the gates, store the record and submit the jobs that can go now.

    QM-E957 (with the plan) when a job would leave this machine and `confirm` is false;
    QM-E956 when a remote device has no usable cap or its estimates exceed it. In both
    cases nothing is submitted and no record is written."""
    plan = plan_schedule(manifest, base_dir, providers)
    if plan["requires_confirmation"]:
        check_caps(plan)
        if not confirm:
            remote = [j for j in plan["jobs"] if j["remote"]]
            raise HardwareError(E_CONFIRM, f"not submitted: {len(remote)} of {len(plan['jobs'])} job(s) go to remote "
                                f"backends ({', '.join(sorted({j['backend'] for j in remote}))})",
                                details={"plan": public(plan)})
    record = dict(plan)
    record.update({"schedule_id": f"sched-{uuid.uuid4().hex[:12]}", "created_at": time.time(),
                   "confirmed": bool(confirm)})
    save_record(record)
    return advance(record, submit=True, providers=providers)


def is_final(record: dict) -> bool:
    return all(j["state"] in FINAL for j in record["jobs"])


def wait(record: dict, timeout: float = 600.0, poll: float = 5.0, providers: dict[str, Any] | None = None) -> dict:
    """Advance until every job is final or `timeout` seconds pass."""
    deadline = time.monotonic() + timeout
    while not is_final(record) and time.monotonic() < deadline:
        time.sleep(poll)
        record = advance(record, submit=True, providers=providers)
    return record


def results(record: dict, providers: dict[str, Any] | None = None) -> dict:
    """Counts of every finished job; the others are listed with their state."""
    rows = []
    for job in record["jobs"]:
        row = {"name": job["name"], "device": job["device"], "state": job["state"], "job_id": job["job_id"],
               "message": job["message"]}
        if job["state"] == FINISHED:
            try:
                res = runner.job_result(job["job_id"], provider=_provider(record, job, providers))
                row.update({"counts": res["counts"], "bit_order": res["bit_order"]})
            except HardwareError as exc:
                if exc.code != E_JOB:
                    raise
                row["message"] = str(exc)
        rows.append(row)
    return {"schedule_id": record["schedule_id"], "final": is_final(record), "jobs": rows}
