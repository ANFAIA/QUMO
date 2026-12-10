#!/usr/bin/env python3
"""Weekly drift check of the external APIs behind plugins/hardware.

Compares what each provider publishes today with the committed snapshot.json:

* openapi: the request and response fields of the operations QUMO calls;
* live:    the HTTP status of an unauthenticated GET (reachability and auth rule), and for
           public endpoints the field names of the answer;
* sdk:     the newest release of the vendor's own client and the hashes of its protocol
           modules (the reference our native clients were written against).

It sends no credentials, submits nothing, and only reads downloaded wheels (never runs them).

    python provider_watch.py                 # report; exit 0 same, 1 changed, 2 could not check
    python provider_watch.py --update        # accept the current state as the new snapshot
    python provider_watch.py --only ibm      # one provider
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "snapshot.json"
USER_AGENT = "qumo-provider-watch/1"
MAX_BYTES = 64 * 1024 * 1024
MAX_DEPTH = 6

PROVIDERS: dict[str, dict] = {
    "ibm": {
        "client": "native/qumo_hw/ibm_api.mojo, qumo_hardware/ibm.py",
        "docs": "https://quantum.cloud.ibm.com/docs/api/qiskit-runtime-rest",
        "openapi": {
            "url": "https://quantum.cloud.ibm.com/api/openapi.json",
            "operations": [
                "get /v1/backends", "get /v1/backends/{id}/configuration", "get /v1/backends/{id}/properties",
                "post /v1/jobs", "get /v1/jobs/{id}", "get /v1/jobs/{id}/results",
            ],
        },
        "live": {"url": "https://quantum.cloud.ibm.com/api/v1/backends"},
        "sdk": {"qiskit-ibm-runtime": ["qiskit_ibm_runtime/api/"]},
    },
    "quantinuum": {
        "client": "native/qumo_hw/quantinuum_api.mojo, qumo_hardware/quantinuum.py",
        "docs": "https://nexus.quantinuum.com/openapi.json",
        "openapi": {
            "url": "https://nexus.quantinuum.com/openapi.json",
            "operations": [
                "post /auth/tokens/refresh/", "get /api/projects/v1beta2", "post /api/projects/v1beta2",
                "post /api/circuits/v1beta2", "post /api/jobs/v1beta3", "get /api/jobs/v1beta3/{job_id}",
                "get /api/results/v1beta3/{result_id}", "get /api/v5/available_devices",
            ],
        },
        "live": {"url": "https://nexus.quantinuum.com/api/projects/v1beta2"},
        "sdk": {"qnexus": ["qnexus/client/"]},
    },
    "qbraid": {
        "client": "native/qumo_hw/qbraid_api.mojo, qumo_hardware/qbraid.py",
        "docs": "https://docs.qbraid.com/openapi-v2.json",
        "openapi": {
            "url": "https://docs.qbraid.com/openapi-v2.json",
            "operations": [
                "get /devices", "get /devices/{device_qrn}", "get /jobs/cost-estimate", "post /jobs",
                "get /jobs/{job_qrn}", "get /jobs/{job_qrn}/result", "post /jobs/{job_qrn}/cancel",
            ],
        },
        "live": {"url": "https://api-v2.qbraid.com/api/v1/devices"},
        "sdk": {"qbraid": ["qbraid/runtime/native/"]},
    },
    "ionq": {
        "client": "native/qumo_hw/ionq_api.mojo, qumo_hardware/ionq.py, qumo_hardware/ionq_sdk.py",
        "docs": "https://docs.ionq.com/",
        "live": {"url": "https://api.ionq.co/v0.4/backends", "fields": True},
        "sdk": {"qiskit-ionq": ["qiskit_ionq/ionq_client.py", "qiskit_ionq/helpers.py", "qiskit_ionq/ionq_job.py"]},
    },
    "pasqal": {
        "client": "native/qumo_hw/pasqal_api.mojo",
        "docs": "https://github.com/pasqal-io/pasqal-cloud",
        "live": {"url": "https://apis.pasqal.cloud/core-fast/api/v1/devices/specs"},
        "sdk": {"pasqal-cloud": ["pasqal_cloud/"]},
    },
    "speqtrum": {
        # no public default URL (QUMO_SPEQTRUM_URL is set by the user): the vendor SDK is the only reference
        "client": "native/qumo_hw/speqtrum_api.mojo, qumo_hardware/speqtrum.py",
        "docs": "https://github.com/qilimanjaro-tech/qilisdk",
        "sdk": {"qilisdk": ["qilisdk/speqtrum/"]},
    },
}


class CheckError(Exception):
    """A source could not be read: not the same thing as a change."""


def fetch(url: str) -> tuple[int, bytes]:
    if not url.startswith("https://"):
        raise CheckError(f"refusing non-https URL {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read(MAX_BYTES + 1)
            status = r.status
    except urllib.error.HTTPError as e:
        return e.code, b""
    except OSError as e:
        raise CheckError(f"{url}: {e}") from None
    if len(body) > MAX_BYTES:
        raise CheckError(f"{url}: larger than {MAX_BYTES} bytes")
    return status, body


def fetch_json(url: str) -> dict:
    status, body = fetch(url)
    if status != 200:
        raise CheckError(f"{url}: HTTP {status}")
    try:
        return json.loads(body)
    except ValueError:
        raise CheckError(f"{url}: not JSON") from None


def _walk(spec: dict, node: dict, path: str, out: set[str], seen: tuple, depth: int) -> None:
    """Flatten a JSON schema into 'path: type' lines. Descriptions and examples are ignored."""
    if not isinstance(node, dict) or depth > MAX_DEPTH:
        return
    ref = node.get("$ref")
    if ref:
        if ref in seen:
            return
        target = spec
        for part in ref.lstrip("#/").split("/"):
            target = target.get(part, {})
        _walk(spec, target, path, out, seen + (ref,), depth)
        return
    for key in ("allOf", "anyOf", "oneOf"):
        for sub in node.get(key, []):
            _walk(spec, sub, path, out, seen, depth)
    kind = node.get("type")
    if kind:
        out.add(f"{path}: {'|'.join(kind) if isinstance(kind, list) else kind}")
    for value in node.get("enum", []):
        out.add(f"{path} = {value!r}")
    if "const" in node:
        out.add(f"{path} = {node['const']!r}")
    required = set(node.get("required", []))
    for name, sub in node.get("properties", {}).items():
        if name in required:
            out.add(f"{path}.{name} (required)")
        _walk(spec, sub, f"{path}.{name}", out, seen, depth + 1)
    if "items" in node:
        _walk(spec, node["items"], f"{path}[]", out, seen, depth + 1)


def operation_fields(spec: dict, operation: str) -> list[str]:
    method, path = operation.split(" ", 1)
    item = spec.get("paths", {}).get(path)
    if not item or method not in item:
        return ["MISSING from the published spec"]
    op = item[method]
    out: set[str] = set()
    for p in item.get("parameters", []) + op.get("parameters", []):
        if "$ref" in p:
            target = spec
            for part in p["$ref"].lstrip("#/").split("/"):
                target = target.get(part, {})
            p = target
        name = f"param {p.get('in')}.{p.get('name')}"
        out.add(name + (" (required)" if p.get("required") else ""))
        _walk(spec, p.get("schema", {}), name, out, (), 0)
    for media in op.get("requestBody", {}).get("content", {}).values():
        _walk(spec, media.get("schema", {}), "request", out, (), 0)
    for code, response in op.get("responses", {}).items():
        if not str(code).startswith("2"):
            continue
        out.add(f"response {code}")
        for media in response.get("content", {}).values():
            _walk(spec, media.get("schema", {}), f"response {code}", out, (), 0)
    return sorted(out)


def field_names(value, path: str = "$", out: set[str] | None = None, depth: int = 0) -> list[str]:
    """Key paths of a JSON answer, values dropped (they change from one day to the next)."""
    out = set() if out is None else out
    if depth <= 3 and isinstance(value, dict):
        for key, sub in value.items():
            out.add(f"{path}.{key}")
            field_names(sub, f"{path}.{key}", out, depth + 1)
    elif depth <= 3 and isinstance(value, list):
        for sub in value:
            field_names(sub, f"{path}[]", out, depth + 1)
    return sorted(out)


def sdk_state(package: str, prefixes: list[str]) -> dict:
    info = fetch_json(f"https://pypi.org/pypi/{package}/json")
    version = info["info"]["version"]
    wheels = [u for u in info["urls"] if u["packagetype"] == "bdist_wheel"]
    if not wheels:
        raise CheckError(f"{package} {version}: no wheel on PyPI")
    # prefer the pure-Python wheel; the protocol modules are the same in every platform wheel
    wheel = sorted(wheels, key=lambda u: (not u["filename"].endswith("none-any.whl"), u["filename"]))[0]
    status, body = fetch(wheel["url"])
    if status != 200 or hashlib.sha256(body).hexdigest() != wheel["digests"]["sha256"]:
        raise CheckError(f"{package} {version}: download failed or hash mismatch")
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        files = {
            name: hashlib.sha256(z.read(name)).hexdigest()[:16]
            for name in sorted(z.namelist())
            if name.endswith(".py") and any(name.startswith(p) for p in prefixes)
        }
    return {"version": version, "files": files}


def current_state(name: str) -> tuple[dict, list[str]]:
    cfg = PROVIDERS[name]
    state: dict = {}
    errors: list[str] = []

    def attempt(section: str, func) -> None:
        try:
            state[section] = func()
        except (CheckError, KeyError, zipfile.BadZipFile) as e:
            errors.append(f"{name} {section}: {e}")

    if "openapi" in cfg:
        def openapi():
            spec = fetch_json(cfg["openapi"]["url"])
            return {op: operation_fields(spec, op) for op in cfg["openapi"]["operations"]}
        attempt("openapi", openapi)
    if "live" in cfg:
        def live():
            status, body = fetch(cfg["live"]["url"])
            result: dict = {"status": status}
            if cfg["live"].get("fields") and status == 200:
                result["fields"] = field_names(json.loads(body))
            return result
        attempt("live", live)
    for package, prefixes in cfg.get("sdk", {}).items():
        attempt(f"sdk {package}", lambda p=package, x=prefixes: sdk_state(p, x))
    return state, errors


def _set_diff(old, new, label: str) -> list[str]:
    old, new = set(old), set(new)
    return [f"{label}: removed `{x}`" for x in sorted(old - new)] + [f"{label}: added `{x}`" for x in sorted(new - old)]


def diff(old: dict, new: dict) -> list[str]:
    """Changes between two states of one provider. A section that failed today is not compared."""
    out: list[str] = []
    for section, now in new.items():
        before = old.get(section)
        if before is None:
            out.append(f"{section}: not in the snapshot")
        elif section == "openapi":
            for op, fields in now.items():
                out += _set_diff(before.get(op, []), fields, f"openapi `{op}`")
        elif section == "live":
            if before["status"] != now["status"]:
                out.append(f"live: HTTP status {before['status']} -> {now['status']}")
            out += _set_diff(before.get("fields", []), now.get("fields", []), "live field")
        else:
            files_old, files_new = before.get("files", {}), now["files"]
            changed = sorted(f for f in files_old.keys() | files_new.keys() if files_old.get(f) != files_new.get(f))
            if before.get("version") != now["version"]:
                out.append(f"{section}: release {before.get('version')} -> {now['version']}"
                           + ("" if changed else " (protocol modules unchanged)"))
            out += [f"{section}: protocol module changed `{f}`" for f in changed]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--update", action="store_true", help="write the current state to snapshot.json")
    ap.add_argument("--only", choices=sorted(PROVIDERS), action="append")
    ap.add_argument("--report", metavar="FILE", help="also write the Markdown report here")
    args = ap.parse_args(argv)

    snapshot = json.loads(SNAPSHOT.read_text()) if SNAPSHOT.exists() else {}
    lines = ["# Provider watch", ""]
    changed = failed = False
    for name in args.only or sorted(PROVIDERS):
        state, errors = current_state(name)
        failed |= bool(errors)
        changes = [] if args.update else diff(snapshot.get(name, {}), state)
        changed |= bool(changes)
        verdict = "CHANGED" if changes else "NOT CHECKED" if errors else "same"
        lines += [f"## {name}: {verdict}", ""]
        if changes or errors:
            cfg = PROVIDERS[name]
            lines += [f"Our client: {cfg['client']}. Reference: {cfg['docs']}", ""]
            lines += [f"- {c}" for c in changes[:80]]
            if len(changes) > 80:
                lines.append(f"- ... and {len(changes) - 80} more")
            lines += [f"- could not check: {e}" for e in errors] + [""]
        if args.update:
            snapshot[name] = {**snapshot.get(name, {}), **state}
    report = "\n".join(lines) + "\n"
    print(report)
    if args.report:
        Path(args.report).write_text(report)
    if args.update:
        SNAPSHOT.write_text(json.dumps(snapshot, indent=1, sort_keys=True) + "\n")
    return 1 if changed else 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
