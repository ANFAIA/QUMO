"""Python bindings of the native hardware clients (CPython extension built from Mojo).

    mojo build -I . -I plugins/hardware/native --emit shared-lib -o build/qumo_hw_py.so plugins/hardware/native/qumo_hw_py.mojo

The vendor clients of `qumo_hw` (IonQ, IBM, Quantinuum, SpeQtrum, qBraid) as plain functions:
strings, numbers and lists in, strings, tuples and dicts out. No QUMO type crosses this
module, so it shares nothing with `qumo_py` at run time; the hardware plugin
(`plugins/hardware/qumo_hardware`) loads both. It is a separate extension so that the core
one (`build/qumo_py.so`, `python/qumo_py.mojo`) is built from `qumo/` alone and names no vendor.

Conventions are those of `qumo_py`: every function has a docstring whose first line is its
call signature, and errors are raised as `Exception("QM-Exxx: message. Hint: ...")`.
"""

from std.python import PythonObject, Python
from std.python.bindings import PythonModuleBuilder
from std.os import abort, setenv, unsetenv
from std.collections import Dict

from qumo_hw.qbraid_api import qbraid_devices, qbraid_device, qbraid_cost_estimate, qbraid_submit, qbraid_job, qbraid_result_counts, qbraid_cancel, QbraidDevice
from qumo_hw.quantinuum_api import qtm_native_circuit, qtm_hqc, qtm_submit, qtm_status, qtm_result, qtm_devices
from qumo_hw.ibm_api import ibm_backends, ibm_target, ibm_isa_payload, ibm_submit, ibm_status, ibm_result, ibm_job_usage_seconds
from qumo_hw.speqtrum_api import (
    SpeQtrumAuth, checked_base, payload_document, unsafe_construct, decode_result,
    speqtrum_devices, speqtrum_execute, speqtrum_status, speqtrum_result,
)
from qumo_hw.ionq_api import ionq_request, ionq_counts, ionq_submit, ionq_status, ionq_result, ionq_backends


def py_ionq_request(text: PythonObject, shots: PythonObject, noise: PythonObject, seed: PythonObject,
                    name: PythonObject) raises -> PythonObject:
    """OpenQASM 2 -> (IonQ ionq.circuit.v1 JSON, clbit->qubit map, num_clbits, dense qubits)."""
    var r = ionq_request(String(py=text), Int(py=shots), String(py=noise), Int(py=seed), String(py=name))
    var qmap = Python.list()
    for v in r.clbit_qubit:
        qmap.append(v)
    return Python.tuple(String(r.body), qmap, r.num_clbits, r.dense_qubits)


def py_ionq_counts(keys: PythonObject, probs: PythonObject, clbit_qubit: PythonObject, shots: PythonObject,
                   seed: PythonObject) raises -> PythonObject:
    """IonQ histogram (lists of outcome ints and probabilities) -> counts dict over the clbits."""
    var p = List[Float64]()
    for v in probs:
        p.append(Float64(py=v))
    return _py_counts(ionq_counts(_int_list(keys), p, _int_list(clbit_qubit), Int(py=shots), UInt64(Int(py=seed))))


def _int_list(obj: PythonObject) raises -> List[Int]:
    var out = List[Int]()
    for v in obj:
        out.append(Int(py=v))
    return out^


def _py_int_list(vals: List[Int]) raises -> PythonObject:
    var out = Python.list()
    for v in vals:
        out.append(v)
    return out


def _py_counts(counts: Dict[String, Int]) raises -> PythonObject:
    var d = Python.dict()
    for kv in counts.items():
        d[kv.key] = kv.value
    return d


def py_ionq_submit(text: PythonObject, shots: PythonObject, noise: PythonObject, seed: PythonObject,
                   name: PythonObject) raises -> PythonObject:
    """Native IonQ submission (POST /jobs; key read from IONQ_API_KEY in Mojo) -> (job id, clbit->qubit map, num_clbits, dense qubits)."""
    var r = ionq_submit(String(py=text), Int(py=shots), String(py=noise), Int(py=seed), String(py=name))
    return Python.tuple(String(r.job_id), _py_int_list(r.request.clbit_qubit), r.request.num_clbits,
                        r.request.dense_qubits)


def py_ionq_status(job_id: PythonObject) raises -> PythonObject:
    """Native GET /jobs/<id> -> QUMO state name."""
    return PythonObject(ionq_status(String(py=job_id)))


def py_ionq_result(job_id: PythonObject, clbit_qubit: PythonObject, shots: PythonObject,
                   seed: PythonObject) raises -> PythonObject:
    """Native GET of the probability histogram, sampled into counts."""
    return _py_counts(ionq_result(String(py=job_id), _int_list(clbit_qubit), Int(py=shots), UInt64(Int(py=seed))))


def py_ionq_backends() raises -> PythonObject:
    """Native GET /backends -> list of (name, status, qubits)."""
    var out = Python.list()
    for r in ionq_backends():
        out.append(Python.tuple(String(r.name), String(r.status), r.qubits))
    return out


def _spq_auth(base: PythonObject, user: PythonObject, key: PythonObject, aud: PythonObject) raises -> SpeQtrumAuth:
    return SpeQtrumAuth(checked_base(String(py=base)), String(py=user), String(py=key), String(py=aud))


def py_spq_payload_document(backend: PythonObject, shots: PythonObject, qasm: PythonObject, nq: PythonObject,
                            nc: PythonObject, initial: PythonObject, final: PythonObject, mclbits: PythonObject,
                            mqubits: PythonObject, auto: PythonObject) raises -> PythonObject:
    """qumo.payload.v1 document (byte-identical to the Python fallback)."""
    return PythonObject(payload_document(String(py=backend), Int(py=shots), String(py=qasm), Int(py=nq), Int(py=nc),
                                         _int_list(initial), _int_list(final), _int_list(mclbits), _int_list(mqubits),
                                         Bool(py=auto)))


def py_spq_unsafe_construct(text: PythonObject) raises -> PythonObject:
    return PythonObject(unsafe_construct(String(py=text)))


def py_spq_decode_result(encoded: PythonObject, job_id: PythonObject) raises -> PythonObject:
    return _py_counts(decode_result(String(py=encoded), String(py=job_id)))


def py_spq_devices(base: PythonObject, user: PythonObject, key: PythonObject, aud: PythonObject) raises -> PythonObject:
    var out = Python.list()
    var auth = _spq_auth(base, user, key, aud)
    for d in speqtrum_devices(auth):
        out.append(Python.tuple(String(d.code), d.nqubits, String(d.status), String(d.notes)))
    return out


def py_spq_execute(base: PythonObject, user: PythonObject, key: PythonObject, aud: PythonObject, device: PythonObject,
                   document: PythonObject, shots: PythonObject) raises -> PythonObject:
    var auth = _spq_auth(base, user, key, aud)
    return PythonObject(speqtrum_execute(auth, String(py=device), String(py=document), Int(py=shots)))


def py_spq_status(base: PythonObject, user: PythonObject, key: PythonObject, aud: PythonObject,
                  job_id: PythonObject) raises -> PythonObject:
    var auth = _spq_auth(base, user, key, aud)
    return PythonObject(speqtrum_status(auth, String(py=job_id)))


def py_spq_result(base: PythonObject, user: PythonObject, key: PythonObject, aud: PythonObject,
                  job_id: PythonObject) raises -> PythonObject:
    var auth = _spq_auth(base, user, key, aud)
    return _py_counts(speqtrum_result(auth, String(py=job_id)))


def _str_list(obj: PythonObject) raises -> List[String]:
    var out = List[String]()
    for v in obj:
        out.append(String(py=v))
    return out^


def _py_float_list(vals: List[Float64]) raises -> PythonObject:
    var out = Python.list()
    for v in vals:
        out.append(v)
    return out


def py_ibm_backends(account: PythonObject, instance: PythonObject) raises -> PythonObject:
    var out = Python.list()
    for r in ibm_backends(String(py=account), String(py=instance)):
        out.append(Python.tuple(String(r.name), r.qubits, String(r.status), r.pending))
    return out


def py_ibm_target(account: PythonObject, instance: PythonObject, backend: PythonObject,
                  fractional: PythonObject) raises -> PythonObject:
    var t = ibm_target(String(py=account), String(py=instance), String(py=backend), Bool(py=fractional))
    var d = Python.dict()
    d["name"] = String(t.name)
    d["num_qubits"] = t.num_qubits
    var basis = Python.list()
    for g in t.basis:
        basis.append(String(g))
    d["basis"] = basis
    d["edges"] = _py_int_list(t.edges)
    d["edge_errors"] = _py_float_list(t.edge_errors)
    d["symmetric"] = t.symmetric
    d["err_1q"] = t.err_1q
    d["err_2q"] = t.err_2q
    d["err_ro"] = t.err_ro
    d["dur_1q"] = t.dur_1q
    d["dur_2q"] = t.dur_2q
    d["dur_ro"] = t.dur_ro
    d["readout"] = _py_float_list(t.readout)
    d["max_shots"] = t.max_shots
    d["simulator"] = t.simulator
    d["processor"] = String(t.processor)
    d["dt"] = t.dt
    d["rep_delay"] = t.rep_delay
    d["fractional"] = t.fractional
    d["native_2q"] = String(t.native_2q)
    d["faulty_qubits"] = _py_int_list(t.faulty_qubits)
    d["faulty_edges"] = t.faulty_edges
    return d


def py_ibm_isa_payload(qasm: PythonObject, num_qubits: PythonObject, basis: PythonObject, edges: PythonObject,
                       symmetric: PythonObject, d1: PythonObject, d2: PythonObject, dr: PythonObject) raises -> PythonObject:
    var p = ibm_isa_payload(String(py=qasm), Int(py=num_qubits), _str_list(basis), _int_list(edges), Bool(py=symmetric),
                            Float64(py=d1), Float64(py=d2), Float64(py=dr))
    return Python.tuple(String(p.qasm3), p.duration_s, p.two_qubit_gates, p.active_qubits)


def py_ibm_submit(account: PythonObject, instance: PythonObject, backend: PythonObject, qasm3: PythonObject,
                  shots: PythonObject, cap: PythonObject) raises -> PythonObject:
    return PythonObject(ibm_submit(String(py=account), String(py=instance), String(py=backend), String(py=qasm3),
                                   Int(py=shots), Int(py=cap)))


def py_ibm_status(account: PythonObject, instance: PythonObject, job_id: PythonObject) raises -> PythonObject:
    var st = ibm_status(String(py=account), String(py=instance), String(py=job_id))
    return Python.tuple(String(st.state), String(st.reason))


def py_ibm_result(account: PythonObject, instance: PythonObject, job_id: PythonObject,
                  num_clbits: PythonObject) raises -> PythonObject:
    return _py_counts(ibm_result(String(py=account), String(py=instance), String(py=job_id), Int(py=num_clbits)))


def py_ibm_job_usage_seconds(account: PythonObject, instance: PythonObject, job_id: PythonObject) raises -> PythonObject:
    return PythonObject(ibm_job_usage_seconds(String(py=account), String(py=instance), String(py=job_id)))


def py_qtm_native_circuit(qasm: PythonObject) raises -> PythonObject:
    """Compiled OpenQASM 2 -> (pytket circuit JSON, n_qubits, n_clbits, n1q, n2q, n_measure_reset)."""
    var c = qtm_native_circuit(String(py=qasm))
    var regs = Python.list()
    for r in c.registers:
        regs.append(String(r))
    return Python.tuple(String(c.json), c.n_qubits, c.n_clbits, c.n1q, c.n2q, c.n_measure_reset, regs)


def py_qtm_submit(device: PythonObject, project: PythonObject, name: PythonObject, qasm: PythonObject,
                  shots: PythonObject, max_cost: PythonObject) raises -> PythonObject:
    var r = qtm_submit(String(py=device), String(py=project), String(py=name), String(py=qasm), Int(py=shots),
                       Float64(py=max_cost))
    return Python.tuple(String(r.job_id), String(r.project_id), String(r.circuit_id))


def py_qtm_status(job_id: PythonObject) raises -> PythonObject:
    var st = qtm_status(String(py=job_id))
    return Python.tuple(String(st.state), String(st.detail))


def py_qtm_result(job_id: PythonObject, num_clbits: PythonObject) raises -> PythonObject:
    return _py_counts(qtm_result(String(py=job_id), Int(py=num_clbits)))


def py_qtm_devices() raises -> PythonObject:
    var out = Python.list()
    for d in qtm_devices():
        out.append(Python.tuple(String(d.name), d.qubits))
    return out


def _qbraid_device_dict(d: QbraidDevice) raises -> PythonObject:
    var out = Python.dict()
    out["qrn"] = String(d.qrn)
    out["name"] = String(d.name)
    out["vendor"] = String(d.vendor)
    out["device_type"] = String(d.device_type)
    out["status"] = String(d.status)
    out["qubits"] = d.qubits
    out["paradigm"] = String(d.paradigm)
    var ins = Python.list()
    for x in d.run_input_types:
        ins.append(String(x))
    out["run_input_types"] = ins
    out["per_task"] = d.per_task
    out["per_shot"] = d.per_shot
    out["per_minute"] = d.per_minute
    out["pricing_model"] = String(d.pricing_model)
    out["queue_depth"] = d.queue_depth
    return out


def py_qbraid_devices() raises -> PythonObject:
    var out = Python.list()
    for d in qbraid_devices():
        out.append(_qbraid_device_dict(d))
    return out


def py_qbraid_device(qrn: PythonObject) raises -> PythonObject:
    return _qbraid_device_dict(qbraid_device(String(py=qrn)))


def py_qbraid_cost_estimate(qrn: PythonObject, shots: PythonObject) raises -> PythonObject:
    var q = qbraid_cost_estimate(String(py=qrn), Int(py=shots))
    return Python.tuple(q.available, q.credits, String(q.reason))


def py_qbraid_submit(qrn: PythonObject, fmt: PythonObject, program: PythonObject, shots: PythonObject,
                     name: PythonObject) raises -> PythonObject:
    return PythonObject(qbraid_submit(String(py=qrn), String(py=fmt), String(py=program), Int(py=shots), String(py=name)))


def py_qbraid_job(job_qrn: PythonObject) raises -> PythonObject:
    var j = qbraid_job(String(py=job_qrn))
    return Python.tuple(String(j.status), String(j.raw_status), String(j.message), j.cost)


def py_qbraid_result_counts(job_qrn: PythonObject) raises -> PythonObject:
    return _py_counts(qbraid_result_counts(String(py=job_qrn)))


def py_qbraid_cancel(job_qrn: PythonObject) raises -> PythonObject:
    qbraid_cancel(String(py=job_qrn))
    return PythonObject(None)


def _restore_host_environment():
    """Put those variables back to the host interpreter's values.

    `os.environ` is a snapshot taken when the interpreter started, so it holds
    the user's original values: restore each one, or unset it if the user had
    not set it. Errors are ignored: the module must still import."""
    try:
        var environ = Python.import_module("os").environ
        var keys: List[String] = ["PYTHONEXECUTABLE", "PYTHONPATH", "PYTHONHOME", "MOJO_PYTHON_LIBRARY"]
        for key in keys:
            if Bool(environ.__contains__(key)):
                _ = setenv(key, String(py=environ[key]), True)
            else:
                _ = unsetenv(key)
    except:
        pass


@export
def PyInit_qumo_hw_py() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("qumo_hw_py")
        m.def_function[py_ionq_request]("ionq_request", docstring="ionq_request(qasm2_text, shots, noise, seed, name) -> (json_body, clbit_to_qubit, num_clbits, dense_qubits)\n\nIonQ ionq.circuit.v1 request for a compiled circuit.")
        m.def_function[py_ionq_counts]("ionq_counts", docstring="ionq_counts(keys, probs, clbit_qubit, shots, seed) -> dict\n\nIonQ probability histogram -> counts over the classical bits.")
        m.def_function[py_ionq_submit]("ionq_submit", docstring="ionq_submit(qasm2_text, shots, noise, seed, name) -> (job_id, clbit_to_qubit, num_clbits, dense_qubits)\n\nNative IonQ submission (key read from IONQ_API_KEY).")
        m.def_function[py_ionq_status]("ionq_status", docstring="ionq_status(job_id) -> str")
        m.def_function[py_ionq_result]("ionq_result", docstring="ionq_result(job_id, clbit_qubit, shots, seed) -> dict")
        m.def_function[py_ionq_backends]("ionq_backends", docstring="ionq_backends() -> list\n\n[(name, status, qubits), ...].")
        m.def_function[py_spq_payload_document]("speqtrum_payload_document", docstring="speqtrum_payload_document(backend, shots, qasm, num_qubits, num_clbits, initial, final, measure_clbits, measure_qubits, auto) -> str\n\nqumo.payload.v1 document.")
        m.def_function[py_spq_unsafe_construct]("speqtrum_unsafe_construct", docstring="speqtrum_unsafe_construct(text) -> str")
        m.def_function[py_spq_decode_result]("speqtrum_decode_result", docstring="speqtrum_decode_result(encoded, job_id) -> dict")
        m.def_function[py_spq_devices]("speqtrum_devices", docstring="speqtrum_devices(base, user, key, audience) -> list\n\n[(code, qubits, status, notes), ...].")
        m.def_function[py_spq_execute]("speqtrum_execute", docstring="speqtrum_execute(base, user, key, audience, device, document, shots) -> str\n\nSubmit; returns the job id.")
        m.def_function[py_spq_status]("speqtrum_status", docstring="speqtrum_status(base, user, key, audience, job_id) -> str")
        m.def_function[py_spq_result]("speqtrum_result", docstring="speqtrum_result(base, user, key, audience, job_id) -> dict")
        m.def_function[py_ibm_backends]("ibm_backends", docstring="ibm_backends(account, instance) -> list\n\n[(name, qubits, status, pending_jobs), ...].")
        m.def_function[py_ibm_target]("ibm_target", docstring="ibm_target(account, instance, backend, fractional) -> dict\n\nCoupling map, basis and calibration of an IBM backend.")
        m.def_function[py_ibm_isa_payload]("ibm_isa_payload", docstring="ibm_isa_payload(qasm, num_qubits, basis, edges, symmetric, d1, d2, dr) -> (qasm3, duration_s, two_qubit_gates, active_qubits)")
        m.def_function[py_ibm_submit]("ibm_submit", docstring="ibm_submit(account, instance, backend, qasm3, shots, cap) -> str\n\nSubmit; returns the job id.")
        m.def_function[py_ibm_status]("ibm_status", docstring="ibm_status(account, instance, job_id) -> (state, reason)")
        m.def_function[py_ibm_result]("ibm_result", docstring="ibm_result(account, instance, job_id, num_clbits) -> dict")
        m.def_function[py_ibm_job_usage_seconds]("ibm_job_usage_seconds", docstring="ibm_job_usage_seconds(account, instance, job_id) -> float (-1 if not reported)")
        m.def_function[py_qtm_native_circuit]("quantinuum_native_circuit", docstring="quantinuum_native_circuit(qasm2_text) -> (pytket_json, n_qubits, n_clbits, n1q, n2q, n_measure_reset, registers)")
        m.def_function[py_qtm_submit]("quantinuum_submit", docstring="quantinuum_submit(device, project, name, qasm, shots, max_cost) -> (job_id, project_id, circuit_id)")
        m.def_function[py_qtm_status]("quantinuum_status", docstring="quantinuum_status(job_id) -> (state, detail)")
        m.def_function[py_qtm_result]("quantinuum_result", docstring="quantinuum_result(job_id, num_clbits) -> dict")
        m.def_function[py_qtm_devices]("quantinuum_devices", docstring="quantinuum_devices() -> list\n\n[(name, qubits), ...].")
        m.def_function[py_qbraid_devices]("qbraid_devices", docstring="qbraid_devices() -> list\n\nDevices of the qBraid account as dicts (qrn, vendor, status, qubits, run_input_types, prices).")
        m.def_function[py_qbraid_device]("qbraid_device", docstring="qbraid_device(qrn) -> dict\n\nOne qBraid device record (QRN vendor:provider:type:name).")
        m.def_function[py_qbraid_cost_estimate]("qbraid_cost_estimate", docstring="qbraid_cost_estimate(qrn, shots) -> (available, credits, reason)\n\nqBraid's own quote in credits (1 credit = 0.01 USD).")
        m.def_function[py_qbraid_submit]("qbraid_submit", docstring="qbraid_submit(qrn, format, program, shots, name) -> job_qrn\n\nSubmit one program to a qBraid device; the API key is read from QBRAID_API_KEY.")
        m.def_function[py_qbraid_job]("qbraid_job", docstring="qbraid_job(job_qrn) -> (state, raw_status, message, cost)\n\nqBraid job state: QUEUED, RUNNING, DONE, ERROR, CANCELLED or UNKNOWN.")
        m.def_function[py_qbraid_result_counts]("qbraid_result_counts", docstring="qbraid_result_counts(job_qrn) -> dict\n\nmeasurementCounts of a completed gate-model job.")
        m.def_function[py_qbraid_cancel]("qbraid_cancel", docstring="qbraid_cancel(job_qrn) -> None\n\nCancel a qBraid job.")
        var mod = m.finalize()
        _restore_host_environment()
        return mod
    except e:
        abort(String("error creating qumo_hw_py module: ", e))
