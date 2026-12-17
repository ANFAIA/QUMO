"""Agent tools for compilation, resource estimation, variational algorithms,
QEC experiments and device-explicit simulation (CPU / GPU).

They are the tools over `qumo.compiler`, `qumo.noise`, `qumo.qec`, the simulators
and the variational algorithms. The name is historical (the file was
`qumo/exec/tools.mojo`): nothing here uses `qumo.exec`, and the PUB primitives and
the `Workflow` orchestrator of that package have no agent tool.

Registered in `qumo.ai.registry.full_registry()`, so they appear in MCP
`tools/list`, `qumo tool <name> '<json>'` and the capabilities document.
Targets are vendor-neutral one-line specs (`qumo.device.target.parse_target`)
or explicit coupling edges + basis names.
"""

from std.time import perf_counter_ns

from qumo.ir.circuit import Circuit
from qumo.ir.pauli import parse_pauli_sum
from qumo.ir.program import Program
from qumo.ir.qasm import to_qasm
from qumo.core.json import JsonWriter, JsonValue
from qumo.core.error_text import find_hint
from qumo.ai.tools import (
    ToolRegistry, ToolResult, ToolContext, tool_ok, arg_circuit, arg_int, arg_max_iterations, arg_program,
    arg_program_params, arg_required, arg_params, write_program_outputs, write_warnings,
)
from qumo.ir.json import write_program_json
from qumo.ir.gates import op_from_name
from qumo.noise.emulate import emulate
from qumo.sim.density import density_evolve
from qumo.compiler.pbc import to_pbc
from qumo.qec.stim_text import from_stim
from qumo.qec.lint import missing_detectors
from qumo.sim.runner import SampleResult
from qumo.gpu.dispatch import sample_on
from qumo.gpu.device import query_gpu, GPU_MIN_QUBITS, parse_gpu_precision
from qumo.device.target import Target, parse_target
from qumo.compiler.pass_manager import transpile, compile_spec, transpile_ai, CompileResult
from qumo.compiler.program_compile import ProgramCompileResult, compile_program, compile_spec_program
from qumo.sim.program_runner import is_clifford_program, sample_program
from qumo.compiler.resources import (
    estimate_resources, estimate_hardware, estimate_fault_tolerant, HardwareProfile,
)
from qumo.algorithms.hamiltonians import Graph
from qumo.algorithms.library import hardware_efficient_ansatz
from qumo.algorithms.variational import vqe, qaoa_maxcut
from qumo.algorithms.gradients import grad_method_from_name
from qumo.qec.experiments import memory_experiment
from qumo.qec.codes import NoiseParams, generate_code
from qumo.qec.dem import detector_error_model


def _float_list(v: JsonValue) raises -> List[Float64]:
    var out = List[Float64]()
    if v.is_defined() and not v.is_null():
        for i in range(len(v)):
            out.append(v.at(i).as_float())
    return out^


def _apply_device_data(args: JsonValue, mut t: Target) raises:
    """`calibration` {error_1q, readout, t1_us, t2_us, edge_errors: [[a, b, e], ...]}
    and `angle_bounds` {"rzz": [lo, hi]}."""
    var cal = args.get("calibration")
    if cal.is_defined() and not cal.is_null():
        t.set_calibration(_float_list(cal.get("error_1q")), List[Float64](), _float_list(cal.get("readout")),
                          _float_list(cal.get("t1_us")), _float_list(cal.get("t2_us")))
        var edges = cal.get("edge_errors")
        if edges.is_defined() and not edges.is_null():
            for i in range(len(edges)):
                var e = edges.at(i)
                t.set_edge_error(e.at(0).as_int(), e.at(1).as_int(), e.at(2).as_float())
    var bounds = args.get("angle_bounds")
    if bounds.is_defined() and not bounds.is_null():
        for name in bounds.keys():
            var k = op_from_name(name)
            if k < 0:
                raise Error("QM-E610: unknown gate '" + name + "' in angle_bounds. Hint: use gate names such as rzz.")
            var b = bounds.get(name)
            t.set_angle_bounds(k, b.at(0).as_float(), b.at(1).as_float())


def _target_from_args(args: JsonValue, n: Int) raises -> Target:
    var t = _target_shape_from_args(args, n)
    _apply_device_data(args, t)
    return t^


def _target_shape_from_args(args: JsonValue, n: Int) raises -> Target:
    var spec = args.get_string("target", "")
    if spec.byte_length() > 0:
        return parse_target(spec)
    var basis = args.get_string("basis", "any")
    var e = args.get("edges")
    var width = args.get_int("num_qubits", n)
    if e.is_defined() and not e.is_null() and len(e) > 0:
        var flat = List[Int]()
        for i in range(len(e)):
            var pair = e.at(i)
            flat.append(pair.at(0).as_int())
            flat.append(pair.at(1).as_int())
        return Target.from_edges(width, flat, basis)
    return Target.all_to_all(width, basis)


def _ms(t0: Int, t1: Int) -> Float64:
    return Float64(t1 - t0) / 1e6


def _transpile_program(p: Program, args: JsonValue) raises -> ToolResult:
    """Compile a program with runtime regions: blocks one by one on one layout, and
    `verify_program` before anything is returned."""
    var t = _target_from_args(args, p.num_qubits())
    var level = arg_int(args, "level", 2, 0, 3)
    var seed = arg_int(args, "seed", 7, 0, 1 << 62)
    var spec = args.get_string("pipeline", "")
    var ai = args.get_bool("ai", False)
    if ai and spec.byte_length() > 0:
        raise Error("QM-E913: 'ai' and 'pipeline' are mutually exclusive. Hint: drop one of them.")
    var t0 = perf_counter_ns()
    var r = compile_spec_program(p, t, spec, seed) if spec.byte_length() > 0 else compile_program(p, t, level, seed, ai)
    var t1 = perf_counter_ns()
    var w = JsonWriter()
    w.begin_object()
    w.kv_raw("target", t.describe())
    w.kv_string("pipeline", r.pipeline)
    w.kv_int("num_qubits", r.program.num_qubits())
    w.kv_string("metrics", String(r.metrics))
    w.kv_int("restored_swaps", r.restored_swaps)
    w.kv_int("blocks_checked", r.blocks_checked)
    w.kv_int("blocks_unchecked", r.blocks_unchecked)
    w.kv_int_list("initial_layout", r.initial_layout)
    w.kv_int_list("final_layout", r.final_layout)
    if args.get_bool("include_qasm", True):
        w.kv_string("qasm", to_qasm(r.program))
    if args.get_bool("include_program", False):
        w.key("program")
        write_program_json(r.program, w)
    w.kv_float("compile_ms", _ms(t0, t1))
    w.end_object()
    return tool_ok(w.finish())


def _transpile_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    var warnings = List[String]()
    var p = arg_program(args, warnings)
    var flat = p.try_flatten()
    if not flat:
        return _transpile_program(p, args)
    var c = flat.take()
    var t = _target_from_args(args, c.num_qubits)
    var level = arg_int(args, "level", 2, 0, 3)
    var seed = arg_int(args, "seed", 7, 0, 1 << 62)
    var t0 = perf_counter_ns()
    var spec = args.get_string("pipeline", "")
    var ai = args.get_bool("ai", False)
    var ai_level = arg_int(args, "ai_level", 2, 1, 3)
    if ai and spec.byte_length() > 0:
        raise Error("QM-E913: 'ai' and 'pipeline' are mutually exclusive. Hint: drop 'ai' and add AI passes (linear_synth, perm_synth, clifford_synth, pauli_network, route(sabre,policy=auto)) to the pipeline, or drop 'pipeline'.")
    var r: CompileResult
    if spec.byte_length() > 0:
        r = compile_spec(c, t, spec, seed)
    elif ai:
        r = transpile_ai(c, t, ai_level, seed)
    else:
        r = transpile(c, t, level, seed)
    var t1 = perf_counter_ns()
    var w = JsonWriter()
    w.begin_object()
    w.kv_raw("target", t.describe())
    w.kv_string("pipeline", r.pipeline)
    w.kv_int("num_qubits", r.circuit.num_qubits)
    w.kv_int("gates_before", r.gates_before)
    w.kv_int("gates_after", r.circuit.num_unitary_gates())
    w.kv_int("two_qubit_before", r.twoq_before)
    w.kv_int("two_qubit_after", r.circuit.num_2q_gates())
    w.kv_int("depth_before", r.depth_before)
    w.kv_int("depth_after", r.circuit.depth())
    w.kv_int("swaps", r.num_swaps())
    w.kv_float("estimated_fidelity", r.est_fidelity)
    w.kv_int_list("initial_layout", r.initial_layout)
    w.kv_int_list("final_layout", r.final_layout)
    w.kv_raw("report", r.to_json())
    if args.get_bool("include_qasm", True):
        w.kv_string("qasm", to_qasm(r.circuit))
    w.kv_float("compile_ms", _ms(t0, t1))
    w.end_object()
    return tool_ok(w.finish())


def _resources_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    var warnings = List[String]()
    var c = arg_circuit(args, warnings)
    var w = JsonWriter()
    w.begin_object()
    w.kv_raw("logical", estimate_resources(c).to_json())
    var prof = args.get_string("profile", "superconducting")
    var hp = HardwareProfile.superconducting()
    if prof == "trapped_ion":
        hp = HardwareProfile.trapped_ion()
    elif prof == "neutral_atom":
        hp = HardwareProfile.neutral_atom()
    w.kv_raw("hardware", estimate_hardware(c, hp).to_json())
    var p = args.get_float("physical_error", 1e-3)
    var budget = args.get_float("error_budget", 1e-2)
    w.kv_raw("fault_tolerant", estimate_fault_tolerant(c, p, budget).to_json())
    w.end_object()
    return tool_ok(w.finish())


def _check_width(n: Int, max_qubits: Int, what: String) raises:
    """QM-E930 before any 2^n allocation (same message as `_check_qubits` in qumo.ai.tools)."""
    if n > max_qubits:
        raise Error("QM-E930: " + what + " has " + String(n) + " qubits; dense state-vector simulation is limited to max_qubits=" + String(max_qubits) + " (needs " + String(Float64(1 << min(n, 62)) * 16.0 / 1073741824.0) + " GiB). Hint: raise 'max_qubits' if you have the memory, or reduce the problem.")


def _vqe_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    var h = parse_pauli_sum(arg_required(args, "hamiltonian", "Pauli sum string").as_string())
    var n = max(h.num_qubits(), arg_int(args, "num_qubits", 0, 0, 1 << 20))
    _check_width(n, arg_int(args, "max_qubits", 24, 1, 40), "ansatz")
    var layers = arg_int(args, "layers", 2, 1, 50)
    var ent = args.get_string("entanglement", "linear")
    var ansatz = hardware_efficient_ansatz(n, layers, ent)
    var method = args.get_string("optimizer", "bfgs")
    var grad = grad_method_from_name(args.get_string("gradient", "adjoint"))
    var maxiter = arg_int(args, "maxiter", 200, 1, 100000)
    var seed = arg_int(args, "seed", 7, 0, 1 << 62)
    var r = vqe(ansatz, h, method, List[Float64](), maxiter, 1e-8, grad, UInt64(seed))
    var w = JsonWriter()
    w.begin_object()
    w.kv_float("energy", r.energy)
    w.key("params")
    w.begin_array()
    for v in r.params:
        w.number(v)
    w.end_array()
    w.kv_int("iterations", r.nit)
    w.kv_int("circuit_evaluations", r.circuit_evals)
    w.kv_bool("converged", r.converged)
    w.kv_string("optimizer", r.optimizer)
    w.kv_string("gradient", r.grad_method)
    w.kv_float("wall_time_s", r.wall_time_s)
    w.kv_string("ansatz", "hardware_efficient(n=" + String(n) + ", layers=" + String(layers) + ", " + ent + ")")
    w.end_object()
    return tool_ok(w.finish())


def _qaoa_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    var g = Graph.parse(arg_required(args, "graph", "edge list like '0-1 1-2 2-0:0.5'").as_string())
    _check_width(g.num_nodes, arg_int(args, "max_qubits", 24, 1, 40), "graph")
    g.check_max_cut_size()  # brute-force reference runs after the optimisation: fail first
    var p = arg_int(args, "p", 1, 1, 20)
    var seed = arg_int(args, "seed", 7, 0, 1 << 62)
    var shots = arg_int(args, "shots", 1024, 1, 1000000)
    var r = qaoa_maxcut(g, p, "bfgs", 4, shots, UInt64(seed))
    var w = JsonWriter()
    w.begin_object()
    w.kv_int("p", r.p)
    w.kv_float("expected_cut", r.expected_cut)
    w.kv_float("max_cut", r.max_cut)
    w.kv_float("approximation_ratio", r.approx_ratio)
    w.kv_string("best_bitstring", r.best_bitstring)
    w.kv_float("best_cut", r.best_cut)
    w.key("gammas")
    w.begin_array()
    for v in r.gammas:
        w.number(v)
    w.end_array()
    w.key("betas")
    w.begin_array()
    for v in r.betas:
        w.number(v)
    w.end_array()
    w.end_object()
    return tool_ok(w.finish())


def _qec_memory_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    var code = args.get_string("code", "surface_z")
    var d = arg_int(args, "distance", 3, 2, 25)
    var rounds = arg_int(args, "rounds", -1, -1, 1000)
    var p = args.get_float("p", 0.001)
    var shots = arg_int(args, "shots", 100000, 1, 100000000)
    var decoder = args.get_string("decoder", "mwpm")
    var seed = arg_int(args, "seed", 1, 0, 1 << 62)
    var max_errors = arg_int(args, "max_errors", -1, -1, 1 << 40)
    var r = memory_experiment(code, d, rounds, p, shots, decoder, UInt64(seed), max_errors)
    return tool_ok(r.to_json())


def _write_counts(mut w: JsonWriter, r: SampleResult):
    w.key("counts")
    w.begin_object()
    for k in r.sorted_keys():
        w.kv_int(k, r.counts.get(k, 0))
    w.end_object()
    w.kv_string("method", r.method)


def _emulate_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    var warnings = List[String]()
    var c = arg_circuit(args, warnings)
    var t = _target_from_args(args, c.num_qubits)
    var shots = arg_int(args, "shots", 1024, 1, 100000000)
    var seed = arg_int(args, "seed", 1234, 0, 1 << 62)
    var compiled = c.copy()
    var do_compile = args.get_bool("compile", False)
    if do_compile:
        compiled = transpile(c, t, arg_int(args, "level", 2, 0, 3), seed).circuit.copy()
    var r: SampleResult
    try:
        r = emulate(compiled, t, shots, UInt64(seed))
    except e:
        var msg = String(e)
        var h = find_hint(msg)
        if do_compile or not msg.startswith("QM-E615") or h < 0:
            raise e^
        raise Error(String(msg[byte=0:h]) + " Hint: pass \"compile\": true to transpile it for the target before emulating (CLI: 'qumo emulate <file> --target <target>' compiles when needed), or compile it first with qumo_transpile and the same target.")
    var w = JsonWriter()
    w.begin_object()
    _write_counts(w, r)
    w.kv_int("shots", shots)
    w.kv_int("seed", seed)
    w.kv_int("num_qubits", compiled.num_qubits)
    w.kv_bool("compiled", do_compile)
    w.kv_float("estimated_fidelity", t.estimate_fidelity(compiled))
    w.kv_string("target", t.name)
    w.end_object()
    return tool_ok(w.finish())


def _density_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    var warnings = List[String]()
    var c = arg_circuit(args, warnings)
    var rho = density_evolve(c)
    var w = JsonWriter()
    w.begin_object()
    w.kv_int("num_qubits", c.num_qubits)
    w.kv_float("trace", rho.trace())
    w.kv_float("purity", rho.purity())
    w.key("probabilities")
    w.begin_array()
    for p in rho.probabilities():
        w.number(p)
    w.end_array()
    var obs = args.get_string("observable", "")
    if obs.byte_length() > 0:
        w.kv_float("expectation", rho.expectation(parse_pauli_sum(obs)))
    w.end_object()
    return tool_ok(w.finish())


def _to_pbc_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    var warnings = List[String]()
    var c = arg_circuit(args, warnings)
    var w = JsonWriter()
    to_pbc(c, args.get_bool("fix_clifford", True)).write_json(w)
    return tool_ok(w.finish())


def _stim_import_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    var cc = from_stim(args.get_string("stim", ""))
    var w = JsonWriter()
    w.begin_object()
    w.kv_int("num_qubits", cc.circuit.num_qubits)
    w.kv_int("num_measurements", cc.circuit.num_measurements)
    w.kv_int("num_detectors", cc.circuit.num_detectors)
    w.kv_int("num_observables", cc.circuit.num_observables)
    if args.get_bool("include_dem", False):
        w.kv_string("dem", detector_error_model(cc.circuit).to_text())
    if args.get_bool("include_qasm", False):
        w.kv_string("qasm", to_qasm(cc.circuit))
    w.key("missing_detectors")
    w.begin_array()
    for recs in missing_detectors(cc.circuit):
        w.begin_array()
        for r in recs:
            w.integer(r)
        w.end_array()
    w.end_array()
    w.end_object()
    return tool_ok(w.finish())


def _qec_dem_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    var code = args.get_string("code", "surface_z")
    var d = arg_int(args, "distance", 3, 2, 15)
    var rounds = arg_int(args, "rounds", -1, -1, 100)
    var p = args.get_float("p", 0.001)
    var cc = generate_code(code, d, rounds if rounds > 0 else d, NoiseParams.uniform(p))
    var dem = detector_error_model(cc.circuit)
    var w = JsonWriter()
    w.begin_object()
    w.kv_int("num_qubits", cc.circuit.num_qubits)
    w.kv_int("num_detectors", cc.circuit.num_detectors)
    w.kv_int("num_errors", len(dem.errors))
    if args.get_bool("include_stim", False):
        w.kv_string("stim_circuit", cc.to_stim())
    w.kv_string("dem", dem.to_text())
    w.end_object()
    return tool_ok(w.finish())


def _gpu_info_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    return tool_ok(query_gpu().to_json())


def precision_of_method(method: String) -> String:
    """Floating-point precision of the simulator a SampleResult.method names:
    'fp32' / 'fp64' for state vectors (GPU: the method's suffix; the CPU state
    vector is fp64), 'exact' for the stabilizer tableau and Pauli frames (no
    floating-point amplitudes)."""
    if method.find(":statevector:fp32") >= 0:
        return "fp32"
    if method.find(":statevector:fp64") >= 0 or method.startswith("statevector"):
        return "fp64"
    return "exact"


def _run_device_program(p: Program, args: JsonValue, var warnings: List[String], t0: Int) raises -> ToolResult:
    """A program branches shot by shot, so 'gpu' runs on the CPU with QM-W020."""
    var shots = arg_int(args, "shots", 1024, 1, 10000000)
    var seed = arg_int(args, "seed", 1234, 0, 9223372036854775807)
    var device = args.get_string("device", "auto")
    if device != "auto" and device != "cpu" and device != "gpu":
        raise Error("QM-E940: unknown device '" + device + "'. Hint: use 'auto', 'cpu' or 'gpu'.")
    var precision = parse_gpu_precision(args.get_string("precision", "auto"))  # QM-E941
    var max_q = arg_int(args, "max_qubits", 30, 1, 40)
    if p.num_qubits() > max_q and not is_clifford_program(p):
        raise Error("QM-E930: program has " + String(p.num_qubits()) + " qubits; dense state-vector simulation is limited to max_qubits=" + String(max_q) + ". Hint: raise 'max_qubits' if the device has the memory (16*2^n bytes).")
    var r = sample_program(p, shots, UInt64(seed), arg_program_params(args, p), arg_max_iterations(args), "gpu" if device == "gpu" else "auto")
    var t1 = perf_counter_ns()
    var used = precision_of_method(r.sample.method)
    if precision != "auto" and used != precision:
        warnings.append("QM-W021: precision '" + precision + "' applies to GPU state-vector runs; this run used " + r.sample.method + " (" + used + "). Hint: a program runs on the CPU, in fp64 on the state vector.")
    var w = JsonWriter()
    w.begin_object()
    w.key("counts")
    w.begin_object()
    for k in r.sample.sorted_keys():
        w.kv_int(k, r.sample.counts.get(k, 0))
    w.end_object()
    w.kv_int("shots", shots)
    w.kv_int("seed", seed)
    w.kv_string("device", device)
    w.kv_string("device_used", "cpu")
    w.kv_string("method", r.sample.method)
    w.kv_string("precision", precision)
    w.kv_string("precision_used", used)
    w.kv_int("num_qubits", p.num_qubits())
    w.kv_string("most_frequent", r.sample.most_frequent())
    w.kv_string("bit_order", "leftmost character = highest classical bit c[n-1]")
    write_program_outputs(w, r)
    warnings.extend(r.warnings.copy())
    write_warnings(w, warnings)
    w.kv_float("total_ms", _ms(t0, t1))
    w.end_object()
    return tool_ok(w.finish())


def _run_device_tool(args: JsonValue, ctx: ToolContext) raises -> ToolResult:
    var t0 = perf_counter_ns()
    var warnings = List[String]()
    var p = arg_program(args, warnings)
    var flat = p.try_flatten()
    if not flat:
        return _run_device_program(p, args, warnings^, t0)
    var c = flat.take()
    var shots = arg_int(args, "shots", 1024, 1, 10000000)
    var seed = arg_int(args, "seed", 1234, 0, 9223372036854775807)
    var device = args.get_string("device", "auto")
    var precision = parse_gpu_precision(args.get_string("precision", "auto"))  # QM-E941
    var max_q = arg_int(args, "max_qubits", 30, 1, 40)
    if c.num_qubits > max_q and not (c.num_params() == 0 and c.is_clifford()):
        raise Error("QM-E930: circuit has " + String(c.num_qubits) + " qubits; dense state-vector simulation is limited to max_qubits=" + String(max_q) + ". Hint: raise 'max_qubits' if the device has the memory (8*2^n bytes in fp32, 16*2^n in fp64).")
    var params = arg_params(args, c)
    var auto = False
    if c.num_measurements == 0:
        c.measure_all()
        auto = True
    var note = String()
    var r = sample_on(c, shots, UInt64(seed), params, device, note, precision)
    var t1 = perf_counter_ns()
    if note.byte_length() > 0:
        warnings.append("QM-W020: device 'gpu' requested but " + note + ". Hint: check qumo_gpu_info; GPU runs need a build made with -D QUMO_GPU (make cli-gpu) and a supported GPU.")
    var used = precision_of_method(r.method)
    if precision != "auto" and used != precision:
        warnings.append("QM-W021: precision '" + precision + "' applies to GPU state-vector runs; this run used " + r.method + " (" + used + "). Hint: CPU state vectors are fp64, stabilizer / Pauli-frame samplers exact; use device 'gpu' for a GPU state vector in " + precision + ".")
    if auto:
        warnings.append("QM-W004: circuit had no measurements; all qubits were measured into c[0..n-1]. Hint: add 'c = measure q;' to control readout.")
    var w = JsonWriter()
    w.begin_object()
    w.key("counts")
    w.begin_object()
    for k in r.sorted_keys():
        w.kv_int(k, r.counts.get(k, 0))
    w.end_object()
    w.kv_int("shots", shots)
    w.kv_int("seed", seed)
    w.kv_string("device", device)
    w.kv_string("device_used", "gpu" if r.method.startswith("gpu") else "cpu")
    w.kv_string("method", r.method)
    w.kv_string("precision", precision)
    w.kv_string("precision_used", used)
    w.kv_int("num_qubits", c.num_qubits)
    w.kv_string("most_frequent", r.most_frequent())
    w.kv_string("bit_order", "leftmost character = highest classical bit c[n-1]")
    write_warnings(w, warnings)
    w.kv_float("total_ms", _ms(t0, t1))
    w.end_object()
    return tool_ok(w.finish())


comptime _CIRC = "\"qasm\":{\"type\":\"string\",\"description\":\"OpenQASM 2 or 3 program\"},\"circuit\":{\"type\":\"object\",\"description\":\"qumo.circuit.v1 JSON\"}"
comptime _PROG = "\"program\":{\"type\":\"object\",\"description\":\"qumo.program.v1 JSON\"}"


def register_exec_tools(mut reg: ToolRegistry):
    reg.add_read_only(
        "qumo_transpile", "Compile for a target",
        "Optimize, map and route a circuit for ANY target (vendor-neutral): either a one-line spec 'target' like 'grid:4x4/sc_cz', 'heavy_hex:5/rz,sx,x,ecr', 'trapped_ion:11', 'neutral_atom:4x4', 'line:20/u,cx', or explicit 'edges' [[a,b],...] + 'basis' 'rz,sx,x,cz'. 'level' 0-3 picks a preset; 'ai': true runs the hybrid heuristic + AI preset 'ai_level' 1-3 (learned-policy routing, verified Clifford / linear / permutation / Pauli-network block resynthesis, kept only when cheaper; level 3 is a portfolio with O3); 'pipeline' runs a text pass spec, e.g. 'cancel,merge,fuse1q,route(sabre),basis,cancel'. Returns compiled OpenQASM 3, per-pass report, layouts, swap count and estimated fidelity. A program with runtime control flow compiles block by block on one layout (preset 'level' or 'pipeline'; 'ai' is QM-E630) and is verified: it returns compiled OpenQASM 3, cost per loop, restored SWAPs and how many blocks were checked.",
        "{\"type\":\"object\",\"properties\":{" + _CIRC + "," + _PROG + ",\"include_program\":{\"type\":\"boolean\",\"default\":false,\"description\":\"Add the compiled program as qumo.program.v1 JSON\"},\"target\":{\"type\":\"string\"},\"edges\":{\"type\":\"array\",\"items\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"}}},\"num_qubits\":{\"type\":\"integer\"},\"basis\":{\"type\":\"string\",\"default\":\"any\"},\"calibration\":{\"type\":\"object\",\"description\":\"Device data: error_1q, readout, t1_us, t2_us (per qubit), edge_errors [[a, b, e], ...]. Non-uniform data adds post_layout.\"},\"angle_bounds\":{\"type\":\"object\",\"description\":\"Gate name to [min, max], e.g. {\\\"rzz\\\": [0, 1.5708]}. Adds wrap_angles.\"},\"level\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":3,\"default\":2},\"pipeline\":{\"type\":\"string\"},\"ai\":{\"type\":\"boolean\",\"default\":false},\"ai_level\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":3,\"default\":2},\"seed\":{\"type\":\"integer\",\"default\":7},\"include_qasm\":{\"type\":\"boolean\",\"default\":true}},\"additionalProperties\":false}",
        _transpile_tool,
    )
    reg.add_read_only(
        "qumo_estimate_resources", "Estimate resources",
        "Plan before running: logical metrics (gates, depth, 2q, T-count, Clifford, memory, recommended simulator), NISQ estimate for a modality profile ('superconducting' | 'trapped_ion' | 'neutral_atom': duration, success probability) and a surface-code fault-tolerant estimate (code distance, physical qubits, T factories, runtime) for a physical error rate and error budget.",
        "{\"type\":\"object\",\"properties\":{" + _CIRC + "," + _PROG + ",\"profile\":{\"type\":\"string\",\"enum\":[\"superconducting\",\"trapped_ion\",\"neutral_atom\"],\"default\":\"superconducting\"},\"physical_error\":{\"type\":\"number\",\"default\":0.001},\"error_budget\":{\"type\":\"number\",\"default\":0.01}},\"additionalProperties\":false}",
        _resources_tool,
    )
    reg.add_read_only(
        "qumo_vqe", "Variational eigensolver",
        "Find the ground-state energy of a Pauli-sum Hamiltonian (e.g. '-1.05*II + 0.39*ZI - 0.39*IZ - 0.01*ZZ + 0.18*XX') with a hardware-efficient ansatz, exact adjoint gradients and BFGS/Adam/SPSA/Nelder-Mead. Deterministic for a seed.",
        "{\"type\":\"object\",\"properties\":{\"hamiltonian\":{\"type\":\"string\"},\"num_qubits\":{\"type\":\"integer\"},\"max_qubits\":{\"type\":\"integer\",\"default\":24,\"description\":\"Safety limit for dense simulation (16*2^n bytes)\"},\"layers\":{\"type\":\"integer\",\"default\":2},\"entanglement\":{\"type\":\"string\",\"enum\":[\"linear\",\"circular\",\"full\",\"none\"],\"default\":\"linear\"},\"optimizer\":{\"type\":\"string\",\"enum\":[\"bfgs\",\"adam\",\"gd\",\"spsa\",\"nelder-mead\"],\"default\":\"bfgs\"},\"gradient\":{\"type\":\"string\",\"enum\":[\"adjoint\",\"parameter-shift\",\"finite-diff\"],\"default\":\"adjoint\"},\"maxiter\":{\"type\":\"integer\",\"default\":200},\"seed\":{\"type\":\"integer\",\"default\":7}},\"required\":[\"hamiltonian\"],\"additionalProperties\":false}",
        _vqe_tool,
    )
    reg.add_read_only(
        "qumo_qaoa_maxcut", "QAOA MaxCut",
        "Solve MaxCut with depth-p QAOA on a graph given as an edge list '0-1 1-2 2-3:0.5' (optional :weight). Returns expected cut, brute-force optimum, approximation ratio, best sampled bitstring and optimal angles.",
        "{\"type\":\"object\",\"properties\":{\"graph\":{\"type\":\"string\"},\"p\":{\"type\":\"integer\",\"default\":1},\"shots\":{\"type\":\"integer\",\"default\":1024},\"seed\":{\"type\":\"integer\",\"default\":7},\"max_qubits\":{\"type\":\"integer\",\"default\":24,\"description\":\"Safety limit for dense simulation (16*2^n bytes)\"}},\"required\":[\"graph\"],\"additionalProperties\":false}",
        _qaoa_tool,
    )
    reg.add_read_only(
        "qumo_qec_memory", "QEC memory experiment",
        "Sinter-style logical error rate of a memory experiment: code 'surface_z' | 'surface_x' | 'repetition', distance d, rounds (default d), uniform circuit-level noise p (Stim SI1000-like parameters), decoder 'mwpm' (default: exact minimum-weight perfect matching by sparse blossom, PyMatching 2's algorithm; aliases 'matching', 'pymatching') | 'sparse_blossom' (same decoder) | 'mwpm_correlated' (two-pass reweighting, opt-in: 1.3 to 2.2 times fewer logical errors at d >= 5, worse at d = 3, about 3 times slower) | 'mwpm_dense' (exact MWPM by all-pairs shortest paths + dense blossom; small codes, d <= 5) | 'uf' (union-find; fast, slightly lower threshold) | 'lookup' (lookup table; tiny codes, <= 64 detectors). Bit-packed Pauli-frame sampling; returns logical error rate, std error, Wilson interval, per-round rate, timing and the decoder that ran.",
        "{\"type\":\"object\",\"properties\":{\"code\":{\"type\":\"string\",\"enum\":[\"surface_z\",\"surface_x\",\"repetition\"],\"default\":\"surface_z\"},\"distance\":{\"type\":\"integer\",\"default\":3},\"rounds\":{\"type\":\"integer\",\"default\":-1},\"p\":{\"type\":\"number\",\"default\":0.001},\"shots\":{\"type\":\"integer\",\"default\":100000},\"decoder\":{\"type\":\"string\",\"enum\":[\"mwpm\",\"sparse_blossom\",\"mwpm_correlated\",\"mwpm_dense\",\"uf\",\"lookup\"],\"default\":\"mwpm\"},\"seed\":{\"type\":\"integer\",\"default\":1},\"max_errors\":{\"type\":\"integer\",\"default\":-1}},\"additionalProperties\":false}",
        _qec_memory_tool,
    )
    reg.add_read_only(
        "qumo_emulate", "Emulate on a device model",
        "Sample a circuit under the noise of a target (per-qubit T1/T2, 1q and readout errors, per-edge 2q errors, gate durations) without any real device. The circuit must already fit the target (set compile=true to transpile first; QM-E615 otherwise). Takes 'target' or 'edges'+'basis' as qumo_transpile, plus 'calibration' {error_1q, readout, t1_us, t2_us, edge_errors: [[a, b, e], ...]}. Returns counts, the method that ran, shots, seed, whether it compiled first ('compiled') and the estimated fidelity.",
        "{\"type\":\"object\",\"properties\":{" + _CIRC + "," + _PROG + ",\"target\":{\"type\":\"string\"},\"edges\":{\"type\":\"array\"},\"basis\":{\"type\":\"string\"},\"num_qubits\":{\"type\":\"integer\"},\"calibration\":{\"type\":\"object\"},\"angle_bounds\":{\"type\":\"object\"},\"compile\":{\"type\":\"boolean\",\"default\":false},\"level\":{\"type\":\"integer\",\"default\":2},\"shots\":{\"type\":\"integer\",\"default\":1024},\"seed\":{\"type\":\"integer\",\"default\":1234}},\"additionalProperties\":false}",
        _emulate_tool,
    )
    reg.add_read_only(
        "qumo_density", "Density matrix",
        "Exact density-matrix simulation up to 15 qubits: noise is exact, not sampled, and Kraus channels work. Returns outcome probabilities, trace, purity and optionally the expectation of a Pauli sum. Measurements are non-selective; classical conditions raise QM-E411.",
        "{\"type\":\"object\",\"properties\":{" + _CIRC + "," + _PROG + ",\"observable\":{\"type\":\"string\"}},\"additionalProperties\":false}",
        _density_tool,
    )
    reg.add_read_only(
        "qumo_to_pbc", "Pauli-based form",
        "Litinski's Pauli-based form: commute every Clifford to the end, leaving time-ordered Pauli-product rotations and measurements in the input frame plus one final Clifford. Returns the operations with Pauli strings (highest qubit leftmost), angles in the exp(-i angle/2 P) convention (T = pi/4) and counts: rotations, pi8, arbitrary, measurements, max_weight, layers.",
        "{\"type\":\"object\",\"properties\":{" + _CIRC + "," + _PROG + ",\"fix_clifford\":{\"type\":\"boolean\",\"default\":true}},\"additionalProperties\":false}",
        _to_pbc_tool,
    )
    reg.add_read_only(
        "qumo_stim_import", "Import Stim circuit",
        "Parse Stim circuit text (REPEAT, rec[-k], DETECTOR, OBSERVABLE_INCLUDE, MPP, MX, MR, PAULI_CHANNEL_2, E, ...). Reports sizes and missing_detectors: deterministic measurement parities the circuit does not declare. include_dem adds the detector error model, include_qasm canonical OpenQASM 3.",
        "{\"type\":\"object\",\"properties\":{\"stim\":{\"type\":\"string\"},\"include_dem\":{\"type\":\"boolean\",\"default\":false},\"include_qasm\":{\"type\":\"boolean\",\"default\":false}},\"required\":[\"stim\"],\"additionalProperties\":false}",
        _stim_import_tool,
    )
    reg.add_read_only(
        "qumo_qec_dem", "Detector error model",
        "Generate a QEC memory circuit and return its detector error model in Stim DEM text ('error(p) D0 D1 L0', with '^' decompositions), optionally the Stim circuit text for cross-checking with Stim/PyMatching.",
        "{\"type\":\"object\",\"properties\":{\"code\":{\"type\":\"string\",\"enum\":[\"surface_z\",\"surface_x\",\"repetition\"],\"default\":\"surface_z\"},\"distance\":{\"type\":\"integer\",\"default\":3},\"rounds\":{\"type\":\"integer\",\"default\":-1},\"p\":{\"type\":\"number\",\"default\":0.001},\"include_stim\":{\"type\":\"boolean\",\"default\":false}},\"additionalProperties\":false}",
        _qec_dem_tool,
    )
    reg.add_read_only(
        "qumo_gpu_info", "GPU status",
        "Report whether this QUMO build has GPU support (-D QUMO_GPU) and a usable device: name, API (cuda/hip/metal), vendor, GPU precision ('precision': what precision 'auto' runs, fp32 on every GPU by default like CUDA-Q; 'precision_build_default'; 'precision_env': the QUMO_GPU_PRECISION override; 'precisions': selectable at run time, fp64 only on NVIDIA/AMD; 'precision_note': why), fp64 support, the qubit threshold above which automatic dispatch uses the GPU and the device's tuning profile. Call it before qumo_run_device with device 'gpu'.",
        "{\"type\":\"object\",\"properties\":{},\"additionalProperties\":false}",
        _gpu_info_tool,
    )
    reg.add_read_only(
        "qumo_run_device", "Run circuit on a device",
        "Like qumo_run_qasm but with an explicit simulator device (vendor-neutral: NVIDIA CUDA, AMD ROCm or Apple Metal through MAX). 'auto' (default) = qumo_run_qasm's dispatch: noisy Clifford circuits without feed-forward -> CPU Pauli frames, other wide/noisy/dynamic Clifford circuits -> stabilizer tableau, static non-Clifford circuits with >= " + String(GPU_MIN_QUBITS) + " qubits -> GPU state vector when this build has GPU support (-D QUMO_GPU) and a usable device (CPU on any GPU failure), everything else -> CPU state vector. 'cpu' = the same choice restricted to CPU simulators. 'gpu' = Clifford circuits without parameters or classical feed-forward (noise, mid-circuit measurement and reset allowed) -> GPU Pauli frames ('gpu:pauli_frame'); other static, noiseless circuits -> GPU state vector in 'precision' ('gpu:statevector:fp32' or 'gpu:statevector:fp64'); dynamic or noisy non-Clifford circuits, builds without -D QUMO_GPU, or no usable device -> run on the CPU as with 'cpu' plus warning QM-W020 giving the reason. 'precision' (GPU state vector only): 'auto' (default: QUMO_GPU_PRECISION when set, else the build default, fp32 on every GPU as in CUDA-Q), 'fp32', or 'fp64' (NVIDIA/AMD; error QM-E472 on Apple GPUs, which have no fp64); CPU simulators are fp64 (warning QM-W021 when a requested precision did not apply). Returns counts, 'method' (the simulator that ran), 'device_used', 'precision_used' and structured 'warnings'.",
        "{\"type\":\"object\",\"properties\":{" + _CIRC + "," + _PROG + ",\"max_iterations\":{\"type\":\"integer\",\"minimum\":1,\"default\":65536,\"description\":\"Loop back-edges allowed per shot; past it the run stops with QM-E480. The MCP server accepts at most 1000000\"},\"shots\":{\"type\":\"integer\",\"minimum\":1,\"default\":1024},\"seed\":{\"type\":\"integer\",\"minimum\":0,\"default\":1234},\"params\":{\"description\":\"Values for 'input float' parameters: array in declaration order or object name->value\"},\"device\":{\"type\":\"string\",\"enum\":[\"auto\",\"cpu\",\"gpu\"],\"default\":\"auto\"},\"precision\":{\"type\":\"string\",\"enum\":[\"auto\",\"fp32\",\"fp64\"],\"default\":\"auto\",\"description\":\"GPU state-vector precision: auto = QUMO_GPU_PRECISION or the build default (fp32)\"},\"max_qubits\":{\"type\":\"integer\",\"default\":30}},\"additionalProperties\":false}",
        _run_device_tool,
    )
