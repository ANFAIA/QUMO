"""Structured, machine-readable diagnostics: stable codes, locations, fix hints.

Philosophy (rustc/clang diagnostics + LSP, applied to quantum programs):

* Every failure anywhere in QUMO is an `Error` whose text starts with a stable
  code `QM-Exxx` and (usually) ends with `Hint: <how to fix>`. Codes never
  change meaning; messages may improve. Agents branch on the code, show the
  message, and apply the hint.
* `diagnostic_from_error()` turns that text back into a `Diagnostic`
  {code, severity, message, hint, line, col, snippet}, so tools/CLI/MCP all
  return the same JSON shape (`Diagnostic.to_json()`). It reads each field
  only where QUMO writes it (the code at the start, the snippet as the last two
  lines, the hint after the last " Hint: ", the position at the end of the
  message), so input repeated in a message cannot set them; names from the
  input are written with `quote_text` (`qumo.core.error_text`) where they could
  otherwise end the text or sit in a hint.
* `lint()` adds `QM-Wxxx` findings that are legal but probably unintended
  (unused qubits, gates after measurement, overwritten bits, cancelling
  pairs, ...), each pointing at an instruction index.
* `error_catalog()` is the single source of truth behind
  `qumo describe errors`, the `qumo_describe` MCP tool and docs/reference/errors.md,
  which is generated from it (`qumo.ai.describe.describe_errors_markdown`;
  regenerate with `QUMO_UPDATE_DOCS=1 .venv/bin/mojo run -I . tests/test_mcp.mojo`).
  tests/test_mcp.mojo fails when the file is stale, or when a code raised
  anywhere in qumo/, cli/, python/, plugins/hardware/ or
  bench/run_benchmarks.py is not in the catalogue.

Code ranges (`error_ranges()`): E0xx circuit structure, E1xx parameters,
E2xx functors, E3xx Pauli observables, E4xx simulation/execution (E47x GPU),
E5xx OpenQASM parsing and export (E59x QIR export), E6xx compiler (E64x native AI-transpiler training),
E7xx stabilizer/QEC,
E8xx algorithms, E9xx JSON/MCP/CLI interface and device selection
(E95x hardware plugins and E96x benchmark harness, both Python; E999 =
uncategorized), W0xx warnings (lint, execution notes, parser).
"""

from std.math import pi

from qumo.ir.circuit import Circuit, Instruction
from qumo.ir.program import Program, stuck_loops
from qumo.ir.gates import (
    Op, op_name, op_arity, op_num_params, op_is_unitary, op_is_noise,
    op_is_annotation, op_is_self_inverse, op_inverse_kind, op_is_symmetric,
)
from qumo.core.json import JsonWriter
from qumo.core.error_text import byte_slice, error_code_prefix, escape_text, snippet_start, find_hint, position_start


# ---------------------------------------------------------------------------
# Diagnostic
# ---------------------------------------------------------------------------
@fieldwise_init
struct Diagnostic(Copyable, Writable):
    var code: String  # "QM-E510"
    var severity: String  # "error" | "warning" | "info"
    var message: String
    var hint: String
    var line: Int  # 1-based source line, 0 = not applicable
    var col: Int
    var snippet: String  # rendered source excerpt (may be empty)
    var op_index: Int  # instruction index for circuit-level findings, -1 otherwise

    @staticmethod
    def make(code: String, severity: String, message: String, hint: String, op_index: Int = -1) -> Diagnostic:
        return Diagnostic(code, severity, message, hint, 0, 0, String(), op_index)

    def write_json(self, mut w: JsonWriter):
        w.begin_object()
        w.kv_string("code", self.code)
        w.kv_string("severity", self.severity)
        w.kv_string("message", self.message)
        w.kv_string("hint", self.hint)
        if self.line > 0:
            w.kv_int("line", self.line)
            w.kv_int("col", self.col)
        if self.snippet.byte_length() > 0:
            w.kv_string("snippet", self.snippet)
        if self.op_index >= 0:
            w.kv_int("instruction", self.op_index)
        w.kv_string("docs", "docs/reference/errors.md#" + self.code.lower())
        w.end_object()

    def to_json(self) -> String:
        var w = JsonWriter()
        self.write_json(w)
        return w.finish()

    def write_to(self, mut w: Some[Writer]):
        """rustc-style human rendering."""
        w.write(self.severity, "[", self.code, "]: ", self.message)
        if self.line > 0:
            w.write("\n  --> line ", self.line, ", col ", self.col)
        if self.op_index >= 0:
            w.write("\n  --> instruction #", self.op_index)
        if self.snippet.byte_length() > 0:
            w.write("\n", self.snippet)
        if self.hint.byte_length() > 0:
            w.write("\n  hint: ", self.hint)


def diagnostics_to_json(diags: List[Diagnostic]) -> String:
    var w = JsonWriter()
    w.begin_array()
    for d in diags:
        d.write_json(w)
    w.end_array()
    return w.finish()


# ---------------------------------------------------------------------------
# Error-text parsing
# ---------------------------------------------------------------------------
def _is_d(c: Int) -> Bool:
    return c >= 0x30 and c <= 0x39


def parse_error_code(err: String) -> String:
    """The `QM-[EWI]ddd` that starts `err` (followed by ':'); `QM-E999` when it does not start
    with one. A code further on is input echoed in a message, or the text of another error,
    never the code of this one."""
    var code = error_code_prefix(err)
    return code if code.byte_length() > 0 else String("QM-E999")


def _severity_of(code: String) -> String:
    var bs = code.as_bytes()
    if len(bs) >= 4:
        if Int(bs[3]) == ord("W"):
            return "warning"
        if Int(bs[3]) == ord("I"):
            return "info"
    return "error"


def _parse_int_at(s: String, start: Int) -> Int:
    var bs = s.as_bytes()
    var v = 0
    var i = start
    while i < len(bs) and _is_d(Int(bs[i])):
        v = v * 10 + Int(bs[i]) - 0x30
        i += 1
    return v


def _rstrip_dot(s: String) -> String:
    var bs = s.as_bytes()
    var e = len(bs)
    while e > 0 and (Int(bs[e - 1]) == ord(".") or Int(bs[e - 1]) == ord(" ")):
        e -= 1
    return byte_slice(s, 0, e)


def diagnostic_from_error(err: String) -> Diagnostic:
    """Parse `QM-Exxx: message (line L, col C). Hint: fix\\n<snippet>` (every part but the code
    optional) into a `Diagnostic`, reading each field where only QUMO writes it
    (qumo/core/error_text.mojo): the code at the start, the snippet as the last two lines, the
    hint after the last " Hint: ", the position only where it ends the message. Message and hint
    are returned with control and invisible characters escaped. A text that does not start with
    a code (Mojo standard library errors) is QM-E999 with the whole text as its message."""
    var code = error_code_prefix(err)
    if code.byte_length() == 0:
        return Diagnostic("QM-E999", "error", "internal error: " + escape_text(err), default_hint("QM-E999"), 0, 0, String(), -1)
    # byte_slice, not [byte=...]: the text may hold invalid UTF-8 right after a marker
    var rest = byte_slice(err, 9 if err.byte_length() > 8 and Int(err.as_bytes()[8]) == 0x20 else 8, err.byte_length())
    var snippet = String()
    var s = snippet_start(rest)
    if s >= 0:
        snippet = byte_slice(rest, s + 1, rest.byte_length())
        var head = byte_slice(rest, 0, s)
        rest = head^
    var hint = String()
    var h = find_hint(rest)
    if h >= 0:
        hint = _rstrip_dot(byte_slice(rest, h + 7, rest.byte_length()))
        var head = byte_slice(rest, 0, h)
        rest = head^
    var line = 0
    var col = 0
    var p = position_start(rest)
    if p[0] >= 0:
        line = p[1]
        col = p[2]
        var head = byte_slice(rest, 0, p[0])
        rest = head^
    var msg = escape_text(_rstrip_dot(rest))
    if hint.byte_length() == 0:
        hint = default_hint(code)
    else:
        var hint_next = escape_text(hint)
        hint = hint_next^
    return Diagnostic(code, _severity_of(code), msg, hint, line, col, snippet, -1)


def default_hint(code: String) -> String:
    """Catalog hint for a code (used when the raising site gave none)."""
    for e in error_catalog():
        if e.code == code:
            return e.hint
    return ""


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------
@fieldwise_init
struct ErrorInfo(Copyable):
    var code: String
    var category: String
    var meaning: String
    var hint: String


@fieldwise_init
struct ErrorRange(Copyable):
    """A block of codes owned by one subsystem (one section of docs/reference/errors.md).

    `first`..`last` are the numeric bounds; a code belongs to the narrowest
    range that contains it (QM-E472 -> QM-E47x, QM-E404 -> QM-E4xx)."""

    var code: String  # "QM-E4xx", "QM-E47x"
    var category: String
    var title: String  # section title in docs/reference/errors.md
    var owner: String  # owning subsystem / module
    var note: String  # extra paragraph for docs/reference/errors.md ("" = none)
    var warning: Bool  # QM-Wxxx range
    var first: Int
    var last: Int

    def contains(self, code: String) -> Bool:
        var bs = code.as_bytes()
        if len(bs) != 7 or not code.startswith("QM-"):
            return False
        var k = Int(bs[3])
        if k != ord("E") and k != ord("W"):
            return False
        if not (_is_d(Int(bs[4])) and _is_d(Int(bs[5])) and _is_d(Int(bs[6]))):
            return False
        if (k == ord("W")) != self.warning:
            return False
        var n = _parse_int_at(code, 4)
        return n >= self.first and n <= self.last


def _e(mut out: List[ErrorInfo], code: String, cat: String, meaning: String, hint: String):
    out.append(ErrorInfo(code, cat, meaning, hint))


def _r(mut out: List[ErrorRange], code: String, cat: String, title: String, owner: String,
       first: Int, last: Int, note: String = ""):
    out.append(ErrorRange(code, cat, title, owner, note, code.startswith("QM-W"), first, last))


def error_ranges() -> List[ErrorRange]:
    """Code ranges -> owning subsystem (codes are never reused across ranges).
    Ordered as the sections of docs/reference/errors.md."""
    var r = List[ErrorRange]()
    _r(r, "QM-E0xx", "circuit", "Circuit structure", "Circuit structure (qumo.ir.circuit: validate, builders)", 0, 99)
    _r(r, "QM-E1xx", "parameters", "Parameters", "Symbolic parameters and binding", 100, 199)
    _r(r, "QM-E2xx", "functors", "Functors (inverse / controlled / power)", "inverse()/controlled()/power() transforms", 200, 299)
    _r(r, "QM-E3xx", "pauli", "Pauli observables", "Pauli strings / observables (qumo.ir.pauli)", 300, 399)
    _r(r, "QM-E4xx", "simulation", "Simulation and execution", "CPU state-vector simulation, sampling and execution (qumo.sim, qumo.exec)", 400, 499)
    _r(r, "QM-E47x", "gpu", "GPU acceleration", "GPU state vector and GPU Pauli frames (qumo.gpu; builds made with -D QUMO_GPU)", 470, 479,
       "See [GPU](../guides/gpu.md). Only GPU entry points raise these codes. The MCP tool `qumo_run_device` and `qumo.gpu.dispatch.sample_on(..., \"gpu\")` never fail because the GPU is missing: they run on the CPU and report warning QM-W020. They do fail with QM-E472 when precision 'fp64' is requested on an Apple GPU, which has no fp64.")
    _r(r, "QM-E5xx", "qasm", "OpenQASM", "OpenQASM 2/3 parsing and export (qumo.ir.qasm, qumo.ir.qasm2)", 500, 599)
    _r(r, "QM-E59x", "qir", "QIR export", "QIR export, Base Profile (qumo.ir.qir)", 590, 599,
       "Raised by `qumo.ir.qir.to_qir` (CLI `qumo convert --to qir`, MCP `qumo_convert` with `to: \"qir\"`). The checks run before any text is written, in this order: `Circuit.validate()` (QM-E001 to QM-E003, QM-E006), unbound parameters (QM-E102), register sizes (QM-E592), a non-finite global phase (QM-E591), then the first offending instruction in program order, then clbits that no measurement writes, then the global phase comment against the line limit. QM-E593 is an internal error. The contract is in the docstring of qumo/ir/qir.mojo.")
    _r(r, "QM-E6xx", "compiler", "Compiler", "Compiler passes, pass pipelines and targets (qumo.compiler)", 600, 699)
    _r(r, "QM-E64x", "training", "AI-transpiler training", "Native training stack of the AI-transpiler models (rl/: qrl and qumo_bridge)", 640, 649,
       "Raised by the training tools (`train_synth`, `train_all`, `train_route`, `export_synth`, `export_route`, `eval_synth`, `route_tool`, `models_verify`) and by the `qrl` library (rl/). They never occur while compiling or running a model. See [AI transpiler](ai-transpiler.md) and rl/docs/TRAINING.md.")
    _r(r, "QM-E7xx", "stabilizer", "Stabilizer simulation and QEC", "Stabilizer / Pauli-frame simulation and QEC (qumo.sim.stabilizer, qumo.sim.frame, qumo.qec)", 700, 799,
       "See [Error correction](qec.md).")
    _r(r, "QM-E8xx", "algorithms", "Algorithms", "Algorithms library (qumo.algorithms)", 800, 899)
    _r(r, "QM-E9xx", "interface", "Interface", "JSON, MCP tools, CLI and device selection (qumo.ai, cli); QM-E999 = uncategorized", 900, 999)
    _r(r, "QM-E95x", "hardware", "Hardware plugins", "Hardware plugins (Python package plugins/hardware: IBM Quantum via Qiskit Runtime, Quantinuum via pytket/qnexus)", 950, 959,
       "Raised by the Python package `qumo_hardware`, not by the Mojo core. This block mirrors `CATALOG` in plugins/hardware/qumo_hardware/errors.py (tests/test_mcp.mojo checks that every code used there is listed here). See [Hardware plugins](../guides/hardware-plugins.md#error-codes); `python -m qumo_hardware errors --json` prints the plugin's own catalogue. Messages never contain credentials.")
    _r(r, "QM-E96x", "benchmark", "Benchmark harness", "Benchmark harness (bench/run_benchmarks.py, Python)", 960, 969,
       "Raised by the Python benchmark harness, not by the Mojo core. Reported in the result JSON (`suites.<name>.reason`) and on stderr; a suite failure never aborts the run. See [Benchmarking on cloud GPUs](../benchmarks/cloud-gpus.md).")
    _r(r, "QM-W0xx", "warning", "Warnings", "Warnings: lint findings QM-W001..W019 (qumo.ai.diagnostics.lint), execution notes QM-W020..W049, OpenQASM parser warnings QM-W050..W053, QM-W055 and QM-W056, Program lint QM-W054", 0, 99)
    return r^


def range_index_of(code: String, ranges: List[ErrorRange]) -> Int:
    """Index of the narrowest range containing `code`, -1 if none."""
    var best = -1
    for i in range(len(ranges)):
        if ranges[i].contains(code):
            if best < 0 or ranges[i].last - ranges[i].first < ranges[best].last - ranges[best].first:
                best = i
    return best


def error_catalog() -> List[ErrorInfo]:
    """All documented codes: the single source of truth behind
    `qumo describe errors`, the `qumo_describe` MCP tool and docs/reference/errors.md
    (generated; tests/test_mcp.mojo fails when the file is stale or when a
    code raised in qumo/, cli/, python/, plugins/hardware or
    bench/run_benchmarks.py is missing here)."""
    var c = List[ErrorInfo]()
    # circuit structure
    _e(c, "QM-E001", "circuit", "An instruction uses a qubit index outside the circuit.", "Valid qubits are 0..num_qubits-1; enlarge the register or fix the index.")
    _e(c, "QM-E002", "circuit", "A multi-qubit gate repeats the same qubit.", "Each operand of a gate must be a distinct qubit.")
    _e(c, "QM-E003", "circuit", "A measurement or condition refers to a classical bit beyond the classical register, or a DETECTOR/OBSERVABLE refers to an out-of-range index or measurement record.", "Declare enough classical bits or fix the condition/detector/observable index.")
    _e(c, "QM-E006", "circuit", "An instruction has an unknown opcode, or an index outside the circuit's Kraus, noise, Pauli, condition or parameter tables.", "Build instructions with the Circuit methods, which fill these tables.")
    _e(c, "QM-E005", "circuit", "Unknown circuit drawing style.", "Use 'ascii' or 'unicode'.")
    _e(c, "QM-E004", "circuit", "A register condition (Circuit.c_if_register, OpenQASM 2 'if(c==N)') needs matching non-empty bit and value lists.", "Pass one value (0 or 1) per condition bit.")
    # parameters
    _e(c, "QM-E101", "parameters", "Number of parameter values does not match the circuit's symbolic parameters.", "Pass one value per parameter, in circuit.param_names order (or a name->value object).")
    _e(c, "QM-E102", "parameters", "Operation needs a circuit without unbound parameters (e.g. OpenQASM 2 or QIR export).", "Call circuit.bind(values) first (CLI and MCP: pass 'params'), or export OpenQASM 3, which keeps 'input float' parameters.")
    # functors
    _e(c, "QM-E201", "functors", "inverse() on a circuit with non-unitary operations.", "Remove measurements/resets/noise or split the circuit.")
    _e(c, "QM-E202", "functors", "controlled() does not support a gate, or needs bound parameters.", "Bind parameters, or translate to the {u, cx} basis first.")
    _e(c, "QM-E203", "functors", "The requested control qubit is already used by the circuit.", "Pick a fresh control qubit.")
    _e(c, "QM-E204", "functors", "A multi-controlled gate uses a qubit twice among its controls, target and ancillas.", "Controls, target and ancillas must all be distinct.")
    _e(c, "QM-E205", "functors", "Unknown multi-controlled synthesis mode.", "Use auto, noaux, clean, dirty or split.")
    _e(c, "QM-E206", "functors", "The multi-controlled synthesis mode needs more ancillas than were given, or clean ones and `clean` is False.", "Pass more ancillas (with clean=True if they start in |0>), or use mode 'auto'.")
    # pauli
    _e(c, "QM-E301", "pauli", "Malformed Pauli expression.", "Write e.g. '0.5*Z0 Z1 - 1.2*X0' or dense labels '0.5*ZZI'.")
    _e(c, "QM-E302", "pauli", "Pauli index >= 64.", "QUMO Pauli strings are bit-packed into 64 qubits.")
    _e(c, "QM-E303", "pauli", "Dense Pauli labels of different lengths.", "Pad labels with I to the same length.")
    # simulation / execution
    _e(c, "QM-E401", "simulation", "evolve()/statevector cannot apply classically-conditioned gates.", "Use sample() (trajectories) for dynamic circuits.")
    _e(c, "QM-E402", "simulation", "Sampling a circuit without measurements.", "Add measurements (measure_all) or use statevector/expectation.")
    _e(c, "QM-E403", "simulation", "Estimator task failed for at least one parameter set.", "Inspect the nested error of the failing parameter set.")
    _e(c, "QM-E404", "simulation", "State vector too large for the requested operation.", "Reduce the number of qubits or use a stabilizer method.")
    _e(c, "QM-E405", "simulation", "Observable acts on a qubit outside the state.", "Check Pauli indices (0-based, qubit 0 = least significant).")
    _e(c, "QM-E406", "simulation", "The sampler packs classical registers into 62 bits; the circuit has more clbits.", "Measure fewer bits or split the register.")
    _e(c, "QM-E407", "simulation", "Invalid index-bit swap layer (StateVector.apply_swap_layer): the qa/qb lists differ in length, a bit is outside [0, num_qubits), or a bit appears twice.", "Pass disjoint pairs of distinct in-range bits, one partner per entry.")
    _e(c, "QM-E420", "simulation", "split_pub needs a positive limit.", "Pass the device limit on parameter sets per job.")
    _e(c, "QM-E409", "simulation", "sample_ptsbe needs a static circuit with Pauli noise: no resets, classical conditions, mid-circuit measurements or Kraus channels.", "Use sample(), which runs per-shot trajectories.")
    _e(c, "QM-E410", "simulation", "Density matrix too large: 2^n x 2^n complex numbers.", "The limit is 15 qubits (16 GiB). Use sample_ptsbe or sample() for more.")
    _e(c, "QM-E411", "simulation", "The density-matrix simulator cannot follow one classical branch: classical conditions, or sampling after a mid-circuit measurement.", "Use sample(), which runs per-shot trajectories.")
    _e(c, "QM-E412", "simulation", "Stabilizer branching exceeded its branch limit (2^20): too many non-Clifford gates on non-commuting Paulis.", "Reduce the number of non-Clifford gates, or use the state vector.")
    _e(c, "QM-E413", "simulation", "The stabilizer branching simulator has no decomposition for this gate.", "Translate the circuit to Clifford gates and rotations first.")
    _e(c, "QM-E414", "simulation", "Invalid or unsupported Kraus channel: wrong shape, not trace preserving, or used on a simulator that needs Pauli noise, or a noise instruction the simulator does not take (density matrix: PAULI_CHANNEL_2 and E; PTSBE: E), or a noise probability (or sum of them) outside [0, 1].", "Pass matrices with sum K^dag K = identity and probabilities in [0, 1]; run them on density_evolve() or sample().")
    _e(c, "QM-E415", "simulation", "An angle perturbation cannot apply: the standard deviation or the offset is not finite, or the standard deviation is negative.", "Pass a finite offset and a standard deviation >= 0, e.g. gaussian_angle_perturbation(circuit, 0.01, seed).")
    _e(c, "QM-E416", "simulation", "evolve()/expectation() (CPU and GPU) cannot take a circuit with a reset, a noise channel or a mid-circuit measurement: a pure state would silently drop it.", "Use sample() (trajectories) or the density-matrix simulator; terminal measurements are fine.")
    _e(c, "QM-E430", "simulation", "The complex SVD (qumo.core.svd) refused its input: a negative dimension, a matrix over its cap (min(m, n) <= 1024 and m * n <= 2^22; a CMatrix holds at most 2^28 entries), or a NaN or infinite entry.", "Pass a finite matrix within the cap; for an MPS, lower max_bond.")
    _e(c, "QM-E431", "simulation", "The complex SVD did not converge within its iteration limit (60 Jacobi sweeps for min(m, n) < 25, or 60 * min(m, n) bidiagonal QR iterations otherwise).", "Report the matrix; check it for entries spanning more than about 300 orders of magnitude.")
    _e(c, "QM-E432", "simulation", "The matrix product state simulator (qumo.sim.mps) cannot run this circuit: a measurement followed by more gates on the measured qubit, a reset, a noise channel or a classically conditioned gate. Terminal measurements are ignored.", "Use sample() (trajectories) or the density-matrix simulator for these circuits.")
    _e(c, "QM-E433", "simulation", "Invalid MPS options or size: num_qubits outside [1, 4096], max_bond outside [1, 512], cutoff outside [0, 1), tensors that could exceed 4 GiB, shots outside [1, 10^7], or more than 2^27 sampled bits (shots x num_qubits) in one sample call.", "Lower max_bond or the number of qubits; cutoff is relative to the largest singular value of a split.")
    _e(c, "QM-E434", "simulation", "An MPS query or gate got an invalid argument: a qubit outside the state, the same qubit twice, a bit list or Pauli label of the wrong length or with a bad character, a basis index out of range, or a state truncated to zero norm.", "Pass one bit (0/1) or one Pauli (I/X/Y/Z, label leftmost = qubit n-1) per qubit, and distinct qubits 0 .. n-1.")
    _e(c, "QM-E435", "simulation", "Pauli propagation (propagate_pauli) cannot take the circuit: more than 64 qubits, a classically conditioned gate, a reset, a mid-circuit measurement, a Kraus channel, PAULI_CHANNEL_2 or a correlated error.", "It takes unitary gates, terminal measurements and X/Y/Z_ERROR, PAULI_CHANNEL_1, DEPOLARIZE1/2 noise; use density_evolve() or sample() for the rest.")
    _e(c, "QM-E436", "simulation", "Pauli propagation holds more Pauli strings than max_terms (default 2^22), or max_terms < 1.", "Truncate with min_abs_coeff or max_weight and read the reported error bound, or raise max_terms if memory allows (up to about 140 bytes per string of max_terms at the peak).")
    _e(c, "QM-E408", "simulation", "Invalid cache-block size for execute_plan_reordered (need 1 <= nb <= num_qubits).", "Use execute_plan(), or pass nb in [1, num_qubits].")
    _e(c, "QM-E480", "simulation", "A shot of a Program passed its budget of loop iterations (max_iterations, default 65536 back-edges per shot).", "The loop may never exit; raise max_iterations if it is only long.")
    _e(c, "QM-E481", "simulation", "Division or remainder by zero, or an integer power with a negative exponent, while a shot of a Program ran. The message gives the shot and line.", "Guard the divisor with an if.")
    _e(c, "QM-E482", "simulation", "A float reached an integer or a gate angle as NaN, infinite or out of range of the target type, an input value is not finite, or a for-loop range holds a uint at or above 2^63 that it cannot read.", "Guard the value, or use a wider integer.")
    _e(c, "QM-E483", "simulation", "A simulation method that cannot run a Program ('density', 'ptsbe', 'frame': they need one fixed sequence of operations for all shots), or an unknown method name.", "Use 'auto', 'statevector', 'tableau' or 'branching'.")
    _e(c, "QM-E484", "simulation", "An opcode that a Program block cannot run: blocks take unitary gates, measure, reset, noise, barrier and tick.", "Report it: every other walker of the instruction list would skip such an opcode in silence.")
    _e(c, "QM-E450", "simulation", "Invalid physical error rate (out of [0, 1], or above the surface-code threshold for fault-tolerant estimates).", "Probabilities must lie in [0, 1]; fault-tolerant estimation needs p < 1e-2.")
    _e(c, "QM-E460", "execution", "No devices available in the execution pool.", "Add Device.cpu() at least.")
    _e(c, "QM-E461", "execution", "A workflow job fits no device in the pool (too many qubits).", "Add a device with more qubits, or a stabilizer device for Clifford circuits.")
    _e(c, "QM-E462", "execution", "A workflow job depends on a job that is not an earlier job.", "Add jobs in dependency order; a job may only depend on earlier jobs.")
    _e(c, "QM-E463", "execution", "A workflow job is pinned (add_sample / add_estimate device=..., qumo_py.schedule job 'device') to a device name that is not in the pool.", "Use the name of a Device in the pool passed to plan()/run(), or device=\"\" to let HEFT choose.")
    _e(c, "QM-E464", "execution", "A workflow job is pinned to a device that cannot run it (more qubits than max_qubits, or a non-Clifford circuit on a Clifford-only device).", "Pin it to a larger / general device, or unpin it so HEFT places it.")
    # gpu
    _e(c, "QM-E470", "gpu", "GPU support is not compiled into this build.", "Rebuild with -D QUMO_GPU (make cli-gpu / py-gpu / test-gpu); on macOS install Xcode and run 'xcodebuild -downloadComponent MetalToolchain' first.")
    _e(c, "QM-E471", "gpu", "Dynamic or noisy circuit given to the GPU state-vector sampler (it runs static circuits: terminal measurements, no noise).", "Use qumo.gpu.dispatch.sample_auto or sample_on, which fall back to CPU trajectories.")
    _e(c, "QM-E472", "gpu", "float64 requested on an Apple GPU (Metal has no double precision): precision 'fp64' (argument or QUMO_GPU_PRECISION) or GpuStateVector[DType.float64].", "Use precision 'fp32' or 'auto' (GpuStateVector[DType.float32], the default on every GPU), or the CPU simulators, which run in fp64.")
    _e(c, "QM-E473", "gpu", "Sampling a GPU state with zero norm.", "Check the circuit and the initial state.")
    _e(c, "QM-E474", "gpu", "Circuit or host state is wider than the allocated GPU state.", "Allocate GpuStateVector(circuit.num_qubits).")
    _e(c, "QM-E475", "gpu", "The GPU executor has no kernel for an operation of the execution plan.", "Run this circuit on the CPU state vector (qumo.sim.runner).")
    _e(c, "QM-E476", "gpu", "An argument of a direct GpuStateVector call is not valid for the state: a qubit index that is negative or not below num_qubits, the same qubit twice in one multi-qubit gate, a Pauli mask (pauli_sums) that is negative or has a bit at or above num_qubits, X and Z mask lists of different lengths, a segment size that does not divide the state, or a negative width.", "Use distinct qubits 0 <= q < num_qubits, masks below 2^num_qubits and one Z mask per X mask. Circuits are checked by circuit.validate() before they reach the GPU.")
    _e(c, "QM-E477", "gpu", "A GPU state does not fit the memory that can be queried: the free memory the device reports for a GPU state, the machine's physical memory for a host-emulated one. The message gives the bytes needed (2 arrays of 2^n x 4 bytes in fp32, x 8 in fp64) and the bytes found.", "Use fewer qubits, fp32 instead of fp64, a device with more memory, or the stabilizer simulator for Clifford circuits.")
    # qasm
    _e(c, "QM-E500", "qasm", "OpenQASM syntax error (unexpected or missing token).", "Check the token at line:col; every statement ends with ';'.")
    _e(c, "QM-E501", "qasm", "Unexpected character in OpenQASM source.", "Remove it or check for a missing quote/comment marker.")
    _e(c, "QM-E502", "qasm", "Unterminated string literal or block comment.", "Close strings on the same line and comments with */.")
    _e(c, "QM-E503", "qasm", "Unsupported OpenQASM version.", "Use 'OPENQASM 3.0;' or 'OPENQASM 2.0;'.")
    _e(c, "QM-E504", "qasm", "OpenQASM feature outside QUMO's supported subset, or one a Circuit cannot hold: subroutines, or, in parse_qasm, while and classical assignment.", "Parse with parse_qasm_program or load_any for while and classical variables; see 'qumo describe capabilities' for the rest.")
    _e(c, "QM-E505", "qasm", "An expression or a block nests deeper than 256 levels.", "Split it into smaller expressions or statements; a chain of else-if arms counts as nesting too.")
    _e(c, "QM-E506", "qasm", "The source expands past its budget: 8 million items plus its length in bytes, where an item is a declared wire, a statement run (gate bodies and unrolled loops run again), a target of a broadcast or slice, a control, a repeat of pow, or a classical expression node a program keeps.", "Write the operations out, or build the circuit through the API. A pow of x, h, cx, s, sx or t folds into one period and costs nothing.")
    _e(c, "QM-E507", "qasm", "The source declares more wires than its operations use: 4096 beyond 3 per operation, the same rule as circuit_from_json.", "Shrink the registers to the qubits and bits the circuit uses.")
    _e(c, "QM-E510", "qasm", "Unknown gate name.", "Check the suggestions, run 'qumo describe gates', or define it with 'gate name(params) a, b { ... }'.")
    _e(c, "QM-E511", "qasm", "Wrong number of gate parameters.", "Match the gate signature, e.g. rz(theta) q[0];")
    _e(c, "QM-E512", "qasm", "Wrong number of qubit operands (including ctrl @ controls).", "Match the gate arity; controls of ctrl @ come first.")
    _e(c, "QM-E513", "qasm", "A gate uses the same qubit twice.", "Each operand must be a distinct qubit.")
    _e(c, "QM-E514", "qasm", "Broadcast over registers of different sizes.", "Broadcast operands must have equal size, or index single qubits.")
    _e(c, "QM-E520", "qasm", "Undeclared or wrong-kind identifier (register, parameter, gate argument).", "Declare it before use; check qubit vs bit registers.")
    _e(c, "QM-E521", "qasm", "Register index out of range.", "Valid indices are 0..size-1; slices [a:b] are inclusive.")
    _e(c, "QM-E522", "qasm", "Name declared twice, or a built-in constant (pi, tau, euler) declared as a name.", "Use unique names for registers, inputs, constants and gates, and none of pi, tau, euler.")
    _e(c, "QM-E523", "qasm", "Invalid register size.", "Register sizes must be positive integer constants.")
    _e(c, "QM-E530", "qasm", "A constant was required (index, size, exponent, gphase) but the expression is not constant/integer.", "Use numeric literals, const values or loop variables.")
    _e(c, "QM-E531", "qasm", "Parameter expression is not affine (product/quotient of inputs).", "QUMO parameters are coeff*input + offset; bind values or restructure.")
    _e(c, "QM-E532", "qasm", "Parameter expression mixes two different inputs.", "Use one input per gate angle (split into two gates if needed).")
    _e(c, "QM-E533", "qasm", "Math domain error (division by zero, log/sqrt of invalid value).", "Check the expression.")
    _e(c, "QM-E534", "qasm", "Unknown function or wrong arity in an expression.", "Supported: sin cos tan arcsin arccos arctan exp log sqrt abs floor ceiling pow mod.")
    _e(c, "QM-E540", "qasm", "Measurement maps a different number of qubits and bits.", "Qubit and bit operands must have equal size.")
    _e(c, "QM-E541", "qasm", "Unsupported condition: nested if, '||', 'else' after a register or '&&' test, a body that writes a bit it still tests, or a switch on a copy of bits measured since.", "Conditions test a bit, a whole register or an '&&' chain of bits; keep writes to tested bits at the end of the body.")
    _e(c, "QM-E550", "qasm", "Invalid gate modifier (non-integer pow, bad ctrl count).", "Use inv @, ctrl(n) @, negctrl @ or pow(k) @ with integer k.")
    _e(c, "QM-E551", "qasm", "Gate definition expands recursively.", "Gates must not call themselves.")
    _e(c, "QM-E552", "qasm", "OpenQASM export cannot express something: a single-bit condition on a multi-bit register (OpenQASM 2), a register condition that does not cover every clbit, or a constant that is NaN or infinite.", "Export OpenQASM 3 (to_qasm) for single-bit conditions; condition on single bits or on the whole register; compute a non-finite value at run time.")
    _e(c, "QM-E580", "qasm", "Classical type error: a cast the OpenQASM table refuses, or operands that do not mix (int with uint, float with angle, shift of an int).", "Cast one operand explicitly; docs/reference/control-flow.md has the rules.")
    _e(c, "QM-E581", "qasm", "A classical variable may be read before it is assigned, on some path through the program.", "Assign it on every path, for example where it is declared. Bits start at 0 and are exempt.")
    _e(c, "QM-E582", "qasm", "Classical type not representable: a width outside 1..64, float[32], or a mutable angle without a width.", "float is binary64; write angle[n] for a variable.")
    _e(c, "QM-E583", "qasm", "Malformed control flow: break or continue outside a loop, else or case without its opener, or a region left open.", "Check the nesting of the block.")
    _e(c, "QM-E584", "qasm", "A value known only at run time where a constant is needed: qubit index, size, modifier, const initializer.", "Use a constant, or a for loop that can unroll.")
    _e(c, "QM-E585", "qasm", "A Program with classical variables or runtime control flow was given to an operation that needs one Circuit: exact state vector, expectation value, density matrix, OpenQASM 2, QIR export, resource estimates, device emulation, encoding.", "Sample it with qumo_run_qasm, or keep the part you need in a straight-line circuit.")
    _e(c, "QM-E586", "qasm", "Detector or observable in a program with runtime control flow: they index measurements as if each ran once, and no decoder takes a syndrome of varying length.", "Move the QEC circuit out of the loop.")
    _e(c, "QM-E587", "qasm", "Program JSON (qumo.program.v1) that cannot be read: a wrong format, a missing field, or an index outside its table.", "Pass the output of program_to_json or qumo_convert with to='json'; docs/reference/control-flow.md has the format.")
    _e(c, "QM-E560", "qasm", "Invalid '#pragma qumo' directive.", "See docs/reference/ai-native.md for detector/observable/tick/param pragmas.")
    _e(c, "QM-E570", "qasm", "Invalid or too large for-loop range.", "Use constant inclusive ranges [a:b] / [a:step:b] or sets {a, b}.")
    # QIR export
    _e(c, "QM-E590", "qir", "QIR Base Profile export: an operation on a qubit after its measurement (a second measurement included), a reset after the qubit's first use, or a classically conditioned instruction. The Base Profile has no mid-circuit measurement, reset or branches.", "Measure each qubit once, after its last gate, unconditionally; or export OpenQASM 3 (to_qasm, qumo convert --to qasm3), which keeps all three.")
    _e(c, "QM-E591", "qir", "QIR export: a clbit that no measurement writes (every clbit is recorded in the output), a measurement into a clbit outside the register, a NaN or infinite angle or global phase, or an opcode with no QIR form.", "Measure into every clbit or declare only the clbits you measure; use finite angles and a finite global phase; build the circuit from QUMO's gates.")
    _e(c, "QM-E592", "qir", "QIR export limit: more than 2^20 qubits, or an entry point of more than 2^20 lines of calls and comments (gates after lowering, measurements, the initialize call, output records, noise comments and the global phase comment). Checked before any text is written; it keeps a module below 2^20 * 220 bytes + 4 KiB (about 231 MB).", "Split the circuit, or export OpenQASM 3 (to_qasm, qumo convert --to qasm3). When noise comments count toward the lines, the message says how many: remove those channels (the '#pragma qumo' noise lines, or Circuit.without_noise() in Mojo), which QIR export writes only as comments.")
    _e(c, "QM-E593", "qir", "QIR export: internal error, the exporter broke one of its own invariants (its second pass wrote a different number of lines than the first counted, the text outgrew the size reserved for it, or the lowering of a gate did not end).", "Report this as a QUMO bug, with the circuit.")
    # compiler
    _e(c, "QM-E600", "compiler", "Unknown pass name in a pass pipeline.", "List passes with the pass manager docs; e.g. 'cancel,commute,fuse1q'.")
    _e(c, "QM-E601", "compiler", "Malformed pass pipeline (unbalanced parentheses / syntax).", "Write pipelines like 'fixpoint(cancel,commute),route(sabre)'.")
    _e(c, "QM-E602", "compiler", "Bad pass argument (unknown layout/routing method, fixpoint options).", "Check the pass argument names and values.")
    _e(c, "QM-E603", "compiler", "Basis translation impossible (no usable 2-qubit entangler or decomposition rule).", "Include an entangler (cx, cz, ecr, iswap, rxx, rzz) in the target basis.")
    _e(c, "QM-E604", "compiler", "A 1-qubit gate cannot be expressed in the target basis.", "Add rz+sx, u, or rx+ry style 1-qubit gates to the basis.")
    _e(c, "QM-E605", "compiler", "Circuit is wider than the target.", "Pick a larger target or reduce the circuit width.")
    _e(c, "QM-E606", "compiler", "Interacting qubits are in disconnected parts of the coupling map.", "Use a connected target or a layout that keeps interacting qubits together.")
    _e(c, "QM-E607", "compiler", "Routing needs gates on at most 2 qubits.", "Run 'unroll3q' (or 'basis') before 'route'.")
    _e(c, "QM-E609", "compiler", "Optimization level out of range.", "Use 0..3.")
    _e(c, "QM-E610", "compiler", "Unknown gate name in a basis specification.", "Use gate names like rz,sx,x,cx,cz,ecr or a basis preset.")
    _e(c, "QM-E611", "compiler", "Invalid target specification (topology/size).", "Use '<topology>:<size>', e.g. 'grid:4x4', 'line:20', 'heavy_hex:5'.")
    _e(c, "QM-E612", "compiler", "Invalid coupling map (edges, distance, qubit count).", "Edges are pairs of distinct qubits; heavy_hex distance is odd.")
    _e(c, "QM-E615", "compiler", "Compiled circuit does not conform to the target (basis or connectivity).", "Add 'route' and 'basis' passes before 'check', or use a preset level.")
    _e(c, "QM-E616", "compiler", "Unknown synthesis method or model name.", "method=auto|exact|astar|greedy|policy; list models with describe.")
    _e(c, "QM-E617", "compiler", "AI model file missing, corrupt, or failed checksum/format check.", "Set QUMO_MODEL_DIR or model_dir=, run make models-verify.")
    _e(c, "QM-E618", "compiler", "Block too wide for the requested synthesis method.", "Lower max_qubits or use method=greedy.")
    _e(c, "QM-E619", "compiler", "Synthesized block not equivalent to the original (strict mode).", "Report a bug; non-strict mode silently keeps the original.")
    _e(c, "QM-E620", "compiler", "AI model incompatible with the request (kind, size, topology or gate set).", "Use model=auto.")
    _e(c, "QM-E621", "compiler", "Invalid target calibration or angle bounds: wrong number of values, an unknown edge, a gate without one angle, or an empty interval.", "One value per qubit or edge; bounds look like rzz[0:pi/2].")
    _e(c, "QM-E623", "compiler", "to_pbc cannot take this circuit: unbound parameters, conditions, resets, noise or QEC annotations.", "Bind parameters and pass a circuit of unitary gates and measurements.")
    _e(c, "QM-E624", "compiler", "A circuit with E / correlated_error was given to the compiler: its qubits live in a side table no pass reads.", "Compile first, then add noise.")
    _e(c, "QM-E622", "compiler", "A constant angle cannot be brought into the target's angle bounds.", "A Pauli rotation needs an interval covering [0, pi/2] up to a period; widen the bounds or drop them.")
    # stabilizer / qec
    _e(c, "QM-E630", "compiler", "A Program cannot use the AI presets, synthesis passes or the learned router, which need a whole circuit, nor a second route or a relabeling pass inside fixpoint.", "Use a preset level, or a pipeline with one route and none of these.")
    _e(c, "QM-E631", "compiler", "A compiled Program failed verification: a different control structure, two layouts meeting on a control-flow edge, or a block that does not equal its source.", "Report the program; run a lower optimization level meanwhile.")
    _e(c, "QM-E632", "compiler", "No SWAP network was found to bring a region of a Program back to its entry layout.", "Report the program; check that the target's coupling graph is what you meant.")
    _e(c, "QM-E633", "compiler", "A gate with target angle bounds takes an angle known only at run time, which cannot be wrapped into the bounds.", "Use a gate without bounds, or drop the bounds.")
    # native AI-transpiler training (rl/: qrl and qumo_bridge)
    _e(c, "QM-E640", "training", "Bad usage of a training tool or library call: a missing, repeated, unknown or out-of-range option or argument (for example both or neither of --iters and --budget-s).", "Run the tool without arguments for its usage line; see rl/docs/TRAINING.md.")
    _e(c, "QM-E641", "training", "Invalid topology or coupling graph for training: a malformed spec, an empty edge list, a self loop, a disconnected graph, or a highest qubit that is not n-1.", "Use a spec like 'line:6', 'ring:5', 'grid:2x3' or 'heavyhex_frag:H7' with a connected coupling graph.")
    _e(c, "QM-E642", "training", "Invalid training environment or network: an unsupported gate (only H, S, CX and SWAP train), a state that is too wide, an action outside the gate set, or a network that does not match the environment.", "Check the gate set and sizes; the network must have the environment's observation size and number of actions.")
    _e(c, "QM-E643", "training", "Training diverged: the loss or a weight became NaN or infinite.", "The last finite checkpoint was written; lower the learning rate or resume from it with --resume.")
    _e(c, "QM-E644", "training", "A written model or checkpoint does not read back identically, or its embedded test vectors disagree with an independent forward pass.", "Re-run the export; the previous model directory and INDEX.json were left untouched.")
    _e(c, "QM-E645", "training", "A weight does not fit in f16 (overflow to infinity) or is not finite when a model is exported.", "Export with --dtype f32, or retrain with a lower learning rate.")
    _e(c, "QM-E646", "training", "Teacher data is malformed or too small: the file size is not a multiple of 328 bytes, a record is out of range, a cost is NaN, or there are too few rows for the validation split.", "Pass files written by `route_tool gen`.")
    _e(c, "QM-E647", "training", "Warm start is incompatible: the source is not a run directory or model container of the same kind, or its architecture, gate set or hidden size differs.", "Use a run directory or model of the same kind and sizes, or leave out --init.")
    _e(c, "QM-E648", "training", "The campaign file is malformed or names an unknown model.", "See rl/drivers/synth/campaign.json for the format.")
    _e(c, "QM-E649", "training", "A trained model failed the keep rule of the block evaluation (beam-8 policy against greedy synthesis), or no decision was printed.", "Train longer or from a better start; the model was not published.")
    _e(c, "QM-E701", "stabilizer", "Non-Clifford operation in a stabilizer-only path.", "Use the state-vector simulator, or keep rotations at multiples of pi/2.")
    _e(c, "QM-E702", "stabilizer", "Unbound parameters in a stabilizer/Stim export path.", "Bind parameters first.")
    _e(c, "QM-E703", "stabilizer", "Detectors/observables are not deterministic in the noiseless circuit.", "Check the measurement records referenced by detectors.")
    _e(c, "QM-E704", "stabilizer", "Unsupported feed-forward for the stabilizer/frame simulator.", "Only Pauli X/Y/Z conditioned on one measured bit is supported.")
    _e(c, "QM-E705", "stabilizer", "Register too large for the requested output.", "Reduce clbits/observables or use another output format.")
    _e(c, "QM-E706", "qec", "Invalid QEC code parameters.", "Check code name, distance, rounds and basis.")
    _e(c, "QM-E707", "qec", "Unknown decoder name.", "Use 'mwpm' (exact matching by sparse blossom, the default; aliases 'matching', 'pymatching'), 'sparse_blossom' (same decoder; aliases 'sparse-blossom', 'sparseblossom', 'sb'), 'mwpm_correlated' (two-pass correlated matching, opt-in; aliases 'correlated', 'pymatching-correlated'), 'mwpm_dense' (dense-blossom MWPM, small codes; aliases 'mwpm-dense', 'dense_mwpm', 'dense'), 'uf' (union-find; aliases 'union_find', 'unionfind') or 'lookup' (aliases 'lut', 'table'), or pass your own Decoder to sample_and_decode().")
    _e(c, "QM-E708", "qec", "Decoding failure (reserved; decoders currently count isolated defects in a failures field).", "Check the detector error model / syndrome size.")
    _e(c, "QM-E709", "noise", "Invalid calibration data or noise model.", "Check T2 <= 2*T1 (T1 <= 0 or T2 <= 0 means no decay in that channel), readout and one-qubit gate errors in [0, 0.5], the two-qubit gate error in [0, 0.75], a model as wide as the circuit, non-empty calibration counts, and for readout mitigation p01 and p10 that are probabilities with p01 + p10 != 1.")
    _e(c, "QM-E710", "noise", "Exponential/decay fit failed.", "Use more sequence lengths or shots; check the data decays.")
    _e(c, "QM-E711", "qec", "Invalid noise probabilities.", "Probabilities must lie in [0, 1].")
    _e(c, "QM-E712", "qec", "Internal invariant violation in the sparse-blossom decoder (never raised per shot; counted in SparseBlossomDecoder.anomalies, which must stay 0).", "Report the syndrome; decode it with 'mwpm_dense' meanwhile.")
    # fault-tolerant programming layer (qumo.ft, docs/reference/ft.md)
    _e(c, "QM-E713", "stabilizer", "Stabilizer tableau too large: 2n + 1 rows of 2n bits, about n^2 / 2 bytes. The limit is 262144 qubits (32 GiB).", "Split the circuit, or drop the wires no operation uses.")
    _e(c, "QM-E720", "ft", "Invalid Pauli label or Pauli size mismatch in a code definition (qumo.ft.pauli).", "One character I/X/Y/Z per physical qubit (character i = qubit i), optionally prefixed by + or -.")
    _e(c, "QM-E721", "ft", "Invalid stabilizer-code definition: wrong number of generators or logicals, anticommuting or dependent generators, logicals not commuting with the stabilizers or violating X_i Z_j relations.", "List n-k independent commuting generators and k X/Z logicals with canonical commutation; the message names the offending operators.")
    _e(c, "QM-E722", "ft", "Unknown code name or invalid code parameter (e.g. odd k for an Iceberg code).", "Use steane, five_qubit, css_422, noncss_422, helix, helix_10_2_3, iceberg_<even k>, surface_<d>, repetition_<d>, identity_<k> (qumo_ft_codes describes them).")
    _e(c, "QM-E723", "ft", "Circuit not suitable for gadget verification (sizes do not match num_blocks*k / num_blocks*n, non-unitary or non-Clifford ops, conditioned ops, flag that never accepts).", "Clifford gadgets: unitary Clifford circuits; state preparations: valid_stabilizer_state_preparation; magic states: valid_magic_state_preparation.")
    _e(c, "QM-E724", "ft", "Gate or logical op not supported by the chosen QEC architecture (no decomposition into its logical gate set).", "Translate to {h, s, t, cx, rz} first, or pick the architecture that implements it (Iceberg: native rotations; Steane: Clifford+T).")
    _e(c, "QM-E725", "ft", "The architecture ran out of logical blocks (more simultaneously live logical qubits than n_blocks * k).", "Build the architecture with a larger n_blocks (SteaneBuilder().build(n_blocks)); magic states also occupy a block while live.")
    _e(c, "QM-E726", "ft", "Unsupported classically-conditioned logical operation (conditioned T / magic-state injection, measurement, reset, or cross-block conditioned SWAP on Iceberg).", "Condition Clifford gates only; make non-Clifford gates unconditional (e.g. conditioned SWAP into a scratch qubit, as the comparator Rz does).")
    _e(c, "QM-E727", "ft", "Invalid architecture option, QEC policy or malformed logical program (unknown style/cost key, bad factory sizes, use of a consumed logical handle).", "Check qumo.ft.arch option names; logical handles come from alloc()/prep_t() and are consumed by measure/free/inject.")
    _e(c, "QM-E728", "ft", "Invalid Rz-synthesis option (epsilon outside (0, 1), T budget outside [0, 24], bad comparator attempts or angle register).", "epsilon 1e-2 with max_t 16 is the default; comparator angle registers hold n + 2 clbits (comparator_register_size).")
    _e(c, "QM-E729", "ft", "Emulation request not supported (state vector wider than its limit, non-Clifford circuit on the tableau method, non-deterministic program in an error-rate sweep, shots < 1).", "Use method 'auto', fewer logical qubits / magic_prep 'nonft' for state-vector runs, or a deterministic program for error-rate sweeps.")
    _e(c, "QM-E732", "qec", "Invalid PAULI_CHANNEL_2 or correlated error: wrong number of probabilities or letters.", "15 probabilities in Stim's order; one Pauli letter per qubit.")
    _e(c, "QM-E733", "qec", "ELSE_CORRELATED_ERROR has no detector error model.", "Sample it with the Pauli-frame simulator.")
    _e(c, "QM-E734", "qec", "Stim circuit text could not be imported: unknown or unsupported instruction, bad target, REPEAT nested too deeply, or too many instructions after unrolling.", "See the message; docs/reference/qec.md lists what from_stim takes and its limits.")
    _e(c, "QM-E735", "qec", "Stim detector error model text could not be parsed, a repeat nests too deeply, or it unrolls to too many instructions.", "Use Stim's format: error(p) D0 D1 ^ D2 L0, detector, logical_observable, shift_detectors, repeat.")
    _e(c, "QM-E736", "qec", "Invalid sliding-window setup: window, step, or missing detector round data.", "0 < step <= window, and (rounds - window) % step == 0 when window < rounds (a window of rounds or more is one window); the DEM needs detector coordinates or an explicit round per detector.")
    _e(c, "QM-E737", "qec", "missing_detectors needs a Clifford circuit with at most 20000 measurements.", "Bind parameters and remove non-Clifford gates.")
    _e(c, "QM-E731", "qec", "Correlated matching needs error probabilities up to 0.5.", "Use plain 'mwpm' for this detector error model.")
    _e(c, "QM-E739", "qec", "apply_noise_model got a unitary gate of arity 3 (CCX, CSWAP, CCZ) while the noise model has gate errors; a 3-qubit gate has no gate-error rule.", "Decompose it into 1- and 2-qubit gates first (qumo.compiler.basis.unroll_3q, or transpile to a target without CCX), then add noise.")
    _e(c, "QM-E740", "qec", "circuit_distance got an invalid argument (max_weight < 1 or node_limit < 1), a model with more than 64 observables or a negative detector id, or a mechanism whose ^ pieces do not XOR to its symptom.", "Use max_weight >= 1 and node_limit >= 1; running out of node_limit is not an error (status 'budget').")
    _e(c, "QM-E741", "qec", "A detector sector given to circuit_distance_with_sectors or projected_distance is empty or names a detector id the model does not have (neither below num_detectors nor up to the largest id a mechanism names).", "Pass nonempty lists of valid detector ids, or let circuit_distance_reduced choose them with detector_sectors(dem).")
    _e(c, "QM-E742", "qec", "Complementary gap: the observable is not in the model or no matching-graph edge flips it, an edge between two detectors flips it, or the model has conflicting parallel edges, or postselection_curve got no shots, lists of unequal length, a NaN score, a failure value outside [0, 1] or an acceptance fraction outside (0, 1].", "Build the model with decompose=True so the observable is flipped only by boundary edges; pass one failure value in [0, 1] per score and 0 < alpha <= 1.")
    _e(c, "QM-E744", "qec", "Gap calibration (qumo.qec.gap_calibration) got invalid input: no shots or lists of unequal length, a NaN or negative gap, a failure value outside [0, 1], g_max NaN or <= 0, every shot in the overflow bin (gap >= g_max), no failure or no success at a positive gap below g_max (the slope is unbounded), a threshold tau, slope a, tolerance eta or error rate that is NaN, infinite or out of range, a ratio p_fast / (eta p_slow) that overflows, or a slope fit that did not converge.", "Pass one failure value in [0, 1] per gap and gaps >= 0 (+inf allowed); a slope fit needs both failures and successes at positive gaps below g_max; use finite tau >= 0, a > 0, eta > 0 and error rates in (0, 1].")
    _e(c, "QM-E730", "ft", "A computational circuit given to encode() contains noise channels, QEC annotations or unbound symbolic parameters.", "Encode noiseless, QEC-agnostic, bound circuits; add noise with qumo.ft.emulate.add_noise; use the comparator circuit for run-time angles.")
    _e(c, "QM-E738", "ft", "Input outside the scope of the exact fault-tolerance check (qumo.ft.faults): non-CSS code or state, more than 64 qubits or measurements, a conditioned or unsupported operation, a random verification measurement, a state group too large, or more fault sets than max_fault_sets.", "Use a CSS code and a one-block preparation of reset, measure, H, S, SDG, X, Y, Z, CX, CZ whose verification measurements are deterministic; lower t or raise max_fault_sets.")
    _e(c, "QM-E743", "ft", "Input outside the scope of the sign-fault enumeration of magic-state preparations (qumo.ft.magic_faults): a code with k != 1, fewer than n or more than 24 qubits, max_weight < 1, a conditioned gate, a noise channel or unbound parameter, a gate that is neither a named Clifford gate nor a rotation by a multiple of pi/2, nor T, T^dag or an X/Y/Z rotation by an odd multiple of pi/4 (a Clifford written as u(...) or cp(...) is also refused: rewrite it with named gates), a reset of a qubit in superposition, a fault-free run that is never accepted or does not prepare Rz(theta)|+>_L, or more fault sets than max_fault_sets.", "Pass an unconditioned k = 1 preparation of Clifford gates, T-type gates, measurements and resets that valid_magic_state_preparation accepts; lower max_weight or raise max_fault_sets.")
    # algorithms
    _e(c, "QM-E801", "algorithms", "Invalid algorithm option, or a tool argument its inputSchema does not declare (the message names it).", "Check the option names/values in the function docstring, or the tool's inputSchema for its argument names.")
    _e(c, "QM-E802", "algorithms", "Invalid size or index for an algorithm builder.", "Check qubit counts and indices.")
    _e(c, "QM-E803", "algorithms", "Hamiltonian/operator does not fit the register.", "Match observable qubits to the ansatz qubits.")
    _e(c, "QM-E804", "algorithms", "Parameter vector has the wrong length or index.", "Pass one value per circuit parameter.")
    _e(c, "QM-E805", "algorithms", "Circuit not supported by the chosen gradient/analysis method.", "Use parameter-shift or bind the unsupported gates.")
    _e(c, "QM-E806", "algorithms", "Unknown optimizer or gradient method.", "Use one of the documented method names.")
    _e(c, "QM-E807", "algorithms", "Problem too large for an exact/brute-force routine.", "Reduce the size or use a variational method.")
    _e(c, "QM-E808", "algorithms", "Invalid Trotterization options.", "steps >= 1, order 1 or even; scheme 'suzuki' (default) or 'mo8_q21', which needs order 8.")
    _e(c, "QM-E809", "algorithms", "Invalid graph specification.", "Edges are 'i-j' pairs of distinct non-negative nodes.")
    _e(c, "QM-E816", "algorithms", "Invalid SQD policy or trim settings.", "policy 'standard' or 'trim', ratios in (0, 1].")
    _e(c, "QM-E817", "algorithms", "Invalid multi-product formula: step counts must be distinct and positive, with a feasible L1 bound.", "Use distinct steps; 'approx' needs max_l1 >= 1.")
    _e(c, "QM-E818", "algorithms", "Invalid IQP model: a generator is empty or outside the register, or the weights do not match the parameter groups.", "One weight per parameter group; generators are non-empty lists of qubits.")
    _e(c, "QM-E819", "algorithms", "lie_closure passed max_dim.", "Raise max_dim: the algebra can have dimension up to 4^n - 1.")
    _e(c, "QM-E815", "algorithms", "T-REX cannot run: too many qubits, too few shots, or a calibration too close to 0.", "Use at most 62 qubits and shots >= num_twirls; raise calibration_shots.")
    _e(c, "QM-E810", "algorithms", "Invalid QPE options.", "1 <= n_eval <= 16 and a unitary on >= 1 qubit.")
    _e(c, "QM-E820", "algorithms", "Invalid multi-controlled gate construction.", "Check control/target/ancilla counts.")
    _e(c, "QM-E811", "algorithms", "A QUBO is too large for exact enumeration: brute force takes at most 24 variables.", "Use qubo_simulated_annealing, or fewer variables.")
    _e(c, "QM-E812", "algorithms", "A Pauli sum has X or Y terms, or a Z product of more than two qubits, so it is not a QUBO (only constants, Z and Z Z terms are quadratic).", "Diagonalise the problem first, or pass only Z and ZZ terms to ising_to_qubo.")
    _e(c, "QM-E813", "algorithms", "A schedule coefficient has knots that are not strictly increasing in time, or lie outside [0, total_time].", "List the times in increasing order inside [0, total_time].")
    _e(c, "QM-E814", "algorithms", "evolve_schedule got a step count below 1, or a Hamiltonian on another number of qubits than the state.", "Use steps >= 1 and the state of the schedule width.")
    _e(c, "QM-E822", "algorithms", "qubo_simulated_annealing got invalid parameters: num_reads or num_sweeps below 1, or a beta range that is not positive and increasing.", "Use num_reads >= 1, num_sweeps >= 1 and 0 < beta_min <= beta_max.")
    _e(c, "QM-E830", "algorithms", "Invalid QML template, embedding or observable arguments (qumo.algorithms.qml): wrong weight/feature count, bad wires, unknown rotation, zero-norm or oversized amplitude vector, diagonal observable above 12 qubits.", "Check the shapes in docs/reference/qml.md (weights L*n*3 for strongly entangling layers, 4^n-1 for ArbitraryUnitary, 15/3 for QCNN conv/pool).")
    _e(c, "QM-E831", "algorithms", "Shape mismatch in a QML kernel, dataset or training helper (qumo.algorithms.qkernels, datasets, qml_train).", "Kernel matrices are row-major N x M lists; X rows must share one width; predictions and labels must have equal length.")
    _e(c, "QM-E832", "algorithms", "metric_tensor()/QNG does not support the circuit: a trainable parameter in an unsupported gate (U, ...) or shared by several gates (e.g. QAOA gamma).", "Use one parameter per rx/ry/rz/p/cp/rxx/ryy/rzz/crx/cry/crz gate, or restrict with wrt=[...].")
    _e(c, "QM-E833", "algorithms", "Invalid optimizer state or settings (StepOptimizer, QNGOptimizer): the parameter or gradient length changed between steps, or a setting is out of range.", "Call reset() before optimising a vector of another length; check lr, momentum and beta values.")
    _e(c, "QM-E834", "algorithms", "Dataset file missing or malformed (load_csv, load_json_matrix).", "Run from the repository root (examples ship their data under examples/*/data); every CSV row needs the same number of numeric columns.")
    # interface (JSON / MCP / CLI / device selection)
    _e(c, "QM-E900", "interface", "Malformed JSON.", "Fix the JSON at the reported line/col (double-quoted keys, no trailing commas).")
    _e(c, "QM-E901", "interface", "Invalid JSON-RPC request.", "Send {\"jsonrpc\":\"2.0\",\"id\":1,\"method\":...,\"params\":{...}}.")
    _e(c, "QM-E910", "interface", "Missing required tool argument.", "See the tool's inputSchema in tools/list.")
    _e(c, "QM-E911", "interface", "Tool argument has the wrong JSON type.", "See the tool's inputSchema in tools/list.")
    _e(c, "QM-E912", "interface", "Unknown tool or command.", "List tools with tools/list or 'qumo help'.")
    _e(c, "QM-E913", "interface", "Invalid argument value (out of range, unknown name, unknown topic).", "Check allowed values in the inputSchema / 'qumo help <command>'.")
    _e(c, "QM-E914", "interface", "Observable acts on qubits outside the circuit.", "Use Pauli indices < num_qubits.")
    _e(c, "QM-E915", "interface", "A YAML document QUMO does not read: a tag such as !Name, an anchor or alias, block-style YAML, or a shape that is not a Pauli sum.", "QUMO reads flow-style YAML (JSON is a subset of YAML 1.2) and no tags, so no document can name a class or run code. Write the document in flow style.")
    _e(c, "QM-E920", "interface", "Cannot read input file.", "Check the path; use '-' to read from stdin.")
    _e(c, "QM-E921", "interface", "Invalid command-line usage.", "Run 'qumo help'.")
    _e(c, "QM-E930", "interface", "Circuit too large for dense state-vector output.", "Use sampling, fewer qubits, or raise max_qubits explicitly.")
    _e(c, "QM-E940", "interface", "Unknown simulator device name (qumo.gpu.dispatch.sample_on, qumo_run_device).", "Use 'auto', 'cpu' or 'gpu'.")
    _e(c, "QM-E941", "interface", "Unknown GPU precision selector: the 'precision' argument (sample_on, qumo_run_device, Device.gpu, qumo_py.sample_device, qumo run --precision) or the QUMO_GPU_PRECISION environment variable.", "Use 'auto' (QUMO_GPU_PRECISION when set, else the build default: fp32), 'fp32' or 'fp64'; QUMO_GPU_PRECISION accepts 'fp32' or 'fp64'.")
    # hardware plugins (Python; mirrors plugins/hardware/qumo_hardware/errors.py CATALOG)
    _e(c, "QM-E950", "hardware", "A QUMO Python extension (build/qumo_py.so, or build/qumo_hw_py.so for the native provider clients) could not be loaded.", "Run `make py` (and `make py-hw` for the provider clients) at the repository root, or set QUMO_PY_PATH to the directory containing them.")
    _e(c, "QM-E951", "hardware", "A provider SDK needed for this operation is not installed.", "Install the extra: pip install 'qumo-hardware[ibm]' or 'qumo-hardware[quantinuum]'.")
    _e(c, "QM-E952", "hardware", "Provider credentials are missing, expired or rejected.", "IBM: export QISKIT_IBM_TOKEN (and QISKIT_IBM_INSTANCE) or QiskitRuntimeService.save_account(); Quantinuum: run qnexus.login() once.")
    _e(c, "QM-E953", "hardware", "Unknown provider or backend name, or the backend is not available to this account.", "List backends with `python -m qumo_hardware backends --provider <name>`.")
    _e(c, "QM-E954", "hardware", "The circuit cannot be compiled for the backend (too many qubits, unsupported operation, parse error).", "Reduce the circuit width or check the circuit with `build/qumo validate`.")
    _e(c, "QM-E955", "hardware", "The compiled payload failed the provider's own validation (not ISA / not native).", "Report the circuit; retry with --provider-transpile to compare with the provider's compiler.")
    _e(c, "QM-E956", "hardware", "A shot, size or cost limit would be exceeded.", "Lower --shots, or raise --max-cost if the cost is intended.")
    _e(c, "QM-E957", "hardware", "Submission to a remote (billable) backend needs explicit confirmation.", "Review backend, shots and cost estimate, then re-run with --yes (CLI) or confirm=True (API).")
    _e(c, "QM-E958", "hardware", "Unknown job id (not in the local job store and not found at the provider).", "List known jobs with `python -m qumo_hardware jobs`.")
    _e(c, "QM-E959", "hardware", "The job failed, was cancelled, or its result is not available yet.", "Check `python -m qumo_hardware status <job>`; results exist only for completed jobs.")
    # benchmark harness (Python; bench/run_benchmarks.py)
    _e(c, "QM-E960", "benchmark", "Unknown or invalid config, preset, suite or option.", "Run `python bench/run_benchmarks.py --list`.")
    _e(c, "QM-E961", "benchmark", "Mojo build of a benchmark binary failed.", "Run the recorded build command by hand; GPU toolchains: docs/guides/gpu.md.")
    _e(c, "QM-E962", "benchmark", "A suite, command or build exceeded its timeout (process group killed).", "Raise `timeout_s` in the config or use `--quick` / smaller `qubits`.")
    _e(c, "QM-E963", "benchmark", "Required tool or binary missing (mojo, make, ...).", "Run `make setup`, or install the tool.")
    _e(c, "QM-E964", "benchmark", "Benchmark output could not be parsed.", "Inspect `output_tail` in the JSON; the binary's output format changed.")
    _e(c, "QM-E965", "benchmark", "Third-party baseline not installed or unusable (CUDA-Q, Aer GPU, Lightning).", "Install it in the interpreter named by the config / `QUMO_*_PYTHON`.")
    _e(c, "QM-E966", "benchmark", "Qubit width dropped: it does not fit `memory_fraction` of GPU memory or free host RAM.", "Use a larger GPU / High-RAM runtime, or lower `qubits`.")
    _e(c, "QM-E967", "benchmark", "No GPU, a GPU outside the Mojo/MAX support list, or unsupported precision (fp64 on Metal).", "Check `nvidia-smi` / `rocminfo`; `QUMO_FORCE_GPU=1` to try anyway.")
    _e(c, "QM-E968", "benchmark", "A benchmark binary (e.g. a GPU runtime error) or a baseline worker crashed or produced no result.", "Rerun the recorded command; for GPU errors add `MODULAR_DEBUG=device-sync-mode`.")
    _e(c, "QM-E969", "benchmark", "A test, `gpu-check` target or correctness check reported FAIL.", "Rerun the failing file: `.venv/bin/mojo run -I . <file>`.")
    _e(c, "QM-E999", "internal", "Uncategorized internal error (no QUMO code in the message).", "Report it with the input that triggered it.")
    # warnings: lint (W001-W019), execution notes (W020-W049), OpenQASM parser (W050-W053, W055), Program lint (W054)
    _e(c, "QM-W001", "lint", "Qubits are declared but never used.", "Shrink the register to save simulation memory (2x per qubit).")
    _e(c, "QM-W002", "lint", "A gate acts on a qubit after it was measured (no reset): the circuit becomes dynamic.", "Intended for mid-circuit measurement; otherwise move measurements to the end.")
    _e(c, "QM-W003", "lint", "A qubit is measured without any prior operation (always 0).", "Check the qubit index of the measurement.")
    _e(c, "QM-W004", "lint", "The circuit has no measurements.", "Sampling tools will measure all qubits; add measurements to control the readout.")
    _e(c, "QM-W005", "lint", "The circuit has unbound symbolic parameters.", "Pass 'params' when running it.")
    _e(c, "QM-W006", "lint", "Dense state-vector simulation needs a lot of memory.", "16 bytes * 2^n: use a stabilizer method for Clifford circuits or fewer qubits.")
    _e(c, "QM-W007", "lint", "A classical bit is overwritten before being read.", "Use distinct bits or read (condition on) the bit first.")
    _e(c, "QM-W008", "lint", "A condition reads a classical bit that was never written (always 0).", "Measure into the bit before conditioning on it.")
    _e(c, "QM-W009", "lint", "Classical bits are never written.", "Shrink the bit register or add measurements.")
    _e(c, "QM-W010", "lint", "Adjacent gates cancel each other.", "Remove both or run the optimizer (qumo.compiler).")
    _e(c, "QM-W011", "lint", "Rotation by angle 0 (no-op).", "Remove the gate.")
    _e(c, "QM-W012", "lint", "Very deep circuit.", "Consider optimization passes before simulation.")
    _e(c, "QM-W014", "lint", "Noise probability outside [0, 1].", "Probabilities must lie in [0, 1].")
    _e(c, "QM-W020", "execution", "Device 'gpu' was requested but the run fell back to the CPU; the warning gives the reason (GPU support not compiled, no usable device, or a dynamic/noisy non-Clifford circuit).", "Check qumo_gpu_info; use a build made with -D QUMO_GPU (make cli-gpu / py-gpu) on a supported GPU, or request device 'auto' / 'cpu'.")
    _e(c, "QM-W021", "execution", "A GPU precision ('fp32' / 'fp64') was requested but the simulator that ran has no such choice: CPU state vectors run in fp64, the stabilizer and Pauli-frame samplers are exact.", "Use device 'gpu' for a GPU state vector in the requested precision, or precision 'auto'.")
    _e(c, "QM-W050", "qasm", "OpenQASM gate definition shadows a native gate with a different signature.", "Rename the gate.")
    _e(c, "QM-W051", "qasm", "OpenQASM delay is ignored.", "Model idle noise with '#pragma qumo depolarize1(p) q[i];'.")
    _e(c, "QM-W052", "qasm", "OpenQASM annotation is ignored.", "Annotations carry no meaning in QUMO; the annotated statement still runs.")
    _e(c, "QM-W053", "qasm", "OpenQASM box duration is ignored.", "QUMO circuits have no timing model; the box still keeps its gates together.")
    _e(c, "QM-W054", "qasm", "The body of a while loop cannot change its condition and has no break: the loop never runs, or runs until QM-E480.", "Assign a variable the condition reads, measure into a bit it reads, or add a break.")
    _e(c, "QM-W055", "qasm", "An integer division loses a remainder in a constant used as an angle or a float (float t = 3 / 4 * pi is 0), or a literal-only gate argument keeps real division where OpenQASM 3 and Qiskit truncate (rz(3/4*pi) is 3 pi / 4 here, 0 there).", "Write it in floats, such as 3.0 / 4, so that every tool reads the same value.")
    _e(c, "QM-W056", "qasm", "An OpenQASM gate definition has the name and signature of a native gate but not its unitary (or cannot be compared with it), so the definition is used instead of the native gate.", "Rename the gate, or fix the body if you meant the built-in gate. The comparison covers unitary bodies of up to 4 qubits.")
    return c^


# ---------------------------------------------------------------------------
# Lint
# ---------------------------------------------------------------------------
def _qubit_list(qs: List[Int], limit: Int = 16) -> String:
    var s = String("[")
    for i in range(min(len(qs), limit)):
        if i > 0:
            s += ", "
        s += String(qs[i])
    if len(qs) > limit:
        s += ", ... (" + String(len(qs)) + " total)"
    return s + "]"


def _cancels(a: Instruction, b: Instruction) -> Bool:
    """b undoes a (same operands, no conditions)."""
    if a.cond >= 0 or b.cond >= 0:
        return False
    if not op_is_unitary(a.kind) or not op_is_unitary(b.kind) or a.kind == Op.I:
        return False
    var n = op_arity(a.kind)
    if op_arity(b.kind) != n:
        return False
    var same = True
    for j in range(n):
        if a.qubit(j) != b.qubit(j):
            same = False
    if not same and not (n == 2 and op_is_symmetric(a.kind) and a.q0 == b.q1 and a.q1 == b.q0):
        return False
    var np = op_num_params(a.kind)
    if np == 0:
        return op_inverse_kind(a.kind) == b.kind
    if a.kind != b.kind or np != 1:
        return False
    var p = a.p0
    var q = b.p0
    if p.is_symbolic() or q.is_symbolic():
        return p.index == q.index and p.coeff == -q.coeff and p.offset == -q.offset
    return p.offset == -q.offset


def lint_program(p: Program) -> List[Diagnostic]:
    """Static checks for a program with runtime regions. The checks of `lint` read
    the ops as one pass from start to end, which a loop or a branch is not, so they
    do not apply here."""
    var out = List[Diagnostic]()
    var stuck = stuck_loops(p)
    for i in range(min(len(stuck), LINT_LISTED)):
        var at = stuck[i]
        var d = Diagnostic.make("QM-W054", "warning", "the body of the while loop on line " + String(p.tape[at].line) + " cannot change its condition, and no break leaves it: it never runs, or runs until QM-E480", "assign a variable the condition reads, measure into a bit it reads, or add a break")
        d.line = p.tape[at].line
        d.col = 1
        out.append(d^)
    if len(stuck) > LINT_LISTED:
        out.append(Diagnostic.make("QM-W054", "warning", String(len(stuck) - LINT_LISTED) + " more while loops like the above", "the first " + String(LINT_LISTED) + " are listed"))
    return out^


# Findings of one code listed per circuit; the rest are counted in one more finding,
# so that the report of a circuit with millions of operations stays small.
comptime LINT_LISTED = 100


def _per_op_code(slot: Int) -> String:
    var codes: List[String] = ["QM-W008", "QM-W007", "QM-W014", "QM-W002", "QM-W010", "QM-W011"]
    return codes[slot]


def _listed(mut seen: List[Int], slot: Int) -> Bool:
    """Count a finding of `_per_op_code(slot)`; True while it is still listed."""
    seen[slot] += 1
    return seen[slot] <= LINT_LISTED


def lint(circuit: Circuit) -> List[Diagnostic]:
    """Static checks for legal-but-suspicious circuits (codes QM-W0xx)."""
    var out = List[Diagnostic]()
    var seen = List[Int](length=6, fill=0)  # per-operation findings, by _per_op_code
    var n = circuit.num_qubits
    var used = List[Bool](length=n, fill=False)
    var touched = List[Bool](length=n, fill=False)  # any op before measurement
    var measured = List[Bool](length=n, fill=False)
    var after_meas_reported = List[Bool](length=n, fill=False)
    var last_op = List[Int](length=n, fill=-1)
    var nc = circuit.num_clbits
    var written = List[Bool](length=nc, fill=False)
    var read_since_write = List[Bool](length=nc, fill=True)
    var cbit_writer = List[Int](length=nc, fill=-1)
    var never_touched_measured = List[Int]()
    var n_meas = 0
    for i in range(len(circuit.ops)):
        var g = circuit.ops[i]
        var k = g.kind
        if g.cond >= 0 and g.cond < nc:
            if not written[g.cond] and _listed(seen, 0):
                out.append(Diagnostic.make("QM-W008", "warning", "instruction #" + String(i) + " '" + op_name(k) + "' is conditioned on bit c[" + String(g.cond) + "] which has not been written yet (it is always 0)", "measure into c[" + String(g.cond) + "] before the condition", i))
            read_since_write[g.cond] = True
        if op_is_annotation(k):
            if k == Op.BARRIER:
                for q in range(n):
                    last_op[q] = -1
            continue
        var a = op_arity(k)
        for j in range(a):
            var q = g.qubit(j)
            if q >= 0 and q < n:
                used[q] = True
        if k == Op.MEASURE:
            n_meas += 1
            var q = g.q0
            if q >= 0 and q < n:
                if not touched[q]:
                    never_touched_measured.append(q)
                measured[q] = True
                last_op[q] = -1
            var cb = g.clbit
            if cb >= 0 and cb < nc:
                if written[cb] and not read_since_write[cb] and _listed(seen, 1):
                    out.append(Diagnostic.make("QM-W007", "warning", "measurement #" + String(i) + " overwrites bit c[" + String(cb) + "] written by instruction #" + String(cbit_writer[cb]) + " before it was read", "measure into a different bit or condition on c[" + String(cb) + "] first", i))
                written[cb] = True
                read_since_write[cb] = False
                cbit_writer[cb] = i
            continue
        if k == Op.RESET:
            if g.q0 >= 0 and g.q0 < n:
                measured[g.q0] = False
                touched[g.q0] = True
                last_op[g.q0] = -1
            continue
        if op_is_noise(k):
            var np = op_num_params(k)
            for j in range(np):
                var p = g.param(j)
                if not p.is_symbolic() and (p.offset < 0.0 or p.offset > 1.0) and _listed(seen, 2):
                    out.append(Diagnostic.make("QM-W014", "error", "noise channel '" + op_name(k) + "' at #" + String(i) + " has probability " + String(p.offset) + " outside [0, 1]", "probabilities must lie in [0, 1]", i))
            continue
        # unitary gate
        for j in range(a):
            var q = g.qubit(j)
            if q < 0 or q >= n:
                continue
            touched[q] = True
            if measured[q] and not after_meas_reported[q]:
                after_meas_reported[q] = True
                if _listed(seen, 3):
                    out.append(Diagnostic.make("QM-W002", "info", "gate '" + op_name(k) + "' (#" + String(i) + ") acts on qubit " + String(q) + " after it was measured; the circuit is dynamic and runs as per-shot trajectories", "intended for mid-circuit measurement; otherwise move measurements to the end", i))
        # adjacent cancellation
        if a >= 1 and g.q0 >= 0 and g.q0 < n:
            var j0 = last_op[g.q0]
            var all_same = j0 >= 0
            for j in range(1, a):
                var q = g.qubit(j)
                if q < 0 or q >= n or last_op[q] != j0:
                    all_same = False
            if all_same and _cancels(circuit.ops[j0], g) and _listed(seen, 4):
                out.append(Diagnostic.make("QM-W010", "info", "gates #" + String(j0) + " '" + op_name(circuit.ops[j0].kind) + "' and #" + String(i) + " '" + op_name(k) + "' cancel each other", "remove both or run the optimizer", i))
        if op_num_params(k) == 1 and (k == Op.RX or k == Op.RY or k == Op.RZ or k == Op.P or k == Op.CP or k == Op.CRX or k == Op.CRY or k == Op.CRZ or k == Op.RXX or k == Op.RYY or k == Op.RZZ):
            if not g.p0.is_symbolic() and g.p0.offset == 0.0 and _listed(seen, 5):
                out.append(Diagnostic.make("QM-W011", "info", "'" + op_name(k) + "' at #" + String(i) + " rotates by 0 (no-op)", "remove the gate", i))
        for j in range(a):
            var q = g.qubit(j)
            if q >= 0 and q < n:
                last_op[q] = i
    for slot in range(len(seen)):
        if seen[slot] > LINT_LISTED:
            out.append(Diagnostic.make(_per_op_code(slot), "error" if slot == 2 else ("warning" if slot < 2 else "info"), String(seen[slot] - LINT_LISTED) + " more findings like the above", "the first " + String(LINT_LISTED) + " are listed"))
    var unused = List[Int]()
    for q in range(n):
        if not used[q]:
            unused.append(q)
    if len(unused) > 0:
        out.append(Diagnostic.make("QM-W001", "warning", String(len(unused)) + " qubit(s) never used: " + _qubit_list(unused), "shrink the register; every unused qubit doubles state-vector memory"))
    if len(never_touched_measured) > 0:
        out.append(Diagnostic.make("QM-W003", "info", "qubit(s) " + _qubit_list(never_touched_measured) + " are measured without any prior operation (always 0)", "check the measured qubit indices"))
    var unwritten = List[Int]()
    for b in range(nc):
        if not written[b]:
            unwritten.append(b)
    if len(unwritten) > 0 and n_meas > 0:
        out.append(Diagnostic.make("QM-W009", "info", String(len(unwritten)) + " classical bit(s) never written: " + _qubit_list(unwritten), "shrink the bit register or measure into them"))
    if n_meas == 0 and n > 0:
        out.append(Diagnostic.make("QM-W004", "info", "circuit has no measurements", "sampling tools measure all qubits automatically; add 'c = measure q;' to control readout"))
    if circuit.num_params() > 0:
        out.append(Diagnostic.make("QM-W005", "info", "circuit has " + String(circuit.num_params()) + " unbound parameter(s) " + circuit.param_names_str(), "pass 'params' (array in this order, or a name->value object) when running"))
    if n > 26:
        var gib = Float64(1 << min(n, 62)) * 16.0 / Float64(1 << 30)
        out.append(Diagnostic.make("QM-W006", "warning", "dense state-vector simulation of " + String(n) + " qubits needs " + String(gib) + " GiB", "use a stabilizer method for Clifford circuits, or fewer qubits"))
    var d = circuit.depth()
    if d > 10000:
        out.append(Diagnostic.make("QM-W012", "info", "circuit depth " + String(d) + " is very large", "run optimization passes before simulation"))
    return out^
