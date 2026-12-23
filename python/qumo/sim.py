"""Simulation: sampling, state vectors, probabilities, expectation values.

Each function is one call into the native library; the work (gate fusion,
cache blocking, threads, stabilizer / Pauli-frame / GPU dispatch) stays in
Mojo. Defaults: shots=1024, seed=1234, so a script repeats its counts. The command line
(`qumo run`) draws a new seed each time unless given `--seed`.
"""

from __future__ import annotations

from numbers import Complex, Real

from ._native import native as _q
from .circuit import Circuit, _call, _native_of, param_values
from .errors import _show, _type_name, from_native, QumoError, QumoTypeError, quote_text

__all__ = [
    "Counts", "Emulation", "sample", "run", "statevector", "probabilities", "expectation", "emulate",
    "value_and_gradient", "batch_value_and_gradient",
]

_METHODS = ("auto", "statevector", "ptsbe", "branching")


class Counts(dict):
    """Measurement counts ``{bitstring: count}``: a dict with the run's metadata.

    Bit 0 of the classical register is the rightmost character of a key.

    Attributes:
        shots: number of shots requested.
        seed: the seed used.
        method: the simulator that ran, e.g. ``'statevector'``, ``'stabilizer:tableau'``.
        note: why a requested device was not used, or ``''``.
    """

    __slots__ = ("shots", "seed", "method", "note")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shots = sum(self.values())
        self.seed = None
        self.method = ""
        self.note = ""

    def probabilities(self) -> dict[str, float]:
        """``{bitstring: count / shots}``."""
        total = sum(self.values()) or 1
        return {k: v / total for k, v in self.items()}

    def most_common(self, n: int | None = None) -> list[tuple[str, int]]:
        """Outcomes by decreasing count (ties in bitstring order)."""
        ranked = sorted(self.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked if n is None else ranked[:n]

    def _repr_pretty_(self, printer, cycle):
        printer.text(str(self))

    def __str__(self) -> str:
        total = sum(self.values()) or 1
        head = f"{total} shots, {len(self)} outcome(s)" + (f", {self.method}" if self.method else "")
        lines = [head]
        for key, count in self.most_common(32):
            frac = count / total
            lines.append(f"  {key}  {count:>8}  {frac:6.4f}  {'#' * round(40 * frac)}")
        if len(self) > 32:
            lines.append(f"  ... {len(self) - 32} more outcome(s)")
        return "\n".join(lines)

    def __reduce__(self):
        return (_rebuild_counts, (dict(self), self.shots, self.seed, self.method, self.note))


def _rebuild_counts(data, shots, seed, method, note):
    out = Counts(data)
    out.shots, out.seed, out.method, out.note = shots, seed, method, note
    return out


def sample(circuit, shots: int = 1024, seed: int = 1234, *, params=None, device: str = "auto",
           precision: str = "auto", method: str = "auto") -> Counts:
    """Run `circuit` `shots` times and count the measured bitstrings.

    The simulator is chosen as `qumo run` chooses it: Clifford circuits go to
    the stabilizer tableau or Pauli frames (hundreds of qubits), the rest to
    the state vector (up to 32 qubits), on the GPU when the build has it and
    the circuit is large enough. Noise channels and mid-circuit measurement
    with feed-forward are sampled as trajectories. Counts hold at most 62
    classical bits, whatever the simulator.

    Args:
        circuit: a `qumo.Circuit` with at least one measurement.
        shots: number of repetitions (default 1024, as the CLI).
        seed: random seed (default 1234, as the CLI); same seed, same counts.
        params: values for symbolic parameters: ``{name: value}`` or a
            sequence in `circuit.parameter_names` order.
        device: ``'auto'`` | ``'cpu'`` | ``'gpu'``.
        precision: ``'auto'`` | ``'fp32'`` | ``'fp64'`` for GPU state vectors.
        method: ``'auto'`` (dispatch above) | ``'statevector'`` (always the
            CPU state vector) | ``'ptsbe'`` (static Pauli-noise circuits: one
            simulation per distinct error pattern) | ``'branching'``
            (near-Clifford circuits on up to 512 qubits).

    Returns:
        `Counts`: a dict ``{bitstring: count}`` with `.method`, `.shots`,
        `.seed`, `.note`, `.probabilities()` and `.most_common()`. Bit 0 is
        the rightmost character.

    Raises:
        QumoError: QM-E402 no measurements, QM-E404 too many qubits for the
            state vector, QM-E705 (stabilizer tableau or Pauli frames) or
            QM-E406 (state vector, PTSBE, branching) more than 62 classical
            bits, QM-E101 unbound parameters.
        TypeError: `shots` or `seed` is not an int (also a `QumoError`, QM-E911).

    Example:
        >>> import qumo
        >>> bell = qumo.Circuit(2).h(0).cx(0, 1).measure_all()
        >>> counts = qumo.sample(bell, shots=1000, seed=7)
        >>> sorted(counts), counts.shots
        (['00', '11'], 1000)
        >>> ghz = qumo.Circuit(40).h(0)
        >>> for q in range(39):
        ...     _ = ghz.cx(q, q + 1)
        >>> qumo.sample(ghz.measure_all(), shots=100).method     # 40 qubits: stabilizer
        'stabilizer:tableau'
    """
    nat = circuit._flush() if circuit.__class__ is Circuit else _native_of(circuit)
    out = Counts()
    try:
        if method == "auto":
            if params is None:
                if precision == "auto":
                    _, used, note = _q.sample_device(nat, shots, seed, device, counts=out)
                else:
                    _, used, note = _q.sample_device(nat, shots, seed, device, counts=out, precision=precision)
            else:
                _, used, note = _q.sample_device(nat, shots, seed, device, counts=out, precision=precision,
                                                 params=param_values(circuit, params))
        else:
            used, note = _sample_method(nat, circuit, shots, seed, params, method, out)
    except QumoError:
        raise
    except Exception as exc:
        raise from_native(exc) from None
    if "" in out and nat.num_measurements() == 0:
        raise QumoError("the circuit has no measurements", "QM-E402",
                        "call circuit.measure_all() (or circuit.measure(q, c)) before sampling, or use "
                        "qumo.statevector(circuit) / qumo.expectation(circuit, observable).")
    out.shots = shots
    out.seed = seed
    out.method = str(used)
    out.note = str(note)
    return out


def _sample_method(nat, circuit, shots, seed, params, method, out):
    if method not in _METHODS:
        raise QumoError(f"unknown sampling method {quote_text(str(method))}", "QM-E913",
                        "use 'auto', 'statevector', 'ptsbe' or 'branching'.")
    if params is not None:
        nat = nat.bind(param_values(circuit, params))
    if method == "statevector":
        out.update(_q.sample(nat, shots, seed))
        return "statevector", ""
    if method == "ptsbe":
        out.update(_q.sample_ptsbe(nat, shots, seed))
        return "statevector:ptsbe", ""
    out.update(_q.sample_branching(nat, shots, seed))
    return "stabilizer:branching", ""


def sample_split(circuit, shots, parts: int | None = None, seed: int = 1234, *, params=None) -> list[Counts]:
    """Sample one circuit in several batches of shots, as when a job is spread over several devices.

    A static, noiseless circuit is simulated ONCE and every batch samples that
    state, so the cost is one simulation plus the sampling, whatever the number
    of batches. Batch ``i`` is, count for count,
    ``qumo.sample(circuit, batch_i, seed + i, method="statevector")``. A circuit
    with noise or mid-circuit measurement has no state to share: its batches
    run as trajectories, one after the other. Always the CPU state vector (up
    to 32 qubits).

    Args:
        circuit: a `qumo.Circuit` with at least one measurement.
        shots: the total number of shots, split into `parts` batches as evenly
            as possible (the first batches take the remainder); or a sequence
            with the shots of each batch (then leave `parts` out).
        parts: number of batches when `shots` is a total.
        seed: seed of the first batch (default 1234); batch ``i`` uses ``seed + i``.
        params: values for symbolic parameters (dict or sequence).

    Returns:
        list of `Counts`, one per batch (a batch of zero shots is empty). Sum
        them with `collections.Counter` or a loop to get the job's counts.

    Raises:
        QumoError: QM-E913 for no batch, a negative batch, or `parts` missing,
            below 1 or given together with a sequence; otherwise as `sample`.

    Example:
        >>> import qumo
        >>> bell = qumo.Circuit(2).h(0).cx(0, 1).measure_all()
        >>> batches = qumo.sample_split(bell, 1000, parts=4, seed=7)
        >>> [b.shots for b in batches], sorted(set().union(*batches))
        ([250, 250, 250, 250], ['00', '11'])
        >>> batches[1] == qumo.sample(bell, 250, seed=8, method="statevector")
        True
        >>> [b.shots for b in qumo.sample_split(bell, [10, 0, 5])]
        [10, 0, 5]
    """
    if isinstance(shots, (str, bytes)) or not hasattr(shots, "__iter__"):
        if parts is None or isinstance(parts, bool) or not isinstance(parts, int) or parts < 1:
            raise QumoError(f"sample_split needs parts >= 1 when shots is a total, got parts={_show(parts)}", "QM-E913",
                            "pass parts=4, or the shots of each batch as a list: sample_split(c, [250, 250]).")
        if isinstance(shots, bool) or not isinstance(shots, int):
            raise QumoTypeError(f"sample_split() argument 'shots' must be an int or a sequence of ints, got "
                                f"{_type_name(shots)}", "QM-E911", "pass a whole number, e.g. shots=1000.")
        if shots < 0:
            raise QumoError(f"argument 'shots' = {shots} is out of range", "QM-E913", "ask for at least one shot.")
        sizes = [shots // parts + (1 if i < shots % parts else 0) for i in range(parts)]
    else:
        if parts is not None:
            raise QumoError("sample_split got both a list of batches and parts", "QM-E913",
                            "pass a total with parts=..., or the list alone.")
        sizes = list(shots)
    nat = circuit._flush() if circuit.__class__ is Circuit else _native_of(circuit)
    try:
        if params is None:
            raw = _q.sample_split(nat, sizes, seed)
        else:
            raw = _q.sample_split(nat, sizes, seed, params=param_values(circuit, params))
    except QumoError:
        raise
    except Exception as exc:
        raise from_native(exc) from None
    method = "statevector:trajectories" if (nat.is_dynamic() or nat.has_noise()) else "statevector"
    out = []
    for i, d in enumerate(raw):
        c = Counts(d)
        c.shots, c.seed, c.method = int(sizes[i]), seed + i, method
        out.append(c)
    return out


def run(circuit, shots: int = 1024, seed: int = 1234, **options) -> Counts:
    """Alias of `sample` (the name the command line uses: `qumo run`).

    Example:
        >>> import qumo
        >>> qumo.run(qumo.Circuit(1).x(0).measure_all(), shots=10)
        {'1': 10}
    """
    return sample(circuit, shots, seed, **options)


def statevector(circuit, params=None):
    """Final state vector as a NumPy ``complex128`` array of ``2**n`` amplitudes.

    Amplitude ``i`` has qubit ``q`` in bit ``q`` of ``i`` (qubit 0 is the least
    significant bit). Terminal measurements are skipped; a reset or a mid-circuit
    measurement raises QM-E416. The simulator's
    state is written once into the array; no Python list is built.

    Args:
        circuit: a noiseless `qumo.Circuit` on up to 32 qubits.
        params: values for symbolic parameters (dict or sequence).

    Raises:
        QumoError: QM-E404 past 32 qubits; QM-E416 for a reset or a mid-circuit
            measurement (use `sample`); QM-E414 when the circuit holds
            noise channels (a noisy circuit has no state vector: use
            `probabilities` or `expectation`, which go through the density
            matrix).

    Example:
        >>> import qumo
        >>> qumo.statevector(qumo.Circuit(2).h(0).cx(0, 1)).round(3)
        array([0.707+0.j, 0.   +0.j, 0.   +0.j, 0.707+0.j])
    """
    nat = _native_of(circuit)
    if nat.has_noise():
        raise QumoError("the circuit has noise channels, so it has no state vector", "QM-E414",
                        "use qumo.probabilities(circuit) or qumo.expectation(circuit, observable) (density "
                        "matrix), or qumo.sample(circuit) (trajectories).")
    if params is None and nat.num_parameters() == 0:
        return _call(_q.statevector, nat)
    return _call(_q.statevector, nat, params=param_values(circuit, params))


def probabilities(circuit, params=None):
    """Outcome probabilities of all qubits as a NumPy ``float64`` array of ``2**n`` values.

    Index ``i`` has qubit ``q`` in bit ``q``. A circuit with noise channels is
    simulated as a density matrix (up to 15 qubits), so the result includes
    the noise.

    Example:
        >>> import qumo
        >>> qumo.probabilities(qumo.Circuit(2).h(0).cx(0, 1)).round(3)
        array([0.5, 0. , 0. , 0.5])
    """
    nat = _native_of(circuit)
    if params is None and nat.num_parameters() == 0:
        return _call(_q.probabilities, nat)
    return _call(_q.probabilities, nat, params=param_values(circuit, params))


def _observable(observable):
    """A str passes through; (label, coeff) pairs become a list the extension reads.

    Complex coefficients, as Qiskit's ``SparsePauliOp.to_list()`` gives them, are
    accepted when their imaginary part is zero; a non-zero one is an error (a
    Pauli sum with complex coefficients is not a Hermitian observable).
    """
    if isinstance(observable, str):
        return observable
    if isinstance(observable, dict):
        return [_real_term(term) for term in observable.items()]
    try:
        terms = list(observable)
    except TypeError:
        raise QumoTypeError(
            f"an observable is a Pauli-sum str or a list of (label, coeff) pairs, got {_type_name(observable)}",
            "QM-E911", "e.g. 'Z0 Z1 + 0.5 * X0' or [('ZZ', 1.0), ('XI', 0.5)].") from None
    return [_real_term(term) for term in terms]


def _real_term(term):
    """``(label, coeff)`` with a complex coeff made real; anything else passes through unchanged."""
    try:
        label, coeff = term
    except (TypeError, ValueError):
        return term
    if isinstance(label, str) and isinstance(coeff, Complex) and not isinstance(coeff, Real):
        value = complex(coeff)
        if value.imag != 0:
            raise QumoError(
                f"the observable has the complex coefficient {value} on {quote_text(label)}: a Pauli sum must have real "
                "coefficients (its imaginary part must be zero)", "QM-E913",
                "check the operator is Hermitian (for a SparsePauliOp: simplify() and drop the imaginary parts), "
                "or pass the real part.")
        return (label, value.real)
    return term


def expectation(circuit, observable, params=None, *, noise: str = "auto", device: str = "cpu") -> float:
    """Expectation value ``<H>`` of a Pauli-sum observable in the circuit's final state.

    Args:
        circuit: a `qumo.Circuit`.
        observable: a Pauli-sum str (``"Z0 Z1 + 0.5 * X0"`` or dense labels
            ``"ZZ + 0.5*IX"``), or a list of ``(label, coeff)`` pairs such as
            ``[("ZZ", 1.0), ("IX", 0.5)]`` (what `qumo.h2_sto3g()` returns).
            A dense label reads left to right from the highest qubit.
        params: values for symbolic parameters (dict or sequence).
        noise: ``'auto'`` (default): a circuit with noise channels is
            evaluated exactly on the density matrix, ``Tr(rho H)`` (up to 15
            qubits); ``'ignore'``: skip the channels (the ideal value);
            ``'error'``: raise QM-E414 if the circuit has noise.
        device: ``'cpu'`` (default) | ``'gpu'`` | ``'auto'`` for the noiseless path.

    Returns:
        float.

    Example:
        >>> import qumo
        >>> bell = qumo.Circuit(2).h(0).cx(0, 1)
        >>> round(qumo.expectation(bell, "Z0 Z1"), 6)
        1.0
        >>> noisy = qumo.Circuit(2).h(0).cx(0, 1).depolarize2(0.05, 0, 1)
        >>> round(qumo.expectation(noisy, [("ZZ", 1.0)]), 4)     # density matrix: noise counts
        0.9467
    """
    nat = _native_of(circuit)
    obs = _observable(observable)
    if noise not in ("auto", "ignore", "error"):
        raise QumoError(f"unknown noise option {quote_text(str(noise))}", "QM-E913", "use 'auto', 'ignore' or 'error'.")
    if noise == "ignore" and nat.has_noise():
        nat = nat.without_noise()  # explicit: the native expectation refuses noisy circuits (QM-E416)
    if noise != "ignore" and nat.has_noise():
        if noise == "error":
            raise QumoError("the circuit has noise channels", "QM-E414",
                            "pass noise='auto' for the density-matrix value or noise='ignore' for the ideal one.")
        if params is not None or nat.num_parameters():
            nat = _call(nat.bind, param_values(circuit, params))
        return float(_call(_q.density_expectation, nat, obs))
    if device != "cpu":
        if params is not None or nat.num_parameters():
            nat = _call(nat.bind, param_values(circuit, params))
        return float(_call(_q.expectation_device, nat, obs, device)[0])
    if params is None and nat.num_parameters() == 0:
        return float(_call(_q.expectation, nat, obs))
    return float(_call(_q.expectation, nat, obs, params=param_values(circuit, params)))


class Emulation:
    """What `emulate` returns: counts sampled under a device model's noise.

    Attributes:
        counts: the outcomes, a `Counts` (``{bitstring: count}``) with shots and seed.
        method: the sampler that ran, e.g. ``'frame'`` or ``'stabilizer'``.
        compiled: True when the circuit was transpiled for the target first.
        estimated_fidelity: the product of (1 - error) over the gates and
            measurements of the circuit that ran, from the target's model.
        target: the target's name.
        num_qubits: qubits of the circuit that ran (after compilation).
    """

    __slots__ = ("counts", "method", "compiled", "estimated_fidelity", "target", "num_qubits")

    def __init__(self, counts, method, compiled, estimated_fidelity, target, num_qubits):
        self.counts = counts
        self.method = method
        self.compiled = compiled
        self.estimated_fidelity = estimated_fidelity
        self.target = target
        self.num_qubits = num_qubits

    def __repr__(self):
        return (f"Emulation({self.target!r}, shots={self.counts.shots}, compiled={self.compiled}, "
                f"method={self.method!r}, estimated_fidelity={self.estimated_fidelity:.4f})")


def _count_arg(name: str, value) -> int:
    if isinstance(value, bool):
        raise QumoTypeError(f"emulate(): {name} is an int, got bool", "QM-E911", f"e.g. {name}=1000.")
    try:
        return value.__index__()
    except AttributeError:
        raise QumoTypeError(f"emulate(): {name} is an int, got {_type_name(value)}", "QM-E911",
                            f"e.g. {name}=1000.") from None


def emulate(circuit, target: str, shots: int = 1024, seed: int = 1234, *, compile: bool | None = None,
            level: int = 2) -> Emulation:
    """Sample `circuit` under the noise model of a device `target`, with no device.

    This is `qumo emulate`: the circuit runs as written when it fits the target
    (its gates in the target's basis, its two-qubit gates on coupling-map edges).
    Otherwise it is compiled for the target first, and `Emulation.compiled` says
    so. The noise is the target's model: per-qubit T1/T2, gate and readout errors,
    per-edge two-qubit errors.

    Args:
        circuit: a `qumo.Circuit` with at least one measurement and no unbound parameters.
        target: a target spec as `qumo.transpile` reads it, e.g. ``'grid:2x2/sc_cz'``,
            ``'line:5/u,cx'``, ``'heavy_hex:3/rz,sx,x,ecr'``, ``'trapped_ion:5'``, ``'neutral_atom:3x3'``.
        shots: number of repetitions (default 1024, as the CLI).
        seed: random seed (default 1234, as the CLI); same seed, same counts.
        compile: ``None`` (default) compiles only when the circuit does not fit;
            ``True`` always compiles first; ``False`` never does.
        level: optimisation level of the compilation, 0..3 (default 2, as the CLI).

    Returns:
        `Emulation`.

    Raises:
        QumoError: QM-E615 when the circuit does not fit the target and
            ``compile=False``; QM-E101 when it has unbound parameters.
    """
    if not isinstance(target, str):
        raise QumoTypeError(f"emulate(): target is a spec string, got {_type_name(target)}", "QM-E911",
                            "e.g. target='grid:2x2/sc_cz'.")
    shots = _count_arg("shots", shots)
    seed = _count_arg("seed", seed)
    level = _count_arg("level", level)
    if shots < 1:
        raise QumoError(f"emulate(): shots must be at least 1, got {shots}", "QM-E913", "e.g. shots=1000.")
    if compile not in (None, True, False):
        raise QumoError(f"emulate(): compile is None, True or False, got {_show(compile)}", "QM-E913",
                        "the default None compiles only when the circuit does not fit the target.")
    nat = _native_of(circuit)
    if nat.num_parameters():
        raise QumoError("emulate() needs a circuit without unbound parameters", "QM-E101",
                        "bind them first: circuit.bind({...}).")

    def run(compiled: bool):
        return _call(_q.emulate, nat, target, shots, seed, compiled, level)

    if compile is None:
        try:
            counts, method, num_qubits, fidelity, name = run(False)
            compiled = False
        except QumoError as exc:
            if exc.code != "QM-E615":
                raise
            counts, method, num_qubits, fidelity, name = run(True)
            compiled = True
    else:
        compiled = bool(compile)
        counts, method, num_qubits, fidelity, name = run(compiled)
    out = Counts(counts)
    out.shots = shots
    out.seed = seed
    out.method = str(method)
    return Emulation(out, str(method), compiled, float(fidelity), str(name), int(num_qubits))


def value_and_gradient(circuit, observable, params, *, device: str = "cpu"):
    """Exact ``E(params)`` and its gradient by the adjoint method, in one native call.

    Returns:
        ``(value, gradient)``: a float and a NumPy array with one entry per
        parameter, in `circuit.parameter_names` order.

    Example:
        >>> import qumo
        >>> c = qumo.Circuit(1).ry("theta", 0)
        >>> e, g = qumo.value_and_gradient(c, "Z0", {"theta": 0.5})
        >>> round(e, 4), g.round(4).tolist()
        (0.8776, [-0.4794])
    """
    import numpy as np

    nat = _native_of(circuit)
    if nat.has_noise():
        raise QumoError("the adjoint gradient needs a noiseless circuit", "QM-E414", "remove the noise channels.")
    value, grad, _, _ = _call(_q.value_and_gradient, nat, _observable(observable), param_values(circuit, params),
                              device=device)
    return float(value), np.asarray(grad, dtype=np.float64)


def batch_value_and_gradient(circuit, observable, param_sets):
    """Values and adjoint gradients for many parameter sets in ONE native call.

    This is the way to sweep: the loop over sets runs in Mojo (in parallel up
    to 14 qubits) instead of one Python call per point.

    Args:
        param_sets: array-like of shape ``(num_sets, num_parameters)``, columns
            in `circuit.parameter_names` order.

    Returns:
        ``(values, gradients)``: NumPy arrays of shape ``(num_sets,)`` and
        ``(num_sets, num_parameters)``.

    Example:
        >>> import numpy as np, qumo
        >>> c = qumo.Circuit(1).ry("theta", 0)
        >>> values, grads = qumo.batch_value_and_gradient(c, "Z0", np.linspace(0, np.pi, 5)[:, None])
        >>> values.round(3).tolist()
        [1.0, 0.707, 0.0, -0.707, -1.0]
    """
    import numpy as np

    nat = _native_of(circuit)
    sets = np.asarray(param_sets, dtype=np.float64)
    if sets.ndim != 2 or sets.shape[1] != nat.num_parameters():
        raise QumoError(
            f"param_sets has shape {sets.shape}; expected (num_sets, {nat.num_parameters()})", "QM-E101",
            "one row per parameter set, columns in circuit.parameter_names order.")
    values, grads = _call(_q.batch_value_and_gradient, nat, _observable(observable), sets.tolist())
    return (np.asarray(values, dtype=np.float64),
            np.asarray(grads, dtype=np.float64).reshape(sets.shape[0], sets.shape[1]))
