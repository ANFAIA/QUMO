"""A 5-qubit quantum reservoir with a linear readout, on the NARMA benchmark.

Reproduces: QiliSDK - Simulating a quantum reservoir with QiliSDK
Source: https://qilimanjaro.tech/simulating-a-quantum-reservoir-with-qilisdk/
Framework: QiliSDK (Qilimanjaro) - https://github.com/qilimanjaro-tech/qilisdk

Reservoir computing: the data goes into a quantum system whose dynamics are
fixed, and only a classical linear readout is trained, so no gradient is ever
taken on the quantum side.

  H = sum_{i<j} J_ij X_i X_j + (h/2) sum_i Z_i,   h = 0.2
  J_ij ~ U(-1/2, 1/2), drawn once (NumPy seed 0) and then fixed

Each step, in the order of QiliSDK's QuantumReservoir: RY(pi u_t) on qubit 0,
evolution exp(-10 i H), readout, reset of qubit 0. The reset is what makes the
reservoir forget its initial state. The 45 features are <X_i>, <Y_i>, <Z_i> and
<P_i P_j> (same Pauli, 10 pairs); ridge regression (alpha = 1e-4) maps them to
NARMA-n: discard the washout, train on 800 steps, test on the rest.
NMSE = MSE / var(y_test), so predicting the mean gives 1.

QUMO version. The state is a `DensityMatrix`, expectations are
`DensityMatrix.expectation`, and exp(-10 i H) is computed exactly from
`jacobi_eigh` (H is real symmetric). The article does not say how QiliSim
integrates the evolution. The input streams are the article's NumPy draws,
committed in data/ (see reference/quantum_reservoir_data.py); the NARMA
recurrence is evaluated here, with the coefficients of
qilisdk.ml.datasets.NARMA. The article's nearest-neighbour chain comparison is
not reproduced.

Checks, against the article's printed numbers:
- the washout (trace distance of four initial states below 1e-3);
- NARMA-10 NMSE for seed 0, and its mean over seeds 0-4;
- the mean NMSE of NARMA-2 ... NARMA-8;
- Z-only features are clearly worse;
and against QUMO's own circuit simulator: a Trotterised `Circuit` with RESET run
by `density_evolve` gives the same features as the exact evolution.

Run: .venv/bin/mojo run -I . examples/qml/quantum_reservoir.mojo
example-meta: {"framework": "qilisdk", "tier": "fast", "timeout": 90, "requires": [], "args": []}
"""

from std.bit import pop_count
from std.math import cos, sin, sqrt, pi
from qumo.ir.circuit import Circuit
from qumo.ir.pauli import PauliSum
from qumo.sim.density import DensityMatrix, density_evolve
from qumo.algorithms.linalg import jacobi_eigh
from qumo.algorithms.library import trotter
from qumo.algorithms.datasets import load_csv
from qumo.testing.checks import CheckLog

comptime N = 5
comptime DIM = 1 << N
comptime FIELD = 0.2
comptime TIME = 10.0
comptime ALPHA = 1e-4
comptime TRAIN = 800
comptime SEEDS = 5


def couplings() -> List[Float64]:
    """J_ij in the order (0,1), (0,2), ..., (3,4)."""
    return [0.1369616873214543, -0.2302132862361297, -0.4590264760638053, -0.4834723644714709,
            0.3132702392002724, 0.4127555772777217, 0.10663577576717986,
            0.2294965609839984, 0.04362499146542287, 0.4350724237877682]


def hamiltonian() -> PauliSum:
    var j = couplings()
    var h = PauliSum()
    var k = 0
    for a in range(N):
        for b in range(a + 1, N):
            h.add(j[k], (UInt64(1) << UInt64(a)) | (UInt64(1) << UInt64(b)), 0)
            k += 1
    for q in range(N):
        h.add(0.5 * FIELD, 0, UInt64(1) << UInt64(q))
    return h^


def observables() -> List[PauliSum]:
    """X_i, Y_i, Z_i for every qubit, then P_i P_j for P in X, Y, Z."""
    var masks = List[UInt64]()
    for q in range(N):
        masks.append(UInt64(1) << UInt64(q))
    for a in range(N):
        for b in range(a + 1, N):
            masks.append((UInt64(1) << UInt64(a)) | (UInt64(1) << UInt64(b)))
    var out = List[PauliSum]()
    var groups: List[Tuple[Int, Int]] = [(0, N), (N, len(masks))]
    for g in groups:
        for letter in range(3):  # X, Y, Z
            for m in range(g[0], g[1]):
                var s = PauliSum()
                s.add(1.0, masks[m] if letter < 2 else 0, masks[m] if letter > 0 else 0)
                out.append(s^)
    return out^


struct Mat(Copyable):
    """A DIM x DIM complex matrix, row-major."""

    var re: List[Float64]
    var im: List[Float64]

    def __init__(out self):
        self.re = List[Float64](length=DIM * DIM, fill=0.0)
        self.im = List[Float64](length=DIM * DIM, fill=0.0)


def evolution_unitary(h: PauliSum) -> Mat:
    """The unitary exp(-i H TIME) for a real symmetric H (no Y terms), by diagonalisation."""
    var dense = List[Float64](length=DIM * DIM, fill=0.0)
    for t in h.terms:
        for col in range(DIM):
            var sign = -1.0 if pop_count(UInt64(col) & t.z) & 1 == 1 else 1.0
            dense[(col ^ Int(t.x)) * DIM + col] += t.coeff * sign
    var e = jacobi_eigh(dense, DIM)
    var u = Mat()
    for k in range(DIM):
        var c = cos(e.values[k] * TIME)
        var s = sin(e.values[k] * TIME)
        for i in range(DIM):
            var vik = e.vectors[i * DIM + k]
            for j in range(DIM):
                var p = vik * e.vectors[j * DIM + k]
                u.re[i * DIM + j] += p * c
                u.im[i * DIM + j] -= p * s
    return u^


def step_unitary(u: Mat, angle: Float64) -> Mat:
    """U . RY(angle) on qubit 0."""
    var c = cos(0.5 * angle)
    var s = sin(0.5 * angle)
    var w = Mat()
    for i in range(DIM):
        for j in range(0, DIM, 2):
            var a = i * DIM + j
            w.re[a] = u.re[a] * c + u.re[a + 1] * s
            w.im[a] = u.im[a] * c + u.im[a + 1] * s
            w.re[a + 1] = u.re[a + 1] * c - u.re[a] * s
            w.im[a + 1] = u.im[a + 1] * c - u.im[a] * s
    return w^


def conjugate(w: Mat, mut rho: DensityMatrix):
    """Replace rho by w rho w^dagger. DensityMatrix stores rho_ij at index i + (j << N)."""
    var t = Mat()  # t = w rho
    for i in range(DIM):
        for k in range(DIM):
            var ar = w.re[i * DIM + k]
            var ai = w.im[i * DIM + k]
            for j in range(DIM):
                var br = rho.state.re[k + (j << N)]
                var bi = rho.state.im[k + (j << N)]
                t.re[i * DIM + j] += ar * br - ai * bi
                t.im[i * DIM + j] += ar * bi + ai * br
    for i in range(DIM):
        for j in range(DIM):
            var sr = 0.0
            var si = 0.0
            for k in range(DIM):
                var cr = w.re[j * DIM + k]
                var ci = w.im[j * DIM + k]
                sr += t.re[i * DIM + k] * cr + t.im[i * DIM + k] * ci
                si += t.im[i * DIM + k] * cr - t.re[i * DIM + k] * ci
            rho.state.re[i + (j << N)] = sr
            rho.state.im[i + (j << N)] = si


def reset_qubit0(mut rho: DensityMatrix):
    """Trace out qubit 0 and put it back in |0>."""
    for i in range(0, DIM, 2):
        for j in range(0, DIM, 2):
            var keep = i + (j << N)
            var drop = (i + 1) + ((j + 1) << N)
            rho.state.re[keep] += rho.state.re[drop]
            rho.state.im[keep] += rho.state.im[drop]
    for i in range(DIM):
        for j in range(DIM):
            if (i | j) & 1 == 1:
                rho.state.re[i + (j << N)] = 0.0
                rho.state.im[i + (j << N)] = 0.0


def basis_state(index: Int) raises -> DensityMatrix:
    var rho = DensityMatrix(N)
    rho.state.re[0] = 0.0
    rho.state.re[index + (index << N)] = 1.0
    return rho^


def features(u: Mat, inputs: List[Float64], obs: List[PauliSum]) raises -> List[List[Float64]]:
    """One row of 45 expectation values per input, starting from |00000>."""
    var rho = basis_state(0)
    var rows = List[List[Float64]]()
    for value in inputs:
        conjugate(step_unitary(u, pi * value), rho)
        var row = List[Float64](capacity=len(obs))
        for o in obs:
            row.append(rho.expectation(o))
        rows.append(row^)
        reset_qubit0(rho)
    return rows^


def trace_distance(a: DensityMatrix, b: DensityMatrix) -> Float64:
    """Half the sum of |eigenvalues| of a - b, through the real form [[A, -B], [B, A]]
    of A + iB, whose spectrum is that of A + iB taken twice."""
    var m = 2 * DIM
    var real = List[Float64](length=m * m, fill=0.0)
    for i in range(DIM):
        for j in range(DIM):
            var k = i + (j << N)
            var dr = a.state.re[k] - b.state.re[k]
            var di = a.state.im[k] - b.state.im[k]
            real[i * m + j] = dr
            real[(i + DIM) * m + (j + DIM)] = dr
            real[i * m + (j + DIM)] = -di
            real[(i + DIM) * m + j] = di
    var total = 0.0
    for value in jacobi_eigh(real, m).values:
        total += abs(value)
    return 0.25 * total


def washout_steps(u: Mat, inputs: List[Float64], epsilon: Float64) raises -> Int:
    """Steps during which |11111>, |01010> or |10101> can still be told apart from
    |00000>. Every step is the same channel on both states, so the distance never
    grows and the first step below epsilon is the end."""
    var starts: List[Int] = [0, 31, 10, 21]
    var states = List[DensityMatrix]()
    for s in starts:
        states.append(basis_state(s))
    for t in range(len(inputs)):
        var w = step_unitary(u, pi * inputs[t])
        for k in range(len(states)):
            conjugate(w, states[k])
        var worst = 0.0
        for k in range(1, len(states)):
            worst = max(worst, trace_distance(states[0], states[k]))
        if worst <= epsilon:
            return t
        for k in range(len(states)):
            reset_qubit0(states[k])
    return len(inputs)


def narma(inputs: List[Float64], order: Int) -> List[Float64]:
    """The NARMA series, y(t+1) = 0.3 y(t) + 0.05 y(t) sum_{i<n} y(t-i) + 1.5 u(t-n+1) u(t) + 0.1."""
    var y = List[Float64](length=len(inputs), fill=0.0)
    for t in range(order - 1, len(inputs) - 1):
        var memory = 0.0
        for i in range(t - order + 1, t + 1):
            memory += y[i]
        y[t + 1] = 0.3 * y[t] + 0.05 * y[t] * memory + 1.5 * inputs[t - order + 1] * inputs[t] + 0.1
    return y^


def ridge_nmse(x: List[List[Float64]], y: List[Float64], washout: Int, columns: List[Int]) -> Float64:
    """Ridge with an unpenalised intercept, fitted on TRAIN rows after the washout;
    NMSE on the rows that follow."""
    var p = len(columns)
    var mean_x = List[Float64](length=p, fill=0.0)
    var mean_y = 0.0
    for t in range(washout, washout + TRAIN):
        mean_y += y[t] / Float64(TRAIN)
        for a in range(p):
            mean_x[a] += x[t][columns[a]] / Float64(TRAIN)
    var gram = List[Float64](length=p * p, fill=0.0)
    var rhs = List[Float64](length=p, fill=0.0)
    var row = List[Float64](length=p, fill=0.0)
    for t in range(washout, washout + TRAIN):
        for a in range(p):
            row[a] = x[t][columns[a]] - mean_x[a]
        for a in range(p):
            rhs[a] += row[a] * (y[t] - mean_y)
            for b in range(p):
                gram[a * p + b] += row[a] * row[b]
    for a in range(p):
        gram[a * p + a] += ALPHA
    var e = jacobi_eigh(gram, p)
    var weights = List[Float64](length=p, fill=0.0)
    for k in range(p):
        var proj = 0.0
        for a in range(p):
            proj += e.vectors[a * p + k] * rhs[a]
        for a in range(p):
            weights[a] += e.vectors[a * p + k] * proj / e.values[k]

    var first = washout + TRAIN
    var count = Float64(len(y) - first)
    var test_mean = 0.0
    for t in range(first, len(y)):
        test_mean += y[t] / count
    var error = 0.0
    var variance = 0.0
    for t in range(first, len(y)):
        var prediction = mean_y
        for a in range(p):
            prediction += weights[a] * (x[t][columns[a]] - mean_x[a])
        error += (prediction - y[t]) * (prediction - y[t])
        variance += (y[t] - test_mean) * (y[t] - test_mean)
    return error / variance


def circuit_gap(u: Mat, inputs: List[Float64], obs: List[PauliSum]) raises -> Float64:
    """Largest feature difference between the exact route and a QUMO circuit:
    RY, Trotterised exp(-10 i H), RESET, repeated, on the density simulator."""
    var exact = features(u, inputs, obs)
    var evolution = trotter(hamiltonian(), TIME, 1000, order=2, num_qubits=N)
    var circuit = Circuit(N)
    var worst = 0.0
    for t in range(len(inputs)):
        if t > 0:
            circuit.reset(0)
        circuit.ry(pi * inputs[t], 0)
        circuit.compose(evolution)
        var rho = density_evolve(circuit)
        for k in range(len(obs)):
            worst = max(worst, abs(rho.expectation(obs[k]) - exact[t][k]))
    return worst


def input_streams() raises -> List[List[Float64]]:
    var table = load_csv("examples/qml/data/quantum_reservoir_inputs.csv")
    var streams = List[List[Float64]]()
    for seed in range(SEEDS):
        var s = List[Float64]()
        for t in range(len(table[1])):
            s.append(table[0][t][seed] if seed < SEEDS - 1 else table[1][t])
        streams.append(s^)
    return streams^


def main() raises:
    var log = CheckLog("qml/quantum_reservoir")
    var u = evolution_unitary(hamiltonian())
    var obs = observables()
    var streams = input_streams()

    var gap = circuit_gap(u, [streams[0][0], streams[0][1], streams[0][2]], obs)
    _ = log.within("Trotter circuit with RESET matches the exact evolution", gap, 0.0, 1e-3)

    var washout = washout_steps(u, streams[0], 1e-3)
    print("washout:", washout, "steps (article: 205)")
    _ = log.close("washout steps", Float64(washout), 205.0, 0.0)

    var all_columns = List[Int]()
    for k in range(len(obs)):
        all_columns.append(k)
    # <Z_i> follows <X_i> and <Y_i> in the observable list.
    var z_columns: List[Int] = [10, 11, 12, 13, 14]

    var orders: List[Int] = [2, 3, 4, 5, 6, 8, 10]
    var article: List[Float64] = [0.042, 0.048, 0.106, 0.110, 0.180, 0.245, 0.330]
    var scores = List[List[Float64]]()
    for _ in range(len(orders)):
        scores.append(List[Float64]())
    var z_only = 0.0
    for seed in range(SEEDS):
        var x = features(u, streams[seed], obs)
        for i in range(len(orders)):
            scores[i].append(ridge_nmse(x, narma(streams[seed], orders[i]), washout, all_columns))
        if seed == 0:
            z_only = ridge_nmse(x, narma(streams[0], 10), washout, z_columns)

    print("NARMA order, NMSE mean +- std over 5 seeds (article)")
    for i in range(len(orders)):
        var mean = 0.0
        for v in scores[i]:
            mean += v / Float64(SEEDS)
        var var_ = 0.0
        for v in scores[i]:
            var_ += (v - mean) * (v - mean) / Float64(SEEDS)
        print(" ", orders[i], " ", mean, "+-", sqrt(var_), " (", article[i], ")")
        _ = log.close("NARMA-" + String(orders[i]) + " mean NMSE", mean, article[i], 0.001)

    var seed0 = scores[len(orders) - 1][0]
    print("NARMA-10, seed 0: all 45 features", seed0, "(article 0.3605); Z only", z_only, "(article about 0.60)")
    _ = log.close("NARMA-10 NMSE, seed 0", seed0, 0.3605, 1e-4)
    _ = log.close("NARMA-10 NMSE with Z features only", z_only, 0.60, 0.02)
    log.finish()
