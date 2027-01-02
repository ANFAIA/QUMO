"""The GPU state vector refuses a NaN or infinite gate angle (QM-E482), on the host emulator.

`GpuStateVector.evolve` is the one place that `evolve_gpu`, `sample_gpu`, the GPU branch of
`expectations_on` and `gpu_value_and_gradient` go through. It ran a NaN angle on: `sample_gpu`
said "cannot sample a state with zero norm" (QM-E473), the others returned NaN. The CPU
simulators are tested in tests/test_non_finite.mojo.
"""

from std.math import nan
from std.testing import assert_true

from qumo.algorithms.gradients_device import expectations_emulated_gpu, gpu_value_and_gradient
from qumo.gpu.statevector_gpu import evolve_gpu, sample_gpu
from qumo.ir.circuit import Circuit
from qumo.ir.pauli import parse_pauli_sum


def _bad(which: Int) -> Circuit:
    """0: a NaN constant angle, 1: a NaN global phase, 2: ry(t * 1e300) bound to [1e300]."""
    var c = Circuit(2)
    c.h(0)
    var t = c.parameter("t")  # every case takes params = [1e300]
    if which == 0:
        c.rx(nan[DType.float64](), 1)
    elif which == 1:
        c.global_phase = nan[DType.float64]()
    else:
        c.ry(t * 1e300, 1)
    return c^


def test_gpu_state_vector_refuses_non_finite_angles() raises:
    var z = parse_pauli_sum("Z0")
    for which in range(3):
        var params: List[Float64] = [1e300]
        var c = _bad(which)
        var m = c.copy()
        m.measure_all()
        for entry in range(5):
            var msg: String
            try:
                if entry == 0:
                    _ = evolve_gpu[DType.float64](c, params, emulate=True)
                elif entry == 1:
                    _ = evolve_gpu[DType.float32](c, params, emulate=True)
                elif entry == 2:
                    _ = sample_gpu[DType.float64](m, 16, 1, params, emulate=True)
                elif entry == 3:
                    _ = gpu_value_and_gradient[DType.float64](c, z, params, emulate=True)
                else:
                    _ = expectations_emulated_gpu[DType.float64](c, [z.copy()], params)
                msg = "ran"
            except e:
                msg = String(e)
            var what = "case " + String(which) + ", entry point " + String(entry)
            assert_true(msg.startswith("QM-E482:") and " Hint: " in msg, what + ": expected QM-E482, got: " + msg)
    # a finite angle still runs
    var ok = Circuit(1)
    ok.ry(0.5, 0)
    _ = evolve_gpu[DType.float64](ok, emulate=True)
    print("  GPU state vector (emulated) refuses NaN and infinite angles (QM-E482)")


def main() raises:
    test_gpu_state_vector_refuses_non_finite_angles()
    print("test_gpu_non_finite OK")
