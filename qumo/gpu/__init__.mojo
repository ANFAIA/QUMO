"""qumo.gpu: vendor-neutral GPU back ends (NVIDIA, AMD, Apple) on MAX.

  * `statevector_gpu.GpuStateVector[dtype]`: the state-vector simulator on a
    GPU (fp32 by default on every GPU, as in CUDA-Q; fp64 on request on
    NVIDIA/AMD: `-D QUMO_GPU_FP64` or the run-time selector), executing the CPU
    runner's fused plan as register-blocked tile runs (`tiles`: the host
    scheduler; `kernels.gk_tile`: one launch per run of many gates).
  * `frame_gpu.GpuFrameSampler`: QEC Pauli-frame sampling, one thread per
    64-shot word, integer-only kernel (bit-identical on every vendor).
  * `device`: availability, device info, precision policy, dispatch
    threshold; `emulate`: host emulation of the kernel bodies for tests.
  * `dispatch`: `sample_auto` / `sample_on`, the simulator selection over CPU
    and GPU (the CPU-only methods are `qumo.sim.dispatch`).

Every kernel launch is compiled only with `-D QUMO_GPU`; default builds keep
working on machines without a GPU toolchain and run the same kernel bodies
through the host emulator (see docs/guides/gpu.md).
"""
