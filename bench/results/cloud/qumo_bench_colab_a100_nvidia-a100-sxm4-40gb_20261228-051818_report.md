# QUMO benchmark comparison (1 run)

Inputs: `qumo_bench_colab_a100_nvidia-a100-sxm4-40gb_20261228-051818.json`

## Machines

|  | NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB |
| GPU memory | 40.0 GiB |
| GPU arch / driver | sm_80 / 580.82.07 |
| CPU | Intel(R) Xeon(R) CPU @ 2.20GHz x12 |
| host RAM | 83.5 GiB |
| OS | Ubuntu 24.04.5 LTS |
| Mojo / MAX | 1.3.0 / 26.8.0 |
| QUMO commit | 5c794525f8 |
| QUMO GPU engine | sha256:970e8cb1280f03f2 |
| harness | per-row timed regions, per-width warm-ups |
| power / clocks at start | SM 1410/1410 MHz, 31 C, P0 |
| date (UTC) | 2026-12-28T05:18:17+00:00 |
| load avg start / end | [2.44, 1.07, 0.42] / [4.0, 3.31, 2.08] |
| config | colab_a100 |


## Suites

| suite | NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 |
|---|---|
| sv_gpu | ok (19 rows) |
| baseline_aer | ok (20 rows) |
| sv_gpu_probe | ok (82 rows) |
| baseline_cudaq | ok (14 rows) |
| baseline_lightning | ok (8 rows) |
| tests | ok (test-gpu: 6/6) |


## GPU use (nvidia-smi next to each GPU run)

| run | suite | GPU run | GPU use | memory growth | peak memory | peak utilisation | samples |
|---|---|---|---|---|---|---|---|
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | sv_gpu | qumo fp32 | confirmed | 8630 MiB | 8630 MiB | 100 % | 20 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | sv_gpu | qumo fp32 REG_BITS=4 | confirmed | 8630 MiB | 8630 MiB | 100 % | 22 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | baseline_aer | aer fp32 | confirmed | 8640 MiB | 8640 MiB | 100 % | 27 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | baseline_aer | aer fp32 fusion<=2q | confirmed | 8640 MiB | 8640 MiB | 100 % | 23 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | baseline_aer | aer fp32 cuStateVec | confirmed | 8666 MiB | 8666 MiB | 100 % | 23 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | sv_gpu_probe | qumo probe fp32 | confirmed | 948 MiB | 948 MiB | 100 % | 9 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | baseline_cudaq | cudaq fp32 | confirmed | 8650 MiB | 8650 MiB | 100 % | 9 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | baseline_cudaq | cudaq fp32 no fusion | confirmed | 8650 MiB | 8650 MiB | 100 % | 91 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | baseline_lightning | lightning fp32 | confirmed | 8692 MiB | 8692 MiB | 100 % | 102 |

`confirmed`: the GPU memory grew while the run was active. `not observed`: it did not, so the run did not allocate on the GPU. `unknown`: too few samples to tell.


## How each series was timed

Timed region of each engine (what `seconds` contains):

- **Aer GPU**: AerSimulator.run(c).result() wall time from Python: circuit conversion, job thread, state allocation + init, Aer fusion, simulation, save_amplitudes([0]) (state stays on the device for GPU); one warm-up run per width; `aer_internal_seconds` = Aer's own results[0].time_taken
- **CUDA-Q GPU**: cudaq.get_state(kernel, args) from Python + one amplitude read: argument marshalling, state allocation (CUDA mem pool) + |0> init, gate queue + cuStateVecEx fusion, simulation, synchronisation; the state stays on the device (no full copy); one warm-up call per width
- **Lightning GPU**: QNode call returning <Z0> from Python: tape construction, state allocation + init, gates, reduction; one warm-up call per width
- **QUMO GPU**: reset + evolve(c) + synchronize in Mojo on a preallocated GpuStateVector: plan build, tile scheduling, table upload, all launches; the state stays on the device (no read-back); one warm-up evolve per width; EXCLUDES device allocation and DeviceContext creation (`seconds_incl_alloc` includes the allocation when bench_gpu reports it)

| run | series | fusion (each engine's own default; a variant label says what it changes) |
|---|---|---|
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 | 1-qubit runs fused into 2x2 (plan); many plan ops per state sweep (tile runs) |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 (REG_BITS=4) | 1-qubit runs fused into 2x2 (plan); many plan ops per state sweep (tile runs) |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | CUDA-Q GPU fp32 | auto: dense <= auto qubits, diagonal <= auto qubits |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | CUDA-Q GPU fp32 (no fusion) | disabled: dense <= 0 qubits, diagonal <= 0 qubits |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | Aer GPU fp32 | applied=True, max 5 qubits, threshold 14 qubits |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | Aer GPU fp32 (cuStateVec) | applied=True, max 5 qubits, threshold 14 qubits (options {'cuStateVec_enable': True}) |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | Aer GPU fp32 (fusion<=2q) | applied=True, max 2 qubits, threshold 14 qubits (options {'fusion_max_qubit': 2}) |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | Lightning GPU fp32 (lightning.gpu) | no gate-fusion option exposed by PennyLane Lightning; unknown |

† 20 qubits and fewer: fixed per-call overhead (Python API, launches, planning) dominates, so these columns compare APIs, not simulators.


## State-vector timings

Circuit family `layered`, median seconds (series with a label in parentheses are diagnostic variants; each engine's default series is the one without):

| engine / device / precision | 16 q† | 18 q† | 20 q† | 22 q | 24 q | 26 q | 28 q | 30 q |
|---|---|---|---|---|---|---|---|---|
| QUMO GPU fp32 | 0.00037 | 0.000493 | 0.00102 | 0.00274 | 0.0101 | 0.0428 | 0.18 | 0.778 |
| QUMO GPU fp32 (REG_BITS=4) | 0.000521 | 0.000554 | 0.00115 | 0.00308 | 0.0114 | 0.0477 | 0.201 | 0.863 |
| CUDA-Q GPU fp32 | 0.00433 | 0.00523 | 0.00546 | 0.00655 | 0.00898 | 0.0294 | 0.118 | 0.497 |
| CUDA-Q GPU fp32 (no fusion) | - | - | 0.00767 | 0.0278 | 0.113 | 0.467 | 1.99 | 8.49 |
| Aer GPU fp32 | 0.0143 | 0.0163 | 0.0187 | 0.0248 | 0.0449 | 0.121 | 0.449 | 1.84 |
| Aer GPU fp32 (cuStateVec) | - | - | 0.0192 | 0.0251 | 0.0457 | 0.124 | 0.458 | 1.88 |
| Aer GPU fp32 (fusion<=2q) | - | - | 0.0182 | 0.0241 | 0.0443 | 0.121 | 0.448 | 1.84 |
| Lightning GPU fp32 (lightning.gpu) | 0.0218 | 0.0249 | 0.0293 | 0.0519 | 0.14 | 0.495 | 2.01 | 8.47 |

† 20 qubits and fewer: fixed per-call overhead (Python API, launches, planning) dominates, so these columns compare APIs, not simulators.


## Speed-ups

**NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452** - fp32: no 'Aer CPU fp32' series in this run, so no fp32 speed-ups (QUMO GPU fp32, QUMO GPU fp32 (REG_BITS=4), CUDA-Q GPU fp32, CUDA-Q GPU fp32 (no fusion), Aer GPU fp32, Aer GPU fp32 (cuStateVec), Aer GPU fp32 (fusion<=2q), Lightning GPU fp32 (lightning.gpu)). Add "fp32" to `baseline_aer.precisions_cpu` in the preset for an fp32 CPU reference.


## QUMO GPU: state sweeps and effective bandwidth

| run | series | qubits | seconds | seconds incl. allocation | launches (sweeps) | gates / launch | effective GB/s |
|---|---|---|---|---|---|---|---|
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 | 16 | 0.00037 | 0.000406 | 10 | 39.5 | 26.9 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 | 18 | 0.000493 | 0.000535 | 5 | 89.0 | 38.3 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 | 20 | 0.00102 | 0.00108 | 8 | 61.88 | 124 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 | 22 | 0.00274 | 0.00277 | 9 | 60.56 | 208 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 | 24 | 0.0101 | 0.0102 | 10 | 59.5 | 251 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 | 26 | 0.0428 | 0.0428 | 12 | 53.75 | 289 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 | 28 | 0.18 | 0.181 | 14 | 49.64 | 321 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 | 30 | 0.778 | 0.778 | 16 | 46.56 | 342 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 (REG_BITS=4) | 16 | 0.000521 | 0.000477 | 10 | 39.5 | 19.1 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 (REG_BITS=4) | 18 | 0.000554 | 0.000608 | 5 | 89.0 | 34.1 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 (REG_BITS=4) | 20 | 0.00115 | 0.00115 | 8 | 61.88 | 110 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 (REG_BITS=4) | 22 | 0.00308 | 0.00311 | 9 | 60.56 | 185 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 (REG_BITS=4) | 24 | 0.0114 | 0.0114 | 10 | 59.5 | 224 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 (REG_BITS=4) | 26 | 0.0477 | 0.0477 | 12 | 53.75 | 259 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 (REG_BITS=4) | 28 | 0.201 | 0.201 | 14 | 49.64 | 288 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | QUMO GPU fp32 (REG_BITS=4) | 30 | 0.863 | 0.863 | 16 | 46.56 | 308 |

Effective GB/s = (2 x launches - 1) x 2^n x (8 B fp32 / 16 B fp64) / seconds: every tile run reads and writes the state once, the first one only writes (lazy |0>). It is a model from the launch count, not a hardware counter, and `seconds` includes planning and table uploads: compare it with the GPU's memory bandwidth (near it = memory bound; far below = work inside the tiles dominates).


## QUMO GPU engine probe

**NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452** - device: device_name=NVIDIA A100-SXM4-40GB, api=cuda, compute_capability=80, arch_name=sm_80, MULTIPROCESSOR_COUNT=108, MAX_SHARED_MEMORY_PER_MULTIPROCESSOR=167936, MAX_SHARED_MEMORY_PER_BLOCK=49152, MAX_SHARED_MEMORY_PER_BLOCK_OPTIN=166912, WARP_SIZE=32, MAX_THREADS_PER_MULTIPROCESSOR=2048, MAX_REGISTERS_PER_MULTIPROCESSOR=65536, MAX_BLOCKS_PER_MULTIPROCESSOR=32, CLOCK_RATE=1410000

| metric | fp32 | fp32 24 q | fp32 26 q | note |
|---|---|---|---|---|
| profile | {"vendor":"nvidia";"name":"NVIDIA A100-SXM4-40GB";"api":"cuda";"arch":"80";"multiprocessors":108;"smem_per_block":49152;"smem_per_block_optin":166912;"smem_per_multiprocessor":167936;"warp":32;"low_bits_fp32":5;"low_bits_fp64":5;"tile_bits_fp32":12;"tile_bits_fp64":11;"tile_threads_fp32":512;"tile_threads_fp64":256;"tile_kernel_max_threads_fp32":640;"tile_kernel_max_threads_fp64":-1;"tile_kernel_two_block_threads_fp32":512;"tile_kernel_two_block_threads_fp64":-1;"tile_kernel_regs_fp32":96;"tile_kernel_regs_fp64":-1;"tile_kernel_local_bytes_fp32":0;"tile_kernel_local_bytes_fp64":-1;"tile_launch_bound":0;"diag_width":6;"split_1q_fp32":false;"split_1q_fp64":false;"weak_fp64":false;"precision_build_default":"fp32";"fp64_supported":true;"precision_note":"fp32 by default on every GPU; like CUDA-Q's nvidia target; precision 'fp64' (or -D QUMO_GPU_FP64 at build time) selects fp64";"source":"defaults"} | - | - |  |
| sweep_ms | - | 0.21 | 0.808 | empty tile run (read + write of the state) |
| sweep_GBps | - | 1,276 | 1,329 |  |
| op_G1_us | - | 18.1 | 72.4 | slope 32->120 ops |
| op_G1R_us | - | 11.9 | 47.3 | slope 32->120 ops |
| op_XC_us | - | 18.8 | 75.3 | slope 32->120 ops |
| op_DG_us | - | 20.7 | 82.7 | slope 32->120 ops |
| op_DGF_us | - | 4.21 | 17 | slope 32->120 gates |
| op_SW_us | - | 19.1 | 76.3 | slope 32->120 ops |
| op_G2_us | - | 33.8 | 135 | slope 8->30 ops |
| transpose_us | - | 64.4 | 255 | 16 transposes over 64 dense 1q ops |
| stream_32B_GBps | - | 666 | 630 | chunk 8 amplitudes |
| stream_64B_GBps | - | 1,081 | 1,093 | chunk 16 amplitudes |
| stream_128B_GBps | - | 1,254 | 1,279 | chunk 32 amplitudes |
| stream_tile_GBps | - | 1,309 | 1,340 | chunk 4096 amplitudes |
| gk_tile_light_NUM_REGS | 55 | - | - |  |
| gk_tile_light_LOCAL_SIZE_BYTES | 0 | - | - |  |
| gk_tile_light_SHARED_SIZE_BYTES | 0 | - | - |  |
| gk_tile_light_MAX_THREADS_PER_BLOCK | 1,024 | - | - |  |
| gk_tile_light_blocks_per_sm | 2 | - | - | at 512 threads, 38144 B dynamic shared memory (typical run) |
| gk_tile_heavy_NUM_REGS | 64 | - | - |  |
| gk_tile_heavy_LOCAL_SIZE_BYTES | 0 | - | - |  |
| gk_tile_heavy_SHARED_SIZE_BYTES | 0 | - | - |  |
| gk_tile_heavy_MAX_THREADS_PER_BLOCK | 1,024 | - | - |  |
| gk_tile_heavy_blocks_per_sm | 2 | - | - | at 512 threads, 38144 B dynamic shared memory (typical run) |
| layered_evolve_ms | - | 10.2 | 42.8 |  |
| layered_runs | - | 10 | 12 |  |
| layered_transposes | - | 77 | 84 |  |
| layered_ops | - | 347 | 377 |  |
| layered_evolve_over_sweep_floor | - | 4.83 | 4.41 |  |
| qft_evolve_ms | - | 4.12 | 16.1 |  |
| qft_runs | - | 6 | 7 |  |
| qft_transposes | - | 17 | 18 |  |
| qft_ops | - | 110 | 127 |  |
| qft_evolve_over_sweep_floor | - | 3.27 | 2.84 |  |
| random_evolve_ms | - | 11.2 | 46.1 |  |
| random_runs | - | 13 | 14 |  |
| random_transposes | - | 96 | 102 |  |
| random_ops | - | 360 | 390 |  |
| random_evolve_over_sweep_floor | - | 4.08 | 4.07 |  |

`<family>_evolve_over_sweep_floor` = evolve time / (tile runs x empty-sweep time): near 1 the evolve is at the memory floor of its run count (fewer runs would help most); well above 1 the work inside the tiles dominates (cheaper ops and transposes would help most). `op_*_us` are per-op slopes inside one run, `stream_*B_GBps` the bandwidth with that many contiguous bytes per chunk.


## QEC Pauli-frame sampling (QUMO GPU vs CPU)

| run | code | d | shots | CPU s | GPU s | speed-up |
|---|---|---|---|---|---|---|
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | surface_z | 3 | 1000000 | 0.00663 | 0.00249 | 2.67 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | surface_z | 5 | 1000000 | 0.0258 | 0.0255 | 1.01 |
| NVIDIA A100-SXM4-40GB · colab_a100 · 5c79452 | surface_z | 7 | 1000000 | 0.0805 | 0.0746 | 1.08 |


## Compiler subset (hardware-neutral benchmark)

_no compiler-subset results_


## Problems and skipped parts

_all suites ok_


![time vs qubits](qumo_bench_colab_a100_nvidia-a100-sxm4-40gb_20261228-051818_time_vs_qubits.png)


![QUMO GPU across machines](qumo_bench_colab_a100_nvidia-a100-sxm4-40gb_20261228-051818_time_vs_qubits_qumo_gpu.png)
