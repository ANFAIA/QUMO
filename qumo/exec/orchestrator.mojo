"""Heterogeneous orchestration: schedule quantum jobs over a pool of devices.

Best-of synthesis:
  * CUDA-Q `mqpu` + `*_async`: many virtual QPUs (GPUs, CPUs, real QPUs)
    behind one API; jobs fan out across them.
  * Braket tasks / ProgramSets + `Tracker`: every job has a latency and a
    monetary cost model (queue, per-task and per-shot fees) so the planner can
    trade speed for money *before* submitting.
  * HPC scheduling: HEFT (Heterogeneous Earliest Finish Time, Topcuoglu et
    al. 2002) list scheduling over a dependency DAG — the standard algorithm
    for CPU/GPU/accelerator task graphs, here extended with capability
    constraints (max qubits, Clifford-only devices).
  * Explainability for agents: `Schedule.explain()` states why each job went
    where it went.

Execution runs dependency "waves"; independent small jobs inside a wave run in
parallel threads. Jobs mapped to remote QPUs are executed on the local
emulator and flagged (the OpenQASM 3 payload is what would be submitted).
Jobs that HEFT maps to a GPU device (`Device.gpu`) run on the GPU when the
build has `-D QUMO_GPU` and a device is usable: estimate jobs on the GPU state
vector (`qumo.gpu.statevector_gpu`), sample jobs as routed by
`qumo.gpu.dispatch.gpu_sample_route` (Clifford circuits without feed-forward
-> GPU Pauli frames, other static noiseless circuits -> GPU state vector).
Otherwise they run on the CPU and `JobResult.backend` ends with
"(gpu fallback: <reason>)" (no GPU build, no usable device, > 62 classical
bits, Clifford feed-forward, or a dynamic / noisy non-Clifford circuit). GPU
jobs of a wave run one after another (they share the device).

Device pinning: `add_sample / add_estimate(..., device="name")` pins a job to
the pool device with that name (e.g. a fragment that a fidelity-aware planner
assigned to a trapped-ion QPU); HEFT then only places the unpinned jobs and
schedules pinned ones on their device. Unknown names raise QM-E463, a pinned
device that cannot run the job (too few qubits, Clifford-only) QM-E464.
The schedule notes mark pinned placements ("-> name (pinned)").

GPU precision: `Device.gpu(..., precision="auto" | "fp32" | "fp64")`, and per
job `add_sample / add_estimate(..., precision=...)` (a job's "fp32" / "fp64"
overrides its device's). "auto" = QUMO_GPU_PRECISION when set, else the build
default (fp32 on every GPU). `JobResult.backend` names what ran
("gpu:statevector:fp32" / "...:fp64"). `plan` rejects an unknown selector
(QM-E941); a job that would run fp64 on an Apple GPU fails with QM-E472 in
`JobResult.error` (Metal has no double precision).
"""

from std.time import perf_counter_ns
from std.sys.defines import is_defined
from max.algorithm import parallelize

from qumo.core.error_text import quote_text
from qumo.ir.circuit import Circuit
from qumo.ir.pauli import PauliSum
from qumo.sim.pauli_prop import PP_MAX_QUBITS, propagate_pauli
from qumo.sim.runner import sample, expectation, SampleResult
from qumo.gpu.dispatch import sample_auto, gpu_sample_route, sample_frame_gpu
from qumo.gpu.device import gpu_available, parse_gpu_precision, resolve_gpu_precision, check_gpu_precision
from qumo.gpu.statevector_gpu import sample_gpu_runtime, expectation_gpu_runtime

comptime INF = 1e300


struct DeviceKind:
    comptime CPU_SV = 0
    comptime GPU_SV = 1
    comptime STABILIZER = 2
    comptime QPU = 3


def device_kind_name(k: Int) -> String:
    if k == DeviceKind.CPU_SV: return "cpu-statevector"
    if k == DeviceKind.GPU_SV: return "gpu-statevector"
    if k == DeviceKind.STABILIZER: return "stabilizer"
    return "qpu"


struct Device(Copyable, Writable):
    var name: String
    var kind: Int
    var max_qubits: Int
    var amp_ops_per_s: Float64  # simulators: gate x amplitude updates per second
    var overhead_s: Float64  # per job: launch, queue, network
    var shot_time_s: Float64  # QPUs: wall time per shot
    var cost_per_task: Float64
    var cost_per_shot: Float64
    var clifford_only: Bool
    var precision: String  # GPU devices: "auto" | "fp32" | "fp64" (qumo.gpu.device); ignored elsewhere

    def __init__(out self, name: String, kind: Int, max_qubits: Int, amp_ops_per_s: Float64, overhead_s: Float64,
                 shot_time_s: Float64, cost_per_task: Float64, cost_per_shot: Float64, clifford_only: Bool,
                 precision: String = "auto"):
        self.name = name
        self.kind = kind
        self.max_qubits = max_qubits
        self.amp_ops_per_s = amp_ops_per_s
        self.overhead_s = overhead_s
        self.shot_time_s = shot_time_s
        self.cost_per_task = cost_per_task
        self.cost_per_shot = cost_per_shot
        self.clifford_only = clifford_only
        self.precision = precision

    @staticmethod
    def cpu(name: String = "cpu0", max_qubits: Int = 30) -> Device:
        return Device(name, DeviceKind.CPU_SV, max_qubits, 2.5e9, 1e-5, 0.0, 0.0, 0.0, False)

    @staticmethod
    def gpu(name: String = "gpu0", max_qubits: Int = 33, precision: String = "auto") -> Device:
        """A GPU state-vector device; `precision` = "auto" (QUMO_GPU_PRECISION
        or the build default, fp32) | "fp32" | "fp64"."""
        return Device(name, DeviceKind.GPU_SV, max_qubits, 6e10, 2e-3, 0.0, 0.0, 0.0, False, precision)

    @staticmethod
    def stabilizer(name: String = "tableau0") -> Device:
        return Device(name, DeviceKind.STABILIZER, 100000, 5e9, 1e-5, 0.0, 0.0, 0.0, True)

    @staticmethod
    def qpu(name: String, max_qubits: Int, queue_s: Float64, shot_time_s: Float64,
            cost_per_task: Float64, cost_per_shot: Float64) -> Device:
        return Device(name, DeviceKind.QPU, max_qubits, 0.0, queue_s, shot_time_s, cost_per_task, cost_per_shot, False)

    def write_to(self, mut w: Some[Writer]):
        w.write(self.name, "<", device_kind_name(self.kind), ", max_qubits=", self.max_qubits)
        if self.kind == DeviceKind.GPU_SV:
            w.write(", precision=", self.precision)
        w.write(">")


struct JobKind:
    comptime SAMPLE = 0
    comptime ESTIMATE = 1


struct Job(Copyable):
    var name: String
    var kind: Int
    var circuit: Circuit
    var observable: PauliSum
    var params: List[Float64]
    var shots: Int
    var deps: List[Int]
    var seed: UInt64
    var precision: String  # "auto" = the device's precision; "fp32" / "fp64" override it on a GPU
    var device: String  # "" = HEFT chooses; else the name of the pool device this job is pinned to

    def __init__(out self, name: String, kind: Int, circuit: Circuit, observable: PauliSum,
                 params: List[Float64], shots: Int, deps: List[Int], seed: UInt64, precision: String = "auto",
                 device: String = ""):
        self.name = name
        self.kind = kind
        self.circuit = circuit.copy()
        self.observable = observable.copy()
        self.params = params.copy()
        self.shots = shots
        self.deps = deps.copy()
        self.seed = seed
        self.precision = precision
        self.device = device


struct JobResult(Copyable):
    var device: String
    var emulated: Bool
    var expectation: Float64
    var samples: SampleResult
    var seconds: Float64
    var ok: Bool
    var error: String
    var backend: String  # simulator that actually ran, incl. GPU fallback notes

    def __init__(out self):
        self.device = ""
        self.emulated = False
        self.expectation = 0.0
        self.samples = SampleResult(0, 0, "")
        self.seconds = 0.0
        self.ok = False
        self.error = ""
        self.backend = ""


def _run_job_cpu(job: Job, mut r: JobResult) raises:
    if job.kind == JobKind.SAMPLE:
        r.samples = sample_auto(job.circuit, job.shots, job.seed, job.params)
        r.backend = r.samples.method
    elif job.circuit.num_qubits > 32 and job.circuit.is_clifford() and not job.circuit.has_noise():
        # past the state vector: a Clifford circuit maps each Pauli string to one string
        r.expectation = propagate_pauli(job.circuit, job.observable, params=job.params).expectation
        r.backend = "pauli-propagation:exact"
    else:
        r.expectation = expectation(job.circuit, job.observable, job.params)
        r.backend = "statevector:exact"


def job_precision(job: Job, dev_precision: String) -> String:
    """The GPU precision selector of a job on a device: the job's own unless
    it is "auto", else the device's."""
    var j = String(job.precision.strip()).lower()
    if j.byte_length() > 0 and j != "auto":
        return job.precision
    return dev_precision


def _run_job_gpu(job: Job, mut r: JobResult, precision: String = "auto") raises:
    """A job HEFT placed on a GPU device: estimate jobs on the GPU state
    vector; sample jobs routed by `gpu_sample_route` (GPU Pauli frames or GPU
    state vector), in `precision` ("auto" | "fp32" | "fp64"; QM-E472 for
    fp64 on an Apple GPU). Otherwise the CPU runs it and the reason is
    appended to `backend` as "(gpu fallback: <reason>)"."""
    var reason: String
    comptime if is_defined["QUMO_GPU"]():
        var ok: Bool
        try:
            ok = gpu_available()
        except:
            ok = False
        if not ok:
            reason = "no usable GPU device"
        elif job.kind == JobKind.ESTIMATE:
            var p = resolve_gpu_precision(precision)
            check_gpu_precision(p)
            var ev = expectation_gpu_runtime(job.circuit, job.observable, job.params, p)
            r.expectation = ev[0]
            r.backend = ev[1]
            return
        else:
            var route = gpu_sample_route(job.circuit, job.params)
            if route[0] == "frames":
                r.samples = sample_frame_gpu(job.circuit, job.shots, job.seed)
                r.backend = r.samples.method
                return
            if route[0] == "statevector":
                var p = resolve_gpu_precision(precision)
                check_gpu_precision(p)
                r.samples = sample_gpu_runtime(job.circuit, job.shots, job.seed, job.params, p)
                r.backend = r.samples.method
                return
            reason = route[1]
    else:
        reason = "QUMO built without -D QUMO_GPU"
    _run_job_cpu(job, r)
    r.backend += " (gpu fallback: " + reason + ")"


struct Schedule(Copyable, Writable):
    var device_of: List[Int]
    var start: List[Float64]
    var finish: List[Float64]
    var cost: List[Float64]
    var order: List[Int]
    var makespan: Float64
    var total_cost: Float64
    var notes: List[String]

    def __init__(out self, n: Int):
        self.device_of = List[Int](length=n, fill=-1)
        self.start = List[Float64](length=n, fill=0.0)
        self.finish = List[Float64](length=n, fill=0.0)
        self.cost = List[Float64](length=n, fill=0.0)
        self.order = List[Int]()
        self.makespan = 0.0
        self.total_cost = 0.0
        self.notes = List[String]()

    def write_to(self, mut w: Some[Writer]):
        w.write("Schedule(makespan=", self.makespan, " s, cost=$", self.total_cost, ")")
        for line in self.notes:
            w.write("\n  ", line)


def estimate_job_seconds(job: Job, dev: Device) -> Float64:
    """Cost model; INF when the device cannot run the job."""
    var c = job.circuit.copy()
    var n = c.num_qubits
    if n > dev.max_qubits:
        return INF
    if dev.clifford_only and not c.is_clifford():
        return INF
    if dev.kind == DeviceKind.STABILIZER and job.kind == JobKind.ESTIMATE and n > PP_MAX_QUBITS:
        return INF  # Pauli strings hold 64 qubits
    var gates = Float64(max(c.num_unitary_gates(), 1))
    if dev.kind == DeviceKind.QPU:
        var shots = Float64(max(job.shots, 1000 if job.kind == JobKind.ESTIMATE else 1))
        return dev.overhead_s + shots * dev.shot_time_s
    if dev.kind == DeviceKind.STABILIZER:
        var work = gates * Float64(n) * Float64(n) / 64.0 + Float64(max(job.shots, 1)) * gates * Float64(n) / 64.0
        return dev.overhead_s + work / dev.amp_ops_per_s
    var amps = Float64(1 << min(n, 62))
    return dev.overhead_s + gates * amps / dev.amp_ops_per_s + Float64(job.shots) * 1e-8


def estimate_job_cost(job: Job, dev: Device) -> Float64:
    if dev.kind != DeviceKind.QPU:
        return 0.0
    var shots = Float64(max(job.shots, 1000 if job.kind == JobKind.ESTIMATE else 1))
    return dev.cost_per_task + shots * dev.cost_per_shot


struct Workflow(Movable):
    var jobs: List[Job]

    def __init__(out self):
        self.jobs = List[Job]()

    def add_sample(mut self, name: String, circuit: Circuit, shots: Int,
                   params: List[Float64] = List[Float64](), deps: List[Int] = List[Int](),
                   seed: UInt64 = 1234, precision: String = "auto", device: String = "") -> Int:
        """`precision` ("auto" | "fp32" | "fp64"): GPU precision of this job
        when it runs on a GPU state vector ("auto" = the device's).
        `device`: pin the job to the pool device of that name ("" = HEFT)."""
        self.jobs.append(Job(name, JobKind.SAMPLE, circuit, PauliSum(), params, shots, deps, seed, precision,
                             device))
        return len(self.jobs) - 1

    def add_estimate(mut self, name: String, circuit: Circuit, observable: PauliSum,
                     params: List[Float64] = List[Float64](), deps: List[Int] = List[Int](),
                     seed: UInt64 = 1234, precision: String = "auto", device: String = "") -> Int:
        self.jobs.append(Job(name, JobKind.ESTIMATE, circuit, observable, params, 0, deps, seed, precision,
                             device))
        return len(self.jobs) - 1

    def plan(self, devices: List[Device], cost_weight: Float64 = 0.0) raises -> Schedule:
        """HEFT list scheduling. `cost_weight` (s per $) trades time for money."""
        var n = len(self.jobs)
        var nd = len(devices)
        if nd == 0:
            raise Error("QM-E460: no devices in the pool. Hint: add Device.cpu() at least.")
        for d in range(nd):  # unknown GPU precision selectors fail before anything runs (QM-E941)
            if devices[d].kind == DeviceKind.GPU_SV:
                _ = parse_gpu_precision(devices[d].precision)
        for i in range(n):
            _ = parse_gpu_precision(self.jobs[i].precision)
        var w = List[List[Float64]]()
        var avg = List[Float64](length=n, fill=0.0)
        var pin = List[Int](length=n, fill=-1)
        for i in range(n):
            ref pname = self.jobs[i].device
            if pname.byte_length() > 0:
                for d in range(nd):
                    if devices[d].name == pname:
                        pin[i] = d
                        break
                if pin[i] < 0:
                    raise Error("QM-E463: job '" + self.jobs[i].name + "' is pinned to device '" + pname + "', which is not in the pool. Hint: use the name of a Device in the list passed to plan()/run(), or device=\"\" to let HEFT choose.")
                if estimate_job_seconds(self.jobs[i], devices[pin[i]]) >= INF:
                    raise Error("QM-E464: job '" + self.jobs[i].name + "' (" + String(self.jobs[i].circuit.num_qubits) + " qubits) is pinned to '" + pname + "', which cannot run it (max_qubits " + String(devices[pin[i]].max_qubits) + (", Clifford only" if devices[pin[i]].clifford_only else "") + "). Hint: pin it to a larger device or unpin it.")
        for i in range(n):
            var row = List[Float64]()
            var s = 0.0
            var cnt = 0
            for d in range(nd):
                var t = estimate_job_seconds(self.jobs[i], devices[d])
                if pin[i] >= 0 and d != pin[i]:
                    t = INF
                row.append(t)
                if t < INF:
                    s += t
                    cnt += 1
            if cnt == 0:
                raise Error("QM-E461: job '" + self.jobs[i].name + "' (" + String(self.jobs[i].circuit.num_qubits) + " qubits) fits no device in the pool. Hint: add a device with more qubits or a stabilizer device for Clifford circuits.")
            avg[i] = s / Float64(cnt)
            w.append(row^)
            for dep in self.jobs[i].deps:
                if dep < 0 or dep >= i:
                    raise Error("QM-E462: job " + quote_text(self.jobs[i].name) + " depends on job " + String(dep) + " which is not an earlier job. Hint: list a job after the jobs it depends on; deps are indices of earlier jobs.")
        # upward rank (succ lists)
        var succ = List[List[Int]]()
        for _ in range(n):
            succ.append(List[Int]())
        for i in range(n):
            for dep in self.jobs[i].deps:
                succ[dep].append(i)
        var rank = List[Float64](length=n, fill=0.0)
        var i = n - 1
        while i >= 0:
            var m = 0.0
            for s in succ[i]:
                m = max(m, rank[s])
            rank[i] = avg[i] + m
            i -= 1
        var order = List[Int]()
        for k in range(n):
            order.append(k)
        # sort by rank desc; ties by index (stable, deterministic) - insertion sort (n small)
        for a in range(1, n):
            var key = order[a]
            var b = a - 1
            while b >= 0 and (rank[order[b]] < rank[key] or (rank[order[b]] == rank[key] and order[b] > key)):
                order[b + 1] = order[b]
                b -= 1
            order[b + 1] = key
        var sch = Schedule(n)
        var avail = List[Float64](length=nd, fill=0.0)
        for j in order:
            var ready = 0.0
            for dep in self.jobs[j].deps:
                ready = max(ready, sch.finish[dep])
            var best = -1
            var best_score = INF
            var best_finish = INF
            for d in range(nd):
                if w[j][d] >= INF:
                    continue
                var st = max(ready, avail[d])
                var fin = st + w[j][d]
                var score = fin + cost_weight * estimate_job_cost(self.jobs[j], devices[d])
                if score < best_score:
                    best_score = score
                    best = d
                    best_finish = fin
            sch.device_of[j] = best
            sch.start[j] = best_finish - w[j][best]
            sch.finish[j] = best_finish
            sch.cost[j] = estimate_job_cost(self.jobs[j], devices[best])
            avail[best] = best_finish
            sch.order.append(j)
            sch.total_cost += sch.cost[j]
            sch.makespan = max(sch.makespan, best_finish)
            var why = String("job ") + String(j) + " '" + self.jobs[j].name + "' (" + String(self.jobs[j].circuit.num_qubits) + "q) -> " + devices[best].name
            if pin[j] >= 0:
                why += " (pinned)"
            why += " [start " + String(sch.start[j]) + " s, est " + String(w[j][best]) + " s"
            if sch.cost[j] > 0:
                why += ", $" + String(sch.cost[j])
            why += "; rank " + String(rank[j]) + "]"
            sch.notes.append(why)
        return sch^

    def run(self, devices: List[Device], cost_weight: Float64 = 0.0) raises -> List[JobResult]:
        """Plan, then execute dependency waves (parallel inside a wave)."""
        var sch = self.plan(devices, cost_weight)
        var n = len(self.jobs)
        var results = List[JobResult]()
        for _ in range(n):
            results.append(JobResult())
        var done = List[Bool](length=n, fill=False)
        var remaining = n
        var rp = results.unsafe_ptr()
        var jp = self.jobs.unsafe_ptr()
        var dev_names = List[String]()
        var dev_is_qpu = List[Bool]()
        var dev_is_gpu = List[Bool]()
        var job_prec = List[String]()  # GPU precision selector per job (job's, else its device's)
        for j in range(n):
            dev_names.append(devices[sch.device_of[j]].name)
            dev_is_qpu.append(devices[sch.device_of[j]].kind == DeviceKind.QPU)
            dev_is_gpu.append(devices[sch.device_of[j]].kind == DeviceKind.GPU_SV)
            job_prec.append(job_precision(self.jobs[j], devices[sch.device_of[j]].precision))
        var np_ = dev_names.unsafe_ptr()
        var qp = dev_is_qpu.unsafe_ptr()
        var gp = dev_is_gpu.unsafe_ptr()
        var pp = job_prec.unsafe_ptr()
        while remaining > 0:
            var wave = List[Int]()
            var small = True
            for j in range(n):
                if done[j]:
                    continue
                var ready = True
                for dep in self.jobs[j].deps:
                    if not done[dep]:
                        ready = False
                if ready:
                    wave.append(j)
                    if self.jobs[j].circuit.num_qubits > 14 or dev_is_gpu[j]:
                        small = False  # GPU jobs share one device: run them in order
            var wp = wave.unsafe_ptr()

            def exec_one(k: Int) {imm wp, imm rp, imm jp, imm np_, imm qp, imm gp, imm pp}:
                var j = wp[unsafe_offset=k]
                ref job = jp[unsafe_offset=j]
                var r = JobResult()
                r.device = np_[unsafe_offset=j]
                r.emulated = qp[unsafe_offset=j]
                var t0 = perf_counter_ns()
                try:
                    if gp[unsafe_offset=j]:
                        _run_job_gpu(job, r, pp[unsafe_offset=j])
                    else:
                        _run_job_cpu(job, r)
                    r.ok = True
                except e:
                    r.error = String(e)
                r.seconds = Float64(perf_counter_ns() - t0) / 1e9
                rp[unsafe_offset=j] = r^

            if small and len(wave) > 1:
                parallelize(exec_one, len(wave))
            else:
                for k in range(len(wave)):
                    exec_one(k)
            for j in wave:
                done[j] = True
                remaining -= 1
        # keep buffers referenced by raw pointers alive past the parallel calls
        # (Mojo destroys values ASAP after their last syntactic use)
        _ = len(dev_names)
        _ = len(dev_is_qpu)
        _ = len(dev_is_gpu)
        _ = len(job_prec)
        return results^
