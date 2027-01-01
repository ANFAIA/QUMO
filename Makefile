# QUMO build & test entry points.
MOJO ?= .venv/bin/mojo
# The pip toolchain does not find its crash handler and says "Failed to initialize
# Crashpad" on every call; turn crash reporting off so make output reads clean.
export MODULAR_CRASH_REPORTING_ENABLED ?= false
PY ?= bench/.venv/bin/python
# vendor clients (Mojo package qumo_hw): on the import path of the qumo_py extension only, never of the core
HW_NATIVE := plugins/hardware/native
# the RL tests live in rl/ (make test runs the fast ones once, via make test-rl; make test-rl-slow runs the rest)
# GPU test files need a device; `make test` leaves them out and `make test-gpu-fallback` runs them on the CPU
TESTS := $(filter-out tests/test_gpu%,$(wildcard tests/test_*.mojo))
# CI splits the Mojo tests into SHARDS jobs; shard SHARD (1-based) runs every SHARDS-th file of FILES
SHARDS ?= 1
SHARD ?= 1
# test files test-shard runs at once: each one compiles on about one core, with up to 2.5 GB of memory
JOBS ?= 1
FILES ?= $(TESTS)

.PHONY: provider-watch all help setup setup-py setup-py-locked test test-shard test-gpu-fallback cli py py-hw bench-sv bench-neutral bench-polypus bench-charts clean examples examples-all examples-gpu test-py test-python install-py docker-test wheel wheel-linux

all: cli py

# The targets a new user needs, in the order to run them; `make help` marks them with *.
ESSENTIAL := setup cli py test examples

help:  ## list the documented targets (* = the ones a new user needs)
	@echo "QUMO make targets (* = start here: make setup, then make cli; docs/guides/getting-started.md)"; echo
	@awk -v ess="$(ESSENTIAL)" 'BEGIN { n = split(ess, e, " "); for (i = 1; i <= n; i++) mark[e[i]] = 1; FS = ":.*## " } \
		/^[a-zA-Z0-9_-]+:.*## / { printf "  %s %-20s %s\n", (($$1 in mark) ? "*" : " "), $$1, $$2 }' $(MAKEFILE_LIST)

# Mojo changes dialect between releases and QUMO pins the one it is written in
# (docs/guides/mojo-guide.md); bump these together with the guide.
SKILLS_DEST ?= ~/.claude/skills
SKILLS_ARGS ?=
MOJO_VERSION ?= 1.3.0
MAX_VERSION ?= 26.8.0

setup:  ## create .venv, or update an existing one, to the pinned Mojo toolchain + MAX runtime (parallelize)
	[ -x .venv/bin/python ] || uv venv .venv --clear --python 3.12
	uv pip install --python .venv/bin/python "mojo==$(MOJO_VERSION)" "max-mojo-libs==$(MAX_VERSION)" "max-core==$(MAX_VERSION)"

setup-py:  ## bench/.venv: Python 3.12 + latest Qiskit, Aer, TKET, Cirq, Stim, PyMatching (examples, benchmarks, plugin tests); setup-py-locked pins them
	[ -x bench/.venv/bin/python ] || uv venv bench/.venv --clear --python 3.12
	uv pip install --python bench/.venv/bin/python -U qiskit qiskit-aer qiskit-ibm-runtime pytket pytket-qiskit \
		cirq-core ply stim pymatching numpy scipy matplotlib altair vl-convert-python psutil pytest nbformat "openqasm3[parser]"
	uv pip install --python bench/.venv/bin/python -U "./plugins/hardware[all]"

setup-py-locked:  ## bench/.venv from bench/requirements.lock: the exact versions of the last measured run (reproducible; setup-py takes the latest)
	[ -x bench/.venv/bin/python ] || uv venv bench/.venv --clear --python 3.12
	uv pip install --python bench/.venv/bin/python -r bench/requirements.lock
	uv pip install --python bench/.venv/bin/python "./plugins/hardware[all]"

test:  ## run every Mojo test file (tests/ and, once, the fast RL tests of rl/ through make test-rl), check-neutrality, check-layering and check-constructors
	@fail=0; $(MAKE) --no-print-directory check-neutrality || fail=1; $(MAKE) --no-print-directory check-layering || fail=1; $(MAKE) --no-print-directory check-constructors || fail=1; for t in $(TESTS); do \
		log=$$(mktemp); $(MOJO) run -I . $$t > $$log 2>&1; \
		out=$$(grep -v Crashpad $$log | tail -1); \
		case "$$out" in *OK*) echo "PASS $$t";; *) echo "FAIL $$t: $$out"; grep -v Crashpad $$log | tail -25; fail=1;; esac; \
		rm -f $$log; \
	done; $(MAKE) --no-print-directory test-rl || fail=1; exit $$fail

test-shard:  ## the Mojo test files of shard SHARD of SHARDS (round robin over FILES), JOBS at a time; the CI test jobs use this
	@i=0; for t in $(FILES); do \
		[ $$((i % $(SHARDS))) -ne $$(($(SHARD) - 1)) ] || echo $$t; i=$$((i + 1)); \
	done | xargs -n 1 -P $(JOBS) sh -c ' \
		log=$$($(MOJO) run -I . $$0 2>&1 | grep -v Crashpad); \
		out=$$(printf "%s\n" "$$log" | tail -1); \
		case "$$out" in *OK*) echo "PASS $$0";; *) echo "FAIL $$0: $$out"; printf "%s\n" "$$log" | tail -25; exit 1;; esac'

FUZZ_SECONDS ?= 60
FUZZ_ARGS ?=
fuzz:  ## random circuits against an exact numpy reference for FUZZ_SECONDS (needs make py and make setup-py); FUZZ_ARGS="--seed 7"
	bench/.venv/bin/python bench/crosscheck/fuzz.py --seconds $(FUZZ_SECONDS) $(FUZZ_ARGS)

test-gpu-fallback:  ## the GPU test files on the CPU (no device needed); CI does not run them
	@$(MAKE) --no-print-directory test-shard FILES="$(GPU_TESTS)"

cli:  ## native CLI + MCP server (build/qumo)
	@mkdir -p build
	$(MOJO) build -I . -o build/qumo cli/main.mojo

py:  ## CPython extension of the core (build/qumo_py.so): built from qumo/ alone, names no vendor
	@mkdir -p build
	$(MOJO) build -I . --emit shared-lib -o build/qumo_py.so python/qumo_py.mojo

WHEEL_NAME ?= pyqumo
PYTHON ?= python3
WHEEL_PLATFORM ?= linux/amd64

wheel:  ## wheel of the Python package for this machine (build/dist/); publishes nothing
	$(PYTHON) tools/build_wheel.py --name $(WHEEL_NAME) --mojo $(MOJO) --mojo-version $(MOJO_VERSION) --max-version $(MAX_VERSION) $(WHEEL_ARGS)

wheel-linux:  ## Linux wheel, built in a container (docker/wheel-linux.Dockerfile); WHEEL_PLATFORM=linux/amd64 or linux/arm64
	docker build --platform $(WHEEL_PLATFORM) --build-arg MOJO_VERSION=$(MOJO_VERSION) --build-arg MAX_VERSION=$(MAX_VERSION) -f docker/wheel-linux.Dockerfile --output type=local,dest=build/dist .

py-hw:  ## CPython extension of the native hardware clients (build/qumo_hw_py.so), used by plugins/hardware
	@mkdir -p build
	$(MOJO) build -I . -I $(HW_NATIVE) --emit shared-lib -o build/qumo_hw_py.so $(HW_NATIVE)/qumo_hw_py.mojo

bench-sv:  ## state-vector throughput vs Qiskit Aer
	@mkdir -p build
	$(MOJO) build -I . -o build/bench_sv bench/bench_sv.mojo && ./build/bench_sv 26
	$(PY) bench/bench_sv_aer.py 26

bench-polypus: py  ## against Polypus: CPU state-vector simulation, shots over QPUs, QAOA training (setup in bench/polypus/run_polypus.py)
	@test -x bench/polypus/.venv/bin/python || { $(PY) -m venv bench/polypus/.venv && bench/polypus/.venv/bin/pip install -q polypus-quantum numpy; }
	$(PY) bench/polypus/run_polypus.py --out bench/results/polypus/polypus.jsonl
	$(PY) bench/polypus/report.py bench/results/polypus/polypus.jsonl > docs/benchmarks/polypus.md
	$(PY) bench/polypus/run_distributed.py --out bench/results/polypus/distributed.jsonl
	$(PY) bench/polypus/report_distributed.py bench/results/polypus/distributed.jsonl > docs/benchmarks/polypus-distributed.md

bench-neutral: py  ## hardware-neutral compiler benchmark (QUMO, Qiskit, TKET, Cirq)
	$(PY) bench/neutral/run_neutral.py --circuits bench/neutral/circuits --out bench/results/neutral.jsonl
	$(PY) bench/neutral/report.py bench/results/neutral.jsonl > docs/benchmarks/neutral.md

bench-charts:  ## charts and summary of compile time and memory per SDK (bench/results/neutral_rss.jsonl)
	$(PY) bench/charts/make_charts.py --data bench/results/neutral_rss.jsonl --out bench/results/charts

bench-result-charts:  ## charts of QUMO vs Qiskit, TKET and Cirq: Benchpress time and 2Q ratios, state-vector time vs Aer
	$(PY) bench/charts/make_result_charts.py --date 2026-12-10 \
	    --qumo bench/results/benchpress/qumo_full_2026-12-10.json.gz \
	    --qiskit bench/results/benchpress/qiskit_full_2026-12-10.json.gz \
	    --tket bench/results/benchpress/tket_full_2026-12-10.json.gz \
	    --cirq bench/results/benchpress/cirq_full_2026-12-10.json.gz \
	    --sv bench/results/sv_bench_2026-12-10.csv --out bench/results/charts

# ---------------------------------------------------------------- AI agents (docs/guides/agents.md)
AGENTS_PY ?= agents/.venv/bin/python
.PHONY: setup-agents test-agents agents-doctor

setup-agents:  ## agents/.venv: deepagents, LangChain OpenAI + MCP adapters (the QUMO agent layer)
	[ -x $(AGENTS_PY) ] || uv venv agents/.venv --clear --python 3.12
	uv pip install --python $(AGENTS_PY) -e "agents[test]"

test-agents:  ## agent layer tests (offline; the MCP tests need build/qumo from `make cli`)
	cd agents && .venv/bin/python -m pytest -q tests

agents-doctor:  ## check keys, the MCP server and the back-end CLIs the agents need
	bin/qumo-agents doctor

# Mojo agents (agents/mojo): qumo-operator and execution as a native executable, no Python at run time.
AGENTS_MOJO_LIVE := $(wildcard agents/mojo/tests/test_live_*.mojo)
AGENTS_MOJO_TESTS := $(filter-out $(AGENTS_MOJO_LIVE),$(wildcard agents/mojo/tests/test_*.mojo))
.PHONY: agents-mojo agents-mojo-fixtures test-agents-mojo agents-mojo-live

agents-mojo:  ## build/qumo-agent: the native Mojo agent harness (run / serve / call / tools / doctor); needs build/qumo (make cli) at run time
	@mkdir -p build
	$(MOJO) build -I . -I agents/mojo -o build/qumo-agent agents/mojo/main.mojo

agents-mojo-fixtures:  ## test helper binaries (HTTP fixture server); the tests also rebuild them on demand
	@mkdir -p build/test-fixtures
	$(MOJO) build -I . -I agents/mojo -o build/test-fixtures/http_fixture_server agents/mojo/tests/support/http_fixture_server.mojo

test-agents-mojo: agents-mojo agents-mojo-fixtures  ## Mojo agent tests (offline: replayed model, real build/qumo MCP server)
	@[ -x build/qumo ] || $(MAKE) cli
	@fail=0; for t in $(AGENTS_MOJO_TESTS); do \
		log=$$($(MOJO) run -I . -I agents/mojo $$t 2>&1 | grep -v Crashpad); \
		out=$$(printf "%s\n" "$$log" | tail -1); \
		case "$$out" in *OK*) echo "PASS $$t";; *) echo "FAIL $$t: $$out"; printf "%s\n" "$$log" | tail -25; fail=1;; esac; \
	done; exit $$fail

agents-mojo-live: agents-mojo  ## live checks (DESIGN.md 8.3; OPENROUTER_API_KEY, ALPHAXIV_API_KEY, GITHUB_TOKEN); each SKIPs without its keys
	@[ -x build/qumo ] || $(MAKE) cli
	@fail=0; for t in $(AGENTS_MOJO_LIVE); do \
		out=$$(QUMO_LIVE=1 $(MOJO) run -I . -I agents/mojo -I agents/mojo/tests/support $$t 2>&1 | grep -v Crashpad | tail -1); \
		case "$$out" in *SKIP*) echo "SKIP $$t: $$out";; *OK*) echo "PASS $$t: $$out";; *) echo "FAIL $$t: $$out"; fail=1;; esac; \
	done; exit $$fail

# ---------------------------------------------------------------- AI transpiler (docs/reference/ai-transpiler.md)
# Models live in models/ai_transpiler/{synth,route}/ with an INDEX.json registry (sha256 per file); the Mojo
# loader re-checks an FNV-1a checksum. Training is the independent native Mojo package in rl/ (qrl, plus the
# qumo_bridge glue; rl/README.md, rl/Makefile): the training targets run no Python, no Rust and no torch
# (`make check-pure-mojo` enforces it). The targets below delegate to rl/Makefile. `make test` runs the fast RL
# tests once, through `make test-rl` (rl/tests/test_rl_*.mojo and rl/qumo_bridge/tests/test_bridge_*.mojo).
AI_BUILD ?= build/ai_train
AI_CORES ?= 4
# two lanes share the same pool threads and each runs about 0.69x slower (rl/docs/MOJO_PORT.md section 3, rule 8)
AI_LANES ?= 1
# hard wall-clock cap of the whole synthesis campaign (the shipped budgets total 22,200 s)
AI_SYNTH_BUDGET_S ?= 28800
# behaviour-cloning wall-clock budget per round (train_route stops after the epoch that crosses it)
AI_ROUTE_BC_BUDGET_S ?= 1800
AI_ROUTE_WORK ?= $(AI_BUILD)/route
AI_ROUTE_ID ?= route_mlp_h64_v1
AI_BENCH_ARGS ?= --sdks qumo,qumo-ai,qiskit,tket --levels default,max --max-qubits 14
AI_TOOLS := route_tool train_route export_route train_synth export_synth eval_synth eval_blocks train_all models_verify train_route_ppo make_fixtures

# MOJO, AI_BUILD and the work dir as rl/Makefile (which runs in rl/) must see them
RL_ARGS = --no-print-directory -C rl QUMO_ROOT=$(CURDIR) \
	MOJO=$(if $(findstring /,$(MOJO)),$(abspath $(MOJO)),$(MOJO)) AI_BUILD=$(abspath $(AI_BUILD)) \
	MODELS=$(CURDIR)/models/ai_transpiler AI_ROUTE_WORK=$(abspath $(AI_ROUTE_WORK)) AI_CORES=$(AI_CORES) \
	AI_LANES=$(AI_LANES) AI_SYNTH_BUDGET_S=$(AI_SYNTH_BUDGET_S) AI_ROUTE_BC_BUDGET_S=$(AI_ROUTE_BC_BUDGET_S) \
	AI_ROUTE_ID=$(AI_ROUTE_ID)

.PHONY: models-verify train-ai train-ai-synth train-ai-route train-ai-smoke train-ai-route-ppo ai-tools bench-ai \
	test-rl test-rl-slow check-pure-mojo check-independence check-neutrality check-layering check-constructors bench-rl

# one tool per main (core mains in rl/drivers, QUMO glue mains in rl/qumo_bridge/drivers); kept here so that
# `make $(AI_BUILD)/bin/<tool>` works from the QUMO root (the e2e test builds missing tools that way)
vpath %.mojo rl/drivers/synth rl/drivers/route rl/drivers/common rl/qumo_bridge/drivers
AI_SRC := $(shell find qumo rl/qrl rl/qumo_bridge -name '*.mojo' ! -path '*/tests/*' 2>/dev/null)

$(AI_BUILD)/bin/%: %.mojo $(AI_SRC)
	@mkdir -p $(dir $@)
	$(MOJO) build -I . -I rl -o $@ $<

ai-tools: $(addprefix $(AI_BUILD)/bin/,$(AI_TOOLS))  ## build every training tool into $(AI_BUILD)/bin

models-verify:  ## sha256 of every model file under models/ai_transpiler (QUMO_MODEL_DIR) against its INDEX.json
	@$(MAKE) $(RL_ARGS) models-verify

train-ai:  ## retrain the AI-transpiler models (hours; no Python, no Rust, no torch; not part of make test)
	@$(MAKE) $(RL_ARGS) train-ai

train-ai-synth:  ## synthesis models of rl/drivers/synth/campaign.json (cap AI_SYNTH_BUDGET_S)
	@$(MAKE) $(RL_ARGS) train-ai-synth

train-ai-route:  ## learned routing policy: teacher data + BC + one DAgger round (rl/drivers/route/README.md)
	@$(MAKE) $(RL_ARGS) train-ai-route

train-ai-smoke:  ## ~5 min end-to-end into $(AI_BUILD)/smoke (synth learns and beats greedy, router BC, export + verify); never writes models/
	@$(MAKE) $(RL_ARGS) train-ai-smoke

train-ai-route-ppo:  ## optional router PPO fine-tune: make train-ai-route-ppo INIT=<router dir> BUDGET_S=<s>; never part of train-ai
	@$(MAKE) $(RL_ARGS) train-ai-route-ppo INIT=$(if $(INIT),$(abspath $(INIT))) BUDGET_S=$(BUDGET_S)

test-rl:  ## fast RL tests: rl/ independence check, core tests (-I rl only) and bridge tests; wall time per file, each under 30 s
	@$(MAKE) $(RL_ARGS) test test-bridge

test-rl-slow:  ## statistical and end-to-end RL tests (core *_slow, smoke; bridge e2e) and test_rl_tensor with -D ASSERT=all
	@$(MAKE) $(RL_ARGS) test-slow test-bridge-slow

docker-test:  ## the Mojo suite and the fast RL tests on Linux, in a minimal Ubuntu 24.04 container (docker/linux-test.Dockerfile); needs Docker running
	docker build -f docker/linux-test.Dockerfile -t qumo-linux-test .
	docker run --rm qumo-linux-test sh -c 'make cli && make test'

check-neutrality:  ## fails if anything under qumo/ or cli/ imports a vendor module (tests/check_neutrality.sh)
	@sh tests/check_neutrality.sh

check-layering:  ## fails if any qumo/ package violates the layering DAG of docs/reference/architecture.md (tests/check_layering.sh)
	@sh tests/check_layering.sh

# the toolchain's own Python when there is one: `make docker-test` has no python3 on PATH
check-constructors:  ## fails if a Mojo constructor has a loop that uses `self` before every field is set (tools/check_constructors.py; docs/guides/mojo-guide.md, "Constructors")
	@$(firstword $(wildcard .venv/bin/python) python3) tools/check_constructors.py

check-docs:  ## fails if a relative link in a tracked Markdown file or llms.txt points to a file or heading that does not exist (tools/check_doc_links.py)
	@python3 tools/check_doc_links.py

check-skills:  ## fails if a skill under skills/ breaks the Agent Skills format, has no "Use when" in its description, has a stale generated block, or is missing from AGENTS.md or .claude-plugin/marketplace.json (tools/skills.py)
	@python3 tools/skills.py check

check-skill-recipes:  ## run every `build/qumo ...` command of the user skill on a Bell circuit; each must exit 0 (needs make cli)
	@python3 tools/skills.py recipes

install-skills:  ## link the user skill `qumo` into ~/.claude/skills (SKILLS_DEST=dir for another agent, SKILLS_ARGS="--all" for the contributor skills, "--copy" to copy)
	@python3 tools/skills.py install --dest $(SKILLS_DEST) $(SKILLS_ARGS)

check-independence:  ## fails if anything under rl/qrl, rl/drivers or rl/tests imports qumo.* (rl/check_independence.sh)
	@$(MAKE) $(RL_ARGS) check-independence

check-pure-mojo:  ## fails if the training path invokes or names python/pip/uv/torch/numpy/qiskit/twisterl/rustworkx/safetensors/cargo/rustc (CHECK_PURE_SMOKE=1 also runs train-ai-smoke in a clean environment)
	rl/check_pure_mojo.sh

bench-rl:  ## performance gates G1-G10 of rl/docs/MOJO_PORT.md section 15, one JSON line each (rl/bench/bench_rl.mojo; run on an otherwise idle machine)
	@$(MAKE) $(RL_ARGS) bench-rl

bench-ai: py  ## hardware-neutral benchmark of the AI transpiler (qumo-ai vs qumo, Qiskit, TKET; statevector-verified)
	QUMO_MODEL_DIR=$(CURDIR)/models/ai_transpiler $(PY) bench/neutral/run_neutral.py --circuits bench/neutral/circuits $(AI_BENCH_ARGS) --out bench/results/ai_neutral.jsonl
	$(PY) bench/neutral/report.py bench/results/ai_neutral.jsonl --ai > bench/results/ai_neutral.md

# ---------------------------------------------------------------- GPU (qumo.gpu, docs/guides/gpu.md)
# Default targets never compile GPU code. The *-gpu targets build with
# -D QUMO_GPU for the host's accelerator: CUDA (NVIDIA) / ROCm (AMD) drivers on
# Linux, or Xcode + `xcodebuild -downloadComponent MetalToolchain` on macOS.
GPU_TARGETS ?= sm_75 sm_80 sm_90 gfx942 metal:4
GPU_CHECK_SRCS := tests/test_gpu.mojo tests/test_gpu_frame.mojo bench/bench_gpu.mojo
# extra -D flags for gpu-check, e.g. GPU_CHECK_DEFINES="-D QUMO_GPU_FP64" (fp64 as the build default;
# accepted and ignored on metal:4). GPU precision: fp32 by default on every GPU (docs/guides/gpu.md).
GPU_CHECK_DEFINES ?=
GPU_TESTS := $(wildcard tests/test_gpu*.mojo)

.PHONY: gpu-check test-gpu test-gpu-regbits cli-gpu py-gpu bench-gpu

gpu-check:  ## cross-compile every GPU kernel for NVIDIA sm_75 (T4) / sm_80 / sm_90, AMD gfx942, Apple metal:4 (no GPU needed; GPU_CHECK_DEFINES adds -D flags)
	@fail=0; for a in $(GPU_TARGETS); do \
		d=build/gpucheck/$$(echo $$a | tr ':' '_'); rm -rf $$d; mkdir -p $$d; \
		for f in $(GPU_CHECK_SRCS); do \
			b=$$(basename $$f .mojo); \
			if $(MOJO) build -I . -D QUMO_GPU $(GPU_CHECK_DEFINES) --emit asm --target-accelerator=$$a -o $$d/$$b.s $$f > $$d/$$b.log 2>&1; then \
				k=$$(ls $$d | grep "^$${b}_" | grep -c "_gk_"); \
				if [ $$k -gt 0 ]; then echo "PASS $$a $$f ($$k kernels)"; \
				else echo "FAIL $$a $$f: no kernels emitted (gating broken?)"; fail=1; fi; \
			else echo "FAIL $$a $$f (log: $$d/$$b.log)"; grep -v Crashpad $$d/$$b.log | head -8; fail=1; fi; \
		done; \
	done; exit $$fail

# The device suites must run: a machine whose GPU is not usable fails
# test-gpu instead of passing on the emulation suites alone
# (QUMO_GPU_REQUIRE_DEVICE=0 to allow the skip).
QUMO_GPU_REQUIRE_DEVICE ?= 1

test-gpu:  ## GPU test suites on the real device (+ emulation suites, both register-blocking widths)
	@fail=0; for t in $(GPU_TESTS); do \
		out=$$(QUMO_GPU_REQUIRE_DEVICE=$(QUMO_GPU_REQUIRE_DEVICE) $(MOJO) run -I . -D QUMO_GPU $$t 2>&1 | grep -v Crashpad | tail -1); \
		case "$$out" in *OK*) echo "PASS $$t";; *) echo "FAIL $$t: $$out"; fail=1;; esac; \
	done; $(MAKE) --no-print-directory test-gpu-regbits || fail=1; \
	if [ "$$(uname -s)" = Darwin ]; then \
		out=$$(QUMO_GPU_REQUIRE_DEVICE=$(QUMO_GPU_REQUIRE_DEVICE) $(MOJO) run -I . -D QUMO_GPU -D QUMO_GPU_TILE_SMEM_DYNAMIC=1 tests/test_gpu.mojo 2>&1 | grep -v Crashpad | tail -1); \
		case "$$out" in *OK*) echo "PASS tests/test_gpu.mojo (device, dynamic shared memory as on NVIDIA / AMD)";; \
		*) echo "FAIL tests/test_gpu.mojo (device, QUMO_GPU_TILE_SMEM_DYNAMIC=1): $$out"; fail=1;; esac; \
	fi; exit $$fail

# The default register-blocking width is per target (QUMO_GPU_REG_BITS: 4 on
# Apple, 3 elsewhere): run the emulated engine with both, and with the smallest
# legal width (2), on every machine.
test-gpu-regbits:  ## tests/test_gpu.mojo in emulation with 4, 8 and 16 amplitudes per thread
	@fail=0; for rb in 2 3 4; do \
		out=$$($(MOJO) run -I . -D QUMO_GPU_REG_BITS=$$rb tests/test_gpu.mojo 2>&1 | grep -v Crashpad | tail -1); \
		case "$$out" in *OK*) echo "PASS tests/test_gpu.mojo (emulation, QUMO_GPU_REG_BITS=$$rb)";; \
		*) echo "FAIL tests/test_gpu.mojo (emulation, QUMO_GPU_REG_BITS=$$rb): $$out"; fail=1;; esac; \
	done; exit $$fail

cli-gpu:  ## CLI + MCP server with GPU dispatch (build/gpu/qumo)
	@mkdir -p build/gpu
	$(MOJO) build -I . -D QUMO_GPU -o build/gpu/qumo cli/main.mojo

py-gpu:  ## CPython extension with GPU dispatch (build/gpu/qumo_py.so)
	@mkdir -p build/gpu
	$(MOJO) build -I . -D QUMO_GPU --emit shared-lib -o build/gpu/qumo_py.so python/qumo_py.mojo

# BENCH_GPU_ARGS: "nmax reps [families nmin cpu_max | crossover nmin | frames shots]" (bench/bench_gpu.mojo)
BENCH_GPU_ARGS ?= 26

bench-gpu:  ## GPU vs CPU benchmarks (state-vector families, dispatch crossover, QEC Pauli frames)
	@mkdir -p build/gpu
	$(MOJO) build -I . -D QUMO_GPU -o build/gpu/bench_gpu bench/bench_gpu.mojo && ./build/gpu/bench_gpu $(BENCH_GPU_ARGS)

# ---------------------------------------------------------------- examples (examples/README.md)
examples:  ## fast-tier examples, verified by their CHECK lines
	$(PY) examples/run_examples.py --tier fast

examples-all:  ## every example tier
	$(PY) examples/run_examples.py --tier all

examples-gpu: cli-gpu py-gpu  ## fast tier with GPU builds
	$(PY) examples/run_examples.py --tier fast --gpu

.PHONY: docs check-docs check-skills check-skill-recipes install-skills
docs:  ## landing page and all the documentation in the browser (http://127.0.0.1:8791)
	python3 tools/serve_docs.py

install-py: py  ## install the Python package `qumo` (editable) into the environment of $(PY); docs/guides/python.md
	uv pip install --python $(PY) -e .

test-python: py  ## tests of the Python package `qumo` (python/tests; needs numpy and pytest in $(PY))
	PYTHONPATH=python $(PY) -m pytest -q python/tests

# two pytest runs: python/tests and plugins/hardware/tests both have a conftest.py and a test_compile.py
provider-watch:  ## compare the hardware providers' published APIs and SDKs with plugins/hardware/watch/snapshot.json
	python3 plugins/hardware/watch/provider_watch.py

test-py:  ## every Python test: the `qumo` package, examples runner, heterogeneous example, hardware plugins, the benchmark runner's GPU-use check (needs make py and make py-hw)
	PYTHONPATH=python $(PY) -m pytest -q python/tests
	PYTHONPATH=build:plugins/hardware $(PY) -m pytest -q examples/heterogeneous examples/test_run_examples.py plugins/hardware/tests
	$(PY) -m pytest -q bench/test_gpu_use_check.py

clean:
	rm -rf build
