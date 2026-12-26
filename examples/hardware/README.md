# Hardware examples

Run QUMO-compiled circuits on quantum hardware with the
`qumo_hardware` plugins ([Hardware plugins](../../docs/guides/hardware-plugins.md)).
Every script is **dry-run by default**: without flags it either runs on a local
emulator or only prints the compiled plan and cost estimate. Submitting to a
remote device needs `--submit` and an interactive `yes` (or `--yes`).

Prerequisites: `make py` (builds `build/qumo_py.so`) and the Python packages in
`bench/.venv` (qiskit-ibm-runtime for IBM; qnexus + pytket-quantinuum for
Quantinuum). Run from the repository root:

| Script | Default (no account) | Real hardware |
|---|---|---|
| `ibm_bell.py` | Bell pair on `fake_torino` (IBM snapshot + Aer noise) | `--backend ibm_fez` shows plan + QPU-time estimate; `--submit [--max-cost SECONDS]` runs it (the cap is also sent to IBM as `max_execution_time`) |
| `quantinuum_ghz.py` | GHZ-6 plan for `H2-1`: native Rz/PhasedX/ZZPhase payload + HQC estimate | `--backend H2-1E --submit` (emulator, eHQC), `--backend Helios-1 --submit --max-cost 20` |
| CLI only (no script): `python -m qumo_hardware run examples/foundations/bell.qasm -p ionq -b ionq_simulator:aria-1` | Bell pair plan for the IonQ Aria-1 simulator (`--dry-run`: no submission; cost reported as unknown) | `--yes` submits to the IonQ simulator (needs `IONQ_API_KEY`); the simulator price is not published |
| `compare_providers.py` | same circuit compiled for ibm_torino / ibm_kingston / ibm_sherbrooke (snapshots), H2-1, Helios-1: 2q gates, depth, ESP, cost | never submits; `--run-local` adds local emulator runs, `--provider-compilers` compares with Qiskit / TKET |

```bash
bench/.venv/bin/python examples/hardware/ibm_bell.py
bench/.venv/bin/python examples/hardware/quantinuum_ghz.py --backend H2-1LE --run   # offline H2 emulator
bench/.venv/bin/python examples/hardware/quantinuum_ghz.py --backend selene --run   # offline Helios-style emulator
bench/.venv/bin/python examples/hardware/compare_providers.py --qv 5 --provider-compilers
```

Several jobs from one manifest ([Schedules](../../docs/guides/hardware-plugins.md#schedules)):

```bash
python -m qumo_hardware schedule run examples/hardware/schedule/local_then_noisy.json   # three local jobs, runs now
python -m qumo_hardware schedule plan my_schedule.json                                  # placement and cost, never submits
```

`schedule/local_then_noisy.json` runs a Bell pair, then an 8-qubit GHZ state on an ideal
and on a noisy local device. `schedule/remote_template.json` is a starting point for a real
device: set `provider`, `backend` and `max_cost`, look at `schedule plan`, and only then
`schedule run ... --yes`.

Two examples are Mojo only. They use the vendor clients of
[plugins/hardware/native](../../plugins/hardware/native/README.md), so they need the second `-I`:

| Example | Without credentials | With credentials |
|---|---|---|
| `pasqal_mis.mojo` | analog Rydberg sweep (maximum independent set), simulated locally (the local part alone, explained and run by `make examples`, is `examples/simulation/rydberg_mis.mojo`) | `--submit [DEVICE]` sends it to Pasqal Cloud (`EMU_FREE` by default; needs `PASQAL_USERNAME` / `PASQAL_PASSWORD` and `PASQAL_PROJECT_ID`) |
| `qbraid_all.mojo` | none: it needs `QBRAID_API_KEY` and the network, also with `--list` | lists the devices; without `--list`, runs a Bell pair on each free one |

```bash
.venv/bin/mojo run -I . -I plugins/hardware/native examples/hardware/pasqal_mis.mojo
.venv/bin/mojo run -I . -I plugins/hardware/native examples/hardware/qbraid_all.mojo --list
```

When a job is submitted the scripts print its id first. They exit with 1 if
the job ends in `ERROR`/`CANCELLED`; Ctrl-C while waiting prints the job id
(the job keeps running; fetch it with `python -m qumo_hardware result <id> --wait`).

Credentials (only needed for real devices):

* IBM: `export QISKIT_IBM_TOKEN=...` and `export QISKIT_IBM_INSTANCE=<CRN>` (or
  `QiskitRuntimeService.save_account(...)` once).
* Quantinuum: `python -c "import qnexus as qnx; qnx.login()"` once.
* IonQ: `export IONQ_API_KEY=...` (read only from the environment; never stored).

The same flows are available from the CLI:
`python -m qumo_hardware run examples/foundations/ghz.qasm -p quantinuum -b H2-1 --dry-run`
(with `PYTHONPATH=plugins/hardware`).
