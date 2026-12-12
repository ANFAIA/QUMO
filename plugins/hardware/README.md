# qumo-hardware

Run QUMO-compiled circuits on real quantum hardware through one vendor-neutral
provider interface. Providers: **IBM Quantum**, **Quantinuum** (Nexus; H2 and Helios), **IonQ** (cloud
simulator), **qBraid**, **SpeQtrum** and `local` offline emulators. The default clients
are native Mojo, in [native/](native/README.md); the vendor Python SDKs are optional
fallbacks.

```bash
make py py-hw                                      # build/qumo_py.so (the compiler) and build/qumo_hw_py.so (native clients) at the repo root
pip install -e 'plugins/hardware[ibm,quantinuum,test]'   # or: PYTHONPATH=plugins/hardware
python -m qumo_hardware run examples/foundations/bell.qasm                                     # local QUMO simulator
python -m qumo_hardware run examples/foundations/ghz.qasm -p ibm -b fake_torino                # IBM snapshot + Aer noise
python -m qumo_hardware run examples/foundations/ghz.qasm -p quantinuum -b H2-1 --dry-run      # plan + HQC estimate
python -m qumo_hardware run examples/foundations/ghz.qasm -p ibm -b ibm_fez --yes              # real QPU (credentials needed)
python -m pytest plugins/hardware/tests -q                                         # no accounts needed
```

Nothing is submitted to a remote backend without `--yes` (CLI) or
`confirm=True` (Python, both `runner.run` and `Provider.submit`). The two
extensions are loaded only from `QUMO_PY_PATH` or from `build/` of the
checkout that contains this package (never from the current directory), so a
non-editable install needs `QUMO_PY_PATH=/path/to/the/directory` holding `qumo_py.so` and `qumo_hw_py.so`. Full documentation:
[docs/HARDWARE_PLUGINS.md](../../docs/HARDWARE_PLUGINS.md).
