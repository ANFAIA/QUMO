# pyQUMO

'pyQUMO' is the interface of QUMO, a hardware-agnostic quantum stack written in [Mojo 🔥](https://mojolang.org/): circuits, compiler, simulators, GPU kernels, error correction and an MCP server for AI agents

The PyPI package currently covers circuits, compiler, CPU simulators and error correction; GPU kernels and the MCP server come from the source checkout.

```bash
pip install pyqumo
```

```python
import qumo

bell = qumo.Circuit(2).h(0).cx(0, 1).measure_all()
print(qumo.sample(bell, shots=1000, seed=7))
```

The import name is `qumo`. This project is unrelated to the `qumo` project on PyPI, which also installs a package named `qumo`; do not install both in one environment.

Wheels are built for macOS 13 or later on Apple silicon, and for Linux with glibc 2.34 or later on x86_64 (with AVX2) and aarch64. Windows users can use WSL2. Installing also installs Modular's `max-core` and `mojo-compiler`, which are under Modular's own licence.

Documentation and source: <https://github.com/ANFAIA/QUMO>
