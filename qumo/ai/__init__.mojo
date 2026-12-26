"""QUMO's AI-native interface layer.

* `diagnostics` - stable error codes -> structured `Diagnostic`s, lint, catalog.
* `describe`    - machine-readable gates / errors / capabilities, circuit summary (circuit and program JSON live in `qumo.ir.json`).
* `tools`       - `ToolRegistry`: one implementation per agent-facing operation.
* `exec_tools`, `algorithm_tools`, `ft_tools` - the tools over `qumo.exec`, `qumo.algorithms` and
                   `qumo.ft`; `registry.full_registry()` adds them to the core tools.
* `mcp`         - Model Context Protocol server (JSON-RPC 2.0 over stdio).
* `yaml_io`     - flow-style YAML reader and writer for Pauli sums: no tags, anchors or
                   block style, so no document can name a class (docs/research/qilisdk-mapping.md).

See docs/reference/ai-native.md.
"""
