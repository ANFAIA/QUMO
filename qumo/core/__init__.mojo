"""QUMO's shared, dependency-free utilities (below the IR and every other layer).

* `json` - streaming JSON writer + arena JSON parser, used by the IR, compiler, backends and AI layer.
* `svd` - complex singular value decomposition by one-sided Jacobi (`svd`, `CMatrix`, `SVDResult`); the matrix product state simulator truncates with it.
* `rng` - the deterministic, splittable PRNG (`Rng`, xoshiro256** seeded by SplitMix64).
* `error_text` - writing input into error texts (`quote_text`, `quote_list`, `escape_text`) and reading the fields of an error text back only where QUMO writes them (`error_code_prefix`, `snippet_start`, `find_hint`, `position_start`); used by the IR, the simulators, the FT layer and `qumo.ai.diagnostics`.

Nothing in qumo/core imports another QUMO package.
"""
