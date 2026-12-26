---
title: Mojo guide
section: guides
status: guide
aliases: [docs/MOJO_GUIDE.md]
---

# QUMO — Mojo 1.2 Contributor Guide

Mojo changes fast. This file records the **exact dialect QUMO compiles with**
(Mojo 1.2.0 + MAX 26.7.0 Mojo libs) so humans and coding agents stop guessing.
Toolchain lives in `.venv/` (`make setup`; versions pinned in the Makefile).

```bash
.venv/bin/mojo run -I . tests/test_ir.mojo        # run a test
.venv/bin/mojo build -I . -o build/qumo cli/main.mojo   # build CLI (a main file named qumo.mojo would shadow the package)
.venv/bin/mojo build -I . --emit shared-lib -o build/qumo_py.so python/qumo_py.mojo   # Python extension
make test                                         # all tests
```

Ignore the `Failed to initialize Crashpad` line — harmless.

## Language rules (1.2)

| Topic | Rule |
|---|---|
| Functions | `def` only. `fn` is **removed**. `def` does not imply `raises`; add `raises` explicitly. |
| Constants | `comptime NAME = value` (`alias` removed). Struct-scoped: `struct Op: comptime H = 4`. |
| Compile-time control flow | `comptime for k in range(4):`, `comptime if cond:` (`@parameter for/if` removed). |
| Variables | Must be declared with `var` (implicit declaration is an error). |
| Arg conventions | `imm` (default, read-only), `mut`, `var` (owned), `out` (constructors), `deinit`. `read` is an error. |
| Transfer | `x^` moves. Collections are `Copyable` but **not implicitly**: call `.copy()`. |
| Structs | `@fieldwise_init struct P(ImplicitlyCopyable, Writable): var a: Int`. Structs are `Movable` by default. Constructors: `def __init__(out self, ...)`. Copy ctor: `def __init__(out self, *, copy: Self)`. |
| Printing | Implement `Writable`: `def write_to(self, mut w: Some[Writer]): w.write(...)`. |
| Traits | `trait Pass: def name(self) -> String: ...` ; generic: `def f[B: Backend](b: B)`. |
| Implicit conversion | `@implicit def __init__(out self, v: Float64)`. Only ONE implicit hop (FloatLiteral→Float64→Param fails, so add a FloatLiteral overload). |
| Unused results | Returning `ref[self] Self` for chaining triggers "value is unused" warnings → QUMO builders return `None`. |
| Closures | Capture lists: `def body(i: Int) {imm a, mut total}:`. `{}` = no captures, bare name = `imm`. Function-type params: `def f[F: def(Int) -> None](g: F)`. |
| Parallel | `from max.algorithm import parallelize` then `parallelize(closure, n)` (needs `max-core` runtime). Prefer `qumo.sim.statevector.run_chunks(body, total)` with `body(lo, hi)`. `from std.runtime import parallelism_level`. |
| Pointers | `UnsafePointer` → `Pointer`. Raw buffer from a list: `var p = lst.unsafe_ptr().as_unsafe_any_origin()` (type `MutPointer[Float64, MutAnyOrigin]`). Index: `p[unsafe_offset=i]`. SIMD: `p.unsafe_load[width=8](../i)`, `p.unsafe_store(i, vec)`. |
| SIMD | `SIMD[DType.float64, 4](1, 2, 3, 4)`; `.length` not `.size`. `Int` is `Scalar[DType.int]`. |
| Arrays | `[1, 2, 3]` literal is `Array[Int, 3]`; write `var xs: List[Int] = [1, 2, 3]` for a List. `List[Int](length=n, fill=0)`, `List[T](../capacity=n)`. |
| Slicing | Out-of-range / negative slices **abort**. No negative indexing. |
| Mutating iteration | `for ref x in lst: x += 1`. |
| Dict | `d[k] = v`, `d.get(k, default)`, `for kv in d.items(): kv.key, kv.value`, `for k in d.keys()`. |
| Optional | `Optional[Int]`, `if o: o.value()`, `return None`. |
| Tuples | `-> Tuple[Float64, Float64]`, `return (a, b)`, `t[0]`. |
| Sorting | `sort(lst)` for Comparable; `sort(span, cmp_fn)` custom. |
| Errors | `raise Error("QM-E123: message. Hint: ...")`; `try: ... except e: String(e)`. |
| **Lifetimes (ASAP destruction)** | A value is destroyed right after its *last syntactic use*. A raw pointer taken with `lst.unsafe_ptr()` does **not** keep `lst` alive: if a closure (e.g. inside `parallelize`) reads through the pointer after the last use of `lst`, it reads freed memory. Add `_ = len(lst)` after the parallel call. |
| Reserved words | `fn` is still reserved (cannot be a variable name), as are `class`, `del`, `match`, `yield` for free functions. `async` / `await` warn: they are `__async` / `__await` now. |
| Pattern matching (new in 1.2) | `match x:` + `case 0:`, `case 1 \| 2:`, `case (a, b):`, `case n if n > 3:`, `case _:`; `if case .Some(v) = opt:`, `while case`, `var [first, *rest] = xs`. QUMO's opcode ladders stay `if` chains: `Op.X` are `comptime` ints in hot paths, and a rewrite would not simplify them. |
| Empty tuple | `()` is a value; the type is `Tuple[]`. |
| Walrus | `:=` only assigns to an existing variable: declare first (`var id: Optional[Int]`, then `if id := m.get(k):`). |
| Opting out of a trait | `struct H(not Movable): ...`, with `else "reason"`. `where cond else "message"` on signatures. |
| Read-only kernels | Take `self` (not `mut self`) and use `self.re.unsafe_ptr()` (immutable pointer) so `evolve(c).expectation(h)` works on temporaries. |

## What moved from 1.1 to 1.2

Full notes: [v1.2.0 release notes](https://github.com/modular/modular/blob/main/Mojo/docs/site/releases/v1.2.0.md).

* `has_nvidia_gpu_accelerator()`, `has_amd_gpu_accelerator()`, `has_apple_gpu_accelerator()` are gone from `std.sys`.
  Use `qumo.gpu.vendor` (`gpu_target_is_apple()`, ...). Do not call `default_accelerator()` unguarded: it stops the
  build on a host without an accelerator, and default QUMO builds must compile there.
* `std.math.atan2`, `atan`, `log` (`float64`), `log1p`, `tan`, `hypot`, `log10`, `expm1`, `erf`/`erfc` are Mojo code
  now, the same on CPU and GPU, no longer the system libm. Results can move by one ulp, and `log` got much more
  accurate (it was up to 2e7 ulp off). Anything pinned to the last bit of an angle changes; the compiler snapshot in
  `tests/test_ai_transpiler.mojo` was re-pinned for this (the comment there records the diff).
* `FileDescriptor` is `RawFileDescriptor` and takes a `c_int`: `RawFileDescriptor(c_int(fd))`.
* `std.hashlib` is `std.hash`; `hash(ptr, len)` is `hash_bytes(span)`.
* `StringSpan` is immutable; `isspace()` is `is_ascii_whitespace()`; `startswith`/`endswith` take Python's
  negative offsets.
* `SIMD.from_bytes` takes `endian=.big`; `is_big_endian()` is deprecated.
* `SIMD.reduce(f)`, `Tuple.consume_elements(f)` take the closure as a runtime argument.
* `Layout` carries its alignment as a parameter (`Layout[T, alignment = .of_bytes[64]()](count=n)`).

## Strings (UTF-8 strict)

* `len(s)` is a **compile error**. Use `s.byte_length()`.
* Byte access: `var bs = s.as_bytes()` → `Span[Byte]`; compare `Int(bs[i]) == ord("x")`.
* Substring from bytes: `String(unsafe_from_utf8=bs[a:b])`, or `s[byte=a:b]`.
* Methods: `split`, `strip`, `startswith`, `endswith`, `find`, `replace`, `lower`, `upper`, `join`.
* Parse numbers: `Int("42")`, `Float64("3.5")` (raise on bad input). Template strings: `String(t"{x} and {y}")`.
* `String(Float64)` is not always round trip on 1.2.0: for some whole numbers with |v| from 2^54 to below 2^129
  it is one ulp off (`4.9973449272394984e16` gives `4.997344927239498e+16`). Write a number that must read back
  (OpenQASM, JSON) with `qumo.core.json.float_text(v)`.
* `s = String(s[byte=a:])` is an aliasing error (the call reads `s` while building its result). Use a temporary:
  `var tail = String(s[byte=a:]); s = tail^`.

## Imports

* Stdlib is `std.*`: `from std.collections import List, Dict, Optional`,
  `from std.math import sqrt, cos, sin, pi, log, exp, atan2`, `from std.bit import pop_count`,
  `from std.time import perf_counter_ns`, `from std.sys import argv`, `from std.testing import assert_equal, assert_true, assert_almost_equal`.
* QUMO absolute imports with `-I .`: `from qumo.ir.circuit import Circuit`.

## QUMO conventions

* Error messages start with a stable code `QM-Exxx` and end with a `Hint:` — agents key on these (`docs/reference/errors.md`).
* Every random process takes an explicit `seed` → bit-identical reruns (`qumo.core.rng.Rng`, use `rng.split(k)` per worker).
* Qubit order: little-endian (bit k of basis index = qubit k); bitstring keys are Qiskit-style (leftmost = highest clbit).
* Hot loops: split re/im `List[Float64]`, raw pointers, `W = 8` SIMD lanes, `run_chunks` for threads.
* Tests: one `tests/test_<module>.mojo` per module with `def main() raises:` and prints `test_<module> OK`.
