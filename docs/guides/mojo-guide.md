---
title: Mojo guide
section: guides
status: guide
aliases: [docs/MOJO_GUIDE.md]
---

# QUMO — Mojo 1.3 Contributor Guide

Mojo changes fast. This file records the **exact dialect QUMO compiles with**
(Mojo 1.3.0 + MAX 26.8.0 Mojo libs) so humans and coding agents stop guessing.
Toolchain lives in `.venv/` (`make setup`; versions pinned in the Makefile).

```bash
.venv/bin/mojo run -I . tests/test_ir.mojo        # run a test
.venv/bin/mojo build -I . -o build/qumo cli/main.mojo   # build CLI (a main file named qumo.mojo would shadow the package)
.venv/bin/mojo build -I . --emit shared-lib -o build/qumo_py.so python/qumo_py.mojo   # Python extension
make test                                         # all tests
```

Ignore the `Failed to initialize Crashpad` line — harmless.

## Language rules (1.3)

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
| Pointers | `Pointer` (the `UnsafePointer` alias is gone); origins are `MutAnyOrigin` / `ImmAnyOrigin` and `MutUnsafeUntrackedOrigin` (was `MutUntrackedOrigin`). A `Pointer` is never null: `Pointer(unsafe_from_address=0)` stops the process in every build mode. Use `Optional[Pointer[...]]` for "maybe absent", `Pointer[T, O].unsafe_dangling()` for a placeholder that is never read, and see [C calls](#c-calls) for C `NULL`. Raw buffer from a list: `var p = lst.unsafe_ptr()` carries an **interior origin** tied to `lst` — capture `p` directly in parallel closures so Mojo tracks `lst`'s lifetime (zero warnings, no ASAP use-after-free). Convert inside the closure with `p.as_unsafe_any_origin()` only when calling a helper typed `FPtr = MutPointer[Float64, MutAnyOrigin]`. Index: `p[unsafe_offset=i]`. SIMD: `p.unsafe_load[width=8](i)`, `p.unsafe_store(i, vec)`. |
| SIMD | `SIMD[DType.float64, 4](1, 2, 3, 4)`; `.length` not `.size`. `Int` is `Scalar[DType.int]`. |
| Arrays | `[1, 2, 3]` literal is `Array[Int, 3]`; write `var xs: List[Int] = [1, 2, 3]` for a List. `List[Int](length=n, fill=0)`, `List[T](../capacity=n)`. |
| Slicing | Out-of-range / negative slices **abort**. No negative indexing. |
| Mutating iteration | `for ref x in lst: x += 1`. |
| Dict | `d[k] = v`, `d.get(k, default)`, `for kv in d.items(): kv.key, kv.value`, `for k in d.keys()`. |
| Optional | `Optional[Int]`, `if o: o.value()`, `o.or_else(default)`, `return None`. |
| Tuples | `-> Tuple[Float64, Float64]`, `return (a, b)`, `t[0]`. |
| Sorting | `sort(lst)` for Comparable; `sort(span, cmp_fn)` custom. |
| Errors | `raise Error("QM-E123: message. Hint: ...")`; `try: ... except IOError as e: ... except as e: String(e)` (multiple typed `except` clauses supported in 1.3; `std.io.IOError` exposes `.kind()`). |
| **Lifetimes (ASAP destruction)** | A value is destroyed right after its *last syntactic use*. Prefer tracked interior-origin pointers (`var p = lst.unsafe_ptr()`) in parallel closures so the compiler keeps `lst` alive automatically. An `AnyOrigin` pointer (`as_unsafe_any_origin()`) does **not** extend `lst`'s lifetime — if you must pass one across `parallelize`, keep `lst` alive with `_ = len(lst)` afterward. |
| Reserved words | `fn` is still reserved (cannot be a variable name), as are `class`, `del`, `match`, `yield` for free functions. New in 1.3: `guard`, `enum`, `union` are keywords and cannot name a variable, a field or a module (`qumo/net/guard.mojo` became `qumo/net/url_guard.mojo`). `async` / `await` warn: they are `__async` / `__await` now. |
| Pattern matching & `guard` | `enum` / `union` declarations + `match x:` (`case .some(v):`, `case 0:`, `case 1 \| 2:`, `case (a, b):`, `case n if n > 3:`, `case _:`); `if case .some(v) = opt:`, `guard cond else: return` (and `comptime guard`). Note: `Optional` cases are `.some` / `.none` in 1.3 (lowercase). QUMO's opcode ladders stay `if` chains: `Op.X` are `comptime` ints in hot paths. |
| Lambdas | Contextual type inference in 1.3: `sort(xs, lambda (a, b): a > b)` or `lambda x, y: x + y`. |
| Empty tuple | `()` is a value; the type is `Tuple[]`. |
| Walrus | `:=` only assigns to an existing variable: declare first (`var id: Optional[Int]`, then `if id := m.get(k):`). |
| Opting out of a trait | `struct H(not Movable): ...`, with `else "reason"`. `where cond else "message"` on signatures. |
| Constructors | In `__init__(out self, ...)`, assign **every** field before the first loop that uses `self`, in its header or its body, to write (`self.xs.append(...)`) or only to read (`for x in self.xs:`, a use of `self.n`). A comprehension is a loop too. Mojo 1.3.0 can otherwise destroy the fields that are not yet initialised when that loop ends, and the process stops with `Attempt to free invalid pointer` or a segmentation fault. Every failure reproduced so far had a loop inside a loop; the rule covers all loops as a precaution. Small structs often compile and run fine, so a passing probe proves nothing. Give late fields a cheap placeholder first (`self.succ = List[Int]()`, `self.n2q = 0`) and fill them after the loop; `RDag.__init__` in `qumo/compiler/routing.mojo` is the example. `make check-constructors` (part of `make test` and of the CI `checks` job) reports the constructors that break this rule. |
| Interior references | A `ref` into a container or an `Optional` (`ref ctx = g.ctx.value()`) is invalidated by any later `mut` call on the owner (`g.synchronize()`); 1.3 reports `use of invalidated interior reference`. Take the reference after the mutating call. |
| Numeric limits | `Int.max`, `Int.min`, `Float64.max_finite`, `Float64.min_finite` (the upper-case `MAX`, `MAX_FINITE` are deprecated). |
| Read-only kernels | Take `self` (not `mut self`) and use `self.re.unsafe_ptr()` (immutable pointer) so `evolve(c).expectation(h)` works on temporaries. |

## What moved from 1.2 to 1.3

Full notes: [v1.3.0 release notes](https://mojolang.org/releases/v1.3.0/). There is no migration tool.

* `String.find` and `rfind` return `Optional[Int]`, no longer `-1` for "not found". Test membership with `in`
  (`if "x" in s:`, `if "x" not in s:`); when the position is needed, `s.find("x").or_else(-1)` or
  `if pos := s.find("x"):`. The old tests still compile and are silently wrong: `s.find("x") == -1` is always false,
  and `if s.find("x"):` is true for a match at position 0. QUMO's own `find` methods (`ToolRegistry.find`, ...) still return an `Int`.
* An assignment whose right side reads the variable it builds is an aliasing error: `h = "0" + h`,
  `s = byte_slice(s, 0, n)`, `s = String(s[byte=a:])`. Go through a temporary:
  `var h_next = "0" + h; h = h_next^`. `h += "0"` (append) is fine.
* `ord(s)` on a run-time string raises when `s` is empty or longer than one code point, so its caller needs `raises` or
  `try`; `ord("x")` on a literal does not.
* An integer raised to a negative power stops the process: write `Float64(x) ** n`.
* The `capturing` function effect is gone; use a capture list (see Closures).
* `guard`, `enum`, `union` are keywords (see Reserved words).
* `default_accelerator()` and `try_default_accelerator_succeeds()` are in `max.gpu.host.info`. Do not call
  `default_accelerator()` unguarded: it stops the build on a host without an accelerator, and default QUMO builds
  must compile there. `qumo.gpu.vendor` guards with
  `comptime if has_accelerator() and try_default_accelerator_succeeds():`; use `gpu_target_is_apple()`, ... from it.
* `DeviceContext` takes parameters: write `DeviceContext[]` wherever it is a type (`Optional[DeviceContext[]]`,
  `ctx: DeviceContext[]`). Device queries moved to the device: `ctx.device().get_name()` (raises),
  `ctx.device().get_arch()`, `ctx.device().get_attribute(...)`.
* Pointers are not nullable (see Pointers and [C calls](#c-calls)). `unsafe_ptr()` on a `StringLiteral` or a C
  string span is `ptr()`.
* Renames: `StringSlice` → `StringSpan`, `String.reserve` → `reserve_bytes`, `AddressSpace.SHARED` → `.shared`,
  `ImmutAnyOrigin` → `ImmAnyOrigin`, `Int.MAX` → `Int.max`.
* `String(Float64)` prints the shortest text that reads back to the same value, so it is round trip for every
  finite number. Test expectations that pinned the old digits changed (`tests/test_float_text.mojo`,
  `tests/test_qir_export.mojo`); `qumo.core.json.float_text(v)` stays as the one place that formats numbers for
  OpenQASM and JSON.
* A closure that captures a pointer made with `as_unsafe_any_origin()` gets a warning (the compiler cannot see
  what it points at). Capture the tracked interior-origin pointer `var p = xs.unsafe_ptr()` instead (and only
  call `p.as_unsafe_any_origin()` inside the closure if forwarding to an `FPtr` helper). Use
  `@__allow_legacy_any_origin_fields` only when a function receives `AnyOrigin` pointers from a caller that
  manages their lifetimes (e.g., `qumo/gpu/emulate.mojo`).
* Apple GPU (Metal) builds now package the metallib in-tree automatically when `xcrun metal` is unavailable
  (set `MODULAR_METAL_INTREE_METALLIB=1` to force the in-tree path even when Xcode's Metal toolchain is present).
  Apple M6 targets (`apple-m6`, `apple-m6-metal4`) are auto-detected.
* New 1.3 tooling & diagnostics: `mojo build --sanitize thread` works cleanly without false positives in the
  Mojo runtime; `--elaboration-stats` and `--parser-stats` (not listed by `--help`) profile slow compile times; `mojo` shares
  compilation caches safely across installed versions.
* Renames also include `MutUntrackedOrigin` → `MutUnsafeUntrackedOrigin`, `Layout(count=)` → `Layout(length=)`,
  `Optional.Some`/`.None` → `.some`/`.none`, and `__del__is_trivial` → `__unsafe_is_trivially_deinitable`
  (old trivial flags are silently ignored).

Earlier moves (1.1 to 1.2), still true: the `has_*_gpu_accelerator()` functions are gone from `std.sys`;
`std.math` functions are Mojo code and can differ from libm by one ulp; `FileDescriptor` is
`RawFileDescriptor(c_int(fd))`; `std.hashlib` is `std.hash` with `hash_bytes(span)`; `isspace()` is
`is_ascii_whitespace()`; `SIMD.from_bytes` takes `endian=.big`; `Layout` carries its alignment as a parameter.

## C calls

* `external_call` allows one signature per C symbol in the whole program, and the standard library already
  declares many (`write`, `read`, ...) with plain pointers. An `Optional[Pointer]` argument for the same symbol
  is rejected.
* To pass C `NULL`, or an address that came back as an integer, use `_p(addr)` in `qumo/net/libc.mojo`
  (and its copy in `agents/mojo/qumo_agent/native/libc.mojo`): it reinterprets the integer bits as an untyped
  pointer without going through the null check. Never read through a pointer made this way from address 0.

## Strings (UTF-8 strict)

* `len(s)` is a **compile error**. Use `s.byte_length()`.
* Byte access: `var bs = s.as_bytes()` → `Span[Byte]`; compare `Int(bs[i]) == ord("x")`.
* Substring from bytes: `String(unsafe_from_utf8=bs[a:b])`, or `s[byte=a:b]`.
* Methods: `split`, `strip`, `startswith`, `endswith`, `find` (returns `Optional[Int]`), `replace`, `lower`, `upper`, `join`; `sub in s`.
* Parse numbers: `Int("42")`, `Float64("3.5")` (raise on bad input). Template strings: `String(t"{x} and {y}")`.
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
