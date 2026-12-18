# rust-lms Deep Dive

A guided tour of the `rust-lms` design for someone starting on the project — human
or AI agent. It explains the *mental model* first, then walks the codebase module
by module, and finishes with the ABI/codegen details and the invariants you must
not break.

If you only read one section, read [The mental model](#1-the-mental-model). For a
construct-by-construct reference — every staged type/op and the Cranelift it emits —
jump to the [cheat sheet](#18-cheat-sheet-staged-constructs--what-they-emit).

---

## 1. The mental model

`rust-lms` is a Rust implementation of **multi-stage programming** (staging), in
the spirit of Scala [LMS](https://scala-lms.github.io/) (Lightweight Modular
Staging). There are two phases:

- **Stage 0 — "now", the host program.** You run ordinary Rust that *builds a
  description* of a computation. Building blocks are normal Rust values
  (`Var<i64>`, `Add<L, R>`, `SliceIter<…>`, …). Composing them is just calling
  functions and constructors — no code runs on data yet.
- **Stage 1 — "later", the generated program.** When you call
  `Compiler::compile`, that description is lowered to [Cranelift] IR, JIT-compiled
  to native machine code, and handed back as a callable function pointer. *This*
  is what actually crunches numbers.

The key trick: **a value's Rust type encodes its staged type, and the Rust type
checker enforces the staged type system.** `add(x, y)` only compiles in stage 0 if
`x` and `y` agree on a numeric output type; you cannot add an `i64` to a `bool`
because there is no `Add` impl for that combination. So stage-0 type errors *are*
stage-1 type errors, caught at `cargo build` with no separate type checker.

```text
   Rust source (stage 0)            Cranelift + JIT            native code (stage 1)
  ┌────────────────────┐   compile  ┌──────────────┐  finalize ┌──────────────────┐
  │ add(mul(x,2), y)   │ ─────────► │   IR + ABI   │ ────────► │  fn(i64,i64)->i64 │
  │  (a tree of types) │            │  lowering    │           │  .as_fn() / .run()│
  └────────────────────┘            └──────────────┘           └──────────────────┘
```

Nothing in `rust-lms` interprets the expression tree at runtime. Every construct's
job is a single method — `Staged::codegen` — that emits Cranelift instructions.

> **Why this matters for contributors:** when you add a feature you are writing a
> *code generator*, not an evaluator. A new combinator is "correct" when the IR it
> emits is correct, and the Rust type bounds on its impl are what keep callers from
> emitting nonsense.

[Cranelift]: https://cranelift.dev/

---

## 2. The core trait: `Staged`

Everything that can become stage-1 code implements `Staged` (`src/staged.rs`):

```rust
pub trait Staged {                                     // a safe trait
    type Out: StagedType;                              // the runtime type it yields
    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out>;
}
```

`codegen` consumes the expression and returns a `Value<Out>`: only rust-lms builds
one from backend leaves, and it is neither `Copy` nor `Clone`. So an impl outside the
crate can only return a child's value, at the child's type, once — it cannot relabel an
`i64` as an `SRef`, nor emit one `SRefMut` expression twice. An erased expression is a
`Box<dyn DynStaged<O>>`.

- `Out` is the *staged* type the expression produces at runtime (`i64`, `bool`,
  `SRef<Slice<f64>>`, …). It is an associated type, so it is inferred and checked
  by Rust.
- `codegen` emits the IR that computes the value and returns the `Value<Out>`
  holding it. Side-effect-only constructs (assignment, stores, loops) return the
  unit value and have `Out = ()`.

This trait is the whole contract, and it is **safe**: the context's raw IR methods
are `pub(crate)`, so an impl outside rust-lms composes the values of its children
through the public constructs and cannot emit a load, a store or a cast that the
types do not allow. The `unsafe` left in rust-lms sits in a short list of primitives
(§14), each with its contract in a `# Safety` section.

---

## 3. The type system

`src/types.rs` defines what types may appear in staged computations.

### `StagedType` — the universe of staged types

```rust
pub unsafe trait StagedType {         // `unsafe`: a hand-written impl must match its own layout
    type RuntimeValue;                          // the real Rust type at runtime
    const LAYOUT_VALID: () = ();                // #[derive] fills this with layout checks
    fn scalar_type() -> ScalarType;             // I64 / F64 / Bool / Ptr / …
    fn size_of() -> usize;        fn align_of() -> usize;
    fn is_copy_struct() -> bool;  fn leaves() -> Option<Leaves>;
}
```

`is_copy_struct` selects the indirect aggregate representation used for exact
copies and field access. `leaves` says a value is held in several registers (a
slice's `(ptr, len)` is `Leaves::fat()`); neither method classifies the platform C
ABI. See [§9](#9-the-abi-how-values-cross-the-boundary).

`StagedType` is an **`unsafe` trait**: `#[derive(StagedType)]` proves the layout is
sound (its `LAYOUT_VALID` const wires up the checks), so a hand-written impl is the
one place you take on that obligation.

Two refinements gate the **runtime boundary** — what a compiled function's
arguments and result may be:

- **`RuntimeParam`** — a type usable as a call *argument* (`type Arg<'call>`).
- **`RuntimeResult`** — a type usable as a call *return* (`type Output<'call>`).
- **`DirectValue`** (sealed) — the plain scalar/`Copy` values that cross by value.

`Compiled::call` / `CompiledFn::call` are generic over these, which is exactly what
type-checks `sum_pos_sq.call(&data[..])` against the staged signature.

### Type markers

The "marker" types are mostly just the real Rust primitives, so the API reads
naturally:

| Staged type | `RuntimeValue` | Cranelift | Notes |
|-------------|----------------|-----------|-------|
| `i64`       | `i64`          | `I64`     | signed; `Num` + `IntNum` |
| `U64Type` (`= u64`) | `u64`  | `I64`     | unsigned; `Num` + `IntNum` |
| `I32Type` / `U32Type` | `i32`/`u32` | `I32` | `Num` + `IntNum` |
| `F64Type` (`= f64`) | `f64`  | `F64`     | `Num` + `FloatNum` |
| `BoolType` (`= bool`) | `bool` | `I8`    | **not** `Num`; `Bits` (`& \| ^ !`) + control flow |
| `UnitType` (`= ()`) | `()`     | `I8`(0)   | result of side effects |

Because `i64`/`u64`/`f64`/`bool`/`()` are the markers themselves, a literal like
`5i64` *is* a runtime value and the From/IntoStaged impls turn it into `Const`.

### Refining traits

- **`ConstantType`** — can be embedded as a compile-time constant
  (`codegen_constant`). All primitives qualify.
- **`CopyType`** — semantically `Copy` (so it can live in a register / be reused).
  All primitives, plus structs whose fields are all `CopyType`.
- **`Num` / `IntNum` / `FloatNum`** (`src/num/traits.rs`) — capability traits that
  carry the actual instruction selection. `Num` provides `codegen_add/sub/mul/
  div/lt/gt/eq`; `IntNum` adds `codegen_rem`; `FloatNum` is a marker for future
  float-only ops. Signed vs unsigned vs float pick `sdiv`/`udiv`/`fdiv`,
  `SignedLessThan`/`UnsignedLessThan`/`FloatCC::LessThan`, etc. — this is the one
  place where signedness lives.
- **`Bits`** — marker for `& | ^` (`band`/`bor`/`bxor`): every integer type and
  `bool`, where they are logical and/or/xor. `IntNum: Num + Bits`. `!` on any
  `bool`-producing carrier is `control::Not`.

> **Invariant:** `bool` is deliberately not `Num`. Booleans flow through
> `if_then`, `select`, `& | ^ !`, comparisons — never arithmetic.

---

## 4. Values: `Var`, `Const`, and `IntoStaged`

Two leaf node kinds, both in `src/staged.rs`:

- **`Const<T>`** — a literal embedded into the code (`Const::<i64>::new(5)`).
- **`Var<T>`** — a *lightweight handle* (`{ id: usize }`) to a Cranelift variable.
  It is `Copy` when `T` is (numbers, `bool`, shared references and slices, raw
  pointers), which is the whole point: you can use the same `x` twice in `add(x, x)`
  without clones or borrow gymnastics. A unique capability (`SRefMut`, a `&mut`
  slice) is not `Copy`: it is used once, or reborrowed. A `Var` belongs to the scope
  that defined it; using it outside panics while staging.

**`IntoStaged<T>`** is the ergonomics glue. It lets any API accept either a staged
expression *or* a bare Rust literal: `add(x, 5i64)` works because `5i64:
IntoStaged<i64>` converts to `Const`. There is a blanket impl so anything already
`Staged<Out = T>` is its own `IntoStaged<T>`. Almost every builder function
(`add`, `assign`, `if_then_else`, `get_or`, …) takes `IntoStaged` rather
than `Staged`.

`BoxableStaged::boxed()` exists for the rare case you need dynamic dispatch
(`Box<dyn Staged<Out = T>>`), e.g. to unify branches of differing concrete types.

---

## 5. Operations as types

Arithmetic and comparison live in `src/num/ops.rs`. The defining idea of the whole
library: **operations are separate generic structs, not enum variants.**

```rust
pub struct Add<L, R> { left: L, right: R }

impl<L, R, T> Staged for Add<L, R>
where L: Staged<Out = T>, R: Staged<Out = T>, T: Num {
    type Out = T;
    fn codegen(self, ctx: &mut CompilationContext) -> Value<T> {
        let l = self.left.codegen(ctx);
        let r = self.right.codegen(ctx);
        Value::from_raw(T::codegen_add(l.into_raw(), r.into_raw(), ctx))
    }
}
```

Consequences:

- **Type constraints are trait bounds.** `Add` requires both sides to share `T:
  Num`. `Lt`/`Gt`/`Eq` take `T: Num` but report `Out = BoolType` — a *heterogeneous*
  operation that changes the type. There is no runtime tag to get wrong.
- **No `Box` in the common path.** The expression "tree" is a nest of zero-cost
  generic structs (`Mul<Add<Var<i64>, Const<i64>>, Const<i64>>`), monomorphized
  and usually `Copy`.
- **Operator sugar.** `impl_num_ops_for!` wires up `core::ops::{Add,Sub,Mul,Div,
  Rem}` for every staged carrier (`Var`, `Const`, the op structs, `LetVar`,
  slice/ref/field accessors), so you can write `x * 2 + y` or `n % d` and get the
  same `Add`/`Mul`/`Rem` structs the free functions build.

`select(cond, a, b)` is a **branchless** conditional (Cranelift `select`/cmov);
`min`/`max` are built from `select` + `Lt`/`Gt`, so they stay vectorizable.

---

## 6. The `Compiler`, functions, and `Compiled`

`src/func.rs` is the coordinator. A `Compiler` owns all function definitions and
hands out variable ids.

### Defining functions

`fun0` … `fun8` (and `funN_rec` variants) define named staged functions. Each
takes a closure that receives an imperative builder (`Ctx`/`VarBuilder`) and one
`Var<A>` per parameter, and returns the body expression:

```rust
let square = compiler.fun1("square", |_ctx, x: Var<i64>| mul(x, x));
let gcd = compiler.fun2_rec("gcd", |f, _ctx, a: Var<i64>, b: Var<i64>| {
    if_then_else(eq(b, 0i64), a, call2(f, b, a % b))
});
```

`funN_rec` passes the function's own `FunRefN` in as the first closure argument so
the body can call itself.

The builder is passed as `&Ctx`, a handle to shared state (`Rc<RefCell<..>>`).
Statements go into the innermost scope open at the moment of the call: a loop
body, a branch, a block. Combinators that run a closure per element (`map`,
`flat_map`, `fold`, …) pass it the `Ctx` to emit through:

```rust
arr.staged_iter().map(|ctx, x| popcount(ctx, x)).sum(ctx) // popcount emits a loop
```

`map` runs its closure inside the consumer's loop body, so the loop lands there.
A `Ctx` kept past the end of its function body panics if used.

### Calling and compiling

- `FunRefN<…, OUT>` is a type-safe handle. `call0`…`call3` (`src/func_impl.rs`)
  build call expressions; the arities above 3 are reachable through the generic
  call machinery.
- `compiler.compile(expr)` lowers everything: it declares all internal + extern +
  the `__main__` function, then defines each one by walking the stored bodies,
  finalizes the JIT module, and returns `Compiled<OUT>`.
- `Compiled::run()` executes a nullary computation and returns its value.
- `Compiled::as_fn()` returns a **`CompiledFn`** — a typed, owner-checked callable
  you invoke with `.call(args)` as many times as you like. It owns an internal
  `Arc` lease on the frozen executable, so it can be cloned into worker threads and
  the executable memory can't be freed while a callable exists. Its argument /
  return types are the `RuntimeParam` / `RuntimeResult` types from
  [§3](#3-the-type-system). When a foreign API requires a bare pointer without the lease,
  `unsafe { Compiled::as_fn_unchecked() }` hands out the raw `extern "C"` entry
  point under a uniform **by-pointer** convention (each argument as `*const`, the
  result written through an out-`*mut`) — and you then owe the "keep `Compiled`
  or an owning `CompiledFn` lease alive" contract yourself.

### `Compiled` owns the JIT module

`Compiled<T>` holds the `JITModule`; dropping it frees the executable memory, so
keep it alive as long as you hold function pointers into it.

## 7. Control flow

`src/control.rs`:

- **`IfThenElse`** — a value-producing conditional. It creates `then`/`else`/`merge`
  blocks and adds a **block parameter** to `merge` (a phi node) that both branches
  jump to with their value. Both branches must have the same `Out = T`.
- **`IfThen`** — one-sided, side effects only, `Out = UnitType`.
- **`While`** — pre-checked loop, `Out = UnitType`. Note the sealing dance: the
  loop header is sealed *after* the back-edge is emitted (it has two predecessors).
- **`Not`** — boolean negation via `icmp_imm eq 0`.

The `Ctx` methods `if_then`/`if_then_else`/`while_loop`/`break_loop` are the
imperative mirrors of these and are usually what you reach for.

> **SSA note:** `rust-lms` leans on Cranelift's `FunctionBuilder` variable/SSA
> construction. Mutable locals are Cranelift `Variable`s (`declare_var`/`def_var`/
> `use_var`); the only hand-written phi is the `IfThenElse` merge block parameter.
> Get the block *seal* order right or Cranelift will panic.

---

## 8. Memory: references, slices, and structs

### References & pointers — `src/refer.rs`

Four pointer flavors, all i64 at the IR level, distinguished by type tags so the
*runtime* type and mutability are tracked:

| Staged type | Runtime | Tag |
|-------------|---------|-----|
| `SRef<T>`        | `&T`       | `RustRef` |
| `SRefMut<T>`     | `&mut T`   | `RustRef` |
| `SPtr<T>`        | `*const T` | `RustPtr` |
| `SMutPtr<T>`     | `*mut T`   | `RustPtr` |

Operations through a reference are safe: `load_ref`/`load_ref_mut` read, `store_ref`
writes (it only accepts `SRefMut`), and field access goes through typed projections.
Through a raw pointer they are `unsafe fn`s whose `# Safety` says what the caller
proves: `load`/`load_mut`/`store`, `array_index`, `read_unaligned`/`write_unaligned`,
`copy_bytes`, `ptr_cast_aligned`(`_mut`) and `ptr_as_ref` (raw → reference). Making a
pointer is safe: `ptr_offset`(`_mut`) (scaled arithmetic), `ptr_cast` (to a type of
no stricter alignment, so a staged pointer is aligned by construction), `ptr_is_null`,
`ptr_eq`, and the reinterprets `ref_as_const` / `ref_as_ptr` / `ref_mut_as_ptr`.

### Slices — `src/slice.rs`

`Slice<T>` is a DST marker that **never** implements `StagedType` on its own —
exactly like `[T]` in Rust, it must sit behind a reference: `SRef<Slice<T>>`
(`&[T]`) or `SRefMut<Slice<T>>` (`&mut [T]`). These are **16-byte fat pointers**
`(ptr, len)`.

Within the staged graph a slice's `codegen` value is `Value::Leaves([ptr, len])`:
both stay in registers through variables, sub-slicing and slice ops, and the pair is
written as a `(ptr, len)` descriptor only where it crosses a function or extern
boundary (the *only* code that knows the layout is `CompilationContext::
slice_data_ptr` / `slice_len`).

The `SliceType` trait unifies `&[T]` and `&mut [T]` so a *single* op impl serves
both, with mutability carried in the associated `ElemRef`. Sub-slices keep the
type, so **slices are closed under sub-slicing**: a sub-slice of a `&mut [T]` is
still a `&mut [T]`.

Every public way to reach an element is safe. Pick by access pattern:

- **Sequential:** `staged_iter()` with the iterator combinators of §10, or the
  in-place terminals `map_in_place`/`fill` on a `&mut` slice.
- **Random, with a check you already made:** `with_indices(ctx, |ctx, xs| ..)`
  hands out a branded view whose indices (`Idx<'s, '_>`) come only from a loop over
  its indices or one `check`; `xs.get(i)`/`xs.set(i, v)` then emit no bounds check
  and need no `unsafe` (`src/index.rs`).
- **Random, one off:** `at(i)` and `range(start, end)` trap out of bounds, as Rust's
  `xs[i]` and `&xs[start..end]` panic; `range` returns a slice of the same kind,
  which then iterates with no check but its own end. `get_or(i, default)`,
  `set(i, v)` (returns whether it wrote) and `get_range(start, end)` (a `StagedOpt`
  sub-slice) hand the failure to the caller instead; also `partition_point`.
- **Random, in bounds by construction:** `unsafe` `get_unchecked`,
  `subslice_unchecked`, … (`UncheckedSliceOps`), with a `// SAFETY:` naming the
  invariant: a CSR offset array, validated when it was built, bounds `offsets[n]`
  for each node and `targets[start..end]` for its edges.

The safe ops above are built on the unchecked ones. A raw descriptor (`RawSlice`,
from `FfiSlice` or a `(ptr, len)` an extern returned) is promoted to a slice with
`unsafe assume_shared()` / `assume_unique()`, the one place its caller vouches for
the memory.

### Structs — `src/struct.rs` + `#[derive(StagedType)]`

`#[derive(StagedType)]` on a `#[repr(C)] Copy` struct (in `rust-lms-derive`)
generates a `…Type` module of field tokens (each implementing `Field` with an
`offset_of!`-computed `OFFSET`), the `StagedType` layout impl, and a `CopyType` impl
gated on all fields being `CopyType`. Field access is split across four traits so
the *type* decides what's legal:

- `CopyFieldAccess::get` — load a Copy field (any struct-like input).
- `RefFieldAccess::get_ref` — `&field` (pointer inputs only; preserves lifetime).
- `MutRefFieldAccess::get_ref_mut` — `&mut field` (mutable pointer inputs only).
- `OwnedFieldAccess::field`/`get_ptr` — navigate/raw-pointer into by-value
  aggregate expressions; **no** `get_ref` (it could dangle into a stack slot).

For *writing* fields there are three free functions: `load_field_mut` (read a Copy
field through a unique `&mut`), `field_mut` (a mutable handle to one field, to
`store` into), and **`split_fields_mut`** — split one `&mut struct` into *two
statically-disjoint* field references at once. Asking for the same field twice is a
**compile error**: the derive only emits a disjointness witness for distinct
fields, so overlapping `&mut`s can't be expressed.

**Borrowed structs.** A struct with exactly one lifetime (`Graph<'a>` holding
`&'a [u64]` fields staged as `SRef<Slice<u64>>`) works the way `&[T]` and its marker
`Slice<T>` do: the struct is never a staged type itself. The derive generates a
lifetime-free, uninhabited marker `GraphStaged` for kernels (`Var<GraphStaged>`;
field tokens have `Parent = GraphStaged`) whose `RuntimeValue` is a hidden raw twin
with no constructor. `RuntimeParam::Arg<'call>` and `RuntimeResult::Output<'call>`
are `Graph<'call>`, so each call borrow-checks its own data and a result cannot
outlive it. Three rules keep this sound:

- The marker must never stand for `'static` data. So `#[extern_fn]` requires a
  by-value struct parameter or result to be its staged type's `RuntimeValue`,
  which the marker is not: host code cannot receive the struct and keep it.
- The raw twin cannot be built, so `SRef`/`SRefMut<GraphStaged>` parameters can't
  be fed from safe code. A kernel therefore cannot write a per-call slice into a
  host `&'static [u64]`.
- For the same reason, a struct *without* a lifetime cannot hold `&'static [E]`.

Only by-value passing is per-call. Wrapped uses (`SRef<…>`, slices of structs,
`COption<…>`) go through the blanket impls, which still require `'static`.

---

## 9. The ABI: how values cross the boundary

Generated functions use one private ABI on every supported target:

```text
unsafe extern "C" fn(arg0: *const u8, ..., output: *mut u8)
```

Each logical argument is a pointer to its exact, aligned runtime storage. The
caller spills scalars to a stack slot and passes aggregate storage directly. The
callee loads scalars; aggregate values continue to use their storage pointer.
Every result is written to caller-owned output storage: scalars use one typed
store, aggregates use one exact-size copy, and unit writes nothing. Generated
functions have no Cranelift return values.

`Compiled::call` / `CompiledFn::call` create those input slots from the typed
`RuntimeParam` values and use `MaybeUninit<RuntimeResult::Output>` for the output.
The safe API therefore retains normal Rust value/reference semantics without
transmuting the code address to a platform-native aggregate signature. A `&[T]`
argument is passed as Rust lays it out, which Rust does not promise to be
`(ptr, len)`; `Compiler::compile` checks that it is, and panics otherwise.

`#[extern_fn]` generates a Rust-compiled storage-pointer thunk. The thunk reads
the typed arguments, calls the real `extern "C"` function normally, and writes
the result to output storage. Rust therefore owns System V, Windows, Apple
AArch64, homogeneous-float, aligned, and indirect aggregate classification;
Cranelift only sees pointer-sized values. `as_fn_unchecked` exposes this raw
storage-pointer signature, not the original typed Rust signature.

### Set `RUST_LMS_DEBUG_IR=1` to see the generated IR

```bash
RUST_LMS_DEBUG_IR=1 cargo test -p rust-lms test_while_loop_factorial -- --nocapture
```

prints each function's Cranelift IR (including `__main__`) as rust-lms built it, before
Cranelift optimises it — the first thing to reach for when codegen looks wrong.
`RUST_LMS_DEBUG_IR_OPT=1` prints the same functions after optimisation: what actually
runs, and whether Cranelift removed what we expected it to. Set both to compare. (On the
LLVM backend they print the MLIR before and after lowering to the LLVM dialect; LLVM's own
optimised IR is not exposed by the execution engine.)

---

## 10. Staged iterators

`src/iter/` is a **push-based**, fully-fused iterator framework. There is no
runtime iterator object: a `StagedIterator` emits an imperative loop, and the
consumer closure runs **once at staging time** to build the loop body.

```rust
let total = slice.staged_iter()
    .filter(move |x| gt(x, 0.0f64))
    .map(move |_, x| x * x)
    .sum(ctx);                    // -> Var<f64>
```

- **Sources:** `SliceIter` (from `arr.staged_iter()`), `RangeIter`/`RangeStep`
  (`range(lo, hi)`, `range_step(lo, hi, step)`). Sources that know their length
  implement `IndexedStagedIterator`/`IndexedSource`, which unlocks `zip`.
- **Combinators** wrap the consumer before handing it upstream — they introduce
  `if_then`s, never new loops: `map`, `filter`, `filter_map`, `scan` (stateful),
  `take_while`, `skip_while`, `zip`. A `zip` of two random-access sides (slices,
  lent slices, ranges) shares one counter, and its item is a *deferred* variable: each
  use emits only the fields it reads, where it reads them
  (`CompilationContext::defer_var`; `LoadField` asks for its field alone). A filter
  on one side therefore loads the other only for the items that pass, the loop a
  hand-written zip would be. The item is in scope for its step only, like any
  variable, and cannot be assigned (bind a copy with `ctx.var`).
- **Terminals** drive `for_each`: eager reductions `sum`/`count`/`min`/`max`/`fold`,
  the branchless `sum_if`/`count_if` (predicated add via `select` instead of a
  data-dependent branch — keeps the loop vectorizable), and the short-circuiting
  `any`/`all`/`position`/`find_map` (which `break_loop` out of the source's single
  loop — safe because combinators add no loops of their own).

> **Design principle:** prefer branchless terminals in hot loops. `count_if`/
> `sum_if` emit a cmov per element; `filter(...).count()` emits a branch. Both are
> correct; the former stays SIMD-friendly.

See `docs/loop_unrolling_design.md` and `docs/staged_iterator_api.md` for the
design rationale and the roadmap toward unrolling/SIMD.

---

## 11. Staging-time optionals vs FFI optionals

Two distinct "maybe a value" tools — do not confuse them:

- **`StagedOpt`** (`src/staged_opt.rs`) is **not** a `StagedType` and never
  materializes: no discriminant, no memory. You *eliminate* it with `eliminate(ctx,
  on_some, on_none)`, which emits a branch and binds the payload in a register only
  inside the `Some` arm. `cond.then_some(value)` is the workhorse constructor;
  `s_some`/`s_none` are the static (branchless) ones. This is what powers fused
  `filter_map`/`find_map` — the `Some`/`None` becomes *control flow*.
- **`COption<T>`** (`src/option.rs`) is a real `#[repr(C, u64)]` value with a
  discriminant in memory — use it when an optional must be **stored**, returned
  across a function boundary, or passed via FFI. `OptRefType`/`OptMutRefType` are
  niche-optimized (`null` = `None`) single-i64 reference options.

Rule of thumb: control flow inside a body → `StagedOpt`; a value that must exist in
memory or cross FFI → `COption`.

---

## 12. FFI: calling back into Rust

`src/ffi.rs` + `#[extern_fn]` (in `rust-lms-derive`) let JIT code call ordinary
Rust functions:

```rust
#[extern_fn]
fn sum_array(data: &[i64]) -> i64 {
    data.iter().sum()
}

let f = compiler.extern_fn::<SumArrayExtern>();          // ExternRef
let r = call_extern1(f, slice_arg);                      // safe
```

The target is a plain Rust `fn` (`extern "C"` is accepted but not needed: the
generated thunk is the C-ABI entry). `#[extern_fn]` generates a `…Extern` zero-sized
type implementing the `ExternFn` trait, plus the storage-pointer thunk described in
§9. The trait carries the complete staged argument and result types.
`compiler.extern_fn::<S>()` registers the thunk with the JIT and returns a typed
`ExternRef`. A `&[T]`/`&mut [T]` parameter arrives as a real slice, rebuilt from the
kernel's `(ptr, len)`; a `&mut` one is reborrowed for each call.

**Safe vs unchecked calls.** `#[extern_fn]` on a *safe* fn also derives
`SafeExternFn`, and the `call_externN` constructors *require* it — so calling a safe
extern is itself safe. An `unsafe fn` target does **not** implement `SafeExternFn`
and must go through the `call_externN_unchecked` constructors — themselves `unsafe
fn`s — where you take on the target's contract.

**Borrowed results lend.** A fn whose result borrows from its reference arguments
(`&T`, `&mut T`, `&[T]`, `Option<&T>`, `Option<&mut T>`) is a `LendingExternFn`:
`ctx.lend1`/`lend2` call it and hand the body a handle (`Lent`, `LentMut`,
`LentSlice`, `LentOpt`, `LentOptMut`) that cannot outlive the next use of its owner
— the borrow checker enforces it at stage 0 (`src/lend.rs`). `lent_slice_iter1/2`
iterate a lent slice the same way.

**Host scratch & pools.** Two host-memory helpers round this out: `stack_array::<T>(n)`
gives the kernel a runtime-writable scratch slot on its own frame (typed writes,
freed with the frame), and `BytesPool` is a host-owned, append-only byte arena the
kernel grows through the `pool_append` extern — the pattern for interned strings /
buffers that must outlive a single kernel call. (Both are the substrate `rust-lms-std`
and the SQL engine build growable state on.)

**Byte views are valid by construction.** A `ByteView<K>` (`Str`, `Bin`) is an Arrow
view plus the buffer table it indexes, and its long view always names bytes inside
that table, so reading its bytes checks nothing. Each source establishes it once: host
constructors (`RawByteView::in_table`) check, Arrow checked every view when the array
was built (arrow-lms reads rows as-is), a pool's own views are its own
(`StagedPool::own_value`), and a view of unknown origin is checked where it becomes a
value (`ByteView::from_parts(ctx, view, table)`, `StagedPool::value`), trapping if it
is outside. A `ChainedTable` owns its pool: an entry's `PoolView<K>` field is written
only by `Entry::set_view` and read by `Entry::view`, so a stored key compares with no
check (stage the table `.with_pool(ctx, new_block)`).

---

## 13. A worked example, end to end

```rust
use rust_lms::prelude::*;

let mut compiler = Compiler::new();

// sum of squares of the positive elements of a slice
let f = compiler.fun1("sum_pos_sq", |ctx, arr: Var<SRef<Slice<f64>>>| {
    arr.staged_iter()
       .filter(move |x| gt(x, 0.0f64))
       .map(move |_, x| x * x)
       .sum(ctx)                       // Var<f64>
});

let compiled = compiler.compile(f).expect("compile");
let sum_pos_sq = compiled.as_fn();     // CompiledFn over fn(&[f64]) -> f64

let data = [1.0, -2.0, 3.0, -4.0];
assert_eq!(sum_pos_sq.call(&data[..]), 1.0 + 9.0);
```

What happened: stage 0 built `SliceIter → Filter → Map → sum`, which emitted a
single Cranelift loop that loads each `f64`, branches on `> 0`, squares, and
accumulates; `compile` JIT'd it; `as_fn` returned an owner-borrowing
`CompiledFn`.

---

## 14. Invariants & gotchas for contributors

- **You are emitting code, not interpreting.** Every `Staged::codegen` must leave
  the builder in a valid state (current block terminated appropriately, blocks
  sealed once predecessors are known). Mis-ordered `seal_block` is the #1 cause of
  Cranelift panics.
- **Type bounds are the type system.** When adding an op, put the real constraints
  on the `Staged` impl (`T: Num`, `S::Out: MutSliceType`, …). If invalid stage-1
  code can be expressed, the bound is too loose.
- **Slice layout lives in exactly one place** — `slice_data_ptr`/`slice_len`. Don't
  re-derive ptr/len anywhere else; go through those helpers.
- **`bool` is not `Num`.** Keep booleans on the control-flow/`select` path.
- **Prefer branchless** (`select`, `min`/`max`, `count_if`/`sum_if`) in loop bodies
  when correctness allows — it preserves vectorizability.
- **Safe by default; `unsafe` only in primitives.** Public slice access is checked,
  iterated or branded (§8); unchecked ops are for bounds that hold by construction
  (an offset array). What remains `unsafe`
  in the public API is a short list, each with a `# Safety` section: raw-pointer
  loads, stores and casts (`load`, `store`, `read_unaligned`, `ptr_cast_aligned`,
  `ptr_as_ref`, `copy_bytes`), promoting a raw descriptor (`assume_shared`/
  `assume_unique`), the unchecked slice ops, `call_externN_unchecked` for `unsafe fn`
  targets, and the
  `unsafe` traits a hand-written type takes on (`StagedType`, `CopyType`,
  `ZeroValid`). Use the derive and `#[extern_fn]` instead of writing those impls.
- **Every `unsafe` says why.** The workspace denies `unsafe_op_in_unsafe_fn` and
  clippy's `undocumented_unsafe_blocks` (CI makes it an error): each block and impl
  has a `// SAFETY:` comment. Test and bench files with no `unsafe` of their own
  carry `#![deny(unsafe_code)]`, and `tools/unsafe-budget` holds each crate's count
  of `unsafe` to its ceiling (docs/ref_unsafe.md §6).
- **`Compiled` owns the executable memory.** Safe `as_fn` wrappers borrow it;
  raw pointers from `as_fn_unchecked` must not outlive it.
- **Debug with `RUST_LMS_DEBUG_IR=1`.**

---

## 15. Module map

| Path | Responsibility |
|------|----------------|
| `src/lib.rs` | crate docs, module wiring, `prelude` |
| `src/staged.rs` | `Staged`, `Var`, `Const`, `IntoStaged`, `Assign`, `LetVar`, `CompilationContext`, slice/unit helpers |
| `src/types.rs` | `StagedType`, `ConstantType`, `CopyType`, runtime-boundary traits, type markers |
| `src/num/` | `Num`/`IntNum`/`FloatNum` traits (`traits.rs`); `Add`…`Eq`, `Select`, `min`/`max`, operator sugar (`ops.rs`) |
| `src/control.rs` | `IfThenElse`, `IfThen`, `While`, `Not` |
| `src/func.rs` | `Compiler`, `Ctx`/`VarBuilder`, `fun0..8`(`_rec`), `compile`, `Compiled`, ABI lowering |
| `src/func_impl.rs` | `TypeInfo`, `FunTypeN`/`FunRefN`/`CallN`, `call0..3`, shared call codegen |
| `src/func_def.rs` | `FunDef::make_funN` construction helpers |
| `src/tuple.rs` | `Staged` for tuples (sequencing) |
| `src/refer.rs` | `SRef`/`SRefMut`/`SPtr`/`SMutPtr`, load/store/offset/index |
| `src/slice.rs` | `Slice<T>`, `SliceType`, fat-pointer ops |
| `src/struct.rs` | `Field`, field accessors, the four field-access traits |
| `src/iter/` | push-based staged iterators: sources, combinators, terminals (`traits.rs`) |
| `src/staged_opt.rs` | `StagedOpt`, `When`/`then_some`, `s_some`/`s_none` |
| `src/option.rs` | `COption<T>`, `OptRefType`/`OptMutRefType`, match/unwrap ops |
| `src/ffi.rs` | `ExternFn`/`SafeExternFn`/`LendingExternFn`, `ExternRef`, `call_externN`(`_unchecked`), `FfiSlice`, `RawSlice`, `stack_array` |
| `src/lend.rs` | `lend1`/`lend2` and the lent handles (`Lent`, `LentMut`, `LentSlice`, `LentOpt`, `LentOptMut`), `lent_slice_iter1/2` |
| `src/index.rs` | branded indices: `with_indices`, `Branded`, `Idx` |
| `src/pool.rs` | `BytesPool` + the `bytes_pool_new_block` extern (host-owned append-only arena); `StagedPool`, `PoolOwner` |
| `rust-lms-derive/` | `#[derive(StagedType)]`, `#[extern_fn]` proc macros |
| `rust-lms-std/` | typed staged data structures — growable `SVec` (handle indirection) and packed query records (`RecordLayout`/`DynamicRecord`/`FieldId`) |
| `arrow-lms/` | staged Apache Arrow interop — `FfiArray` column descriptors + validity bitmaps read inside a kernel |
| `sql-gen/` | SQL → JIT engine: datafusion front-end + optimizer → one rust-lms kernel per query (scan/filter/project, `GROUP BY`, strings, streaming, hash joins) |

---

## 16. Where to read next

- **Tests are the spec.** `tests/test_func.rs` (functions & control flow),
  `tests/test_iter.rs`, `tests/test_slices.rs`, `tests/test_structs.rs`,
  `tests/test_extern_fn.rs`, `tests/type_safety.rs`, and the end-to-end showcases
  `tests/programs.rs`, `tests/p99.rs`, `tests/euler.rs` are the best worked examples
  of every feature, in idiomatic modern style.
- `benches/filtered_sum_two_slices.rs` for performance-shaped code.
- `docs/staged_iterator_api.md` and `docs/loop_unrolling_design.md` for the
  iterator design and the unrolling/SIMD roadmap.
- **Built on rust-lms:** `rust-lms-std` (growable `SVec`, packed records) and the
  `sql-gen` engine (its `docs/` cover `group_by.md`, `table_scan.md`, `joins.md`)
  are the largest worked examples of using the library to build a compiler.

---

## 17. Cheat sheet: staged constructs → what they emit

Every row is a stage-0 construct, the runtime type it produces (`Out`), and the
Cranelift it lowers to at stage 1. "no runtime object" means the abstraction is
gone after staging — only the emitted instructions remain.

| Category | Stage-0 construct | Runtime (`Out`) | Emits at stage 1 |
|---|---|---|---|
| **Types** | `i64` / `u64` (`U64Type`) | `i64`/`u64` | `I64` |
| | `i32` / `u32` (`I32Type`/`U32Type`) | `i32`/`u32` | `I32` |
| | `f64` (`F64Type`) | `f64` | `F64` |
| | `bool` (`BoolType`) | `bool` | `I8` |
| | `()` (`UnitType`) | `()` | `I8` unit constant |
| **Values** | `Const::<T>::new(v)` | `T` | `iconst` / `f64const` |
| | `Var<T>` | `T` | a Cranelift SSA variable (`use_var`) |
| | literal `5i64` (`IntoStaged`) | `T` | folded to a `Const` |
| **Arithmetic** | `add`/`sub`/`mul`/`div`/`rem` or `+ - * / %` | `T: Num` | `iadd`/`imul`/`sdiv`/`udiv`/`fdiv`/`srem`… (signed/unsigned/float by `T`) |
| | `bitand`/`bitor`/`bitxor`/`shl`/`shr` | `T: IntNum` | `band`/`bor`/`bxor`/`ishl`/`ushr`/`sshr` |
| | `not(b)` | `bool` | `icmp_imm eq 0` |
| | `select(c,a,b)` | `T` | `select` (branchless cmov) |
| | `min`/`max` | `T` | `icmp`/`fcmp` + `select` (branchless) |
| **Compare** | `lt`/`gt`/`eq` | **`bool`** | `icmp`/`fcmp` (CC picked by `T`) |
| **Cast** | `int_cast::<TO,FROM>` | `TO` | `sextend`/`uextend`/`ireduce` (or no-op) |
| | `int_to_float` | `f64` | `fcvt_from_sint`/`_uint` |
| | `bitcast::<TO,FROM>` | `TO` | same-size reinterpret (`bitcast`/no-op) |
| **Control** | `if_then_else(c,a,b)` | `T` | then/else/merge blocks; merge **block param = phi** |
| | `if_then(c, body)` | `()` | `brif` into a one-sided then/merge |
| | `while_loop(cond, body)` | `()` | header/body/exit blocks + back-edge |
| | `break_loop()` | `()` | `jump` to the innermost loop exit |
| | tuple `(a, b, c)` | last elem's `Out` | run `a`,`b` for effect; yield `c` |
| **Refs / ptrs** | `SRef<T>`/`SRefMut<T>`/`SPtr<T>`/`SMutPtr<T>` | `&T`/`&mut T`/`*const T`/`*mut T` | `I64` |
| | `load`/`load_ref` · `store`/`store_ref` | `T` · `()` | `load` · `store` |
| | `ptr_offset(p,i)` · `array_index(p,i)` | ptr · `T` | scaled `iadd` · `iadd`+`load` |
| | `ptr_is_null(p)` | `bool` | `icmp eq 0` |
| **Slices** | `SRef<Slice<T>>` / `SRefMut<Slice<T>>` | `&[T]` / `&mut [T]` | two registers `(ptr, len)`; a descriptor only at a call boundary |
| | `.len()` · `.get_or(i,d)` · `.set(i,v)` | `u64` · `T` · `bool` | reg/`load @+8` · `icmp`+`load` · `icmp`+`store` |
| | `.at(i)` · `.range(a,b)` | `T` · the same slice type | `icmp`+trap+`load` · two traps, then `(ptr+a, b−a)` |
| | `.with_indices(ctx, \|ctx, s\| ..)`: `s.for_each_index` / `s.check(i)` → `Idx`; `s.get(i)` · `s.set(i,v)` | `T` · `()` | the loop test or one `icmp`, then `load` · `store` with no check (`src/index.rs`) |
| | `.get_range(a,b)` | `StagedOpt` of the same slice type | one branchless range test, then `(ptr+a, b−a)` |
| **Structs** | `#[derive(StagedType)]` struct | the struct | `I64` pointer to exact aggregate storage (§10) |
| | field `get` / `get_ref` / `field_mut` / `store` | `T` / `&field` / — / `()` | `load` / offset / offset / `store` |
| | `split_fields_mut(s, f1, f2)` | two disjoint `&mut` | two field offsets (distinct fields only — else a compile error) |
| **Iterators** | `arr.staged_iter()`, `range(a,b)`, opaque/extern iterators | — | a *source*: `open` → a cursor (no runtime object); see `docs/pull_iter.md` |
| | `.map`/`.filter`/`.filter_map`/`.scan`/`.take_while`/`.skip_while`/`.take`/`.skip`/`.enumerate` | — | wrap the cursor's step — **no new loop** |
| | `.zip`/`.chain`/`.merge_by`/`.flat_map` | — | any iterators; `zip` of indexed sides shares one counter; a consumed `flat_map` is nested loops |
| | `.fold(ctx, init, f)` (and `.sum`/`.count`/`.min`/`.max` on it) | reduced `A` | ONE fused loop, accumulator in a register |
| | `.fold_if(ctx, init, pred, f)` (and `.sum_if`/`.count_if` on it) | reduced `A` | fused loop, branchless `select` update (`f` runs for every element) |
| | `.any`/`.all`/`.position`/`.find_map` | `bool`/…/`StagedOpt` | fused loop + `break_loop` |
| **Optionals** | `StagedOpt` (`then_some`, `s_some`/`s_none`) | — (not a `StagedType`) | control flow only — no memory |
| | `COption<T>` | `#[repr(C, u64)]` value | discriminant + payload in memory |
| **Functions** | `fun0..8`(`_rec`) | — | a Cranelift function |
| | `call0..N(f, args…)` | fn's `OUT` | `call` |
| | `Compiled::as_fn()` | — | a `CompiledFn` (`.call(args)`); `as_fn_unchecked` → raw by-ptr entry |
| **FFI / host** | `#[extern_fn]` + `call_externN` | fn's `Ret` | imported symbol + `call` (safe iff `SafeExternFn`) |
| | an extern's `&[T]` / `&mut [T]` parameter | a real slice in the target | the thunk rebuilds it from the kernel's `(ptr, len)` |
| | `ctx.lend1`/`lend2` of a borrowing extern | `Lent`/`LentSlice`/`LentOpt`/… | a call; the handle's lifetime ends at the owner's next use |
| | `stack_array::<T>(n)` · `BytesPool`/`pool_append` | `SMutPtr<T>` · — | a `stack_slot` addr · host arena grown via an extern |
