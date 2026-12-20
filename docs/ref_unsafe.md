# Refactoring `unsafe` out of dio

Status: plan, 2026-12-15. Scope: `rust-lms`, `rust-lms-derive`, `rust-lms-std`,
`arrow-lms` (sql-gen and mlir-spike are out of scope).

The complaint is "dio has 1000+ uses of `unsafe`". The count is real, but it is
mostly not where the risk is. This document:

1. measures where the `unsafe` comes from,
2. states the guarantees rust-lms means to give, and which ones the type system
   already enforces,
3. lists the APIs that are **safe today but can cause UB** (these come first, whatever
   the count),
4. sets the design rules that replace most of the `unsafe`,
5. breaks the work into milestones, each with its exit criteria.

The design decisions in §4 were settled with the project owner:

- `Staged` becomes safe through a **typed `Value<T>`**.
- Unchecked indexing is replaced by **iterators plus branded indices**.
- Host state reaches kernels as **typed per-call parameters**.
- Pointers are **aligned by construction**.

---

## 1. Where the `unsafe` is

Counts are of lines matching `\bunsafe\b` in `*.rs`. These include doc comments and
`#[unsafe(no_mangle)]`.

| crate | src | tests + benches |
|---|---:|---:|
| rust-lms | 513 | 253 |
| rust-lms-std | 82 | 76 |
| arrow-lms | 61 | 31 |
| rust-lms-derive | 21 | — |
| **total** | **677** | **360** (1037 overall) |

By syntactic kind (workspace, excluding sql-gen):

| kind | count | what drives it |
|---|---:|---|
| `unsafe { … }` blocks | ~548 | calls to the `unsafe fn`s below, mostly in tests |
| `unsafe impl` | 257 | `Staged` (109), `StagedType` (35), `CopyType`/`RuntimeParam`/`RuntimeResult`/`ConstantType` (66), `UncheckedExternArg` (12), auto traits |
| `unsafe fn` | 111 | raw pointer ops, `*_unchecked` indexing, `new` of things that bake host addresses |
| `unsafe extern` / `#[unsafe(no_mangle)]` | 79 | `#[extern_fn]` targets; the `no_mangle` is vestigial |
| `unsafe trait` | 15 | see §2 |

Sorted by **cause** rather than syntax, the picture is:

| cause | approx. | is it real risk? |
|---|---:|---|
| **Gate-only.** `unsafe impl Staged` (and similar) whose `codegen` only composes children. It is unsafe because `CompilationContext` lets *any* `codegen` emit raw `load`/`store`/`addr_to_ptr`, and `Deref`s to the backend. | ~200 | no: the risk is in ~15 primitives, not in the 109 impls |
| **Unchecked indexing in callers.** `get_unchecked`/`set_unchecked`/`subslice_unchecked`/`next_at`/`get_at`/`value_unchecked`/`is_valid`/`SVec::get/set`, almost always inside a hand-written `while_loop(lt(i, n))`. | ~180 | yes, but the bound is usually provable by construction (an iterator) |
| **Baked host addresses.** `SVec::new`, `StagedTable::new`, `StagedRun::new`, `StagedPool::new`, `ByteLiterals::constant`, `OpaqueIterFns::iter`, `start_borrowed`, `emplace_iter`, `SchemaBatch::new`. | ~110 | yes: these are liveness/exclusivity claims about *future* calls that the kernel author cannot see |
| **FFI ceremony.** `#[unsafe(no_mangle)] extern "C"` on `#[extern_fn]` targets, `call_externN_unchecked` where the target is already `SafeExternFn`, `FatSlice::as_slice`. | ~60 | mostly no: the macro's thunk already holds the one unsafe call |
| **Byte offset + cast.** Record/table/svec/arrow-downcast reach fields by `ptr_offset(base, bytes)` + `ptr_cast`. | ~40 | yes: this is also where alignment stops being guaranteed |
| **Inherent.** JIT entry transmutes, the `extern_fn` thunk, `slice_from_raw_parts`, allocators, `Send`/`Sync` for executable memory. | ~60 | yes, and it stays |

## 2. The guarantees we want, and where they stand

| # | guarantee | today |
|---|---|---|
| G1 | A staged value's Rust type is its staged type (`Var<SRef<T>>` really holds a valid `&T`). | Enforced only by `unsafe trait Staged`. Any impl may claim any `Out`. **Broken by `zeroed::<SRef<T>>()`** (H1). |
| G2 | Slices are always `(ptr, len)`, never a bare pointer. | Holds for `Slice<T>`, `FfiSlice`, `FatSlice`. **Broken by** the byte-view buffer table (`*const ByteBuffer`, no length), `TableHead.chunks`/`dir`, the `str_index_find` `*mut u64` "pair", and `SPtr<ByteBuffer>` in group_count. |
| G3 | A typed pointer is always aligned for its pointee. | All `read/write_unaligned` go through `SPtr<u8>` (good). **Broken by** the safe `ptr_cast`, which can produce `SPtr<u64>` from any `SPtr<u8>`, and by byte offset + cast in record/table/svec. `const_ptr` does not check its baked address. |
| G4 | Safe staged code cannot read out of bounds. | Holds for `get_or`/`set`/`get_range`/iterators. **Broken by** `Rev`/indexed `Zip` re-evaluating the source (H6). |
| G5 | Memory a kernel reads outlives the call; memory it writes is exclusive. | Holds for kernel parameters (`RuntimeParam::Arg<'call>`). **Broken by** lifetime-free `Copy` descriptors and baked addresses (H7, H8, H9). |
| G6 | Generated code has no UB on any backend. | Cranelift traps on division by zero and masks shift amounts. **The LLVM/MLIR backend emits `arith.divsi`/`divui`/`shli`/`shrsi`/`shrui` directly**, so division by zero and over-wide shifts are UB from the safe `Div`/`Rem`/`Shl`/`Shr` (H2). |
| G7 | Resources opened by staged code are released exactly once. | **Broken by** `Close: Clone` plus a public `open`/`next`/`close` (H5). |

Already enforced by types, so no `unsafe` is needed:

- trusted vs raw slices (`TrustedSliceType`/`RawSliceType`, sealed);
- mutability of slices (`MutSliceType`);
- staged-time lifetime brands on labels (`Label<'_>`, `Again<'_>`);
- field tokens (`Field`, `DisjointField`) generated only by the derive;
- `SafeExternFn` vs `ExternFn`;
- `#[derive(StagedType)]`'s `LAYOUT_VALID` checks.

The derive is the right home for the layout `unsafe`: user input writes none of it.

## 3. Soundness holes: safe APIs that can cause UB today

Each of these needs a regression test (a `compile_fail` doctest or a Miri/ASan-style
runtime test) before it is fixed. Every one has been checked against the code.

| id | hole | misuse, with no `unsafe` | fix (milestone) |
|---|---|---|---|
| H1 | `label::zeroed::<T>()` is safe for every `T` (label.rs:112). | `fun0(\|_\| zeroed::<SRef<Opaque<i64>>>())` returns a null `&i64` to the host. With the derive's public field tokens, a zeroed `RawVec` can then be fed to the safe `pub fn svec_grow` → `realloc` of a wild pointer. | Bound `zeroed` on a sealed `ZeroValid` (ints, floats, bool, raw pointers, derived structs of those). Make `svec_grow` crate-private (M0) |
| H2 | LLVM backend: `Div`/`Rem` by zero, `INT_MIN / -1`, and shifts ≥ bit width are UB (llvm/backend.rs:467–558). | `a / b` with `b = 0` at run time. | Match Cranelift's semantics in the LLVM lowering: mask the shift amount; branch to `llvm.trap` on a zero divisor and on `MIN/-1` (M0) |
| H3 | `FatSlice`'s fields are `pub` while `pub extern "C" fn utf8_len(FatSlice<u8>)` is safe (ffi.rs:55, byte_view.rs:679). | `utf8_len(FatSlice { ptr: 8 as _, len: 1 << 30 })`. | Make the fields private (construction via `From<&[T]>`). Delete the redundant `from_raw_parts` (M0) |
| H4 | `#[extern_fn]` marks fns taking explicit `'static` references as `SafeExternFn` (derive lib.rs:807–838). | `fn stash(x: &'static i64)` stores a per-call `&i64` that dangles after `call`. | Reject any named lifetime in an `#[extern_fn]` signature (M0) |
| H5 | `Close: Clone` and the pull protocol (`open`/`next`/`close`) are public. `DropHandle`, `SlotVars` and `ChunkedClose` free on every `close` (traits.rs:185, opaque.rs:244, 809; chunked.rs ~470). | `let (x, cl) = c.next(ctx, done); cl.clone().close(ctx); cl.close(ctx);` is a double free. A close inside the loop is a use after free. `ReusedOpaqueIterFns::iter*` needs no `unsafe` to reach this. | Seal the pull protocol (crate-private `open`/`Cursor`/`Close`; consumers only), drop `Clone` from `Close`, and make the generated drops idempotent (set `finished = 1` / null the slot) (M0) |
| H6 | `Rev` and indexed `Zip` bind `count()` once but re-evaluate the source expression on every `get_at` (rev.rs:45/73, zip.rs:186). | `let s = ctx.var(long); s.staged_iter().rev().for_each(ctx, \|ctx,_\| ctx.store(s, short));` reads `short` past its end. | `bind_lt` the source once in `open` (as `SliceIter::open` already does). `get_at` takes a bound handle (M0) |
| H7 | Arrow descriptors (`FfiPrimArray`, `FfiBoolArray`, `FfiBitmap`, `FfiBatch`, `FfiArray`) are safe to build, `Copy` and lifetime-free, but the staged reads trust them (array.rs:157, validity.rs:84). | `let d = FfiPrimArray::new(&Int32Array::from(vec![1,2,3])); k.call(&d);`: the array has already been dropped. | Descriptors borrow their data (`Described<'a, T>`), are non-`Copy`, and have no by-value `RuntimeParam`/`RuntimeResult` (M4) |
| H8 | `ByteView<K>` crosses the kernel boundary as a lifetime-free `RawByteView`, and can be baked as a `Const` (byte_view.rs:266–276). | Return a row's `Str` from kernel A, drop the batch, pass it to kernel B's safe `bytes_eq`. | `RawByteView<'call>` for `Arg`/`Output`. `Const` only for `'static` / executable-owned literals (M4) |
| H9 | `RecordLayout` is `Copy` and keeps growing after `stack_record` sized a slot. `DynamicRecord` keeps only the layout id (record.rs:78/152/252). | `let r = l.stack_record(ctx); let c = l.field::<u128>(); …; r.set(ctx, c, v)` writes past the slot. | Freeze layouts (`LayoutBuilder::finish() -> Layout`, non-`Copy`). Records carry their size. The brand becomes `u64` (M0) |
| H10 | Record fields accept reference types (`SRef<T>`, `SRef<Slice<T>>`, `BorrowedSlice`), but stack records and table entries start zeroed. A host-owned table can also keep a per-call reference. | `l.field::<SRef<i64>>()` then `load_ref(r.get(ctx, f))` on a fresh record dereferences null. | Record fields bounded on a plain-data trait (`ZeroValid` from H1) (M0) |
| H11 | `StagedTable::for_each` loads `chunks` once, but a nested `find_or_insert` can reallocate the chunk `Vec` (table.rs:558, 273). Needs one `unsafe StagedTable::new`, but the contract does not forbid it. | Insert ≥ 256 keys from inside `for_each`. | Chunk directory that never moves (`Vec<Box<[u128]>>` behind a fixed-capacity directory), or reload per iteration (M0); `&mut` exclusivity in M4 |
| H12 | A `Var` bound inside a branch, loop body or labelled block can be kept (in an outer Rust variable) and used after it. On a path that skipped its definition the backend variable reads as zero. Found during M3. | `ctx.if_then(flag, \|ctx\| kept = Some(ctx.bind(r)))`, then `load_ref(kept.unwrap())` with `flag` false dereferences null. | Codegen forgets the variables a scope first defined when it ends, so a later use is a staging panic; `flat_map` hoists its inner cursor's state with a crate-private `unsafe` marker. **Fixed** (M3, aa1f703) |
| H13 | The safe `load_ref`/`store_ref` read and write any `StagedType` by value, `Opaque<T>` included (8 bytes, whatever `T` is). Found during M4. | With two parameters `a: SRefMut<Opaque<Vec<u8>>>`, `b: SRef<Opaque<Vec<u8>>>`, `store_ref(a, load_ref(b))` copies `b`'s first word over `a`'s: two `Vec`s share a buffer, a double free. | By-value loads and stores (and `MutField::store`) require `CopyType`. The derive no longer needs the struct to be `Copy` for `StagedType` and field access; `CopyType`, `RuntimeParam`, `RuntimeResult` and `ZeroValid` still do. **Fixed** (M4) |
| H14 | `IntoExternArg::into_extern_arg` was public: the conversion that turns `&mut Var<SRefMut<T>>` into a one-call argument could be called and bound outside a call. Found during M4. | `let r = ctx.bind((&mut v).into_extern_arg())` gives a `Copy` `Var<SRef<T>>` while `v` stays usable: `call_extern2(f, r, &mut v)` hands an extern `&T` and `&mut T` to the same value. | The conversion takes a token only rust-lms can make, so only a staged call converts. **Fixed** (M4) |

Further latent issues (not UB on their own, but fix them while you're there):

- `ptr_offset_const` silently truncates an `i64` byte offset to `i32` in the LLVM backend (`offset_ptr_const(ptr, bytes as i32)`).
- `LAYOUT_SEQ` is a `u32` and can wrap.
- `SchemaBatch::new`'s contract can't distinguish a checked `PreparedFfiBatch` from an unchecked one.

## 4. Design rules

These rules are what every milestone implements. They are written so that a reviewer can
check a diff against them.

### R1. `Staged` is a safe trait; values are typed

```rust
pub trait Staged {                       // no longer `unsafe`
    type Out: StagedType;
    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out>;
}
```

- **Affinity (decided in M2).** A safe trait must not be able to duplicate a unique
  capability: an `Rc`-shared `SRefMut` expression whose `codegen(&self)` ran twice would
  yield two `&mut` to one place. So `codegen` takes `self`, and `Value<T>` is neither
  `Copy` nor `Clone` (`#[must_use]`). `Var<T>` stays `Copy` for `CopyType` `T`
  (scalars, pointers, shared slices); len-then-mutate on a unique slice goes through
  `reborrow()`. The erased form is `Box<dyn DynStaged<O>>` (`codegen_boxed(self: Box<Self>)`).

- `Value<T>` wraps today's `Value` (scalar or leaves) with a `PhantomData<T>`. Code
  outside rust-lms cannot build a `Value<T>` from a raw `ValueId`.
- The context exposes **safe** typed constructors only where every bit pattern is valid:
  - `iconst::<T: Int>`, `fconst`, arithmetic, `icmp`, `select`, the scalar casts;
  - plus "pass-through" (a child's `Value<T>` is reused as is).
- These become `unsafe fn` on the context (or `pub(crate)`):
  - `load*`, `store*`, `copy_nonoverlapping`, `addr_to_ptr`, `null_ptr`, `stack_addr`;
  - `call_indirect`, `func_addr`;
  - `Value::<T>::from_raw(ValueId)`.
- `impl Deref<Target = dyn Backend> for CompilationContext` is removed.
- Result: a combinator that only composes children is a **safe impl**. The `unsafe`
  lives in the ~15 primitives that load, store, call, or mint a pointer, and each of
  those carries one `// SAFETY:` argument.
- `StagedType`, `CopyType`, `RuntimeParam`, `RuntimeResult`, `ConstantType` stay `unsafe`
  traits, because they really are layout claims.
  - Outside rust-lms they are implemented **only by the derive**.
  - The derive gains `#[staged(transparent = Inner)]` (for `ByteView<K>`,
    `FfiByteViewArray<K>`) and `repr(C, u8)` enum support (for `FfiArray`), so that
    nothing outside the core hand-writes them.
  - `ConstantType` and `UncheckedExternArg` become sealed.

### R2. Slices are `(ptr, len)`, everywhere

- Any buffer a kernel indexes is an `SRef<Slice<T>>`/`SRefMut<Slice<T>>`, or an
  `FfiSlice<T>` field promoted through **one** audited function:
  `fn trusted<T>(d: SRef<FfiSlice<T>>) -> SRef<Slice<T>>`.
- The byte-view buffer table becomes a slice. Its length fits in `RawByteView`'s
  existing padding, so the size stays at 32 bytes. `long_data` checks `buf_idx < len` and
  `offset + len <= buffer.len` (2 compares, long strings only).
- `TableHead.chunks`/`dir`, `str_index_find`'s `*mut u64` pair, and group_count's
  `SPtr<ByteBuffer>` become slices or typed structs.

### R3. Pointers are aligned by construction

- `ptr_cast::<T, U>` is safe only when `align_of::<T>() <= align_of::<U>()`. That is a
  `const` assertion, so an over-aligning cast does not compile. The over-aligning form
  is an `unsafe fn ptr_cast_aligned` whose contract is "the address is aligned for `T`".
- `const_ptr`/`const_mut_ptr` `assert!` that the baked address is aligned. It is known
  at stage 0, so this costs nothing at run time.
- Fields and elements are reached only by **typed projection**:
  - `field_addr(base, Field)` for a field;
  - element indexing on a slice for an element;
  - a per-variant `Field` token for an enum payload (`FfiArray::downcast`).
  - Never `ptr_offset(bytes)` + `ptr_cast`. Dynamic records (`RecordLayout`) carry the
    offset in a `FieldId<T>` whose constructor aligns it.
- `ptr_offset`/`ptr_offset_mut` become **safe**. They lower to wrapping arithmetic (a
  Cranelift `iadd`; a non-`inbounds` GEP in LLVM), exactly like
  `<*const T>::wrapping_add`. Only the dereference (`load`, `store`, `ptr_as_ref`) is
  unsafe. Element stride is `size_of::<T>()`, so an aligned base stays aligned.
- Unaligned access exists only as `read_unaligned`/`write_unaligned` through `SPtr<u8>`,
  as today.

### R4. No public unchecked indexing; iterators and branded indices instead

- Public access to a slice is one of these:
  - iterators: `staged_iter`, `zip`, `enumerate`, `rev`, and a new **`iter_mut`**, which
    writes back through a `Var<SRefMut<T>>` per element, and replaces `map_in_place`/`fill`
    loops and `out.set_unchecked(i, …)`;
  - checked `get_or`/`set`/`get_range`;
  - a **branded index**:
    ```rust
    slice.with_indices(ctx, |ctx, s: Branded<'s, _>, idx: Indices<'s>| { … })
    // `Idx<'s>` values come only from `idx` (a range over s.len()), `s.split_at`, or a
    // checked `s.check(i) -> StagedOpt<Idx<'s>>`; `s.get(i: Idx<'s>)` emits no check.
    ```
    The `'s` brand is invariant and fresh per closure, like `Label<'_>`. Because staged
    slices are lifetime-free, the brand is the only way to link an index to "its" slice.
- `get_unchecked`, `set_unchecked`, `swap_unchecked`, `subslice_unchecked`,
  `get_ref_unchecked`, `get_ptr_unchecked`, `Cursor::next_at` and
  `IndexedSource::get_at` become `pub(crate)`. The iterator combinators that use them
  live in the crate.
- **Amended in M6.** The unchecked ops are public again, as `unsafe` methods of
  `UncheckedSliceOps`, beside two trapping accessors, `at(i)` and `range(start, end)`
  (Rust's `xs[i]` and `&xs[start..end]`). Some bounds hold by construction and no
  iterator or brand can express them: a CSR offset array, validated when it was built,
  bounds `offsets[n]` and `targets[start..end]` for every node. Without the unchecked
  ops, code had to fake a sub-slice with `range(start, end).zip(targets.skip(start))`
  and pay for it (see M6, benchmarks). The rule stays: no loop of unchecked reads where
  an iterator, `range` or a brand does; each unchecked call names its invariant.
- Arrow arrays expose `rows()`, `valid_rows()` (built on `Bitmap::set_in`) and
  `get(i) -> StagedOpt`. `value_unchecked`/`is_valid`/`bit` become private.
- Host-side Rust follows the same rule: no `get_unchecked` loops; use slice iterators.

### R5. Host state is a typed per-call parameter

- Anything the host owns and a kernel touches is passed **as an argument to `call`**:
  - `SRef<Opaque<T>>` / `SRefMut<Opaque<T>>` for opaque state;
  - a borrowed derive struct (`Column<'a, T>`) for descriptors.
- `RuntimeParam::Arg<'call>` then makes the borrow checker prove liveness (`&'call`) and
  exclusivity (`&'call mut`) for every call:
  - `SVec`, `StagedTable`/`StagedRun`, `StagedPool`/`StagedPoolReader`: their staged handle
    is built from a `Var<SRefMut<Opaque<…>>>` parameter, so `new` is safe. Their extern
    calls (`svec_grow`, `chained_table_insert`, `new_block`) become checked `call_externN`,
    because the argument is now an `SRefMut`.
  - A **stage-1 layout check** at kernel entry (layout id / stride equals the baked
    layout; one compare) replaces the "built from this layout" contract.
- Arrow descriptors borrow from their arrays and are not `Copy`. Owners only hand out `&T`.
  - `SchemaBatch` checks the column count and each `FfiArray` tag byte once per call
    (O(columns)), so `SchemaBatch::new` and `column::<A>` are safe.
- Byte literals live in storage owned by the `Compiled` executable
  (`ctx.byte_literal::<Utf8>(&str)`), so a literal cannot outlive its kernel.
- Opaque iterators: the producer extern returns a typed owning `OwnedIter<T>`, so
  building the staged iterator is safe and `into_raw` disappears. The iterator kinds are
  sealed. (As done in M4.6: an iterator that borrows host data stays an `unsafe`
  constructor; see M4.)

### R6. FFI: the macro holds the only `unsafe`

- `#[extern_fn]` accepts a plain Rust `fn`. `extern "C"` and `#[unsafe(no_mangle)]` are
  neither required nor recommended, because the JIT calls the generated thunk through
  `FN_PTR`.
- `&[T]`/`&mut [T]` parameters are read in the thunk as `FatSlice` and rebuilt, instead of
  `cast::<&[T]>().read()`, which relies on the unspecified fat-pointer layout. Slice-taking
  fns become `SafeExternFn`.
- `call_externN_unchecked` remains only for genuinely `unsafe fn` targets.

### R7. Every remaining `unsafe` is visible and argued

- Every crate sets `#![deny(unsafe_op_in_unsafe_fn)]` and
  `#![warn(clippy::undocumented_unsafe_blocks)]`.
- Test crates and benches that need no `unsafe` after the milestones set
  `#![forbid(unsafe_code)]`.
- A CI step counts `unsafe` per crate and fails if a crate goes over its budget (§6).

## 5. Milestones

Each milestone is one branch/PR. It ends with both backends green
(`cargo test` with and without `--features llvm`), `cargo clippy` clean, the hole
regression tests added in M0 still passing, and the `unsafe` count recorded in §6.

### M0: Close the holes (no API redesign)

**Status: done** (branch `ref-unsafe-plan`, 2026-12-15). H1–H6, H9–H11 and the
`ptr_offset_const` truncation are fixed, each with a regression test that fails (or
segfaults) on the old code where the hole was observable. H7 and H8 need the API changes
of M4 and are fixed there. The count rose slightly: M0 adds checks and tests, not
removals.

Goal: nothing safe can cause UB. Small, local fixes; public signatures change only where
the hole is.

1. H1/H10: add a sealed `ZeroValid`; bound `zeroed`, `RecordLayout::field`, and stack
   records on it. Make `svec_grow` `pub(crate)`.
2. H2: LLVM lowering of `udiv`/`sdiv`/`urem`/`srem` traps on a zero divisor (and `MIN/-1`).
   `ishl`/`sshr`/`ushr` mask the amount with `width - 1`. Add a cross-backend test that
   shifts by 64/65 and divides by zero under `catch`-style process isolation (or asserts
   the trap).
3. H3: make `FatSlice`/`FatSliceMut` fields private; delete `from_raw_parts`.
4. H4: the derive rejects named lifetimes in `#[extern_fn]` signatures (trybuild test).
5. H5: make `open`/`Cursor`/`Close` `pub(crate)` (consumers stay public); `Close` loses
   `Clone`; drops in `DropHandle`, `SlotVars` and `ChunkedClose` set their "finished"
   state.
6. H6: `Rev::open`/`Zip` `bind_lt` the source once.
7. H9: `RecordLayout` becomes a builder plus a frozen, non-`Copy` `Layout`; records carry
   their size; `LAYOUT_SEQ: AtomicU64`.
8. H11: `ChainedTable` chunks in a directory that never moves.
9. Fix the `ptr_offset_const` i32 truncation (assert or use the dynamic path).

Exit: one regression test per hole; no new `unsafe`.

### M1: Pointers aligned by construction (R3)

**Status: done** (2026-12-15). As planned, with these differences:

- `stack_alloc` (untyped 8-aligned bytes, only ever re-typed) is removed; `stack_array`
  sizes its slot from the runtime type's Rust layout, so it can hold an `Opaque<T>`.
  The chunked slot and the reused-slot `COption` are now allocated typed. sql-gen's
  grouping used `stack_alloc` for one packed key record: `RecordLayout::stack_record`
  replaces it.
- `ConstPtr::from_addr_unchecked` is private: `const_ptr`/`const_mut_ptr` are the only
  ways to bake an address.
- Four aligned casts remain, each in the one helper that projects its kind of memory:
  a record field (`DynamicRecord`/`RecordRef`), the `SVec` buffer, the chunked buffer.
- The count barely moves: M1 is about the guarantee (`ptr_cast` cannot misalign, a
  baked pointer is aligned, `ptr_offset` is safe). The bulk of the cut is M2–M5.

1. `const` alignment assertion in `ptr_cast`/`ptr_cast_mut`; add `unsafe fn
   ptr_cast_aligned` for the over-aligning case and migrate its callers.
2. `const_ptr`/`const_mut_ptr` assert that the baked address is aligned.
3. Make `ptr_offset`/`ptr_offset_mut` safe (wrapping); check that both backends lower
   them without `inbounds`/provenance assumptions; document this on the functions.
4. Typed field projection replaces byte offset + cast:
   - `record.rs` (`record`, `field_ptr`, `RecordRef::get`);
   - `table.rs` (`entry_at`, `insert` field writes; host side via `FieldId<T>`
     accessors);
   - `svec.rs` (`data()`, ptr/len loads);
   - arrow `downcast_ptr` (per-variant `Field` at `PAYLOAD`; compute `PAYLOAD` from
     alignments, not `offset_from`).
5. `ByteView` byte reads collapse into one private helper over a trusted `SRef<Slice<u8>>`.

Exit: `rg 'ptr_cast(_mut)?::<' ` finds only alignment-safe casts; zero byte offset + cast
sites outside the typed-projection primitives.

### M2: Typed `Value<T>`; safe `Staged` (R1)

This is the largest mechanical change, and it removes the most `unsafe` text.

1. Introduce `Value<T>` (newtype over today's `Value`) and change `Staged::codegen` to
   return it. Keep an internal `Value::erase()`/`from_raw` for the backends.
2. Audit the `CompilationContext` surface: typed safe constructors; `unsafe fn` for
   memory, calls and pointer minting; remove the `Deref` to `dyn Backend`.
3. Drop `unsafe` from `trait Staged` and from every impl that only composes (num/ops,
   control, option, staged, label, func_impl, iterator wrappers, svec views). The
   primitives (`LoadPtr`, `Store`, `ReadUnaligned`, `WriteUnaligned`, `ConstPtr`,
   `SliceFromRawParts`, `CallExternN`, stack allocation, `LoadField`) keep one `unsafe {}`
   each, around the context call, with a `// SAFETY:` comment.
4. Derive: `#[staged(transparent = …)]` and `repr(C, u8)` enums; replace the hand-written
   `StagedType`/`CopyType`/`RuntimeParam`/`RuntimeResult` impls in arrow-lms (`FfiArray`,
   `FfiByteViewArray`), `ByteView<K>`, `Record`. Seal `ConstantType` and
   `UncheckedExternArg`.
5. The `compile_fail` doctest on `Staged` changes from "an impl without `unsafe`" to "a
   safe impl cannot mint an `SRef` from an integer" (`Value::<SRef<_>>::from_raw` is
   `unsafe` / private).

Exit: `rg 'unsafe impl.*Staged for'` returns only the primitives (target ≤ 15); no
`unsafe impl StagedType` outside rust-lms core and the derive.

**Status: done** (2026-12-15; commits 551bb34, cf16e38, 195899e). Differences from the
plan:

- `codegen` takes `self`, not `&self` (see R1, "Affinity"); `Box<dyn Staged<Out = O>>`
  became `Box<dyn DynStaged<O>>`.
- No `unsafe fn` on the context: its raw IR methods (37, plus forwarders for the few
  backend calls the `Deref` used to reach) are `pub(crate)` instead. A primitive is then
  a safe impl inside the crate, its argument carried by the public `unsafe fn`
  constructor that builds it (`ptr_as_ref`, `slice_from_raw_parts`, …). So
  `rg 'unsafe impl.*Staged for'` returns **zero**, below the ≤ 15 target.
- `Value<T>` has crate-private `from_raw`/`into_raw`/`retype`; `RawValue` (the old
  untyped value) stays public but hidden, because the sealed `Num`/`ConstantType` hooks
  pass it, and nothing outside the crate can turn one into a `Value<T>`.
- The derive gained `#[staged(opaque)]` (any struct or enum, held by its address, layout
  from `std::mem`, no leaves) and `#[staged(transparent)]` (a `repr(transparent)` struct
  over one field, size/align checked at compile time) instead of
  `transparent = Inner` + enum field support: `FfiArray` and `Record` are opaque,
  `FfiByteViewArray<K>` is transparent. `ByteView<K>` lives in rust-lms core, so it
  keeps its impl. The derive's template count rose by the two new modes.
- `ConstantType` and `UncheckedExternArg` are safe sealed traits.
- `RawSliceOps::assume_borrowed`(`_mut`) replaced the svec views' relabel of an
  `SRef<Slice>` as a borrowed slice.
- Two `compile_fail` doctests on `Staged`: an `Rc` wrapper cannot run a child twice, and
  a safe impl cannot return a `Value<i64>` as `SRef<i64>`.

### M3: Iterators and branded indices (R4)

1. Add `iter_mut` (element write-back) and `zip` into an output slice; reimplement
   `map_in_place`, `fill`, `partition_point` (with branded indices for the binary search)
   and `copy_bytes` on top of them.
2. Add `Branded<'s, S>` / `Idx<'s>` / `with_indices`, and checked `check(i) ->
   StagedOpt<Idx<'s>>`.
3. Make the unchecked accessors and `next_at`/`get_at` `pub(crate)`. `range_iter`'s
   `next_at`/`get_at` need no `unsafe` at all (split the trait, or use `Idx`).
4. Delete `SVec::get`/`set` (callers use `as_slice().get_or`, `set`, iterators).
5. Arrow: `rows()`, `valid_rows()`, `get(i) -> StagedOpt`; `Bitmap` uses `get_or` and
   word-normalised descriptors (no `subslice_unchecked`).
6. `kmerge_rows`: rows are ptr+len slices (no end pointers); capacity is checked in
   `Heap::push`; `values.len == keys.len` is checked; rows are borrowed. Then the fn is
   safe. `kmerge`'s `heads[j]` becomes a fixed-size staged array with a stage-0-checked
   constant index.
7. **Batch-scoped row brand** (needed by sql-gen, §8). `SchemaBatch` checks at entry that
   every column's length equals `num_rows`. `batch.rows(ctx, |ctx, row: Idx<'batch>| …)`
   then yields one index that is valid for **all** columns of that batch, so a row loop
   reads N columns with no checks. Indices that come from data (join locators, positions
   stored in a hash table) use `check(i) -> StagedOpt<Idx<'s>>`: one compare.
8. Rewrite tests and benches: euler, p99, test_slices, slice_characterization,
   test_structs (CSR rows via `get_range`), test_kmerge, graph_iter, group_count,
   svec/table tests, and the arrow tests.

Exit: no `*_unchecked` call outside `rust-lms/src`; no `while_loop(lt(i, n))` + index
pattern in tests or benches.

**Status: done** (2026-12-15; commits aa1f703, f9f3290, 5db8a5f, 1351217 and the one that
records this). The exit holds, and the compiler now enforces it: the unchecked slice
accessors are crate-private, so outside rust-lms they no longer exist, and the
`while_loop(lt(i, n))` loops left in tests and benches count or use `get_or`. Differences
from the plan:

- **A new hole, H12** (§3): a `Var` defined in a branch could escape it. Found while
  writing branded indices, whose soundness depends on it. Fixed first.
- **`Indices<'s>`, split from `Branded`.** The brand is a length, not a slice:
  `with_len(ctx, len, |ctx, rows| ..)` brands any length, and `Branded<'s, R>` (a slice
  under its own length) derefs to it. Other crates build their own typed views over the
  brand; arrow's `Column` is the first. `Indices::assume` (`unsafe`) brands a length that
  a crate's own data guarantees.
- **Seal, not `pub(crate)`, for random access.** `Cursor::indexed_len`/`next_at` and
  `IndexedSource::get_at` stay trait methods, because `zip`/`rev` call them through
  generic cursors. Each takes an `Internal` token from a private module, so no other crate
  can call or override them. Its cursors keep the defaults (no random access).
  `range_iter`'s two methods still carry their `unsafe`.
- **Unchecked slice access** is a crate-private trait, `UncheckedSliceOps`. Its users are
  branded indices, iterators and the checked accessors. `get_ptr_unchecked` had no user
  left and is gone. A `compile_fail` doctest on `SliceOps` pins that `get_unchecked` is
  out of reach. (Reverted in M6: `UncheckedSliceOps` is public again, for bounds that
  hold by construction, beside the trapping `at`/`range`; see M6.)
- **Arrow (items 5 and 7).**
  - `Column<'s, A>` reads rows at an `Idx<'s>`: `is_valid`, `get` (a `StagedOpt` that
    reads the value only on a valid row) and `value` (primitive and Boolean arrays, via a
    sealed `DenseArray`).
  - There are two ways to get a column. `rows.column(ctx, array, ..)` puts any array
    under a row range with one length compare. `SchemaBatch::rows` gives a batch's rows
    and every column under them with none: `SchemaBatch::new`'s contract now includes
    the row counts, which the host already checks.
  - `value_unchecked` is gone. `ValidityView::is_valid` is crate-private.
  - The crate's own unchecked reads go through one helper (`ptr_offset` + `load`), and
    `Bitmap` keeps a word offset instead of a sub-slice.
  - `valid_rows` was not needed.
- **`kmerge_rows` is safe** (item 6). `Heap::push` stores a row only while the heap has
  room, and only as many elements as both slices hold. Unsorted keys cost the output's
  order, not memory safety. Liveness is the general lifetime-free `SRef` question, G5
  (M4).
  - `kmerge`'s `heads[j]` keeps its two crate-internal `unsafe`s: a staged fixed-size
    array would remove them, but they are not reachable from the public API.
- **`SVec::get`/`set` are deleted** (item 4). The views (`as_slice`/`as_mut_slice`) are
  ordinary slices.
- **Gaps left** for M4/M5, found while migrating:
  - no safe `&mut` element reference;
  - `get_range` inside a loop needs `eliminate` and a placeholder;
  - CSR walks check each `offsets[j + 1]` once per vertex.

### M4: Host state as typed per-call parameters (R5, R2)

**Status: done** (2026-12-16; commits 619de3b, 0d239f3, bf17512, 7f9336d, 0207c16,
f43fcd7, 01bc516 and the one that records item 8). Since M3 (09c1040), counted the same
way: rust-lms −9, derive +3, rust-lms-std −9, arrow-lms −3, tests and benches −99.
Differences from the plan:

- **A staged `assert`** (`control::assert`, a trap on both backends) checks what a
  kernel's arguments claim when the kernel starts. A trap is defined behaviour, so these
  checks need no `unsafe`. Tests of a failing check run in a child process.
- **The host struct is the parameter.** `HostVec<T>` (derived, not `Opaque<RawVec>`),
  `ChainedTable`, `SpilledRun` and `BytesPool` are `repr(C)` with the part a kernel reads
  first, so the kernel reads it at the parameter's address (an aligned `ptr_cast`).
  Externs get the parameter lent through a `RefCell`, so `&self` APIs stay `&self`.
- **H13 (new):** `load_ref`/`store_ref` copied any staged type, `Opaque<Vec<_>>`
  included. They now need `CopyType`, and the derive no longer requires `Copy`, so a
  struct that owns memory can be a staged type without being copyable.
- **Pool (item 3).** Blocks are zero-filled and each table entry covers its whole block,
  so a value is readable as soon as it is written: there is no `settle`. There is no
  `SRefMut<PoolHead>` and no trusted spare-capacity slice: the copy stays one
  crate-internal `copy_bytes` after the staged capacity check. `PoolRef`, `PoolReader`
  and `StagedPoolReader` are gone: a kernel that only reads a pool takes its table,
  `&[ByteBuffer]`.
- **Byte views (item 4).**
  - A view carries its table's length. `long_data` checks `buf_idx` and
    `offset + len` against the table, at two compares per long read.
  - `ByteBuffer` is not `Copy`, and only its owner makes one (`new` is `unsafe`), so
    `as_slice` stays and is safe. A derive mode, `#[staged(param)]`, lets a non-`Copy`
    struct be a kernel argument but never a result.
  - A slice argument is a slice of its element's argument (`&'call [T::Arg<'call>]`),
    so views borrowed from a pool can be passed in a slice.
  - Literals are `byte_literal(&[u8])` and `str_literal(&str)`. Their bytes are kept by
    the executable: a `kept` list on the compilation context moves into
    `FrozenExecutable` and is freed after the code.
  - **The UTF-8 claim (§8) is now on the host type too.** `RawByteView<'a, K>` has a
    kind, and its safe constructors (`inline`, `in_table`, `BytesPool::value`) check UTF-8
    for `Utf8`. Before, `RawByteView::inline` could make a `Str` from any bytes.
    `ByteView::<Binary>::from_parts` is safe; `ByteView::<Utf8>::from_parts` and
    `Var<Bin>::assume_utf8` are the `unsafe` ways in. `RawByteView<'_, Utf8>::as_str`
    relies on that claim.
- **Arrow (item 5): owned descriptors, not borrowed ones.** Each descriptor
  (`FfiPrimArray<T>`, `FfiBoolArray`, `FfiByteViewArray<K>`, `FfiBitmap<W>`) holds what it
  describes: a reference-counted clone of the Arrow array (no copy of the data), or its
  words. A `#[repr(C)]` layout the kernel reads comes first, at the descriptor's address,
  so no lifetime has to cross into staged types, and the kernel is given the descriptor by
  reference (`&'call`). This fixes H7 with no lifetimes added. `FfiBatch` owns its
  `FfiArray`s; `PreparedFfiBatch` and `ByteViewDescriptors` are gone (a byte-view array
  owns its own buffer table).
  - The descriptors are opaque and not `Copy`. An opaque type is now always a kernel
    argument, lent: a kernel can read it but not copy it, return it, or pass it to a
    function by value. The last needed a new rule: `SafeExternFn` requires `CopyType` of
    every by-value parameter. Before, a kernel could hand a host-owned value to an
    extern, which would then own (and drop, or keep) it too.
  - `SchemaBatch::new` is safe. Where the batch enters the kernel it checks the column
    count and each column's tag against the schema (`assert`), so a batch of other
    columns stops the program. Row counts are an `FfiBatch` invariant, checked on the
    host when it is built.
  - `FfiValidity` keeps a `Copy`, by-value layout, but only this crate makes one, as part
    of an array's descriptor.
- **Opaque iterators (item 6): owned iterators are safe; borrowing ones stay `unsafe`.**
  - A producer returns `OwnedIter<T>` / `OwnedExactIter<T>`. These are the kinds, sealed,
    and their `next`/`drop` externs come with them. `OwnedIter::new` takes a `'static`
    iterator and is safe. `DynIter`, `box_dyn_iter`, `OpaqueIterOwner::into_raw` and
    user-written kinds are gone.
  - **The iterator calls its producer** (`fns.iter1(producer, g)`), and the handle is
    never a staged value the kernel holds. A staged value is affine while staging, but the
    code runs many times in a loop: a handle bound outside a loop and iterated inside it
    would be freed once per iteration. `OwnedIter` is not `CopyType`, `RuntimeParam` or
    `RuntimeResult`, so a handle from a direct `call_extern` can only leak.
  - Reused slots: the producer gets `&mut SlotInit<T>` and calls `emplace` (safe,
    `'static`) or `emplace_borrowed` (`unsafe`). The kernel empties the slot's vtable
    before the producer runs, and treats an empty slot as no items, so
    `ReusedOpaqueIterKind` is a safe trait. A second `emplace` drops the first.
  - Chunked iterators (rust-lms-std): the producer must be a `SafeExternFn`, so the
    kernel's arguments to it are checked. `ChunkStart::start_borrowed` stays `unsafe`.
  - **Why borrowing stays `unsafe` (the plan was wrong).** The plan branded the slot with
    the producer's argument lifetime (`SlotInit<'a, T>`). But that `'a` is only the
    producer call. A kernel can pass `&G` to the producer from a `&mut G` it holds, then
    pass `&mut G` to another extern while the iterator still reads `G`; staged references
    carry no lifetime that could stop it. This is the reason `#[extern_fn]` already leaves
    reference results unchecked. The contract of `OwnedIter::borrowing` /
    `emplace_borrowed` / `start_borrowed` says it: nothing the kernel calls while it
    iterates may take `&mut` to, or free, what the iterator borrows. (Item 8 made the
    common case safe: a producer that returns a `BorrowedIter<'_, T>`, driven by
    `iter1_lent`, keeps its argument borrowed at stage 0 until the iterator is consumed.
    `OwnedIter::borrowing` is now crate-private; `emplace_borrowed` and `start_borrowed`
    stay `unsafe`, because a slot is filled through a second argument whose lifetime
    elision cannot tie to the first.)

- **Argument structs (item 7).** A borrowed struct (`Name<'a>`) may now hold `&'a T`,
  `&'a mut T`, `Option<&'a T>` and `Option<&'a mut T>` fields, staged as `SRef`,
  `SRefMut`, `OptRefType` and `OptMutRefType`. The kernel takes `Var<NameStaged>` and
  splits it once: `let NameFields { inputs, group, .. } = args.into_fields();`. Each field
  is a `TakeField`, a staged expression to bind or pass on, so a `&'a mut` field reaches
  the kernel as a unique `Var<SRefMut<_>>`. Stage 0 knows which optional states the plan
  uses: `expect_mut_ref(group, "…")` turns `Option<&mut T>` into `&mut T` with a trap on
  `None`, once, where the kernel starts (`match_opt_mut_ref` is still there for a real
  runtime choice). What makes it sound:
  - The marker is `CopyType` only when every field is, so a struct with a unique field
    is affine in a kernel and splits once. The split is the derive's, with one `unsafe`
    (`_internal::take_field`): it consumes the parent and takes each field once.
  - The staged type of a field must have the runtime value `*const T` (shared) or
    `*mut T` (unique), so a `&'a T` field cannot be staged as `SRefMut`. An `Option`
    field's staged type must be `MayBeNull` (`OptRefType`, `OptMutRefType`, `SPtr`,
    `SMutPtr`), so `None` is never read as a reference.
  - The host struct is no longer required to be `Copy` (a struct with `&'a mut` fields
    is not); it must have no drop glue (`!needs_drop`, checked in `LAYOUT_VALID`).
  - A shared slice of such structs (`&[Name<'_>]`) cannot reach a unique field: loading
    an element by value needs `CopyType`, and `.get(field)` needs a `CopyType` field.
  - Shown in `test_structs.rs` (`an_argument_struct_lends_its_state_to_the_kernel`, one
    kernel per plan shape, and `missing_plan_state_stops_the_kernel`), and by
    compile-fail doctests on `IntoFields`.

- **Lent references (item 8).** A lend scope, as planned, and the same idea for
  iterators:
  - **Which externs lend.** `#[extern_fn]` refuses signatures that name a lifetime, so a
    result that borrows (`&T`, `&mut T`, or a type with `'_`, like `BorrowedIter<'_, T>`)
    borrows, by Rust's elision, from the one argument that has a lifetime. Such a fn,
    otherwise safe, is now a `LendingExternFn` (before, it was merely not a
    `SafeExternFn`, so only `call_externN_unchecked` could call it).
  - **`ctx.lend1(f, &mut owner, |ctx, x: Lent<'b, T>| …)`** (and `lend2`; a `&mut T`
    result gives a `LentMut`, and since M5 one `lend1`/`lend2` serves every result kind). The owner is an argument of the same call
    as the body, so the body cannot capture it: the borrow checker refuses. `Lent` is
    branded per body and is not `Staged`, so it cannot be stored, returned or written to
    memory; its variable belongs to the body's scope, so an expression over it used after
    the body is a staging panic (the H12 check). What leaves it holds no borrow: `get`
    loads only `ZeroValid` fields (the trait's contract now says so), `get_ref` gives
    another `Lent`, and the only other use is as an extern argument. `typed()` views a
    lent `Opaque<T>` as the derived `T`, to read its fields.
  - **Lent iterators.** `fns.iter1_lent(producer, &mut owner)` returns a
    `Lending<'o, _>` iterator that holds the borrow of `owner` until it is consumed, so
    nothing staged between its creation and the end of its loop can use the owner. A
    `Copy` shared owner (`Var<SRef<G>>`, valid for the whole call) holds no borrow, so
    `flat_map(|_, n| fns.iter2_lent(nbrs, g, n))` still works. The tests that used
    `unsafe { OwnedIter::borrowing(..) }` now return `BorrowedIter::new(..)`, which is
    safe.
  - **A hole closed on the way (H14).** `IntoExternArg::into_extern_arg` was public, so
    `ctx.bind((&mut v).into_extern_arg())` made a second handle to `v`'s unique
    reference (or a `Copy` shared one) that outlived the call: a kernel could then pass
    `&T` and `&mut T` to the same extern. The conversion now takes a token only rust-lms
    can make.
  - **Stable host storage** needs no new API here: `ChainedTable` already keeps records in
    append-only chunks (the H11 fix), so its records stay valid for the call. An extern
    that returns a record (sql-gen's upsert) becomes a lend, or, with stable storage and
    M5.4's typed returns, an ordinary reference.
  - **Not done in M4:** lent slices (`&[T]` results; `Lent` needs `T: StagedType`, which
    `Slice<T>` is not; done in M5 as `LentSlice`) and a `SchemaBatch` over a lent batch. Both are for the sql-gen
    port: a batch's columns are reached by reference and its strings are byte views, so
    `SchemaBatch` would need the brand on `column` and on the views it reads.
  - Tests: `test_lend.rs` (a lent record filled in before the next push moves it, read
    and passed on, an exact lent iterator, an iterator that ends before the owner
    changes, and the staging panic) and compile-fail doctests in `lend.rs` and on
    `Lending`.

1. `SVec`: the handle is built from `Var<SRefMut<Opaque<RawVec>>>`; `new` is safe; the
   `grow` call is a checked `call_extern1`. Field loads use `field_mut`.
2. `StagedTable`/`StagedRun`: built from an `SRefMut<Opaque<ChainedTable>>` / borrowed run
   parameter, plus an entry-time layout check. `insert` is a checked call.
3. `StagedPool`/`StagedPoolReader`: built from an `SRefMut`/`SRef<Opaque<BytesPool>>`
   parameter; `head` is an `SRefMut<PoolHead>`; the spare-capacity copy goes through a
   trusted `SRefMut<Slice<u8>>`. Host side: zero-filled blocks, so no `set_len` and no
   `copy_from_nonoverlapping`; `value(&self, v) -> Option<RawByteView<'_>>`, checked.
4. Byte views: buffer table as ptr+len; `long_data` checked; `RawByteView<'a>`;
   `ByteBuffer::as_slice` removed; `ByteView` `Arg`/`Output` carry `'call` (H8).
   `ByteLiterals` storage moves into the executable.
5. Arrow: borrowed, non-`Copy` descriptors (H7); one `trusted(SRef<FfiSlice<T>>)`
   primitive; descriptor methods take `SRef<Self>` (so `ValidityView::new`,
   `BitmapView::new` and the field loads are safe); `SchemaBatch` checks tags at entry;
   `column` uses a checked `get_ref`.
6. Opaque iterators: `OwnedIter<T>`, safe `iter1`/`iter2`, sealed kinds; `SlotInit<T>`
   makes `ReusedOpaqueIterKind` a safe trait. Borrowing iterators keep an `unsafe`
   constructor (see the status notes above).
7. **Argument structs whose shape depends on the plan** (needed by sql-gen, §8). Done as
   planned (see the status notes above). A kernel whose set of host states depends on the
   query plan takes **one** borrowed `#[derive(StagedType)]` argument struct:
   ```rust
   struct QueryArgs<'a> {
       #[staged(SRefMut<Opaque<Inputs>>)]            inputs: &'a mut Inputs,
       #[staged(OptMutRefType<Opaque<GroupState>>)]  group:  Option<&'a mut GroupState>,
       #[staged(OptMutRefType<Opaque<JoinState>>)]   join:   Option<&'a mut JoinState>,
       #[staged(SRefMut<Opaque<OutCols>>)]           out:    &'a mut OutCols,
   }
   ```
   `args.into_fields()` splits it, and `expect_mut_ref` unwraps each optional state the
   plan uses, once, at entry.
8. **Lent references** (needed by sql-gen, §8). Done (see the status notes above). Some
   extern results are valid only until the next `&mut` call on their owner: a scan's
   current batch until the next `scan_next`, and an upserted record until the next upsert
   if the record storage moves. The tools:
   - **Stable host storage.** Owners whose rows other code points into keep them in
     storage that never moves for the duration of a call (append-only chunks, as in the
     H11 fix), so a reference into them is valid for the whole call. Use this for group
     records.
   - **A branded lend scope.** `ctx.lend1(f, &mut owner, |ctx, b: Lent<'b, T>| …)` hands
     out a reference whose brand `'b` (invariant, fresh per closure, like `Label<'_>`)
     keeps it from being stored in an outer `Var` or used after the closure, while the
     owner stays borrowed. Use this for streamed batches, so that streaming does not keep
     every batch alive.
   - **Lent iterators.** `iter1_lent` over a `BorrowedIter<'_, T>` producer.

Exit: no `unsafe fn new` in rust-lms-std or arrow-lms; no lifetime-free `Copy` descriptor
with a by-value `RuntimeParam`. **Met:** the only `unsafe fn new` left are arrow-lms's
crate-private bitmap/validity views, and the descriptors are opaque, owned and lent.

### M5: FFI ergonomics (R6)

**Status: done** (2026-12-16). Since M4 (8908d95), counted the same way: rust-lms +9,
derive +2, rust-lms-std −1, arrow-lms 0, tests and benches −52. The library's small rise
is the slice thunk helpers and their `SAFETY` contracts: `unsafe` moved out of every
extern target into four helpers written once. Differences from the plan:

- **Plain `fn` targets (item 1).** The generated `extern "C"` thunk already did the ABI
  work, so the target is an ordinary Rust fn: `#[extern_fn] pub fn f(..)`. `extern "C"`
  is still accepted (a symbol that is also exported); any other ABI is refused. 138
  `#[unsafe(no_mangle)]`/`extern "C"` lines are gone from src, tests, benches and docs.
  Without `no_mangle`, an extern can no longer collide with a libc symbol in merged
  doctests (M4.8's `read` → `read_first`).
- **Slice parameters (item 2).** `&[T]`/`&mut [T]` parameters are safe: the kernel's
  `(ptr, len)` pair is rebuilt in the thunk (`_internal::slice_arg`/`slice_mut_arg`,
  with an empty slice read as `&[]`, whatever its address), never read as a Rust fat
  pointer, whose layout Rust does not fix. Not `FatSlice`: the parameter is the Rust
  slice itself. The uniqueness of `&mut [T]` is the existing staged reborrow
  (`call_extern1(f, &mut slice)`). Slice elements must be values or raw pointers.
- **Atomics (item 3)** replace the `static mut` cursors in `test_extern_fn`.
- **Typed returns (item 4).**
  - `&[T]` results write their `(ptr, len)` through `_internal::slice_result`; the
    extern is a `LendingExternFn`, and the lend's body gets a `LentSlice<'b, T>`: `len`,
    `staged_iter` (by value, `T: ZeroValid`) and use as an `&[T]` argument.
  - `Option<&T>` / `Option<&mut T>` results are `OptRefType`/`OptMutRefType<Opaque<T>>`
    (null is `None`), lent as `LentOpt`/`LentOptMut`: `is_some`, `if_some(ctx, |ctx,
    lent| …)`, `if_some_else`, `typed`.
  - **One `lend1`/`lend2`** replaces `lend1`/`lend_mut1` and their two-argument twins: a
    sealed `LendResult` trait maps the extern's result to the body's handle (`Lent`,
    `LentMut`, `LentSlice`, `LentOpt`, `LentOptMut`). Its constructor takes the crate's
    `ArgToken`, so only a lend makes one.
  - **Lent slice iterators.** `lent_slice_iter1/2(producer, owner, ..)` returns a
    `Lending<'o, _>` iterator over the slice an extern lends, as `iter1_lent` does for an
    opaque iterator; with a `Copy` shared owner it nests in `flat_map`. The graph bench's
    `slice_ffi` variant uses it instead of `FatSlice` results and
    `call_extern2_unchecked(..).assume_shared()`.
  - A returned `FatSlice` still needs `call_externN_unchecked`; the docs point to `&[T]`.
  - `OptRefType` is now `CopyType` (and `Copy` whatever `T` is), as `SRef` is.
- **Out-parameters (item 5).** Nothing to add: a thunk already writes any `StagedType`
  result, `u128` and `#[repr(C)]` structs included, so `group_intern(.., out: *mut u128)`
  becomes `-> u128`. A test (`a_wide_result_is_returned_by_value`) shows it.
- Tests: `test_extern_fn` (safe `&[T]` and `&mut [T]` calls, the reborrow, atomics),
  `test_lend` (a lent slice counted, iterated and passed on; `Option<&T>` and
  `Option<&mut T>` results; a `u128` result), `slice_characterization` (the G6a cases now
  call `&[T]` externs safely).

Exit: `call_externN_unchecked` is used only with `unsafe fn` targets. **Met outside the
library's own internals:** in tests and benches it remains only for `unsafe fn` targets
(`ext_read_i64`, `str_index_find`) and the raw-descriptor characterization tests. Inside
rust-lms and rust-lms-std it remains where the library calls its own thunks with
arguments it builds (the opaque iterator's `Dyn` externs, the chunked iterator's slot).

The plan, as written:

1. `#[extern_fn]` accepts a plain `fn`; delete `#[unsafe(no_mangle)]`/`extern "C"` from
   every `#[extern_fn]` target in src and tests (keep them only where a symbol is really
   exported).
2. `&[T]`/`&mut [T]` params via `FatSlice` in the thunk; such fns are `SafeExternFn`.
3. Replace `static mut` counters in test_extern_fn with atomics.
4. **Externs that return slices** (needed by sql-gen, §8). An `#[extern_fn]` may return
   `&'call [T]` (as `SRef<Slice<T>>`) and `Option<&'call T>` (as `OptRefType`; null is
   `None`). Then a "base pointer + count from two calls" pair (sql-gen's join locators,
   group records) becomes one slice or one record array, and a null-sentinel pointer
   becomes an `Option`.
5. Out-parameters (`out: *mut u128` + `store`/`load_mut` of a stack slot) become plain
   return values.

Exit: `call_externN_unchecked` is used only with `unsafe fn` targets.

### M6: Lock it in (R7)

1. `deny(unsafe_op_in_unsafe_fn)` and `clippy::undocumented_unsafe_blocks` in every crate;
   `forbid(unsafe_code)` in the test/bench targets that no longer need it.
2. A `tools/unsafe-budget` script (rg-based, like §1) run in CI with the budgets in §6.
3. Update `rust-lms/docs/deep_dive.md` and CLAUDE.md: the safe `Staged`, the
   primitives list, and the iterator/brand rule.

**Done.**

- **Lints.** The workspace manifest sets `unsafe_op_in_unsafe_fn = "deny"` and
  clippy's `undocumented_unsafe_blocks = "warn"`; each member takes
  `[lints] workspace = true`. CI runs clippy on all targets with both as errors
  (`both-backends`, Linux x86-64, LLVM). Every `unsafe` block and impl now has a
  `// SAFETY:` comment directly above it, about 140 of them, including the ones in
  `func.rs`'s per-arity macro that clippy sees only once it expands.
- **`deny`, not `forbid`.** 31 test and bench files with no `unsafe` of their own carry
  `#![deny(unsafe_code)]`. `forbid` cannot be used: the derive and `#[extern_fn]` emit
  `unsafe impl`s and thunks, which carry `#[allow(unsafe_code)]` so that a file can deny
  `unsafe` and still use them, and `forbid` rejects that `allow`.
- **`tools/unsafe-budget`** counts `unsafe` tokens on non-comment lines per group with
  `git grep` and fails over a ceiling (CI job `unsafe-budget`). Its counts differ from
  §6's by method (it skips only whole comment lines): 351, 32, 57, 51, 75.
- **A gap closed.** The safe `call` passes a `&[T]` argument as Rust's fat pointer and
  the kernel reads it as `(ptr, len)`. Rust does not promise that layout, so
  `Compiler::compile` now asserts it (`slice::slice_layout_is_ptr_len`) before compiling
  anything.
- **R4 amended:** `UncheckedSliceOps` is public again, with trapping `at`/`range` (see
  R4 and the benchmarks below). `tests/test_slice_index.rs` covers `at`/`range`, the
  trap included.
- **Docs.** deep_dive.md §§2–4, 8, 9, 12, 14, the module map and cheat sheet, and
  CLAUDE.md describe the safe `Staged`, the remaining `unsafe` primitives, the slice
  access rule and the budget.

**Benchmarks: base (7c05767, before M0) against M5 (11f3c1f).** Every suite on both
backends, under `caffeinate`, Criterion medians; a change is real when the confidence
intervals do not overlap and it is beyond the ±5% the host-only baselines move by.

| suite | jit geomean | notes |
|---|---:|---|
| backends (sum, zip_dot, filtered_sum, …) | −1% to +1% | neutral |
| kmerge_nodes / _wide | −0.2% / +0.1% | neutral overall; LLVM `chain/8` +17%, Cranelift `chain/8` −19% |
| graph_kmerge | −2.0% | LLVM nested −5% to −22% |
| graph_iter | +7.9% | Cranelift `csr` +15–31%, `slice_ffi` window +18–20% |
| group_count | +4.1% | Cranelift `u64_str/chained` +9% (64K groups) to +41% (1M) |

Diagnosed from the IR and by A/B rebuilds:

- **graph_iter `csr`.** The bench's CSR loops had used `get_unchecked`; M3 rewrote them
  as `get_or` on the offsets (a compare and branch each) and
  `range(start, end).zip(targets.skip(start))`. Each node paid about 12 more
  instructions (two branches and the zip's `min` of two lengths) and each edge an add;
  the `any_mod16` kernels stop after a few edges, so the per-node cost dominated. In
  the window kernels the `zip` loaded `targets[j]` for every edge before the filter, a
  second array's load that the hand-written loop made only for edges that pass.
  **Fixed** with R4's amendment: `offsets.get_unchecked(n)`,
  `targets.subslice_unchecked(start, end)` iterated as a slice, and the window filter
  on `ts[j]` before reading `targets[j]`, each argued from the CSR invariant. Re-run:
  every `csr` case within −2% to +5% of base (window ±0.1%).
- **graph_iter `slice_ffi` window** (+15–18%, open). The same eager `zip`, over two lent
  slices. A lend hands out an iterator, not an indexable slice, so there is no way yet
  to filter on one and read the other lazily. **Fixed in M8**: `zip` reads each side
  where it is used.
- **group_count `u64_str/chained`** (+41% at 1M groups, open). The kernel is otherwise
  instruction for instruction the same; the cost is M4.3's two bounds traps in
  `ByteView::long_data` (buffer index < count, `offset + len` ≤ buffer length), taken
  on each long string compared. Rebuilt without both: 682 ms against base's 690 ms;
  without either alone, 915 or 963 ms. At 1M groups each row waits on cache misses,
  and a branch on data the row just loaded keeps the core from overlapping one row's
  misses with the next. Not the zeroed pool blocks (981 ms with uninitialised ones),
  nor the inline table head (979 ms boxed), nor the row loop (974 ms as a `zip`). The
  options are to make an in-bounds view a type (checked once, where views are
  created), to make the checks branchless, or to keep them. **Fixed in M7**, the
  first.

### M7: Byte views valid by construction

The group_count fix (option A of M6's diagnosis). A view's bounds are checked where the
view is made, never where its bytes are read, and every source of views either checks
or is in bounds by construction.

Measured first: with only one side of `bytes_eq` unchecked (the row's view or the
stored key's), the kernel is as slow as with both checked (3.93 s and 4.06 s against
4.12 s, on a loaded machine); with neither, 0.82 s. Both sides have to be correct by
construction.

- **`ByteView<K>` holds a valid view.** A long view names bytes inside its table, for
  every value, so `long_data` checks nothing. It is `unsafe` and crate-private now: its
  one precondition is that the value is long (an inline view's `buf_idx` and `offset`
  are its data), and each of its three callers branches on that first.
- **Where views come from:**
  - kernel arguments and constants: the host constructors check (`RawByteView::inline`,
    `in_table`), unchanged;
  - an Arrow array's rows: Arrow checked every view when the array was built
    (`GenericByteViewArray::try_new`, and `ArrayData::build` through
    `validate_values`; skipping it is `unsafe` in Arrow). `from_raw_parts`' contract now
    says a long view is in its table, and arrow-lms' SAFETY comment cites Arrow's check;
  - a view of unknown origin: `ByteView::from_parts(ctx, view, table)` and
    `StagedPool::value` check it once, where it becomes a value (the two traps that
    were in `long_data`), so a view read many times is checked once;
  - a pool's own views: `StagedPool::own_value` (`unsafe`: the view is one this pool
    made) reads with no check.
- **A table owns its pool.** `ChainedTable` holds a `BytesPool`, reached by kernels
  through the new `PoolOwner` trait (`StagedPool::of`; `BytesPool` is its own owner,
  and `bytes_pool_new_block` is generic over the owner). An entry keeps a byte string
  in a `PoolView<K>` field (`EntryLayout::pool_view`): the token is the field's only
  way in, `Entry::set_view` copies the value into the table's pool and stores its view,
  and `Entry::view` reads it with `own_value`. A new or spilled entry's field is zero,
  the empty value. `find_or_insert` and `for_each` hand out an `Entry` (a
  `DynamicRecord` by `Deref`, plus its table), so a view is always read against the
  pool of the table it is in, never another table's. The table is staged
  `.with_pool(ctx, new_block)`; reading a `PoolView` without it is a staging panic.
- **Layouts cannot fork.** `RecordLayout` and `EntryLayout` were `Copy`: two copies of
  one layout could each reserve their next field at the same offset under the same
  brand, so a field from one copy aliased a field of the other. For plain numbers that
  is wrong data; for a `PoolView` it would let safe code write any `u128` where the
  table trusts a view of its pool, and for a `bool` field an invalid value. Neither is
  `Copy` or `Clone` now (a `compile_fail` doctest); a layout is shared by reference.
  Kernel closures need not be `'static`, so the tests and benches borrow it. sql-gen
  grows a copy of a packed key's layout into its group record and keeps the original for
  key-only scratch records; that copy is `RecordLayout::snapshot`, a frozen copy that
  reserves no fields (a staging panic), so only one side grows and nothing overlaps.
- **The bench reads Arrow.** group_count's rows are a `StringViewArray`
  (`StringViewBuilder`, no deduplication, so each long row is its own copy as before),
  read through `keys.column(ctx, strs, ..)` at branded indices. The kernel has no
  `unsafe` left: the `from_parts` (UTF-8) and `assume_utf8` calls are gone.
- **Tests:** `a_pool_view_needs_the_tables_pool` (the staging panic); the string-key
  table test now keeps its keys in the table's pool and checks every group's count;
  `a_view_outside_its_table_stops_the_kernel` checks the trap at `from_parts`.

Cost in `unsafe` (non-comment tokens, against M6): rust-lms +14, rust-lms-std +2, the
benches −2. The check that guarded every read is now an argument at each place a view
is made or trusted, each with its SAFETY comment: `long_data`'s precondition and its
three callers; the checked constructor; `own_value`; `PoolOwner` (an `unsafe` trait, its
two impls, and the head cast it justifies); `Entry::view`. The budget ceilings move to
match (rust-lms 365, rust-lms-std 59, tests+benches 73).

Benchmarks (`group_count/u64_str`, criterion medians, under `caffeinate`, base = the
commit before this plan, 7c05767, run back to back):

| `chained`, groups | Cranelift base | M7 | | LLVM base | M7 | |
|---|---:|---:|---:|---:|---:|---:|
| 1k | 170 ms | 172 ms | +1.2% | 111 ms | 113 ms | +1.7% |
| 64k | 242 ms | 240 ms | −0.8% | 142 ms | 142 ms | +0.4% |
| 1M | 763 ms | 780 ms | +2.3% | 431 ms | 452 ms | +4.9% |
| 4M | 950 ms | 956 ms | +0.6% | 628 ms | 647 ms | +2.9% |

M6 had Cranelift at +41% (1M) and +36% (4M). The rows are now an Arrow array, so each
row also reads its validity (`null_count == 0`, a select) and the column's length is
compared once: the likely source of the few percent left on LLVM. `ffi_index` and
`native` read the same rows through Arrow too, and are within noise or faster.

### M8: A zip reads each side where it is used

The `slice_ffi` window fix (M6's last open regression). `zip` of two random-access
sides already shared one counter, but its step loaded both sides and handed the closure
a `Var<ZipItem>`, a value already computed: a filter on `ts[j]` ran after `nbrs[j]` was
loaded. LLVM often moves that load behind the branch; Cranelift never does. Now the item
is read where a closure reads it, and the API is unchanged:

```rust
nbrs.zip(ts)
    .filter(|_, e| lt(e.second(), WINDOW))   // loads ts[j]
    .map(|_, e| e.first())                   // loads nbrs[j], kept edges only
```

- **Deferred variables.** `Ctx::bind_deferred(remat, fields)` binds a variable that holds
  no backend value: `remat` is emitted again at each use
  (`CompilationContext::defer_var`). The variable belongs to its scope like any other,
  so a use after the step is the existing staging panic, never an emission where its
  operands are undefined. A deferred variable cannot be assigned (a staging panic;
  `ctx.var(e)` binds a copy).
- **A field read emits only its field.** `fields` lists `(offset, shape, expression)`;
  `LoadField` on a variable asks for its field first (`deferred_field`), through a sealed
  `Staged::as_var` (the `Internal` token: only rust-lms's `Var`/`VarUse` answer). It has to
  be the field alone: emitting both sides and letting the unused load die does not work,
  because Cranelift's redundant-load pass replaces the map's `nbrs[j]` with the filter's
  dead copy, which brings it back before the branch.
- **Where it applies.** `SliceCursor::next_at` defers its element (a fresh copy of the
  index; the slice it owns, borrowed for the whole loop, so nothing writes the
  elements), and zip's shared-counter step defers the pair over its two sides. Every
  `next_at` returns a fresh binding, so the pair reads nothing that is assigned later.
  A side that is not a slice (a range, a `map`) is computed in the step as before; a
  zip without random access on both sides pulls each side as before.
- **The cost.** An item used several times is read at each use; LLVM and Cranelift
  merge identical loads with no store between. An item used inside an inner loop is
  read there on each pass: `ctx.bind(e.first())` before the loop reads it once.
- **The csr window drops its `get_unchecked` loop.** It filtered `ts.get_unchecked(j)` and
  mapped `targets.get_unchecked(j)` over a range, because an eager zip loaded both. It is
  now `targets[start..end].zip(ts[start..end])` (two `subslice_unchecked`, the CSR
  invariant), with the same filter and map as `slice_ffi`.
- **`zip_lazy` was tried first** (a separate zip whose closures got a position and read
  `e.second(ctx)`), to measure the gain before changing `zip`: −14% on Cranelift, the same
  as M8, and removed.
- **Tests:** `test_iter_zip_filters_on_one_side_and_reads_the_other`,
  `test_iter_zip_item_read_in_several_places` (through `enumerate`, which binds the pair
  whole), `test_iter_zip_item_cannot_be_assigned` (the staging panic). The optimised
  Cranelift IR of the first is the hand-written loop: `ts[j]` before the branch,
  `ids[j]` after it.

Cost in `unsafe` (against M7): rust-lms +5 (`defer_var` and its call, `bind_deferred`,
the slice cursor's deferred read, the zip's deferred pair); the bench's two
`get_unchecked` reads become two `subslice_unchecked`, net 0. Ceiling: rust-lms 370.

Benchmarks (`graph_iter/window`, criterion medians, 30 samples, under `caffeinate`,
M7 (c03d327) and M8 run back to back):

| window | Cranelift M7 | M8 | | LLVM M7 | M8 | |
|---|---:|---:|---:|---:|---:|---:|
| `slice_ffi`, power_law | 26.55 ms | 22.47 ms | −15.4% | 23.70 ms | 22.92 ms | −3.3% |
| `slice_ffi`, uniform | 24.44 ms | 20.83 ms | −14.8% | 20.50 ms | 20.35 ms | −0.8% |

`zip_dot` (`iter` bench, a zip whose closure reads both sides) is within ±1.2% on both
backends. The csr window as a zip, measured in a later run against the same M7
baseline: −8.5% (power_law) and −5.2% (uniform) on Cranelift, −8.6% and −4.3% on LLVM,
while `native` moved −9.3% and +0.1% in that run: as fast as the `get_unchecked` loop,
or a few percent faster.

### M9: Spilled entries keep their table's pool

Found while porting db4 to this branch (2026-12-19). M7 keeps a table's strings in its
own pool, and a spill leaves that pool alone, so spilled records still point into it.
But `into_spilled` dropped the pool, and `StagedRun` gave no way to read a `PoolView`:
a capped table with string keys spilled records whose strings no one could read. db4's
partitioned group-by (`relational/jit_stage7_m4.md`) is exactly that table.

- **`Spilled` owns the pool.** `into_spilled` moves the table's pool into the `Spilled`
  it returns, then points every run's head at the pool's table (`buffers`, `nbuf`).
  This happens only there, once the pool is final, because a pool's table moves while
  a kernel is still appending.
- **`SpilledEntry`.** `StagedRun::for_each` hands out a `SpilledEntry`: the record
  (`RecordRef`, by `Deref`), its `hash()`, and `view(ctx, PoolView<K>)`, which reads the
  view against the run's pool with no check. That read is the one new `unsafe`, argued
  as `Entry::view` is: only `set_view` writes the field, with a view the table's pool
  made, and a spill copies it unchanged into the pool's new owner.
- **`ReadEntry`.** A trait with `get` and `view`, implemented by `Entry` and
  `SpilledEntry`, so a caller reads keys the same way from a table and from a run.
- **The table's pool, for output.** `StagedTable::pool` is public, and
  `ChainedTable::into_pool` gives the pool to the host. A kernel that writes its output
  strings through the table's pool needs no second copy of an entry's string:
  `copy_in` finds a value read from the pool already there and returns its view. The
  host then takes the pool for its output with `into_pool`.
- **Tests:** `string_keys_spill_with_their_pool_and_merge_back` (`tests/table.rs`). Keys
  of three length classes, 5000-byte ones among them, are counted at caps 1, 4 and none,
  so the pool's table moves while the first kernel runs. Each partition is merged into
  a new table from its spilled entries' views, and the host reads the merged keys
  through `into_pool`. The merge also copies every key into its table's pool again and
  asserts that the view comes back unchanged. Mutations caught: `into_spilled` dropping
  the pool (SIGSEGV), and `copy_in` always copying (the assert's trap).
- Only Cranelift was run locally (no LLVM 22 on the machine); CI runs both backends.

Cost in `unsafe` (against M8): rust-lms-std +1 (`SpilledEntry::view`). Ceiling:
rust-lms-std 60.

### M10: Descriptors hold what they borrow (`SharedValues`, `SharedSlice`)

Found while porting db4 to this branch (2026-12-19). M4.5 made `FfiBitmap` own its
words as an `Arc<[W]>`, so a bitmap kept in host data (db4's per-layer sets of nodes,
in memory-mapped statistics) had to be copied into one on every `PreparedGraph`: a
copy per layer of every entry's bit, where a prepare should cost nothing per entry. And
db4's other descriptors (`FfiSlice`s into segment columns) still relied on a lock the
caller held, read through `unsafe`.

- **`SharedValues<X>` (rust-lms `shared`).** A slice borrowed from a **cart**, an `Arc`
  of any host value, which it holds, as [`yoke`](https://docs.rs/yoke) does (and through
  it: `Yoke<&'static [X], ErasedArcCart>`). It is made only by *projecting* the cart
  (`project(cart, |c| &c.column)`), with a function that must work for every borrow of
  the cart, so the slice can borrow from the cart and nothing else. A clone is a
  reference count; the values never move or change while a clone lives. Also from a
  `Vec<X>` or an `Arc<[X]>`, and `map` takes a part under the same cart.
- **`SharedSlice<T>`.** An `FfiSlice<T>` first, then the `SharedValues` it describes.
  A kernel takes it by reference, alone or as a field, and reads it as `SRef<Slice<T>>`
  with `SharedSlice::values`, safely: the one `unsafe` (`assume_shared`) is in that
  function, argued once.
- **`FfiBitmap` holds `SharedValues<W>`**, not `Arc<[W]>`: words borrowed from host data
  are given with their owner and never copied. `BitmapWord` is `Send + Sync + 'static`.
- **The derive** gives a struct with a non-`Copy` field no `CopyType` instead of a
  compile error (`for<'__copy>` on each field's bound, as on `Self`), so a plain
  descriptor can hold `SharedSlice` fields.
- **The cart's contract.** An `Arc` lends only `&C`, so its contents do not change,
  unless `C` has interior mutability over the projected memory, which a cart must not
  have. A file mapped into a cart is assumed unchanged while mapped: changing a
  database's files under it is outside what this guards, as for any database.
- **Tests:** `rust-lms/tests/test_shared.rs`, with no `unsafe`: a CSR descriptor of two
  projections of one cart, read by a kernel after the host dropped its own handle, then
  through a clone after the original is dropped; a `map`ped part, owned values, and
  the empty slice. arrow-lms's bitmap tests pass words as `Vec`s.

Cost in `unsafe` (against M9): rust-lms +1 (`SharedSlice::values`). The `unsafe` in
yoke is not counted. Ceiling: rust-lms 371. In exchange db4 reads segment data with no
`unsafe` and no lock argument.

**Host structs branded by layout (rust-lms-std).** `LayoutBrand { id, stride }`, from
`RecordLayout::brand`, is what a host struct holding records of a layout carries for its
kernel to check on entry, `RecordLayout::check_brand(ctx, brand, what)` (a trap on
mismatch), as `ChainedTable`'s head does for its entries. db4's block writer and sealed
block carry one in a `repr(C)` head, so a kernel takes them as `&mut BlockWriter` /
`&Block` and wraps their header only after the check. `check_brand` takes the brand by
value, so it adds no `unsafe`: the one read of the head is the caller's, beside its read
of the header. Since a brand is unique per layout, a layout two kernels share (a partial
group-by's and its merge's) is built once and shared, not rebuilt equal.

## 6. Budget

These are targets, recorded after each milestone. The library numbers count `unsafe`
tokens in code (not comments). The M2 column is the M1 count plus the change measured
between the two commits with one method (`git grep` on non-comment lines): −125, +8, −5,
−6, −8. The M3 column adds, the same way, the change from the M2 commit (5172783):
+4, 0, −4, +2, −141. M3 moved `unsafe` from public APIs into the library, where it is
written once: the library counts barely move, while the callers' count falls by 39%. The M4 column adds the change from the M3 commit (09c1040): −9, +3, −9, −3, −99. M4
moved host state into typed parameters: the callers' count falls by another 45%, and
what remains in rust-lms-std and arrow-lms is mostly its record and table internals.
The M5 column adds the change from the M4 commit (8908d95): +9, +2, −1, 0, −52.
The M6 column adds the change from the M5 commit (11f3c1f): +1, 0, 0, 0, +1. M6 adds
no API of its own; the four `unsafe` in the graph_iter bench are R4's amendment, the
CSR invariant, which put back what M3 had removed at a cost (§5, M6).
The M7 column adds the change from the M6 commit (ef3bbbc): +14, 0, +2, 0, −2: byte
views checked where they are made instead of where they are read (§5, M7).
The M8 column adds the change from the M7 commit (c03d327): +5, 0, 0, 0, 0: a zip's
item read where it is used (§5, M8).
The M9 column adds the change from the M8 commit (8705873): 0, 0, +1, 0, 0: a spilled
entry's string read from its run's pool (§5, M9).
The M10 column adds the change from M9: +1, 0, 0, 0, 0: a shared slice read by a kernel
(§5, M10).

| | today | after M0 | M1 | M2 | M3 | M4 | M5 | M6 | M7 | M8 | M9 | M10 | target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rust-lms src | 513 | 516 | 502 | 377 | 381 | 372 | 381 | 382 | 396 | 401 | 401 | 402 | ≤ 90 |
| rust-lms-derive (templates) | 21 | 22 | 22 | 30 | 30 | 33 | 35 | 35 | 35 | 35 | 35 | 35 | ≤ 20 |
| rust-lms-std src | 82 | 82 | 80 | 75 | 71 | 62 | 61 | 61 | 63 | 63 | 64 | 64 | ≤ 15 |
| arrow-lms src | 61 | 61 | 62 | 56 | 58 | 55 | 55 | 55 | 55 | 55 | 55 | 55 | ≤ 10 |
| all tests + benches | 360 | 370 | 370 | 362 | 221 | 122 | 70 | 71 | 69 | 69 | 69 | 69 | ≤ 20 |

What legitimately remains:

- **rust-lms:**
  - the memory/pointer primitives (load, store, unaligned read/write, `ptr_as_ref`,
    `ptr_cast_aligned`, `slice_from_raw_parts`, `assume_shared/unique`, `trusted`);
  - the context's raw IR methods;
  - the JIT entry transmutes and `MaybeUninit` reads in `func.rs`;
  - `Send`/`Sync` for the frozen executable;
  - the `unsafe` traits `StagedType`/`CopyType`/`RuntimeParam`/`RuntimeResult`/`ExternFn`/`Field`;
  - the opaque-iterator and chunked-iterator internals (thunks, `Box::from_raw`);
  - `call_externN_unchecked`;
  - byte views in bounds by construction: `long_data`, `own_value`, `PoolOwner`;
  - deferred variables (`defer_var`, `bind_deferred`): a zip's item read where it is
    used, argued once in the slice cursor and once in the zip.
  - a shared slice read by a kernel (`SharedSlice::values`): the descriptor holds the
    cart its slice was projected from.
- **The derive:** layout impls and the extern thunk.
- **rust-lms-std:** allocation in `HostVec`/`svec_grow`; the push store past `len`;
  a table's pool views (`PoolOwner`, `Entry::view`, `SpilledEntry::view`).
- **arrow-lms:** the `trusted` promotion; `Send`/`Sync`.
- **Tests:** counting `GlobalAlloc`s, and the tests whose point is calling an `unsafe fn`
  extern.
- **Benches:** reads in bounds by construction (the CSR offsets in graph_iter).

## 7. Order and dependencies

```
M0 ──► M1 ──► M2 ──► M3
              │
              └────► M4 ──► M5 ──► M6 ──► M7 ──► M8 ──► M9 ──► M10
```

- M0 comes first and stands alone: it is the soundness work.
- M1 before M2, so that when `Staged` becomes safe the pointer primitives already have
  their final shape.
- M3 and M4 can run in parallel after M2. M4 relies on M1's typed projections.
- M6 last.

## 8. sql-gen implications

sql-gen is out of the workspace for now, but it will come back, so every milestone must
leave it **implementable**, and ideally implementable without `unsafe`. Audit as of
2026-12-15:

- sql-gen has about 60 `unsafe` sites.
- It does not build on master (8 errors from earlier API drift: `HostVec::as_raw_control_ptr`
  was removed, plus a record `ptr_cast` type mismatch). That breakage is not caused by this
  plan.

**Nothing in this plan makes sql-gen impossible to implement.** Every escape hatch
remains as an `unsafe` primitive: `ptr_as_ref`, `call_externN_unchecked`,
`slice_from_raw_parts`, `assume_shared`, `Value::from_raw`. A revived sql-gen can always
fall back to them in the same places it uses them today.

What already fits:

- The query kernel is `fun1("query", Var<SRefMut<Opaque<Inputs>>>)`, which is the R5 shape.
- sql-gen has no `impl Staged` and never touches `CompilationContext`, so M2 does not affect
  it.
- It never drives the pull protocol (`open`/`next`/`close`) by hand, so the H5 sealing does
  not affect it.
- Record layouts are fully built before any record is wrapped, and every record field is
  `i64`/`f64`/`u64`, so H9/H10 (frozen layouts, `ZeroValid`) do not affect it.
- M7 makes `RecordLayout` neither `Copy` nor `Clone`. sql-gen passes layouts by value
  and keeps a packed key's layout while growing a copy into the group record: it passes
  `&RecordLayout` instead, and keeps `layout.snapshot()` for the key.
- Byte literals owned by the executable (M4) and plain `fn` `#[extern_fn]` targets (M5)
  only remove code.

What it needs, and where the plan now provides it:

| sql-gen pattern today | `unsafe` it forces | plan item |
|---|---|---|
| `GroupState`/`JoinState`/output columns baked as `*mut` (`group_ref`/`group_mut`, `SVec::from_raw_unchecked`); how many exist depends on the plan | `call_externN_unchecked` on every state call, `from_raw_unchecked` | M4.7 (done) one borrowed argument struct with `Option<&'a mut _>` fields, split by `into_fields`, unwrapped by `expect_mut_ref` |
| `scan_next` returns `*const FfiBatch`, valid until the next `scan_next`; null = end | `batch_ref` (`ptr_as_ref` + `SchemaBatch::new`) | M4.8 (done) `ctx.lend1` scope (a lent `SchemaBatch` is still to do); M5.4 (done) `Option<&T>` return, lent as `LentOpt`; M4.5 entry tag check |
| `group_upsert*` return `*mut u8` records, valid until the next upsert (the records buffer grows) | `layout.wrap(rec_ptr)` | M4.8 (done) `lend1` with a `&mut` result for a record that may move, or stable record storage; extern returns a `RecordRef` (M5.4) |
| row loop: `array.value_unchecked(i)` + `validity().is_valid(i)` per column at the same `i` | 4 per column read | M3.7 batch-scoped `Idx<'batch>` |
| join locators: count extern + base extern + `ptr_offset(base, i)` + `load_field_unchecked` | 5 | M5.4 (done) extern returns `&[Locator]`, lent as `LentSlice`; `staged_iter` + typed field `get` |
| `group_records_base` + `group_len` (pointer and length from separate calls) | `layout.record(ctx, base, g)` | M5.4 extern returns a record array (ptr, len, layout); not done: records with a run-time layout are not a `Slice<T>`, so this needs a record-array view in rust-lms-std |
| `group_strings` returns a bare `*const ByteBuffer` (breaks G2) | `ByteView::from_parts` | M4.4 buffer table as a slice; M7 a group's strings in its `ChainedTable`'s pool (`PoolView`), read unchecked; `from_parts(ctx, ..)` checks a stray view once |
| `group_intern(…, out: *mut u128)` + stack slot `store`/`load_mut` | 3 | M5.5 (done) return value |
| `#[unsafe(no_mangle)] pub extern "C"` on 15 externs | 15 | M5.1 (done) plain `fn` |

One invariant must **stay** an `unsafe` claim: `runtime.rs` calls
`std::str::from_utf8_unchecked` on `ByteView<Utf8>` bytes. That is sound only because
`ByteView::<Utf8>::from_parts` (and anything else that mints a `Utf8` view) is `unsafe`,
or validates. M4 must keep the UTF-8 claim on the type and must not make `from_parts`
safe for `Utf8`. (Kept in M4.4: `ByteView::<Utf8>::from_parts` and `Var<Bin>::assume_utf8` are
`unsafe`, and the host's `RawByteView<'_, Utf8>` constructors check UTF-8.)

Expected sql-gen `unsafe` after M5: about 5:

- the host-side `&[u64]` ↔ `&[u8]` casts in `group.rs` (or zero with `bytemuck`);
- the UTF-8 assumption;
- the `unsafe fn` string extern(s) whose targets really are unsafe.

The sql-gen port is not a milestone of this plan. Each milestone's PR description should
say which rows of the table above it unblocks.
