//! Foreign Function Interface (FFI) support for calling external Rust functions from JIT code.
//!
//! This module provides:
//! - `FatSlice<T>` / `FatSliceMut<T>`: FFI-safe slice representations
//! - `ExternFn` trait: Metadata for external functions
//! - `ExternRef<S>`: Type-safe handle to external functions
//!
//! # Usage
//!
//! ```ignore
//! use rust_lms_derive::extern_fn;
//!
//! #[extern_fn]
//! pub fn my_add(x: i64, y: i64) -> i64 {
//!     x + y
//! }
//!
//! // In staged code:
//! let my_add = compiler.extern_fn::<MyAddExtern>();
//! let result = call2(my_add, x, y);
//! ```

use std::{marker::PhantomData, slice};

use crate::{
    opaque::Opaque,
    refer::{SMutPtr, SPtr, SRef, SRefMut},
    slice::Slice,
    staged::{
        CompilationContext, FuncRefId, IntoStaged, RawValue, Staged, Value, ValueId, Var, VarUse,
    },
    types::{CopyType, RuntimeParam, RuntimeResult, ScalarType, Shape, StagedType},
};
use rust_lms_derive::StagedType;

// =============================================================================
// FatSlice<T> - FFI-safe immutable slice
// =============================================================================

/// An immutable slice as its `(ptr, len)` pair, a `#[repr(C)]` layout: the runtime value
/// of a raw staged descriptor ([`RawSlice<T>`]).
///
/// An extern that reads a staged slice takes `&[T]`, which is safe: the thunk rebuilds it
/// from this pair. A `FatSlice` parameter is for a raw descriptor nothing has vouched for,
/// so reading it is `unsafe`:
///
/// ```ignore
/// #[extern_fn]
/// pub fn sum_slice(data: &[i64]) -> i64 {
///     data.iter().sum()
/// }
/// ```
///
/// Its fields are private, so safe code cannot forge one from an arbitrary address:
///
/// ```compile_fail
/// use rust_lms::ffi::FatSlice;
/// let _forged = FatSlice::<u8> { ptr: 8 as *const u8, len: 1 << 30 };
/// ```
///
/// An extern that *returns* one hands staged code a borrow it cannot track, so it is not
/// a [`SafeExternFn`] and needs `call_externN_unchecked`. Return `&[T]`, which a kernel
/// takes through a lend, instead:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// #[extern_fn]
/// pub fn first_half(data: FatSlice<i64>) -> FatSlice<i64> { data }
///
/// fn stage(ctx: &Ctx, f: ExternRef<FirstHalfExtern>, d: Var<RawSlice<i64>>) {
///     let _ = ctx.bind(call_extern1(f, d));
/// }
/// ```
#[repr(C)]
#[derive(Debug)]
pub struct FatSlice<T> {
    // Private: a `FatSlice` is only ever made from a real `&[T]`, so the pair names
    // `len` initialized `T`s (see `as_slice`).
    ptr: *const T,
    len: usize,
}

impl<T> Clone for FatSlice<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for FatSlice<T> {}

impl<T> FatSlice<T> {
    /// Create a FatSlice from a Rust slice.
    pub fn from_slice(slice: &[T]) -> Self {
        FatSlice {
            ptr: slice.as_ptr(),
            len: slice.len(),
        }
    }

    /// Convert back to a Rust slice.
    ///
    /// # Safety
    /// The pointer must still be valid and the data must not have been modified
    /// in a way that violates Rust's aliasing rules.
    pub unsafe fn as_slice(&self) -> &[T] {
        // SAFETY: made from a real slice (`from_slice`), still valid by the caller's
        // contract.
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// The address of the first element.
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Returns true if the slice is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T> From<&[T]> for FatSlice<T> {
    fn from(slice: &[T]) -> Self {
        FatSlice::from_slice(slice)
    }
}

// =============================================================================
// FatSliceMut<T> - FFI-safe mutable slice
// =============================================================================

/// FFI-safe representation of a mutable slice `&mut [T]`.
///
/// This struct has a well-defined C ABI layout and can be passed by value
/// across FFI boundaries.
#[repr(C)]
#[derive(Debug)]
pub struct FatSliceMut<T> {
    // Private, as in `FatSlice`: only ever made from a real `&mut [T]`.
    ptr: *mut T,
    len: usize,
}

impl<T> FatSliceMut<T> {
    /// Create a FatSliceMut from a Rust mutable slice.
    pub fn from_slice(slice: &mut [T]) -> Self {
        FatSliceMut {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
        }
    }

    /// Convert back to a Rust mutable slice.
    ///
    /// # Safety
    /// The pointer must still be valid and the data must not have been modified
    /// in a way that violates Rust's aliasing rules.
    pub unsafe fn as_slice_mut(&mut self) -> &mut [T] {
        // SAFETY: made from a real `&mut [T]` (`from_slice`), still valid and unaliased by
        // the caller's contract; `&mut self` keeps this view unique.
        unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Convert to an immutable slice.
    ///
    /// # Safety
    /// Same requirements as `as_slice_mut`.
    pub unsafe fn as_slice(&self) -> &[T] {
        // SAFETY: as in `as_slice_mut`; `&self` gives a shared view.
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns true if the slice is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T> From<&mut [T]> for FatSliceMut<T> {
    fn from(slice: &mut [T]) -> Self {
        FatSliceMut::from_slice(slice)
    }
}

// =============================================================================
// FfiSlice<T> - a typed (ptr, len) descriptor field
// =============================================================================

/// A borrowed `[T]` as a field of a `#[repr(C)]` descriptor: a pointer to `T`'s runtime
/// values and their count, which a kernel reads as `SRef<Slice<T>>` through
/// [`into_raw_slice::<T>`](crate::slice::ReprSliceOps::into_raw_slice) and
/// [`assume_shared`](crate::slice::RawSliceOps::assume_shared).
///
/// Typed, unlike a `(ptr, len)` of bytes: it is [`SliceRepr`](crate::slice::SliceRepr)
/// of its own `T` only, and `len` always counts `T`s. Building one is safe, like taking
/// a slice's address; reading it is not, because nothing keeps the slice alive. Whoever
/// builds the descriptor keeps the slice alive and unchanged while kernels read it.
#[repr(C)]
#[derive(StagedType)]
pub struct FfiSlice<T: StagedType> {
    #[staged(SPtr<T>)]
    ptr: *const T::RuntimeValue,
    #[staged(u64)]
    len: usize,
}

impl<T: StagedType> Clone for FfiSlice<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: StagedType> Copy for FfiSlice<T> {}

impl<T: StagedType> std::fmt::Debug for FfiSlice<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FfiSlice")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish()
    }
}

const _: () = {
    assert!(std::mem::offset_of!(FfiSlice<u64>, ptr) == 0);
    assert!(std::mem::offset_of!(FfiSlice<u64>, len) == 8);
};

// SAFETY: `ptr` then a `u64`-sized `len` at the offsets slice codegen reads, asserted
// above; the layout does not depend on `T`, and `ptr` points to `T`'s runtime values.
unsafe impl<T: StagedType> crate::slice::SliceRepr<T> for FfiSlice<T> {}

// SAFETY: a shared view of `T`s, as `&[T]` is: sending or sharing it is sound when
// sharing the `T`s is.
unsafe impl<T: StagedType> Send for FfiSlice<T> where T::RuntimeValue: Sync {}
// SAFETY: as above.
unsafe impl<T: StagedType> Sync for FfiSlice<T> where T::RuntimeValue: Sync {}

impl<T: StagedType> FfiSlice<T> {
    /// The descriptor of `values`, read while they are alive and unchanged.
    pub const fn new(values: &[T::RuntimeValue]) -> Self {
        Self {
            ptr: values.as_ptr(),
            len: values.len(),
        }
    }

    /// No values; its pointer is dangling, never null, so it is read as an empty slice.
    pub const fn empty() -> Self {
        Self::new(&[])
    }

    /// How many `T`s.
    pub const fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The values, read on the host.
    ///
    /// # Safety
    ///
    /// The slice this descriptor was built from is still alive and unchanged.
    pub unsafe fn as_slice(&self) -> &[T::RuntimeValue] {
        // SAFETY: built from a live slice (`new`), alive by the caller's contract.
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }
}

// =============================================================================
// Raw staged slice markers
// =============================================================================

/// Staged marker for a **raw** shared `(ptr, len)` descriptor — the staged view
/// of a [`FatSlice<T>`] crossing the extern ABI.
///
/// Named for its *provenance*, not its layout: holding one proves nothing about
/// the buffer it addresses, so it stops at
/// [`SliceOps`](crate::slice::SliceOps), where every accessor is `unsafe`. Cross
/// into a trusted slice with
/// [`RawSliceOps::assume_shared`](crate::slice::RawSliceOps::assume_shared).
#[derive(Debug)]
pub struct RawSlice<T> {
    _phantom: PhantomData<T>,
}

impl<T> Clone for RawSlice<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for RawSlice<T> {}

// SAFETY: a `#[repr(C)]` (pointer, length) pair: two leaves (`Leaves::fat`), with the
// Rust type's size and alignment, which do not depend on `T`.
unsafe impl<T: StagedType> StagedType for RawSlice<T> {
    type RuntimeValue = FatSlice<T::RuntimeValue>;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }

    fn size_of() -> usize {
        std::mem::size_of::<FatSlice<()>>()
    }

    fn align_of() -> usize {
        std::mem::align_of::<FatSlice<()>>()
    }

    fn leaves() -> Option<crate::types::Leaves> {
        Some(crate::types::Leaves::fat())
    }
}

// SAFETY: `FatSlice` is a shared view; copying its two words copies it.
unsafe impl<T: StagedType> CopyType for RawSlice<T> {}

// SAFETY: passed as the descriptor itself; a raw descriptor promises nothing (every
// accessor of it is `unsafe`).
unsafe impl<T: StagedType> RuntimeParam for RawSlice<T> {
    type Arg<'call> = FatSlice<T::RuntimeValue>;
}

// SAFETY: passed as the descriptor itself; a raw descriptor promises nothing (every
// accessor of it is `unsafe`).
unsafe impl<T: StagedType> RuntimeResult for RawSlice<T> {
    type Output<'call> = FatSlice<T::RuntimeValue>;
}

/// Staged marker for a **raw** mutable `(ptr, len)` descriptor — the staged
/// view of a [`FatSliceMut<T>`]. Raw like [`RawSlice`]; promote with
/// [`RawSliceOps::assume_unique`](crate::slice::RawSliceOps::assume_unique).
#[derive(Clone, Copy, Debug)]
pub struct RawSliceMut<T> {
    _phantom: PhantomData<T>,
}

// SAFETY: a `#[repr(C)]` (pointer, length) pair: two leaves (`Leaves::fat`), with the
// Rust type's size and alignment, which do not depend on `T`.
unsafe impl<T: StagedType> StagedType for RawSliceMut<T> {
    type RuntimeValue = FatSliceMut<T::RuntimeValue>;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }

    fn size_of() -> usize {
        std::mem::size_of::<FatSliceMut<()>>()
    }

    fn align_of() -> usize {
        std::mem::align_of::<FatSliceMut<()>>()
    }

    fn leaves() -> Option<crate::types::Leaves> {
        Some(crate::types::Leaves::fat())
    }
}

// SAFETY: passed as the descriptor itself; a raw descriptor promises nothing (every
// accessor of it is `unsafe`).
unsafe impl<T: StagedType> RuntimeParam for RawSliceMut<T> {
    type Arg<'call> = FatSliceMut<T::RuntimeValue>;
}

// SAFETY: passed as the descriptor itself; a raw descriptor promises nothing (every
// accessor of it is `unsafe`).
unsafe impl<T: StagedType> RuntimeResult for RawSliceMut<T> {
    type Output<'call> = FatSliceMut<T::RuntimeValue>;
}

// =============================================================================
// SliceFromRawParts: build a staged FatSlice from a raw (ptr, len)
// =============================================================================

/// Build a staged `FatSlice<T>` (`&[T]` at the ABI) from a typed pointer (`SPtr<T>`)
/// and an element length — e.g. a baked host buffer handed to an extern `&[u8]`
/// param. Materializes the `(ptr, len)` pair on a stack slot, like sub-slicing.
/// Parameterised by the *raw marker* `R` rather than the element type, so one
/// node serves both the shared and mutable constructors: the taxonomy's
/// [`crate::slice::SliceType::DataPtr`] already says which pointer flavour `R` demands
/// (`SPtr<T>` for [`RawSlice`], `SMutPtr<T>` for [`RawSliceMut`]).
pub struct SliceFromRawParts<P, L, R> {
    ptr: P,
    len: L,
    _out: PhantomData<R>,
}

impl<P: Clone, L: Clone, R> Clone for SliceFromRawParts<P, L, R> {
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr.clone(),
            len: self.len.clone(),
            _out: PhantomData,
        }
    }
}

impl<P: Copy, L: Copy, R> Copy for SliceFromRawParts<P, L, R> {}

impl<P, L, R> Staged for SliceFromRawParts<P, L, R>
where
    R: crate::slice::RawSliceType,
    P: Staged<Out = R::DataPtr>,
    L: Staged<Out = u64>,
{
    type Out = R;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // A slice built from raw parts is a fat value directly — no stack slot.
        let ptr = self.ptr.codegen(ctx);
        let len = self.len.codegen(ctx);
        Value::fat(ptr.leaf(), len.leaf())
    }
}

/// Build a shared raw slice descriptor from a typed pointer and element length.
///
/// The result is a [`RawSlice<T>`] — a *raw* descriptor. It carries no
/// provenance claim, so it stops at [`SliceOps`](crate::slice::SliceOps); use
/// [`assume_shared`](crate::slice::RawSliceOps::assume_shared) to cross into a
/// trusted slice.
///
/// # Safety
///
/// The pointer must be aligned and valid for `len` initialized elements for the
/// full duration of every generated-code use. The memory must not be mutated
/// while an extern call holds the resulting shared slice.
pub unsafe fn slice_from_raw_parts<T, P, L>(
    ptr: P,
    len: L,
) -> SliceFromRawParts<P, L::Staged, RawSlice<T>>
where
    T: StagedType,
    P: Staged<Out = SPtr<T>>,
    L: IntoStaged<u64>,
{
    SliceFromRawParts {
        ptr,
        len: len.into_staged(),
        _out: PhantomData,
    }
}

/// Build a *mutable* raw slice descriptor from a typed mutable pointer and
/// element length — the mutable twin the shared constructor previously lacked.
///
/// # Safety
///
/// The pointer must be aligned and valid for `len` initialized elements, and
/// exclusively writable, for the full duration of every generated-code use.
pub unsafe fn slice_from_raw_parts_mut<T, P, L>(
    ptr: P,
    len: L,
) -> SliceFromRawParts<P, L::Staged, RawSliceMut<T>>
where
    T: StagedType,
    P: Staged<Out = SMutPtr<T>>,
    L: IntoStaged<u64>,
{
    SliceFromRawParts {
        ptr,
        len: len.into_staged(),
        _out: PhantomData,
    }
}

// =============================================================================
// StackBytes: bake host bytes into a kernel-frame stack slot
// =============================================================================

/// A byte literal materialized into the kernel's own stack frame: the bytes are
/// emitted as `iconst` stores at codegen and live for the whole kernel call.
///
/// Use this — never a baked host pointer — when literal bytes must reach stage-1
/// code (e.g. an extern `&[u8]` param). A host address captured at codegen dangles
/// once the codegen-time owner (a cloned `Expr`, say) drops, long before the JIT
/// kernel runs. Returns a typed `SPtr<u8>` to the slot; pair it with the length
/// via [`slice_from_raw_parts`] to form a `&[u8]`.
#[derive(Clone)]
pub struct StackBytes {
    bytes: Vec<u8>,
}

impl Staged for StackBytes {
    type Out = SPtr<u8>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let n = self.bytes.len();
        // Round the slot up to a whole number of 8-byte words (min one word, so a
        // zero-length literal still has a valid, non-empty slot to address).
        let slot_len = ((n + 7) & !7).max(8);
        let slot = ctx.alloc_stack_slot(slot_len as u32, 3);
        let addr = ctx.stack_addr(slot, 0);
        let mut off = 0;
        while off < slot_len {
            let mut word = [0u8; 8];
            for (j, w) in word.iter_mut().enumerate() {
                if off + j < n {
                    *w = self.bytes[off + j];
                }
            }
            let v = ctx.iconst(ScalarType::I64, u64::from_le_bytes(word) as i64);
            ctx.store(v, addr, off as i32);
            off += 8;
        }
        Value::scalar(addr)
    }
}

/// Bake `bytes` into the kernel's stack frame; returns a typed `SPtr<u8>` to the
/// slot. See [`StackBytes`].
pub fn stack_bytes(bytes: &[u8]) -> StackBytes {
    StackBytes {
        bytes: bytes.to_vec(),
    }
}

// =============================================================================
// StackArray: reserve a typed kernel-frame stack slot for runtime scratch
// =============================================================================

/// A fresh, **uninitialised** stack slot for `len` values of `T`, aligned for `T`, as a
/// `SMutPtr<T>` to the first. Allocated once in the frame,
/// so evaluating this inside a loop reuses the same slot every iteration (bind it once
/// and reuse the pointer). Its contents are undefined until the kernel writes them.
///
/// Typed, so the slot is aligned for what it holds: there is no untyped byte scratch
/// to re-type with an over-aligning cast.
pub struct StackArray<T> {
    len: usize,
    _t: PhantomData<fn() -> T>,
}

impl<T: StagedType> Staged for StackArray<T> {
    type Out = SMutPtr<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // Host memory, so the Rust layout of the runtime value: for an `Opaque<T>` that
        // is `T`'s, not a pointer's.
        let size = (std::mem::size_of::<T::RuntimeValue>() * self.len).max(1);
        let align_shift = std::mem::align_of::<T::RuntimeValue>().trailing_zeros() as u8;
        let slot = ctx.alloc_stack_slot(size as u32, align_shift);
        Value::scalar(ctx.stack_addr(slot, 0))
    }
}

/// Reserve uninitialised stack room for `len` values of `T`. See [`StackArray`].
pub fn stack_array<T: StagedType>(len: usize) -> StackArray<T> {
    StackArray {
        len,
        _t: PhantomData,
    }
}

// =============================================================================
// ExternFn trait - Metadata for external functions
// =============================================================================

mod extern_args_sealed {
    pub trait Sealed {}
}

/// A sealed tuple of staged parameter types for an [`ExternFn`].
///
/// Implementations are provided for `()` and tuples up to arity eight. Keeping
/// this sealed ensures that the type-level signature is always derived from
/// the staged parameter types.
pub trait ExternArgs: extern_args_sealed::Sealed {
    /// Number of logical parameters in the tuple.
    const LEN: usize;
}

impl extern_args_sealed::Sealed for () {}

impl ExternArgs for () {
    const LEN: usize = 0;
}

macro_rules! impl_extern_args {
    ($len:literal; $($T:ident),+) => {
        impl<$($T: StagedType),+> extern_args_sealed::Sealed for ($($T,)+) {}

        impl<$($T: StagedType),+> ExternArgs for ($($T,)+) {
            const LEN: usize = $len;
        }
    };
}

impl_extern_args!(1; A);
impl_extern_args!(2; A, B);
impl_extern_args!(3; A, B, C);
impl_extern_args!(4; A, B, C, D);
impl_extern_args!(5; A, B, C, D, E);
impl_extern_args!(6; A, B, C, D, E, F);
impl_extern_args!(7; A, B, C, D, E, F, G);
impl_extern_args!(8; A, B, C, D, E, F, G, H);

/// Trait implemented by types generated by `#[extern_fn]` macro.
///
/// This trait provides all metadata needed to register and call an external
/// function from JIT code.
///
/// # Safety
///
/// Implementations must ensure that:
/// - `Args` and `Ret` exactly match the function's ABI, including preserving
///   Rust shared and mutable references as `SRef` and `SRefMut` markers.
/// - `FN_PTR` points to a valid `extern "C"` function with the declared signature
pub unsafe trait ExternFn {
    /// The complete staged parameter signature.
    type Args: ExternArgs;

    /// The staged return type. Lets `call_externN` derive its `Out` from the
    /// function's own signature, so callers never restate it.
    type Ret: StagedType;

    /// Function name (for debugging and symbol resolution)
    const NAME: &'static str;

    /// Number of parameters
    const NUM_PARAMS: usize = <Self::Args as ExternArgs>::LEN;

    /// Function pointer as raw bytes
    const FN_PTR: *const u8;
}

/// An [`ExternFn`] whose target can be invoked by safe Rust when every value in
/// its typed signature is valid.
///
/// Unsafe `extern "C"` functions intentionally do not implement this trait and
/// must be staged through a `call_externN_unchecked` constructor.
///
/// A staged reference argument lives only for the call, so `#[extern_fn]` refuses a
/// signature that names a lifetime: `&'static i64` would let the fn keep it.
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// #[extern_fn]
/// pub fn stash(x: &'static i64) -> i64 { *x }
/// ```
///
/// ```
/// use rust_lms::prelude::*;
///
/// #[extern_fn]
/// pub fn read(x: &i64) -> i64 { *x }
/// ```
///
/// # Safety
///
/// `FN_PTR` must point to a safe `extern "C"` function with the exact `Args` and
/// `Ret` declared by [`ExternFn`].
pub unsafe trait SafeExternFn: ExternFn {}

/// An [`ExternFn`] that would be a [`SafeExternFn`] but returns a reference, or a type
/// with an elided lifetime (`&T`, `&mut T`, `&[T]`, `BorrowedIter<'_, T>`): what it
/// returns borrows from its reference arguments. `#[extern_fn]` refuses a signature
/// that names a lifetime, so Rust's elision ties the result to the one argument that
/// has one.
///
/// Such a result is valid only until that argument is next used, so a kernel takes it
/// through a lend ([`Ctx::lend1`](crate::ctx::Ctx::lend1), an iterator's `iter1_lent`),
/// which holds the borrow of the argument for as long as the result is in use.
///
/// # Safety
///
/// As [`SafeExternFn`], except for the result: `Ret` borrows from the arguments only.
pub unsafe trait LendingExternFn: ExternFn {}

// =============================================================================
// ExternRef<S> - Handle to an external function
// =============================================================================

/// A reference to an external function that can be called from staged code.
///
/// This is analogous to `FunRef` but for external functions. It stores the
/// Cranelift FuncRef after the function has been imported into the module.
pub struct ExternRef<S: ExternFn> {
    /// Index into the extern function table (assigned during compilation)
    pub(crate) extern_id: usize,
    _phantom: PhantomData<S>,
}

// A handle is just an index, so it is always Copy regardless of `S` (a `S: Copy`
// bound from `#[derive]` would leak into every holder, and the generated extern
// marker structs are not `Copy`).
impl<S: ExternFn> Clone for ExternRef<S> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S: ExternFn> Copy for ExternRef<S> {}

impl<S: ExternFn> ExternRef<S> {
    pub(crate) fn new(extern_id: usize) -> Self {
        ExternRef {
            extern_id,
            _phantom: PhantomData,
        }
    }
}

// =============================================================================
// CallExtern - Expression for calling external functions
// =============================================================================

/// A no-code representation cast used after an extern-argument conversion has
/// established that two staged markers have the same ABI.
#[doc(hidden)]
pub struct ExternArgCast<A, T> {
    arg: A,
    _expected: PhantomData<T>,
}

impl<A, T> ExternArgCast<A, T> {
    /// `arg` as a `T`, which the caller has checked has `arg`'s ABI.
    pub(crate) fn new(arg: A) -> Self {
        Self {
            arg,
            _expected: PhantomData,
        }
    }
}

impl<A, T> Staged for ExternArgCast<A, T>
where
    A: Staged,
    T: StagedType,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // The conversion that built this cast established the two markers' common ABI.
        self.arg.codegen(ctx).retype()
    }
}

/// Convert a value into the exact staged marker required by a safe extern
/// parameter.
///
/// Ordinary staged expressions pass through unchanged. Borrowing a mutable
/// reference variable creates a single-use occurrence for this call, so the
/// original unique handle can be reborrowed by a later, sequenced call.
///
/// Only a staged call converts an argument: the conversion takes a token no other crate
/// can make. Called directly, `(&mut v).into_extern_arg()` would hand out a second
/// handle to `v`'s unique reference (or a `Copy` shared one) that outlives the call.
pub trait IntoExternArg<T: StagedType> {
    type Staged: Staged<Out = T>;

    #[doc(hidden)]
    fn into_extern_arg(self, token: ArgToken) -> Self::Staged;
}

mod arg_token {
    /// The token [`IntoExternArg`](super::IntoExternArg) conversions take: a public type
    /// in a private module, so another crate can neither name it nor make one.
    #[derive(Clone, Copy)]
    pub struct ArgToken(pub(crate) ());
}
pub(crate) use arg_token::ArgToken;

impl<A, T> IntoExternArg<T> for A
where
    A: Staged<Out = T>,
    T: StagedType,
{
    type Staged = A;

    fn into_extern_arg(self, _: ArgToken) -> Self::Staged {
        self
    }
}

impl<T> IntoExternArg<SRefMut<T>> for &mut Var<SRefMut<T>>
where
    T: StagedType,
{
    type Staged = VarUse<SRefMut<T>>;

    fn into_extern_arg(self, _: ArgToken) -> Self::Staged {
        self.use_once()
    }
}

impl<T> IntoExternArg<SRef<T>> for &mut Var<SRefMut<T>>
where
    T: StagedType,
{
    type Staged = ExternArgCast<VarUse<SRefMut<T>>, SRef<T>>;

    fn into_extern_arg(self, _: ArgToken) -> Self::Staged {
        ExternArgCast {
            arg: self.use_once(),
            _expected: PhantomData,
        }
    }
}

/// A typed unique reference passed where the extern declares `&mut T`, which
/// `#[extern_fn]` stages as `SRefMut<Opaque<T>>`: the referent is the same `T`, so
/// only the marker changes. For host state a kernel reads by field and hands back to
/// its owner's externs (an `SVec`'s vector, say).
impl<T> IntoExternArg<SRefMut<Opaque<T>>> for &mut Var<SRefMut<T>>
where
    T: StagedType<RuntimeValue = T>,
{
    type Staged = ExternArgCast<VarUse<SRefMut<T>>, SRefMut<Opaque<T>>>;

    fn into_extern_arg(self, _: ArgToken) -> Self::Staged {
        ExternArgCast {
            arg: self.use_once(),
            _expected: PhantomData,
        }
    }
}

/// As above, for an extern that declares `&T`.
impl<T> IntoExternArg<SRef<Opaque<T>>> for &mut Var<SRefMut<T>>
where
    T: StagedType<RuntimeValue = T>,
{
    type Staged = ExternArgCast<VarUse<SRefMut<T>>, SRef<Opaque<T>>>;

    fn into_extern_arg(self, _: ArgToken) -> Self::Staged {
        ExternArgCast {
            arg: self.use_once(),
            _expected: PhantomData,
        }
    }
}

impl<T> IntoExternArg<SRefMut<Slice<T>>> for &mut Var<SRefMut<Slice<T>>>
where
    T: StagedType,
{
    type Staged = VarUse<SRefMut<Slice<T>>>;

    fn into_extern_arg(self, _: ArgToken) -> Self::Staged {
        self.use_once()
    }
}

impl<T> IntoExternArg<SRef<Slice<T>>> for &mut Var<SRefMut<Slice<T>>>
where
    T: StagedType,
{
    type Staged = ExternArgCast<VarUse<SRefMut<Slice<T>>>, SRef<Slice<T>>>;

    fn into_extern_arg(self, _: ArgToken) -> Self::Staged {
        ExternArgCast {
            arg: self.use_once(),
            _expected: PhantomData,
        }
    }
}

mod unchecked_arg_sealed {
    /// `Self` and `E` lower to identical argument ABI values: the crate's list below.
    pub trait Sealed<E> {}
}

/// ABI compatibility accepted only by `call_externN_unchecked`: `Self` lowers to the same
/// argument ABI value as `Expected`. Sealed: the pairs are the crate's own claims. This
/// witnesses representation only; the unchecked call's caller must still establish
/// pointer validity, lifetime, and aliasing for any reference target.
#[doc(hidden)]
pub trait UncheckedExternArg<Expected: StagedType>: StagedType {}

impl<T: StagedType + unchecked_arg_sealed::Sealed<E>, E: StagedType> UncheckedExternArg<E> for T {}

impl<T: StagedType> unchecked_arg_sealed::Sealed<T> for T {}

impl<T: StagedType> unchecked_arg_sealed::Sealed<SRef<T>> for SPtr<T> {}
impl<T: StagedType> unchecked_arg_sealed::Sealed<SRef<T>> for SMutPtr<T> {}
impl<T: StagedType> unchecked_arg_sealed::Sealed<SRefMut<T>> for SMutPtr<T> {}
impl<T: StagedType> unchecked_arg_sealed::Sealed<SRef<T>> for SRefMut<T> {}

impl<T: StagedType> unchecked_arg_sealed::Sealed<SRef<Slice<T>>> for RawSlice<T> {}
impl<T: StagedType> unchecked_arg_sealed::Sealed<SRef<Slice<T>>> for RawSliceMut<T> {}
impl<T: StagedType> unchecked_arg_sealed::Sealed<SRefMut<Slice<T>>> for RawSliceMut<T> {}
impl<T: StagedType> unchecked_arg_sealed::Sealed<SRef<Slice<T>>> for SRefMut<Slice<T>> {}

// The reverse direction: a slice reference handed to an extern declared with
// `FatSlice<T>`/`FatSliceMut<T>`. Both lower to the identical `(ptr, len)`
// argument pair.
impl<T: StagedType> unchecked_arg_sealed::Sealed<RawSlice<T>> for SRef<Slice<T>> {}
impl<T: StagedType> unchecked_arg_sealed::Sealed<RawSlice<T>> for SRefMut<Slice<T>> {}
impl<T: StagedType> unchecked_arg_sealed::Sealed<RawSliceMut<T>> for SRefMut<Slice<T>> {}

/// Call an external function with 0 arguments. `Out` is the function's own
/// return type (`S::Ret`), so callers never restate it.
pub struct CallExtern0<S: ExternFn> {
    func: ExternRef<S>,
}

impl<S> Staged for CallExtern0<S>
where
    S: ExternFn<Args = ()>,
{
    type Out = S::Ret;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let func_ref = ctx.declare_extern_func(self.func.extern_id);
        Value::from_raw(emit_extern_call::<S::Ret>(ctx, func_ref, Vec::new()))
    }
}

/// Create a call to an external function with 0 arguments
pub fn call_extern0<S: SafeExternFn<Args = ()>>(func: ExternRef<S>) -> CallExtern0<S> {
    CallExtern0 { func }
}

/// Stage a call to an unsafe zero-argument external function.
///
/// # Safety
///
/// The caller must uphold the target function's safety contract when the
/// generated call executes.
pub unsafe fn call_extern0_unchecked<S: ExternFn<Args = ()>>(func: ExternRef<S>) -> CallExtern0<S> {
    CallExtern0 { func }
}

/// Call an external function with 1 argument. `Out` is `S::Ret`.
pub struct CallExtern1<S: ExternFn, A> {
    func: ExternRef<S>,
    arg: A,
}

impl<S, A, AType> Staged for CallExtern1<S, A>
where
    S: ExternFn<Args = (AType,)>,
    A: Staged,
    A::Out: UncheckedExternArg<AType>,
    AType: StagedType,
{
    type Out = S::Ret;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let func_ref = ctx.declare_extern_func(self.func.extern_id);

        let mut args = Vec::new();
        push_extern_arg::<_, AType>(ctx, &mut args, self.arg);

        Value::from_raw(emit_extern_call::<S::Ret>(ctx, func_ref, args))
    }
}

/// Create a call to a safe external function with one exactly typed argument.
///
/// Functions with a different arity are rejected at compile time:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// #[extern_fn]
/// fn two_args(_: i64, _: i64) {}
///
/// fn main() {
///     let mut compiler = Compiler::new();
///     let function = compiler.extern_fn::<TwoArgsExtern>();
///     let _ = call_extern1(function, Const::<i64>::new(1));
/// }
/// ```
///
/// Same-shaped ABI values with different Rust types are also rejected:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// #[extern_fn]
/// fn takes_u64(_: u64) {}
///
/// fn main() {
///     let mut compiler = Compiler::new();
///     let function = compiler.extern_fn::<TakesU64Extern>();
///     let _ = call_extern1(function, Const::<i64>::new(1));
/// }
/// ```
///
/// Unsafe callbacks require the explicit unchecked constructor:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// #[extern_fn]
/// unsafe fn read_pointer(_: *const i64) -> i64 { 0 }
///
/// fn main() {
///     let mut compiler = Compiler::new();
///     let function = compiler.extern_fn::<ReadPointerExtern>();
///     let pointer = const_ptr::<i64>(std::ptr::null());
///     let _ = call_extern1(function, pointer);
/// }
/// ```
///
/// A raw pointer cannot satisfy a safe reference parameter:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// #[extern_fn]
/// fn read_borrow(value: &i64) -> i64 { *value }
///
/// fn main() {
///     let mut compiler = Compiler::new();
///     let function = compiler.extern_fn::<ReadBorrowExtern>();
///     let pointer = const_ptr::<Opaque<i64>>(std::ptr::null());
///     let _ = call_extern1(function, pointer);
/// }
/// ```
///
pub fn call_extern1<S, A, AType>(func: ExternRef<S>, arg: A) -> CallExtern1<S, A::Staged>
where
    S: SafeExternFn<Args = (AType,)>,
    A: IntoExternArg<AType>,
    AType: StagedType,
{
    CallExtern1 {
        func,
        arg: arg.into_extern_arg(ArgToken(())),
    }
}

/// Stage a call to an unsafe one-argument external function.
///
/// # Safety
///
/// The caller must uphold the target function's safety contract when the
/// generated call executes. When the staged argument marker differs from the
/// declared extern marker, the caller must additionally establish the pointer
/// validity, lifetime, and aliasing required by the declared marker.
pub unsafe fn call_extern1_unchecked<S, A, AType>(func: ExternRef<S>, arg: A) -> CallExtern1<S, A>
where
    S: ExternFn<Args = (AType,)>,
    A: Staged,
    A::Out: UncheckedExternArg<AType>,
    AType: StagedType,
{
    CallExtern1 { func, arg }
}

/// Call an external function with 2 arguments. `Out` is `S::Ret`.
pub struct CallExtern2<S: ExternFn, A, B> {
    func: ExternRef<S>,
    arg0: A,
    arg1: B,
}

impl<S, A, B, AType, BType> Staged for CallExtern2<S, A, B>
where
    S: ExternFn<Args = (AType, BType)>,
    A: Staged,
    B: Staged,
    A::Out: UncheckedExternArg<AType>,
    B::Out: UncheckedExternArg<BType>,
    AType: StagedType,
    BType: StagedType,
{
    type Out = S::Ret;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let func_ref = ctx.declare_extern_func(self.func.extern_id);

        let mut args = Vec::new();
        push_extern_arg::<_, AType>(ctx, &mut args, self.arg0);
        push_extern_arg::<_, BType>(ctx, &mut args, self.arg1);

        Value::from_raw(emit_extern_call::<S::Ret>(ctx, func_ref, args))
    }
}

/// Create a call to an external function with 2 arguments.
///
/// A staged mutable reference is reborrowed for the call. Rust therefore
/// rejects using the same unique handle for two mutable parameters:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// #[extern_fn]
/// fn two_mut(_: &mut i64, _: &mut i64) {}
///
/// let mut compiler = Compiler::new();
/// let function = compiler.extern_fn::<TwoMutExtern>();
/// let _kernel = compiler.fun1(
///     "aliased",
///     |_ctx, mut value: Var<SRefMut<Opaque<i64>>>| {
///         call_extern2(function, &mut value, &mut value)
///     },
/// );
/// ```
pub fn call_extern2<S, A, B, AType, BType>(
    func: ExternRef<S>,
    arg0: A,
    arg1: B,
) -> CallExtern2<S, A::Staged, B::Staged>
where
    S: SafeExternFn<Args = (AType, BType)>,
    A: IntoExternArg<AType>,
    B: IntoExternArg<BType>,
    AType: StagedType,
    BType: StagedType,
{
    CallExtern2 {
        func,
        arg0: arg0.into_extern_arg(ArgToken(())),
        arg1: arg1.into_extern_arg(ArgToken(())),
    }
}

/// Stage a call to an unsafe two-argument external function.
///
/// # Safety
///
/// The caller must uphold the target function's safety contract when the
/// generated call executes. When a staged argument marker differs from its
/// declared extern marker, the caller must additionally establish the pointer
/// validity, lifetime, and aliasing required by the declared marker.
pub unsafe fn call_extern2_unchecked<S, A, B, AType, BType>(
    func: ExternRef<S>,
    arg0: A,
    arg1: B,
) -> CallExtern2<S, A, B>
where
    S: ExternFn<Args = (AType, BType)>,
    A: Staged,
    B: Staged,
    A::Out: UncheckedExternArg<AType>,
    B::Out: UncheckedExternArg<BType>,
    AType: StagedType,
    BType: StagedType,
{
    CallExtern2 { func, arg0, arg1 }
}

/// Append a pointer to `arg`'s canonical ABI storage to `args`.
fn push_extern_arg<A, AType>(ctx: &mut CompilationContext, args: &mut Vec<ValueId>, arg: A)
where
    A: Staged,
    A::Out: UncheckedExternArg<AType>,
    AType: StagedType,
{
    let arg_value = arg.codegen(ctx);
    // Materialize to the arg's ABI leaf: a scalar passes through; a fat (slice) value becomes
    // a pointer to a `{ptr,len}` stack slot — exactly the storage a slice extern arg expects.
    let arg_leaf = ctx.materialize_value::<AType>(Value::into_raw(arg_value));
    push_extern_value::<AType>(ctx, args, arg_leaf);
}

pub(crate) fn push_extern_value<T: StagedType>(
    ctx: &mut CompilationContext,
    args: &mut Vec<ValueId>,
    value: ValueId,
) {
    if matches!(Shape::of::<T>(), Shape::Leaves(_) | Shape::Memory { .. }) {
        args.push(value);
    } else {
        let stack_slot = ctx.alloc_stack_slot(
            (T::size_of() as u32).max(1),
            T::align_of().trailing_zeros() as u8,
        );
        let slot_ptr = ctx.stack_addr(stack_slot, 0);
        if T::size_of() != 0 {
            ctx.store(value, slot_ptr, 0);
        }
        args.push(slot_ptr);
    }
}

/// Call a Rust-generated thunk through the canonical storage-pointer ABI.
pub(crate) fn emit_extern_call<Ret: StagedType>(
    ctx: &mut CompilationContext,
    func_ref: FuncRefId,
    mut args: Vec<ValueId>,
) -> RawValue {
    let stack_slot = ctx.alloc_stack_slot(
        (Ret::size_of() as u32).max(1),
        Ret::align_of().trailing_zeros() as u8,
    );
    let output_ptr = ctx.stack_addr(stack_slot, 0);
    args.push(output_ptr);
    ctx.call(func_ref, &args);

    ctx.load_result(Shape::of::<Ret>(), output_ptr)
}

/// Call an external function with 3 arguments. `Out` is `S::Ret`.
pub struct CallExtern3<S: ExternFn, A, B, C> {
    func: ExternRef<S>,
    arg0: A,
    arg1: B,
    arg2: C,
}

impl<S, A, B, C, AType, BType, CType> Staged for CallExtern3<S, A, B, C>
where
    S: ExternFn<Args = (AType, BType, CType)>,
    A: Staged,
    B: Staged,
    C: Staged,
    A::Out: UncheckedExternArg<AType>,
    B::Out: UncheckedExternArg<BType>,
    C::Out: UncheckedExternArg<CType>,
    AType: StagedType,
    BType: StagedType,
    CType: StagedType,
{
    type Out = S::Ret;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let func_ref = ctx.declare_extern_func(self.func.extern_id);

        let mut args = Vec::new();
        push_extern_arg::<_, AType>(ctx, &mut args, self.arg0);
        push_extern_arg::<_, BType>(ctx, &mut args, self.arg1);
        push_extern_arg::<_, CType>(ctx, &mut args, self.arg2);

        Value::from_raw(emit_extern_call::<S::Ret>(ctx, func_ref, args))
    }
}

/// Create a call to an external function with 3 arguments.
pub fn call_extern3<S, A, B, C, AType, BType, CType>(
    func: ExternRef<S>,
    arg0: A,
    arg1: B,
    arg2: C,
) -> CallExtern3<S, A::Staged, B::Staged, C::Staged>
where
    S: SafeExternFn<Args = (AType, BType, CType)>,
    A: IntoExternArg<AType>,
    B: IntoExternArg<BType>,
    C: IntoExternArg<CType>,
    AType: StagedType,
    BType: StagedType,
    CType: StagedType,
{
    CallExtern3 {
        func,
        arg0: arg0.into_extern_arg(ArgToken(())),
        arg1: arg1.into_extern_arg(ArgToken(())),
        arg2: arg2.into_extern_arg(ArgToken(())),
    }
}

/// Stage a call to an unsafe three-argument external function.
///
/// # Safety
///
/// The caller must uphold the target function's safety contract when the
/// generated call executes. When a staged argument marker differs from its
/// declared extern marker, the caller must additionally establish the pointer
/// validity, lifetime, and aliasing required by the declared marker.
pub unsafe fn call_extern3_unchecked<S, A, B, C, AType, BType, CType>(
    func: ExternRef<S>,
    arg0: A,
    arg1: B,
    arg2: C,
) -> CallExtern3<S, A, B, C>
where
    S: ExternFn<Args = (AType, BType, CType)>,
    A: Staged,
    B: Staged,
    C: Staged,
    A::Out: UncheckedExternArg<AType>,
    B::Out: UncheckedExternArg<BType>,
    C::Out: UncheckedExternArg<CType>,
    AType: StagedType,
    BType: StagedType,
    CType: StagedType,
{
    CallExtern3 {
        func,
        arg0,
        arg1,
        arg2,
    }
}

/// Call an external function with 4 arguments. `Out` is `S::Ret`.
pub struct CallExtern4<S: ExternFn, A, B, C, D> {
    func: ExternRef<S>,
    arg0: A,
    arg1: B,
    arg2: C,
    arg3: D,
}

impl<S, A, B, C, D, AType, BType, CType, DType> Staged for CallExtern4<S, A, B, C, D>
where
    S: ExternFn<Args = (AType, BType, CType, DType)>,
    A: Staged,
    B: Staged,
    C: Staged,
    D: Staged,
    A::Out: UncheckedExternArg<AType>,
    B::Out: UncheckedExternArg<BType>,
    C::Out: UncheckedExternArg<CType>,
    D::Out: UncheckedExternArg<DType>,
    AType: StagedType,
    BType: StagedType,
    CType: StagedType,
    DType: StagedType,
{
    type Out = S::Ret;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let func_ref = ctx.declare_extern_func(self.func.extern_id);

        let mut args = Vec::new();
        push_extern_arg::<_, AType>(ctx, &mut args, self.arg0);
        push_extern_arg::<_, BType>(ctx, &mut args, self.arg1);
        push_extern_arg::<_, CType>(ctx, &mut args, self.arg2);
        push_extern_arg::<_, DType>(ctx, &mut args, self.arg3);

        Value::from_raw(emit_extern_call::<S::Ret>(ctx, func_ref, args))
    }
}

/// Create a call to an external function with 4 arguments.
#[allow(clippy::too_many_arguments)]
pub fn call_extern4<S, A, B, C, D, AType, BType, CType, DType>(
    func: ExternRef<S>,
    arg0: A,
    arg1: B,
    arg2: C,
    arg3: D,
) -> CallExtern4<S, A::Staged, B::Staged, C::Staged, D::Staged>
where
    S: SafeExternFn<Args = (AType, BType, CType, DType)>,
    A: IntoExternArg<AType>,
    B: IntoExternArg<BType>,
    C: IntoExternArg<CType>,
    D: IntoExternArg<DType>,
    AType: StagedType,
    BType: StagedType,
    CType: StagedType,
    DType: StagedType,
{
    CallExtern4 {
        func,
        arg0: arg0.into_extern_arg(ArgToken(())),
        arg1: arg1.into_extern_arg(ArgToken(())),
        arg2: arg2.into_extern_arg(ArgToken(())),
        arg3: arg3.into_extern_arg(ArgToken(())),
    }
}

/// Stage a call to an unsafe four-argument external function.
///
/// # Safety
///
/// The caller must uphold the target function's safety contract when the
/// generated call executes. When a staged argument marker differs from its
/// declared extern marker, the caller must additionally establish the pointer
/// validity, lifetime, and aliasing required by the declared marker.
#[allow(clippy::too_many_arguments)]
pub unsafe fn call_extern4_unchecked<S, A, B, C, D, AType, BType, CType, DType>(
    func: ExternRef<S>,
    arg0: A,
    arg1: B,
    arg2: C,
    arg3: D,
) -> CallExtern4<S, A, B, C, D>
where
    S: ExternFn<Args = (AType, BType, CType, DType)>,
    A: Staged,
    B: Staged,
    C: Staged,
    D: Staged,
    A::Out: UncheckedExternArg<AType>,
    B::Out: UncheckedExternArg<BType>,
    C::Out: UncheckedExternArg<CType>,
    D::Out: UncheckedExternArg<DType>,
    AType: StagedType,
    BType: StagedType,
    CType: StagedType,
    DType: StagedType,
{
    CallExtern4 {
        func,
        arg0,
        arg1,
        arg2,
        arg3,
    }
}

// Additional CallExternN types can be generated via macro if needed

// =============================================================================
// Lending calls: what a lend scope or a lent iterator stages
// =============================================================================

/// A call to a one-argument [`LendingExternFn`]. Its result borrows from `arg`: the
/// caller (a lend) holds that borrow while the result is in use.
pub(crate) fn lending_call1<S, A, AType>(func: ExternRef<S>, arg: A) -> CallExtern1<S, A::Staged>
where
    S: LendingExternFn<Args = (AType,)>,
    A: IntoExternArg<AType>,
    AType: StagedType,
{
    CallExtern1 {
        func,
        arg: arg.into_extern_arg(ArgToken(())),
    }
}

/// A call to a two-argument [`LendingExternFn`] (see [`lending_call1`]).
pub(crate) fn lending_call2<S, A, B, AType, BType>(
    func: ExternRef<S>,
    arg0: A,
    arg1: B,
) -> CallExtern2<S, A::Staged, B::Staged>
where
    S: LendingExternFn<Args = (AType, BType)>,
    A: IntoExternArg<AType>,
    B: IntoExternArg<BType>,
    AType: StagedType,
    BType: StagedType,
{
    CallExtern2 {
        func,
        arg0: arg0.into_extern_arg(ArgToken(())),
        arg1: arg1.into_extern_arg(ArgToken(())),
    }
}

// =============================================================================
// Thunk helpers: a slice crosses the kernel boundary as its `(ptr, len)` pair
// =============================================================================

/// The kernel's slice argument at `arg`, a `(ptr, len)` pair, as a `&[T]`.
///
/// # Safety
/// `arg` points at the `(ptr, len)` of a staged `SRef<Slice<T>>`: `len` initialized `T`s,
/// shared for `'a`.
#[doc(hidden)]
pub unsafe fn slice_arg<'a, T>(arg: *const u8) -> &'a [T] {
    // SAFETY: the caller's contract. A staged slice is a `FatSlice`'s `(ptr, len)`.
    let pair = unsafe { arg.cast::<FatSlice<T>>().read() };
    if pair.len == 0 {
        // An empty staged slice may carry any address; `&[]` needs a non-null one.
        return &[];
    }
    // SAFETY: the caller's contract.
    unsafe { slice::from_raw_parts(pair.ptr, pair.len) }
}

/// [`slice_arg`] for a staged `SRefMut<Slice<T>>`, unique for `'a`.
///
/// # Safety
/// As [`slice_arg`], and no other reference to the elements is used for `'a`.
#[doc(hidden)]
pub unsafe fn slice_mut_arg<'a, T>(arg: *const u8) -> &'a mut [T] {
    // SAFETY: the caller's contract.
    let pair = unsafe { arg.cast::<FatSliceMut<T>>().read() };
    if pair.len == 0 {
        return &mut [];
    }
    // SAFETY: the caller's contract.
    unsafe { slice::from_raw_parts_mut(pair.ptr, pair.len) }
}

/// Write `value` at `out` as the `(ptr, len)` pair a kernel reads a slice result from.
///
/// # Safety
/// `out` is valid for a 16-byte, 8-aligned write.
#[doc(hidden)]
pub unsafe fn slice_result<T>(out: *mut u8, value: &[T]) {
    // SAFETY: the caller's contract.
    unsafe { out.cast::<FatSlice<T>>().write(FatSlice::from_slice(value)) }
}

/// [`slice_result`] for a `&mut [T]`.
///
/// # Safety
/// As [`slice_result`].
#[doc(hidden)]
pub unsafe fn slice_mut_result<T>(out: *mut u8, value: &mut [T]) {
    // SAFETY: the caller's contract.
    unsafe {
        out.cast::<FatSliceMut<T>>()
            .write(FatSliceMut::from_slice(value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fat_slice_from_slice() {
        let data = [1i64, 2, 3, 4, 5];
        let fat = FatSlice::from_slice(&data);

        assert_eq!(fat.len(), 5);
        assert_eq!(fat.as_ptr(), data.as_ptr());
        assert!(!fat.is_empty());

        // SAFETY: `data` is alive and unchanged.
        unsafe {
            assert_eq!(fat.as_slice(), &data);
        }
    }

    #[test]
    fn test_fat_slice_empty() {
        let data: [i64; 0] = [];
        let fat = FatSlice::from_slice(&data);

        assert_eq!(fat.len(), 0);
        assert!(fat.is_empty());
    }

    #[test]
    fn test_fat_slice_layout() {
        // Verify FatSlice is exactly 16 bytes (2 x 8 bytes)
        assert_eq!(std::mem::size_of::<FatSlice<i64>>(), 16);
        assert_eq!(std::mem::align_of::<FatSlice<i64>>(), 8);

        assert_eq!(std::mem::size_of::<FatSliceMut<i64>>(), 16);
        assert_eq!(std::mem::align_of::<FatSliceMut<i64>>(), 8);
    }
}
