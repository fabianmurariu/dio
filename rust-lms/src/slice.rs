//! Slice support for staged computations.
//!
//! This module provides:
//! - `Slice<T>`: Marker type for dynamically-sized slices (DST)
//! - `SRef<Slice<T>>`: Immutable slice reference (`&[T]`) - 16-byte fat pointer
//! - `SRefMut<Slice<T>>`: Mutable slice reference (`&mut [T]`) - 16-byte fat pointer
//!
//! # Fat Pointer Layout
//!
//! A slice reference is a fat pointer with layout:
//! ```text
//! offset 0: ptr (*const T / *mut T) - pointer to first element
//! offset 8: len (usize)             - number of elements
//! ```
//!
//! At generated-function boundaries, a pointer to this descriptor is passed.
//!
//! # Canonical Staged representation
//!
//! Within the staged graph, a slice's `codegen` value is `Value::Leaves([ptr, len])`.
//! Both leaves remain in SSA registers through variables, sub-slicing, and slice ops.
//! The pair is materialized as a descriptor only when it crosses the private function or
//! extern ABI, and loaded back into a fat value on entry.
//!
//! # Example
//!
//! ```ignore
//! // Sum all elements in a slice
//! let sum = compiler.fun1("sum", |ctx, arr: Var<SRef<Slice<i64>>>| {
//!     let total = ctx.var(0i64);
//!     arr.staged_iter().for_each(ctx, move |ctx, elem| {
//!         ctx.store(total, add(total, elem));
//!     });
//!     total
//! });
//! ```

use crate::{
    ctx::Ctx,
    ffi::{RawSlice, RawSliceMut},
    refer::{SMutPtr, SPtr, SRef, SRefMut},
    staged::{CompilationContext, DynStaged, IntoStaged, Staged, Value, ValueId, Var, VarUse},
    staged_opt::StagedOpt,
    types::{CopyType, DirectValue, IntCmp, RuntimeParam, RuntimeResult, ScalarType, StagedType},
};
use std::marker::PhantomData;

// =============================================================================
// Slice<T>: DST Marker Type
// =============================================================================

/// Marker type for dynamically-sized slices.
///
/// `Slice<T>` is a DST (dynamically sized type) and cannot exist by itself.
/// It must always be behind a reference:
/// - `SRef<Slice<T>>` = `&[T]`
/// - `SRefMut<Slice<T>>` = `&mut [T]`
///
/// Note: `Slice<T>` intentionally does NOT implement `StagedType`.
/// This ensures that `Var<Slice<T>>` is not valid (just like `[T]` in Rust).
/// Only `Var<SRef<Slice<T>>>` and `Var<SRefMut<Slice<T>>>` are valid.
#[derive(Clone, Copy, Debug)]
pub struct Slice<T: StagedType> {
    _phantom: PhantomData<T>,
}

// =============================================================================
// AsSlice: view any repr-compatible `(ptr, len)` value as a staged slice
// =============================================================================

/// Unsafe layout witness for staged types that can be decoded as a slice
/// descriptor for `T`.
///
/// This trait witnesses only the representation layout. A particular
/// descriptor's pointer validity, alignment, element count, and lifetime are
/// checked by the caller of [`ReprSliceOps::into_raw_slice`].
///
/// # Safety
///
/// The staged representation of `Self` must store a pointer at byte offset 0
/// and a `u64` element count at byte offset 8. The pointer must have the same
/// representation as a pointer to `T`.
///
/// # Sealed
///
/// Implemented only by [`FfiSlice<T>`](crate::ffi::FfiSlice), for its own `T`: the
/// one typed `(ptr, len)` descriptor. Data-layer crates (`arrow-lms`, db4) build
/// their descriptors from `FfiSlice` fields instead of witnessing a layout of their
/// own, so no crate outside rust-lms makes this claim:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// #[repr(C)]
/// #[derive(Clone, Copy, StagedType)]
/// pub struct D { #[staged(SPtr<i64>)] ptr: *const i64, #[staged(u64)] len: usize }
/// unsafe impl SliceRepr<i64> for D {}
/// ```
///
/// `unsafe` on [`ReprSliceOps::into_raw_slice`] remains the read-side boundary: the
/// layout is right by construction, but the buffer's liveness is the caller's claim.
pub unsafe trait SliceRepr<T: StagedType>: StagedType + sealed::Sealed {}

mod sealed {
    /// Keeps [`SliceRepr`](super::SliceRepr) to rust-lms's own descriptor.
    pub trait Sealed {}

    impl<T: crate::types::StagedType> Sealed for crate::ffi::FfiSlice<T> {}
}

/// Re-types a reference to a repr-compatible `(ptr, len)` value as a staged
/// `Slice<T>`.
///
/// This emits no code of its own: it forwards the address of the representation
/// unchanged and lets the normal slice operations load `ptr` and `len` from
/// offsets 0 and 8. Use it for `#[repr(C)]` FFI descriptors whose first two
/// fields are pointer-sized `ptr` and `len` values.
pub struct AsSlice<P, T> {
    repr: P,
    _elem: PhantomData<T>,
}

/// Re-types a raw pointer to a repr-compatible `(ptr, len)` descriptor as a
/// lifetime-free staged [`RawSlice<T>`].
pub struct AsRawSlice<P, T> {
    repr: P,
    _elem: PhantomData<T>,
}

impl<P: Clone, T> Clone for AsRawSlice<P, T> {
    fn clone(&self) -> Self {
        Self {
            repr: self.repr.clone(),
            _elem: PhantomData,
        }
    }
}

impl<P: Copy, T> Copy for AsRawSlice<P, T> {}

impl<P, R, T> Staged for AsRawSlice<P, T>
where
    P: Staged<Out = SPtr<R>>,
    R: SliceRepr<T>,
    T: StagedType,
{
    type Out = RawSlice<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // Reinterpret the pointed-to {ptr,len} descriptor as a slice: load it into a fat value.
        let base = self.repr.codegen(ctx).leaf();
        Value::from_raw(ctx.load_fat(base))
    }
}

/// Extension trait for raw pointers to repr-compatible slice descriptors.
pub trait ReprRawSliceOps<R>: Staged<Out = SPtr<R>> + Sized
where
    R: StagedType,
{
    /// Interpret the pointed-to descriptor as a lifetime-free raw slice.
    ///
    /// # Safety
    ///
    /// The descriptor must contain a pointer that is live and aligned for
    /// reads of `len` initialized values of `T` for every generated-code use.
    unsafe fn into_raw_slice<T>(self) -> AsRawSlice<Self, T>
    where
        T: StagedType,
        R: SliceRepr<T>,
    {
        AsRawSlice {
            repr: self,
            _elem: PhantomData,
        }
    }
}

impl<R, S> ReprRawSliceOps<R> for S
where
    R: StagedType,
    S: Staged<Out = SPtr<R>> + Sized,
{
}

impl<P: Clone, T> Clone for AsSlice<P, T> {
    fn clone(&self) -> Self {
        Self {
            repr: self.repr.clone(),
            _elem: PhantomData,
        }
    }
}

impl<P: Copy, T> Copy for AsSlice<P, T> {}

impl<P, R, T> Staged for AsSlice<P, T>
where
    P: Staged<Out = SRef<R>>,
    R: SliceRepr<T>,
    T: StagedType,
{
    /// **Raw**, not trusted. Reading a `(ptr, len)` out of a valid `&R` is
    /// sound, but says nothing about the buffer that pointer addresses — that
    /// claim belongs to [`RawSliceOps::assume_shared`].
    type Out = RawSlice<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // Reinterpret the pointed-to {ptr,len} descriptor as a slice: load it into a fat value.
        let base = self.repr.codegen(ctx).leaf();
        Value::from_raw(ctx.load_fat(base))
    }
}

/// Extension trait for values that point at a witnessed `(ptr, len)`
/// representation.
///
/// Producing a raw slice is an `unsafe` act, so safe code cannot reach a
/// dereference through the safe extern path:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// #[extern_fn]
/// pub fn doc_sum(data: FatSlice<i64>) -> i64 {
///     unsafe { data.as_slice().iter().sum() }
/// }
///
/// fn chain(compiler: &mut Compiler<'static>) {
///     let ext = compiler.extern_fn::<DocSumExtern>();
///     let _f = compiler.fun1("h", |_c, d: Var<SRef<FfiSlice<i64>>>| {
///         call_extern1(ext, d.into_raw_slice::<i64>())
///     });
/// }
/// ```
///
/// Ordinary staged references cannot be reinterpreted as slices:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn arbitrary_value_is_not_a_slice(value: Var<SRef<i64>>) {
///     let _ = unsafe { value.as_slice::<u8>() };
/// }
/// ```
pub trait ReprSliceOps<R>: Staged<Out = SRef<R>> + Sized
where
    R: StagedType,
{
    /// Read the descriptor as a **raw** slice of `T`.
    ///
    /// # Safety
    ///
    /// The descriptor must contain a pointer that is live and aligned for `len`
    /// values of `T` for the duration of generated execution.
    ///
    /// It is tempting to think this could be safe, since a raw descriptor makes
    /// no claim and every op that *dereferences* one is itself `unsafe`. It
    /// cannot: an extern declared with a `FatSlice<T>` parameter is a
    /// `SafeExternFn` (a plain `#[repr(C)]` struct is not a reference, so the
    /// macro marks it safe), and such an extern dereferences its argument. A
    /// safe constructor here would therefore complete a fully safe path from an
    /// arbitrary descriptor to a dereference. **Producing a `RawSlice` value is
    /// the unsafe act**; that is also why `slice_from_raw_parts` is `unsafe`.
    unsafe fn into_raw_slice<T>(self) -> AsSlice<Self, T>
    where
        T: StagedType,
        R: SliceRepr<T>,
    {
        AsSlice {
            repr: self,
            _elem: PhantomData,
        }
    }
}

impl<R, S> ReprSliceOps<R> for S
where
    R: StagedType,
    S: Staged<Out = SRef<R>> + Sized,
{
}

/// Whether Rust lays out `&[T]` and `&mut [T]` as the (pointer, length) pair that kernels
/// read (the module docs). Rust does not promise this order, though every compiler so far
/// uses it; [`Compiler::compile`](crate::compiler::Compiler::compile) checks it, so a compiler that
/// changed it would stop there rather than run kernels on misread slices. The layout of a
/// slice reference does not depend on its (sized) element type.
pub(crate) fn slice_layout_is_ptr_len() -> bool {
    let data = [0u64; 3];
    let shared: &[u64] = &data[1..];
    // SAFETY: a slice reference is two words (`transmute` checks the size), and reading a
    // pointer's bits as an integer is defined.
    let words: [usize; 2] = unsafe { std::mem::transmute(shared) };
    words == [shared.as_ptr() as usize, shared.len()]
}

// =============================================================================
// StagedType for SRef<Slice<T>> - Immutable Fat Pointer
// =============================================================================

// SAFETY: a (pointer, length) pair: two leaves (`Leaves::fat`), 16 bytes aligned to 8,
// laid out as the module docs say (`slice_layout_is_ptr_len` checks that Rust's
// `&[T]` agrees).
unsafe impl<T: StagedType> StagedType for SRef<Slice<T>> {
    /// A staged slice reference is a `(ptr, len)` descriptor at runtime; the
    /// safe, lifetime-bounded view is `RuntimeResult::Output<'call>`.
    type RuntimeValue = *const [T::RuntimeValue];

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }

    fn size_of() -> usize {
        16 // ptr (8) + len (8)
    }

    fn align_of() -> usize {
        8
    }

    fn leaves() -> Option<crate::types::Leaves> {
        Some(crate::types::Leaves::fat())
    }
}

// SAFETY: a shared slice may be duplicated; its bytes are the pointer and length.
unsafe impl<T: StagedType> CopyType for SRef<Slice<T>> {}

// SAFETY: an element's `Arg<'call>` has its runtime value's layout (`RuntimeParam`), so
// a slice of them is the `(ptr, len)` the kernel reads; each element is valid for the
// call, as its own `Arg` is.
unsafe impl<T> RuntimeParam for SRef<Slice<T>>
where
    T: RuntimeParam,
    for<'c> T::Arg<'c>: 'c,
{
    type Arg<'call> = &'call [T::Arg<'call>];
}

// SAFETY: an element's `Output<'call>` has its runtime value's layout (`RuntimeResult`), so
// a slice of them is the `(ptr, len)` the kernel reads; each element is valid for the
// call, as its own `Output` is.
unsafe impl<T> RuntimeResult for SRef<Slice<T>>
where
    T: RuntimeResult,
    for<'c> T::Output<'c>: 'c,
{
    type Output<'call> = &'call [T::Output<'call>];
}

// =============================================================================
// StagedType for SRefMut<Slice<T>> - Mutable Fat Pointer
// =============================================================================

// SAFETY: a (pointer, length) pair: two leaves (`Leaves::fat`), 16 bytes aligned to 8,
// laid out as the module docs say, as for `SRef<Slice<T>>`.
unsafe impl<T: StagedType> StagedType for SRefMut<Slice<T>> {
    type RuntimeValue = *mut [T::RuntimeValue];

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }

    fn size_of() -> usize {
        16
    }

    fn align_of() -> usize {
        8
    }

    fn leaves() -> Option<crate::types::Leaves> {
        Some(crate::types::Leaves::fat())
    }
}

// SAFETY: an element's `Arg<'call>` has its runtime value's layout (`RuntimeParam`), so
// a slice of them is the `(ptr, len)` the kernel reads; each element is valid for the
// call, as its own `Arg` is.
unsafe impl<T> RuntimeParam for SRefMut<Slice<T>>
where
    T: RuntimeParam,
    for<'c> T::Arg<'c>: 'c,
{
    type Arg<'call> = &'call mut [T::Arg<'call>];
}

// SAFETY: an element's `Output<'call>` has its runtime value's layout (`RuntimeResult`), so
// a slice of them is the `(ptr, len)` the kernel reads; each element is valid for the
// call, as its own `Output` is.
unsafe impl<T> RuntimeResult for SRefMut<Slice<T>>
where
    T: RuntimeResult,
    for<'c> T::Output<'c>: 'c,
{
    type Output<'call> = &'call mut [T::Output<'call>];
}

// =============================================================================
// Capability taxonomy: representation, trusted provenance, writability
// =============================================================================
//
// Four *different facts* about a staged slice, each its own trait, because a
// `(ptr, len)` pair alone proves none of the others:
//
// ```text
//   SliceType            representation: two words, an element type, a data pointer
//   |
//   +-- TrustedSliceType validity + provenance established -> element access is safe
//   |     |
//   |     +-- MutSliceType   ... and writes are permitted and exclusive
//   |
//   +-- RawSliceType     provenance unknown -> element access stays `unsafe`
// ```
//
// `len` and the data pointer are available on any `SliceType`: reading the
// descriptor you already hold dereferences nothing. Everything that *touches
// memory* requires `TrustedSliceType`, and writing additionally requires
// `MutSliceType`. A raw descriptor reaches the trusted half only through an
// explicit unsafe promotion — never implicitly.

mod slice_type_sealed {
    pub trait Sealed {}
    pub trait TrustedSealed: Sealed {}
    pub trait MutableSealed: TrustedSealed {}
    pub trait RawSealed: Sealed {}
}

/// A staged slice's **representation**: a `(ptr, len)` pair with an element
/// type. Says nothing about whether the pointer is valid or writable — see
/// [`TrustedSliceType`] and [`MutSliceType`].
///
/// This is what keeps slices *closed under sub-slicing*: the sub-slice node
/// reports `Out = S::Out`, so slicing a `&mut [T]` yields a `&mut [T]` and
/// slicing a raw descriptor yields a raw descriptor — capability and provenance
/// are preserved rather than laundered.
///
/// The trait is sealed; only representations supplied by this crate participate
/// in slice lowering.
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// #[repr(C)]
/// #[derive(Clone, Copy, StagedType)]
/// struct FabricatedSlice {
///     ptr: u64,
///     len: u64,
/// }
///
/// impl SliceType for FabricatedSlice {
///     type Elem = u8;
///     type DataPtr = SPtr<u8>;
/// }
/// ```
pub trait SliceType: StagedType + slice_type_sealed::Sealed {
    /// Element type (`T`).
    type Elem: StagedType;
    /// Raw pointer produced by `as_ptr` / `as_mut_ptr`.
    type DataPtr: StagedType;
}

/// A slice whose pointer is **known valid** for its element count, so element
/// access is an ordinary safe operation rather than an unsafe one.
///
/// Carries [`ElemRef`](TrustedSliceType::ElemRef) because only a trusted slice
/// can yield a *reference* to an element; a raw descriptor can offer no more
/// than a pointer.
///
/// A raw descriptor cannot be treated as trusted:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn trusted_only<S: TrustedSliceType>() {}
///
/// fn raw_is_not_trusted() {
///     trusted_only::<RawSlice<i64>>();
/// }
/// ```
pub trait TrustedSliceType: SliceType + slice_type_sealed::TrustedSealed {
    /// Reference to an element (`Branded::get_ref`, iterators):
    /// `SRef<T>` for a shared slice, `SRefMut<T>` for a unique one.
    type ElemRef: StagedType;
}

/// A trusted slice that is additionally **writable and exclusive**. Gates every
/// mutating op (`set`, a branded view's `set` and `swap`) so they cannot be
/// reached from a shared slice.
///
/// Writability alone is not enough — a raw *mutable* descriptor is writable but
/// not trusted, so it deliberately does not implement this:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn writable_only<S: MutSliceType>() {}
///
/// fn raw_mut_is_not_writable_through_the_slice_api() {
///     writable_only::<RawSliceMut<i64>>();
/// }
/// ```
pub trait MutSliceType: TrustedSliceType + slice_type_sealed::MutableSealed {}

/// A slice descriptor of **unknown provenance** — an FFI return, or a
/// `(ptr, len)` read out of a foreign struct. It has a representation, so `len`,
/// the data pointer, and sub-slicing all work, but nothing may dereference it
/// without an explicit unsafe step.
///
/// Disjoint from [`TrustedSliceType`] in practice: both sit under private
/// sealed super-traits, so only this crate could implement them, and no marker
/// implements both. `tests/slice_taxonomy.rs` asserts the full classification.
pub trait RawSliceType: SliceType + slice_type_sealed::RawSealed {}

// --- `&[T]` — trusted, shared -------------------------------------------------

impl<T: StagedType> SliceType for SRef<Slice<T>> {
    type Elem = T;
    type DataPtr = SPtr<T>;
}
impl<T: StagedType> TrustedSliceType for SRef<Slice<T>> {
    type ElemRef = SRef<T>;
}
impl<T: StagedType> slice_type_sealed::Sealed for SRef<Slice<T>> {}
impl<T: StagedType> slice_type_sealed::TrustedSealed for SRef<Slice<T>> {}

// --- `&mut [T]` — trusted, unique, writable -----------------------------------

impl<T: StagedType> SliceType for SRefMut<Slice<T>> {
    type Elem = T;
    type DataPtr = SMutPtr<T>;
}
impl<T: StagedType> TrustedSliceType for SRefMut<Slice<T>> {
    type ElemRef = SRefMut<T>;
}
impl<T: StagedType> MutSliceType for SRefMut<Slice<T>> {}
impl<T: StagedType> slice_type_sealed::Sealed for SRefMut<Slice<T>> {}
impl<T: StagedType> slice_type_sealed::TrustedSealed for SRefMut<Slice<T>> {}
impl<T: StagedType> slice_type_sealed::MutableSealed for SRefMut<Slice<T>> {}

// --- borrowed slice: a trusted slice that carries a Rust borrow ---------------

/// A trusted shared slice whose staged type carries a Rust lifetime.
///
/// Same representation and operations as `SRef<Slice<T>>`. The lifetime exists
/// so that a `Var<BorrowedSlice<'a, T>>` produced by `Ctx::bind2` keeps its
/// source borrowed — a captured `(ptr, len)` must not outlive a reallocation of
/// the storage it came from.
#[derive(Debug)]
pub struct BorrowedSlice<'a, T> {
    _phantom: PhantomData<&'a T>,
}

impl<T> Clone for BorrowedSlice<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for BorrowedSlice<'_, T> {}

// SAFETY: a (pointer, length) pair: two leaves (`Leaves::fat`), 16 bytes aligned to 8,
// laid out as the module docs say, as for `SRef<Slice<T>>`.
unsafe impl<T: StagedType> StagedType for BorrowedSlice<'_, T> {
    type RuntimeValue = *const [T::RuntimeValue];

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
    fn size_of() -> usize {
        16
    }
    fn align_of() -> usize {
        8
    }
    fn leaves() -> Option<crate::types::Leaves> {
        Some(crate::types::Leaves::fat())
    }
}

// SAFETY: as for `SRef<Slice<T>>`.
unsafe impl<T: StagedType> CopyType for BorrowedSlice<'_, T> {}

impl<T: StagedType> SliceType for BorrowedSlice<'_, T> {
    type Elem = T;
    type DataPtr = SPtr<T>;
}
impl<'a, T: StagedType> TrustedSliceType for BorrowedSlice<'a, T> {
    type ElemRef = SRef<T>;
}
impl<T: StagedType> slice_type_sealed::Sealed for BorrowedSlice<'_, T> {}
impl<T: StagedType> slice_type_sealed::TrustedSealed for BorrowedSlice<'_, T> {}

/// The unique twin of [`BorrowedSlice`].
#[derive(Debug)]
pub struct BorrowedSliceMut<'a, T> {
    _phantom: PhantomData<&'a mut T>,
}

// SAFETY: a (pointer, length) pair: two leaves (`Leaves::fat`), 16 bytes aligned to 8,
// laid out as the module docs say, as for `SRef<Slice<T>>`.
unsafe impl<T: StagedType> StagedType for BorrowedSliceMut<'_, T> {
    type RuntimeValue = *mut [T::RuntimeValue];

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
    fn size_of() -> usize {
        16
    }
    fn align_of() -> usize {
        8
    }
    fn leaves() -> Option<crate::types::Leaves> {
        Some(crate::types::Leaves::fat())
    }
}

impl<T: StagedType> SliceType for BorrowedSliceMut<'_, T> {
    type Elem = T;
    type DataPtr = SMutPtr<T>;
}
impl<T: StagedType> TrustedSliceType for BorrowedSliceMut<'_, T> {
    type ElemRef = SRefMut<T>;
}
impl<T: StagedType> MutSliceType for BorrowedSliceMut<'_, T> {}
impl<T: StagedType> slice_type_sealed::Sealed for BorrowedSliceMut<'_, T> {}
impl<T: StagedType> slice_type_sealed::TrustedSealed for BorrowedSliceMut<'_, T> {}
impl<T: StagedType> slice_type_sealed::MutableSealed for BorrowedSliceMut<'_, T> {}

/// A borrow-carrying variable erases to the same variable id, re-typed. This is
/// the first of the forwarding impls `bind2` needs.
impl<'a, T: StagedType + 'static> crate::staged::LifetimeErased for Var<BorrowedSlice<'a, T>> {
    type Out = BorrowedSlice<'a, T>;
    type ErasedOut = BorrowedSlice<'static, T>;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>> {
        Box::new(Var::<BorrowedSlice<'static, T>>::new(self.id))
    }
}

/// ...and one per op node. `SliceLen`'s own `Out` carries no borrow, but the
/// slice it wraps does, so the node still has to forward.
impl<S> crate::staged::LifetimeErased for SliceLen<S>
where
    S: crate::staged::LifetimeErased,
    S::ErasedOut: SliceType,
{
    type Out = u64;
    type ErasedOut = u64;

    fn erase_lifetime(self) -> Box<dyn DynStaged<u64>> {
        Box::new(SliceLen {
            slice: self.slice.erase_lifetime(),
        })
    }
}

/// A reborrow of a borrow-carrying variable forwards the same way.
impl<'a, T: StagedType + 'static> crate::staged::LifetimeErased for VarUse<BorrowedSlice<'a, T>> {
    type Out = BorrowedSlice<'a, T>;
    type ErasedOut = BorrowedSlice<'static, T>;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>> {
        Box::new(Var::<BorrowedSlice<'static, T>>::new(self.id))
    }
}

impl<'a, T: StagedType + 'static> crate::staged::LifetimeErased for Var<BorrowedSliceMut<'a, T>> {
    type Out = BorrowedSliceMut<'a, T>;
    type ErasedOut = BorrowedSliceMut<'static, T>;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>> {
        Box::new(Var::<BorrowedSliceMut<'static, T>>::new(self.id))
    }
}

impl<'a, T: StagedType + 'static> crate::staged::LifetimeErased
    for VarUse<BorrowedSliceMut<'a, T>>
{
    type Out = BorrowedSliceMut<'a, T>;
    type ErasedOut = BorrowedSliceMut<'static, T>;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>> {
        Box::new(Var::<BorrowedSliceMut<'static, T>>::new(self.id))
    }
}

impl<S, I, V> crate::staged::LifetimeErased for SliceSetUnchecked<S, I, V>
where
    S: crate::staged::LifetimeErased,
    S::Out: MutSliceType,
    S::ErasedOut: MutSliceType<Elem = <S::Out as SliceType>::Elem>,
    I: Staged<Out = u64> + 'static,
    V: Staged<Out = <S::Out as SliceType>::Elem> + 'static,
{
    type Out = ();
    type ErasedOut = ();

    fn erase_lifetime(self) -> Box<dyn DynStaged<()>> {
        Box::new(SliceSetUnchecked {
            slice: self.slice.erase_lifetime(),
            index: self.index,
            value: self.value,
        })
    }
}

/// An *already*-`'static` slice erases to itself. One of these is needed for
/// every borrow-free type that a `LifetimeErased`-bounded helper should accept —
/// a blanket is impossible, because it would overlap the borrow-carrying impls
/// at `'static`.
impl<T: StagedType + 'static> crate::staged::LifetimeErased for Var<SRef<Slice<T>>> {
    type Out = SRef<Slice<T>>;
    type ErasedOut = SRef<Slice<T>>;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>> {
        Box::new(self)
    }
}

impl<T: StagedType + 'static> crate::staged::LifetimeErased for Var<SRefMut<Slice<T>>> {
    type Out = SRefMut<Slice<T>>;
    type ErasedOut = SRefMut<Slice<T>>;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>> {
        Box::new(self)
    }
}

impl<T: StagedType + 'static> crate::staged::LifetimeErased for VarUse<SRefMut<Slice<T>>> {
    type Out = SRefMut<Slice<T>>;
    type ErasedOut = SRefMut<Slice<T>>;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>> {
        Box::new(self)
    }
}

/// A promotion forwards to whatever it promotes.
impl<S, OUT> crate::staged::LifetimeErased for AssumeTrusted<S, OUT>
where
    S: Staged + 'static,
    S::Out: RawSliceType,
    OUT: TrustedSliceType + 'static,
    AssumeTrusted<S, OUT>: Staged<Out = OUT>,
{
    type Out = OUT;
    type ErasedOut = OUT;

    fn erase_lifetime(self) -> Box<dyn DynStaged<OUT>> {
        Box::new(self)
    }
}

impl<T: StagedType + 'static> crate::staged::LifetimeErased for VarUse<SRef<Slice<T>>> {
    type Out = SRef<Slice<T>>;
    type ErasedOut = SRef<Slice<T>>;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>> {
        Box::new(self)
    }
}

/// ...and another. Every op node reachable from a borrow-carrying value needs
/// one of these; there is no blanket, because a blanket over `'static` types
/// overlaps the borrow-carrying ones at `'static`.
impl<S, I> crate::staged::LifetimeErased for SliceGetUnchecked<S, I>
where
    S: crate::staged::LifetimeErased,
    S::Out: SliceType,
    S::ErasedOut: SliceType<Elem = <S::Out as SliceType>::Elem>,
    <S::Out as SliceType>::Elem: CopyType + 'static,
    I: Staged<Out = u64> + 'static,
{
    type Out = <S::Out as SliceType>::Elem;
    type ErasedOut = <S::Out as SliceType>::Elem;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>> {
        Box::new(SliceGetUnchecked {
            slice: self.slice.erase_lifetime(),
            index: self.index,
        })
    }
}

/// A sub-slice keeps whatever borrow its source had — `Out = S::Out` — so it
/// forwards rather than erasing.
impl<S, START, END> crate::staged::LifetimeErased for SliceSliceUnchecked<S, START, END>
where
    S: crate::staged::LifetimeErased,
    S::Out: SliceType,
    S::ErasedOut: SliceType,
    START: Staged<Out = u64> + 'static,
    END: Staged<Out = u64> + 'static,
{
    type Out = S::Out;
    type ErasedOut = S::ErasedOut;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>> {
        Box::new(SliceSliceUnchecked {
            slice: self.slice.erase_lifetime(),
            start: self.start,
            end: self.end,
        })
    }
}

/// As for [`SliceSliceUnchecked`]: a checked sub-slice keeps its source's borrow.
impl<S, START, END> crate::staged::LifetimeErased for SliceRange<S, START, END>
where
    S: crate::staged::LifetimeErased,
    S::Out: SliceType,
    S::ErasedOut: SliceType,
    START: Staged<Out = u64> + 'static,
    END: Staged<Out = u64> + 'static,
{
    type Out = S::Out;
    type ErasedOut = S::ErasedOut;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>> {
        Box::new(SliceRange {
            slice: self.slice.erase_lifetime(),
            start: self.start,
            end: self.end,
        })
    }
}

// --- raw shared descriptor ----------------------------------------------------

impl<T: StagedType> SliceType for RawSlice<T> {
    type Elem = T;
    type DataPtr = SPtr<T>;
}
impl<T: StagedType> RawSliceType for RawSlice<T> {}
impl<T: StagedType> slice_type_sealed::Sealed for RawSlice<T> {}
impl<T: StagedType> slice_type_sealed::RawSealed for RawSlice<T> {}

// --- raw mutable descriptor ---------------------------------------------------
//
// Half of gap G6b from the row-0 characterization matrix: before the taxonomy
// this marker implemented nothing, so a mutable raw descriptor supported no
// slice operation at all — not even `len`. Classifying it here makes every op
// *node* accept it; the other half is row 4, where `RawSliceOps` stops being
// hard-bound to `RawSlice<T>` so a call site can actually reach them.
//
// It is `RawSliceType`, not `MutSliceType`: the pointer permits writes, but
// provenance is unproven, so writing goes through an explicit promotion to a
// trusted slice rather than through the slice write API.

impl<T: StagedType> SliceType for RawSliceMut<T> {
    type Elem = T;
    type DataPtr = SMutPtr<T>;
}
impl<T: StagedType> RawSliceType for RawSliceMut<T> {}
impl<T: StagedType> slice_type_sealed::Sealed for RawSliceMut<T> {}
impl<T: StagedType> slice_type_sealed::RawSealed for RawSliceMut<T> {}

/// Convenience accessor for `S`'s element type inside generic op impls.
type ElemOf<S> = <<S as Staged>::Out as SliceType>::Elem;

/// Emit `data_ptr + index * sizeof(Elem)`, the address of element `index`.
fn element_addr<S>(ctx: &mut CompilationContext, data_ptr: ValueId, index: ValueId) -> ValueId
where
    S: Staged,
    S::Out: SliceType,
{
    let element_size = ElemOf::<S>::size_of() as i64;
    let scale = ctx.iconst(ScalarType::I64, element_size);
    let byte_offset = ctx.imul(index, scale);
    ctx.ptr_offset_bytes(data_ptr, byte_offset)
}

// =============================================================================
// SliceLen: Get length of a slice
// =============================================================================

/// Get the length of a slice (immutable or mutable).
#[derive(Clone, Copy)]
pub struct SliceLen<S> {
    slice: S,
}

impl<S> Staged for SliceLen<S>
where
    S: Staged,
    S::Out: SliceType,
{
    type Out = u64;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        Value::scalar(ctx.slice_len(self.slice))
    }
}

// =============================================================================
// SliceAsPtr: Get raw pointer to slice data
// =============================================================================

/// Get the raw data pointer of a slice. Empty slices are valid inputs, so this
/// deliberately does not claim to produce a Rust reference marker.
#[derive(Clone, Copy)]
pub struct SliceAsPtr<S> {
    slice: S,
}

impl<S> Staged for SliceAsPtr<S>
where
    S: Staged,
    S::Out: SliceType,
{
    type Out = <S::Out as SliceType>::DataPtr;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        Value::scalar(ctx.slice_data_ptr(self.slice))
    }
}

// =============================================================================
// SliceGetRefUnchecked: Get reference to element (no bounds check)
// =============================================================================

/// Get a reference to an element without bounds checking. Mutability follows
/// the slice: `SRef<T>` for `&[T]`, `SRefMut<T>` for `&mut [T]`.
#[derive(Clone, Copy)]
pub struct SliceGetRefUnchecked<S, I> {
    slice: S,
    index: I,
}

impl<S, I> Staged for SliceGetRefUnchecked<S, I>
where
    S: Staged,
    // A *reference* to an element requires trusted provenance; a raw descriptor
    // can only ever yield a pointer (`into_ptr` and `ptr_offset`).
    S::Out: TrustedSliceType,
    I: Staged<Out = u64>,
{
    type Out = <S::Out as TrustedSliceType>::ElemRef;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let index = self.index.codegen(ctx);
        let data_ptr = ctx.slice_data_ptr(self.slice);
        Value::scalar(element_addr::<S>(ctx, data_ptr, index.leaf()))
    }
}

// =============================================================================
// SliceGetUnchecked: Get element by value (no bounds check, CopyType only)
// =============================================================================

/// Get an element by value without bounds checking (`CopyType` elements only).
#[derive(Clone, Copy)]
pub struct SliceGetUnchecked<S, I> {
    slice: S,
    index: I,
}

// =============================================================================
// Bounds-checked scalar element operations
// =============================================================================

/// Read a scalar element when `index < len`, otherwise evaluate `default`.
pub struct SliceGetOr<S, I, D> {
    slice: S,
    index: I,
    default: D,
}

impl<S, I, D> Staged for SliceGetOr<S, I, D>
where
    S: Staged,
    S::Out: SliceType,
    ElemOf<S>: DirectValue,
    I: Staged<Out = u64>,
    D: Staged<Out = ElemOf<S>>,
{
    type Out = ElemOf<S>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let index = self.index.codegen(ctx);
        let (data_ptr, len) = ctx.slice_parts(self.slice);
        let in_bounds = ctx.icmp(IntCmp::Ult, index.leaf(), len);

        let get_block = ctx.create_block();
        let default_block = ctx.create_block();
        let merge_block = ctx.create_block();
        ctx.append_block_param(merge_block, ElemOf::<S>::scalar_type());
        ctx.brif(in_bounds, get_block, &[], default_block, &[]);

        ctx.switch_to_block(get_block);
        ctx.seal_block(get_block);
        let element_ptr = element_addr::<S>(ctx, data_ptr, index.leaf());
        let value = ctx.load(ElemOf::<S>::scalar_type(), element_ptr, 0);
        ctx.jump(merge_block, &[value]);

        ctx.switch_to_block(default_block);
        ctx.seal_block(default_block);
        let default = self.default.codegen(ctx);
        ctx.jump(merge_block, &[default.leaf()]);

        ctx.switch_to_block(merge_block);
        ctx.seal_block(merge_block);
        Value::scalar(ctx.block_param(merge_block, 0, ElemOf::<S>::scalar_type()))
    }
}

/// Write a scalar element when `index < len`, returning whether the write ran.
pub struct SliceSet<S, I, V> {
    slice: S,
    index: I,
    value: V,
}

impl<S, I, V> Staged for SliceSet<S, I, V>
where
    S: Staged,
    S::Out: MutSliceType,
    ElemOf<S>: DirectValue,
    I: Staged<Out = u64>,
    V: Staged<Out = ElemOf<S>>,
{
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let index = self.index.codegen(ctx);
        let (data_ptr, len) = ctx.slice_parts(self.slice);
        let in_bounds = ctx.icmp(IntCmp::Ult, index.leaf(), len);

        let set_block = ctx.create_block();
        let out_of_bounds_block = ctx.create_block();
        let merge_block = ctx.create_block();
        ctx.append_block_param(merge_block, ScalarType::Bool);
        ctx.brif(in_bounds, set_block, &[], out_of_bounds_block, &[]);

        ctx.switch_to_block(set_block);
        ctx.seal_block(set_block);
        let value = self.value.codegen(ctx);
        let element_ptr = element_addr::<S>(ctx, data_ptr, index.leaf());
        ctx.store(value.leaf(), element_ptr, 0);
        let written = ctx.iconst(ScalarType::Bool, 1);
        ctx.jump(merge_block, &[written]);

        ctx.switch_to_block(out_of_bounds_block);
        ctx.seal_block(out_of_bounds_block);
        let not_written = ctx.iconst(ScalarType::Bool, 0);
        ctx.jump(merge_block, &[not_written]);

        ctx.switch_to_block(merge_block);
        ctx.seal_block(merge_block);
        Value::scalar(ctx.block_param(merge_block, 0, ScalarType::Bool))
    }
}

impl<S, I> Staged for SliceGetUnchecked<S, I>
where
    S: Staged,
    S::Out: SliceType,
    ElemOf<S>: CopyType,
    I: Staged<Out = u64>,
{
    type Out = ElemOf<S>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let index = self.index.codegen(ctx);
        let data_ptr = ctx.slice_data_ptr(self.slice);
        let element_ptr = element_addr::<S>(ctx, data_ptr, index.leaf());
        Value::from_raw(ctx.load_value::<ElemOf<S>>(element_ptr))
    }
}

// =============================================================================
// SliceSetUnchecked: Set element (no bounds check, mutable slices only)
// =============================================================================

/// Set an element without bounds checking. Only valid on a mutable slice
/// (`S::Out: MutSliceType`).
#[derive(Clone, Copy)]
pub struct SliceSetUnchecked<S, I, V> {
    slice: S,
    index: I,
    value: V,
}

impl<S, I, V> Staged for SliceSetUnchecked<S, I, V>
where
    S: Staged,
    S::Out: MutSliceType,
    I: Staged<Out = u64>,
    V: Staged<Out = ElemOf<S>>,
{
    type Out = ();

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let index = self.index.codegen(ctx);
        let value = self.value.codegen(ctx);
        let data_ptr = ctx.slice_data_ptr(self.slice);
        let element_ptr = element_addr::<S>(ctx, data_ptr, index.leaf());
        ctx.store_value::<ElemOf<S>>(element_ptr, Value::into_raw(value));
        Value::scalar(ctx.get_unit_value())
    }
}

// =============================================================================
// SliceSwapUnchecked: Swap two elements (no bounds check, mutable slices only)
// =============================================================================

/// Swap the elements at indices `i` and `j` without bounds checking. Only valid
/// on a mutable `CopyType` slice. Emits two loads then two stores.
#[derive(Clone, Copy)]
pub struct SliceSwapUnchecked<S, I, J> {
    slice: S,
    i: I,
    j: J,
}

impl<S, I, J> Staged for SliceSwapUnchecked<S, I, J>
where
    S: Staged,
    S::Out: MutSliceType,
    ElemOf<S>: CopyType,
    I: Staged<Out = u64>,
    J: Staged<Out = u64>,
{
    type Out = ();

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let i = self.i.codegen(ctx);
        let j = self.j.codegen(ctx);
        let data_ptr = ctx.slice_data_ptr(self.slice);
        let addr_i = element_addr::<S>(ctx, data_ptr, i.leaf());
        let addr_j = element_addr::<S>(ctx, data_ptr, j.leaf());

        let vi = ctx.load_value::<ElemOf<S>>(addr_i);
        let vj = ctx.load_value::<ElemOf<S>>(addr_j);
        ctx.store_value::<ElemOf<S>>(addr_i, vj);
        ctx.store_value::<ElemOf<S>>(addr_j, vi);
        Value::scalar(ctx.get_unit_value())
    }
}

// =============================================================================
// SliceSliceUnchecked: Get sub-slice (no bounds check)
// =============================================================================

/// Get a sub-slice without bounds checking, for elements `[start..end]`.
///
/// Reports `Out = S::Out`, so sub-slicing a `&[T]` yields a `&[T]` and
/// sub-slicing a `&mut [T]` yields a `&mut [T]` — slices stay closed under
/// this operation. The result stays as a `(ptr, len)` SSA pair.
#[derive(Clone, Copy)]
pub struct SliceSliceUnchecked<S, START, END> {
    slice: S,
    start: START,
    end: END,
}

impl<S, START, END> Staged for SliceSliceUnchecked<S, START, END>
where
    S: Staged,
    S::Out: SliceType,
    START: Staged<Out = u64>,
    END: Staged<Out = u64>,
{
    type Out = S::Out;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let start = self.start.codegen(ctx);
        let end = self.end.codegen(ctx);
        let data_ptr = ctx.slice_data_ptr(self.slice);

        // New base pointer: data_ptr + start * sizeof(Elem); new len: end - start.
        // The sub-slice is a fat value (two SSA leaves) — no stack slot, unlike the old
        // memory-resolved encoding.
        let new_ptr = element_addr::<S>(ctx, data_ptr, start.leaf());
        let new_len = ctx.isub(end.leaf(), start.leaf());
        Value::fat(new_ptr, new_len)
    }
}

// =============================================================================
// Trapping accessors: Rust's `xs[i]` and `&xs[start..end]`
// =============================================================================

/// `xs[index]`: the element, or a trap when `index >= len`. Built by
/// [`TrustedSliceOps::at`].
pub struct SliceAt<S, I> {
    slice: S,
    index: I,
}

impl<S, I> Staged for SliceAt<S, I>
where
    S: Staged,
    S::Out: TrustedSliceType,
    ElemOf<S>: CopyType,
    I: Staged<Out = u64>,
{
    type Out = ElemOf<S>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let index = self.index.codegen(ctx);
        let (data_ptr, len) = ctx.slice_parts(self.slice);
        let in_bounds = ctx.icmp(IntCmp::Ult, index.leaf(), len);
        ctx.trap_unless(in_bounds, "slice index out of bounds");
        let element_ptr = element_addr::<S>(ctx, data_ptr, index.leaf());
        Value::from_raw(ctx.load_value::<ElemOf<S>>(element_ptr))
    }
}

/// `&xs[start..end]`: the sub-slice, or a trap unless `start <= end <= len`. Built by
/// [`SliceOps::range`].
pub struct SliceRange<S, START, END> {
    slice: S,
    start: START,
    end: END,
}

impl<S, START, END> Staged for SliceRange<S, START, END>
where
    S: Staged,
    S::Out: SliceType,
    START: Staged<Out = u64>,
    END: Staged<Out = u64>,
{
    type Out = S::Out;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let start = self.start.codegen(ctx);
        let end = self.end.codegen(ctx);
        let (data_ptr, len) = ctx.slice_parts(self.slice);
        let ordered = ctx.icmp(IntCmp::Ule, start.leaf(), end.leaf());
        ctx.trap_unless(ordered, "slice range starts after it ends");
        let fits = ctx.icmp(IntCmp::Ule, end.leaf(), len);
        ctx.trap_unless(fits, "slice range ends past the slice");
        let new_ptr = element_addr::<S>(ctx, data_ptr, start.leaf());
        let new_len = ctx.isub(end.leaf(), start.leaf());
        Value::fat(new_ptr, new_len)
    }
}

// =============================================================================
// Operation umbrella: one op surface per capability
// =============================================================================
//
// The op traits mirror the capability traits one-for-one, each adding what its
// capability licenses:
//
// ```text
//   SliceOps        : SliceType         len, into_ptr, range, get_range
//   TrustedSliceOps : TrustedSliceType  at, get_or, partition_point
//   SliceMutOps     : MutSliceType      set, map_in_place, fill
//   UncheckedSliceOps (unsafe)          get/subslice/get_ref/set/swap_unchecked
//   RawSliceOps     : RawSliceType      assume_shared, assume_unique
// ```
//
// The dividing line is safety: the safe, bounds-checked accessors (`at`, `get_or`,
// `set`) are exactly the ones needing established provenance, so they sit above
// `TrustedSliceType`. Everything on `SliceOps` either touches no memory or is
// already `unsafe`. The unchecked ops are for bounds that hold by construction (a
// CSR offset array, validated once, bounds its targets); elsewhere iterators, branded
// indices or the checked ops need no `unsafe`.
//
// Every method takes `self` by value — a staged expression *is* a value, and
// consuming it is what stops a unique `Var<SRefMut<_>>` being reused after it
// has been projected. Use `Var::reborrow` where the variable must survive.

/// Operations available from a slice's **representation** alone.
///
/// `len`, `into_ptr` and `get_range` dereference nothing — they read or
/// arithmetically adjust a `(ptr, len)` pair you already hold — so they are
/// available on every [`SliceType`], raw descriptors included.
///
/// Elements are read through iterators, a branded view
/// ([`with_indices`](crate::index::SliceIndexOps::with_indices)), whose indices are in
/// bounds by construction, or the checked accessors: [`at`](TrustedSliceOps::at) and
/// [`range`](SliceOps::range) trap out of bounds as Rust's indexing panics. Where the
/// bounds hold by construction — an offset array validated when it was built — the
/// `unsafe` [`UncheckedSliceOps`] skip the check.
// `len` is staged; host-side emptiness is unknowable, so there is no `is_empty`.
#[allow(clippy::len_without_is_empty)]
pub trait SliceOps: Staged + Sized
where
    Self::Out: SliceType,
{
    /// Number of elements.
    fn len(self) -> SliceLen<Self> {
        SliceLen { slice: self }
    }

    /// The data pointer. Mutability follows the slice's capability: `SPtr<T>`
    /// from a shared slice, `SMutPtr<T>` from a unique one — the associated
    /// [`SliceType::DataPtr`] carries it, so one method replaces the old
    /// `into_ptr`/`into_mut_ptr` pair.
    ///
    /// Named `into_` rather than `as_`: every op here consumes the expression,
    /// and `as_*` conventionally borrows.
    fn into_ptr(self) -> SliceAsPtr<Self> {
        SliceAsPtr { slice: self }
    }

    /// Derive a sub-slice over `[start, end)` **with bounds checking**,
    /// yielding a [`StagedOpt`]: `Some` when `start <= end && end <= len`,
    /// otherwise `None`.
    ///
    /// Safe, and available on every origin — checking bounds and adjusting a
    /// `(ptr, len)` pair dereferences nothing, so a raw descriptor gets a
    /// checked *raw* sub-slice just as a trusted slice gets a trusted one.
    ///
    /// Takes two arguments rather than a `start..end` range: `Range<Idx>` has a
    /// single index type, so the common mixed form — a literal start with a
    /// staged end, `0u64 .. len` — is a type error at the `..` itself. That is
    /// 5 of the 25 sub-slice call sites in this workspace, and they are the
    /// dynamic ones.
    ///
    /// Consuming the receiver is what prevents a unique parent from being used
    /// alongside its own sub-slice:
    ///
    /// ```compile_fail
    /// use rust_lms::prelude::*;
    ///
    /// fn overlapping(mut slice: Var<SRefMut<Slice<i64>>>) {
    ///     let sub = slice.get_range(0u64, 1u64);
    ///     let _parent = slice.reborrow().len(); // `slice` was consumed above
    ///     let _ = sub;
    /// }
    /// ```
    fn get_range<START, END>(
        self,
        start: START,
        end: END,
    ) -> SliceGetRange<Self, START::Staged, END::Staged>
    where
        START: IntoStaged<u64>,
        END: IntoStaged<u64>,
    {
        SliceGetRange {
            slice: self,
            start: start.into_staged(),
            end: end.into_staged(),
        }
    }

    /// The sub-slice over `[start, end)`, like Rust's `&xs[start..end]`: the program
    /// stops (a trap) unless `start <= end <= len`. The result is a slice of the same
    /// kind — a sub-slice of a `&mut [T]` stays writable — and iterating it checks
    /// nothing but its own end.
    ///
    /// Checks once, where [`get_range`](Self::get_range) hands the failure to the
    /// caller; dereferences nothing, so a raw descriptor has it too.
    fn range<START, END>(
        self,
        start: START,
        end: END,
    ) -> SliceRange<Self, START::Staged, END::Staged>
    where
        START: IntoStaged<u64>,
        END: IntoStaged<u64>,
    {
        SliceRange {
            slice: self,
            start: start.into_staged(),
            end: end.into_staged(),
        }
    }
}

impl<S> SliceOps for S
where
    S: Staged + Sized,
    S::Out: SliceType,
{
}

/// Element access with **no bounds check**, for indices in bounds by construction: an
/// offset array validated when it was built (monotonic, its last entry the length of
/// the array it indexes) bounds every range it yields, so reading `offsets[n]` for a
/// node `n` and iterating `targets[start..end]` need no check. Each call is `unsafe`,
/// with a `// SAFETY:` comment naming that invariant. Where no such invariant exists,
/// use an iterator, a branded view
/// ([`with_indices`](crate::index::SliceIndexOps::with_indices)) or a checked accessor
/// ([`at`](TrustedSliceOps::at), [`range`](SliceOps::range)); those are built on these.
pub trait UncheckedSliceOps: Staged + Sized
where
    Self::Out: SliceType,
{
    /// Read an element by value without bounds checking (`CopyType` elements).
    ///
    /// # Safety
    ///
    /// At execution, `index` must be less than this slice's length. On a raw
    /// descriptor the caller must *also* establish that the pointer is live and
    /// aligned for `T` — that is the provenance a [`TrustedSliceType`] would
    /// have proven.
    unsafe fn get_unchecked<I>(self, index: I) -> SliceGetUnchecked<Self, I::Staged>
    where
        I: IntoStaged<u64>,
        ElemOf<Self>: CopyType,
    {
        SliceGetUnchecked {
            slice: self,
            index: index.into_staged(),
        }
    }

    /// Derive a sub-slice over `[start, end)`.
    ///
    /// Closed under capability *and* provenance: the result reports
    /// `Out = Self::Out`, so a sub-slice of a `&mut [T]` stays writable and a
    /// sub-slice of a raw descriptor stays raw.
    ///
    /// # Safety
    ///
    /// At execution, `start <= end` and `end <= self.len()` must hold.
    unsafe fn subslice_unchecked<START, END>(
        self,
        start: START,
        end: END,
    ) -> SliceSliceUnchecked<Self, START::Staged, END::Staged>
    where
        START: IntoStaged<u64>,
        END: IntoStaged<u64>,
    {
        SliceSliceUnchecked {
            slice: self,
            start: start.into_staged(),
            end: end.into_staged(),
        }
    }

    /// Project a reference to an element. Mutability follows the slice:
    /// `SRef<T>` from `&[T]`, `SRefMut<T>` from `&mut [T]`, carried by
    /// [`TrustedSliceType::ElemRef`].
    ///
    /// # Safety
    ///
    /// At execution, `index` must be less than this slice's length, and the
    /// result must obey the source slice's aliasing contract.
    unsafe fn get_ref_unchecked<I>(self, index: I) -> SliceGetRefUnchecked<Self, I::Staged>
    where
        Self::Out: TrustedSliceType,
        I: IntoStaged<u64>,
    {
        SliceGetRefUnchecked {
            slice: self,
            index: index.into_staged(),
        }
    }

    /// Write an element without bounds checking.
    ///
    /// # Safety
    ///
    /// At execution, `index` must be less than this slice's length and the
    /// slice must remain exclusively accessible for the write.
    unsafe fn set_unchecked<I, V>(
        self,
        index: I,
        value: V,
    ) -> SliceSetUnchecked<Self, I::Staged, V::Staged>
    where
        Self::Out: MutSliceType,
        I: IntoStaged<u64>,
        V: IntoStaged<ElemOf<Self>>,
    {
        SliceSetUnchecked {
            slice: self,
            index: index.into_staged(),
            value: value.into_staged(),
        }
    }

    /// Swap two elements (`CopyType` elements only).
    ///
    /// # Safety
    ///
    /// At execution, both indices must be less than this slice's length.
    unsafe fn swap_unchecked<I, J>(
        self,
        i: I,
        j: J,
    ) -> SliceSwapUnchecked<Self, I::Staged, J::Staged>
    where
        Self::Out: MutSliceType,
        I: IntoStaged<u64>,
        J: IntoStaged<u64>,
        ElemOf<Self>: CopyType,
    {
        SliceSwapUnchecked {
            slice: self,
            i: i.into_staged(),
            j: j.into_staged(),
        }
    }
}

impl<S> UncheckedSliceOps for S
where
    S: Staged + Sized,
    S::Out: SliceType,
{
}

/// A **checked** sub-slice: `Some(slice[start..end])` when
/// `start <= end && end <= len`, otherwise `None`.
///
/// A [`StagedOpt`], not a [`Staged`] value — it never materializes a
/// discriminant. The bounds test lowers to one branchless `select`, and the
/// sub-slice is only built on the taken arm.
///
/// The slice expression is used *twice* (once for `len`, once for the
/// sub-slice), which a unique origin cannot supply by cloning. It is therefore
/// bound to a variable once and reborrowed — the same bind-once-and-reborrow
/// idiom a generic slice helper needs, which is what lets this serve every
/// capability rather than only shared ones.
pub struct SliceGetRange<S, START, END> {
    slice: S,
    start: START,
    end: END,
}

impl<S, START, END> StagedOpt for SliceGetRange<S, START, END>
where
    S: Staged + 'static,
    S::Out: SliceType + 'static,
    START: Staged<Out = u64> + 'static,
    END: Staged<Out = u64> + 'static,
{
    type Item = S::Out;

    fn eliminate<F, N>(self, ctx: &Ctx, on_some: F, on_none: N)
    where
        F: FnOnce(&Ctx, Var<Self::Item>),
        N: FnOnce(&Ctx),
    {
        let mut slice = ctx.bind(self.slice);
        let start = ctx.bind(self.start);
        let end = ctx.bind(self.end);
        let len = ctx.bind(slice.reborrow().len());

        // `start <= end && end <= len`, branchless: there is no `le`/`and`, so
        // read it as "if start > end then false, else end <= len".
        let in_range = ctx.bind(crate::num::select(
            crate::num::gt(start, end),
            false,
            crate::control::not(crate::num::gt(end, len)),
        ));

        // SAFETY: only codegen'd on the arm where `in_range` proved
        // `start <= end <= len`.
        let sub = unsafe { slice.subslice_unchecked(start, end) };
        ctx.if_then_else(
            in_range,
            move |ctx| {
                let bound = ctx.bind(sub);
                on_some(ctx, bound);
            },
            on_none,
        );
    }
}

/// Operations licensed by **established provenance** — the two safe,
/// bounds-checked accessors, plus element references.
///
/// A raw descriptor deliberately cannot reach these: a safe `get_or` on an
/// unvalidated pointer would be a safe dereference of something nothing has
/// vouched for. Raw values join this trait only by crossing an explicit unsafe
/// promotion into a trusted slice.
pub trait TrustedSliceOps: SliceOps
where
    Self::Out: TrustedSliceType,
{
    /// `xs[index]`, like Rust's indexing: the element, and the program stops (a trap)
    /// when `index >= len`. For an index with no bound of its own; one in bounds by
    /// construction reads through an iterator, a branded view or
    /// [`get_unchecked`](UncheckedSliceOps::get_unchecked).
    fn at<I>(self, index: I) -> SliceAt<Self, I::Staged>
    where
        I: IntoStaged<u64>,
        ElemOf<Self>: CopyType,
    {
        SliceAt {
            slice: self,
            index: index.into_staged(),
        }
    }

    /// Read `index` when it is in bounds, otherwise evaluate `default`.
    fn get_or<I, D>(self, index: I, default: D) -> SliceGetOr<Self, I::Staged, D::Staged>
    where
        I: IntoStaged<u64>,
        D: IntoStaged<ElemOf<Self>>,
        ElemOf<Self>: DirectValue,
    {
        SliceGetOr {
            slice: self,
            index: index.into_staged(),
            default: default.into_staged(),
        }
    }

    /// The index of the first element for which `pred` is false, like
    /// [`<[T]>::partition_point`](slice::partition_point).
    ///
    /// The slice must be partitioned: `pred` holds for a prefix and fails for
    /// the rest. Otherwise the result is some index in `0..=len`, unspecified.
    /// The search is branchless, so `pred` is staged once.
    fn partition_point<P, C>(self, ctx: &Ctx, pred: P) -> Var<u64>
    where
        Self: 'static,
        Self::Out: CopyType + 'static,
        ElemOf<Self>: CopyType + 'static,
        P: FnOnce(&Ctx, Var<ElemOf<Self>>) -> C,
        C: Staged<Out = bool> + 'static,
    {
        let slice = ctx.bind(self);
        let first = ctx.var(0u64);
        let len = ctx.var(slice.len());
        ctx.while_loop(crate::num::gt(len, 0u64), |ctx| {
            let half = ctx.bind(crate::num::shr(len, 1u64));
            let mid = ctx.bind(first + half);
            // SAFETY: `first + len <= slice.len()` holds on entry and every step
            // keeps it, so `mid = first + len / 2 < slice.len()`.
            let elem = ctx.bind(unsafe { slice.get_unchecked(mid) });
            let before = pred(ctx, elem);
            let before = ctx.bind(before);
            ctx.store(first, crate::num::select(before, mid + 1u64, first));
            ctx.store(len, crate::num::select(before, len - half - 1u64, half));
        });
        first
    }
}

impl<S> TrustedSliceOps for S
where
    S: Staged + Sized,
    S::Out: TrustedSliceType,
{
}

/// Writing operations, licensed by trusted **and exclusive** access.
///
/// A shared slice cannot reach them, so a generic helper bounded on
/// `MutSliceType` accepts only unique origins:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn write_to_shared(slice: Var<SRef<Slice<i64>>>) {
///     let _ = slice.set(0u64, 1i64);
/// }
/// ```
pub trait SliceMutOps: TrustedSliceOps
where
    Self::Out: MutSliceType,
{
    /// Write `index` when it is in bounds, returning whether the write ran.
    fn set<I, V>(self, index: I, value: V) -> SliceSet<Self, I::Staged, V::Staged>
    where
        I: IntoStaged<u64>,
        V: IntoStaged<ElemOf<Self>>,
        ElemOf<Self>: DirectValue,
    {
        SliceSet {
            slice: self,
            index: index.into_staged(),
            value: value.into_staged(),
        }
    }

    /// Replace every element with `f` applied to its current value.
    ///
    /// The in-place counterpart to `staged_iter().map(..)`: a terminal, because
    /// a staged iterator yields values and has nowhere to put them back. Binds
    /// the slice once and reborrows per element, so a unique — and therefore
    /// non-`Clone` — origin works.
    fn map_in_place<F, E>(self, ctx: &Ctx, f: F)
    where
        Self: crate::staged::LifetimeErased,
        <Self as crate::staged::LifetimeErased>::ErasedOut:
            MutSliceType<Elem = ElemOf<Self>> + 'static,
        ElemOf<Self>: CopyType + 'static,
        F: Fn(Var<ElemOf<Self>>) -> E,
        E: Staged<Out = ElemOf<Self>> + 'static,
    {
        use crate::index::SliceIndexOps;
        self.with_indices(ctx, |ctx, s| {
            s.for_each_index(ctx, |ctx, i| {
                let elem = ctx.bind(s.get(i));
                ctx.emit(s.set(i, f(elem)));
            });
        });
    }

    /// Write `value` into every element.
    ///
    /// Emits only the store — routing this through
    /// [`map_in_place`](Self::map_in_place) would emit a per-element load whose
    /// result is never used, and the frontend does not remove it.
    fn fill<V>(self, ctx: &Ctx, value: V)
    where
        Self: crate::staged::LifetimeErased,
        <Self as crate::staged::LifetimeErased>::ErasedOut:
            MutSliceType<Elem = ElemOf<Self>> + 'static,
        ElemOf<Self>: CopyType + 'static,
        V: IntoStaged<ElemOf<Self>>,
        V::Staged: 'static,
    {
        use crate::index::SliceIndexOps;
        let value = value.into_staged();
        self.with_indices(ctx, |ctx, s| {
            s.for_each_index(ctx, |ctx, i| ctx.emit(s.set(i, value)));
        });
    }
}

impl<S> SliceMutOps for S
where
    S: Staged + Sized,
    S::Out: MutSliceType,
{
}

// =============================================================================
// The provenance boundary: raw -> trusted
// =============================================================================

/// Reinterprets a raw `(ptr, len)` descriptor as a *trusted* slice.
///
/// Emits nothing: the value is already a `Value::Fat` pair, and promotion is a
/// statement about provenance, not about representation. All of the work is in
/// the safety contract on the constructing method.
pub struct AssumeTrusted<S, OUT> {
    raw: S,
    _out: PhantomData<OUT>,
}

impl<S: Clone, OUT> Clone for AssumeTrusted<S, OUT> {
    fn clone(&self) -> Self {
        Self {
            raw: self.raw.clone(),
            _out: PhantomData,
        }
    }
}

impl<S: Copy, OUT> Copy for AssumeTrusted<S, OUT> {}

impl<S, OUT> Staged for AssumeTrusted<S, OUT>
where
    S: Staged,
    S::Out: RawSliceType,
    OUT: TrustedSliceType<Elem = ElemOf<S>>,
{
    type Out = OUT;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // A raw slice and a trusted one of one element type are the same `(ptr, len)`.
        self.raw.codegen(ctx).retype()
    }
}

/// The one way a raw descriptor becomes a trusted slice.
///
/// An `extern "C"` function can return a dangling `FatSlice<T>` without writing
/// a line of `unsafe` — the struct is two public fields and carries no lifetime.
/// So an FFI result can never *become* `SRef<Slice<T>>` implicitly. The pipeline
/// is deliberately three steps:
///
/// ```text
/// extern result -> raw staged slice -> explicit unsafe promotion -> ordinary SliceOps
/// ```
///
/// Before promotion a raw value stops at [`SliceOps`], where every accessor is
/// `unsafe`; after it, the result is an ordinary trusted slice with the full
/// safe surface. Nothing safe dereferences in between:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn safe_read_before_promotion(d: Var<RawSlice<i64>>) {
///     let _ = d.get_or(0u64, 0i64);
/// }
/// ```
///
/// And a *shared* raw descriptor cannot launder itself into a writable view —
/// `assume_unique` requires `DataPtr = SMutPtr<T>`:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn launder(d: Var<RawSlice<i64>>) {
///     let _ = unsafe { d.assume_unique() };
/// }
/// ```
pub trait RawSliceOps: SliceOps
where
    Self::Out: RawSliceType,
{
    /// Promote to a trusted **shared** slice (`&[T]`).
    ///
    /// # Safety
    ///
    /// The caller states, for the whole of generated execution:
    /// * which owner keeps the allocation alive, and that it outlives every use;
    /// * that the pointer is aligned and points at `len` initialized `T`;
    /// * that the storage is not mutated while this shared view is live;
    /// * that the producer cannot reallocate the storage.
    unsafe fn assume_shared(self) -> AssumeTrusted<Self, SRef<Slice<ElemOf<Self>>>> {
        AssumeTrusted {
            raw: self,
            _out: PhantomData,
        }
    }

    /// Promote to a trusted **unique** slice (`&mut [T]`).
    ///
    /// Available only from a *mutable* raw descriptor: the method's bound
    /// requires `DataPtr = SMutPtr<T>`, so a shared [`RawSlice`] cannot launder
    /// itself into a writable view.
    ///
    /// # Safety
    ///
    /// As [`assume_shared`](Self::assume_shared), and additionally that access
    /// through this view is *exclusive* — no other staged or host reference to
    /// the storage is used while it is live.
    unsafe fn assume_unique(self) -> AssumeTrusted<Self, SRefMut<Slice<ElemOf<Self>>>>
    where
        Self::Out: SliceType<DataPtr = SMutPtr<ElemOf<Self>>>,
    {
        AssumeTrusted {
            raw: self,
            _out: PhantomData,
        }
    }

    /// [`assume_shared`](Self::assume_shared), to a [`BorrowedSlice`] whose lifetime
    /// `'a` stands for the owner's borrow.
    ///
    /// # Safety
    ///
    /// As [`assume_shared`](Self::assume_shared), for as long as `'a`.
    unsafe fn assume_borrowed<'a>(self) -> AssumeTrusted<Self, BorrowedSlice<'a, ElemOf<Self>>> {
        AssumeTrusted {
            raw: self,
            _out: PhantomData,
        }
    }

    /// [`assume_unique`](Self::assume_unique), to a [`BorrowedSliceMut`] whose lifetime
    /// `'a` stands for the owner's exclusive borrow.
    ///
    /// # Safety
    ///
    /// As [`assume_unique`](Self::assume_unique), for as long as `'a`.
    unsafe fn assume_borrowed_mut<'a>(
        self,
    ) -> AssumeTrusted<Self, BorrowedSliceMut<'a, ElemOf<Self>>>
    where
        Self::Out: SliceType<DataPtr = SMutPtr<ElemOf<Self>>>,
    {
        AssumeTrusted {
            raw: self,
            _out: PhantomData,
        }
    }
}

impl<S> RawSliceOps for S
where
    S: Staged + Sized,
    S::Out: RawSliceType,
{
}
