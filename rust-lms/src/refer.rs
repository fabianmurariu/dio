//! Reference and pointer types for staged computations.
//!
//! This module provides:
//! - `SRef<T>`: Immutable reference type (`&T` at runtime)
//! - `SRefMut<T>`: Mutable reference type (`&mut T` at runtime)
//! - `SPtr<T>`: Immutable raw pointer type (`*const T` at runtime)
//! - `SMutPtr<T>`: Mutable raw pointer type (`*mut T` at runtime)
//!
//! References and raw pointers are distinct staged types even though they have
//! the same runtime representation. References carry Rust validity, lifetime,
//! and aliasing guarantees; raw pointers do not.

use crate::{
    ctx::Ctx,
    num::{Int, ge, gt, int_cast},
    staged::{CompilationContext, IntoStaged, Staged, Value, Var, VarUse},
    types::{CopyType, IntCmp, RuntimeParam, RuntimeResult, ScalarType, StagedType},
};
use std::marker::PhantomData;

// =============================================================================
// SRef<T> - Immutable reference type
// =============================================================================

/// Immutable reference type (`&T` at runtime).
///
/// Carries no lifetime: the staged graph is retained for `'static`, so a staged
/// lifetime could only ever *be* `'static` and would read as a guarantee it does
/// not provide. The real invocation lifetime is supplied by
/// [`RuntimeParam::Arg`]/[`RuntimeResult::Output`] at each call instead.
///
/// Note: The `T: StagedType` bound is only required on the `StagedType` impl,
/// not on the struct itself. This allows `SRef<Slice<T>>` to work even though
/// `Slice<T>` doesn't implement `StagedType` (since it's a DST marker).
#[derive(Debug)]
pub struct SRef<T> {
    _phantom: PhantomData<*const T>,
}

// A reference handle is just a phantom, so it is always Copy regardless of `T`
// (a `T: Copy` bound from `#[derive]` would leak into every holder).
impl<T> Clone for SRef<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SRef<T> {}

// SAFETY: one address: a `Ptr` scalar, whose default size and alignment are those of
// a pointer, like the runtime `*const T`.
unsafe impl<T: StagedType> StagedType for SRef<T> {
    /// A staged reference is an address at runtime. The safe, lifetime-bounded
    /// view is `RuntimeParam::Arg<'call>` / `RuntimeResult::Output<'call>`.
    type RuntimeValue = *const T::RuntimeValue;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
}

// SAFETY: a shared reference may be duplicated; its bytes are one address.
unsafe impl<T: StagedType> CopyType for SRef<T> {}

// SAFETY: `&T` is represented as `*const T`. A safe caller's `&'call T` is valid, and
// not written through, for the whole call.
unsafe impl<T> RuntimeParam for SRef<T>
where
    T: StagedType,
    T::RuntimeValue: 'static,
{
    type Arg<'call> = &'call T::RuntimeValue;
}

// SAFETY: `&T` is represented as `*const T`. A kernel makes an `SRef` only from a
// reference it was given (or a field or element of one), a host constant that outlives
// the `Compiled`, or an `unsafe` promotion whose caller vouches for it; an extern's
// borrowed result reaches staged code only through a lend (lend.rs).
unsafe impl<T> RuntimeResult for SRef<T>
where
    T: StagedType,
    T::RuntimeValue: 'static,
{
    type Output<'call> = &'call T::RuntimeValue;
}

// =============================================================================
// SRefMut<T> - Mutable reference type
// =============================================================================

/// Mutable reference type (`&mut T` at runtime). Lifetime-free for the same
/// reason as [`SRef`]; uniqueness is carried by the absence of a `CopyType`
/// impl, not by a lifetime.
#[derive(Debug)]
pub struct SRefMut<T> {
    _phantom: PhantomData<*mut T>,
}

// SAFETY: one address: a `Ptr` scalar, whose default size and alignment are those of
// a pointer, like the runtime `*mut T`.
unsafe impl<T: StagedType> StagedType for SRefMut<T> {
    type RuntimeValue = *mut T::RuntimeValue;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
}

// SAFETY: `&mut T` is represented as `*mut T`. A safe caller's `&'call mut T` is valid
// and unique for the whole call; `SRefMut` is not `CopyType`, so the kernel cannot
// duplicate it.
unsafe impl<T> RuntimeParam for SRefMut<T>
where
    T: StagedType,
    T::RuntimeValue: 'static,
{
    type Arg<'call> = &'call mut T::RuntimeValue;
}

// SAFETY: as for `SRef`'s `RuntimeResult`, for a unique reference that the kernel
// cannot duplicate.
unsafe impl<T> RuntimeResult for SRefMut<T>
where
    T: StagedType,
    T::RuntimeValue: 'static,
{
    type Output<'call> = &'call mut T::RuntimeValue;
}

// =============================================================================
// Raw pointer types
// =============================================================================

/// Immutable raw pointer type (`*const T` at runtime).
#[derive(Debug)]
pub struct SPtr<T> {
    _phantom: PhantomData<*const T>,
}

impl<T> Clone for SPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SPtr<T> {}

// SAFETY: one address: a `Ptr` scalar, whose default size and alignment are those of
// a pointer, like the runtime `*const T`.
unsafe impl<T: StagedType> StagedType for SPtr<T> {
    type RuntimeValue = *const T::RuntimeValue;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
}

/// Mutable raw pointer type (`*mut T` at runtime).
#[derive(Debug)]
pub struct SMutPtr<T> {
    _phantom: PhantomData<*mut T>,
}

impl<T> Clone for SMutPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SMutPtr<T> {}

// SAFETY: one address: a `Ptr` scalar, whose default size and alignment are those of
// a pointer, like the runtime `*mut T`.
unsafe impl<T: StagedType> StagedType for SMutPtr<T> {
    type RuntimeValue = *mut T::RuntimeValue;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
}

// SAFETY: a raw pointer is passed as itself and promises nothing (so for the three below).
unsafe impl<T: StagedType> RuntimeParam for SPtr<T> {
    type Arg<'call> = *const T::RuntimeValue;
}

// SAFETY: as above.
unsafe impl<T: StagedType> RuntimeResult for SPtr<T> {
    type Output<'call> = *const T::RuntimeValue;
}

// SAFETY: as above.
unsafe impl<T: StagedType> RuntimeParam for SMutPtr<T> {
    type Arg<'call> = *mut T::RuntimeValue;
}

// SAFETY: as above.
unsafe impl<T: StagedType> RuntimeResult for SMutPtr<T> {
    type Output<'call> = *mut T::RuntimeValue;
}

// SAFETY: raw pointers are `Copy`; their bytes are one address.
unsafe impl<T: StagedType> CopyType for SPtr<T> {}
// SAFETY: as above.
unsafe impl<T: StagedType> CopyType for SMutPtr<T> {}
// SAFETY: a null raw pointer is a valid raw pointer; dereferencing one is already an
// `unsafe` staging operation.
unsafe impl<T: StagedType> crate::types::ZeroValid for SPtr<T> {}
// SAFETY: as above.
unsafe impl<T: StagedType> crate::types::ZeroValid for SMutPtr<T> {}

// =============================================================================
// Load: Dereference to read a value
// =============================================================================

/// Load value from immutable reference/pointer: `*ptr`
pub struct LoadRef<P> {
    ptr: P,
}

impl<P, T> Staged for LoadRef<P>
where
    P: Staged<Out = SRef<T>>,
    T: CopyType,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr_val = self.ptr.codegen(ctx);
        Value::from_raw(ctx.load_value::<T>(ptr_val.leaf()))
    }
}

/// Create a load operation from an immutable reference.
///
/// Only a [`CopyType`] is read by value: a copy of a value that owns host memory (an
/// opaque `Vec`, a `HostVec`) stored over another would leave two owners of one
/// buffer, a double free:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn duplicate(a: Var<SRefMut<Opaque<Vec<u8>>>>, b: Var<SRef<Opaque<Vec<u8>>>>) {
///     let _ = store_ref(a, load_ref(b)); // `Opaque<Vec<u8>>` is not `CopyType`
/// }
/// ```
///
/// Raw pointers cannot use this safe reference operation:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn read_raw(ptr: Var<SPtr<i64>>) {
///     let _ = load_ref(ptr);
/// }
/// ```
pub fn load_ref<P, T>(ptr: P) -> LoadRef<P>
where
    P: Staged<Out = SRef<T>>,
    T: CopyType,
{
    LoadRef { ptr }
}

/// Load a value through an immutable raw pointer.
#[derive(Clone)]
pub struct LoadPtr<P> {
    ptr: P,
}

impl<P, T> Staged for LoadPtr<P>
where
    P: Staged<Out = SPtr<T>>,
    T: StagedType,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr_val = self.ptr.codegen(ctx);
        Value::from_raw(ctx.load_value::<T>(ptr_val.leaf()))
    }
}

/// Create a load operation for an immutable raw pointer.
///
/// # Safety
///
/// At execution, the pointer must be aligned, dereferenceable, and point to an
/// initialized valid `T::RuntimeValue`.
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn read_raw(ptr: Var<SPtr<i64>>) {
///     let _ = load(ptr);
/// }
/// ```
pub unsafe fn load<P, T>(ptr: P) -> LoadPtr<P>
where
    P: Staged<Out = SPtr<T>>,
    T: StagedType,
{
    LoadPtr { ptr }
}

/// Read an integer at any byte address, as `ptr::read_unaligned`.
pub struct ReadUnaligned<P, T> {
    ptr: P,
    _t: PhantomData<fn() -> T>,
}

impl<P: Clone, T> Clone for ReadUnaligned<P, T> {
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr.clone(),
            _t: PhantomData,
        }
    }
}

impl<P: Copy, T> Copy for ReadUnaligned<P, T> {}

impl<P, T> Staged for ReadUnaligned<P, T>
where
    P: Staged<Out = SPtr<u8>>,
    T: Int,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.ptr.codegen(ctx);
        Value::scalar(ctx.load_unaligned(T::scalar_type(), ptr.leaf(), 0))
    }
}

/// Read a `T` from the bytes at `ptr`, which need not be aligned for `T`: a word of a
/// byte string, read at any offset.
///
/// # Safety
///
/// At execution, `ptr` must be readable for `size_of::<T>()` bytes.
pub unsafe fn read_unaligned<T, P>(ptr: P) -> ReadUnaligned<P::Staged, T>
where
    T: Int,
    P: IntoStaged<SPtr<u8>>,
{
    ReadUnaligned {
        ptr: ptr.into_staged(),
        _t: PhantomData,
    }
}

/// Write an integer at any byte address, as `ptr::write_unaligned`.
pub struct WriteUnaligned<P, V, T> {
    ptr: P,
    val: V,
    _t: PhantomData<fn() -> T>,
}

impl<P, V, T> Staged for WriteUnaligned<P, V, T>
where
    P: Staged<Out = SMutPtr<u8>>,
    V: Staged<Out = T>,
    T: Int,
{
    type Out = ();

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.ptr.codegen(ctx);
        let val = self.val.codegen(ctx);
        ctx.store_unaligned(val.leaf(), ptr.leaf(), 0);
        Value::scalar(ctx.get_unit_value())
    }
}

/// Write a `T` to the bytes at `ptr`, which need not be aligned for `T`: a word of a
/// byte string, written at any offset.
///
/// # Safety
///
/// At execution, `ptr` must be writable for `size_of::<T>()` bytes, with no conflicting
/// live references.
pub unsafe fn write_unaligned<T, P, V>(ptr: P, val: V) -> WriteUnaligned<P::Staged, V::Staged, T>
where
    T: Int,
    P: IntoStaged<SMutPtr<u8>>,
    V: IntoStaged<T>,
{
    WriteUnaligned {
        ptr: ptr.into_staged(),
        val: val.into_staged(),
        _t: PhantomData,
    }
}

/// Copies `len` bytes from `src` to `dst`, as `ptr::copy_nonoverlapping` of a length known
/// only at run time, inline: 8 bytes at a time, the last 8 overlapping the ones before
/// (so no byte loop for 8 bytes or more), and byte by byte below 8.
///
/// # Safety
///
/// At execution, `src` is readable and `dst` writable for `len` bytes, and the two do not
/// overlap.
pub unsafe fn copy_bytes(ctx: &Ctx, dst: Var<SMutPtr<u8>>, src: Var<SPtr<u8>>, len: Var<u64>) {
    // SAFETY (every access below): an offset below `len`, and a word ending at `len` at
    // the latest, inside both ranges (the caller).
    let word = |ctx: &Ctx, at: Var<u64>| {
        let at = ctx.bind(int_cast::<i64, u64, _>(at));
        // SAFETY: a word ending at `len` at the latest (above).
        let w = ctx.bind(unsafe { read_unaligned::<u64, _>(ptr_offset(src, at)) });
        // SAFETY: as above.
        ctx.emit(unsafe { write_unaligned::<u64, _, _>(ptr_offset_mut(dst, at), w) });
    };
    let byte = |ctx: &Ctx, at: Var<u64>| {
        let at = ctx.bind(int_cast::<i64, u64, _>(at));
        // SAFETY: an offset below `len` (above).
        let b = ctx.bind(unsafe { read_unaligned::<u8, _>(ptr_offset(src, at)) });
        // SAFETY: as above.
        ctx.emit(unsafe { write_unaligned::<u8, _, _>(ptr_offset_mut(dst, at), b) });
    };
    ctx.if_then_else(
        ge(len, 8u64),
        |ctx| {
            let i = ctx.var(0u64);
            ctx.iterate(|ctx, done| {
                ctx.exit_if(gt(i + 8u64, len), done);
                word(ctx, i);
                ctx.store(i, i + 8u64);
            });
            word(ctx, ctx.bind(len - 8u64));
        },
        |ctx| {
            let i = ctx.var(0u64);
            ctx.iterate(|ctx, done| {
                ctx.exit_if(ge(i, len), done);
                byte(ctx, i);
                ctx.store(i, i + 1u64);
            });
        },
    );
}

/// Load from mutable reference/pointer
pub struct LoadMutRef<P> {
    ptr: P,
}

impl<P, T> Staged for LoadMutRef<P>
where
    P: Staged<Out = SRefMut<T>>,
    T: StagedType,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr_val = self.ptr.codegen(ctx);
        Value::from_raw(ctx.load_value::<T>(ptr_val.leaf()))
    }
}

/// Convert a unique staged reference into one owned occurrence for an
/// operation.
///
/// A mutable-reference expression is consumed. A mutable-reference variable is
/// instead reborrowed into a crate-controlled [`VarUse`], allowing a later
/// sequential operation to reborrow the same root again.
pub trait IntoMutRef<T: StagedType> {
    type Staged: Staged<Out = SRefMut<T>>;

    fn into_mut_ref(self) -> Self::Staged;
}

impl<P, T> IntoMutRef<T> for P
where
    P: Staged<Out = SRefMut<T>>,
    T: StagedType,
{
    type Staged = P;

    fn into_mut_ref(self) -> Self::Staged {
        self
    }
}

impl<T> IntoMutRef<T> for &mut Var<SRefMut<T>>
where
    T: StagedType,
{
    type Staged = VarUse<SRefMut<T>>;

    fn into_mut_ref(self) -> Self::Staged {
        self.use_once()
    }
}

/// Create a load operation from a unique mutable reference.
pub fn load_ref_mut<P, T>(ptr: P) -> LoadMutRef<P::Staged>
where
    P: IntoMutRef<T>,
    T: StagedType,
{
    LoadMutRef {
        ptr: ptr.into_mut_ref(),
    }
}

/// Load a value through a mutable raw pointer.
pub struct LoadMutPtr<P> {
    ptr: P,
}

impl<P, T> Staged for LoadMutPtr<P>
where
    P: Staged<Out = SMutPtr<T>>,
    T: StagedType,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr_val = self.ptr.codegen(ctx);
        Value::from_raw(ctx.load_value::<T>(ptr_val.leaf()))
    }
}

/// Create a load operation for a mutable raw pointer.
///
/// # Safety
///
/// At execution, the pointer must be aligned, dereferenceable, and point to an
/// initialized valid `T::RuntimeValue`.
pub unsafe fn load_mut<P, T>(ptr: P) -> LoadMutPtr<P>
where
    P: Staged<Out = SMutPtr<T>>,
    T: StagedType,
{
    LoadMutPtr { ptr }
}

// =============================================================================
// Store: Write a value
// =============================================================================

/// Store value to mutable reference/pointer: `*ptr = val`
pub struct StoreRef<P, V> {
    ptr: P,
    val: V,
}

impl<P, V, T> Staged for StoreRef<P, V>
where
    P: Staged<Out = SRefMut<T>>,
    V: Staged<Out = T>,
    T: CopyType,
{
    type Out = ();

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr_val = self.ptr.codegen(ctx);
        let value = self.val.codegen(ctx);

        ctx.store_value::<T>(ptr_val.leaf(), Value::into_raw(value));

        Value::scalar(ctx.get_unit_value())
    }
}

/// Create a store operation through a unique mutable reference.
pub fn store_ref<P, V, T>(ptr: P, val: V) -> StoreRef<P::Staged, V>
where
    P: IntoMutRef<T>,
    V: Staged<Out = T>,
    T: CopyType,
{
    StoreRef {
        ptr: ptr.into_mut_ref(),
        val,
    }
}

/// Store a value through a mutable raw pointer.
pub struct Store<P, V> {
    ptr: P,
    val: V,
}

impl<P, V, T> Staged for Store<P, V>
where
    P: Staged<Out = SMutPtr<T>>,
    V: Staged<Out = T>,
    T: StagedType,
{
    type Out = ();

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr_val = self.ptr.codegen(ctx);
        let value = self.val.codegen(ctx);
        ctx.store_value::<T>(ptr_val.leaf(), Value::into_raw(value));
        Value::scalar(ctx.get_unit_value())
    }
}

/// Create a store operation for a mutable raw pointer.
///
/// # Safety
///
/// At execution, the pointer must be aligned and valid for writing a
/// `T::RuntimeValue`, with no conflicting live references.
pub unsafe fn store<P, V, T>(ptr: P, val: V) -> Store<P, V>
where
    P: Staged<Out = SMutPtr<T>>,
    V: Staged<Out = T>,
    T: StagedType,
{
    Store { ptr, val }
}

// =============================================================================
// PtrOffset: Pointer arithmetic with element scaling
// =============================================================================

/// Pointer offset for immutable reference/pointer
#[derive(Clone)]
pub struct PtrOffset<P, I> {
    ptr: P,
    index: I,
}

impl<P, I, T> Staged for PtrOffset<P, I>
where
    P: Staged<Out = SPtr<T>>,
    I: Staged<Out = i64>,
    T: StagedType,
{
    type Out = SPtr<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.ptr.codegen(ctx);
        let idx = self.index.codegen(ctx);

        let element_size = std::mem::size_of::<T::RuntimeValue>() as i64;
        let scale = ctx.iconst(ScalarType::I64, element_size);
        let byte_offset = ctx.imul(idx.leaf(), scale);

        Value::scalar(ctx.ptr_offset_bytes(ptr.leaf(), byte_offset))
    }
}

/// `ptr` moved by `index` elements of `T`: the address `ptr + index * size_of::<T>()`.
///
/// Safe, like [`<*const T>::wrapping_offset`](pointer::wrapping_offset): the arithmetic
/// wraps and makes no claim about the allocation (both backends lower it to a plain add:
/// a Cranelift `iadd`, an LLVM `getelementptr` without `inbounds`). Only touching the
/// result (`load`, `ptr_as_ref`, ...) needs `unsafe`. The stride is the element size, so
/// an aligned pointer stays aligned.
pub fn ptr_offset<P, I, T>(ptr: P, index: I) -> PtrOffset<P, I>
where
    P: Staged<Out = SPtr<T>>,
    I: Staged<Out = i64>,
    T: StagedType,
{
    PtrOffset { ptr, index }
}

/// Pointer offset for mutable reference/pointer
#[derive(Clone)]
pub struct PtrOffsetMut<P, I> {
    ptr: P,
    index: I,
}

impl<P, I, T> Staged for PtrOffsetMut<P, I>
where
    P: Staged<Out = SMutPtr<T>>,
    I: Staged<Out = i64>,
    T: StagedType,
{
    type Out = SMutPtr<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.ptr.codegen(ctx);
        let idx = self.index.codegen(ctx);

        let element_size = std::mem::size_of::<T::RuntimeValue>() as i64;
        let scale = ctx.iconst(ScalarType::I64, element_size);
        let byte_offset = ctx.imul(idx.leaf(), scale);

        Value::scalar(ctx.ptr_offset_bytes(ptr.leaf(), byte_offset))
    }
}

/// [`ptr_offset`] for `*mut` pointers: safe, wrapping, alignment-preserving.
pub fn ptr_offset_mut<P, I, T>(ptr: P, index: I) -> PtrOffsetMut<P, I>
where
    P: Staged<Out = SMutPtr<T>>,
    I: Staged<Out = i64>,
    T: StagedType,
{
    PtrOffsetMut { ptr, index }
}

// =============================================================================
// ArrayIndex: Combined pointer offset + load
// =============================================================================

/// Array indexing: `ptr[index]`
pub struct ArrayIndex<P, I> {
    ptr: P,
    index: I,
}

impl<P, I, T> Staged for ArrayIndex<P, I>
where
    P: Staged<Out = SPtr<T>>,
    I: Staged<Out = i64>,
    T: StagedType,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.ptr.codegen(ctx);
        let idx = self.index.codegen(ctx);

        let element_size = std::mem::size_of::<T::RuntimeValue>() as i64;
        let scale = ctx.iconst(ScalarType::I64, element_size);
        let byte_offset = ctx.imul(idx.leaf(), scale);

        let offset_ptr = ctx.ptr_offset_bytes(ptr.leaf(), byte_offset);

        Value::scalar(ctx.load(T::scalar_type(), offset_ptr, 0))
    }
}

/// Create an unchecked raw-pointer indexing operation.
///
/// # Safety
///
/// At execution, `index` must identify an aligned, initialized `T` within the
/// allocation addressed by `ptr`.
pub unsafe fn array_index<P, I, T>(ptr: P, index: I) -> ArrayIndex<P, I>
where
    P: Staged<Out = SPtr<T>>,
    I: Staged<Out = i64>,
    T: StagedType,
{
    ArrayIndex { ptr, index }
}

// =============================================================================
// ConstPtr: bake a typed host pointer as a staged pointer/reference
// =============================================================================

/// A staged pointer/reference whose value is a **baked host address** — a
/// compile-time constant known at stage 0. The pointer's Rust type (`*const T` /
/// `*mut T`) is checked when you construct it; only the address reaches Cranelift.
///
/// Use it to hand a kernel a host buffer that outlives the run (a GROUP BY's
/// accumulator arrays, the string pool). This is how a compiler author keeps
/// pointers *typed* instead of smuggling `u64`s around — see [`const_ptr`],
/// [`const_mut_ptr`], and (for opaque host structs) `opaque` constructors.
pub struct ConstPtr<S> {
    addr: usize,
    _s: PhantomData<S>,
}

impl<S> Clone for ConstPtr<S> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S> Copy for ConstPtr<S> {}

impl<S: StagedType> Staged for ConstPtr<S> {
    type Out = S;
    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // A baked host address becomes a staged pointer (Cranelift: the i64 itself;
        // MLIR: inttoptr).
        let addr = ctx.iconst(ScalarType::I64, self.addr as i64);
        Value::scalar(ctx.addr_to_ptr(addr))
    }
}

impl<S> ConstPtr<S> {
    fn from_addr(addr: usize) -> Self {
        ConstPtr {
            addr,
            _s: PhantomData,
        }
    }
}

/// Bake a host `*const T::RuntimeValue` as a staged `SPtr<T>` (`*const T`).
///
/// # Panics
///
/// While staging, if `p` is not aligned for `T::RuntimeValue`: a staged pointer is always
/// aligned for its pointee. The address is a stage-0 value, so the check costs nothing
/// when the kernel runs.
#[track_caller]
pub fn const_ptr<T: StagedType>(p: *const T::RuntimeValue) -> ConstPtr<SPtr<T>> {
    assert!(
        p.is_aligned(),
        "const_ptr: {p:p} is not aligned for its pointee"
    );
    ConstPtr::from_addr(p as usize)
}

/// Bake a host `*mut T::RuntimeValue` as a staged `SMutPtr<T>` (`*mut T`).
///
/// # Panics
///
/// As [`const_ptr`]: if `p` is not aligned for `T::RuntimeValue`.
#[track_caller]
pub fn const_mut_ptr<T: StagedType>(p: *mut T::RuntimeValue) -> ConstPtr<SMutPtr<T>> {
    assert!(
        p.is_aligned(),
        "const_mut_ptr: {p:p} is not aligned for its pointee"
    );
    ConstPtr::from_addr(p as usize)
}

/// Reinterpret a staged pointer as pointing to a different element type — same
/// address, emits no code. Use this instead of encoding an address as an integer:
/// a pointer *is* its address, so the pointee type is the staged author's contract.
/// Use it to turn a raw byte buffer (`SMutPtr<u8>` loaded from a control block) into
/// a typed `SMutPtr<T>` for element-strided indexing. Prefer the [`ptr_cast`] /
/// [`ptr_cast_mut`] constructors, which fix the input to a real pointer type.
///
/// # Why this is safe despite reinterpreting the pointee
///
/// The cast itself cannot cause undefined behavior: it produces no instructions
/// (the address value is unchanged) and only rewrites the *stage-0* type. The
/// "the new pointee type is correct" claim is therefore an obligation that is
/// **redeemed at the point of use, not here** — every way to actually touch the
/// pointee (`load`, `store`, `ptr_offset`, `array_index`) is an `unsafe` staging
/// operation whose contract already requires a valid, correctly-typed, aligned
/// address. So a wrong `ptr_cast` is not itself unsound; it only becomes unsound
/// through a later `unsafe` deref, which is where the audit belongs. Read a safe
/// `ptr_cast` as "relabel this address", never as a proof that the bytes match `T`.
pub struct PtrCast<P, S> {
    ptr: P,
    _s: PhantomData<S>,
}

impl<P: Clone, S> Clone for PtrCast<P, S> {
    fn clone(&self) -> Self {
        PtrCast {
            ptr: self.ptr.clone(),
            _s: PhantomData,
        }
    }
}
impl<P: Copy, S> Copy for PtrCast<P, S> {}

impl<P: Staged, S: StagedType> Staged for PtrCast<P, S> {
    type Out = S;
    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // A cast is a no-op on the address value; only the static type changes. Every
        // constructor fixes `S` to a pointer or reference type of the same leaf.
        self.ptr.codegen(ctx).retype()
    }
}

/// `T` needs no stricter alignment than `U`, so an address aligned for `U` is aligned
/// for `T`. A compile-time check: an over-aligning cast does not build.
const fn assert_not_over_aligning<T: StagedType, U: StagedType>() {
    assert!(
        std::mem::align_of::<T::RuntimeValue>() <= std::mem::align_of::<U::RuntimeValue>(),
        "ptr_cast to a more strictly aligned pointee: use ptr_cast_aligned and argue \
         the alignment"
    );
}

/// Reinterpret `*const U` as `*const T` at the same address (no code emitted).
///
/// `T` must be no more strictly aligned than `U`, so the result is aligned whenever the
/// input is: checked at compile time. To go the other way, from bytes to a wider type,
/// use [`ptr_cast_aligned`].
///
/// ```compile_fail
/// use rust_lms::prelude::*;
/// fn main() {
///     let mut compiler = Compiler::new();
///     let _ = compiler.fun1("widen", |ctx, p: Var<SPtr<u8>>| {
///         let _ = ctx.bind(ptr_cast::<u64, u8, _>(p)); // u8 → u64 could be misaligned
///         Const::<i64>::new(0)
///     });
/// }
/// ```
pub fn ptr_cast<T, U, P>(ptr: P) -> PtrCast<P, SPtr<T>>
where
    T: StagedType + 'static,
    U: StagedType + 'static,
    P: Staged<Out = SPtr<U>>,
{
    const { assert_not_over_aligning::<T, U>() };
    PtrCast {
        ptr,
        _s: PhantomData,
    }
}

/// Reinterpret `*mut U` as `*mut T` at the same address (no code emitted). As
/// [`ptr_cast`]: `T` is no more strictly aligned than `U`.
pub fn ptr_cast_mut<T, U, P>(ptr: P) -> PtrCast<P, SMutPtr<T>>
where
    T: StagedType + 'static,
    U: StagedType + 'static,
    P: Staged<Out = SMutPtr<U>>,
{
    const { assert_not_over_aligning::<T, U>() };
    PtrCast {
        ptr,
        _s: PhantomData,
    }
}

/// Reinterpret `*const U` as `*const T`, where `T` may be more strictly aligned than
/// `U` (no code emitted).
///
/// # Safety
///
/// Every address the result takes at run time is aligned for `T`. A staged pointer is
/// aligned for its pointee, always; this is where an author claims it for a wider one.
pub unsafe fn ptr_cast_aligned<T, U, P>(ptr: P) -> PtrCast<P, SPtr<T>>
where
    T: StagedType + 'static,
    U: StagedType + 'static,
    P: Staged<Out = SPtr<U>>,
{
    PtrCast {
        ptr,
        _s: PhantomData,
    }
}

/// [`ptr_cast_aligned`] for `*mut` pointers.
///
/// # Safety
///
/// As [`ptr_cast_aligned`]: every address the result takes is aligned for `T`.
pub unsafe fn ptr_cast_aligned_mut<T, U, P>(ptr: P) -> PtrCast<P, SMutPtr<T>>
where
    T: StagedType + 'static,
    U: StagedType + 'static,
    P: Staged<Out = SMutPtr<U>>,
{
    PtrCast {
        ptr,
        _s: PhantomData,
    }
}

/// Demote `*mut T` to `*const T` at the same address (no code emitted) — e.g. to
/// hand a runtime scratch buffer to an extern taking `*const T`.
pub fn ptr_as_const<T, P>(ptr: P) -> PtrCast<P, SPtr<T>>
where
    T: StagedType + 'static,
    P: Staged<Out = SMutPtr<T>>,
{
    PtrCast {
        ptr,
        _s: PhantomData,
    }
}

/// Expose a staged shared reference as a raw pointer at the same address.
///
/// The result retains no reference lifetime claim. Dereferencing it or passing
/// it to an extern that expects `&T` still requires an unsafe operation.
pub fn ref_as_ptr<T, P>(reference: P) -> PtrCast<P, SPtr<T>>
where
    T: StagedType,
    P: Staged<Out = SRef<T>>,
{
    PtrCast {
        ptr: reference,
        _s: PhantomData,
    }
}

/// Promote a raw pointer to a shared reference at the same address (no code
/// emitted): the inverse of [`ref_as_ptr`], for a pointer an extern returns.
///
/// # Safety
///
/// At execution the pointer is non-null, aligned, and addresses a live `T` that
/// nothing writes for as long as the reference is used.
pub unsafe fn ptr_as_ref<T, P>(ptr: P) -> PtrCast<P, SRef<T>>
where
    T: StagedType,
    P: Staged<Out = SPtr<T>>,
{
    PtrCast {
        ptr,
        _s: PhantomData,
    }
}

/// Expose a staged mutable reference as a mutable raw pointer at the same
/// address.
///
/// The result retains no reference lifetime or exclusivity claim.
pub fn ref_mut_as_ptr<T, P>(reference: P) -> PtrCast<P, SMutPtr<T>>
where
    T: StagedType,
    P: Staged<Out = SRefMut<T>>,
{
    PtrCast {
        ptr: reference,
        _s: PhantomData,
    }
}

/// Demote a staged `&mut T` to `&T` at the same address (no code emitted).
///
/// This is the staged equivalent of reborrowing a mutable Rust reference as an
/// immutable reference, primarily for passing an `SRefMut` to an external
/// function whose typed signature expects `SRef`.
pub fn ref_as_const<T, P>(reference: P) -> PtrCast<P, SRef<T>>
where
    T: StagedType,
    P: Staged<Out = SRefMut<T>>,
{
    PtrCast {
        ptr: reference,
        _s: PhantomData,
    }
}

/// True iff the pointer is null (`ptr == 0`) — the staged twin of `p.is_null()`.
/// The sentinel test for an extern returning a nullable `*const T` / `*mut T`
/// (e.g. a scan stream's "no more batches"). Emits a single `icmp eq ptr, 0`.
pub struct PtrIsNull<P> {
    ptr: P,
}

mod raw_pointer_sealed {
    pub trait Sealed {}
}

/// A staged raw-pointer marker accepted by address-only operations.
///
/// This trait is sealed so integer-like staged values cannot opt into pointer
/// operations merely because they share the same Cranelift representation.
pub trait RawPointer: StagedType + raw_pointer_sealed::Sealed {}

impl<T: StagedType> raw_pointer_sealed::Sealed for SPtr<T> {}
impl<T: StagedType> RawPointer for SPtr<T> {}
impl<T: StagedType> raw_pointer_sealed::Sealed for SMutPtr<T> {}
impl<T: StagedType> RawPointer for SMutPtr<T> {}

impl<P: Clone> Clone for PtrIsNull<P> {
    fn clone(&self) -> Self {
        PtrIsNull {
            ptr: self.ptr.clone(),
        }
    }
}
impl<P: Copy> Copy for PtrIsNull<P> {}

impl<P> Staged for PtrIsNull<P>
where
    P: Staged,
    P::Out: RawPointer,
{
    type Out = bool;
    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let p = self.ptr.codegen(ctx);
        Value::scalar(ctx.icmp_imm(IntCmp::Eq, p.leaf(), 0))
    }
}

/// Build a staged null-check over any pointer (`SPtr<T>` / `SMutPtr<T>`).
pub fn ptr_is_null<P>(ptr: P) -> PtrIsNull<P>
where
    P: Staged,
    P::Out: RawPointer,
{
    PtrIsNull { ptr }
}

/// Whether two pointers of one type hold the same address. See [`ptr_eq`].
#[derive(Clone, Copy)]
pub struct PtrEq<A, B> {
    a: A,
    b: B,
}

impl<A, B> Staged for PtrEq<A, B>
where
    A: Staged,
    A::Out: RawPointer,
    B: Staged<Out = A::Out>,
{
    type Out = bool;
    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let a = self.a.codegen(ctx);
        let b = self.b.codegen(ctx);
        Value::scalar(ctx.icmp(IntCmp::Eq, a.leaf(), b.leaf()))
    }
}

/// Whether `a` and `b`, pointers of one type, hold the same address: an identity test,
/// as Rust's `std::ptr::eq`. Nothing is read through either.
pub fn ptr_eq<A, B>(a: A, b: B) -> PtrEq<A, B>
where
    A: Staged,
    A::Out: RawPointer,
    B: Staged<Out = A::Out>,
{
    PtrEq { a, b }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_load_store_i64() {
        let mut compiler = Compiler::new();

        let write_fn = compiler.fun1("write_42", |ctx, mut ptr: Var<SRefMut<i64>>| {
            ctx.emit(store_ref(&mut ptr, Const::<i64>::new(42)));
            load_ref_mut(&mut ptr)
        });

        let compiled = compiler.compile(write_fn).expect("compilation failed");
        let f = compiled.as_fn();

        let mut value = 0i64;
        let result = f.call(&mut value);

        assert_eq!(value, 42);
        assert_eq!(result, 42);
    }

    #[test]
    fn test_load_f64() {
        let mut compiler = Compiler::new();

        let read_fn = compiler.fun1("read", |_ctx, ptr: Var<SRef<f64>>| load_ref(ptr));

        let compiled = compiler.compile(read_fn).expect("compilation failed");
        let f = compiled.as_fn();

        let value = 3.15159;
        let result = f.call(&value);

        assert_eq!(result, 3.15159);
    }

    #[test]
    fn test_raw_ptr_load_store() {
        let mut compiler = Compiler::new();

        // Using raw pointer types (SPtr/SMutPtr)
        let write_fn = compiler.fun1("write_ptr", |ctx, ptr: Var<SMutPtr<i64>>| {
            // SAFETY: the generated function is called with a valid, aligned
            // pointer to the live `value` below.
            ctx.emit(unsafe { store(ptr, Const::<i64>::new(99)) });
            // SAFETY: as above.
            unsafe { load_mut(ptr) }
        });

        let compiled = compiler.compile(write_fn).expect("compilation failed");
        let f = compiled.as_fn();

        let mut value = 0i64;
        let result = f.call(&mut value);

        assert_eq!(value, 99);
        assert_eq!(result, 99);
    }

    #[test]
    fn test_ptr_offset() {
        let mut compiler = Compiler::new();

        let test_fn = compiler.fun1("test_offset", |_ctx, ptr: Var<SPtr<i64>>| {
            // SAFETY: the generated function is called with the five-element
            // `array` below, and index 2 is initialized and in bounds.
            unsafe { load(ptr_offset(ptr, Const::<i64>::new(2))) }
        });

        let compiled = compiler.compile(test_fn).expect("compilation failed");
        let f = compiled.as_fn();

        let array = [10i64, 20, 30, 40, 50];
        let result = f.call(array.as_ptr());

        assert_eq!(result, 30);
    }

    #[test]
    fn test_array_index() {
        let mut compiler = Compiler::new();

        let get_third = compiler.fun1("get_third", |_ctx, ptr: Var<SPtr<i64>>| {
            // SAFETY: the generated function is called with the five-element
            // `array` below, and index 3 is initialized and in bounds.
            unsafe { array_index(ptr, Const::<i64>::new(3)) }
        });

        let compiled = compiler.compile(get_third).expect("compilation failed");
        let f = compiled.as_fn();

        let array = [100i64, 200, 300, 400, 500];
        let result = f.call(array.as_ptr());

        assert_eq!(result, 400);
    }
}
