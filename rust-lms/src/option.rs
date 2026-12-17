//! Option types for staged computations with FFI-safe representation.
//!
//! This module provides:
//! - `COption<T>`: FFI-safe Option with explicit discriminant (`#[repr(C, u64)]`)
//! - `COptionType<T>`: StagedType for `COption<T>`
//! - `OptRefType<T>`: Niche-optimized `Option<&T>` (null = None)
//! - `OptMutRefType<T>`: Niche-optimized `Option<&mut T>` (null = None)
//!
//! # FFI-Safe Options
//!
//! `COption<T>` uses `#[repr(C, u64)]` for predictable layout:
//! - Discriminant at offset 0 (u64): 0 = None, 1 = Some
//! - Value at the first properly aligned offset after the discriminant
//!
//! This allows safe interop with Rust code across FFI boundaries.
//!
//! # Niche-Optimized Reference Options
//!
//! For pointer types, we use niche optimization:
//! - `OptRefType<T>` / `OptMutRefType<T>` are single pointer values
//! - null (0) = None
//! - non-null = Some(pointer)

use crate::{
    ctx::Ctx,
    refer::{SRef, SRefMut},
    staged::{CompilationContext, IntoStaged, Staged, Value, Var},
    types::{IntCmp, RuntimeParam, RuntimeResult, ScalarType, StagedType},
};
use std::marker::PhantomData;

// =============================================================================
// COption: FFI-safe Option type
// =============================================================================

/// FFI-safe Option with explicit u64 discriminant for cross-language compatibility.
///
/// Uses `#[repr(C, u64)]` enum:
/// - Discriminant: u64 at offset 0 (0 = None, 1 = Some)
/// - Value: T at the first properly aligned offset after the discriminant
///
/// This has identical memory layout to `struct { tag: u64, value: T }`.
#[repr(C, u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum COption<T> {
    None = 0,
    Some(T),
}

impl<T: Copy> COption<T> {
    /// Returns `true` if the option is a `Some` value.
    pub fn is_some(&self) -> bool {
        matches!(self, COption::Some(_))
    }

    /// Returns `true` if the option is a `None` value.
    pub fn is_none(&self) -> bool {
        matches!(self, COption::None)
    }

    /// Returns the contained value if Some, or the provided default.
    pub fn unwrap_or(self, default: T) -> T {
        match self {
            COption::Some(v) => v,
            COption::None => default,
        }
    }

    /// Returns the contained value if Some.
    /// # Safety
    /// Caller must ensure this is a Some variant.
    pub unsafe fn unwrap_unchecked(self) -> T {
        // SAFETY: the caller promises `Some`, so `None` is unreachable.
        unsafe {
            match self {
                COption::Some(v) => v,
                COption::None => std::hint::unreachable_unchecked(),
            }
        }
    }
}

impl<T: Copy> From<Option<T>> for COption<T> {
    fn from(opt: Option<T>) -> Self {
        match opt {
            Some(v) => COption::Some(v),
            None => COption::None,
        }
    }
}

impl<T: Copy> From<COption<T>> for Option<T> {
    fn from(opt: COption<T>) -> Self {
        match opt {
            COption::Some(v) => Some(v),
            COption::None => None,
        }
    }
}

// =============================================================================
// COptionType: StagedType for COption<T>
// =============================================================================

/// Staged type marker for `COption<T>`.
///
/// Represented as a pointer to a stack slot containing:
/// - Offset 0: discriminant (u64)
/// - Offset 8: value (T)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct COptionType<T: StagedType> {
    _phantom: PhantomData<T>,
}

// SAFETY: a struct staged by address, whose size and alignment are taken from the
// `#[repr(C, u64)]` Rust type; `payload_offset` derives the same layout.
unsafe impl<T: StagedType> StagedType for COptionType<T> {
    type RuntimeValue = COption<T::RuntimeValue>;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }

    fn is_copy_struct() -> bool {
        true
    }

    fn size_of() -> usize {
        std::mem::size_of::<COption<T::RuntimeValue>>()
    }

    fn align_of() -> usize {
        std::mem::align_of::<COption<T::RuntimeValue>>()
    }
}

impl<T: StagedType> COptionType<T> {
    /// Byte offset of the payload inside the `#[repr(C, u64)] COption<T>` layout:
    /// the 8-byte discriminant rounded up to `T`'s alignment.
    ///
    /// This is the single source of truth for the payload offset. Every codegen
    /// site that loads/stores through a `COption` — including the opaque-iterator
    /// loop in `func.rs`, which cannot see `COption`'s Rust layout directly — must
    /// call this rather than re-deriving `align_up(8, align)` inline, per the
    /// project's "slice/pointer layout lives in exactly one place" invariant.
    pub(crate) fn payload_offset() -> usize {
        let alignment = T::align_of();
        debug_assert!(alignment.is_power_of_two());
        8usize.div_ceil(alignment) * alignment
    }
}

// SAFETY: passed as the runtime value itself.
unsafe impl<T: StagedType> RuntimeParam for COptionType<T> {
    type Arg<'call> = COption<T::RuntimeValue>;
}

// SAFETY: returned as the runtime value itself.
unsafe impl<T: StagedType> RuntimeResult for COptionType<T> {
    type Output<'call> = COption<T::RuntimeValue>;
}

// =============================================================================
// OptRefType / OptMutRefType: Niche-optimized reference options
// =============================================================================

/// Staged type for `Option<&T>` using niche optimization.
///
/// Single i64 value: null = None, non-null = Some(&T)
#[derive(Debug, PartialEq, Eq)]
pub struct OptRefType<T: StagedType> {
    _phantom: PhantomData<*const T>,
}

// A phantom, so `Copy` whatever `T` is (as `SRef`).
impl<T: StagedType> Clone for OptRefType<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: StagedType> Copy for OptRefType<T> {}

// SAFETY: one address, a `Ptr` scalar, like `*const T` (null is `None`).
unsafe impl<T: StagedType> StagedType for OptRefType<T> {
    /// Null is `None`; the safe, lifetime-bounded view is
    /// `RuntimeParam::Arg<'call>` / `RuntimeResult::Output<'call>`.
    type RuntimeValue = *const T::RuntimeValue;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
}

// SAFETY: an `Option<&T>` is `Copy`: a shared reference may be duplicated.
unsafe impl<T: StagedType> crate::types::CopyType for OptRefType<T> {}

// SAFETY: `Option<&T>` is represented as a nullable `*const T`; a `Some` from a safe
// caller is valid, and not written through, for the call.
unsafe impl<T> RuntimeParam for OptRefType<T>
where
    T: StagedType,
    T::RuntimeValue: 'static,
{
    type Arg<'call> = Option<&'call T::RuntimeValue>;
}

// SAFETY: as for `SRef`'s `RuntimeResult` (refer.rs), with null for `None`.
unsafe impl<T> RuntimeResult for OptRefType<T>
where
    T: StagedType,
    T::RuntimeValue: 'static,
{
    type Output<'call> = Option<&'call T::RuntimeValue>;
}

/// Staged type for `Option<&mut T>` using niche optimization.
///
/// Single i64 value: null = None, non-null = Some(&mut T)
///
/// A staged optional mutable reference remains a unique capability:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn duplicate(value: Var<OptMutRefType<i64>>) {
///     let first = value;
///     let second = value;
///     let _ = (first, second);
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptMutRefType<T: StagedType> {
    _phantom: PhantomData<*mut T>,
}

// SAFETY: one address, a `Ptr` scalar, like `*mut T` (null is `None`).
unsafe impl<T: StagedType> StagedType for OptMutRefType<T> {
    type RuntimeValue = *mut T::RuntimeValue;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
}

// SAFETY: `Option<&mut T>` is represented as a nullable `*mut T`; a `Some` from a safe
// caller is valid and unique for the call, and the type is not `CopyType`.
unsafe impl<T> RuntimeParam for OptMutRefType<T>
where
    T: StagedType,
    T::RuntimeValue: 'static,
{
    type Arg<'call> = Option<&'call mut T::RuntimeValue>;
}

// SAFETY: as for `SRefMut`'s `RuntimeResult` (refer.rs), with null for `None`.
unsafe impl<T> RuntimeResult for OptMutRefType<T>
where
    T: StagedType,
    T::RuntimeValue: 'static,
{
    type Output<'call> = Option<&'call mut T::RuntimeValue>;
}

// =============================================================================
// Creating COption values
// =============================================================================

/// Expression to create `COption::Some(value)`.
#[derive(Clone)]
pub struct CSome<T: StagedType, E> {
    value: E,
    _phantom: PhantomData<T>,
}

impl<T: StagedType, E: Staged<Out = T>> Staged for CSome<T, E> {
    type Out = COptionType<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // Get the inner value
        let value = self.value.codegen(ctx);

        // Allocate stack slot for COption<T>
        let size = COptionType::<T>::size_of() as u32;
        let alignment = COptionType::<T>::align_of();
        let stack_slot = ctx.alloc_stack_slot(size, alignment.trailing_zeros() as u8);

        let ptr = ctx.stack_addr(stack_slot, 0);

        // Store discriminant = 1 (Some)
        let one = ctx.iconst(ScalarType::I64, 1);
        ctx.store(one, ptr, 0);

        let payload_offset = COptionType::<T>::payload_offset() as i64;
        let payload_ptr = ctx.ptr_offset_const(ptr, payload_offset);

        ctx.store_value::<T>(payload_ptr, Value::into_raw(value));

        Value::scalar(ptr)
    }
}

/// Create a `COption::Some(value)` expression.
pub fn c_some<T: StagedType, E: IntoStaged<T>>(value: E) -> CSome<T, E::Staged> {
    CSome {
        value: value.into_staged(),
        _phantom: PhantomData,
    }
}

/// Expression to create `COption::None`.
#[derive(Clone, Copy)]
pub struct CNone<T: StagedType> {
    _phantom: PhantomData<T>,
}

impl<T: StagedType> Staged for CNone<T> {
    type Out = COptionType<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let size = COptionType::<T>::size_of() as u32;
        let alignment = COptionType::<T>::align_of();
        let stack_slot = ctx.alloc_stack_slot(size, alignment.trailing_zeros() as u8);

        let ptr = ctx.stack_addr(stack_slot, 0);

        // Store discriminant = 0 (None)
        let zero = ctx.iconst(ScalarType::I64, 0);
        ctx.store(zero, ptr, 0);

        Value::scalar(ptr)
    }
}

/// Create a `COption::None` expression.
pub fn c_none<T: StagedType>() -> CNone<T> {
    CNone {
        _phantom: PhantomData,
    }
}

// =============================================================================
// Creating OptRef/OptMutRef values (niche-optimized)
// =============================================================================

/// Expression to create `Some(&value)` for niche-optimized reference option.
#[derive(Clone)]
pub struct OptRefSome<T: StagedType, E> {
    reference: E,
    _phantom: PhantomData<*const T>,
}

impl<T: StagedType, E: Staged<Out = SRef<T>>> Staged for OptRefSome<T, E> {
    type Out = OptRefType<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // `Some(&T)` is the non-null pointer itself.
        self.reference.codegen(ctx).retype()
    }
}

/// Create an `Option<&T>::Some(ref)` expression.
pub fn opt_ref_some<T: StagedType, E: Staged<Out = SRef<T>>>(reference: E) -> OptRefSome<T, E> {
    OptRefSome {
        reference,
        _phantom: PhantomData,
    }
}

/// Expression to create `None` for niche-optimized reference option.
#[derive(Clone, Copy)]
pub struct OptRefNone<T: StagedType> {
    _phantom: PhantomData<*const T>,
}

impl<T: StagedType> Staged for OptRefNone<T> {
    type Out = OptRefType<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        Value::scalar(ctx.null_ptr())
    }
}

/// Create an `Option<&T>::None` expression.
pub fn opt_ref_none<T: StagedType>() -> OptRefNone<T> {
    OptRefNone {
        _phantom: PhantomData,
    }
}

/// Expression to create `Some(&mut value)` for niche-optimized mutable reference option.
pub struct OptMutRefSome<T: StagedType, E> {
    reference: E,
    _phantom: PhantomData<*mut T>,
}

impl<T: StagedType, E: Staged<Out = SRefMut<T>>> Staged for OptMutRefSome<T, E> {
    type Out = OptMutRefType<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // `Some(&mut T)` is the non-null pointer itself.
        self.reference.codegen(ctx).retype()
    }
}

/// Create an `Option<&mut T>::Some(ref)` expression.
pub fn opt_mut_ref_some<T: StagedType, E: Staged<Out = SRefMut<T>>>(
    reference: E,
) -> OptMutRefSome<T, E> {
    OptMutRefSome {
        reference,
        _phantom: PhantomData,
    }
}

/// Expression to create `None` for niche-optimized mutable reference option.
#[derive(Clone, Copy)]
pub struct OptMutRefNone<T: StagedType> {
    _phantom: PhantomData<*mut T>,
}

impl<T: StagedType> Staged for OptMutRefNone<T> {
    type Out = OptMutRefType<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        Value::scalar(ctx.null_ptr())
    }
}

/// Create an `Option<&mut T>::None` expression.
pub fn opt_mut_ref_none<T: StagedType>() -> OptMutRefNone<T> {
    OptMutRefNone {
        _phantom: PhantomData,
    }
}

// =============================================================================
// Querying: is_some, is_none
// =============================================================================

/// Expression to check if a `COption` is `Some`.
#[derive(Clone)]
pub struct IsSome<E> {
    opt: E,
}

impl<T: StagedType, E: Staged<Out = COptionType<T>>> Staged for IsSome<E> {
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let opt_ptr = self.opt.codegen(ctx);
        // Load discriminant from offset 0
        let discriminant = ctx.load(ScalarType::I64, opt_ptr.leaf(), 0);
        // discriminant != 0
        Value::scalar(ctx.icmp_imm(IntCmp::Ne, discriminant, 0))
    }
}

/// Check if a `COption` is `Some`.
pub fn is_some<T: StagedType, E: Staged<Out = COptionType<T>>>(opt: E) -> IsSome<E> {
    IsSome { opt }
}

/// Expression to check if a `COption` is `None`.
#[derive(Clone)]
pub struct IsNone<E> {
    opt: E,
}

impl<T: StagedType, E: Staged<Out = COptionType<T>>> Staged for IsNone<E> {
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let opt_ptr = self.opt.codegen(ctx);
        let discriminant = ctx.load(ScalarType::I64, opt_ptr.leaf(), 0);
        // discriminant == 0
        Value::scalar(ctx.icmp_imm(IntCmp::Eq, discriminant, 0))
    }
}

/// The payload of a `COption` without checking its tag.
///
/// Crate-internal: the opaque-iterator cursors read the payload only on the
/// path where the tag was just tested `Some`.
pub(crate) struct PayloadUnchecked<E> {
    opt: E,
}

// Reads `T` at `COptionType::payload_offset`, the single source of
// truth for the payload position; callers only use it after a `Some` test.
impl<T: StagedType, E: Staged<Out = COptionType<T>>> Staged for PayloadUnchecked<E> {
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let opt_ptr = self.opt.codegen(ctx).leaf();
        let offset = COptionType::<T>::payload_offset() as i64;
        let payload = ctx.ptr_offset_const(opt_ptr, offset);
        Value::from_raw(ctx.load_value::<T>(payload))
    }
}

/// # Safety
///
/// `opt` must be `Some` at execution.
pub(crate) unsafe fn payload_unchecked<T: StagedType, E: Staged<Out = COptionType<T>>>(
    opt: E,
) -> PayloadUnchecked<E> {
    PayloadUnchecked { opt }
}

/// Check if a `COption` is `None`.
pub fn is_none<T: StagedType, E: Staged<Out = COptionType<T>>>(opt: E) -> IsNone<E> {
    IsNone { opt }
}

// =============================================================================
// Querying for OptRef/OptMutRef (niche-optimized)
// =============================================================================

/// Expression to check if a niche-optimized reference option is `Some`.
#[derive(Clone)]
pub struct IsRefSome<E> {
    opt: E,
}

impl<T: StagedType, E: Staged<Out = OptRefType<T>>> Staged for IsRefSome<E> {
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.opt.codegen(ctx);
        // ptr != null
        Value::scalar(ctx.icmp_imm(IntCmp::Ne, ptr.leaf(), 0))
    }
}

/// Check if an `Option<&T>` is `Some`.
pub fn is_ref_some<T: StagedType, E: Staged<Out = OptRefType<T>>>(opt: E) -> IsRefSome<E> {
    IsRefSome { opt }
}

/// Expression to check if a niche-optimized reference option is `None`.
#[derive(Clone)]
pub struct IsRefNone<E> {
    opt: E,
}

impl<T: StagedType, E: Staged<Out = OptRefType<T>>> Staged for IsRefNone<E> {
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.opt.codegen(ctx);
        // ptr == null
        Value::scalar(ctx.icmp_imm(IntCmp::Eq, ptr.leaf(), 0))
    }
}

/// Check if an `Option<&T>` is `None`.
pub fn is_ref_none<T: StagedType, E: Staged<Out = OptRefType<T>>>(opt: E) -> IsRefNone<E> {
    IsRefNone { opt }
}

// Similar for OptMutRef
/// Check if an `Option<&mut T>` is `Some`.
#[derive(Clone)]
pub struct IsMutRefSome<E> {
    opt: E,
}

impl<T: StagedType, E: Staged<Out = OptMutRefType<T>>> Staged for IsMutRefSome<E> {
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.opt.codegen(ctx);
        Value::scalar(ctx.icmp_imm(IntCmp::Ne, ptr.leaf(), 0))
    }
}

pub fn is_mut_ref_some<T: StagedType, E: Staged<Out = OptMutRefType<T>>>(
    opt: E,
) -> IsMutRefSome<E> {
    IsMutRefSome { opt }
}

/// Check if an `Option<&mut T>` is `None`.
#[derive(Clone)]
pub struct IsMutRefNone<E> {
    opt: E,
}

impl<T: StagedType, E: Staged<Out = OptMutRefType<T>>> Staged for IsMutRefNone<E> {
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.opt.codegen(ctx);
        Value::scalar(ctx.icmp_imm(IntCmp::Eq, ptr.leaf(), 0))
    }
}

pub fn is_mut_ref_none<T: StagedType, E: Staged<Out = OptMutRefType<T>>>(
    opt: E,
) -> IsMutRefNone<E> {
    IsMutRefNone { opt }
}

/// Unwrap an `Option<&T>` the plan requires to be `Some`: the reference, or a trap.
#[derive(Clone)]
pub struct ExpectRef<E> {
    opt: E,
    message: &'static str,
}

impl<T: StagedType, E: Staged<Out = OptRefType<T>>> Staged for ExpectRef<E> {
    type Out = SRef<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.opt.codegen(ctx);
        let some = ctx.icmp_imm(IntCmp::Ne, ptr.leaf(), 0);
        ctx.trap_unless(some, self.message);
        // A non-null `Option<&T>` is a `&T`: the same address.
        Value::from_raw(Value::into_raw(ptr))
    }
}

/// The reference in an `Option<&T>` that must be `Some`; the program stops (a trap)
/// when it is `None`. For state a plan needs, checked once where the kernel starts.
pub fn expect_ref<T: StagedType, E: Staged<Out = OptRefType<T>>>(
    opt: E,
    message: &'static str,
) -> ExpectRef<E> {
    ExpectRef { opt, message }
}

/// Unwrap an `Option<&mut T>` the plan requires to be `Some`: the reference, or a trap.
pub struct ExpectMutRef<E> {
    opt: E,
    message: &'static str,
}

impl<T: StagedType, E: Staged<Out = OptMutRefType<T>>> Staged for ExpectMutRef<E> {
    type Out = SRefMut<T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.opt.codegen(ctx);
        let some = ctx.icmp_imm(IntCmp::Ne, ptr.leaf(), 0);
        ctx.trap_unless(some, self.message);
        // A non-null `Option<&mut T>` is a `&mut T`: the same address, and still unique.
        Value::from_raw(Value::into_raw(ptr))
    }
}

/// The reference in an `Option<&mut T>` that must be `Some`; the program stops (a trap)
/// when it is `None`. For state a plan needs, checked once where the kernel starts.
pub fn expect_mut_ref<T: StagedType, E: Staged<Out = OptMutRefType<T>>>(
    opt: E,
    message: &'static str,
) -> ExpectMutRef<E> {
    ExpectMutRef { opt, message }
}

mod may_be_null_sealed {
    pub trait Sealed {}
}

/// Staged types whose runtime value is an address that may be null: the only staged
/// types a derived struct may give an `Option<&'a T>` / `Option<&'a mut T>` field.
/// (An `SRef`/`SRefMut` would let a kernel read through `None`.)
pub trait MayBeNull: StagedType + may_be_null_sealed::Sealed {}

impl<T: StagedType> may_be_null_sealed::Sealed for OptRefType<T> {}
impl<T: StagedType> MayBeNull for OptRefType<T> {}
impl<T: StagedType> may_be_null_sealed::Sealed for OptMutRefType<T> {}
impl<T: StagedType> MayBeNull for OptMutRefType<T> {}
impl<T: StagedType> may_be_null_sealed::Sealed for crate::refer::SPtr<T> {}
impl<T: StagedType> MayBeNull for crate::refer::SPtr<T> {}
impl<T: StagedType> may_be_null_sealed::Sealed for crate::refer::SMutPtr<T> {}
impl<T: StagedType> MayBeNull for crate::refer::SMutPtr<T> {}

// =============================================================================
// UnwrapOr: Extract value with default
// =============================================================================

/// Expression to unwrap a `COption` with a default value.
#[derive(Clone)]
pub struct UnwrapOr<E, D, T: StagedType> {
    opt: E,
    default: D,
    _phantom: PhantomData<T>,
}

impl<T: StagedType, E: Staged<Out = COptionType<T>>, D: Staged<Out = T>> Staged
    for UnwrapOr<E, D, T>
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let opt_ptr = self.opt.codegen(ctx);

        // Load discriminant
        let discriminant = ctx.load(ScalarType::I64, opt_ptr.leaf(), 0);

        // Create blocks for if-then-else
        let some_block = ctx.create_block();
        let none_block = ctx.create_block();
        let merge_block = ctx.create_block();

        ctx.append_value_block_params::<T>(merge_block);

        // Branch: if discriminant != 0, go to some_block, else none_block
        ctx.brif(discriminant, some_block, &[], none_block, &[]);

        let payload_offset = COptionType::<T>::payload_offset() as i64;

        // Some block: load the aligned payload.
        ctx.switch_to_block(some_block);
        ctx.seal_block(some_block);
        let payload_ptr = ctx.ptr_offset_const(opt_ptr.leaf(), payload_offset);
        let some_val = ctx.load_value::<T>(payload_ptr);
        ctx.jump_value(merge_block, some_val);

        // None block: use default
        ctx.switch_to_block(none_block);
        ctx.seal_block(none_block);
        let default_val = self.default.codegen(ctx);
        ctx.jump_value(merge_block, Value::into_raw(default_val));

        // Merge block
        ctx.switch_to_block(merge_block);
        ctx.seal_block(merge_block);

        Value::from_raw(ctx.block_value::<T>(merge_block))
    }
}

/// Unwrap a `COption` with a default value.
pub fn unwrap_or<T: StagedType, E: Staged<Out = COptionType<T>>, D: IntoStaged<T>>(
    opt: E,
    default: D,
) -> UnwrapOr<E, D::Staged, T> {
    UnwrapOr {
        opt,
        default: default.into_staged(),
        _phantom: PhantomData,
    }
}

// =============================================================================
// MatchOpt: Pattern matching with variable binding
// =============================================================================

/// Expression for pattern matching on `COption` with variable binding.
///
/// Similar to Rust's `match opt { Some(x) => ..., None => ... }`.
pub struct MatchOpt<T, OUT, OPT, SomeBody, NoneBody>
where
    T: StagedType,
    OUT: StagedType,
{
    opt: OPT,
    some_body: SomeBody,
    none_body: NoneBody,
    /// Variable ID for the bound value in some_body
    bound_var_id: usize,
    _phantom: PhantomData<(T, OUT)>,
}

impl<T, OUT, OPT, SomeBody, NoneBody> Staged for MatchOpt<T, OUT, OPT, SomeBody, NoneBody>
where
    T: StagedType,
    OUT: StagedType,
    OPT: Staged<Out = COptionType<T>>,
    SomeBody: Staged<Out = OUT>,
    NoneBody: Staged<Out = OUT>,
{
    type Out = OUT;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let opt_ptr = self.opt.codegen(ctx);

        // Load discriminant
        let discriminant = ctx.load(ScalarType::I64, opt_ptr.leaf(), 0);

        // Create blocks
        let some_block = ctx.create_block();
        let none_block = ctx.create_block();
        let merge_block = ctx.create_block();

        ctx.append_value_block_params::<OUT>(merge_block);

        // Branch based on discriminant
        ctx.brif(discriminant, some_block, &[], none_block, &[]);

        // Some block: bind value and execute some_body
        ctx.switch_to_block(some_block);
        ctx.seal_block(some_block);

        let payload_offset = COptionType::<T>::payload_offset() as i64;

        let payload_ptr = ctx.ptr_offset_const(opt_ptr.leaf(), payload_offset);
        let bound_val = ctx.load_value::<T>(payload_ptr);
        let some_result = ctx.scoped(|ctx| {
            ctx.assign_var::<T>(self.bound_var_id, bound_val, false);

            self.some_body.codegen(ctx)
        });
        ctx.jump_value(merge_block, Value::into_raw(some_result));

        // None block: execute none_body
        ctx.switch_to_block(none_block);
        ctx.seal_block(none_block);
        let none_result = self.none_body.codegen(ctx);
        ctx.jump_value(merge_block, Value::into_raw(none_result));

        // Merge block
        ctx.switch_to_block(merge_block);
        ctx.seal_block(merge_block);

        Value::from_raw(ctx.block_value::<OUT>(merge_block))
    }
}

/// Pattern match on a `COption`, binding the value in the Some branch.
///
/// The `some_fn` closure receives a `Ctx` context and a `Var<T>` bound
/// to the unwrapped value, similar to how `fun1` works.
///
/// # Example
/// ```ignore
/// let result = match_opt(
///     &mut compiler,
///     some_option_expr,
///     |ctx, val| add(val, 1i64),  // Some(x) => x + 1
///     Const::<i64>::new(0),   // None => 0
/// );
/// ```
pub fn match_opt<T, OUT, OPT, SomeFn, SomeBody, NoneBody>(
    ctx: &Ctx,
    opt: OPT,
    some_fn: SomeFn,
    none_body: NoneBody,
) -> MatchOpt<T, OUT, OPT, SomeBody, NoneBody>
where
    T: StagedType,
    OUT: StagedType,
    OPT: Staged<Out = COptionType<T>>,
    SomeFn: FnOnce(&Ctx, Var<T>) -> SomeBody,
    SomeBody: Staged<Out = OUT>,
    NoneBody: Staged<Out = OUT>,
{
    // Allocate variable for bound value
    // SAFETY: the variable is assigned the payload in the `Some` branch, the only place
    // it is in scope.
    let bound_var: Var<T> = unsafe { ctx.var_unchecked() };
    let bound_var_id = bound_var.id;

    // Build the some_body by calling the closure
    let some_body = some_fn(ctx, bound_var);

    MatchOpt {
        opt,
        some_body,
        none_body,
        bound_var_id,
        _phantom: PhantomData,
    }
}

// =============================================================================
// MatchOptRef: Pattern matching for niche-optimized reference options
// =============================================================================

/// Pattern match on an `Option<&T>` (niche-optimized).
pub struct MatchOptRef<T, OUT, OPT, SomeBody, NoneBody>
where
    T: StagedType,
    OUT: StagedType,
{
    opt: OPT,
    some_body: SomeBody,
    none_body: NoneBody,
    bound_var_id: usize,
    _phantom: PhantomData<(T, OUT)>,
}

impl<T, OUT, OPT, SomeBody, NoneBody> Staged for MatchOptRef<T, OUT, OPT, SomeBody, NoneBody>
where
    T: StagedType,
    OUT: StagedType,
    OPT: Staged<Out = OptRefType<T>>,
    SomeBody: Staged<Out = OUT>,
    NoneBody: Staged<Out = OUT>,
{
    type Out = OUT;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.opt.codegen(ctx);

        let some_block = ctx.create_block();
        let none_block = ctx.create_block();
        let merge_block = ctx.create_block();

        ctx.append_value_block_params::<OUT>(merge_block);

        // Branch: if ptr != null, it's Some
        ctx.brif(ptr.leaf(), some_block, &[], none_block, &[]);

        // Some block: ptr IS the reference
        ctx.switch_to_block(some_block);
        ctx.seal_block(some_block);

        let some_result = ctx.scoped(|ctx| {
            ctx.assign_var::<SRef<T>>(self.bound_var_id, Value::into_raw(ptr), false);

            self.some_body.codegen(ctx)
        });
        ctx.jump_value(merge_block, Value::into_raw(some_result));

        // None block
        ctx.switch_to_block(none_block);
        ctx.seal_block(none_block);
        let none_result = self.none_body.codegen(ctx);
        ctx.jump_value(merge_block, Value::into_raw(none_result));

        // Merge
        ctx.switch_to_block(merge_block);
        ctx.seal_block(merge_block);

        Value::from_raw(ctx.block_value::<OUT>(merge_block))
    }
}

/// Pattern match on an `Option<&T>`.
pub fn match_opt_ref<T, OUT, OPT, SomeFn, SomeBody, NoneBody>(
    ctx: &Ctx,
    opt: OPT,
    some_fn: SomeFn,
    none_body: NoneBody,
) -> MatchOptRef<T, OUT, OPT, SomeBody, NoneBody>
where
    T: StagedType,
    OUT: StagedType,
    OPT: Staged<Out = OptRefType<T>>,
    SomeFn: FnOnce(&Ctx, Var<SRef<T>>) -> SomeBody,
    SomeBody: Staged<Out = OUT>,
    NoneBody: Staged<Out = OUT>,
{
    // SAFETY: the variable is assigned the payload in the `Some` branch, the only place
    // it is in scope.
    let bound_var: Var<SRef<T>> = unsafe { ctx.var_unchecked() };
    let bound_var_id = bound_var.id;
    let some_body = some_fn(ctx, bound_var);

    MatchOptRef {
        opt,
        some_body,
        none_body,
        bound_var_id,
        _phantom: PhantomData,
    }
}

/// Pattern match on an `Option<&mut T>`.
pub struct MatchOptMutRef<T, OUT, OPT, SomeBody, NoneBody>
where
    T: StagedType,
    OUT: StagedType,
{
    opt: OPT,
    some_body: SomeBody,
    none_body: NoneBody,
    bound_var_id: usize,
    _phantom: PhantomData<(T, OUT)>,
}

impl<T, OUT, OPT, SomeBody, NoneBody> Staged for MatchOptMutRef<T, OUT, OPT, SomeBody, NoneBody>
where
    T: StagedType,
    OUT: StagedType,
    OPT: Staged<Out = OptMutRefType<T>>,
    SomeBody: Staged<Out = OUT>,
    NoneBody: Staged<Out = OUT>,
{
    type Out = OUT;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let ptr = self.opt.codegen(ctx);

        let some_block = ctx.create_block();
        let none_block = ctx.create_block();
        let merge_block = ctx.create_block();

        ctx.append_value_block_params::<OUT>(merge_block);

        ctx.brif(ptr.leaf(), some_block, &[], none_block, &[]);

        ctx.switch_to_block(some_block);
        ctx.seal_block(some_block);

        let some_result = ctx.scoped(|ctx| {
            ctx.assign_var::<SRefMut<T>>(self.bound_var_id, Value::into_raw(ptr), false);

            self.some_body.codegen(ctx)
        });
        ctx.jump_value(merge_block, Value::into_raw(some_result));

        ctx.switch_to_block(none_block);
        ctx.seal_block(none_block);
        let none_result = self.none_body.codegen(ctx);
        ctx.jump_value(merge_block, Value::into_raw(none_result));

        ctx.switch_to_block(merge_block);
        ctx.seal_block(merge_block);

        Value::from_raw(ctx.block_value::<OUT>(merge_block))
    }
}

/// Pattern match on an `Option<&mut T>`.
pub fn match_opt_mut_ref<T, OUT, OPT, SomeFn, SomeBody, NoneBody>(
    ctx: &Ctx,
    opt: OPT,
    some_fn: SomeFn,
    none_body: NoneBody,
) -> MatchOptMutRef<T, OUT, OPT, SomeBody, NoneBody>
where
    T: StagedType,
    OUT: StagedType,
    OPT: Staged<Out = OptMutRefType<T>>,
    SomeFn: FnOnce(&Ctx, Var<SRefMut<T>>) -> SomeBody,
    SomeBody: Staged<Out = OUT>,
    NoneBody: Staged<Out = OUT>,
{
    // SAFETY: the variable is assigned the payload in the `Some` branch, the only place
    // it is in scope.
    let bound_var: Var<SRefMut<T>> = unsafe { ctx.var_unchecked() };
    let bound_var_id = bound_var.id;
    let some_body = some_fn(ctx, bound_var);

    MatchOptMutRef {
        opt,
        some_body,
        none_body,
        bound_var_id,
        _phantom: PhantomData,
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct AlignedPayload([u8; 16]);

    // SAFETY: size and alignment are the Rust type's.
    unsafe impl StagedType for AlignedPayload {
        type RuntimeValue = Self;

        fn scalar_type() -> ScalarType {
            ScalarType::Ptr
        }

        fn size_of() -> usize {
            std::mem::size_of::<Self>()
        }

        fn align_of() -> usize {
            std::mem::align_of::<Self>()
        }

        fn is_copy_struct() -> bool {
            true
        }
    }
    #[test]
    fn c_option_respects_overaligned_payload_layout() {
        assert_eq!(COptionType::<AlignedPayload>::payload_offset(), 16);
        assert_eq!(COptionType::<AlignedPayload>::size_of(), 32);
        assert_eq!(COptionType::<AlignedPayload>::align_of(), 16);
        assert_eq!(
            COptionType::<AlignedPayload>::size_of(),
            std::mem::size_of::<COption<AlignedPayload>>()
        );
        assert_eq!(
            COptionType::<AlignedPayload>::align_of(),
            std::mem::align_of::<COption<AlignedPayload>>()
        );

        let option = COption::Some(AlignedPayload([0x5a; 16]));
        let bytes = &option as *const COption<AlignedPayload> as *const u8;
        // SAFETY: the payload offset and its first byte are within `option`.
        assert_eq!(unsafe { *bytes.add(16) }, 0x5a);
    }
}
