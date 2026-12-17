//! Type system for staged computations.
//!
//! This module defines:
//! - `StagedType`: Base trait for all types that can participate in staged computation
//! - `ConstantType`: Trait for types that can be compile-time constants
//! - Concrete type markers: `i64`, `u64`, `bool`, etc.

use cranelift_codegen::ir::{
    condcodes::{FloatCC, IntCC},
    types,
};

use crate::staged::{CompilationContext, RawValue};

// =============================================================================
// Backend-neutral scalar type (Phase 0 of docs/llvm.md)
// =============================================================================

/// Backend-neutral IR type representation.
///
/// The backend-neutral source of truth: each backend lowers it to its own IR
/// type ([`ScalarType::to_cranelift`] for Cranelift, `scalar_to_mlir` for MLIR).
///
/// Note `Bool` and `Ptr` are distinct from `I8`/`I64` even though both *currently*
/// lower to the same Cranelift type: an MLIR backend needs `Bool`→`i1` at
/// comparisons/branches and `Ptr`→`llvm.ptr` (see docs/llvm.md §8b/§8c).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum ScalarType {
    Bool,
    I8,
    I16,
    I32,
    I64,
    I128,
    F32,
    F64,
    Ptr,
}

impl ScalarType {
    pub(crate) fn is_integer(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::I128
        )
    }

    pub(crate) fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub(crate) fn bit_width(self) -> u16 {
        match self {
            Self::Bool => 1,
            Self::I8 => 8,
            Self::I16 => 16,
            Self::I32 | Self::F32 => 32,
            Self::I64 | Self::F64 | Self::Ptr => 64,
            Self::I128 => 128,
        }
    }

    /// Lower to the Cranelift IR type. `Bool` and `Ptr` fold onto `I8`/`I64` — the
    /// Cranelift representation makes no such distinction.
    pub fn to_cranelift(self) -> cranelift_codegen::ir::Type {
        match self {
            ScalarType::Bool | ScalarType::I8 => types::I8,
            ScalarType::I16 => types::I16,
            ScalarType::I32 => types::I32,
            ScalarType::F32 => types::F32,
            ScalarType::I64 | ScalarType::Ptr => types::I64,
            ScalarType::I128 => types::I128,
            ScalarType::F64 => types::F64,
        }
    }

    /// Size in bytes of a value of this type. `Ptr` is pointer-sized (8).
    pub fn size_bytes(self) -> usize {
        match self {
            ScalarType::Bool | ScalarType::I8 => 1,
            ScalarType::I16 => 2,
            ScalarType::I32 | ScalarType::F32 => 4,
            ScalarType::I64 | ScalarType::F64 | ScalarType::Ptr => 8,
            ScalarType::I128 => 16,
        }
    }
}

/// The most scalar leaves a value is held in, in registers, before it is held in memory.
pub const MAX_LEAVES: usize = 4;

/// The scalar leaves of a runtime value and their byte offsets, in memory order: one for
/// a scalar, `(ptr, len)` for a slice, the flattened fields of a small struct.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Leaves {
    leaves: [(ScalarType, u32); MAX_LEAVES],
    len: u8,
}

impl Leaves {
    pub const fn empty() -> Self {
        Self {
            leaves: [(ScalarType::I8, 0); MAX_LEAVES],
            len: 0,
        }
    }

    pub const fn one(ty: ScalarType, offset: u32) -> Self {
        let mut leaves = Self::empty();
        leaves.leaves[0] = (ty, offset);
        leaves.len = 1;
        leaves
    }

    /// A slice's `(data ptr, len)`.
    pub const fn fat() -> Self {
        let mut leaves = Self::one(ScalarType::Ptr, 0);
        leaves.leaves[1] = (ScalarType::I64, 8);
        leaves.len = 2;
        leaves
    }

    /// Appends the leaves of a `T` stored at `offset`; false when `T` is held in memory or
    /// the leaves would exceed [`MAX_LEAVES`].
    pub fn append_field<T: StagedType>(&mut self, offset: usize) -> bool {
        let Some(field) = T::leaves() else {
            return false;
        };
        if self.len() + field.len() > MAX_LEAVES {
            return false;
        }
        for (ty, at) in field.iter() {
            self.leaves[self.len as usize] = (ty, at + offset as u32);
            self.len += 1;
        }
        true
    }

    pub fn len(&self) -> usize {
        self.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = (ScalarType, u32)> + '_ {
        self.leaves[..self.len()].iter().copied()
    }
}

/// How a staged value of a type is held during codegen.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    /// A zero-sized value.
    Unit,
    /// One scalar leaf.
    Scalar(ScalarType),
    /// Several scalar leaves, or the leaves of a struct: registers, not memory.
    Leaves(Leaves),
    /// A pointer to the value's storage.
    Memory { size: usize, align: usize },
}

impl Shape {
    pub fn of<T: StagedType>() -> Self {
        match T::leaves() {
            None => Shape::Memory {
                size: T::size_of(),
                align: T::align_of(),
            },
            Some(leaves) if T::is_copy_struct() || leaves.len() > 1 => Shape::Leaves(leaves),
            Some(_) if T::size_of() == 0 => Shape::Unit,
            Some(_) => Shape::Scalar(T::scalar_type()),
        }
    }
}

/// Backend-neutral integer comparison predicate (see [`ScalarType`]).
///
/// The staged type system names this instead of Cranelift's `IntCC`; each backend
/// lowers it (Cranelift via [`IntCmp::to_cranelift`]). Signed/unsigned is part of
/// the predicate, selected by the operand's `IntNum` signedness at the call site.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum IntCmp {
    Eq,
    Ne,
    /// signed `<`
    Slt,
    /// signed `>`
    Sgt,
    /// unsigned `<`
    Ult,
    /// unsigned `>`
    Ugt,
    /// signed `<=`
    Sle,
    /// signed `>=`
    Sge,
    /// unsigned `<=`
    Ule,
    /// unsigned `>=`
    Uge,
}

impl IntCmp {
    /// Lower to the Cranelift condition code.
    pub fn to_cranelift(self) -> IntCC {
        match self {
            IntCmp::Eq => IntCC::Equal,
            IntCmp::Ne => IntCC::NotEqual,
            IntCmp::Slt => IntCC::SignedLessThan,
            IntCmp::Sgt => IntCC::SignedGreaterThan,
            IntCmp::Ult => IntCC::UnsignedLessThan,
            IntCmp::Ugt => IntCC::UnsignedGreaterThan,
            IntCmp::Sle => IntCC::SignedLessThanOrEqual,
            IntCmp::Sge => IntCC::SignedGreaterThanOrEqual,
            IntCmp::Ule => IntCC::UnsignedLessThanOrEqual,
            IntCmp::Uge => IntCC::UnsignedGreaterThanOrEqual,
        }
    }
}

/// Backend-neutral floating-point comparison predicate (ordered; see [`IntCmp`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum FloatCmp {
    Eq,
    /// ordered `<`
    Lt,
    /// ordered `>`
    Gt,
    /// ordered `<=`
    Le,
    /// ordered `>=`
    Ge,
    /// **unordered** `!=` — true when either operand is NaN, matching Rust's
    /// `!=` on floats. The one deliberately unordered predicate here: every
    /// other float comparison is false when an operand is NaN, and `!=` has to
    /// be its exact negation.
    Ne,
}

impl FloatCmp {
    /// Lower to the Cranelift condition code.
    pub fn to_cranelift(self) -> FloatCC {
        match self {
            FloatCmp::Eq => FloatCC::Equal,
            FloatCmp::Lt => FloatCC::LessThan,
            FloatCmp::Gt => FloatCC::GreaterThan,
            FloatCmp::Le => FloatCC::LessThanOrEqual,
            FloatCmp::Ge => FloatCC::GreaterThanOrEqual,
            FloatCmp::Ne => FloatCC::NotEqual,
        }
    }
}

// =============================================================================
// Core Traits
// =============================================================================

/// Base trait for all types that can participate in staged computations.
///
/// This trait associates a Rust type with:
/// - Its runtime value representation
/// - Its Cranelift IR type
/// - Size and alignment information for struct layout
///
/// Prefer `#[derive(StagedType)]` for `#[repr(C)]` structs. Manual
/// implementations are part of the compiler's trusted boundary.
///
/// # Safety
///
/// `RuntimeValue`, `scalar_type`, `size_of`, and `align_of` must describe one
/// consistent runtime representation, and every value produced for this type
/// must be a valid `RuntimeValue`. Incorrect implementations can make generated
/// code perform invalid loads, stores, calls, or Rust value construction.
///
/// The derive macro rejects field markers with incompatible runtime types:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// #[repr(C)]
/// #[derive(Clone, Copy, StagedType)]
/// struct InvalidField {
///     #[staged(bool)]
///     byte: u8,
/// }
/// ```
///
/// # Borrowed structs
///
/// A struct with one lifetime can borrow host slices as `&'a [E]` fields staged
/// as `SRef<Slice<E>>`. It works like `&[T]` and its marker `Slice<T>`: the
/// struct itself is never a staged type. The derive generates a lifetime-free
/// marker `NameStaged` for kernels, and each call takes `Name<'call>`, so short-lived
/// data can be passed and a result cannot outlive the call:
///
/// ```
/// use rust_lms::prelude::*;
/// use rust_lms::refer::SRef;
/// use rust_lms::slice::Slice;
///
/// #[repr(C)]
/// #[derive(Clone, Copy, StagedType)]
/// struct Graph<'a> {
///     #[staged(SRef<Slice<u64>>)]
///     offsets: &'a [u64],
/// }
///
/// fn main() {
///     let mut compiler = Compiler::new();
///     let len = compiler.fun1("len", |_ctx, g: Var<GraphStaged>| {
///         g.get(GraphType::offsets()).len()
///     });
///     let compiled = compiler.compile(len).unwrap();
///     for n in 1..4 {
///         let offsets: Vec<u64> = (0..n).collect();
///         assert_eq!(compiled.call(Graph { offsets: &offsets }), n);
///     }
/// }
/// ```
///
/// A result is bounded by the call, so it cannot escape the data it came from:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
/// use rust_lms::refer::SRef;
/// use rust_lms::slice::Slice;
///
/// #[repr(C)]
/// #[derive(Clone, Copy, StagedType)]
/// struct Graph<'a> {
///     #[staged(SRef<Slice<u64>>)]
///     offsets: &'a [u64],
/// }
///
/// fn main() {
///     let mut compiler = Compiler::new();
///     let id = compiler.fun1("id", |_ctx, g: Var<GraphStaged>| g);
///     let compiled = compiler.compile(id).unwrap();
///     let escaped = {
///         let offsets = vec![0u64, 1];
///         compiled.call(Graph { offsets: &offsets })
///     };
///     println!("{:?}", escaped.offsets);
/// }
/// ```
///
/// The marker is not a runtime value, so host code called from a kernel cannot
/// receive the struct by value and keep it:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
/// use rust_lms::refer::SRef;
/// use rust_lms::slice::Slice;
///
/// #[repr(C)]
/// #[derive(Clone, Copy, StagedType)]
/// struct Graph<'a> {
///     #[staged(SRef<Slice<u64>>)]
///     offsets: &'a [u64],
/// }
///
/// #[extern_fn]
/// pub fn keep(_graph: GraphStaged) {}
///
/// fn main() {}
/// ```
///
/// A borrowed struct has exactly one lifetime:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
/// use rust_lms::refer::SRef;
/// use rust_lms::slice::Slice;
///
/// #[repr(C)]
/// #[derive(Clone, Copy, StagedType)]
/// struct TwoLifetimes<'a, 'b> {
///     #[staged(SRef<Slice<u64>>)]
///     left: &'a [u64],
///     #[staged(SRef<Slice<u64>>)]
///     right: &'b [u64],
/// }
///
/// fn main() {}
/// ```
///
/// The element type must match exactly; equal layout is not enough:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
/// use rust_lms::refer::SRef;
/// use rust_lms::slice::Slice;
///
/// #[repr(C)]
/// #[derive(Clone, Copy, StagedType)]
/// struct WrongElement<'a> {
///     #[staged(SRef<Slice<u64>>)]
///     bytes: &'a [u8],
/// }
///
/// fn main() {}
/// ```
///
/// A struct without a lifetime cannot hold `&'static [E]`: a kernel given
/// `&mut` to it could store a slice that lives only for the call:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
/// use rust_lms::refer::SRef;
/// use rust_lms::slice::Slice;
///
/// #[repr(C)]
/// #[derive(Clone, Copy, StagedType)]
/// struct StaticSlice {
///     #[staged(SRef<Slice<u64>>)]
///     values: &'static [u64],
/// }
///
/// fn main() {}
/// ```
pub unsafe trait StagedType {
    /// The actual runtime type (e.g., i64 for i64)
    type RuntimeValue;

    /// Compile-time representation checks emitted by `#[derive(StagedType)]`.
    /// Manual unsafe implementations are responsible for validating their own
    /// layout and may use the default.
    #[doc(hidden)]
    const LAYOUT_VALID: () = ();

    /// The backend-neutral scalar representation of this type — the source of
    /// truth the staged type system carries (see docs/llvm.md §8). For primitives
    /// this is the matching `ScalarType` (`I64`, `F64`, …); booleans are `Bool` and
    /// pointers/slice/struct handles are `Ptr` — distinctions Cranelift folds onto
    /// `I8`/`I64` but an MLIR backend needs. Each backend lowers it to its own IR
    /// type (Cranelift via [`ScalarType::to_cranelift`]).
    fn scalar_type() -> ScalarType;

    /// Size of this type in bytes (for struct layout calculations)
    fn size_of() -> usize {
        // Default: the scalar representation's natural size.
        Self::scalar_type().size_bytes()
    }

    /// Alignment of this type in bytes (for struct layout calculations)
    fn align_of() -> usize {
        // Default: alignment equals size for primitives
        Self::size_of()
    }

    /// Returns true for a struct: its staged values are its fields' leaves, or a pointer
    /// to its storage when [`Self::leaves`] is `None`.
    fn is_copy_struct() -> bool {
        false
    }

    /// The scalar leaves a staged value of this type is held in, with their byte offsets
    /// in the runtime value; `None` for a value held by a pointer to its storage. See
    /// [`Shape::of`].
    fn leaves() -> Option<Leaves> {
        if Self::is_copy_struct() {
            None
        } else if Self::size_of() == 0 {
            Some(Leaves::empty())
        } else {
            Some(Leaves::one(Self::scalar_type(), 0))
        }
    }
}

pub(crate) mod constant_sealed {
    /// Only rust-lms's own types are constants: each `codegen_constant` must produce the
    /// exact IR type and bit-level representation its [`StagedType`](super::StagedType)
    /// declares, and that is the crate's claim to make.
    pub trait Sealed {}
}

/// Types that can be compile-time constants.
///
/// Not all StagedType values can be constants (e.g., function types cannot),
/// so this is a separate trait. Sealed: [`Self::codegen_constant`] must produce the exact
/// IR type and bit-level representation declared by [`StagedType`], so only the crate's
/// own types implement it.
pub trait ConstantType: StagedType + constant_sealed::Sealed {
    /// Generate code for a constant value
    fn codegen_constant(value: &Self::RuntimeValue, ctx: &mut CompilationContext<'_>) -> RawValue;
}

/// Marker trait for types that are Copy at the semantic level.
///
/// This trait indicates that a type can be copied by value (in Rust semantics),
/// even though the Cranelift representation may use pointers for structs.
///
/// Primitive types (i64, f64, bool) are always CopyType.
/// Structs are CopyType only if all their fields are CopyType.
/// # Safety
///
/// Values using this staged representation must be valid to duplicate by
/// copying [`StagedType::size_of`] bytes, and the associated `RuntimeValue`
/// must have ordinary Rust copy semantics.
pub unsafe trait CopyType: StagedType<RuntimeValue: Copy> + Copy {}

/// Staged types whose all-zero bit pattern is a valid value: integers, floats, `bool`,
/// `()`, raw pointers (null), and structs of those (`#[derive(StagedType)]` implements
/// it when every field is `ZeroValid`). References and slices are not: a zeroed one is
/// a null `&T`.
///
/// What [`zeroed`](crate::label::zeroed), zero-filled stack records and fresh hash-table
/// entries require of their fields.
///
/// ```compile_fail
/// use rust_lms::prelude::*;
/// use rust_lms::label::zeroed;
///
/// // A null `&i64` handed to the host.
/// fn null_ref() -> impl Staged<Out = SRef<i64>> {
///     zeroed::<SRef<i64>>()
/// }
/// ```
///
/// A derived struct is `ZeroValid` only when all its fields are:
///
/// ```
/// use rust_lms::prelude::*;
/// use rust_lms::label::zeroed;
///
/// #[repr(C)]
/// #[derive(Clone, Copy, StagedType)]
/// struct Point { x: i64, y: f64 }
///
/// fn main() {
///     let _ = zeroed::<Point>();
/// }
/// ```
///
/// ```compile_fail
/// use rust_lms::prelude::*;
/// use rust_lms::label::zeroed;
///
/// #[repr(C)]
/// #[derive(Clone, Copy, StagedType)]
/// struct Holder {
///     #[staged(SRef<i64>)]
///     r: *const i64,
/// }
///
/// fn main() {
///     let _ = zeroed::<Holder>();
/// }
/// ```
///
/// # Safety
///
/// `size_of::<Self::RuntimeValue>()` zero bytes must be a valid `Self::RuntimeValue`, and a
/// valid value of the staged type for every staged operation on it. And a value of it
/// holds no borrow (no reference, optional reference or byte view, which could be read
/// through): [`Lent::get`](crate::lend::Lent::get) lets one leave a lend.
pub unsafe trait ZeroValid: StagedType {}

macro_rules! impl_zero_valid {
    ($($ty:ty),+ $(,)?) => {$(
        // SAFETY: zero is a valid integer, float (+0.0), `false` and `()`.
        unsafe impl ZeroValid for $ty {}
    )+};
}

impl_zero_valid!(
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,
    i128,
    u128,
    f32,
    f64,
    bool,
    ()
);

mod direct_value_sealed {
    pub trait Sealed {}
}

/// Staged scalar values represented directly by one Cranelift SSA value.
///
/// This sealed bound excludes aggregate `CopyType` values whose staged value is
/// an address. Generic memory operations use it when they must load or store
/// the value directly rather than invoke aggregate copy lowering.
pub trait DirectValue: ConstantType + CopyType + direct_value_sealed::Sealed {}

/// Maps a staged function parameter to the Rust value accepted by one safe
/// invocation of generated code.
///
/// Unlike [`StagedType::RuntimeValue`], this mapping is generic over the
/// invocation lifetime. Reference markers can therefore expose `&'call T` or
/// `&'call mut T` without baking the marker's staging-only lifetime into a
/// compiled entry point.
///
/// # Safety
///
/// `Arg<'call>` must have the same calling-convention representation as
/// [`StagedType::RuntimeValue`] and the same layout in memory (a slice of
/// them is read as a slice of runtime values). Every safe `Arg<'call>` value must satisfy the
/// validity and aliasing requirements that generated code assumes for this
/// staged type for the duration of the call.
pub unsafe trait RuntimeParam: StagedType {
    type Arg<'call>;
}

/// Maps a staged function result to the Rust value returned by one safe
/// invocation of generated code.
///
/// # Safety
///
/// `Output<'call>` must have the same calling-convention representation as
/// [`StagedType::RuntimeValue`] and the same layout in memory (a slice of
/// them is read as a slice of runtime values). Generated code must only produce values valid
/// for `Output<'call>`; any borrow in the output must remain valid for the
/// invocation lifetime selected by the safe entry point.
pub unsafe trait RuntimeResult: StagedType {
    type Output<'call>;
}

macro_rules! impl_by_value_runtime_type {
    ($($ty:ty),+ $(,)?) => {
        $(
            // SAFETY: the argument is the runtime value itself, so it has its
            // representation and layout; a primitive borrows nothing.
            unsafe impl RuntimeParam for $ty {
                type Arg<'call> = $ty;
            }

            // SAFETY: as for `RuntimeParam`: the result is the runtime value itself.
            unsafe impl RuntimeResult for $ty {
                type Output<'call> = $ty;
            }
        )+
    };
}

// =============================================================================
// Concrete Type Markers
// =============================================================================
//
// The staged type markers ARE the Rust primitives themselves (`u64`, `i32`,
// `f64`, `bool`, `()`, …) — there are no `XType` aliases. `StagedType` is
// implemented directly on each primitive below.

// =============================================================================
// StagedType implementations
// =============================================================================

macro_rules! impl_int_staged_type {
    ($ty:ty, $scalar_ty:expr) => {
        // SAFETY: the runtime value is the primitive itself; its scalar type, size
        // and alignment are the primitive's own.
        unsafe impl StagedType for $ty {
            type RuntimeValue = $ty;

            fn scalar_type() -> ScalarType {
                $scalar_ty
            }

            fn size_of() -> usize {
                std::mem::size_of::<$ty>()
            }

            fn align_of() -> usize {
                std::mem::align_of::<$ty>()
            }
        }

        impl constant_sealed::Sealed for $ty {}

        impl ConstantType for $ty {
            fn codegen_constant(value: &$ty, ctx: &mut CompilationContext<'_>) -> RawValue {
                RawValue::scalar(ctx.iconst(Self::scalar_type(), *value as i64))
            }
        }

        // SAFETY: a primitive is `Copy`: duplicating its bytes is a copy.
        unsafe impl CopyType for $ty {}
    };
}

impl_int_staged_type!(i8, ScalarType::I8);
impl_int_staged_type!(u8, ScalarType::I8);
impl_int_staged_type!(i16, ScalarType::I16);
impl_int_staged_type!(u16, ScalarType::I16);

// SAFETY: the runtime value is the primitive itself; its scalar type, size
// and alignment are the primitive's own.
unsafe impl StagedType for i64 {
    type RuntimeValue = i64;

    fn scalar_type() -> ScalarType {
        ScalarType::I64
    }

    fn size_of() -> usize {
        8
    }

    fn align_of() -> usize {
        8
    }
}

impl constant_sealed::Sealed for i64 {}

impl ConstantType for i64 {
    fn codegen_constant(value: &i64, ctx: &mut CompilationContext<'_>) -> RawValue {
        RawValue::scalar(ctx.iconst(Self::scalar_type(), *value))
    }
}

// SAFETY: a primitive is `Copy`: duplicating its bytes is a copy.
unsafe impl CopyType for i64 {}

// SAFETY: the runtime value is the primitive itself; its scalar type, size
// and alignment are the primitive's own.
unsafe impl StagedType for u64 {
    type RuntimeValue = u64;

    fn scalar_type() -> ScalarType {
        ScalarType::I64
    }

    fn size_of() -> usize {
        8
    }

    fn align_of() -> usize {
        8
    }
}

impl constant_sealed::Sealed for u64 {}

impl ConstantType for u64 {
    fn codegen_constant(value: &u64, ctx: &mut CompilationContext<'_>) -> RawValue {
        RawValue::scalar(ctx.iconst(Self::scalar_type(), *value as i64))
    }
}

// SAFETY: a primitive is `Copy`: duplicating its bytes is a copy.
unsafe impl CopyType for u64 {}

// SAFETY: the runtime value is the primitive itself; its scalar type, size
// and alignment are the primitive's own.
unsafe impl StagedType for i128 {
    type RuntimeValue = i128;

    fn scalar_type() -> ScalarType {
        ScalarType::I128
    }

    fn size_of() -> usize {
        std::mem::size_of::<i128>()
    }

    fn align_of() -> usize {
        std::mem::align_of::<i128>()
    }
}

/// A 128-bit constant, as its two 64-bit halves.
macro_rules! impl_constant_128 {
    ($($ty:ty),+) => {$(
        impl constant_sealed::Sealed for $ty {}
        impl ConstantType for $ty {
            fn codegen_constant(value: &$ty, ctx: &mut CompilationContext<'_>) -> RawValue {
                let lo = ctx.iconst(ScalarType::I64, *value as i64);
                let hi = ctx.iconst(ScalarType::I64, (*value >> 64) as i64);
                RawValue::scalar(ctx.iconcat(lo, hi))
            }
        }
    )+};
}

impl_constant_128!(i128, u128);

// SAFETY: a primitive is `Copy`: duplicating its bytes is a copy.
unsafe impl CopyType for i128 {}

// SAFETY: the runtime value is the primitive itself; its scalar type, size
// and alignment are the primitive's own.
unsafe impl StagedType for u128 {
    type RuntimeValue = u128;

    fn scalar_type() -> ScalarType {
        ScalarType::I128
    }

    fn size_of() -> usize {
        std::mem::size_of::<u128>()
    }

    fn align_of() -> usize {
        std::mem::align_of::<u128>()
    }
}

// SAFETY: a primitive is `Copy`: duplicating its bytes is a copy.
unsafe impl CopyType for u128 {}

// SAFETY: the runtime value is the primitive itself; its scalar type, size
// and alignment are the primitive's own.
unsafe impl StagedType for i32 {
    type RuntimeValue = i32;

    fn scalar_type() -> ScalarType {
        ScalarType::I32
    }

    fn size_of() -> usize {
        4
    }

    fn align_of() -> usize {
        4
    }
}

impl constant_sealed::Sealed for i32 {}

impl ConstantType for i32 {
    fn codegen_constant(value: &i32, ctx: &mut CompilationContext<'_>) -> RawValue {
        RawValue::scalar(ctx.iconst(Self::scalar_type(), *value as i64))
    }
}

// SAFETY: a primitive is `Copy`: duplicating its bytes is a copy.
unsafe impl CopyType for i32 {}

// SAFETY: the runtime value is the primitive itself; its scalar type, size
// and alignment are the primitive's own.
unsafe impl StagedType for u32 {
    type RuntimeValue = u32;

    fn scalar_type() -> ScalarType {
        ScalarType::I32
    }

    fn size_of() -> usize {
        4
    }

    fn align_of() -> usize {
        4
    }
}

impl constant_sealed::Sealed for u32 {}

impl ConstantType for u32 {
    fn codegen_constant(value: &u32, ctx: &mut CompilationContext<'_>) -> RawValue {
        RawValue::scalar(ctx.iconst(Self::scalar_type(), *value as i64))
    }
}

// SAFETY: a primitive is `Copy`: duplicating its bytes is a copy.
unsafe impl CopyType for u32 {}

// SAFETY: the runtime value is the primitive itself; its scalar type, size
// and alignment are the primitive's own.
unsafe impl StagedType for f32 {
    type RuntimeValue = f32;

    fn scalar_type() -> ScalarType {
        ScalarType::F32
    }

    fn size_of() -> usize {
        4
    }

    fn align_of() -> usize {
        4
    }
}

impl constant_sealed::Sealed for f32 {}

impl ConstantType for f32 {
    fn codegen_constant(value: &f32, ctx: &mut CompilationContext<'_>) -> RawValue {
        RawValue::scalar(ctx.f32const(*value))
    }
}

// SAFETY: a primitive is `Copy`: duplicating its bytes is a copy.
unsafe impl CopyType for f32 {}

// SAFETY: the runtime value is the primitive itself; its scalar type, size
// and alignment are the primitive's own.
unsafe impl StagedType for bool {
    type RuntimeValue = bool;

    fn scalar_type() -> ScalarType {
        ScalarType::Bool
    }

    fn size_of() -> usize {
        1
    }

    fn align_of() -> usize {
        1
    }
}

impl constant_sealed::Sealed for bool {}

impl ConstantType for bool {
    fn codegen_constant(value: &bool, ctx: &mut CompilationContext<'_>) -> RawValue {
        RawValue::scalar(ctx.iconst(Self::scalar_type(), if *value { 1 } else { 0 }))
    }
}

// SAFETY: a primitive is `Copy`: duplicating its bytes is a copy.
unsafe impl CopyType for bool {}

// SAFETY: the runtime value is the primitive itself; its scalar type, size
// and alignment are the primitive's own.
unsafe impl StagedType for f64 {
    type RuntimeValue = f64;

    fn scalar_type() -> ScalarType {
        ScalarType::F64
    }

    fn size_of() -> usize {
        8
    }

    fn align_of() -> usize {
        8
    }
}

impl constant_sealed::Sealed for f64 {}

impl ConstantType for f64 {
    fn codegen_constant(value: &f64, ctx: &mut CompilationContext<'_>) -> RawValue {
        RawValue::scalar(ctx.f64const(*value))
    }
}

// SAFETY: a primitive is `Copy`: duplicating its bytes is a copy.
unsafe impl CopyType for f64 {}

// SAFETY: `()` has size 0 and alignment 1, like the Rust type; its scalar (an
// `I8`) is a placeholder that is never read or stored.
unsafe impl StagedType for () {
    type RuntimeValue = ();

    fn scalar_type() -> ScalarType {
        ScalarType::I8 // Minimal representation, value is ignored
    }

    fn size_of() -> usize {
        0
    }

    fn align_of() -> usize {
        1
    }
}

impl constant_sealed::Sealed for () {}

impl ConstantType for () {
    fn codegen_constant(_value: &(), ctx: &mut CompilationContext<'_>) -> RawValue {
        RawValue::scalar(ctx.iconst(Self::scalar_type(), 0))
    }
}

// SAFETY: a primitive is `Copy`: duplicating its bytes is a copy.
unsafe impl CopyType for () {}

impl_by_value_runtime_type!(
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,
    i128,
    u128,
    f32,
    f64,
    bool,
    ()
);

macro_rules! impl_direct_value {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl direct_value_sealed::Sealed for $ty {}
            impl DirectValue for $ty {}
        )+
    };
}

impl_direct_value!(
    i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, f32, f64, bool
);
