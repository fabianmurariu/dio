//! Core staged computation traits and abstractions.
//!
//! This module defines the foundation for type-safe staged computations:
//! - `Staged`: Trait for anything that can generate runtime code
//! - `VarRef<T>`: Typed variable references (just indices, Copy-able)
//! - `Const<T>`: Typed constants (Copy-able)

use std::{collections::HashMap, marker::PhantomData};

// Entity types named only by the opaque handles' Cranelift conversions below. Cranelift's
// `Value` is aliased so the neutral AST-level `Value` (defined below) owns the bare name.
use cranelift_codegen::ir::{Block, FuncRef, SigRef, StackSlot, Value as CraneliftValue};
use cranelift_frontend::Variable;

use crate::num::MathFn;
use crate::types::{
    ConstantType, CopyType, FloatCmp, IntCmp, MAX_LEAVES, ScalarType, Shape, StagedType,
};

/// An opaque, typed handle to a scalar value produced during codegen.
///
/// The active backend interprets `index`: Cranelift stores its `Value` entity index and
/// MLIR stores an index into its own value arena. `ty` remains backend-neutral and is the
/// source of truth for validating the neutral operation stream. In particular, it preserves
/// `Bool` versus `I8` and `Ptr` versus `I64`, distinctions Cranelift's native types erase.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ValueId {
    index: u32,
    ty: ScalarType,
}

/// An untyped neutral value: the crate's plumbing under [`Value<T>`].
///
/// A value's *shape* ([`Shape`]), tracked by the neutral layer itself:
///
/// - [`Scalar`](RawValue::Scalar) — one backend SSA leaf ([`ValueId`]): a scalar, a unit,
///   or the pointer to a value held in memory.
/// - [`Leaves`](RawValue::Leaves) — several SSA leaves held directly: a slice's `(data
///   ptr, len)`, a small struct's fields. On Cranelift these are registers; on LLVM SSA
///   values. Written to memory only where canonical storage is required (an ABI boundary,
///   a store through a pointer, a field address).
///
/// Backends still speak only in leaves — a value is composed/destructured entirely in the
/// neutral layer.
///
/// Public only because the sealed numeric and constant traits pass it through their
/// codegen hooks. Nothing outside the crate can turn one into a [`Value<T>`], so it
/// cannot reach a [`Staged::codegen`] result.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub enum RawValue {
    Scalar(ValueId),
    Leaves(Inline<ValueId>),
}

/// Up to [`MAX_LEAVES`] backend handles, inline so values stay `Copy`.
#[derive(Clone, Copy, Debug)]
pub struct Inline<T: Copy> {
    items: [T; MAX_LEAVES],
    len: u8,
}

impl<T: Copy> Inline<T> {
    fn new(items: &[T], filler: T) -> Self {
        assert!(items.len() <= MAX_LEAVES, "at most {MAX_LEAVES} leaves");
        let mut inline = Self {
            items: [filler; MAX_LEAVES],
            len: items.len() as u8,
        };
        inline.items[..items.len()].copy_from_slice(items);
        inline
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        &self.items[..self.len as usize]
    }
}

impl RawValue {
    /// Wrap a single backend leaf as a scalar value.
    pub(crate) fn scalar(leaf: ValueId) -> Self {
        RawValue::Scalar(leaf)
    }

    /// A value held in several leaves.
    pub(crate) fn leaves(leaves: &[ValueId]) -> Self {
        RawValue::Leaves(Inline::new(leaves, ValueId::PLACEHOLDER))
    }

    /// A slice's value: data pointer + length, each a backend leaf.
    pub(crate) fn fat(ptr: ValueId, len: ValueId) -> Self {
        expect_type(ptr, ScalarType::Ptr, "fat value data pointer");
        expect_type(len, ScalarType::I64, "fat value length");
        Self::leaves(&[ptr, len])
    }

    /// The backend leaf of a scalar value. Panics on a value held in several leaves, to
    /// report a neutral-IR shape violation at the first scalar-only boundary.
    pub(crate) fn leaf(self) -> ValueId {
        match self {
            RawValue::Scalar(v) => v,
            RawValue::Leaves(_) => panic!("expected a scalar value, found a value held in leaves"),
        }
    }

    /// The `(data ptr, len)` leaves of a slice value.
    pub(crate) fn parts(self) -> (ValueId, ValueId) {
        match self.all_leaves() {
            [ptr, len] => (
                expect_type(*ptr, ScalarType::Ptr, "fat value data pointer"),
                expect_type(*len, ScalarType::I64, "fat value length"),
            ),
            leaves => panic!(
                "expected a (ptr, len) slice value, found {} leaves",
                leaves.len()
            ),
        }
    }

    /// Every backend leaf of the value: one for a scalar.
    pub(crate) fn all_leaves(&self) -> &[ValueId] {
        match self {
            RawValue::Scalar(leaf) => std::slice::from_ref(leaf),
            RawValue::Leaves(leaves) => leaves.as_slice(),
        }
    }
}

impl From<ValueId> for RawValue {
    fn from(leaf: ValueId) -> Self {
        RawValue::Scalar(leaf)
    }
}

/// A staged value of type `T`: what [`Staged::codegen`] returns.
///
/// Only rust-lms builds one from backend leaves, so a `Value<T>` is always a well-formed
/// `T`. Neither `Copy` nor `Clone`: one codegen gives one value, used once, so a unique
/// capability such as an `SRefMut` cannot be duplicated through it.
#[must_use]
pub struct Value<T> {
    raw: RawValue,
    _t: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for Value<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.raw.fmt(f)
    }
}

impl<T> Value<T> {
    /// Type an untyped value. Crate-internal: the caller knows `raw` is a `T`.
    pub(crate) fn from_raw(raw: RawValue) -> Self {
        Value {
            raw,
            _t: PhantomData,
        }
    }

    /// The untyped value, for the crate's plumbing (variables, calls, the ABI).
    pub(crate) fn into_raw(self) -> RawValue {
        self.raw
    }

    /// A `T` held in one backend leaf.
    pub(crate) fn scalar(leaf: ValueId) -> Self {
        Self::from_raw(RawValue::scalar(leaf))
    }

    /// A `T` held in several leaves.
    pub(crate) fn leaves(leaves: &[ValueId]) -> Self {
        Self::from_raw(RawValue::leaves(leaves))
    }

    /// A slice `T`: data pointer + length.
    pub(crate) fn fat(ptr: ValueId, len: ValueId) -> Self {
        Self::from_raw(RawValue::fat(ptr, len))
    }

    /// The backend leaf of a scalar value (see [`RawValue::leaf`]). Reading a leaf id
    /// does not duplicate the value, so this borrows it.
    pub(crate) fn leaf(&self) -> ValueId {
        self.raw.leaf()
    }

    /// The `(data ptr, len)` leaves of a slice value (see [`RawValue::parts`]).
    pub(crate) fn parts(&self) -> (ValueId, ValueId) {
        self.raw.parts()
    }

    /// The same value at another staged type with an identical representation.
    /// Crate-internal: the caller argues the two types share a representation.
    pub(crate) fn retype<U>(self) -> Value<U> {
        Value::from_raw(self.raw)
    }
}

/// Opaque handle to a basic block during codegen (see [`ValueId`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BlockHandle(u32);

/// Opaque, typed handle to a mutable variable during codegen (see [`ValueId`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct VarHandle {
    index: u32,
    ty: ScalarType,
}

/// Opaque handle to a stack allocation during codegen (see [`ValueId`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct StackSlotId(u32);

/// Opaque handle to a function reference usable by `call`/`func_addr` in the function
/// currently being built (see [`ValueId`]). Cranelift interprets it as a `FuncRef` index;
/// an MLIR backend as an index into its own symbol table.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FuncRefId {
    index: u32,
    ret: Option<ScalarType>,
}

/// Opaque handle to a signature imported for `call_indirect` (see [`ValueId`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SigRefId {
    index: u32,
    ret: Option<ScalarType>,
}

/// A backend-neutral function signature: parameter types and an optional single result.
/// Backends lower it to their own signature (Cranelift `Signature`, MLIR function type).
#[derive(Clone, Debug)]
pub struct SigSpec {
    pub params: Vec<ScalarType>,
    pub ret: Option<ScalarType>,
}

// Backend/driver-only conversions between the opaque handles and Cranelift entities.
// These stay here (not in the `cranelift` module) because they touch the handles' private
// `.0` field; that privacy is exactly what stops an AST module from fabricating a handle.
impl ValueId {
    const PLACEHOLDER: Self = Self {
        index: u32::MAX,
        ty: ScalarType::I8,
    };

    pub fn scalar_type(self) -> ScalarType {
        self.ty
    }

    pub(crate) fn with_type(self, ty: ScalarType) -> Self {
        Self {
            index: self.index,
            ty,
        }
    }

    pub(crate) fn from_cranelift(v: CraneliftValue, ty: ScalarType) -> Self {
        Self {
            index: v.as_u32(),
            ty,
        }
    }
    pub(crate) fn cranelift(self) -> CraneliftValue {
        CraneliftValue::from_u32(self.index)
    }
}
impl BlockHandle {
    pub(crate) fn from_cranelift(b: Block) -> Self {
        Self(b.as_u32())
    }
    pub(crate) fn cranelift(self) -> Block {
        Block::from_u32(self.0)
    }
}
impl VarHandle {
    const PLACEHOLDER: Self = Self {
        index: u32::MAX,
        ty: ScalarType::I8,
    };

    pub(crate) fn from_cranelift(v: Variable, ty: ScalarType) -> Self {
        Self {
            index: v.as_u32(),
            ty,
        }
    }
    pub(crate) fn cranelift(self) -> Variable {
        Variable::from_u32(self.index)
    }
    pub(crate) fn scalar_type(self) -> ScalarType {
        self.ty
    }
}
impl StackSlotId {
    pub(crate) fn from_cranelift(s: StackSlot) -> Self {
        Self(s.as_u32())
    }
    pub(crate) fn cranelift(self) -> StackSlot {
        StackSlot::from_u32(self.0)
    }
}
impl FuncRefId {
    pub(crate) fn from_cranelift(f: FuncRef, ret: Option<ScalarType>) -> Self {
        Self {
            index: f.as_u32(),
            ret,
        }
    }
    pub(crate) fn cranelift(self) -> FuncRef {
        FuncRef::from_u32(self.index)
    }
    pub(crate) fn return_type(self) -> Option<ScalarType> {
        self.ret
    }
}
impl SigRefId {
    pub(crate) fn from_cranelift(s: SigRef, ret: Option<ScalarType>) -> Self {
        Self {
            index: s.as_u32(),
            ret,
        }
    }
    pub(crate) fn cranelift(self) -> SigRef {
        SigRef::from_u32(self.index)
    }
    pub(crate) fn return_type(self) -> Option<ScalarType> {
        self.ret
    }
}

// The LLVM/MLIR backend interprets each handle's index through its own arenas
// (docs/llvm.md §9). `ValueId` and `VarHandle` keep their neutral types alongside
// that backend-specific index; call handles also retain their optional result type.
#[cfg(feature = "llvm")]
impl ValueId {
    pub(crate) fn from_u32(index: u32, ty: ScalarType) -> Self {
        Self { index, ty }
    }
    pub(crate) fn as_u32(self) -> u32 {
        self.index
    }
}
#[cfg(feature = "llvm")]
impl BlockHandle {
    pub(crate) fn from_u32(index: u32) -> Self {
        Self(index)
    }
    pub(crate) fn as_u32(self) -> u32 {
        self.0
    }
}
#[cfg(feature = "llvm")]
impl VarHandle {
    pub(crate) fn from_u32(index: u32, ty: ScalarType) -> Self {
        Self { index, ty }
    }
    pub(crate) fn as_u32(self) -> u32 {
        self.index
    }
}
#[cfg(feature = "llvm")]
impl StackSlotId {
    pub(crate) fn from_u32(index: u32) -> Self {
        Self(index)
    }
    pub(crate) fn as_u32(self) -> u32 {
        self.0
    }
}
#[cfg(feature = "llvm")]
impl FuncRefId {
    pub(crate) fn from_u32(index: u32, ret: Option<ScalarType>) -> Self {
        Self { index, ret }
    }
    pub(crate) fn as_u32(self) -> u32 {
        self.index
    }
}
#[cfg(feature = "llvm")]
impl SigRefId {
    pub(crate) fn from_u32(index: u32, ret: Option<ScalarType>) -> Self {
        Self { index, ret }
    }
    pub(crate) fn as_u32(self) -> u32 {
        self.index
    }
}

// =============================================================================
// Compilation Context
// =============================================================================

/// Backend variables holding one neutral [`Value`], one per leaf. Keeping the shape in
/// the binding prevents scalar and leaf variables from being split across unrelated maps.
///
/// A [`Deferred`](VarValue::Deferred) variable holds no backend variable: its expression
/// is emitted again wherever the variable is used (see [`CompilationContext::defer_var`]).
#[derive(Clone)]
pub(crate) enum VarValue {
    Scalar(VarHandle),
    Leaves(Inline<VarHandle>),
    Deferred(std::rc::Rc<Deferred>),
}

/// Emits a deferred variable's value, or one of its fields, where it is used.
pub(crate) type Remat = std::rc::Rc<dyn Fn(&mut CompilationContext<'_>) -> RawValue>;

/// A variable emitted where it is used ([`CompilationContext::defer_var`]).
pub(crate) struct Deferred {
    /// The shape of the variable's type.
    pub(crate) shape: Shape,
    /// The whole value.
    pub(crate) whole: Remat,
    /// Fields that can be emitted alone, by byte offset and shape: a field read emits
    /// only its own, not the rest of the value.
    pub(crate) fields: Vec<(usize, Shape, Remat)>,
}

impl VarValue {
    pub(crate) fn leaves(vars: &[VarHandle]) -> Self {
        VarValue::Leaves(Inline::new(vars, VarHandle::PLACEHOLDER))
    }
}

/// Host data an executable owns for its code: see [`CompilationContext`]'s `kept`.
pub(crate) type Kept = Box<dyn std::any::Any + Send + Sync>;

/// Context provided during code generation.
///
/// This type is exposed so downstream implementations of [`Staged`] can name
/// the codegen method's argument. Its backend state is intentionally private;
/// downstream expressions should lower by composing existing staged nodes.
///
/// ```compile_fail
/// use rust_lms::prelude::CompilationContext;
///
/// fn cannot_mutate_the_backend(ctx: &mut CompilationContext<'_>) {
///     let _ = &mut ctx.backend;
/// }
/// ```
pub struct CompilationContext<'c> {
    /// The active IR backend (Cranelift or LLVM/MLIR). Checked inherent operations route
    /// through this field; `Deref` remains for type-free lifecycle operations.
    pub(crate) backend: &'c mut dyn Backend,
    /// Mapping from staged variable IDs to shape-aware backend variable bindings.
    pub(crate) variables: &'c mut HashMap<usize, VarValue>,
    /// Cached unit value (iconst.i8 0) - avoids creating duplicate dead values
    pub(crate) unit_value: Option<ValueId>,
    /// Neutral parameter types for blocks created through this context.
    pub(crate) block_params: HashMap<BlockHandle, Vec<ScalarType>>,
    /// Stack of enclosing loops' exit blocks. The innermost loop's exit is on
    /// top; `break_loop` jumps to it. Pushed/popped by the loop codegen.
    pub(crate) loop_exit_stack: Vec<BlockHandle>,
    /// Blocks targeted by the scoped labels of `Ctx::join`/`block`/`repeat`/
    /// `iterate`, keyed by label id. An entry lives exactly as long as its scope
    /// is being emitted; the stage-0 lifetime brand guarantees no jump outlives it.
    pub(crate) labels: HashMap<usize, BlockHandle>,
    /// How the loads emitted now may be optimised: [`LoadKind::Invariant`] inside
    /// [`Ctx::invariant`](crate::ctx::Ctx::invariant).
    pub(crate) load_kind: LoadKind,
    /// The staged variables in order of first definition, each with the depth of the
    /// scope it belongs to; [`Self::scoped`] forgets a scope's own when it ends.
    pub(crate) declared: Vec<(usize, usize)>,
    /// How many [`Self::scoped`] scopes are being emitted.
    pub(crate) scope_depth: usize,
    /// Host data the code refers to by address (a long byte literal's bytes), owned by
    /// the executable from compilation on: freed only after its code is.
    pub(crate) kept: Vec<Kept>,
    /// Inside [`Self::hoisted`]: the depth new variables belong to.
    pub(crate) hoist_depth: Option<usize>,
    /// The compile's brand: a function or extern handle is resolved only if it bears it.
    pub(crate) brand: crate::jit::Brand,
}

/// How a load may be optimised.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoadKind {
    /// Ordered against stores and calls, and kept even when unused.
    #[default]
    Plain,
    /// Of memory that nothing writes while the function runs, and that is readable
    /// wherever the load's operands are available: it may be removed when unused,
    /// merged with an identical load, and moved, out of loops or past the branch that
    /// guards it (Cranelift: `readonly`, `can_move`).
    Invariant,
}

/// The IR-emission backend: the single interface a code generator implements.
///
/// Cranelift and LLVM/MLIR both implement this scalar lowering contract. The checked
/// inherent methods on `CompilationContext` validate typed leaves before delegating here;
/// the context also owns value-shape, block-signature, variable, and loop bookkeeping.
/// Object-safe (all methods take concrete handles).
///
/// `pub` + `#[doc(hidden)]` only because `CompilationContext` (a public type) derefs
/// to `dyn Backend`; it is an internal, unstable contract, not a public API.
///
/// **The trait is now fully backend-neutral: no Cranelift type appears in any method
/// signature.** Phase 0f neutralized the value/control-flow surface (constants, arithmetic,
/// comparison via [`IntCmp`]/[`FloatCmp`], casts, memory, pointers, blocks, variables, stack
/// slots); the calls & signatures cluster followed once the MLIR backend gave a second
/// call/symbol model to design against — functions and signatures are named by the opaque
/// [`FuncRefId`]/[`SigRefId`] handles and the neutral [`SigSpec`], and `declare_func`/
/// `declare_extern_func` resolve *our* ids (the backend owns the id→native-function map).
/// What remains Cranelift-specific is the `compile()` driver and the not-yet-abstracted
/// `Module`/`Executable` lifecycle — not this trait.
#[doc(hidden)]
pub trait Backend {
    // constants
    fn iconst(&mut self, ty: ScalarType, imm: i64) -> ValueId;
    fn null_ptr(&mut self) -> ValueId;
    fn f64const(&mut self, v: f64) -> ValueId;
    fn f32const(&mut self, v: f32) -> ValueId;
    // integer arithmetic
    fn iadd(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn isub(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn imul(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn sdiv(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn udiv(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn srem(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn urem(&mut self, a: ValueId, b: ValueId) -> ValueId;
    /// The high half of the full-width product, the operands signed.
    fn smulhi(&mut self, a: ValueId, b: ValueId) -> ValueId;
    /// The high half of the full-width product, the operands unsigned.
    fn umulhi(&mut self, a: ValueId, b: ValueId) -> ValueId;
    // float arithmetic
    fn fadd(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn fsub(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn fmul(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn fdiv(&mut self, a: ValueId, b: ValueId) -> ValueId;
    /// The square root, correctly rounded.
    fn sqrt(&mut self, a: ValueId) -> ValueId;
    fn fabs(&mut self, a: ValueId) -> ValueId;
    /// `|a|` of a signed int, `MIN` wrapping to itself.
    fn iabs(&mut self, a: ValueId) -> ValueId;
    /// `f` of `args`, all of one float type: an op where the backend has one, else a call
    /// to the host function [`MathFn::symbols`] binds to its libm name.
    fn math(&mut self, f: MathFn, args: &[ValueId]) -> ValueId;
    // bitwise / shift
    fn band(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn bor(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn bxor(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn ishl(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn sshr(&mut self, a: ValueId, b: ValueId) -> ValueId;
    fn ushr(&mut self, a: ValueId, b: ValueId) -> ValueId;
    /// Count trailing zero bits; the bit width for zero.
    fn ctz(&mut self, a: ValueId) -> ValueId;
    /// Count leading zero bits; the bit width for zero.
    fn clz(&mut self, a: ValueId) -> ValueId;
    /// Count the one bits.
    fn popcnt(&mut self, a: ValueId) -> ValueId;
    /// Reverse the bytes of an integer at least 16 bits wide.
    fn bswap(&mut self, a: ValueId) -> ValueId;
    // compare / select
    fn icmp(&mut self, cc: IntCmp, a: ValueId, b: ValueId) -> ValueId;
    fn icmp_imm(&mut self, cc: IntCmp, a: ValueId, imm: i64) -> ValueId;
    fn fcmp(&mut self, cc: FloatCmp, a: ValueId, b: ValueId) -> ValueId;
    fn select(&mut self, cond: ValueId, a: ValueId, b: ValueId) -> ValueId;
    // casts
    fn sextend(&mut self, to: ScalarType, v: ValueId) -> ValueId;
    fn uextend(&mut self, to: ScalarType, v: ValueId) -> ValueId;
    /// A `Bool` as the int `to`: 1 or 0.
    fn bool_to_int(&mut self, to: ScalarType, v: ValueId) -> ValueId;
    fn ireduce(&mut self, to: ScalarType, v: ValueId) -> ValueId;
    /// The `I128` whose low half is `lo` and high half is `hi`, both `I64`.
    fn iconcat(&mut self, lo: ValueId, hi: ValueId) -> ValueId;
    fn fcvt_from_sint(&mut self, to: ScalarType, v: ValueId) -> ValueId;
    fn fcvt_from_uint(&mut self, to: ScalarType, v: ValueId) -> ValueId;
    /// A float widened to the wider float type `to` (`f32 -> f64`), exactly.
    fn fpromote(&mut self, to: ScalarType, v: ValueId) -> ValueId;
    fn bitcast(&mut self, to: ScalarType, v: ValueId) -> ValueId;
    // memory
    fn load(&mut self, ty: ScalarType, ptr: ValueId, offset: i32, kind: LoadKind) -> ValueId;
    /// A load at any byte address, with no alignment assumed.
    fn load_unaligned(
        &mut self,
        ty: ScalarType,
        ptr: ValueId,
        offset: i32,
        kind: LoadKind,
    ) -> ValueId;
    fn store(&mut self, val: ValueId, ptr: ValueId, offset: i32);
    /// A store at any byte address, with no alignment assumed.
    fn store_unaligned(&mut self, val: ValueId, ptr: ValueId, offset: i32);
    fn stack_addr(&mut self, slot: StackSlotId, offset: i32) -> ValueId;
    /// Allocate an explicit stack slot of `size` bytes with alignment `1 << align_shift`.
    fn alloc_stack_slot(&mut self, size: u32, align_shift: u8) -> StackSlotId;
    fn copy_nonoverlapping(&mut self, dst: ValueId, src: ValueId, size: usize, align: usize);
    // pointers (semantic; §8b)
    fn ptr_offset_bytes(&mut self, ptr: ValueId, offset: ValueId) -> ValueId;
    fn ptr_offset_const(&mut self, ptr: ValueId, bytes: i64) -> ValueId;
    fn addr_to_ptr(&mut self, addr: ValueId) -> ValueId;
    // blocks & control flow
    fn create_block(&mut self) -> BlockHandle;
    fn append_block_param(&mut self, block: BlockHandle, ty: ScalarType) -> ValueId;
    fn block_param(&mut self, block: BlockHandle, idx: usize, ty: ScalarType) -> ValueId;
    fn switch_to_block(&mut self, block: BlockHandle);
    fn seal_block(&mut self, block: BlockHandle);
    fn jump(&mut self, target: BlockHandle, args: &[ValueId]);
    fn brif(
        &mut self,
        cond: ValueId,
        then_block: BlockHandle,
        then_args: &[ValueId],
        else_block: BlockHandle,
        else_args: &[ValueId],
    );
    /// Jump to `targets[index]`, or to `default` when `index >= targets.len()`.
    fn br_table(&mut self, index: ValueId, default: BlockHandle, targets: &[BlockHandle]);
    /// Stop the program unless `ok` (a `bool`) holds: a trap, which is defined
    /// behaviour, never undefined. Execution continues after it only when `ok` held.
    fn trap_unless(&mut self, ok: ValueId, message: &str);
    // variables
    fn declare_var(&mut self, ty: ScalarType) -> VarHandle;
    fn def_var(&mut self, var: VarHandle, val: ValueId);
    fn use_var(&mut self, var: VarHandle) -> ValueId;
    // calls & signatures
    fn call(&mut self, func: FuncRefId, args: &[ValueId]) -> Option<ValueId>;
    fn call_indirect(
        &mut self,
        sig: SigRefId,
        callee: ValueId,
        args: &[ValueId],
    ) -> Option<ValueId>;
    fn func_addr(&mut self, func: FuncRefId) -> ValueId;
    fn import_signature(&mut self, sig: &SigSpec) -> SigRefId;
    /// Get a callable reference to an internal (JIT-defined) function by our function id.
    fn declare_func(&mut self, func_id: usize) -> FuncRefId;
    /// Get a callable reference to a registered extern function by our extern id.
    fn declare_extern_func(&mut self, extern_id: usize) -> FuncRefId;
}

// `CompilationContext` derefs to its backend so `ctx.<op>()` routes there with no
// per-op delegators. Its own inherent methods (below) and fields take precedence.
impl CompilationContext<'_> {
    // Backend operations with no neutral check to add, forwarded so the backend itself
    // stays private to the crate.
    pub(crate) fn switch_to_block(&mut self, block: BlockHandle) {
        self.backend.switch_to_block(block)
    }
    pub(crate) fn seal_block(&mut self, block: BlockHandle) {
        self.backend.seal_block(block)
    }
    pub(crate) fn alloc_stack_slot(&mut self, size: u32, align_shift: u8) -> StackSlotId {
        self.backend.alloc_stack_slot(size, align_shift)
    }
    pub(crate) fn import_signature(&mut self, sig: &SigSpec) -> SigRefId {
        self.backend.import_signature(sig)
    }
    /// The function of handle id `func_id`, which must be this compile's.
    pub(crate) fn declare_func(&mut self, func_id: usize) -> FuncRefId {
        let index = self.brand.index(func_id, "function");
        self.backend.declare_func(index)
    }
    /// The extern of handle id `extern_id`, which must be this compile's.
    pub(crate) fn declare_extern_func(&mut self, extern_id: usize) -> FuncRefId {
        let index = self.brand.index(extern_id, "extern");
        self.backend.declare_extern_func(index)
    }
    pub(crate) fn ctz(&mut self, a: ValueId) -> ValueId {
        self.backend.ctz(a)
    }
    pub(crate) fn clz(&mut self, a: ValueId) -> ValueId {
        self.backend.clz(a)
    }
    pub(crate) fn popcnt(&mut self, a: ValueId) -> ValueId {
        self.backend.popcnt(a)
    }
    pub(crate) fn bswap(&mut self, a: ValueId) -> ValueId {
        self.backend.bswap(a)
    }
    pub(crate) fn sqrt(&mut self, a: ValueId) -> ValueId {
        self.backend.sqrt(a)
    }
    pub(crate) fn fabs(&mut self, a: ValueId) -> ValueId {
        self.backend.fabs(a)
    }
    pub(crate) fn iabs(&mut self, a: ValueId) -> ValueId {
        self.backend.iabs(a)
    }
    pub(crate) fn math(&mut self, f: MathFn, args: &[ValueId]) -> ValueId {
        self.backend.math(f, args)
    }
}

fn expect_type(value: ValueId, expected: ScalarType, operation: &str) -> ValueId {
    assert_eq!(
        value.scalar_type(),
        expected,
        "{operation}: expected {expected:?}, found {:?}",
        value.scalar_type()
    );
    value
}

fn same_type(a: ValueId, b: ValueId, operation: &str) -> ScalarType {
    assert_eq!(
        a.scalar_type(),
        b.scalar_type(),
        "{operation}: operands must have the same type, found {:?} and {:?}",
        a.scalar_type(),
        b.scalar_type()
    );
    a.scalar_type()
}

fn integer_binary(a: ValueId, b: ValueId, operation: &str) -> ScalarType {
    let ty = same_type(a, b, operation);
    assert!(
        ty.is_integer(),
        "{operation}: expected integer operands, found {ty:?}"
    );
    ty
}

fn float_binary(a: ValueId, b: ValueId, operation: &str) -> ScalarType {
    let ty = same_type(a, b, operation);
    assert!(
        ty.is_float(),
        "{operation}: expected floating-point operands, found {ty:?}"
    );
    ty
}

fn bitwise_binary(a: ValueId, b: ValueId, operation: &str) -> ScalarType {
    let ty = same_type(a, b, operation);
    assert!(
        ty.is_integer() || ty == ScalarType::Bool,
        "{operation}: expected integer or boolean operands, found {ty:?}"
    );
    ty
}

pub(crate) fn expect_arguments(operation: &str, args: &[ValueId], params: &[ScalarType]) {
    assert_eq!(
        args.len(),
        params.len(),
        "{operation}: expected {} arguments, found {}",
        params.len(),
        args.len()
    );
    for (index, (&arg, &expected)) in args.iter().zip(params).enumerate() {
        expect_type(arg, expected, &format!("{operation} argument {index}"));
    }
}

macro_rules! checked_binary_op {
    ($name:ident, $check:ident) => {
        #[doc(hidden)]
        pub fn $name(&mut self, a: ValueId, b: ValueId) -> ValueId {
            let ty = $check(a, b, stringify!($name));
            let result = self.backend.$name(a, b);
            expect_type(result, ty, stringify!($name))
        }
    };
}

impl<'c> CompilationContext<'c> {
    // These inherent methods are the checked neutral operation boundary. They shadow the
    // backend methods exposed through `Deref`, validate neutral types once, then delegate.
    #[doc(hidden)]
    pub(crate) fn iconst(&mut self, ty: ScalarType, imm: i64) -> ValueId {
        assert!(
            ty.is_integer() || ty == ScalarType::Bool,
            "iconst: expected an integer or Bool result type, found {ty:?}"
        );
        if ty == ScalarType::Bool {
            assert!(matches!(imm, 0 | 1), "iconst: Bool constant must be 0 or 1");
        }
        let result = self.backend.iconst(ty, imm);
        expect_type(result, ty, "iconst")
    }

    #[doc(hidden)]
    pub(crate) fn null_ptr(&mut self) -> ValueId {
        let result = self.backend.null_ptr();
        expect_type(result, ScalarType::Ptr, "null_ptr")
    }

    #[doc(hidden)]
    pub(crate) fn f64const(&mut self, value: f64) -> ValueId {
        let result = self.backend.f64const(value);
        expect_type(result, ScalarType::F64, "f64const")
    }

    #[doc(hidden)]
    pub(crate) fn f32const(&mut self, value: f32) -> ValueId {
        let result = self.backend.f32const(value);
        expect_type(result, ScalarType::F32, "f32const")
    }

    checked_binary_op!(iadd, integer_binary);
    checked_binary_op!(isub, integer_binary);
    checked_binary_op!(imul, integer_binary);
    checked_binary_op!(sdiv, integer_binary);
    checked_binary_op!(udiv, integer_binary);
    checked_binary_op!(srem, integer_binary);
    checked_binary_op!(urem, integer_binary);
    checked_binary_op!(smulhi, integer_binary);
    checked_binary_op!(umulhi, integer_binary);

    checked_binary_op!(fadd, float_binary);
    checked_binary_op!(fsub, float_binary);
    checked_binary_op!(fmul, float_binary);
    checked_binary_op!(fdiv, float_binary);

    checked_binary_op!(band, bitwise_binary);
    checked_binary_op!(bor, bitwise_binary);
    checked_binary_op!(bxor, bitwise_binary);
    checked_binary_op!(ishl, bitwise_binary);
    checked_binary_op!(sshr, bitwise_binary);
    checked_binary_op!(ushr, bitwise_binary);

    #[doc(hidden)]
    pub(crate) fn icmp(&mut self, cc: IntCmp, a: ValueId, b: ValueId) -> ValueId {
        let ty = same_type(a, b, "icmp");
        assert!(
            ty.is_integer() || matches!(ty, ScalarType::Bool | ScalarType::Ptr),
            "icmp: expected integer, boolean, or pointer operands, found {ty:?}"
        );
        if ty == ScalarType::Ptr {
            assert!(
                matches!(cc, IntCmp::Eq | IntCmp::Ne),
                "icmp: pointers only support equality comparisons"
            );
        }
        let result = self.backend.icmp(cc, a, b);
        expect_type(result, ScalarType::Bool, "icmp")
    }

    #[doc(hidden)]
    pub(crate) fn icmp_imm(&mut self, cc: IntCmp, value: ValueId, imm: i64) -> ValueId {
        let ty = value.scalar_type();
        assert!(
            ty.is_integer() || matches!(ty, ScalarType::Bool | ScalarType::Ptr),
            "icmp_imm: expected an integer, boolean, or pointer operand, found {ty:?}"
        );
        if ty == ScalarType::Ptr {
            assert!(
                imm == 0 && matches!(cc, IntCmp::Eq | IntCmp::Ne),
                "icmp_imm: pointers may only be compared with null for equality"
            );
        }
        let result = self.backend.icmp_imm(cc, value, imm);
        expect_type(result, ScalarType::Bool, "icmp_imm")
    }

    #[doc(hidden)]
    pub(crate) fn fcmp(&mut self, cc: FloatCmp, a: ValueId, b: ValueId) -> ValueId {
        float_binary(a, b, "fcmp");
        let result = self.backend.fcmp(cc, a, b);
        expect_type(result, ScalarType::Bool, "fcmp")
    }

    #[doc(hidden)]
    pub(crate) fn select(&mut self, cond: ValueId, a: ValueId, b: ValueId) -> ValueId {
        expect_type(cond, ScalarType::Bool, "select condition");
        let ty = same_type(a, b, "select");
        let result = self.backend.select(cond, a, b);
        expect_type(result, ty, "select")
    }

    fn check_integer_cast(from: ScalarType, to: ScalarType, operation: &str) {
        assert!(
            from.is_integer() && to.is_integer(),
            "{operation}: expected integer types, found {from:?} -> {to:?}"
        );
    }

    #[doc(hidden)]
    pub(crate) fn sextend(&mut self, to: ScalarType, value: ValueId) -> ValueId {
        let from = value.scalar_type();
        Self::check_integer_cast(from, to, "sextend");
        assert!(
            from.bit_width() < to.bit_width(),
            "sextend: target must be wider"
        );
        let result = self.backend.sextend(to, value);
        expect_type(result, to, "sextend")
    }

    #[doc(hidden)]
    pub(crate) fn uextend(&mut self, to: ScalarType, value: ValueId) -> ValueId {
        let from = value.scalar_type();
        Self::check_integer_cast(from, to, "uextend");
        assert!(
            from.bit_width() < to.bit_width(),
            "uextend: target must be wider"
        );
        let result = self.backend.uextend(to, value);
        expect_type(result, to, "uextend")
    }

    #[doc(hidden)]
    pub(crate) fn bool_to_int(&mut self, to: ScalarType, value: ValueId) -> ValueId {
        expect_type(value, ScalarType::Bool, "bool_to_int");
        assert!(
            to.is_integer(),
            "bool_to_int: expected an integer type, found {to:?}"
        );
        let result = self.backend.bool_to_int(to, value);
        expect_type(result, to, "bool_to_int")
    }

    #[doc(hidden)]
    pub(crate) fn ireduce(&mut self, to: ScalarType, value: ValueId) -> ValueId {
        let from = value.scalar_type();
        Self::check_integer_cast(from, to, "ireduce");
        assert!(
            from.bit_width() > to.bit_width(),
            "ireduce: target must be narrower"
        );
        let result = self.backend.ireduce(to, value);
        expect_type(result, to, "ireduce")
    }

    #[doc(hidden)]
    pub(crate) fn iconcat(&mut self, lo: ValueId, hi: ValueId) -> ValueId {
        expect_type(lo, ScalarType::I64, "iconcat");
        expect_type(hi, ScalarType::I64, "iconcat");
        let result = self.backend.iconcat(lo, hi);
        expect_type(result, ScalarType::I128, "iconcat")
    }

    #[doc(hidden)]
    pub(crate) fn fcvt_from_sint(&mut self, to: ScalarType, value: ValueId) -> ValueId {
        assert!(
            value.scalar_type().is_integer() && to.is_float(),
            "fcvt_from_sint: expected integer -> float, found {:?} -> {to:?}",
            value.scalar_type()
        );
        let result = self.backend.fcvt_from_sint(to, value);
        expect_type(result, to, "fcvt_from_sint")
    }

    #[doc(hidden)]
    pub(crate) fn fpromote(&mut self, to: ScalarType, value: ValueId) -> ValueId {
        let from = value.scalar_type();
        assert!(
            from.is_float() && to.is_float() && from.bit_width() < to.bit_width(),
            "fpromote: expected a float -> a wider float, found {from:?} -> {to:?}"
        );
        let result = self.backend.fpromote(to, value);
        expect_type(result, to, "fpromote")
    }

    #[doc(hidden)]
    pub(crate) fn fcvt_from_uint(&mut self, to: ScalarType, value: ValueId) -> ValueId {
        assert!(
            value.scalar_type().is_integer() && to.is_float(),
            "fcvt_from_uint: expected integer -> float, found {:?} -> {to:?}",
            value.scalar_type()
        );
        let result = self.backend.fcvt_from_uint(to, value);
        expect_type(result, to, "fcvt_from_uint")
    }

    #[doc(hidden)]
    pub(crate) fn bitcast(&mut self, to: ScalarType, value: ValueId) -> ValueId {
        let from = value.scalar_type();
        assert!(
            (from.is_integer() || from.is_float()) && (to.is_integer() || to.is_float()),
            "bitcast: expected numeric scalar types, found {from:?} -> {to:?}"
        );
        assert_eq!(
            from.bit_width(),
            to.bit_width(),
            "bitcast: source and target must have equal width"
        );
        let result = self.backend.bitcast(to, value);
        expect_type(result, to, "bitcast")
    }

    #[doc(hidden)]
    pub(crate) fn load(&mut self, ty: ScalarType, ptr: ValueId, offset: i32) -> ValueId {
        expect_type(ptr, ScalarType::Ptr, "load pointer");
        let result = self.backend.load(ty, ptr, offset, self.load_kind);
        expect_type(result, ty, "load")
    }

    #[doc(hidden)]
    pub(crate) fn load_unaligned(&mut self, ty: ScalarType, ptr: ValueId, offset: i32) -> ValueId {
        expect_type(ptr, ScalarType::Ptr, "load pointer");
        let result = self.backend.load_unaligned(ty, ptr, offset, self.load_kind);
        expect_type(result, ty, "load")
    }

    #[doc(hidden)]
    pub(crate) fn store(&mut self, value: ValueId, ptr: ValueId, offset: i32) {
        expect_type(ptr, ScalarType::Ptr, "store pointer");
        self.backend.store(value, ptr, offset);
    }

    #[doc(hidden)]
    pub(crate) fn store_unaligned(&mut self, value: ValueId, ptr: ValueId, offset: i32) {
        expect_type(ptr, ScalarType::Ptr, "store pointer");
        self.backend.store_unaligned(value, ptr, offset);
    }

    #[doc(hidden)]
    pub(crate) fn stack_addr(&mut self, slot: StackSlotId, offset: i32) -> ValueId {
        let result = self.backend.stack_addr(slot, offset);
        expect_type(result, ScalarType::Ptr, "stack_addr")
    }

    #[doc(hidden)]
    pub(crate) fn copy_nonoverlapping(
        &mut self,
        dst: ValueId,
        src: ValueId,
        size: usize,
        align: usize,
    ) {
        expect_type(dst, ScalarType::Ptr, "copy_nonoverlapping destination");
        expect_type(src, ScalarType::Ptr, "copy_nonoverlapping source");
        self.backend.copy_nonoverlapping(dst, src, size, align);
    }

    #[doc(hidden)]
    pub(crate) fn ptr_offset_bytes(&mut self, ptr: ValueId, offset: ValueId) -> ValueId {
        expect_type(ptr, ScalarType::Ptr, "ptr_offset_bytes pointer");
        expect_type(offset, ScalarType::I64, "ptr_offset_bytes offset");
        let result = self.backend.ptr_offset_bytes(ptr, offset);
        expect_type(result, ScalarType::Ptr, "ptr_offset_bytes")
    }

    #[doc(hidden)]
    pub(crate) fn ptr_offset_const(&mut self, ptr: ValueId, bytes: i64) -> ValueId {
        expect_type(ptr, ScalarType::Ptr, "ptr_offset_const pointer");
        let result = self.backend.ptr_offset_const(ptr, bytes);
        expect_type(result, ScalarType::Ptr, "ptr_offset_const")
    }

    #[doc(hidden)]
    pub(crate) fn addr_to_ptr(&mut self, addr: ValueId) -> ValueId {
        expect_type(addr, ScalarType::I64, "addr_to_ptr address");
        let result = self.backend.addr_to_ptr(addr);
        expect_type(result, ScalarType::Ptr, "addr_to_ptr")
    }

    #[doc(hidden)]
    pub(crate) fn append_block_param(&mut self, block: BlockHandle, ty: ScalarType) -> ValueId {
        let result = self.backend.append_block_param(block, ty);
        self.block_params
            .get_mut(&block)
            .unwrap_or_else(|| panic!("append_block_param: unknown block {block:?}"))
            .push(ty);
        expect_type(result, ty, "append_block_param")
    }

    #[doc(hidden)]
    pub(crate) fn block_param(
        &mut self,
        block: BlockHandle,
        index: usize,
        ty: ScalarType,
    ) -> ValueId {
        let actual = *self
            .block_params
            .get(&block)
            .unwrap_or_else(|| panic!("block_param: unknown block {block:?}"))
            .get(index)
            .unwrap_or_else(|| panic!("block_param: block {block:?} has no parameter {index}"));
        assert_eq!(
            actual, ty,
            "block_param: expected parameter {index} of {block:?} to be {ty:?}, found {actual:?}"
        );
        let result = self.backend.block_param(block, index, ty);
        expect_type(result, ty, "block_param")
    }

    #[doc(hidden)]
    pub(crate) fn create_block(&mut self) -> BlockHandle {
        let block = self.backend.create_block();
        assert!(
            self.block_params.insert(block, Vec::new()).is_none(),
            "create_block: backend reused block handle {block:?}"
        );
        block
    }

    fn check_block_args(&self, operation: &str, block: BlockHandle, args: &[ValueId]) {
        let params = self
            .block_params
            .get(&block)
            .unwrap_or_else(|| panic!("{operation}: unknown target block {block:?}"));
        assert_eq!(
            args.len(),
            params.len(),
            "{operation}: block {block:?} expects {} arguments, found {}",
            params.len(),
            args.len()
        );
        for (index, (&arg, &expected)) in args.iter().zip(params).enumerate() {
            expect_type(arg, expected, &format!("{operation} argument {index}"));
        }
    }

    #[doc(hidden)]
    pub(crate) fn jump(&mut self, target: BlockHandle, args: &[ValueId]) {
        self.check_block_args("jump", target, args);
        self.backend.jump(target, args);
    }

    #[doc(hidden)]
    pub(crate) fn brif(
        &mut self,
        cond: ValueId,
        then_block: BlockHandle,
        then_args: &[ValueId],
        else_block: BlockHandle,
        else_args: &[ValueId],
    ) {
        let ty = cond.scalar_type();
        assert!(
            ty == ScalarType::Bool || ty.is_integer() || ty == ScalarType::Ptr,
            "brif: expected a boolean, integer, or pointer condition, found {ty:?}"
        );
        self.check_block_args("brif then", then_block, then_args);
        self.check_block_args("brif else", else_block, else_args);
        self.backend
            .brif(cond, then_block, then_args, else_block, else_args);
    }

    #[doc(hidden)]
    pub(crate) fn br_table(
        &mut self,
        index: ValueId,
        default: BlockHandle,
        targets: &[BlockHandle],
    ) {
        expect_type(index, ScalarType::I32, "br_table");
        self.backend.br_table(index, default, targets);
    }

    #[doc(hidden)]
    pub(crate) fn trap_unless(&mut self, ok: ValueId, message: &str) {
        expect_type(ok, ScalarType::Bool, "trap_unless");
        self.backend.trap_unless(ok, message);
    }

    #[doc(hidden)]
    pub(crate) fn declare_var(&mut self, ty: ScalarType) -> VarHandle {
        let var = self.backend.declare_var(ty);
        assert_eq!(
            var.scalar_type(),
            ty,
            "declare_var: backend returned a variable with the wrong type"
        );
        var
    }

    #[doc(hidden)]
    pub(crate) fn def_var(&mut self, var: VarHandle, value: ValueId) {
        expect_type(value, var.scalar_type(), "def_var");
        self.backend.def_var(var, value);
    }

    #[doc(hidden)]
    pub(crate) fn use_var(&mut self, var: VarHandle) -> ValueId {
        let result = self.backend.use_var(var);
        expect_type(result, var.scalar_type(), "use_var")
    }

    #[doc(hidden)]
    pub(crate) fn call(&mut self, func: FuncRefId, args: &[ValueId]) -> Option<ValueId> {
        let result = self.backend.call(func, args);
        assert_eq!(
            result.map(ValueId::scalar_type),
            func.return_type(),
            "call: backend result does not match the declared function result"
        );
        result
    }

    #[doc(hidden)]
    pub(crate) fn call_indirect(
        &mut self,
        sig: SigRefId,
        callee: ValueId,
        args: &[ValueId],
    ) -> Option<ValueId> {
        expect_type(callee, ScalarType::Ptr, "call_indirect callee");
        let result = self.backend.call_indirect(sig, callee, args);
        assert_eq!(
            result.map(ValueId::scalar_type),
            sig.return_type(),
            "call_indirect: backend result does not match the declared signature result"
        );
        result
    }

    #[doc(hidden)]
    pub(crate) fn func_addr(&mut self, func: FuncRefId) -> ValueId {
        let result = self.backend.func_addr(func);
        expect_type(result, ScalarType::Ptr, "func_addr")
    }

    /// Get or create the cached unit value (iconst.i8 0).
    ///
    /// This avoids creating duplicate dead values when sequencing side-effecting
    /// operations like `Assign` and `InitVar`.
    pub(crate) fn get_unit_value(&mut self) -> ValueId {
        if let Some(val) = self.unit_value {
            val
        } else {
            let val = self.iconst(ScalarType::I8, 0);
            self.unit_value = Some(val);
            val
        }
    }

    /// Resolve the data pointer (`*T`) of a slice operand.
    ///
    /// A slice's Staged value is [`RawValue::Leaves`] — the `(data ptr, len)` pair as two SSA
    /// leaves. These helpers ([`Self::slice_data_ptr`] / [`Self::slice_len`] /
    /// [`Self::slice_parts`]) are the single place slice ops go through; each just picks a
    /// leaf, so there is no side-channel and no per-op memory access.
    pub(crate) fn slice_data_ptr(&mut self, slice: impl Staged) -> ValueId {
        slice.codegen(self).parts().0
    }

    /// Resolve the length (`usize`) of a slice operand — the second half of its fat value.
    pub(crate) fn slice_len(&mut self, slice: impl Staged) -> ValueId {
        slice.codegen(self).parts().1
    }

    /// Resolve both parts of a slice, evaluating the slice expression only once.
    pub(crate) fn slice_parts(&mut self, slice: impl Staged) -> (ValueId, ValueId) {
        slice.codegen(self).parts()
    }

    /// Add the block parameters required to carry one staged value through a merge block.
    pub(crate) fn append_value_block_params<T: StagedType>(&mut self, block: BlockHandle) {
        for ty in leaf_types(Shape::of::<T>()) {
            self.append_block_param(block, ty);
        }
    }

    /// Jump to `target`, passing every SSA leaf in `value` as a block argument.
    pub(crate) fn jump_value(&mut self, target: BlockHandle, value: RawValue) {
        self.jump(target, value.all_leaves());
    }

    /// Reconstruct a staged value from the parameters of a merge block.
    pub(crate) fn block_value<T: StagedType>(&mut self, block: BlockHandle) -> RawValue {
        let shape = Shape::of::<T>();
        let leaves: Vec<ValueId> = leaf_types(shape)
            .into_iter()
            .enumerate()
            .map(|(index, ty)| self.block_param(block, index, ty))
            .collect();
        value_of(shape, &leaves)
    }

    /// Resolve a variable to its shape-aware neutral [`Value`]. The stored shape is checked
    /// against `T`, so a type whose [`Shape`] disagrees with its codegen fails at the
    /// variable boundary instead of reaching an unrelated scalar operation.
    pub(crate) fn resolve_var<T: StagedType>(&mut self, id: usize) -> RawValue {
        let binding = self.variables.get(&id).cloned().unwrap_or_else(|| {
            panic!(
                "staged variable {id} is used outside the scope that defines it: a `Var` \
                     bound inside a branch, loop body or block is only defined there"
            )
        });
        let held_in_leaves = matches!(Shape::of::<T>(), Shape::Leaves(_));
        match binding {
            VarValue::Deferred(deferred) if deferred.shape == Shape::of::<T>() => {
                (deferred.whole)(self)
            }
            VarValue::Scalar(var) if !held_in_leaves => RawValue::scalar(self.use_var(var)),
            VarValue::Leaves(vars) if held_in_leaves => {
                let leaves: Vec<ValueId> = vars
                    .as_slice()
                    .iter()
                    .map(|&var| self.use_var(var))
                    .collect();
                RawValue::leaves(&leaves)
            }
            _ => panic!(
                "staged variable {id} does not hold a {} value",
                std::any::type_name::<T>()
            ),
        }
    }

    /// Bind `value` to variable `id`, retaining its neutral shape. `reuse` reuses an
    /// existing binding for loop-carried assignments. The value shape and `shape` must agree.
    pub(crate) fn assign_var_layout(
        &mut self,
        id: usize,
        value: RawValue,
        shape: Shape,
        name: &'static str,
        reuse: bool,
    ) {
        let existing = reuse.then(|| self.variables.get(&id).cloned()).flatten();
        let types = leaf_types(shape);
        let leaves = value.all_leaves();
        assert_eq!(
            leaves.len(),
            types.len(),
            "{name} is held in {} leaves but codegen produced {}",
            types.len(),
            leaves.len()
        );
        let binding = match (existing, value) {
            (Some(binding @ VarValue::Scalar(_)), RawValue::Scalar(_))
            | (Some(binding @ VarValue::Leaves(_)), RawValue::Leaves(_)) => binding,
            (Some(VarValue::Deferred(..)), _) => panic!(
                "staged variable {id} is read where it is used (an iterator's item) and \
                 cannot be assigned: bind a copy with `ctx.var`"
            ),
            (Some(_), _) => panic!("staged variable {id} changed shape"),
            (None, RawValue::Scalar(_)) => VarValue::Scalar(self.declare_var(types[0])),
            (None, RawValue::Leaves(_)) => {
                let vars: Vec<VarHandle> = types.iter().map(|&ty| self.declare_var(ty)).collect();
                VarValue::leaves(&vars)
            }
        };
        let vars = match &binding {
            VarValue::Scalar(var) => std::slice::from_ref(var).to_vec(),
            VarValue::Leaves(vars) => vars.as_slice().to_vec(),
            VarValue::Deferred(..) => unreachable!("a deferred binding is never assigned"),
        };
        for (var, &leaf) in vars.into_iter().zip(leaves) {
            self.def_var(var, leaf);
        }
        if self.variables.insert(id, binding).is_none() {
            let depth = self.hoist_depth.unwrap_or(self.scope_depth);
            self.declared.push((id, depth));
        }
    }

    /// Bind variable `id` to `deferred`, emitted again wherever the variable is used
    /// instead of once here. A field read ([`Self::deferred_field`]) emits only that
    /// field's expression, so a filter on one side of a `zip` loads only that side.
    ///
    /// The variable belongs to the current scope like any other, so a use after the
    /// scope ends is a staging panic, never an emission where `remat`'s operands are
    /// undefined.
    ///
    /// # Safety
    ///
    /// Wherever `id` is in scope, emitting `remat` must be valid and give the value it
    /// gives here: it reads only variables that nothing assigns while `id` is in scope,
    /// and memory that nothing writes while it is.
    pub(crate) unsafe fn defer_var(&mut self, id: usize, deferred: Deferred) {
        let binding = VarValue::Deferred(std::rc::Rc::new(deferred));
        if self.variables.insert(id, binding).is_none() {
            let depth = self.hoist_depth.unwrap_or(self.scope_depth);
            self.declared.push((id, depth));
        }
    }

    /// Field `offset` of shape `field` of variable `id`, emitted alone, when `id` is
    /// deferred with that field: `None` when the whole value must be emitted instead.
    pub(crate) fn deferred_field(
        &mut self,
        id: usize,
        parent: Shape,
        offset: usize,
        field: Shape,
    ) -> Option<RawValue> {
        let Some(VarValue::Deferred(deferred)) = self.variables.get(&id) else {
            return None;
        };
        if deferred.shape != parent {
            return None;
        }
        let remat = deferred
            .fields
            .iter()
            .find(|&&(o, shape, _)| o == offset && shape == field)
            .map(|(_, _, remat)| remat.clone())?;
        Some(remat(self))
    }

    /// Emit `body` as a scope that need not run to its end on every path out of it (a
    /// branch, a loop body, a labelled block): the variables it first defines are
    /// forgotten when it ends. Their backend variables would read as zero on a path that
    /// skipped the definition, which for a reference is a null pointer; forgotten, a
    /// use after the scope is a staging panic instead.
    pub(crate) fn scoped<R>(&mut self, body: impl FnOnce(&mut Self) -> R) -> R {
        let hoist = self.hoist_depth.take();
        self.scope_depth += 1;
        let result = body(self);
        self.scope_depth -= 1;
        self.hoist_depth = hoist;
        let depth = self.scope_depth;
        let variables = &mut *self.variables;
        self.declared.retain(|&(id, d)| {
            let keep = d <= depth;
            if !keep {
                variables.remove(&id);
            }
            keep
        });
        result
    }

    /// Emit `body` with the variables it first defines belonging to the enclosing scope
    /// at `depth` (from [`Ctx::scope_mark`](crate::ctx::Ctx::scope_mark)) instead of the
    /// current one, so they stay defined after the current scope ends.
    ///
    /// # Safety
    ///
    /// Every use of such a variable outside `body` must run only after `body` ran: their
    /// backend variables read as zero on a path that skipped it.
    pub(crate) unsafe fn hoisted<R>(
        &mut self,
        depth: usize,
        body: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let outer = self.hoist_depth.replace(depth.min(self.scope_depth));
        let result = body(self);
        self.hoist_depth = outer;
        result
    }

    pub(crate) fn assign_var<T: StagedType>(&mut self, id: usize, value: RawValue, reuse: bool) {
        self.assign_var_layout(
            id,
            value,
            Shape::of::<T>(),
            std::any::type_name::<T>(),
            reuse,
        )
    }

    /// Load a call's result of `shape` from the slot the callee wrote it to: always a
    /// plain load, even inside [`Ctx::invariant`](crate::ctx::Ctx::invariant), since the
    /// call writes the slot and the load must stay after it.
    pub(crate) fn load_result(&mut self, shape: Shape, base: ValueId) -> RawValue {
        let outer = std::mem::replace(&mut self.load_kind, LoadKind::Plain);
        let result = self.load_shape(shape, base);
        self.load_kind = outer;
        result
    }

    /// Load a value of `shape` from its canonical in-memory representation at `base`.
    pub(crate) fn load_shape(&mut self, shape: Shape, base: ValueId) -> RawValue {
        expect_type(base, ScalarType::Ptr, "load_value base");
        match shape {
            Shape::Unit => RawValue::scalar(self.get_unit_value()),
            Shape::Scalar(ty) => RawValue::scalar(self.load(ty, base, 0)),
            Shape::Leaves(layout) => {
                let leaves: Vec<ValueId> = layout
                    .iter()
                    .map(|(ty, offset)| self.load(ty, base, offset as i32))
                    .collect();
                RawValue::leaves(&leaves)
            }
            Shape::Memory { .. } => RawValue::scalar(base),
        }
    }

    /// Store a value of `shape` in its canonical in-memory representation at `base`.
    pub(crate) fn store_shape(&mut self, shape: Shape, base: ValueId, value: RawValue) {
        expect_type(base, ScalarType::Ptr, "store_value base");
        match shape {
            Shape::Unit => {}
            Shape::Scalar(ty) => {
                let value = expect_type(value.leaf(), ty, "stored value");
                self.store(value, base, 0);
            }
            Shape::Leaves(layout) => {
                let leaves = value.all_leaves().to_vec();
                assert_eq!(leaves.len(), layout.len(), "stored value: leaf count");
                for ((ty, offset), leaf) in layout.iter().zip(leaves) {
                    let leaf = expect_type(leaf, ty, "stored leaf");
                    self.store(leaf, base, offset as i32);
                }
            }
            Shape::Memory { size, align } => {
                let value = expect_type(value.leaf(), ScalarType::Ptr, "copy value");
                self.copy_nonoverlapping(base, value, size, align);
            }
        }
    }

    /// Load a slice's `(ptr, len)` from an in-memory descriptor at `base`.
    pub(crate) fn load_fat(&mut self, base: ValueId) -> RawValue {
        self.load_shape(Shape::Leaves(crate::types::Leaves::fat()), base)
    }

    /// Load a staged value from its canonical in-memory representation.
    pub(crate) fn load_value<T: StagedType>(&mut self, base: ValueId) -> RawValue {
        self.load_shape(Shape::of::<T>(), base)
    }

    /// Store a staged value in its canonical in-memory representation.
    pub(crate) fn store_value<T: StagedType>(&mut self, base: ValueId, value: RawValue) {
        self.store_shape(Shape::of::<T>(), base, value)
    }

    /// Materialize a value of `shape` to a single ABI leaf: a scalar passes through, a
    /// value held in memory is its pointer, and a value held in leaves is written to a
    /// fresh stack slot whose pointer is returned — the storage-pointer form used when a
    /// value crosses a call/extern boundary or needs an address.
    pub(crate) fn materialize_shape(
        &mut self,
        shape: Shape,
        size: usize,
        align: usize,
        value: RawValue,
    ) -> ValueId {
        match (shape, value) {
            (Shape::Leaves(_), RawValue::Leaves(_)) => {
                let slot = self.alloc_stack_slot(size.max(1) as u32, align.trailing_zeros() as u8);
                let slot_ptr = self.stack_addr(slot, 0);
                self.store_shape(shape, slot_ptr, value);
                slot_ptr
            }
            (_, value) => value.leaf(),
        }
    }

    /// A struct `T` from its fields: `(shape, offset, value)` per field, in field order.
    /// Held in leaves, it is the fields' leaves; held in memory, a stack slot they are
    /// stored into.
    pub(crate) fn struct_value<T: StagedType>(
        &mut self,
        fields: &[(Shape, usize, RawValue)],
    ) -> RawValue {
        if let Shape::Leaves(_) = Shape::of::<T>() {
            let leaves: Vec<ValueId> = fields
                .iter()
                .filter(|(shape, _, _)| *shape != Shape::Unit)
                .flat_map(|(_, _, value)| value.all_leaves().to_vec())
                .collect();
            return RawValue::leaves(&leaves);
        }
        let slot = self.alloc_stack_slot(
            T::size_of().max(1) as u32,
            T::align_of().trailing_zeros() as u8,
        );
        let slot_ptr = self.stack_addr(slot, 0);
        for &(shape, offset, value) in fields {
            let field_ptr = self.ptr_offset_const(slot_ptr, offset as i64);
            self.store_shape(shape, field_ptr, value);
        }
        RawValue::scalar(slot_ptr)
    }

    pub(crate) fn materialize_value<T: StagedType>(&mut self, value: RawValue) -> ValueId {
        self.materialize_shape(Shape::of::<T>(), T::size_of(), T::align_of(), value)
    }
}

/// The backend types of the leaves a value of `shape` is held in: a pointer for a value
/// held in memory, an `I8` placeholder for a unit.
pub(crate) fn leaf_types(shape: Shape) -> Vec<ScalarType> {
    match shape {
        Shape::Unit => vec![ScalarType::I8],
        Shape::Scalar(ty) => vec![ty],
        Shape::Leaves(layout) => layout.iter().map(|(ty, _)| ty).collect(),
        Shape::Memory { .. } => vec![ScalarType::Ptr],
    }
}

/// A value of `shape` from its leaves, as [`leaf_types`] lists them.
pub(crate) fn value_of(shape: Shape, leaves: &[ValueId]) -> RawValue {
    match shape {
        Shape::Leaves(_) => RawValue::leaves(leaves),
        _ => RawValue::scalar(leaves[0]),
    }
}

// =============================================================================
// Core Trait: Staged
// =============================================================================

/// Anything that represents a staged computation: it generates the code that produces a
/// value of type `Self::Out` at run time.
///
/// A safe trait. Its two obligations are carried by types, not by the implementor:
///
/// - **The value is a `Self::Out`.** [`codegen`](Self::codegen) returns a [`Value<Out>`],
///   which only rust-lms builds from backend code. An implementation outside the crate can
///   only return a child's value, typed by the child's `Out`; the primitives that load,
///   store, call or mint a pointer are rust-lms's, each behind its own `unsafe` API.
/// - **A unique capability is not duplicated.** `codegen` consumes the expression, and a
///   [`Value`] is neither `Copy` nor `Clone`, so one `SRefMut` expression yields one value.
///   Sharing an expression to emit it twice does not compile:
///
/// ```compile_fail
/// use std::rc::Rc;
/// use rust_lms::prelude::*;
///
/// #[derive(Clone)]
/// struct Dup<S>(Rc<S>);
///
/// impl<S: Staged> Staged for Dup<S> {
///     type Out = S::Out;
///     fn codegen(self, ctx: &mut CompilationContext) -> Value<S::Out> {
///         self.0.codegen(ctx) // cannot move out of an `Rc`
///     }
/// }
/// # fn main() {}
/// ```
///
/// Nor can an implementation return a value of another type:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// struct Forge<S>(S);
///
/// impl<S: Staged<Out = i64>> Staged for Forge<S> {
///     type Out = SRef<i64>;
///     fn codegen(self, ctx: &mut CompilationContext) -> Value<SRef<i64>> {
///         self.0.codegen(ctx) // a `Value<i64>`, not a `Value<SRef<i64>>`
///     }
/// }
/// # fn main() {}
/// ```
pub trait Staged {
    /// The output type this staged computation produces
    type Out: StagedType;

    /// Generate the code for this computation, consuming it.
    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out>;

    /// The staged variable this expression is, if it is one: how a field read reaches
    /// a deferred variable's field without emitting the rest of it. Sealed: only
    /// rust-lms's `Var` answers.
    #[doc(hidden)]
    fn as_var(&self, _: crate::iter::Internal) -> Option<usize> {
        None
    }
}

/// A [`Staged`] expression behind a box: `Box<dyn DynStaged<O>>` is a `Staged<Out = O>`
/// whose concrete type is erased, for combinators that hold an inner expression of any
/// type. Every `Staged` is one.
pub trait DynStaged<O> {
    #[doc(hidden)]
    fn codegen_boxed(self: Box<Self>, ctx: &mut CompilationContext) -> Value<O>;
}

impl<S: Staged> DynStaged<S::Out> for S {
    fn codegen_boxed(self: Box<Self>, ctx: &mut CompilationContext) -> Value<S::Out> {
        (*self).codegen(ctx)
    }
}

impl<O: StagedType> Staged for Box<dyn DynStaged<O>> {
    type Out = O;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<O> {
        self.codegen_boxed(ctx)
    }
}

/// A staged expression that carries a Rust borrow.
///
/// `Out` keeps the borrow (so `bind` can hand back a `Var` that holds it);
/// `ErasedOut` is the same staged type with every lifetime widened to
/// `'static`, which is what actually enters the `'static` action queue. The two
/// must have identical layout — they differ only in phantom lifetimes.
///
/// Deliberately **not** a `Staged` supertrait: if the borrow-carrying handle
/// were itself `Staged`, method resolution would prefer its by-value slice ops
/// over the lifetime-free ones it derefs to, and every ordinary read would drag
/// the borrow into the `'static` action queue.
pub trait LifetimeErased {
    /// The staged type this binds to — keeps the borrow.
    type Out: StagedType;
    /// `Self::Out` with its lifetimes replaced by `'static`. Same layout.
    type ErasedOut: StagedType + 'static;

    fn erase_lifetime(self) -> Box<dyn DynStaged<Self::ErasedOut>>;
}

// =============================================================================
// VarRef<T> - Typed staged variable handle
// =============================================================================

/// A typed handle to a staged variable.
///
/// The handle is `Copy` only when the staged value has copy semantics. This is
/// significant for staged mutable references: duplicating their variable ID
/// would duplicate the exclusive capability represented by `&mut T`.
///
/// # Example
/// ```ignore
/// let x: VarRef<i64> = compiler.var();
/// let expr = add(x, x);  // x used twice - no problem, it's Copy!
/// ```
///
/// Mutable staged references are unique capabilities and cannot be copied:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn duplicate(reference: Var<SRefMut<i64>>) {
///     let first = reference;
///     let second = reference;
///     let _ = (first, second);
/// }
/// ```
pub struct Var<T: StagedType> {
    pub(crate) id: usize,
    _phantom: std::marker::PhantomData<T>,
}

/// An owned, single-use occurrence of a staged variable.
///
/// This is produced internally after an API has borrowed a non-`Copy` `Var`.
/// Keeping it distinct from `Var` prevents callers from duplicating an
/// exclusive staged handle while still allowing the deferred AST node to own
/// the variable ID it will lower later.
#[doc(hidden)]
pub struct VarUse<T: StagedType> {
    pub(crate) id: usize,
    _phantom: std::marker::PhantomData<T>,
}

impl<T: CopyType> Clone for Var<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: CopyType> Copy for Var<T> {}

impl<T: StagedType> Var<T> {
    /// Create a new variable reference with the given ID
    pub(crate) fn new(id: usize) -> Self {
        Var {
            id,
            _phantom: std::marker::PhantomData,
        }
    }

    pub(crate) fn use_once(&self) -> VarUse<T> {
        VarUse {
            id: self.id,
            _phantom: std::marker::PhantomData,
        }
    }

    /// Reborrow this variable as a single-use occurrence, leaving the variable
    /// itself usable afterwards.
    ///
    /// Staged operations consume the expression they are given. For a `Copy`
    /// variable that is invisible, but a unique handle such as
    /// `Var<SRefMut<Slice<T>>>` would be *moved* by an ordinary read. Reborrow
    /// makes the distinction explicit, exactly as `&mut *x` does in Rust:
    ///
    /// ```ignore
    /// ctx.store(n, arr.reborrow().len());       // arr still usable
    /// let sub = arr.get_range(0u64, n);         // arr consumed
    /// ```
    ///
    /// Taking `&mut self` keeps projecting a unique capability behind unique
    /// access to the handle. Needing the same value twice in one expression is
    /// a sign it should be `ctx.bind`-ed once instead.
    pub fn reborrow(&mut self) -> VarUse<T> {
        self.use_once()
    }
}

impl<T: StagedType> Staged for Var<T> {
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        Value::from_raw(ctx.resolve_var::<T>(self.id))
    }

    fn as_var(&self, _: crate::iter::Internal) -> Option<usize> {
        Some(self.id)
    }
}

impl<T: StagedType> Staged for VarUse<T> {
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        Value::from_raw(ctx.resolve_var::<T>(self.id))
    }

    fn as_var(&self, _: crate::iter::Internal) -> Option<usize> {
        Some(self.id)
    }
}

impl<T: StagedType> std::fmt::Debug for Var<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VarRef({})", self.id)
    }
}

// =============================================================================
// Const<T> - Typed constants
// =============================================================================

/// A compile-time constant that will be embedded in generated code.
///
/// `Const<T>` is Copy when `T::RuntimeValue` is Copy.
///
/// # Example
/// ```ignore
/// let five = Const::<i64>::new(5);
/// let ten = Const::<i64>::new(10);
/// ```
#[derive(Clone)]
pub struct Const<T: ConstantType> {
    value: T::RuntimeValue,
}

impl<T: ConstantType> Const<T> {
    /// Create a new constant value
    pub fn new(value: T::RuntimeValue) -> Self {
        Const { value }
    }
}

// Conditionally implement Copy when T and T::RuntimeValue are Copy
impl<T: ConstantType + Copy> Copy for Const<T> where T::RuntimeValue: Copy {}

impl<T: ConstantType> Staged for Const<T> {
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        Value::from_raw(T::codegen_constant(&self.value, ctx))
    }
}

// =============================================================================
// From implementations for ergonomic constant creation
// =============================================================================

impl From<i64> for Const<i64> {
    fn from(value: i64) -> Self {
        Const::new(value)
    }
}

impl From<u64> for Const<u64> {
    fn from(value: u64) -> Self {
        Const::new(value)
    }
}

impl From<i8> for Const<i8> {
    fn from(value: i8) -> Self {
        Const::new(value)
    }
}

impl From<u8> for Const<u8> {
    fn from(value: u8) -> Self {
        Const::new(value)
    }
}

impl From<i16> for Const<i16> {
    fn from(value: i16) -> Self {
        Const::new(value)
    }
}

impl From<u16> for Const<u16> {
    fn from(value: u16) -> Self {
        Const::new(value)
    }
}

impl From<i32> for Const<i32> {
    fn from(value: i32) -> Self {
        Const::new(value)
    }
}

impl From<u32> for Const<u32> {
    fn from(value: u32) -> Self {
        Const::new(value)
    }
}

impl From<f32> for Const<f32> {
    fn from(value: f32) -> Self {
        Const::new(value)
    }
}

impl From<f64> for Const<f64> {
    fn from(value: f64) -> Self {
        Const::new(value)
    }
}

impl From<bool> for Const<bool> {
    fn from(value: bool) -> Self {
        Const::new(value)
    }
}

impl From<()> for Const<()> {
    fn from(value: ()) -> Self {
        Const::new(value)
    }
}

// =============================================================================
// Boxing support: Enable dynamic dispatch when needed
// =============================================================================

/// Extension trait to enable boxing any Staged value for dynamic dispatch.
pub trait BoxableStaged: Staged {
    /// Box this staged value for dynamic dispatch
    fn boxed(self) -> Box<dyn DynStaged<Self::Out>>
    where
        Self: Sized + 'static,
        Self::Out: 'static,
    {
        Box::new(self)
    }
}

// Blanket implementation: all Staged types can be boxed
impl<T: Staged> BoxableStaged for T {}

// =============================================================================
// IntoStaged trait for ergonomic constant creation
// =============================================================================

/// Trait for values that can be converted into staged expressions.
///
/// This trait enables ergonomic APIs like `assign(var, 42i64)` instead of
/// `assign(var, Const::<i64>::new(42))`.
pub trait IntoStaged<T: StagedType> {
    /// The staged type this converts to
    type Staged: Staged<Out = T>;

    /// Convert into a staged expression
    fn into_staged(self) -> Self::Staged;
}

// Implement IntoStaged for primitives
impl IntoStaged<i64> for i64 {
    type Staged = Const<i64>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<u64> for u64 {
    type Staged = Const<u64>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<i128> for i128 {
    type Staged = Const<i128>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<u128> for u128 {
    type Staged = Const<u128>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<i8> for i8 {
    type Staged = Const<i8>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<u8> for u8 {
    type Staged = Const<u8>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<i16> for i16 {
    type Staged = Const<i16>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<u16> for u16 {
    type Staged = Const<u16>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<i32> for i32 {
    type Staged = Const<i32>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<u32> for u32 {
    type Staged = Const<u32>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<f32> for f32 {
    type Staged = Const<f32>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<f64> for f64 {
    type Staged = Const<f64>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<bool> for bool {
    type Staged = Const<bool>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

impl IntoStaged<()> for () {
    type Staged = Const<()>;
    fn into_staged(self) -> Self::Staged {
        Const::new(self)
    }
}

// Blanket impl for anything that's already Staged
impl<T, S> IntoStaged<T> for S
where
    T: StagedType,
    S: Staged<Out = T>,
{
    type Staged = S;
    fn into_staged(self) -> Self::Staged {
        self
    }
}

// =============================================================================
// Assign<V, EXPR> - Variable assignment (side effect, returns unit)
// =============================================================================

/// Assignment expression: assigns a value to a variable.
///
/// This is a side-effecting operation that returns `()`.
/// Use with tuples to chain multiple assignments or continue with other expressions.
///
/// # Example
/// ```ignore
/// let x = compiler.var::<i64>();
/// let expr = (assign(x, 5i64), x);  // assigns 5 to x, returns x
/// ```
#[derive(Clone)]
pub struct Assign<V, EXPR> {
    var: V,
    expr: EXPR,
}

impl<T, EXPR> Staged for Assign<Var<T>, EXPR>
where
    T: StagedType,
    EXPR: Staged<Out = T>,
{
    type Out = ();

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // Generate the value and bind it to the variable (shape-aware: a value held in
        // leaves updates one variable per leaf). `reuse` keeps a stable variable across
        // repeated assignments (e.g. in a loop).
        let value = self.expr.codegen(ctx);
        ctx.assign_var::<T>(self.var.id, Value::into_raw(value), true);

        // Return cached unit value
        Value::scalar(ctx.get_unit_value())
    }
}

/// Create an assignment expression
///
/// Accepts any value that implements `IntoStaged<T>`.
/// This allows ergonomic usage like `assign(var, 42i64)` instead of
/// `assign(var, Const::<i64>::new(42))`.
pub fn assign<T, E>(var: Var<T>, expr: E) -> Assign<Var<T>, E::Staged>
where
    T: StagedType,
    E: IntoStaged<T>,
{
    Assign {
        var,
        expr: expr.into_staged(),
    }
}

/// Create a unit constant
pub fn unit() -> Const<()> {
    Const::new(())
}

// =============================================================================
// InitVar<T, EXPR> - Variable initialization wrapper
// =============================================================================

#[cfg(test)]
mod neutral_ir_tests {
    //! The neutral layer checks every leaf against the operation using it, so an
    //! ill-typed value fails while compiling rather than reaching native code. Only the
    //! crate can build such a value: outside it, a `Value<T>` comes from a child's codegen.

    use super::*;
    use crate::{
        compiler::{Compiler, JitBackend},
        types::ScalarType,
    };

    #[derive(Clone)]
    struct MismatchedBackendAdd;

    impl Staged for MismatchedBackendAdd {
        type Out = i64;

        fn codegen(self, ctx: &mut CompilationContext) -> Value<i64> {
            let integer = ctx.iconst(ScalarType::I64, 1);
            let float = ctx.f64const(2.0);
            Value::scalar(ctx.iadd(integer, float))
        }
    }

    #[derive(Clone)]
    struct IntegerUsedAsPointer;

    impl Staged for IntegerUsedAsPointer {
        type Out = i64;

        fn codegen(self, ctx: &mut CompilationContext) -> Value<i64> {
            let integer = ctx.iconst(ScalarType::I64, 0);
            Value::scalar(ctx.load(ScalarType::I64, integer, 0))
        }
    }

    #[derive(Clone)]
    struct WrongDeclaredResult;

    impl Staged for WrongDeclaredResult {
        type Out = i64;

        fn codegen(self, ctx: &mut CompilationContext) -> Value<i64> {
            Value::scalar(ctx.f64const(1.0))
        }
    }

    #[allow(unused_mut)] // pushed to only with the llvm feature
    fn backends() -> Vec<JitBackend> {
        let mut backends = vec![JitBackend::Cranelift];
        #[cfg(feature = "llvm")]
        backends.push(JitBackend::Llvm);
        backends
    }

    fn rejected(expr: impl Staged + Clone) -> bool {
        backends().into_iter().all(|backend| {
            let expr = expr.clone();
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let _ = Compiler::new().with_backend(backend).compile(expr);
            }))
            .is_err()
        })
    }

    #[test]
    fn mismatched_operation_leaves_are_rejected() {
        assert!(
            rejected(MismatchedBackendAdd),
            "ill-typed iadd reached the backend"
        );
    }

    #[test]
    fn an_integer_used_as_a_pointer_is_rejected() {
        assert!(
            rejected(IntegerUsedAsPointer),
            "integer leaf reached a pointer-only operation"
        );
    }

    #[test]
    fn a_leaf_that_disagrees_with_its_staged_output_is_rejected() {
        assert!(
            rejected(WrongDeclaredResult),
            "ill-typed Staged result reached native code"
        );
    }
}
