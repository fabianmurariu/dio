//! Operation structs for numeric staged computations.

use std::marker::PhantomData;

use crate::{
    staged::{CompilationContext, Const, IntoStaged, RawValue, Staged, Value, Var},
    types::StagedType,
};

use super::{
    MathFn,
    traits::{Bits, FloatNum, Int, IntNum, Num, Ordered, Signed},
};

// =============================================================================
// Arithmetic Operations
// =============================================================================

/// Addition operation: takes two Staged values with same Out type, produces same type.
#[derive(Clone)]
pub struct Add<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Add<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Num,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_add(
            Value::into_raw(lv),
            Value::into_raw(rv),
            ctx,
        ))
    }
}

/// Subtraction operation.
#[derive(Clone)]
pub struct Sub<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Sub<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Num,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_sub(
            Value::into_raw(lv),
            Value::into_raw(rv),
            ctx,
        ))
    }
}

/// Multiplication operation.
#[derive(Clone)]
pub struct Mul<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Mul<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Num,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_mul(
            Value::into_raw(lv),
            Value::into_raw(rv),
            ctx,
        ))
    }
}

/// The high half of a multiplication: the bits above the type's width of the full
/// product, by the type's signedness (Rust's `widening_mul`, its second half).
#[derive(Clone)]
pub struct MulHigh<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for MulHigh<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: IntNum,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx).leaf();
        let rv = self.right.codegen(ctx).leaf();
        Value::scalar(if T::SIGNED {
            ctx.smulhi(lv, rv)
        } else {
            ctx.umulhi(lv, rv)
        })
    }
}

/// Division operation.
#[derive(Clone)]
pub struct Div<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Div<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Num,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_div(
            Value::into_raw(lv),
            Value::into_raw(rv),
            ctx,
        ))
    }
}

/// Remainder (modulo) operation. Only integers support this.
#[derive(Clone)]
pub struct Rem<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Rem<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: IntNum,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_rem(
            Value::into_raw(lv),
            Value::into_raw(rv),
            ctx,
        ))
    }
}

// =============================================================================
// Bit Operations — integers, and `bool` (logical and/or/xor)
// =============================================================================

/// Bitwise AND operation; logical AND on `bool`.
#[derive(Clone)]
pub struct BitAnd<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for BitAnd<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Bits,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::scalar(ctx.band(lv.leaf(), rv.leaf()))
    }
}

/// Bitwise OR operation; logical OR on `bool`.
#[derive(Clone)]
pub struct BitOr<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for BitOr<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Bits,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::scalar(ctx.bor(lv.leaf(), rv.leaf()))
    }
}

/// Bitwise XOR operation; logical XOR (`!=`) on `bool`.
#[derive(Clone)]
pub struct BitXor<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for BitXor<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Bits,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::scalar(ctx.bxor(lv.leaf(), rv.leaf()))
    }
}

/// Left shift operation.
#[derive(Clone)]
pub struct Shl<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Shl<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Int,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_shl(
            Value::into_raw(lv),
            Value::into_raw(rv),
            ctx,
        ))
    }
}

/// Right shift operation.
#[derive(Clone)]
pub struct Shr<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Shr<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Int,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_shr(
            Value::into_raw(lv),
            Value::into_raw(rv),
            ctx,
        ))
    }
}

/// The unary bit operations of [`BitOp`], each as Rust's integer method of that name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitOpKind {
    /// Trailing zero bits; the bit width for zero.
    TrailingZeros,
    /// Leading zero bits; the bit width for zero.
    LeadingZeros,
    /// One bits.
    CountOnes,
    /// The bytes in reverse order; the value itself for an 8-bit integer.
    SwapBytes,
}

/// A unary bit operation on an integer of any width, its result of the same type.
#[derive(Clone, Copy)]
pub struct BitOp<E> {
    expr: E,
    kind: BitOpKind,
}

impl<E, T> Staged for BitOp<E>
where
    E: Staged<Out = T>,
    T: Int,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let value = self.expr.codegen(ctx).leaf();
        Value::scalar(match self.kind {
            BitOpKind::TrailingZeros => ctx.ctz(value),
            BitOpKind::LeadingZeros => ctx.clz(value),
            BitOpKind::CountOnes => ctx.popcnt(value),
            BitOpKind::SwapBytes if T::size_of() == 1 => value,
            BitOpKind::SwapBytes => ctx.bswap(value),
        })
    }
}

fn bit_op<T: Int, E: IntoStaged<T>>(expr: E, kind: BitOpKind) -> BitOp<E::Staged> {
    BitOp {
        expr: expr.into_staged(),
        kind,
    }
}

/// Count of trailing zero bits, as `trailing_zeros`: the bit width for zero.
pub fn trailing_zeros<T: Int, E: IntoStaged<T>>(expr: E) -> BitOp<E::Staged> {
    bit_op(expr, BitOpKind::TrailingZeros)
}

/// Count of leading zero bits, as `leading_zeros`: the bit width for zero.
pub fn leading_zeros<T: Int, E: IntoStaged<T>>(expr: E) -> BitOp<E::Staged> {
    bit_op(expr, BitOpKind::LeadingZeros)
}

/// Count of one bits, as `count_ones`.
pub fn count_ones<T: Int, E: IntoStaged<T>>(expr: E) -> BitOp<E::Staged> {
    bit_op(expr, BitOpKind::CountOnes)
}

/// The bytes in reverse order, as `swap_bytes`: a little-endian load read big-endian.
pub fn swap_bytes<T: Int, E: IntoStaged<T>>(expr: E) -> BitOp<E::Staged> {
    bit_op(expr, BitOpKind::SwapBytes)
}

/// An `i128` from a high `i64` and a low `u64`: `(hi << 64) | lo`. Its signed order is
/// the order of `(hi, lo)`, so a two-part key compares as one integer.
#[derive(Clone, Copy)]
pub struct PackI128<H, L> {
    hi: H,
    lo: L,
}

impl<H, L> Staged for PackI128<H, L>
where
    H: Staged<Out = i64>,
    L: Staged<Out = u64>,
{
    type Out = i128;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let hi = self.hi.codegen(ctx).leaf();
        let lo = self.lo.codegen(ctx).leaf();
        Value::scalar(ctx.iconcat(lo, hi))
    }
}

/// Build a staged [`PackI128`].
pub fn pack_i128<H, L>(hi: H, lo: L) -> PackI128<H::Staged, L::Staged>
where
    H: IntoStaged<i64>,
    L: IntoStaged<u64>,
{
    PackI128 {
        hi: hi.into_staged(),
        lo: lo.into_staged(),
    }
}

/// The halves of an `i128` packed by [`pack_i128`]: the signed high `i64`, or the low
/// `u64`.
#[derive(Clone, Copy)]
pub struct UnpackI128<E, T> {
    packed: E,
    _half: PhantomData<T>,
}

impl<E: Staged<Out = i128>> Staged for UnpackI128<E, i64> {
    type Out = i64;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let packed = self.packed.codegen(ctx).leaf();
        let shift = ctx.iconst(crate::types::ScalarType::I128, 64);
        let hi = ctx.sshr(packed, shift);
        Value::scalar(ctx.ireduce(crate::types::ScalarType::I64, hi))
    }
}

impl<E: Staged<Out = i128>> Staged for UnpackI128<E, u64> {
    type Out = u64;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let packed = self.packed.codegen(ctx).leaf();
        Value::scalar(ctx.ireduce(crate::types::ScalarType::I64, packed))
    }
}

/// The high `i64` of an `i128` from [`pack_i128`].
pub fn i128_hi<E: IntoStaged<i128>>(packed: E) -> UnpackI128<E::Staged, i64> {
    UnpackI128 {
        packed: packed.into_staged(),
        _half: PhantomData,
    }
}

/// The low `u64` of an `i128` from [`pack_i128`].
pub fn i128_lo<E: IntoStaged<i128>>(packed: E) -> UnpackI128<E::Staged, u64> {
    UnpackI128 {
        packed: packed.into_staged(),
        _half: PhantomData,
    }
}

/// Integer cast between any two widths, `i128`/`u128` included, with Rust-like
/// truncation on narrowing and signedness-aware extension on widening.
pub struct IntCast<E, TO> {
    expr: E,
    _to: PhantomData<TO>,
}

impl<E: Clone, TO> Clone for IntCast<E, TO> {
    fn clone(&self) -> Self {
        Self {
            expr: self.expr.clone(),
            _to: PhantomData,
        }
    }
}

impl<E: Copy, TO> Copy for IntCast<E, TO> {}

impl<E, FROM, TO> Staged for IntCast<E, TO>
where
    E: Staged<Out = FROM>,
    FROM: Int,
    TO: Int,
{
    type Out = TO;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let value = self.expr.codegen(ctx);
        let from_bits = FROM::size_of() * 8;
        let to_bits = TO::size_of() * 8;
        let to_ty = TO::scalar_type();

        match from_bits.cmp(&to_bits) {
            // Same width: the bits are the value at either type.
            std::cmp::Ordering::Equal => value.retype(),
            std::cmp::Ordering::Less if FROM::SIGNED => {
                Value::scalar(ctx.sextend(to_ty, value.leaf()))
            }
            std::cmp::Ordering::Less => Value::scalar(ctx.uextend(to_ty, value.leaf())),
            std::cmp::Ordering::Greater => Value::scalar(ctx.ireduce(to_ty, value.leaf())),
        }
    }
}

/// Convert an integer to a floating-point value (e.g. `i64 -> f64`).
pub struct IntToFloat<E, TO> {
    expr: E,
    _to: PhantomData<TO>,
}

impl<E: Clone, TO> Clone for IntToFloat<E, TO> {
    fn clone(&self) -> Self {
        Self {
            expr: self.expr.clone(),
            _to: PhantomData,
        }
    }
}

impl<E: Copy, TO> Copy for IntToFloat<E, TO> {}

impl<E, FROM, TO> Staged for IntToFloat<E, TO>
where
    E: Staged<Out = FROM>,
    FROM: IntNum,
    TO: FloatNum,
{
    type Out = TO;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let value = self.expr.codegen(ctx);
        let to_ty = TO::scalar_type();
        if FROM::SIGNED {
            Value::scalar(ctx.fcvt_from_sint(to_ty, value.leaf()))
        } else {
            Value::scalar(ctx.fcvt_from_uint(to_ty, value.leaf()))
        }
    }
}

// =============================================================================
// Comparison Operations (produce bool)
// =============================================================================

/// Less-than comparison.
#[derive(Clone)]
pub struct Lt<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Lt<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Ordered,
{
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_lt(Value::into_raw(lv), Value::into_raw(rv), ctx))
    }
}

/// Greater-than comparison.
#[derive(Clone)]
pub struct Gt<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Gt<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Ordered,
{
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_gt(Value::into_raw(lv), Value::into_raw(rv), ctx))
    }
}

/// Equality comparison.
#[derive(Clone)]
pub struct Eq<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Eq<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Ordered,
{
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_eq(Value::into_raw(lv), Value::into_raw(rv), ctx))
    }
}

/// Not-equal comparison.
///
/// For floats this is the **unordered** `!=` — the exact negation of [`Eq`], so
/// `NaN != NaN` is true, matching Rust.
#[derive(Clone)]
pub struct Ne<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Ne<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Ordered,
{
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_ne(Value::into_raw(lv), Value::into_raw(rv), ctx))
    }
}

/// Less-than-or-equal comparison (ordered for floats: false if either is NaN).
#[derive(Clone)]
pub struct Le<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Le<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Ordered,
{
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_le(Value::into_raw(lv), Value::into_raw(rv), ctx))
    }
}

/// Greater-than-or-equal comparison (ordered for floats: false if either is NaN).
#[derive(Clone)]
pub struct Ge<L, R> {
    left: L,
    right: R,
}

impl<L, R, T> Staged for Ge<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: Ordered,
{
    type Out = bool;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let lv = self.left.codegen(ctx);
        let rv = self.right.codegen(ctx);
        Value::from_raw(T::codegen_ge(Value::into_raw(lv), Value::into_raw(rv), ctx))
    }
}

// =============================================================================
// Helper Functions for Ergonomics
// =============================================================================

/// Build a staged addition. Accepts any `IntoStaged<T>` where `T: Num`.
pub fn add<T, L, R>(left: L, right: R) -> Add<L::Staged, R::Staged>
where
    T: Num,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Add {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged subtraction.
pub fn sub<T, L, R>(left: L, right: R) -> Sub<L::Staged, R::Staged>
where
    T: Num,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Sub {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged multiplication.
pub fn mul<T, L, R>(left: L, right: R) -> Mul<L::Staged, R::Staged>
where
    T: Num,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Mul {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build the high half of a staged multiplication: `((left as 2W) * (right as 2W)) >> W`
/// for a `W`-bit integer type, signed or unsigned as the type is.
pub fn mul_high<T, L, R>(left: L, right: R) -> MulHigh<L::Staged, R::Staged>
where
    T: IntNum,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    MulHigh {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged division.
pub fn div<T, L, R>(left: L, right: R) -> Div<L::Staged, R::Staged>
where
    T: Num,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Div {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged remainder (modulo). Only integers support this.
pub fn rem<T, L, R>(left: L, right: R) -> Rem<L::Staged, R::Staged>
where
    T: IntNum,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Rem {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged bitwise AND (logical AND on `bool`).
pub fn bitand<T, L, R>(left: L, right: R) -> BitAnd<L::Staged, R::Staged>
where
    T: Bits,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    BitAnd {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged bitwise OR (logical OR on `bool`).
pub fn bitor<T, L, R>(left: L, right: R) -> BitOr<L::Staged, R::Staged>
where
    T: Bits,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    BitOr {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged bitwise XOR (logical XOR on `bool`).
pub fn bitxor<T, L, R>(left: L, right: R) -> BitXor<L::Staged, R::Staged>
where
    T: Bits,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    BitXor {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged left shift.
pub fn shl<T, L, R>(left: L, right: R) -> Shl<L::Staged, R::Staged>
where
    T: Int,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Shl {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged right shift.
pub fn shr<T, L, R>(left: L, right: R) -> Shr<L::Staged, R::Staged>
where
    T: Int,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Shr {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged integer cast.
pub fn int_cast<TO, FROM, E>(expr: E) -> IntCast<E::Staged, TO>
where
    TO: Int,
    FROM: Int,
    E: IntoStaged<FROM>,
{
    IntCast {
        expr: expr.into_staged(),
        _to: PhantomData,
    }
}

/// A `bool` as an int: 1 for `true`, 0 for `false`. See [`bool_to_int`].
pub struct BoolToInt<E, TO> {
    expr: E,
    _to: PhantomData<TO>,
}

impl<E: Clone, TO> Clone for BoolToInt<E, TO> {
    fn clone(&self) -> Self {
        Self {
            expr: self.expr.clone(),
            _to: PhantomData,
        }
    }
}

impl<E: Copy, TO> Copy for BoolToInt<E, TO> {}

impl<E, TO> Staged for BoolToInt<E, TO>
where
    E: Staged<Out = bool>,
    TO: Int,
{
    type Out = TO;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let value = self.expr.codegen(ctx).leaf();
        Value::scalar(ctx.bool_to_int(TO::scalar_type(), value))
    }
}

/// `expr` as the int `TO`: 1 for `true`, 0 for `false`.
pub fn bool_to_int<TO, E>(expr: E) -> BoolToInt<E::Staged, TO>
where
    TO: Int,
    E: IntoStaged<bool>,
{
    BoolToInt {
        expr: expr.into_staged(),
        _to: PhantomData,
    }
}

/// Reinterpret the bits of a value as another same-sized type — e.g. `f64` ↔ `u64`.
/// No value conversion, just a type change (Cranelift `bitcast` when the register
/// class differs, otherwise a no-op). Used to key a `Float64` GROUP BY on its `u64`
/// bits, reusing the integer hash table.
pub struct Bitcast<E, TO> {
    expr: E,
    _to: PhantomData<TO>,
}

impl<E, FROM, TO> Staged for Bitcast<E, TO>
where
    E: Staged<Out = FROM>,
    FROM: StagedType,
    TO: StagedType,
{
    type Out = TO;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        assert_eq!(
            FROM::size_of(),
            TO::size_of(),
            "bitcast between different-sized types",
        );
        let value = self.expr.codegen(ctx);
        if FROM::scalar_type() == TO::scalar_type() {
            // A bitcast between same-sized types of one scalar type: the same bits.
            value.retype()
        } else {
            Value::scalar(ctx.bitcast(TO::scalar_type(), value.leaf()))
        }
    }
}

/// Reinterpret `expr`'s bits as `TO` (a same-sized type). See [`Bitcast`].
pub fn bitcast<TO, FROM, E>(expr: E) -> Bitcast<E::Staged, TO>
where
    TO: StagedType,
    FROM: StagedType,
    E: IntoStaged<FROM>,
{
    Bitcast {
        expr: expr.into_staged(),
        _to: PhantomData,
    }
}

/// Widen a float to a wider float type (`f32 -> f64`), exactly.
pub struct FloatPromote<E, TO> {
    expr: E,
    _to: PhantomData<TO>,
}

impl<E: Clone, TO> Clone for FloatPromote<E, TO> {
    fn clone(&self) -> Self {
        Self {
            expr: self.expr.clone(),
            _to: PhantomData,
        }
    }
}

impl<E: Copy, TO> Copy for FloatPromote<E, TO> {}

impl<E, FROM, TO> Staged for FloatPromote<E, TO>
where
    E: Staged<Out = FROM>,
    FROM: FloatNum,
    TO: FloatNum,
{
    type Out = TO;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let value = self.expr.codegen(ctx);
        Value::scalar(ctx.fpromote(TO::scalar_type(), value.leaf()))
    }
}

/// Build a staged float widening (`float_promote::<f64, f32, _>(x)`). Compiling the
/// function panics unless `TO` is wider than `FROM`; the types are parameters so a
/// caller generic over the target float can widen to it.
pub fn float_promote<TO, FROM, E>(expr: E) -> FloatPromote<E::Staged, TO>
where
    TO: FloatNum,
    FROM: FloatNum,
    E: IntoStaged<FROM>,
{
    FloatPromote {
        expr: expr.into_staged(),
        _to: PhantomData,
    }
}

/// Build a staged integer-to-float conversion (e.g. `int_to_float::<f64, i64, _>(x)`).
pub fn int_to_float<TO, FROM, E>(expr: E) -> IntToFloat<E::Staged, TO>
where
    TO: FloatNum,
    FROM: IntNum,
    E: IntoStaged<FROM>,
{
    IntToFloat {
        expr: expr.into_staged(),
        _to: PhantomData,
    }
}

/// Build a staged less-than comparison.
pub fn lt<T, L, R>(left: L, right: R) -> Lt<L::Staged, R::Staged>
where
    T: Ordered,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Lt {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged greater-than comparison.
pub fn gt<T, L, R>(left: L, right: R) -> Gt<L::Staged, R::Staged>
where
    T: Ordered,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Gt {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged equality comparison.
pub fn eq<T, L, R>(left: L, right: R) -> Eq<L::Staged, R::Staged>
where
    T: Ordered,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Eq {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged not-equal comparison.
///
/// On floats this is unordered — `ne(NaN, NaN)` is true — so it is exactly
/// `!eq(..)` rather than an ordered comparison.
pub fn ne<T, L, R>(left: L, right: R) -> Ne<L::Staged, R::Staged>
where
    T: Ordered,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Ne {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged less-than-or-equal comparison.
///
/// Ordered on floats, so this is **not** `!gt(..)`: both are false when an
/// operand is NaN.
pub fn le<T, L, R>(left: L, right: R) -> Le<L::Staged, R::Staged>
where
    T: Ordered,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Le {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

/// Build a staged greater-than-or-equal comparison. Ordered on floats; see
/// [`le`].
pub fn ge<T, L, R>(left: L, right: R) -> Ge<L::Staged, R::Staged>
where
    T: Ordered,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
{
    Ge {
        left: left.into_staged(),
        right: right.into_staged(),
    }
}

// =============================================================================
// Conditional Select Operation (branchless)
// =============================================================================

/// Select: branchless `if condition { if_true } else { if_false }`.
#[derive(Clone)]
pub struct Select<C, T, F> {
    condition: C,
    if_true: T,
    if_false: F,
}

impl<C, T, F, Out> Staged for Select<C, T, F>
where
    C: Staged<Out = bool>,
    T: Staged<Out = Out>,
    F: Staged<Out = Out>,
    Out: StagedType,
{
    type Out = Out;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let cond = self.condition.codegen(ctx).leaf();
        let true_val = self.if_true.codegen(ctx);
        let false_val = self.if_false.codegen(ctx);
        match (true_val.into_raw(), false_val.into_raw()) {
            (RawValue::Scalar(a), RawValue::Scalar(b)) => Value::scalar(ctx.select(cond, a, b)),
            (a, b) => {
                let leaves: Vec<_> = a
                    .all_leaves()
                    .iter()
                    .zip(b.all_leaves())
                    .map(|(&a, &b)| ctx.select(cond, a, b))
                    .collect();
                Value::leaves(&leaves)
            }
        }
    }
}

pub fn select<C, T, F, Out>(
    condition: C,
    if_true: T,
    if_false: F,
) -> Select<C::Staged, T::Staged, F::Staged>
where
    C: IntoStaged<bool>,
    T: IntoStaged<Out>,
    F: IntoStaged<Out>,
    Out: StagedType,
{
    Select {
        condition: condition.into_staged(),
        if_true: if_true.into_staged(),
        if_false: if_false.into_staged(),
    }
}

/// Branchless minimum.
#[allow(clippy::type_complexity)]
pub fn min<T, L, R>(left: L, right: R) -> Select<Lt<L::Staged, R::Staged>, L::Staged, R::Staged>
where
    T: Ordered,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
    L::Staged: Clone,
    R::Staged: Clone,
{
    let left_s = left.into_staged();
    let right_s = right.into_staged();
    Select {
        condition: Lt {
            left: left_s.clone(),
            right: right_s.clone(),
        },
        if_true: left_s,
        if_false: right_s,
    }
}

/// Branchless maximum.
#[allow(clippy::type_complexity)]
pub fn max<T, L, R>(left: L, right: R) -> Select<Gt<L::Staged, R::Staged>, L::Staged, R::Staged>
where
    T: Ordered,
    L: IntoStaged<T>,
    R: IntoStaged<T>,
    L::Staged: Clone,
    R::Staged: Clone,
{
    let left_s = left.into_staged();
    let right_s = right.into_staged();
    Select {
        condition: Gt {
            left: left_s.clone(),
            right: right_s.clone(),
        },
        if_true: left_s,
        if_false: right_s,
    }
}

// =============================================================================
// std::ops integration — let users write `x + y`, `var % 2`, etc.
//
// We impl each of {Add, Sub, Mul, Div, Rem} for the staged carriers (Var<T>,
// Const<T>, and each op struct). The macro keeps the boilerplate to a single
// line per carrier.
// =============================================================================

/// Impls `core::ops::{Add, Sub, Mul, Div}` (requires `Num`) for the given type
/// pattern. The type must implement `Staged<Out = T>` for some `T: Num`.
macro_rules! impl_num_ops_for {
    ([$($gen:tt)*] $self:ty) => {
        impl<$($gen)*, __Out, __R> ::core::ops::Add<__R> for $self
        where
            $self: Staged<Out = __Out> + 'static,
            __Out: Num + 'static,
            __R: IntoStaged<__Out>,
            __R::Staged: 'static,
        {
            type Output = Add<Self, __R::Staged>;
            fn add(self, rhs: __R) -> Self::Output {
                add::<__Out, _, _>(self, rhs)
            }
        }

        impl<$($gen)*, __Out, __R> ::core::ops::Sub<__R> for $self
        where
            $self: Staged<Out = __Out> + 'static,
            __Out: Num + 'static,
            __R: IntoStaged<__Out>,
            __R::Staged: 'static,
        {
            type Output = Sub<Self, __R::Staged>;
            fn sub(self, rhs: __R) -> Self::Output {
                sub::<__Out, _, _>(self, rhs)
            }
        }

        impl<$($gen)*, __Out, __R> ::core::ops::Mul<__R> for $self
        where
            $self: Staged<Out = __Out> + 'static,
            __Out: Num + 'static,
            __R: IntoStaged<__Out>,
            __R::Staged: 'static,
        {
            type Output = Mul<Self, __R::Staged>;
            fn mul(self, rhs: __R) -> Self::Output {
                mul::<__Out, _, _>(self, rhs)
            }
        }

        impl<$($gen)*, __Out, __R> ::core::ops::Div<__R> for $self
        where
            $self: Staged<Out = __Out> + 'static,
            __Out: Num + 'static,
            __R: IntoStaged<__Out>,
            __R::Staged: 'static,
        {
            type Output = Div<Self, __R::Staged>;
            fn div(self, rhs: __R) -> Self::Output {
                div::<__Out, _, _>(self, rhs)
            }
        }
    };
}

/// Impls `core::ops::Rem` (requires `IntNum`) for the given type pattern.
macro_rules! impl_rem_op_for {
    ([$($gen:tt)*] $self:ty) => {
        impl<$($gen)*, __Out, __R> ::core::ops::Rem<__R> for $self
        where
            $self: Staged<Out = __Out> + 'static,
            __Out: IntNum + 'static,
            __R: IntoStaged<__Out>,
            __R::Staged: 'static,
        {
            type Output = Rem<Self, __R::Staged>;
            fn rem(self, rhs: __R) -> Self::Output {
                rem::<__Out, _, _>(self, rhs)
            }
        }
    };
}

/// Impls `core::ops::{BitAnd, BitOr, BitXor, Shl, Shr, Not}` for the given
/// staged carrier. Operands must have the same staged type: `& | ^` need
/// [`Bits`] (integers or `bool`), shifts need an integer, and `!` is logical
/// negation of a `bool`.
macro_rules! impl_bit_ops_for {
    ([$($gen:tt)*] $self:ty) => {
        impl<$($gen)*, __Out, __R> ::core::ops::BitAnd<__R> for $self
        where
            $self: Staged<Out = __Out> + 'static,
            __Out: Bits + 'static,
            __R: IntoStaged<__Out>,
            __R::Staged: 'static,
        {
            type Output = BitAnd<Self, __R::Staged>;
            fn bitand(self, rhs: __R) -> Self::Output {
                bitand::<__Out, _, _>(self, rhs)
            }
        }

        impl<$($gen)*, __Out, __R> ::core::ops::BitOr<__R> for $self
        where
            $self: Staged<Out = __Out> + 'static,
            __Out: Bits + 'static,
            __R: IntoStaged<__Out>,
            __R::Staged: 'static,
        {
            type Output = BitOr<Self, __R::Staged>;
            fn bitor(self, rhs: __R) -> Self::Output {
                bitor::<__Out, _, _>(self, rhs)
            }
        }

        impl<$($gen)*, __Out, __R> ::core::ops::BitXor<__R> for $self
        where
            $self: Staged<Out = __Out> + 'static,
            __Out: Bits + 'static,
            __R: IntoStaged<__Out>,
            __R::Staged: 'static,
        {
            type Output = BitXor<Self, __R::Staged>;
            fn bitxor(self, rhs: __R) -> Self::Output {
                bitxor::<__Out, _, _>(self, rhs)
            }
        }

        impl<$($gen)*, __Out, __R> ::core::ops::Shl<__R> for $self
        where
            $self: Staged<Out = __Out> + 'static,
            __Out: Int + 'static,
            __R: IntoStaged<__Out>,
            __R::Staged: 'static,
        {
            type Output = Shl<Self, __R::Staged>;
            fn shl(self, rhs: __R) -> Self::Output {
                shl::<__Out, _, _>(self, rhs)
            }
        }

        impl<$($gen)*, __Out, __R> ::core::ops::Shr<__R> for $self
        where
            $self: Staged<Out = __Out> + 'static,
            __Out: Int + 'static,
            __R: IntoStaged<__Out>,
            __R::Staged: 'static,
        {
            type Output = Shr<Self, __R::Staged>;
            fn shr(self, rhs: __R) -> Self::Output {
                shr::<__Out, _, _>(self, rhs)
            }
        }

        impl<$($gen)*> ::core::ops::Not for $self
        where
            $self: Staged<Out = bool> + 'static,
        {
            type Output = crate::control::Not<Self>;
            fn not(self) -> Self::Output {
                crate::control::not(self)
            }
        }
    };
}

// Carriers: Var<T>, Const<T>, and the op structs themselves.
impl_num_ops_for!([T: StagedType] Var<T>);
impl_rem_op_for!([T: StagedType] Var<T>);
impl_num_ops_for!([T: StagedType] crate::index::Fixed<T>);
impl_rem_op_for!([T: StagedType] crate::index::Fixed<T>);
impl_bit_ops_for!([T: StagedType] Var<T>);
impl_bit_ops_for!([T: StagedType] crate::index::Fixed<T>);

impl_num_ops_for!([T: crate::types::ConstantType] Const<T>);
impl_rem_op_for!([T: crate::types::ConstantType] Const<T>);
impl_bit_ops_for!([T: crate::types::ConstantType] Const<T>);

impl_num_ops_for!([L, R] Add<L, R>);
impl_rem_op_for!([L, R] Add<L, R>);
impl_bit_ops_for!([L, R] Add<L, R>);

impl_num_ops_for!([L, R] Sub<L, R>);
impl_rem_op_for!([L, R] Sub<L, R>);
impl_bit_ops_for!([L, R] Sub<L, R>);

impl_num_ops_for!([L, R] Mul<L, R>);
impl_rem_op_for!([L, R] Mul<L, R>);
impl_bit_ops_for!([L, R] Mul<L, R>);

impl_num_ops_for!([L, R] MulHigh<L, R>);
impl_rem_op_for!([L, R] MulHigh<L, R>);
impl_bit_ops_for!([L, R] MulHigh<L, R>);
impl_num_ops_for!([L, R] Div<L, R>);
impl_rem_op_for!([L, R] Div<L, R>);
impl_bit_ops_for!([L, R] Div<L, R>);

impl_num_ops_for!([L, R] Rem<L, R>);
impl_rem_op_for!([L, R] Rem<L, R>);
impl_bit_ops_for!([L, R] Rem<L, R>);

impl_num_ops_for!([L, R] BitAnd<L, R>);
impl_rem_op_for!([L, R] BitAnd<L, R>);
impl_bit_ops_for!([L, R] BitAnd<L, R>);

impl_num_ops_for!([L, R] BitOr<L, R>);
impl_rem_op_for!([L, R] BitOr<L, R>);
impl_bit_ops_for!([L, R] BitOr<L, R>);

impl_num_ops_for!([L, R] BitXor<L, R>);
impl_rem_op_for!([L, R] BitXor<L, R>);
impl_bit_ops_for!([L, R] BitXor<L, R>);

impl_num_ops_for!([L, R] Shl<L, R>);
impl_rem_op_for!([L, R] Shl<L, R>);
impl_bit_ops_for!([L, R] Shl<L, R>);

impl_num_ops_for!([L, R] Shr<L, R>);
impl_rem_op_for!([L, R] Shr<L, R>);
impl_bit_ops_for!([L, R] Shr<L, R>);

impl_num_ops_for!([E] BitOp<E>);
impl_rem_op_for!([E] BitOp<E>);
impl_bit_ops_for!([E] BitOp<E>);

impl_num_ops_for!([E, TO] IntCast<E, TO>);
impl_rem_op_for!([E, TO] IntCast<E, TO>);
impl_bit_ops_for!([E, TO] IntCast<E, TO>);

// Conditional select carries through operators too.
impl_num_ops_for!([C, T, F] Select<C, T, F>);
impl_rem_op_for!([C, T, F] Select<C, T, F>);
impl_bit_ops_for!([C, T, F] Select<C, T, F>);

// Boolean-producing carriers: comparisons and `!` compose with `& | ^ !`.
impl_bit_ops_for!([L, R] Lt<L, R>);
impl_bit_ops_for!([L, R] Gt<L, R>);
impl_bit_ops_for!([L, R] Eq<L, R>);
impl_bit_ops_for!([L, R] Ne<L, R>);
impl_bit_ops_for!([L, R] Le<L, R>);
impl_bit_ops_for!([L, R] Ge<L, R>);
impl_bit_ops_for!([C] crate::control::Not<C>);

// Slice access carriers (length, element reads). The carriers are now unified
// across immutable and mutable slices, so one impl each covers both.
impl_num_ops_for!([S] crate::slice::SliceLen<S>);
impl_rem_op_for!([S] crate::slice::SliceLen<S>);
impl_bit_ops_for!([S] crate::slice::SliceLen<S>);

impl_num_ops_for!([S, I] crate::slice::SliceGetUnchecked<S, I>);
impl_rem_op_for!([S, I] crate::slice::SliceGetUnchecked<S, I>);
impl_bit_ops_for!([S, I] crate::slice::SliceGetUnchecked<S, I>);

// Reference-load carriers.
impl_num_ops_for!([P] crate::refer::LoadRef<P>);
impl_rem_op_for!([P] crate::refer::LoadRef<P>);
impl_bit_ops_for!([P] crate::refer::LoadRef<P>);

impl_num_ops_for!([P] crate::refer::LoadMutRef<P>);
impl_rem_op_for!([P] crate::refer::LoadMutRef<P>);
impl_bit_ops_for!([P] crate::refer::LoadMutRef<P>);

impl_num_ops_for!([P, I] crate::refer::ArrayIndex<P, I>);
impl_rem_op_for!([P, I] crate::refer::ArrayIndex<P, I>);
impl_bit_ops_for!([P, I] crate::refer::ArrayIndex<P, I>);

// Struct field accessors.
impl_num_ops_for!([P, F] crate::r#struct::LoadField<P, F>);
impl_rem_op_for!([P, F] crate::r#struct::LoadField<P, F>);
impl_bit_ops_for!([P, F] crate::r#struct::LoadField<P, F>);

impl_num_ops_for!([P, F] crate::r#struct::FieldPath<P, F>);
impl_rem_op_for!([P, F] crate::r#struct::FieldPath<P, F>);
impl_bit_ops_for!([P, F] crate::r#struct::FieldPath<P, F>);

/// The float functions of [`FloatNum`], each as Rust's method of that name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatFnKind {
    /// Correctly rounded: one instruction on every backend.
    Sqrt,
    Ln,
    Exp,
}

/// A float function of a float, its result of the same type.
#[derive(Clone, Copy)]
pub struct FloatFn<E> {
    expr: E,
    kind: FloatFnKind,
}

impl<E, T> Staged for FloatFn<E>
where
    E: Staged<Out = T>,
    T: FloatNum,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let value = self.expr.codegen(ctx).leaf();
        Value::scalar(match self.kind {
            FloatFnKind::Sqrt => ctx.sqrt(value),
            FloatFnKind::Ln => ctx.math(MathFn::Ln, &[value]),
            FloatFnKind::Exp => ctx.math(MathFn::Exp, &[value]),
        })
    }
}

fn float_fn<T: FloatNum, E: IntoStaged<T>>(expr: E, kind: FloatFnKind) -> FloatFn<E::Staged> {
    FloatFn {
        expr: expr.into_staged(),
        kind,
    }
}

/// The square root, as `sqrt`.
pub fn sqrt<T: FloatNum, E: IntoStaged<T>>(expr: E) -> FloatFn<E::Staged> {
    float_fn(expr, FloatFnKind::Sqrt)
}

/// The natural logarithm, as `ln`.
pub fn ln<T: FloatNum, E: IntoStaged<T>>(expr: E) -> FloatFn<E::Staged> {
    float_fn(expr, FloatFnKind::Ln)
}

/// `e` to the power of `expr`, as `exp`.
pub fn exp<T: FloatNum, E: IntoStaged<T>>(expr: E) -> FloatFn<E::Staged> {
    float_fn(expr, FloatFnKind::Exp)
}

/// `base` to the power of `exponent`, as `powf`.
#[derive(Clone, Copy)]
pub struct Powf<L, R> {
    base: L,
    exponent: R,
}

impl<L, R, T> Staged for Powf<L, R>
where
    L: Staged<Out = T>,
    R: Staged<Out = T>,
    T: FloatNum,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let base = self.base.codegen(ctx).leaf();
        let exponent = self.exponent.codegen(ctx).leaf();
        Value::scalar(ctx.math(MathFn::Pow, &[base, exponent]))
    }
}

/// `base` to the power of `exponent`, as `powf`.
pub fn powf<T: FloatNum, L: IntoStaged<T>, R: IntoStaged<T>>(
    base: L,
    exponent: R,
) -> Powf<L::Staged, R::Staged> {
    Powf {
        base: base.into_staged(),
        exponent: exponent.into_staged(),
    }
}

/// The absolute value of a signed number, as `wrapping_abs` for an int and `abs` for a
/// float.
#[derive(Clone, Copy)]
pub struct Abs<E> {
    expr: E,
}

impl<E, T> Staged for Abs<E>
where
    E: Staged<Out = T>,
    T: Signed,
{
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let value = self.expr.codegen(ctx);
        Value::from_raw(T::codegen_abs(Value::into_raw(value), ctx))
    }
}

/// The absolute value, as `wrapping_abs` for an int and `abs` for a float.
pub fn abs<T: Signed, E: IntoStaged<T>>(expr: E) -> Abs<E::Staged> {
    Abs {
        expr: expr.into_staged(),
    }
}
