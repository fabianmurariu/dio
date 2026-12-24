//! Numerical operations for staged computations.
//!
//! This module provides:
//! - Numeric traits: [`Ordered`] (comparisons), [`Num`], [`Int`] (the integers of
//!   every width: shifts, bit counts), [`IntNum`] (adds rem), [`Signed`] (abs),
//!   [`FloatNum`] (sqrt, ln, exp, powf).
//! - Operation structs: `Add`, `Sub`, `Mul`, `Div`, `Rem`, `Lt`, `Gt`, `Eq`,
//!   `Select`.
//! - Helper functions for ergonomic expression building.
//! - `std::ops::{Add, Sub, Mul, Div, Rem}` impls so `var + 5`, `x % 2`, etc.
//!   work directly on staged carriers.

mod math;
mod ops;
mod traits;

#[doc(hidden)]
pub use math::MathFn;
pub use ops::{
    Abs, Add, BitAnd, BitOp, BitOpKind, BitOr, BitXor, Bitcast, BoolToInt, Div, Eq, FloatFn, FloatFnKind,
    FloatPromote, Ge, Gt, IntCast, IntToFloat, Le, Lt, Mul, MulHigh, Ne, PackI128, Powf, Rem,
    Select, Shl, Shr, Sub,
};
pub use traits::{Bits, FloatNum, Int, IntNum, Num, Ordered, Signed};

pub use ops::{
    abs, add, bitand, bitcast, bitor, bitxor, bool_to_int, count_ones, div, eq, exp, float_promote, ge, gt,
    i128_hi, i128_lo, int_cast, int_to_float, le, leading_zeros, ln, lt, max, min, mul, mul_high,
    ne, pack_i128, powf, rem, select, shl, shr, sqrt, sub, swap_bytes, trailing_zeros,
};
