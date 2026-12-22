//! The float functions that no Cranelift instruction computes: `ln`, `exp` and `powf`.
//! MLIR lowers each as its `math` op; Cranelift calls a host function. Both backends bind
//! the libm names LLVM calls (`log`, `exp`, `pow` and their `f` forms) to the same host
//! functions, so a result does not depend on the backend.
//!
//! Cranelift takes a call to have effects: it neither merges two calls of one function on
//! one value nor hoists a call out of a loop. LLVM does both. Nothing at stage 0 does it
//! for Cranelift yet.

use crate::types::ScalarType;

/// A function [`Backend::math`](crate::staged::Backend::math) lowers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MathFn {
    Ln,
    Exp,
    /// `[base, exponent]`.
    Pow,
}

impl MathFn {
    pub(crate) fn arity(self) -> usize {
        match self {
            Self::Ln | Self::Exp => 1,
            Self::Pow => 2,
        }
    }

    /// The libm name of the function on `ty`, an `F32` or `F64`.
    pub(crate) fn symbol(self, ty: ScalarType) -> &'static str {
        match (self, ty) {
            (Self::Ln, ScalarType::F64) => "log",
            (Self::Exp, ScalarType::F64) => "exp",
            (Self::Pow, ScalarType::F64) => "pow",
            (Self::Ln, ScalarType::F32) => "logf",
            (Self::Exp, ScalarType::F32) => "expf",
            (Self::Pow, ScalarType::F32) => "powf",
            (_, ty) => panic!("{self:?} of {ty:?}, not a float"),
        }
    }

    /// Every libm name and the host function it is bound to.
    pub(crate) fn symbols() -> [(&'static str, *const u8); 6] {
        [
            ("log", ln_f64 as *const u8),
            ("exp", exp_f64 as *const u8),
            ("pow", pow_f64 as *const u8),
            ("logf", ln_f32 as *const u8),
            ("expf", exp_f32 as *const u8),
            ("powf", pow_f32 as *const u8),
        ]
    }
}

extern "C" fn ln_f64(x: f64) -> f64 {
    x.ln()
}

extern "C" fn exp_f64(x: f64) -> f64 {
    x.exp()
}

extern "C" fn pow_f64(x: f64, y: f64) -> f64 {
    x.powf(y)
}

extern "C" fn ln_f32(x: f32) -> f32 {
    x.ln()
}

extern "C" fn exp_f32(x: f32) -> f32 {
    x.exp()
}

extern "C" fn pow_f32(x: f32, y: f32) -> f32 {
    x.powf(y)
}
