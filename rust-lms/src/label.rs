//! Scoped jump targets: the handles behind [`Ctx::block`](crate::ctx::Ctx::block),
//! [`Ctx::join`](crate::ctx::Ctx::join), [`Ctx::repeat`](crate::ctx::Ctx::repeat) and
//! [`Ctx::iterate`](crate::ctx::Ctx::iterate).
//!
//! These are Rust's labelled `break` and `continue`, staged:
//!
//! | `Ctx`                              | Rust                          |
//! |------------------------------------|-------------------------------|
//! | `ctx.block(\|ctx, out\| …)`        | `'out: { … }`                 |
//! | `ctx.join(\|ctx, out\| … v)`       | `'out: { … v }`               |
//! | `ctx.goto(out, x)` / `ctx.exit(out)` | `break 'out x` / `break 'out` |
//! | `ctx.repeat(\|ctx, again\| … v)`   | `'again: loop { …; break v }` |
//! | `ctx.again(again)`                 | `continue 'again`             |
//! | `ctx.iterate(\|ctx, done\| …)`     | `'done: loop { … }`           |
//!
//! `block`, `join` and `repeat` are *not* loop scopes: a
//! [`break_loop`](crate::ctx::Ctx::break_loop) inside them passes straight
//! through to the enclosing `iterate`/`while_loop`. That is what lets a
//! combinator retry or merge locally without capturing a terminal's early exit.
//!
//! # The brand
//!
//! Each scope hands its closure a handle whose lifetime `'s` is universally
//! quantified (`for<'s> FnOnce(&Ctx, Label<'s, _>)`), so the handle cannot
//! leave the closure. The target block is sealed when the closure's code has
//! been emitted, so a jump staged after that would add a predecessor to a
//! sealed block. The brand makes that a compile error:
//!
//! ```compile_fail
//! use rust_lms::prelude::*;
//!
//! fn leak(ctx: &Ctx) {
//!     let mut leaked = None;
//!     ctx.block(|_ctx, out| leaked = Some(out));
//!     ctx.exit(leaked.unwrap());
//! }
//! ```
//!
//! Only the label's plain id enters the `'static` codegen queue; the brand exists
//! at stage 0 alone, as with [`Ctx::bind_lt`](crate::ctx::Ctx::bind_lt).

use std::marker::PhantomData;

/// An invariant lifetime: `'s` can be neither shortened nor lengthened, so a
/// handle branded with one scope never unifies with another scope's.
type Brand<'s> = PhantomData<fn(&'s ()) -> &'s ()>;

/// A forward jump target that receives a `T` — the parameters of a merge block,
/// i.e. a phi. `Label<'s>` (`T = ()`) is a plain target, jumped to with
/// [`Ctx::exit`](crate::ctx::Ctx::exit).
pub struct Label<'s, T = ()> {
    pub(crate) id: usize,
    _brand: Brand<'s>,
    _value: PhantomData<fn(T)>,
}

impl<T> Clone for Label<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Label<'_, T> {}

impl<T> Label<'_, T> {
    pub(crate) fn new(id: usize) -> Self {
        Label {
            id,
            _brand: PhantomData,
            _value: PhantomData,
        }
    }
}

/// A backward jump target: [`Ctx::again`](crate::ctx::Ctx::again) re-runs the
/// body of the [`repeat`](crate::ctx::Ctx::repeat) that created it.
pub struct Again<'s> {
    pub(crate) id: usize,
    _brand: Brand<'s>,
}

impl Clone for Again<'_> {
    fn clone(&self) -> Self {
        *self
    }
}
impl Copy for Again<'_> {}

impl Again<'_> {
    pub(crate) fn new(id: usize) -> Self {
        Again {
            id,
            _brand: PhantomData,
        }
    }
}

// =============================================================================
// Zeroed: a value of any staged type, all zeros
// =============================================================================

use crate::{
    staged::{CompilationContext, Staged, Value, ValueId, leaf_types, value_of},
    types::{ScalarType, Shape, StagedType, ZeroValid},
};

/// A `T` of all zeros (null pointers, `0.0` floats): the start of a variable nothing
/// reads before it is set, or the fall-through of a [`join`](crate::ctx::Ctx::join)
/// body whose every path ends in a jump. Any staged type has one, so it needs no
/// constant of `T`.
pub struct Zeroed<T>(PhantomData<fn() -> T>);

/// A `T` of all zeros, for a `T` whose zero bytes are a valid value ([`ZeroValid`]).
pub fn zeroed<T: ZeroValid>() -> Zeroed<T> {
    Zeroed(PhantomData)
}

/// A zeroed placeholder of any `T`: the initial value of a variable every path assigns
/// before reading, or the fall-through of a body that always jumps. Crate-private because
/// for a reference type the zeros are a null `&T`, which nothing may read.
pub(crate) fn placeholder<T>() -> Zeroed<T> {
    Zeroed(PhantomData)
}

fn zero_leaf(ctx: &mut CompilationContext, ty: ScalarType) -> ValueId {
    match ty {
        ScalarType::F32 => ctx.f32const(0.0),
        ScalarType::F64 => ctx.f64const(0.0),
        ScalarType::Ptr => ctx.null_ptr(),
        ty => ctx.iconst(ty, 0),
    }
}

// The value has `T`'s leaf layout (fat → ptr + len, otherwise
// `T::scalar_type`), every leaf zero.
impl<T: StagedType> Staged for Zeroed<T> {
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let shape = Shape::of::<T>();
        let leaves: Vec<_> = leaf_types(shape)
            .into_iter()
            .map(|ty| zero_leaf(ctx, ty))
            .collect();
        Value::from_raw(value_of(shape, &leaves))
    }
}
