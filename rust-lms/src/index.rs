//! Branded indices: unchecked element access that is safe.
//!
//! A slice's bounds check is the comparison `i < len`. Staged code that has already
//! made it — a loop over the slice's indices, one `check` of an index read from data —
//! should not pay for it again on every access, and should not need `unsafe` to skip it.
//! [`with_indices`](SliceIndexOps::with_indices) binds a slice and its length once and
//! hands out a [`Branded`] view of them, tagged with a fresh lifetime `'s`. An
//! [`Idx<'s, '_>`](Idx) is an index that was compared against that length: only the view
//! makes one, by a loop over its indices or a check, and only that view accepts one, so
//! [`Branded::get`] and [`Branded::set`] emit no check and need no `unsafe`.
//!
//! ```ignore
//! xs.with_indices(ctx, |ctx, xs| {
//!     let total = ctx.var(0i64);
//!     xs.for_each_index(ctx, |ctx, i| ctx.store(total, total + xs.get(i)));
//!     total
//! })
//! ```
//!
//! # Why it holds
//!
//! - **The length cannot change.** The view keeps the slice and its length in variables
//!   it alone can name: nothing can assign either, and [`Branded::len`] hands out a
//!   read, not the variable.
//! - **An index belongs to one view.** `'s` is invariant and fresh for each
//!   `with_indices` call (a higher-ranked closure lifetime, as for [`Label`]), so another
//!   view's indices do not type-check:
//!
//!   ```compile_fail
//!   use rust_lms::prelude::*;
//!
//!   fn mixed(ctx: &Ctx, a: Var<SRef<Slice<i64>>>, b: Var<SRef<Slice<i64>>>) {
//!       a.with_indices(ctx, |ctx, a| {
//!           b.with_indices(ctx, |ctx, b| {
//!               a.for_each_index(ctx, |_ctx, i| {
//!                   let _ = b.get(i); // `i` is `a`'s index
//!               });
//!           });
//!       });
//!   }
//!   ```
//! - **An index is used only where it is defined.** It is a variable bound in the closure
//!   that receives it, and its second lifetime `'i` is that closure's, so it cannot be
//!   kept for later — where, on a path that skipped its definition, it would read as `0`:
//!
//!   ```compile_fail
//!   use rust_lms::prelude::*;
//!
//!   fn stash(ctx: &Ctx, a: Var<SRef<Slice<i64>>>) {
//!       a.with_indices(ctx, |ctx, a| {
//!           let mut kept = None;
//!           a.for_each_index(ctx, |_ctx, i| kept = Some(i));
//!           let _ = a.get(kept.unwrap());
//!       });
//!   }
//!   ```
//! - **A view is used only inside its closure.** It is lent by reference and is not
//!   `Clone`.
//!
//! [`Label`]: crate::label::Label

use std::marker::PhantomData;

use crate::{
    ctx::Ctx,
    num::{add, ge, lt},
    slice::{
        MutSliceType, SliceGetRefUnchecked, SliceGetUnchecked, SliceMutOps, SliceOps,
        SliceSetUnchecked, SliceSwapUnchecked, TrustedSliceOps, TrustedSliceType,
    },
    staged::{CompilationContext, IntoStaged, LifetimeErased, Staged, Value, Var, VarUse},
    types::{CopyType, StagedType},
};

/// An invariant lifetime.
type Brand<'s> = PhantomData<fn(&'s ()) -> &'s ()>;

/// A read of a variable that nothing else can assign: a [`Branded`] view's length, or an
/// [`Idx`]'s value, for arithmetic and comparisons. Reading it never yields an index.
pub struct Fixed<T: StagedType> {
    id: usize,
    _t: PhantomData<fn() -> T>,
}

impl<T: StagedType> Clone for Fixed<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: StagedType> Copy for Fixed<T> {}

impl<T: StagedType> Fixed<T> {
    fn of(var: &Var<T>) -> Self {
        Fixed {
            id: var.id,
            _t: PhantomData,
        }
    }
}

impl<T: StagedType> Staged for Fixed<T> {
    type Out = T;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<T> {
        Value::from_raw(ctx.resolve_var::<T>(self.id))
    }
}

/// An index below the length of the [`Branded`] view `'s`, usable within the closure
/// `'i` that received it. See the [module docs](self).
pub struct Idx<'s, 'i> {
    id: usize,
    _slice: Brand<'s>,
    _scope: Brand<'i>,
}

impl Clone for Idx<'_, '_> {
    fn clone(&self) -> Self {
        *self
    }
}
impl Copy for Idx<'_, '_> {}

impl Idx<'_, '_> {
    fn of(var: Var<u64>) -> Self {
        Idx {
            id: var.id,
            _slice: PhantomData,
            _scope: PhantomData,
        }
    }

    /// The index's value, for arithmetic and comparisons.
    pub fn value(self) -> Fixed<u64> {
        Fixed {
            id: self.id,
            _t: PhantomData,
        }
    }
}

/// A length, bound once, whose indices are [`Idx<'s, '_>`](Idx): what a loop over them
/// or a check of one yields. Every [`Branded`] slice view is one (by `Deref`); on its own
/// it is the row range a crate builds its own typed views on (see [`with_len`]). See the
/// [module docs](self).
pub struct Indices<'s> {
    len: Var<u64>,
    _brand: Brand<'s>,
}

/// Bind `len` once and run `body` with the [`Indices`] below it.
///
/// For a crate whose own staged values have a length a slice view cannot express (an
/// Arrow array, a batch's rows): it puts them under the brand by comparing their length
/// with [`Indices::len`], and reads them at an [`Idx`] with its own `unsafe` access,
/// justified by that comparison.
pub fn with_len<L, F, X>(ctx: &Ctx, len: L, body: F) -> X
where
    L: IntoStaged<u64>,
    L::Staged: 'static,
    F: for<'s> FnOnce(&Ctx, &Indices<'s>) -> X,
{
    let len = ctx.bind(len.into_staged());
    body(
        ctx,
        &Indices {
            len,
            _brand: PhantomData,
        },
    )
}

impl<'s> Indices<'s> {
    /// The number of indices.
    pub fn len(&self) -> Fixed<u64> {
        Fixed::of(&self.len)
    }

    /// Run `body` for each index, in order. `break_loop` leaves the loop.
    pub fn for_each_index<F>(&self, ctx: &Ctx, body: F)
    where
        F: for<'i> FnOnce(&Ctx, Idx<'s, 'i>),
    {
        self.for_each_index_from(ctx, 0u64, body);
    }

    /// Run `body` for each index from `start` (none when `start >= len`).
    pub fn for_each_index_from<S, F>(&self, ctx: &Ctx, start: S, body: F)
    where
        S: IntoStaged<u64>,
        S::Staged: 'static,
        F: for<'i> FnOnce(&Ctx, Idx<'s, 'i>),
    {
        let len = self.len();
        let i = ctx.var(start);
        ctx.while_loop(lt(i, len), move |ctx| {
            // A fresh variable: `i` steps past the length below, `at` never does.
            let at = ctx.bind(i);
            body(ctx, Idx::of(at));
            ctx.store(i, add(i, 1u64));
        });
    }

    /// Run `body` with `index` as an [`Idx`] when it is below the length.
    pub fn check<I, F>(&self, ctx: &Ctx, index: I, body: F)
    where
        I: IntoStaged<u64>,
        I::Staged: 'static,
        F: for<'i> FnOnce(&Ctx, Idx<'s, 'i>),
    {
        self.check_else(ctx, index, body, |_| {});
    }

    /// Run `body` with `index` as an [`Idx`] when it is below the length, else
    /// `otherwise`.
    pub fn check_else<I, F, E>(&self, ctx: &Ctx, index: I, body: F, otherwise: E)
    where
        I: IntoStaged<u64>,
        I::Staged: 'static,
        F: for<'i> FnOnce(&Ctx, Idx<'s, 'i>),
        E: FnOnce(&Ctx),
    {
        let index = ctx.bind(index.into_staged());
        ctx.if_then_else(
            lt(index, self.len()),
            move |ctx| {
                let at = ctx.bind(index);
                body(ctx, Idx::of(at));
            },
            otherwise,
        );
    }

    /// Run `body` with `index` as an [`Idx`], with no check.
    ///
    /// # Safety
    ///
    /// At execution, `index` is below [`len`](Self::len): a position a crate's own data
    /// guarantees, such as a set bit of a bitmap of `len` bits.
    pub unsafe fn assume<I, F>(&self, ctx: &Ctx, index: I, body: F)
    where
        I: IntoStaged<u64>,
        I::Staged: 'static,
        F: for<'i> FnOnce(&Ctx, Idx<'s, 'i>),
    {
        let at = ctx.bind(index.into_staged());
        body(ctx, Idx::of(at));
    }

    /// Run `body` with `other` as a view under this brand, when it is at least as long:
    /// its first `len` elements, so one index — one loop, one check — reads or writes
    /// both. Otherwise nothing runs.
    pub fn adopt<S, F>(&self, ctx: &Ctx, other: S, body: F)
    where
        S: LifetimeErased,
        S::ErasedOut: TrustedSliceType,
        F: FnOnce(&Ctx, &Branded<'s, S::ErasedOut>),
    {
        self.adopt_else(ctx, other, body, |_| {});
    }

    /// [`adopt`](Self::adopt), running `otherwise` when `other` is shorter.
    pub fn adopt_else<S, F, E>(&self, ctx: &Ctx, other: S, body: F, otherwise: E)
    where
        S: LifetimeErased,
        S::ErasedOut: TrustedSliceType,
        F: FnOnce(&Ctx, &Branded<'s, S::ErasedOut>),
        E: FnOnce(&Ctx),
    {
        let slice: Var<S::ErasedOut> = ctx.bind(other.erase_lifetime());
        let other_len = ctx.bind(slice.use_once().len());
        let len = self.len.use_once();
        ctx.if_then_else(
            ge(other_len, self.len()),
            move |ctx| {
                // The adopted view's length is this one's: its indices are this brand's.
                let view = Branded {
                    slice,
                    indices: Indices {
                        len: ctx.bind(len),
                        _brand: PhantomData,
                    },
                };
                body(ctx, &view);
            },
            otherwise,
        );
    }
}

/// A slice and its length, bound once, whose indices are [`Idx<'s, '_>`](Idx): its
/// [`Indices`] (by `Deref`) plus element access at them. Lent to the closure of
/// [`with_indices`](SliceIndexOps::with_indices) or [`Indices::adopt`]. See the
/// [module docs](self).
pub struct Branded<'s, R: StagedType> {
    slice: Var<R>,
    indices: Indices<'s>,
}

impl<'s, R: StagedType> std::ops::Deref for Branded<'s, R> {
    type Target = Indices<'s>;

    fn deref(&self) -> &Indices<'s> {
        &self.indices
    }
}

impl<'s, R> Branded<'s, R>
where
    R: TrustedSliceType + 'static,
{
    fn slice_use(&self) -> VarUse<R> {
        self.slice.use_once()
    }

    fn at(i: Idx<'s, '_>) -> Fixed<u64> {
        i.value()
    }

    /// Element `i`, with no bounds check.
    pub fn get(&self, i: Idx<'s, '_>) -> SliceGetUnchecked<VarUse<R>, Fixed<u64>>
    where
        R::Elem: CopyType,
    {
        // SAFETY: `i` is below this view's length (`Idx`), which is at most the slice's.
        unsafe { self.slice_use().get_unchecked(Self::at(i)) }
    }

    /// A reference to element `i`, with no bounds check. Shared slices only: two
    /// references to one element of a unique slice would alias.
    pub fn get_ref(&self, i: Idx<'s, '_>) -> SliceGetRefUnchecked<VarUse<R>, Fixed<u64>>
    where
        R: CopyType,
    {
        // SAFETY: in bounds (`Idx`); a shared slice's elements may be referenced twice.
        unsafe { self.slice_use().get_ref_unchecked(Self::at(i)) }
    }

    /// The slice itself, to iterate or pass on. Shared slices only, so it cannot be used
    /// to write behind this view.
    pub fn slice(&self) -> VarUse<R>
    where
        R: CopyType,
    {
        self.slice_use()
    }
}

impl<'s, R> Branded<'s, R>
where
    R: MutSliceType + 'static,
{
    /// Write element `i`, with no bounds check.
    pub fn set<V>(
        &self,
        i: Idx<'s, '_>,
        value: V,
    ) -> SliceSetUnchecked<VarUse<R>, Fixed<u64>, V::Staged>
    where
        V: IntoStaged<R::Elem>,
    {
        // SAFETY: in bounds (`Idx`); the view holds the slice's only handle.
        unsafe { self.slice_use().set_unchecked(Self::at(i), value) }
    }

    /// Swap elements `i` and `j`, with no bounds check.
    pub fn swap(
        &self,
        i: Idx<'s, '_>,
        j: Idx<'s, '_>,
    ) -> SliceSwapUnchecked<VarUse<R>, Fixed<u64>, Fixed<u64>>
    where
        R::Elem: CopyType,
    {
        // SAFETY: both in bounds (`Idx`).
        unsafe { self.slice_use().swap_unchecked(Self::at(i), Self::at(j)) }
    }
}

/// [`with_indices`](Self::with_indices) on every trusted slice expression.
pub trait SliceIndexOps: LifetimeErased + Sized
where
    Self::ErasedOut: TrustedSliceType,
{
    /// Bind the slice and its length once, and run `body` with a [`Branded`] view of
    /// them. See the [module docs](self).
    fn with_indices<F, X>(self, ctx: &Ctx, body: F) -> X
    where
        F: for<'s> FnOnce(&Ctx, &Branded<'s, Self::ErasedOut>) -> X,
    {
        let slice: Var<Self::ErasedOut> = ctx.bind(self.erase_lifetime());
        let len = ctx.bind(slice.use_once().len());
        body(
            ctx,
            &Branded {
                slice,
                indices: Indices {
                    len,
                    _brand: PhantomData,
                },
            },
        )
    }
}

impl<S> SliceIndexOps for S
where
    S: LifetimeErased,
    S::ErasedOut: TrustedSliceType,
{
}
