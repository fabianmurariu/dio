//! Iterator over slice elements.
//!
//! Keyed on the *capability* ([`TrustedSliceType`]), not on one particular
//! marker, so iteration is an operation of a slice rather than an accident of
//! how the slice was obtained. A function parameter, a sub-slice, an `SVec`
//! view, and a promoted FFI descriptor all drive the same iterator.
//!
//! A raw descriptor deliberately does *not* iterate: it is not
//! `TrustedSliceType`, so nothing has vouched for the memory the loop would
//! read. Promote it with `assume_shared` first.

use crate::iter::traits::Internal;
use std::marker::PhantomData;

use crate::{
    ctx::Ctx,
    label::Label,
    num::{add, ge},
    slice::{SliceGetUnchecked, SliceLen, SliceOps, TrustedSliceType, UncheckedSliceOps},
    staged::{CompilationContext, LifetimeErased, Staged, Var, VarUse},
    types::{CopyType, StagedType},
};

use super::traits::{
    Cursor, IndexedSource, IndexedStagedIterator, IntoStagedIterator, StagedIterator,
};

/// Iterator over the elements of any trusted staged slice.
///
/// A raw descriptor cannot be iterated — it is not [`TrustedSliceType`], so
/// nothing has vouched for the memory the loop would read:
///
/// ```compile_fail
/// use rust_lms::prelude::*;
///
/// fn raw_cannot_iterate(d: Var<RawSlice<i64>>, ctx: &Ctx) {
///     let _ = d.staged_iter().sum(ctx);
/// }
/// ```
///
/// Promote it first, and it iterates like any other slice:
///
/// ```ignore
/// unsafe { d.assume_shared() }.staged_iter().sum(ctx)
/// ```
pub struct SliceIter<T, S> {
    pub(crate) slice: S,
    _phantom: PhantomData<T>,
}

// Hand-written so the derive does not demand `T: Clone` — `T` is a staged
// *marker*, not a runtime value.
impl<T, S: Clone> Clone for SliceIter<T, S> {
    fn clone(&self) -> Self {
        SliceIter {
            slice: self.slice.clone(),
            _phantom: PhantomData,
        }
    }
}

impl<T, S> SliceIter<T, S>
where
    T: StagedType,
    S: LifetimeErased,
    S::Out: TrustedSliceType<Elem = T>,
{
    pub fn new(slice: S) -> Self {
        SliceIter {
            slice,
            _phantom: PhantomData,
        }
    }
}

impl<T, S> StagedIterator for SliceIter<T, S>
where
    T: StagedType + CopyType + 'static,
    S: LifetimeErased,
    S::Out: TrustedSliceType<Elem = T>,
    VarUse<S::Out>: LifetimeErased<Out = S::Out>,
    <VarUse<S::Out> as LifetimeErased>::ErasedOut: TrustedSliceType<Elem = T>,
{
    type Item = T;
    type Cursor = SliceCursor<T, S::Out>;

    /// Binds the slice once and reborrows per use rather than requiring
    /// `S: Clone`. A unique slice expression is deliberately not `Clone` — that
    /// *is* its uniqueness guarantee — so a `Clone` bound here would silently
    /// restrict iteration to shared origins.
    ///
    /// Bound with [`bind_lt`](Ctx::bind_lt), so a borrowing source — an `SVec`
    /// view — iterates through this same path. The borrow ends with the loop,
    /// because every value handed on is a borrow-free `Var`.
    fn open(self, ctx: &Ctx) -> Self::Cursor {
        let mut slice = ctx.bind_lt(self.slice);
        // Hoisted: the length is loop-invariant (the source's borrow forbids
        // growth while it is live), so this reads the descriptor once instead of
        // once per iteration.
        let len = ctx.bind_lt(slice.reborrow().len());
        let pos = ctx.var(0u64);
        SliceCursor {
            slice,
            len,
            pos,
            _elem: PhantomData,
        }
    }
}

/// The cursor of a [`SliceIter`]: the bound slice, its hoisted length and the
/// position. Random access, so a `zip` of slices shares one counter.
pub struct SliceCursor<T, R: StagedType> {
    slice: Var<R>,
    len: Var<u64>,
    pos: Var<u64>,
    _elem: PhantomData<T>,
}

impl<T, R> SliceCursor<T, R>
where
    T: StagedType + CopyType + 'static,
    R: TrustedSliceType<Elem = T>,
    VarUse<R>: LifetimeErased<Out = R>,
    <VarUse<R> as LifetimeErased>::ErasedOut: TrustedSliceType<Elem = T>,
{
    /// # Safety
    ///
    /// `index < len` at execution.
    unsafe fn load(mut self, ctx: &Ctx, index: Var<u64>) -> Var<T> {
        // Bind the element where it is used: the frontend resolves this
        // single-def var to the loaded value with no copy.
        // SAFETY: forwarded from the caller.
        ctx.bind_lt(unsafe { self.slice.reborrow().get_unchecked(index) })
    }
}

impl<T, R> Cursor for SliceCursor<T, R>
where
    T: StagedType + CopyType + 'static,
    R: TrustedSliceType<Elem = T>,
    VarUse<R>: LifetimeErased<Out = R>,
    <VarUse<R> as LifetimeErased>::ErasedOut: TrustedSliceType<Elem = T>,
{
    type Item = T;
    type Close = ();

    fn next(self, ctx: &Ctx, done: Label<'_>) -> (Var<T>, ()) {
        let (len, pos) = (self.len, self.pos);
        ctx.exit_if(ge(pos, len), done);
        // SAFETY: the exit above proves `pos < len`.
        let elem = unsafe { self.load(ctx, pos) };
        ctx.store(pos, add(pos, 1u64));
        (elem, ())
    }

    fn indexed_len(&mut self, _ctx: &Ctx, _: Internal) -> Option<Var<u64>> {
        Some(self.len)
    }

    /// The element is read where it is used, not here: a `zip` filtering on its other
    /// side loads this one only for the items that pass.
    unsafe fn next_at(self, ctx: &Ctx, index: Var<u64>, _: Internal) -> (Var<T>, ()) {
        // A copy: the caller's index (a zip's counter) moves on after this step.
        let at = ctx.bind(index);
        let slice = self.slice.id;
        let read = move |cc: &mut CompilationContext<'_>| {
            let slice = Var::<<VarUse<R> as LifetimeErased>::ErasedOut>::new(slice);
            // SAFETY: `at < len` (the caller), and `len` is this slice's own length.
            unsafe { slice.use_once().get_unchecked(at) }.codegen(cc)
        };
        // SAFETY: `read` is emitted again at each use, while the item is in scope:
        // - `at` is bound here and never assigned; `slice` was bound once when the
        //   cursor opened, and the cursor owns it, so nothing assigns it;
        // - `at < len` holds wherever the item is in scope, as it does here;
        // - the cursor borrows the slice for the whole loop, so nothing writes the
        //   elements meanwhile (a shared slice is read-only, a unique one is held here).
        let elem = unsafe { ctx.bind_deferred(read, Vec::new()) };
        (elem, ())
    }
}

// The typed indexed paths (`rev`, `len` without consuming the source) do keep
// `S: Clone`: `IndexedSource` takes `&self` and its supertrait requires
// `Clone`, so a unique origin cannot participate. `zip` needs none of this —
// it reaches random access through the cursor (`Cursor::indexed_len`).

impl<T, S> IndexedStagedIterator for SliceIter<T, S>
where
    T: StagedType + CopyType + 'static,
    S: Staged + Clone + 'static + LifetimeErased<Out = <S as Staged>::Out>,
    <S as Staged>::Out: TrustedSliceType<Elem = T>,
    VarUse<<S as Staged>::Out>: LifetimeErased<Out = <S as Staged>::Out>,
    <VarUse<<S as Staged>::Out> as LifetimeErased>::ErasedOut: TrustedSliceType<Elem = T>,
{
    type LenExpr = SliceLen<S>;

    fn len(&self) -> Self::LenExpr {
        self.slice.clone().len()
    }
}

impl<T, S> IndexedSource for SliceIter<T, S>
where
    T: StagedType + CopyType + 'static,
    S: Staged + Clone + 'static + LifetimeErased<Out = <S as Staged>::Out>,
    <S as Staged>::Out: TrustedSliceType<Elem = T>,
    VarUse<<S as Staged>::Out>: LifetimeErased<Out = <S as Staged>::Out>,
    <VarUse<<S as Staged>::Out> as LifetimeErased>::ErasedOut: TrustedSliceType<Elem = T>,
    <S as Staged>::Out: CopyType + 'static,
{
    type Item = T;
    type LenExpr = SliceLen<S>;
    type GetExpr = SliceGetUnchecked<S, Var<u64>>;
    type Bound = Var<<S as Staged>::Out>;

    fn count(&self) -> Self::LenExpr {
        self.slice.clone().len()
    }

    fn bind(self, ctx: &Ctx) -> Self::Bound {
        ctx.bind(self.slice)
    }

    unsafe fn get_at(self, index: Var<u64>, _: Internal) -> Self::GetExpr {
        // SAFETY: forwarded from `IndexedSource::get_at`'s caller.
        unsafe { crate::slice::UncheckedSliceOps::get_unchecked(self.slice, index) }
    }
}

// =============================================================================
// IndexedSource for slice variables (secondary source in zip)
// =============================================================================

/// Any `Copy` trusted slice variable is a random-access source. `CopyType`
/// bounds it to shared slices, which is what `IndexedSource: Clone` requires
/// anyway.
impl<T, R> IndexedSource for Var<R>
where
    T: StagedType + CopyType + 'static,
    R: TrustedSliceType<Elem = T> + CopyType + 'static,
{
    type Item = T;
    type LenExpr = SliceLen<Self>;
    type GetExpr = SliceGetUnchecked<Self, Var<u64>>;
    type Bound = Self;

    fn count(&self) -> Self::LenExpr {
        SliceOps::len(*self)
    }

    /// A copy in a fresh variable: the caller's `Var` may be reassigned in the loop.
    fn bind(self, ctx: &Ctx) -> Self {
        ctx.bind(self)
    }

    unsafe fn get_at(self, index: Var<u64>, _: Internal) -> Self::GetExpr {
        // SAFETY: forwarded from `IndexedSource::get_at`'s caller.
        unsafe { crate::slice::UncheckedSliceOps::get_unchecked(self, index) }
    }
}

// =============================================================================
// IntoStagedIterator
// =============================================================================

/// Every trusted slice expression iterates — no `Clone` required, so a unique
/// slice works as well as a shared one.
impl<T, S> IntoStagedIterator for S
where
    T: StagedType + CopyType + 'static,
    S: LifetimeErased,
    S::Out: TrustedSliceType<Elem = T>,
    VarUse<S::Out>: LifetimeErased<Out = S::Out>,
    <VarUse<S::Out> as LifetimeErased>::ErasedOut: TrustedSliceType<Elem = T>,
{
    type Iter = SliceIter<T, S>;

    fn staged_iter(self) -> Self::Iter {
        SliceIter::new(self)
    }
}
