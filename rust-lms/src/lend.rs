//! Lent references: extern results valid only until their owner is next used.
//!
//! A [`LendingExternFn`] returns a reference that borrows from its arguments, such as
//! a scan's current batch (valid until the next `scan_next`) or a record in storage
//! that may move on the next insert. A kernel takes such a result through a lend:
//!
//! ```ignore
//! ctx.lend1(scan_next, &mut scan, |ctx, batch| {
//!     let rows = ctx.bind(batch.get(FfiBatchType::rows()));
//!     ctx.emit(call_extern1(consume, batch));
//! });
//! ```
//!
//! The body gets a handle for what the extern returns ([`LendResult`]): [`Lent`] for
//! `&T`, [`LentMut`] for `&mut T`, [`LentSlice`] for `&[T]`, and [`LentOpt`] /
//! [`LentOptMut`] for `Option<&T>` / `Option<&mut T>` (null is `None`). An extern that
//! returns a slice can also be iterated directly, through [`lent_slice_iter1`].
//!
//! Three rules keep the reference valid wherever it is used:
//!
//! - **The owner stays borrowed.** `&mut scan` is an argument of `lend1`, and so is the
//!   body: the body cannot capture `scan` (the borrow checker refuses), so nothing in
//!   it can use the owner while the reference is live.
//! - **The reference stays in the body.** [`Lent`] is branded with a fresh lifetime per
//!   body (like [`Label`](crate::label::Label)) and is not [`Staged`]: it cannot be
//!   stored in a variable, returned, or written to memory. Its variable belongs to the
//!   body's scope, so an expression over it used after the body is a staging panic.
//! - **What leaves the body holds no borrow.** A field read out of it (`get`) must be
//!   [`ZeroValid`] (numbers, raw pointers, plain structs of them), never a reference or
//!   a byte view; a field reached by reference ([`Lent::get_ref`]) is lent too.
//!
//! The body cannot use the owner:
//!
//! ```compile_fail
//! use rust_lms::{prelude::*, refer::SRefMut};
//! # fn main() {}
//! pub struct Store { items: Vec<i64> }
//!
//! #[extern_fn]
//! pub fn first(store: &Store) -> &i64 { &store.items[0] }
//!
//! #[extern_fn]
//! pub fn clear(store: &mut Store) { store.items.clear() }
//!
//! fn kernel(c: &mut Compiler) {
//!     let (first, clear) = (c.extern_fn::<FirstExtern>(), c.extern_fn::<ClearExtern>());
//!     c.fun1("k", move |ctx, mut store: Var<SRefMut<Opaque<Store>>>| {
//!         ctx.lend1(first, &mut store, |ctx, _first| {
//!             ctx.emit(call_extern1(clear, &mut store)); // error: `store` is lent
//!         });
//!         Const::<()>::new(())
//!     });
//! }
//! ```
//!
//! and the lent reference cannot leave the body:
//!
//! ```compile_fail
//! use rust_lms::{prelude::*, refer::SRefMut};
//! # fn main() {}
//! pub struct Store { items: Vec<i64> }
//!
//! #[extern_fn]
//! pub fn first(store: &Store) -> &i64 { &store.items[0] }
//!
//! fn kernel(c: &mut Compiler) {
//!     let first = c.extern_fn::<FirstExtern>();
//!     c.fun1("k", move |ctx, mut store: Var<SRefMut<Opaque<Store>>>| {
//!         let _kept = ctx.lend1(first, &mut store, |_, first| first); // error
//!         Const::<()>::new(())
//!     });
//! }
//! ```
//!
//! A lending extern is not a [`SafeExternFn`](crate::ffi::SafeExternFn): its result is
//! taken only through a lend.
//!
//! ```compile_fail
//! use rust_lms::{prelude::*, refer::SRefMut};
//! # fn main() {}
//! pub struct Store { items: Vec<i64> }
//!
//! #[extern_fn]
//! pub fn first(store: &Store) -> &i64 { &store.items[0] }
//!
//! fn kernel(c: &mut Compiler) {
//!     let first = c.extern_fn::<FirstExtern>();
//!     c.fun1("k", move |ctx, mut store: Var<SRefMut<Opaque<Store>>>| {
//!         ctx.bind(call_extern1(first, &mut store)); // error: not a SafeExternFn
//!         Const::<()>::new(())
//!     });
//! }
//! ```
//!
//! A result leaves the body as it leaves a branch, through a variable declared outside:
//!
//! ```
//! use rust_lms::{prelude::*, refer::SRefMut};
//! # fn main() {}
//! pub struct Store { items: Vec<i64> }
//!
//! #[extern_fn]
//! pub fn first(store: &Store) -> &i64 { &store.items[0] }
//!
//! #[extern_fn]
//! pub fn read_first(value: &i64) -> i64 { *value }
//!
//! fn kernel(c: &mut Compiler) {
//!     let (first, read) = (c.extern_fn::<FirstExtern>(), c.extern_fn::<ReadFirstExtern>());
//!     c.fun1("k", move |ctx, mut store: Var<SRefMut<Opaque<Store>>>| {
//!         let out = ctx.var(0i64);
//!         ctx.lend1(first, &mut store, |ctx, first| {
//!             ctx.store(out, call_extern1(read, first));
//!         });
//!         out
//!     });
//! }
//! ```
//!
//! [`LendingExternFn`]: crate::ffi::LendingExternFn
//! [`Staged`]: crate::staged::Staged

use crate::{
    ctx::Ctx,
    ffi::{
        ArgToken, CallExtern1, CallExtern2, ExternArgCast, ExternRef, IntoExternArg,
        LendingExternFn, lending_call1, lending_call2,
    },
    iter::{Lending, SliceIter, StagedIterator},
    opaque::Opaque,
    option::{IsMutRefSome, IsRefSome, OptMutRefType, OptRefType, is_mut_ref_some, is_ref_some},
    refer::{SRef, SRefMut},
    slice::{Slice, SliceLen, SliceOps},
    staged::{Staged, Var, VarUse},
    r#struct::{CopyFieldAccess, Field, LoadField, RefFieldAccess, field_mut, load_field_mut},
    types::{CopyType, StagedType, ZeroValid},
};
use std::marker::PhantomData;

/// An invariant brand: a lent value cannot be mistaken for one of another body.
type Brand<'b> = PhantomData<fn(&'b ()) -> &'b ()>;

/// A shared reference an extern lent to a lend's body (see the [module](self) docs).
pub struct Lent<'b, T: StagedType> {
    var: Var<SRef<T>>,
    _brand: Brand<'b>,
}

impl<T: StagedType> Clone for Lent<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: StagedType> Copy for Lent<'_, T> {}

impl<'b, T: StagedType> Lent<'b, T> {
    /// Load a field that holds no borrow.
    pub fn get<F>(&self, field: F) -> LoadField<Var<SRef<T>>, F>
    where
        F: Field<Parent = T>,
        F::Out: CopyType + ZeroValid,
    {
        self.var.get(field)
    }

    /// A field, by reference: lent too.
    pub fn get_ref<F>(&self, ctx: &Ctx, field: F) -> Lent<'b, F::Out>
    where
        T: 'static,
        F: Field<Parent = T> + 'static,
        F::Out: 'static,
    {
        Lent::<'b, F::Out> {
            var: ctx.bind(self.var.get_ref(field)),
            _brand: PhantomData,
        }
    }
}

impl<'b, T: StagedType<RuntimeValue = T>> Lent<'b, Opaque<T>> {
    /// The reference as a `T`, to read its fields: an extern returning `&T` lends an
    /// `Opaque<T>`, and `T` (a derived struct, say) is its own runtime value.
    pub fn typed(self) -> Lent<'b, T> {
        Lent {
            // The same variable: both markers are one pointer, to the same `T`.
            var: Var::new(self.var.id),
            _brand: PhantomData,
        }
    }
}

/// Passed to an extern that takes `&T`, for that call.
impl<T: StagedType> IntoExternArg<SRef<T>> for Lent<'_, T> {
    type Staged = Var<SRef<T>>;

    fn into_extern_arg(self, _: ArgToken) -> Self::Staged {
        self.var
    }
}

/// A unique reference an extern lent to a lend's body (see the [module](self) docs).
/// Not `Copy`: it is passed on by `&mut`, one use at a time.
pub struct LentMut<'b, T: StagedType> {
    var: Var<SRefMut<T>>,
    _brand: Brand<'b>,
}

impl<T: StagedType> LentMut<'_, T> {
    /// Load a field that holds no borrow.
    pub fn get<F>(&mut self, field: F) -> LoadField<VarUse<SRefMut<T>>, F>
    where
        F: Field<Parent = T>,
        F::Out: CopyType + ZeroValid,
    {
        load_field_mut(&mut self.var, field)
    }

    /// Store `value` in a field.
    pub fn set<F, V>(
        &mut self,
        field: F,
        value: V,
    ) -> crate::refer::StoreRef<crate::r#struct::FieldAddr<VarUse<SRefMut<T>>, F>, V::Staged>
    where
        F: Field<Parent = T>,
        F::Out: CopyType,
        V: crate::staged::IntoStaged<F::Out>,
    {
        field_mut(&mut self.var, field).store(value)
    }
}

impl<'b, T: StagedType<RuntimeValue = T>> LentMut<'b, Opaque<T>> {
    /// The reference as a `T`, to read and write its fields (see [`Lent::typed`]).
    pub fn typed(self) -> LentMut<'b, T> {
        LentMut {
            // The same variable: both markers are one pointer, to the same `T`.
            var: Var::new(self.var.id),
            _brand: PhantomData,
        }
    }
}

/// Passed to an extern that takes `&mut T`, for that call.
impl<T: StagedType> IntoExternArg<SRefMut<T>> for &mut LentMut<'_, T> {
    type Staged = VarUse<SRefMut<T>>;

    fn into_extern_arg(self, _: ArgToken) -> Self::Staged {
        self.var.use_once()
    }
}

/// Passed to an extern that takes `&T`, for that call.
impl<T: StagedType> IntoExternArg<SRef<T>> for &mut LentMut<'_, T> {
    type Staged = ExternArgCast<VarUse<SRefMut<T>>, SRef<T>>;

    fn into_extern_arg(self, _: ArgToken) -> Self::Staged {
        ExternArgCast::new(self.var.use_once())
    }
}

/// A shared slice an extern lent to a lend's body (see the [module](self) docs).
pub struct LentSlice<'b, T: StagedType> {
    var: Var<SRef<Slice<T>>>,
    _brand: Brand<'b>,
}

impl<T: StagedType> Clone for LentSlice<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: StagedType> Copy for LentSlice<'_, T> {}

impl<T: StagedType> LentSlice<'_, T> {
    /// The number of elements.
    pub fn len(&self) -> SliceLen<Var<SRef<Slice<T>>>> {
        SliceOps::len(self.var)
    }

    /// Iterate the elements, by value: each holds no borrow, so it may leave the lend.
    pub fn staged_iter(self) -> SliceIter<T, Var<SRef<Slice<T>>>>
    where
        T: CopyType + ZeroValid + 'static,
    {
        SliceIter::new(self.var)
    }
}

/// Passed to an extern that takes `&[T]`, for that call.
impl<T: StagedType> IntoExternArg<SRef<Slice<T>>> for LentSlice<'_, T> {
    type Staged = Var<SRef<Slice<T>>>;

    fn into_extern_arg(self, _: ArgToken) -> Self::Staged {
        self.var
    }
}

/// An optional shared reference an extern lent to a lend's body: `None` when it returned
/// null (see the [module](self) docs).
pub struct LentOpt<'b, T: StagedType> {
    var: Var<OptRefType<T>>,
    _brand: Brand<'b>,
}

impl<T: StagedType> Clone for LentOpt<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: StagedType> Copy for LentOpt<'_, T> {}

impl<'b, T: StagedType + 'static> LentOpt<'b, T> {
    /// Whether the extern lent a reference.
    pub fn is_some(&self) -> IsRefSome<Var<OptRefType<T>>> {
        is_ref_some(self.var)
    }

    /// Stage `then` with the reference, run when there is one.
    pub fn if_some(self, ctx: &Ctx, then: impl FnOnce(&Ctx, Lent<'b, T>)) {
        ctx.if_then(self.is_some(), |ctx| then(ctx, self.some()));
    }

    /// Stage `then` with the reference when there is one, `els` when there is none.
    pub fn if_some_else(
        self,
        ctx: &Ctx,
        then: impl FnOnce(&Ctx, Lent<'b, T>),
        els: impl FnOnce(&Ctx),
    ) {
        ctx.if_then_else(self.is_some(), |ctx| then(ctx, self.some()), els);
    }

    /// The reference, where the branch has checked it is not null.
    fn some(self) -> Lent<'b, T> {
        Lent {
            // The same variable: a non-null `OptRefType` is an `SRef`.
            var: Var::new(self.var.id),
            _brand: PhantomData,
        }
    }
}

impl<'b, T: StagedType<RuntimeValue = T>> LentOpt<'b, Opaque<T>> {
    /// The reference as a `T`, to read its fields (see [`Lent::typed`]).
    pub fn typed(self) -> LentOpt<'b, T> {
        LentOpt {
            var: Var::new(self.var.id),
            _brand: PhantomData,
        }
    }
}

/// An optional unique reference an extern lent to a lend's body (see [`LentOpt`]).
pub struct LentOptMut<'b, T: StagedType> {
    var: Var<OptMutRefType<T>>,
    _brand: Brand<'b>,
}

impl<'b, T: StagedType + 'static> LentOptMut<'b, T> {
    /// Whether the extern lent a reference.
    pub fn is_some(&self) -> IsMutRefSome<VarUse<OptMutRefType<T>>> {
        is_mut_ref_some(self.var.use_once())
    }

    /// Stage `then` with the reference, run when there is one.
    pub fn if_some(self, ctx: &Ctx, then: impl FnOnce(&Ctx, LentMut<'b, T>)) {
        let cond = self.is_some();
        ctx.if_then(cond, |ctx| then(ctx, self.some()));
    }

    /// Stage `then` with the reference when there is one, `els` when there is none.
    pub fn if_some_else(
        self,
        ctx: &Ctx,
        then: impl FnOnce(&Ctx, LentMut<'b, T>),
        els: impl FnOnce(&Ctx),
    ) {
        let cond = self.is_some();
        ctx.if_then_else(cond, |ctx| then(ctx, self.some()), els);
    }

    fn some(self) -> LentMut<'b, T> {
        LentMut {
            // The same variable: a non-null `OptMutRefType` is an `SRefMut`.
            var: Var::new(self.var.id),
            _brand: PhantomData,
        }
    }
}

impl<'b, T: StagedType<RuntimeValue = T>> LentOptMut<'b, Opaque<T>> {
    /// The reference as a `T`, to read and write its fields (see [`Lent::typed`]).
    pub fn typed(self) -> LentOptMut<'b, T> {
        LentOptMut {
            var: Var::new(self.var.id),
            _brand: PhantomData,
        }
    }
}

mod lend_sealed {
    pub trait Sealed {}
}

/// A result a [`LendingExternFn`] lends, and the handle a lend's body gets for it:
/// [`Lent`] for `&T`, [`LentMut`] for `&mut T`, [`LentSlice`] for `&[T]`, [`LentOpt`] /
/// [`LentOptMut`] for `Option<&T>` / `Option<&mut T>`. Sealed.
pub trait LendResult: StagedType + Sized + lend_sealed::Sealed {
    /// What the body gets, branded `'b`.
    type Lent<'b>;

    #[doc(hidden)]
    fn lent<'b>(var: Var<Self>, _: ArgToken) -> Self::Lent<'b>;
}

macro_rules! lend_result {
    ($($ty:ident<T> => $lent:ident),+ $(,)?) => {$(
        impl<T: StagedType> lend_sealed::Sealed for $ty<T> {}
        impl<T: StagedType> LendResult for $ty<T> {
            type Lent<'b> = $lent<'b, T>;

            fn lent<'b>(var: Var<Self>, _: ArgToken) -> Self::Lent<'b> {
                $lent { var, _brand: PhantomData }
            }
        }
    )+};
}

lend_result!(
    SRef<T> => Lent,
    SRefMut<T> => LentMut,
    OptRefType<T> => LentOpt,
    OptMutRefType<T> => LentOptMut,
);

impl<T: StagedType> lend_sealed::Sealed for SRef<Slice<T>> {}
impl<T: StagedType> LendResult for SRef<Slice<T>> {
    type Lent<'b> = LentSlice<'b, T>;

    fn lent<'b>(var: Var<Self>, _: ArgToken) -> Self::Lent<'b> {
        LentSlice {
            var,
            _brand: PhantomData,
        }
    }
}

/// The elements of the slice `producer(a)` lends, as an iterator that keeps `a` borrowed
/// until it is consumed (as [`iter1_lent`](crate::iter::OpaqueIterFns::iter1_lent) does
/// for an opaque iterator). By value: each element holds no borrow.
///
/// Nothing in its loop can use the owner:
///
/// ```compile_fail
/// use rust_lms::{prelude::*, refer::SRefMut};
/// # fn main() {}
/// pub struct Store { items: Vec<i64> }
///
/// #[extern_fn]
/// pub fn items(store: &Store) -> &[i64] { &store.items }
///
/// #[extern_fn]
/// pub fn clear(store: &mut Store) { store.items.clear() }
///
/// fn kernel(c: &mut Compiler) {
///     let (items, clear) = (c.extern_fn::<ItemsExtern>(), c.extern_fn::<ClearExtern>());
///     c.fun1("k", move |ctx, mut store: Var<SRefMut<Opaque<Store>>>| {
///         lent_slice_iter1(items, &mut store).for_each(ctx, |ctx, _| {
///             ctx.emit(call_extern1(clear, &mut store)); // error: `store` is lent
///         });
///         Const::<()>::new(())
///     });
/// }
/// ```
pub fn lent_slice_iter1<'o, P, A, AType, T>(
    producer: ExternRef<P>,
    a: A,
) -> Lending<'o, LentSliceIter<CallExtern1<P, A::Staged>>>
where
    P: LendingExternFn<Args = (AType,), Ret = SRef<Slice<T>>>,
    A: IntoExternArg<AType> + 'o,
    AType: StagedType,
    T: CopyType + ZeroValid + 'static,
{
    Lending::new(LentSliceIter {
        call: lending_call1(producer, a),
    })
}

/// [`lent_slice_iter1`] for a two-argument producer.
#[allow(clippy::type_complexity)]
pub fn lent_slice_iter2<'o, P, A, B, AType, BType, T>(
    producer: ExternRef<P>,
    a: A,
    b: B,
) -> Lending<'o, LentSliceIter<CallExtern2<P, A::Staged, B::Staged>>>
where
    P: LendingExternFn<Args = (AType, BType), Ret = SRef<Slice<T>>>,
    A: IntoExternArg<AType> + 'o,
    B: IntoExternArg<BType> + 'o,
    AType: StagedType,
    BType: StagedType,
    T: CopyType + ZeroValid + 'static,
{
    Lending::new(LentSliceIter {
        call: lending_call2(producer, a, b),
    })
}

/// The iterator of [`lent_slice_iter1`]: calls the producer when it opens.
pub struct LentSliceIter<H> {
    call: H,
}

impl<H, T> StagedIterator for LentSliceIter<H>
where
    H: Staged<Out = SRef<Slice<T>>> + 'static,
    T: CopyType + ZeroValid + 'static,
{
    type Item = T;
    type Cursor = <SliceIter<T, Var<SRef<Slice<T>>>> as StagedIterator>::Cursor;

    fn open(self, ctx: &Ctx) -> Self::Cursor {
        let slice = ctx.bind(self.call);
        SliceIter::new(slice).open(ctx)
    }
}

impl Ctx {
    /// Call `func(arg)`, which lends a reference, and stage `body` with it. `arg` (the
    /// owner) stays borrowed for the whole body. The body gets the [`LendResult`] handle
    /// for what `func` returns. See the [module](crate::lend) docs.
    pub fn lend1<S, A, AType, R>(
        &self,
        func: ExternRef<S>,
        arg: A,
        body: impl for<'b> FnOnce(&Ctx, <S::Ret as LendResult>::Lent<'b>) -> R,
    ) -> R
    where
        S: LendingExternFn<Args = (AType,)> + 'static,
        S::Ret: LendResult + 'static,
        A: IntoExternArg<AType>,
        A::Staged: 'static,
        AType: StagedType,
    {
        let call = lending_call1(func, arg);
        self.scope(|ctx| {
            let var = ctx.bind(call);
            body(ctx, S::Ret::lent(var, ArgToken(())))
        })
    }

    /// [`lend1`](Self::lend1) for a two-argument extern.
    pub fn lend2<S, A, B, AType, BType, R>(
        &self,
        func: ExternRef<S>,
        arg0: A,
        arg1: B,
        body: impl for<'b> FnOnce(&Ctx, <S::Ret as LendResult>::Lent<'b>) -> R,
    ) -> R
    where
        S: LendingExternFn<Args = (AType, BType)> + 'static,
        S::Ret: LendResult + 'static,
        A: IntoExternArg<AType>,
        B: IntoExternArg<BType>,
        A::Staged: 'static,
        B::Staged: 'static,
        AType: StagedType,
        BType: StagedType,
    {
        let call = lending_call2(func, arg0, arg1);
        self.scope(|ctx| {
            let var = ctx.bind(call);
            body(ctx, S::Ret::lent(var, ArgToken(())))
        })
    }
}
