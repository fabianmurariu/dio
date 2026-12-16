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
//! #[unsafe(no_mangle)]
//! pub extern "C" fn first(store: &Store) -> &i64 { &store.items[0] }
//!
//! #[extern_fn]
//! #[unsafe(no_mangle)]
//! pub extern "C" fn clear(store: &mut Store) { store.items.clear() }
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
//! #[unsafe(no_mangle)]
//! pub extern "C" fn first(store: &Store) -> &i64 { &store.items[0] }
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
//! #[unsafe(no_mangle)]
//! pub extern "C" fn first(store: &Store) -> &i64 { &store.items[0] }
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
//! #[unsafe(no_mangle)]
//! pub extern "C" fn first(store: &Store) -> &i64 { &store.items[0] }
//!
//! #[extern_fn]
//! #[unsafe(no_mangle)]
//! pub extern "C" fn read_first(value: &i64) -> i64 { *value }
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
        ArgToken, ExternArgCast, ExternRef, IntoExternArg, LendingExternFn, lending_call1,
        lending_call2,
    },
    opaque::Opaque,
    refer::{SRef, SRefMut},
    staged::{Var, VarUse},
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

impl Ctx {
    /// Call `func(arg)`, which lends a `&T`, and stage `body` with it. `arg` (the owner)
    /// stays borrowed for the whole body. See the [module](crate::lend) docs.
    pub fn lend1<S, A, AType, T, R>(
        &self,
        func: ExternRef<S>,
        arg: A,
        body: impl for<'b> FnOnce(&Ctx, Lent<'b, T>) -> R,
    ) -> R
    where
        S: LendingExternFn<Args = (AType,), Ret = SRef<T>> + 'static,
        A: IntoExternArg<AType>,
        A::Staged: 'static,
        AType: StagedType,
        T: StagedType + 'static,
    {
        let call = lending_call1(func, arg);
        self.scope(|ctx| {
            let var = ctx.bind(call);
            body(
                ctx,
                Lent {
                    var,
                    _brand: PhantomData,
                },
            )
        })
    }

    /// [`lend1`](Self::lend1) for a two-argument extern.
    pub fn lend2<S, A, B, AType, BType, T, R>(
        &self,
        func: ExternRef<S>,
        arg0: A,
        arg1: B,
        body: impl for<'b> FnOnce(&Ctx, Lent<'b, T>) -> R,
    ) -> R
    where
        S: LendingExternFn<Args = (AType, BType), Ret = SRef<T>> + 'static,
        A: IntoExternArg<AType>,
        B: IntoExternArg<BType>,
        A::Staged: 'static,
        B::Staged: 'static,
        AType: StagedType,
        BType: StagedType,
        T: StagedType + 'static,
    {
        let call = lending_call2(func, arg0, arg1);
        self.scope(|ctx| {
            let var = ctx.bind(call);
            body(
                ctx,
                Lent {
                    var,
                    _brand: PhantomData,
                },
            )
        })
    }

    /// [`lend1`](Self::lend1) for an extern that lends a `&mut T`.
    pub fn lend_mut1<S, A, AType, T, R>(
        &self,
        func: ExternRef<S>,
        arg: A,
        body: impl for<'b> FnOnce(&Ctx, LentMut<'b, T>) -> R,
    ) -> R
    where
        S: LendingExternFn<Args = (AType,), Ret = SRefMut<T>> + 'static,
        A: IntoExternArg<AType>,
        A::Staged: 'static,
        AType: StagedType,
        T: StagedType + 'static,
    {
        let call = lending_call1(func, arg);
        self.scope(|ctx| {
            let var = ctx.bind(call);
            body(
                ctx,
                LentMut {
                    var,
                    _brand: PhantomData,
                },
            )
        })
    }

    /// [`lend1`](Self::lend1) for a two-argument extern that lends a `&mut T`.
    pub fn lend_mut2<S, A, B, AType, BType, T, R>(
        &self,
        func: ExternRef<S>,
        arg0: A,
        arg1: B,
        body: impl for<'b> FnOnce(&Ctx, LentMut<'b, T>) -> R,
    ) -> R
    where
        S: LendingExternFn<Args = (AType, BType), Ret = SRefMut<T>> + 'static,
        A: IntoExternArg<AType>,
        B: IntoExternArg<BType>,
        A::Staged: 'static,
        B::Staged: 'static,
        AType: StagedType,
        BType: StagedType,
        T: StagedType + 'static,
    {
        let call = lending_call2(func, arg0, arg1);
        self.scope(|ctx| {
            let var = ctx.bind(call);
            body(
                ctx,
                LentMut {
                    var,
                    _brand: PhantomData,
                },
            )
        })
    }
}
