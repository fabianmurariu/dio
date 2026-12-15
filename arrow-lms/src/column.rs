//! A column under a row brand: an array read at [`Idx`]s with no check and no `unsafe`.
//!
//! An array's rows are indexed like a slice's elements, so they take the same branded
//! indices (`rust_lms::index`). [`Column<'s, A>`] is an array that has at least the rows
//! of an [`Indices<'s>`]: read at one of its indices, a row is in bounds by construction.
//! There are two ways to one:
//!
//! - [`ColumnOps::column`] puts any array under a row range, comparing their lengths
//!   once — one compare per column, none per row;
//! - [`SchemaBatch::rows`](crate::SchemaBatch::rows) gives a batch's rows, and each of
//!   its columns comes under them with no compare at all: every column of a batch has
//!   its row count ([`SchemaBatch::new`](crate::SchemaBatch::new)'s contract).
//!
//! ```ignore
//! batch.rows(ctx, |ctx, rows| {
//!     let n = rows.column::<FfiPrimArray<i64>>(ctx, 0);
//!     let total = ctx.var(0i64);
//!     rows.for_each_index(ctx, |ctx, i| {
//!         n.get(i).eliminate(ctx, |ctx, v| ctx.store(total, total + v), |_| {});
//!     });
//!     total
//! })
//! ```

use std::marker::PhantomData;

use rust_lms::prelude::*;

use crate::array::{ArrowArray, ArrowNative, FfiBoolArray, FfiPrimArray};

/// An invariant lifetime, as `rust_lms`'s brands.
type Brand<'s> = PhantomData<fn(&'s ()) -> &'s ()>;

/// An array with at least the rows of [`Indices<'s>`](Indices). See the
/// [module docs](self). Not `Clone`: a column is used where it was made.
pub struct Column<'s, A: ArrowArray> {
    array: Var<SRef<A>>,
    _brand: Brand<'s>,
}

/// An array whose value at a null row is merely unspecified, not unreadable: a
/// primitive's slot, a Boolean's bit. A byte view's is not, so its rows are read only
/// through [`Column::get`].
pub trait DenseArray: ArrowArray {}

impl<T: ArrowNative> DenseArray for FfiPrimArray<T> {}
impl DenseArray for FfiBoolArray {}

impl<'s, A: ArrowArray> Column<'s, A> {
    /// `array`, which has at least the rows of `'s`: the caller's claim.
    fn new(ctx: &Ctx, array: impl Staged<Out = SRef<A>> + 'static) -> Self {
        Column {
            array: ctx.bind(array),
            _brand: PhantomData,
        }
    }

    /// The array, in a fresh variable.
    pub fn array(&self, ctx: &Ctx) -> Var<SRef<A>> {
        ctx.bind(self.array)
    }

    /// The array's null count.
    pub fn null_count(&self) -> impl Staged<Out = u64> + Clone + use<A> {
        A::validity_of(ref_as_ptr(self.array)).null_count()
    }

    /// Whether row `i` is valid.
    pub fn is_valid(&self, i: Idx<'s, '_>) -> impl Staged<Out = bool> + Clone + use<A> {
        // SAFETY: `i` is a row of `'s`, and the array has at least those rows.
        unsafe { A::validity_of(ref_as_ptr(self.array)).is_valid(i.value()) }
    }

    /// Row `i`'s value when it is valid.
    pub fn get(&self, i: Idx<'s, '_>) -> impl StagedOpt<Item = A::Value> + use<A>
    where
        A::Value: 'static,
    {
        // SAFETY: `i` is a row of the array (as `is_valid`), and the value is read only
        // when the row is valid: `then_some` evaluates it on that branch alone.
        let value = unsafe { A::value_of(ref_as_ptr(self.array), i.value()) };
        self.is_valid(i).then_some(value)
    }

    /// Row `i`'s value, valid or not: at a null row it is unspecified.
    pub fn value(&self, i: Idx<'s, '_>) -> impl Staged<Out = A::Value> + Clone + use<A>
    where
        A: DenseArray,
    {
        // SAFETY: `i` is a row of the array (as `is_valid`); a dense array's value at a
        // null row is readable.
        unsafe { A::value_of(ref_as_ptr(self.array), i.value()) }
    }
}

/// Arrays under a row range: [`column`](Self::column) on [`Indices`].
pub trait ColumnOps<'s> {
    /// Run `body` with `array` as a [`Column`] of these rows, when it has at least as
    /// many. Otherwise nothing runs.
    fn column<A, P, F>(&self, ctx: &Ctx, array: P, body: F)
    where
        A: ArrowArray,
        P: Staged<Out = SRef<A>> + Clone + 'static,
        F: FnOnce(&Ctx, &Column<'s, A>),
    {
        self.column_else(ctx, array, body, |_| {});
    }

    /// [`column`](Self::column), running `otherwise` when `array` is shorter.
    fn column_else<A, P, F, E>(&self, ctx: &Ctx, array: P, body: F, otherwise: E)
    where
        A: ArrowArray,
        P: Staged<Out = SRef<A>> + Clone + 'static,
        F: FnOnce(&Ctx, &Column<'s, A>),
        E: FnOnce(&Ctx);
}

impl<'s> ColumnOps<'s> for Indices<'s> {
    fn column_else<A, P, F, E>(&self, ctx: &Ctx, array: P, body: F, otherwise: E)
    where
        A: ArrowArray,
        P: Staged<Out = SRef<A>> + Clone + 'static,
        F: FnOnce(&Ctx, &Column<'s, A>),
        E: FnOnce(&Ctx),
    {
        let array = ctx.bind(array);
        let fits = ge(A::len_of(ref_as_ptr(array)), self.len());
        ctx.if_then_else(
            fits,
            move |ctx| body(ctx, &Column::new(ctx, array)),
            otherwise,
        );
    }
}

/// A batch's rows: their [`Indices`] (by `Deref`), and its columns under them with no
/// check. Lent by [`SchemaBatch::rows`](crate::SchemaBatch::rows).
pub struct BatchRows<'s, 'r, B> {
    pub(crate) rows: &'r Indices<'s>,
    pub(crate) batch: &'r crate::SchemaBatch<B>,
}

impl<'s, B> std::ops::Deref for BatchRows<'s, '_, B> {
    type Target = Indices<'s>;

    fn deref(&self) -> &Indices<'s> {
        self.rows
    }
}

impl<'s, B: crate::FfiBatchOps> BatchRows<'s, '_, B> {
    /// Column `index`, read as an `A`, under these rows: no check, every column of the
    /// batch has its row count.
    ///
    /// # Panics
    ///
    /// While staging, as [`SchemaBatch::column`](crate::SchemaBatch::column).
    pub fn column<A: ArrowArray>(&self, ctx: &Ctx, index: usize) -> Column<'s, A> {
        // The batch's row count is `'s`'s length (`SchemaBatch::rows`), and every column
        // has as many rows (`SchemaBatch::new`).
        Column::new(ctx, self.batch.column::<A>(index))
    }
}
