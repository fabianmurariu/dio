//! Opaque external iterators: drive a heap-allocated Rust iterator from staged code
//! through extern calls.
//!
//! A producer extern returns the iterator as an [`OwnedIter<T>`] (or an
//! [`OwnedExactIter<T>`], which also knows its length). The kind (the returned type)
//! supplies the `next`/`drop` (and `len`/`next_value`) externs that drive it, so the
//! staged iterator is safe to build: the producer's return type says what the handle is.
//!
//! ```ignore
//! #[extern_fn]
//! pub fn all_nodes(g: &Graph) -> OwnedIter<u64> {
//!     OwnedIter::new(g.node_ids())                                // a `'static` iterator
//! }
//!
//! let all_nodes = compiler.extern_fn::<AllNodesExtern>();
//! let nodes = compiler.opaque_iter_fns::<OwnedIter<u64>>();     // next + drop
//! let f = compiler.fun1("count", move |ctx, g: Var<SRef<Opaque<Graph>>>| {
//!     nodes.iter1(all_nodes, g).count(ctx)
//! });
//! ```
//!
//! **The iterator calls its producer.** The handle never becomes a staged value the
//! kernel holds: a staged value is used once while staging, but code in a loop runs many
//! times, and a handle held outside the loop would be freed once per iteration.
//!
//! **Single-pass:** an external iterator is consumed once, so each source drives
//! exactly one terminal (no `zip`/replay). The handle is freed by `drop` on
//! every loop exit, including early `break` from `any`/`find`/`take_while`.

use std::{marker::PhantomData, ptr::NonNull};

use crate::{
    control::not,
    ctx::Ctx,
    ffi::{
        CallExtern1, CallExtern2, ExternArgCast, ExternFn, ExternRef, IntoExternArg,
        LendingExternFn, SafeExternFn, call_extern1, call_extern1_unchecked, call_extern2,
        lending_call1, lending_call2, stack_array,
    },
    label::{Label, zeroed},
    num::{add, ge},
    opaque::Opaque,
    option::{COption, COptionType, is_none, payload_unchecked},
    refer::{SMutPtr, SRefMut, load_mut, ptr_cast_mut, ptr_is_null},
    staged::{RawValue, SigSpec, Staged, Value, ValueId, Var},
    types::{CopyType, ScalarType, StagedType},
};

use super::traits::{Close, Cursor, StagedIterator};

/// The staged type of an opaque iterator handle inside rust-lms: a thin `*mut ()`.
pub type OpaqueHandle = SMutPtr<()>;

type Rt<T> = <T as StagedType>::RuntimeValue;
type DynBox<T> = Box<dyn Iterator<Item = Rt<T>>>;
type DynExactBox<T> = Box<dyn ExactSizeIterator<Item = Rt<T>>>;

// =============================================================================
// What a producer returns
// =============================================================================

/// An iterator over `T`s that a producer extern hands to a kernel, which drives it and
/// drops it. Owned: dropping it on the host (a producer that never returns it) frees it.
///
/// One thin pointer (`Box<Box<dyn Iterator>>`). Not `Copy`, and a kernel can neither
/// store it, return it, nor take it as an argument: only the [`OpaqueIterFns`] that
/// called its producer drives it.
#[repr(transparent)]
pub struct OwnedIter<T: OpaqueIterItem> {
    raw: NonNull<DynBox<T>>,
}

impl<T: OpaqueIterItem> OwnedIter<T> {
    /// `it`, which owns what it reads. An iterator that borrows is a [`BorrowedIter`]:
    ///
    /// ```compile_fail
    /// use rust_lms::prelude::*;
    ///
    /// fn producer(data: &[u64]) -> OwnedIter<u64> {
    ///     OwnedIter::new(data.iter().copied()) // error: `data` must be 'static
    /// }
    /// ```
    pub fn new(it: impl Iterator<Item = Rt<T>> + 'static) -> Self {
        Self::from_box(Box::new(it))
    }

    /// `it`, which borrows host data: what [`BorrowedIter::new`] makes, keeping `'a`.
    ///
    /// # Safety
    ///
    /// Everything `it` borrows stays valid, and is changed by nothing `it` does not
    /// expect, until the kernel drops it, which it does before its call returns. The
    /// producer's arguments are borrowed only for its own call, so this is the
    /// producer's claim about the kernel: in particular, no call the kernel makes while
    /// it iterates takes `&mut` to, or frees, what `it` borrows.
    pub(crate) unsafe fn borrowing<'a>(it: impl Iterator<Item = Rt<T>> + 'a) -> Self {
        let it: Box<dyn Iterator<Item = Rt<T>> + 'a> = Box::new(it);
        // SAFETY: only the trait object's lifetime bound changes, so the layout is the
        // same; the caller keeps what it borrows valid until it is dropped.
        Self::from_box(unsafe {
            std::mem::transmute::<Box<dyn Iterator<Item = Rt<T>> + 'a>, DynBox<T>>(it)
        })
    }

    fn from_box(it: DynBox<T>) -> Self {
        Self {
            raw: NonNull::from(Box::leak(Box::new(it))),
        }
    }
}

impl<T: OpaqueIterItem> Drop for OwnedIter<T> {
    fn drop(&mut self) {
        // SAFETY: `raw` is the box `from_box` leaked, owned by `self`.
        drop(unsafe { Box::from_raw(self.raw.as_ptr()) });
    }
}

/// An [`OwnedIter`] that knows its length: the kernel runs a counted loop, and its
/// `count` is one call.
#[repr(transparent)]
pub struct OwnedExactIter<T: OpaqueIterItem> {
    raw: NonNull<DynExactBox<T>>,
}

impl<T: OpaqueIterItem> OwnedExactIter<T> {
    /// `it`, which owns what it reads.
    pub fn new(it: impl ExactSizeIterator<Item = Rt<T>> + 'static) -> Self {
        Self::from_box(Box::new(it))
    }

    /// `it`, which borrows host data.
    ///
    /// # Safety
    ///
    /// As [`OwnedIter::borrowing`].
    pub(crate) unsafe fn borrowing<'a>(it: impl ExactSizeIterator<Item = Rt<T>> + 'a) -> Self {
        let it: Box<dyn ExactSizeIterator<Item = Rt<T>> + 'a> = Box::new(it);
        // SAFETY: as in `OwnedIter::borrowing`.
        Self::from_box(unsafe {
            std::mem::transmute::<Box<dyn ExactSizeIterator<Item = Rt<T>> + 'a>, DynExactBox<T>>(it)
        })
    }

    fn from_box(it: DynExactBox<T>) -> Self {
        Self {
            raw: NonNull::from(Box::leak(Box::new(it))),
        }
    }
}

impl<T: OpaqueIterItem> Drop for OwnedExactIter<T> {
    fn drop(&mut self) {
        // SAFETY: `raw` is the box `from_box` leaked, owned by `self`.
        drop(unsafe { Box::from_raw(self.raw.as_ptr()) });
    }
}

/// An iterator over `T`s that borrows host data for `'a`, typically what its producer
/// was given: `fn nodes(g: &Graph) -> BorrowedIter<'_, u64>`. Such a producer is a
/// [`LendingExternFn`], driven by [`OpaqueIterFns::iter1_lent`], which keeps its
/// argument borrowed while the kernel iterates. Otherwise as [`OwnedIter`].
///
/// [`LendingExternFn`]: crate::ffi::LendingExternFn
#[repr(transparent)]
pub struct BorrowedIter<'a, T: OpaqueIterItem> {
    inner: OwnedIter<T>,
    _borrow: PhantomData<&'a ()>,
}

impl<'a, T: OpaqueIterItem> BorrowedIter<'a, T> {
    /// `it`, which may borrow for `'a`.
    pub fn new(it: impl Iterator<Item = Rt<T>> + 'a) -> Self {
        Self {
            // SAFETY: `'a` stays in this type: the producer's result borrows its argument
            // for `'a`, and the kernel drops this before that argument is used again
            // (`iter1_lent` keeps it borrowed until then).
            inner: unsafe { OwnedIter::borrowing(it) },
            _borrow: PhantomData,
        }
    }
}

/// A [`BorrowedIter`] that knows its length (see [`OwnedExactIter`]).
#[repr(transparent)]
pub struct BorrowedExactIter<'a, T: OpaqueIterItem> {
    inner: OwnedExactIter<T>,
    _borrow: PhantomData<&'a ()>,
}

impl<'a, T: OpaqueIterItem> BorrowedExactIter<'a, T> {
    /// `it`, which may borrow for `'a`.
    pub fn new(it: impl ExactSizeIterator<Item = Rt<T>> + 'a) -> Self {
        Self {
            // SAFETY: as in `BorrowedIter::new`.
            inner: unsafe { OwnedExactIter::borrowing(it) },
            _borrow: PhantomData,
        }
    }
}

// SAFETY: transparent over `OwnedIter<T>` / `OwnedExactIter<T>`, one pointer. A staged
// type has no lifetime: the kind is the `'static` one, and the borrow is kept by
// `iter1_lent` (the `'_` an extern returns is staged as `'static`).
unsafe impl<T: OpaqueIterItem> StagedType for BorrowedIter<'static, T> {
    type RuntimeValue = Self;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
}

// SAFETY: as for `BorrowedIter`.
unsafe impl<T: OpaqueIterItem> StagedType for BorrowedExactIter<'static, T> {
    type RuntimeValue = Self;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
}

// SAFETY: each is one non-null pointer, as `SMutPtr<()>` is. Neither is `CopyType`,
// `ZeroValid`, `ConstantType`, `RuntimeParam` nor `RuntimeResult`: a kernel gets one only
// from its producer's call, and the iterator that made the call consumes it.
unsafe impl<T: OpaqueIterItem> StagedType for OwnedIter<T> {
    type RuntimeValue = Self;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
}

// SAFETY: as for `OwnedIter`.
unsafe impl<T: OpaqueIterItem> StagedType for OwnedExactIter<T> {
    type RuntimeValue = Self;

    fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
}

// =============================================================================
// Kinds: the externs that drive what a producer returns
// =============================================================================

mod kind_sealed {
    pub trait Sealed {}
}

/// What a producer returns, with the `next`/`drop` externs that drive it: [`OwnedIter`]
/// and [`OwnedExactIter`]. Sealed: the externs must match the handle.
pub trait OpaqueIterKind: StagedType + kind_sealed::Sealed + 'static {
    /// The element type returned by `next`.
    type Item: OpaqueIterItem;
    #[doc(hidden)]
    type Next: ExternFn<Args = (OpaqueHandle,), Ret = COptionType<Self::Item>>;
    #[doc(hidden)]
    type Drop: ExternFn<Args = (OpaqueHandle,), Ret = ()>;
}

/// An [`OpaqueIterKind`] that also knows its length: a counted loop and a one-call
/// `count`. Sealed: [`OwnedExactIter`].
pub trait ExactSizeOpaqueIterKind: OpaqueIterKind {
    #[doc(hidden)]
    type Len: ExternFn<Args = (OpaqueHandle,), Ret = u64>;
    /// `next_value(it) -> Item`, called at most `len` times.
    #[doc(hidden)]
    type NextValue: ExternFn<Args = (OpaqueHandle,), Ret = Self::Item>;
}

impl<T: OpaqueIterItem> kind_sealed::Sealed for OwnedIter<T> {}
impl<T: OpaqueIterItem> kind_sealed::Sealed for OwnedExactIter<T> {}

impl<T: OpaqueIterItem> OpaqueIterKind for OwnedIter<T> {
    type Item = T;
    type Next = DynNext<T>;
    type Drop = DynDrop<T>;
}

impl<T: OpaqueIterItem> OpaqueIterKind for OwnedExactIter<T> {
    type Item = T;
    type Next = DynExactNext<T>;
    type Drop = DynExactDrop<T>;
}

impl<T: OpaqueIterItem> ExactSizeOpaqueIterKind for OwnedExactIter<T> {
    type Len = DynLen<T>;
    type NextValue = DynNextValue<T>;
}

// A borrowed iterator is an owned one's box, with the same externs.
impl<T: OpaqueIterItem> kind_sealed::Sealed for BorrowedIter<'static, T> {}
impl<T: OpaqueIterItem> kind_sealed::Sealed for BorrowedExactIter<'static, T> {}

impl<T: OpaqueIterItem> OpaqueIterKind for BorrowedIter<'static, T> {
    type Item = T;
    type Next = DynNext<T>;
    type Drop = DynDrop<T>;
}

impl<T: OpaqueIterItem> OpaqueIterKind for BorrowedExactIter<'static, T> {
    type Item = T;
    type Next = DynExactNext<T>;
    type Drop = DynExactDrop<T>;
}

impl<T: OpaqueIterItem> ExactSizeOpaqueIterKind for BorrowedExactIter<'static, T> {
    type Len = DynLen<T>;
    type NextValue = DynNextValue<T>;
}

// =============================================================================
// Resolved fn bundles (extern refs obtained from the Compiler, once)
// =============================================================================

/// `next`/`drop` extern refs for a kind, obtained via
/// [`Compiler::opaque_iter_fns`]. `Copy`, so capture it into a kernel closure.
pub struct OpaqueIterFns<K: OpaqueIterKind> {
    next: ExternRef<K::Next>,
    drop: ExternRef<K::Drop>,
}

impl<K: OpaqueIterKind> Clone for OpaqueIterFns<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K: OpaqueIterKind> Copy for OpaqueIterFns<K> {}

impl<K: OpaqueIterKind> OpaqueIterFns<K> {
    /// The iterator `producer(a)` returns, called once per traversal.
    pub fn iter1<P, A, AType>(
        self,
        producer: ExternRef<P>,
        a: A,
    ) -> OpaqueIter<K, CallExtern1<P, A::Staged>>
    where
        P: SafeExternFn<Args = (AType,), Ret = K>,
        A: IntoExternArg<AType>,
        AType: StagedType,
    {
        self.source(call_extern1(producer, a))
    }

    /// The iterator `producer(a, b)` returns, called once per traversal.
    pub fn iter2<P, A, B, AType, BType>(
        self,
        producer: ExternRef<P>,
        a: A,
        b: B,
    ) -> OpaqueIter<K, CallExtern2<P, A::Staged, B::Staged>>
    where
        P: SafeExternFn<Args = (AType, BType), Ret = K>,
        A: IntoExternArg<AType>,
        B: IntoExternArg<BType>,
        AType: StagedType,
        BType: StagedType,
    {
        self.source(call_extern2(producer, a, b))
    }

    /// The iterator `producer(a)` lends: it borrows from `a`, which stays borrowed (at
    /// stage 0) until the iterator is consumed, so nothing the kernel does while it
    /// iterates can use `a`.
    pub fn iter1_lent<'o, P, A, AType>(
        self,
        producer: ExternRef<P>,
        a: A,
    ) -> Lending<'o, OpaqueIter<K, CallExtern1<P, A::Staged>>>
    where
        P: LendingExternFn<Args = (AType,), Ret = K>,
        A: IntoExternArg<AType> + 'o,
        AType: StagedType,
    {
        Lending::new(self.source(lending_call1(producer, a)))
    }

    /// The iterator `producer(a, b)` lends (see [`iter1_lent`](Self::iter1_lent)).
    #[allow(clippy::type_complexity)]
    pub fn iter2_lent<'o, P, A, B, AType, BType>(
        self,
        producer: ExternRef<P>,
        a: A,
        b: B,
    ) -> Lending<'o, OpaqueIter<K, CallExtern2<P, A::Staged, B::Staged>>>
    where
        P: LendingExternFn<Args = (AType, BType), Ret = K>,
        A: IntoExternArg<AType> + 'o,
        B: IntoExternArg<BType> + 'o,
        AType: StagedType,
        BType: StagedType,
    {
        Lending::new(self.source(lending_call2(producer, a, b)))
    }

    fn source<H: Staged<Out = K>>(self, call: H) -> OpaqueIter<K, H> {
        OpaqueIter {
            call,
            next: self.next,
            drop: self.drop,
            _kind: PhantomData,
        }
    }
}

/// `len`/`next_value`/`drop` extern refs for an ExactSize kind, via
/// [`Compiler::exact_opaque_iter_fns`].
pub struct ExactSizeOpaqueIterFns<K: ExactSizeOpaqueIterKind> {
    len: ExternRef<K::Len>,
    next_value: ExternRef<K::NextValue>,
    drop: ExternRef<K::Drop>,
}

impl<K: ExactSizeOpaqueIterKind> Clone for ExactSizeOpaqueIterFns<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K: ExactSizeOpaqueIterKind> Copy for ExactSizeOpaqueIterFns<K> {}

impl<K: ExactSizeOpaqueIterKind> ExactSizeOpaqueIterFns<K> {
    /// The iterator `producer(a)` returns, as a counted loop.
    pub fn iter1<P, A, AType>(
        self,
        producer: ExternRef<P>,
        a: A,
    ) -> ExactSizeOpaqueIter<K, CallExtern1<P, A::Staged>>
    where
        P: SafeExternFn<Args = (AType,), Ret = K>,
        A: IntoExternArg<AType>,
        AType: StagedType,
    {
        self.source(call_extern1(producer, a))
    }

    /// The iterator `producer(a, b)` returns, as a counted loop.
    pub fn iter2<P, A, B, AType, BType>(
        self,
        producer: ExternRef<P>,
        a: A,
        b: B,
    ) -> ExactSizeOpaqueIter<K, CallExtern2<P, A::Staged, B::Staged>>
    where
        P: SafeExternFn<Args = (AType, BType), Ret = K>,
        A: IntoExternArg<AType>,
        B: IntoExternArg<BType>,
        AType: StagedType,
        BType: StagedType,
    {
        self.source(call_extern2(producer, a, b))
    }

    /// The iterator `producer(a)` lends: it borrows from `a`, which stays borrowed (at
    /// stage 0) until the iterator is consumed, so nothing the kernel does while it
    /// iterates can use `a`.
    pub fn iter1_lent<'o, P, A, AType>(
        self,
        producer: ExternRef<P>,
        a: A,
    ) -> Lending<'o, ExactSizeOpaqueIter<K, CallExtern1<P, A::Staged>>>
    where
        P: LendingExternFn<Args = (AType,), Ret = K>,
        A: IntoExternArg<AType> + 'o,
        AType: StagedType,
    {
        Lending::new(self.source(lending_call1(producer, a)))
    }

    /// The iterator `producer(a, b)` lends (see [`iter1_lent`](Self::iter1_lent)).
    #[allow(clippy::type_complexity)]
    pub fn iter2_lent<'o, P, A, B, AType, BType>(
        self,
        producer: ExternRef<P>,
        a: A,
        b: B,
    ) -> Lending<'o, ExactSizeOpaqueIter<K, CallExtern2<P, A::Staged, B::Staged>>>
    where
        P: LendingExternFn<Args = (AType, BType), Ret = K>,
        A: IntoExternArg<AType> + 'o,
        B: IntoExternArg<BType> + 'o,
        AType: StagedType,
        BType: StagedType,
    {
        Lending::new(self.source(lending_call2(producer, a, b)))
    }

    fn source<H: Staged<Out = K>>(self, call: H) -> ExactSizeOpaqueIter<K, H> {
        ExactSizeOpaqueIter {
            call,
            len: self.len,
            next_value: self.next_value,
            drop: self.drop,
            _kind: PhantomData,
        }
    }
}

impl Compiler {
    /// Register a kind's `next`/`drop` externs and bundle their refs.
    pub fn opaque_iter_fns<K: OpaqueIterKind>(&mut self) -> OpaqueIterFns<K> {
        OpaqueIterFns {
            next: self.extern_fn::<K::Next>(),
            drop: self.extern_fn::<K::Drop>(),
        }
    }

    /// Register an ExactSize kind's `len`/`next_value`/`drop` externs.
    pub fn exact_opaque_iter_fns<K: ExactSizeOpaqueIterKind>(
        &mut self,
    ) -> ExactSizeOpaqueIterFns<K> {
        ExactSizeOpaqueIterFns {
            len: self.extern_fn::<K::Len>(),
            next_value: self.extern_fn::<K::NextValue>(),
            drop: self.extern_fn::<K::Drop>(),
        }
    }
}

/// Bind the producer's result as the handle the kind's externs take: the call is made
/// here, once per traversal, and its result is used by nothing else.
fn bind_handle<K: OpaqueIterKind, H: Staged<Out = K> + 'static>(
    ctx: &Ctx,
    call: H,
) -> Var<OpaqueHandle> {
    ctx.bind(ExternArgCast::<H, OpaqueHandle>::new(call))
}

// =============================================================================
// OpaqueIter: next/drop source (storage-pointer loop)
// =============================================================================

/// An iterator that borrows from its producer's arguments: it keeps them borrowed (at
/// stage 0) for `'o`, until it is consumed. Otherwise the iterator it wraps.
///
/// So nothing staged while it is open can use the owner, in its body or between its
/// creation and its use:
///
/// ```compile_fail
/// use rust_lms::{prelude::*, refer::SRefMut};
/// # fn main() {}
/// pub struct Store { items: Vec<i64> }
///
/// #[extern_fn]
/// pub fn items(store: &Store) -> BorrowedIter<'_, i64> {
///     BorrowedIter::new(store.items.iter().copied())
/// }
///
/// #[extern_fn]
/// pub fn clear(store: &mut Store) { store.items.clear() }
///
/// fn kernel(c: &mut Compiler) {
///     let (items, clear) = (c.extern_fn::<ItemsExtern>(), c.extern_fn::<ClearExtern>());
///     let it = c.opaque_iter_fns::<BorrowedIter<'static, i64>>();
///     c.fun1("k", move |ctx, mut store: Var<SRefMut<Opaque<Store>>>| {
///         it.iter1_lent(items, &mut store).for_each(ctx, |ctx, _| {
///             ctx.emit(call_extern1(clear, &mut store)); // error: `store` is lent
///         });
///         Const::<()>::new(())
///     });
/// }
/// ```
pub struct Lending<'o, I> {
    iter: I,
    _borrow: PhantomData<&'o mut ()>,
}

impl<I> Lending<'_, I> {
    pub(crate) fn new(iter: I) -> Self {
        Self {
            iter,
            _borrow: PhantomData,
        }
    }
}

impl<I: StagedIterator> StagedIterator for Lending<'_, I> {
    type Item = I::Item;
    type Cursor = I::Cursor;

    fn open(self, ctx: &Ctx) -> I::Cursor {
        self.iter.open(ctx)
    }
}

impl<I: StagedIterator> super::IntoStagedIterator for Lending<'_, I> {
    type Iter = Self;

    fn staged_iter(self) -> Self {
        self
    }
}

impl<K, H> Lending<'_, ExactSizeOpaqueIter<K, H>>
where
    K: ExactSizeOpaqueIterKind,
    H: Staged<Out = K> + 'static,
{
    /// The element count (see [`ExactSizeOpaqueIter::count`]).
    pub fn count(self, ctx: &Ctx) -> Var<u64> {
        self.iter.count(ctx)
    }
}

/// A [`StagedIterator`] over the iterator a producer returns, driven by `next`/`drop`.
pub struct OpaqueIter<K: OpaqueIterKind, H> {
    call: H,
    next: ExternRef<K::Next>,
    drop: ExternRef<K::Drop>,
    _kind: PhantomData<K>,
}

impl<K, H> StagedIterator for OpaqueIter<K, H>
where
    K: OpaqueIterKind,
    H: Staged<Out = K> + 'static,
{
    type Item = K::Item;
    type Cursor = OpaqueCursor<K>;

    fn open(self, ctx: &Ctx) -> OpaqueCursor<K> {
        // Call the producer once; every step and the final drop use its handle.
        OpaqueCursor {
            handle: bind_handle(ctx, self.call),
            next: self.next,
            drop: self.drop,
        }
    }
}

/// The cursor of an [`OpaqueIter`]: one `next` extern call per step.
pub struct OpaqueCursor<K: OpaqueIterKind> {
    handle: Var<OpaqueHandle>,
    next: ExternRef<K::Next>,
    drop: ExternRef<K::Drop>,
}

impl<K: OpaqueIterKind> Cursor for OpaqueCursor<K> {
    type Item = K::Item;
    type Close = DropHandle<K::Drop>;

    /// ```text
    /// opt = next(h)              ; Rust thunk writes COption<Item>
    /// if opt is None → done
    /// elem = opt.payload
    /// ```
    fn next(self, ctx: &Ctx, done: Label<'_>) -> (Var<K::Item>, Self::Close) {
        // A closed handle is null (see `DropHandle::close`): it has no more items.
        ctx.exit_if(ptr_is_null(self.handle), done);
        // SAFETY: `handle` is non-null, so it is the live handle of `K` the producer
        // returned: `DropHandle::close` nulls it when it frees it.
        let mut opt = ctx.bind(unsafe {
            call_extern1_unchecked::<K::Next, _, OpaqueHandle>(self.next, self.handle)
        });
        ctx.exit_if(is_none(opt.reborrow()), done);
        // SAFETY: the exit above leaves only the `Some` path.
        let elem = ctx.bind(unsafe { payload_unchecked(opt) });
        (
            elem,
            DropHandle {
                handle: self.handle,
                drop: self.drop,
            },
        )
    }
}

/// Frees an opaque iterator handle: the `drop` extern, emitted once after the
/// loop — reached by exhaustion and by any early `break_loop` alike.
pub struct DropHandle<D: ExternFn> {
    handle: Var<OpaqueHandle>,
    drop: ExternRef<D>,
}

impl<D: ExternFn> Clone for DropHandle<D> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<D: ExternFn> Copy for DropHandle<D> {}

impl<D> Close for DropHandle<D>
where
    D: ExternFn<Args = (OpaqueHandle,), Ret = ()> + 'static,
{
    /// Idempotent: frees a live handle and nulls it, so a second close (a copy of this
    /// one, or a close reached twice) does nothing, and a later `next` sees no items.
    fn close(self, ctx: &Ctx) {
        let (handle, drop) = (self.handle, self.drop);
        ctx.if_then(not(ptr_is_null(handle)), move |ctx| {
            // SAFETY: non-null, so the live handle; nulled right after.
            ctx.emit(unsafe { call_extern1_unchecked::<D, _, OpaqueHandle>(drop, handle) });
            ctx.store(handle, zeroed::<OpaqueHandle>());
        });
    }
}

// =============================================================================
// ExactSizeOpaqueIter: counted loop via len/next_value
// =============================================================================

/// A [`StagedIterator`] over the iterator a producer returns, with a known length:
/// a counted loop calling `next_value`, and a one-call [`count`](Self::count).
pub struct ExactSizeOpaqueIter<K: ExactSizeOpaqueIterKind, H> {
    call: H,
    len: ExternRef<K::Len>,
    next_value: ExternRef<K::NextValue>,
    drop: ExternRef<K::Drop>,
    _kind: PhantomData<K>,
}

impl<K, H> ExactSizeOpaqueIter<K, H>
where
    K: ExactSizeOpaqueIterKind,
    H: Staged<Out = K> + 'static,
{
    /// The element count: `len(it)`, then `drop(it)`, with no iteration.
    pub fn count(self, ctx: &Ctx) -> Var<u64> {
        let handle = bind_handle(ctx, self.call);
        // SAFETY: the live handle of `K` the producer just returned, dropped below.
        let n = ctx
            .bind(unsafe { call_extern1_unchecked::<K::Len, _, OpaqueHandle>(self.len, handle) });
        // SAFETY: the matching drop for the same live handle, which nothing uses after.
        ctx.emit(unsafe { call_extern1_unchecked::<K::Drop, _, OpaqueHandle>(self.drop, handle) });
        n
    }
}

impl<K, H> StagedIterator for ExactSizeOpaqueIter<K, H>
where
    K: ExactSizeOpaqueIterKind,
    H: Staged<Out = K> + 'static,
{
    type Item = K::Item;
    type Cursor = ExactSizeOpaqueCursor<K>;

    fn open(self, ctx: &Ctx) -> ExactSizeOpaqueCursor<K> {
        let handle = bind_handle(ctx, self.call);
        // SAFETY: the live handle of `K` the producer just returned.
        let len = ctx
            .bind(unsafe { call_extern1_unchecked::<K::Len, _, OpaqueHandle>(self.len, handle) });
        ExactSizeOpaqueCursor {
            handle,
            len,
            pos: ctx.var(0u64),
            next_value: self.next_value,
            drop: self.drop,
        }
    }
}

/// The cursor of an [`ExactSizeOpaqueIter`]: a counted loop over `next_value`.
///
/// Not random access — `next_value` can only advance — so a `zip` pulls it.
pub struct ExactSizeOpaqueCursor<K: ExactSizeOpaqueIterKind> {
    handle: Var<OpaqueHandle>,
    len: Var<u64>,
    pos: Var<u64>,
    next_value: ExternRef<K::NextValue>,
    drop: ExternRef<K::Drop>,
}

impl<K: ExactSizeOpaqueIterKind> Cursor for ExactSizeOpaqueCursor<K> {
    type Item = K::Item;
    type Close = DropHandle<K::Drop>;

    fn next(self, ctx: &Ctx, done: Label<'_>) -> (Var<K::Item>, Self::Close) {
        let pos = self.pos;
        ctx.exit_if(ge(pos, self.len), done);
        // A closed handle is null (see `DropHandle::close`).
        ctx.exit_if(ptr_is_null(self.handle), done);
        // SAFETY: the live handle (non-null), and `pos < len`, so `next_value` is never
        // called past the end.
        let elem = ctx.bind(unsafe {
            call_extern1_unchecked::<K::NextValue, _, OpaqueHandle>(self.next_value, self.handle)
        });
        ctx.store(pos, add(pos, 1u64));
        (
            elem,
            DropHandle {
                handle: self.handle,
                drop: self.drop,
            },
        )
    }
}

// =============================================================================
// The library's externs over `OwnedIter` / `OwnedExactIter`
// =============================================================================
//
// Monomorphized per item type. Structured values such as fat slices are reconstructed
// from the `COption<Item>` payload by the neutral layer.

/// A copyable staged item that can cross an opaque iterator's storage-pointer ABI.
pub trait OpaqueIterItem: StagedType + CopyType + Copy + 'static
where
    Self::RuntimeValue: Copy,
{
}

impl<T> OpaqueIterItem for T
where
    T: StagedType + CopyType + Copy + 'static,
    T::RuntimeValue: Copy,
{
}

// For all of the below: `it` is the pointer of a live `OwnedIter<T>` /
// `OwnedExactIter<T>` (a `Box<dyn ..>` behind a box), as the kind that names these fns
// requires, and each `*_drop` is called once, after which nothing uses it.

unsafe extern "C" fn dyn_next<T: Copy>(it: *mut ()) -> COption<T> {
    // SAFETY: `it` is a live iterator of this kind; a drop is its last use (above).
    unsafe { (*(it as *mut Box<dyn Iterator<Item = T>>)).next().into() }
}
unsafe extern "C" fn dyn_drop<T>(it: *mut ()) {
    // SAFETY: `it` is a live iterator of this kind; a drop is its last use (above).
    unsafe {
        drop(Box::from_raw(it as *mut Box<dyn Iterator<Item = T>>));
    }
}
unsafe extern "C" fn dyn_exact_next<T: Copy>(it: *mut ()) -> COption<T> {
    // SAFETY: `it` is a live iterator of this kind; a drop is its last use (above).
    unsafe {
        (*(it as *mut Box<dyn ExactSizeIterator<Item = T>>))
            .next()
            .into()
    }
}
unsafe extern "C" fn dyn_len<T>(it: *mut ()) -> u64 {
    // SAFETY: `it` is a live iterator of this kind; a drop is its last use (above).
    unsafe { (*(it as *mut Box<dyn ExactSizeIterator<Item = T>>)).len() as u64 }
}
unsafe extern "C" fn dyn_next_value<T>(it: *mut ()) -> T {
    // SAFETY: `it` is a live iterator of this kind; a drop is its last use (above).
    unsafe {
        (*(it as *mut Box<dyn ExactSizeIterator<Item = T>>))
            .next()
            .expect("next_value called past len")
    }
}
unsafe extern "C" fn dyn_exact_drop<T>(it: *mut ()) {
    // SAFETY: `it` is a live iterator of this kind; a drop is its last use (above).
    unsafe {
        drop(Box::from_raw(
            it as *mut Box<dyn ExactSizeIterator<Item = T>>,
        ));
    }
}

macro_rules! dyn_thunk {
    ($thunk:ident, $function:ident, $ret:ty) => {
        unsafe extern "C" fn $thunk<T: Copy>(input: *const u8, output: *mut u8) {
            // SAFETY: the kernel passes the address of its one argument, an `OpaqueHandle`
            // (`Args`), whose runtime value is a `*mut ()`.
            let input = unsafe { input.cast::<*mut ()>().read() };
            // SAFETY: the handle names an iterator of the kind `$function` expects (above).
            let result: $ret = unsafe { $function::<T>(input) };
            if std::mem::size_of::<$ret>() != 0 {
                // SAFETY: the kernel passes a slot sized and aligned for `Ret`.
                unsafe { output.cast::<$ret>().write(result) };
            }
        }
    };
}

dyn_thunk!(dyn_next_thunk, dyn_next, COption<T>);
dyn_thunk!(dyn_drop_thunk, dyn_drop, ());
dyn_thunk!(dyn_exact_next_thunk, dyn_exact_next, COption<T>);
dyn_thunk!(dyn_exact_drop_thunk, dyn_exact_drop, ());
dyn_thunk!(dyn_len_thunk, dyn_len, u64);
dyn_thunk!(dyn_next_value_thunk, dyn_next_value, T);

/// Generate a generic `ExternFn` marker over `T` for one of the library iterator
/// fns. The link name is disambiguated by the fn pointer at registration, so the
/// shared `NAME` across monomorphizations is fine. Every fn takes one `*mut ()`.
macro_rules! dyn_extern {
    ($Marker:ident, $name:ident, $thunk:ident, $ret_ty:ty) => {
        #[doc(hidden)]
        pub struct $Marker<T>(PhantomData<T>);
        // SAFETY: the thunk takes one `*mut ()` (`OpaqueHandle`) and writes a `$ret_ty`,
        // through the thunk ABI that `FN_PTR` is called with.
        unsafe impl<T> ExternFn for $Marker<T>
        where
            T: StagedType + Copy + 'static,
            T::RuntimeValue: Copy,
        {
            type Args = (OpaqueHandle,);
            type Ret = $ret_ty;
            const NAME: &'static str = stringify!($name);
            const FN_PTR: *const u8 = $thunk::<T::RuntimeValue> as *const u8;
        }
    };
}

dyn_extern!(DynNext, dyn_next, dyn_next_thunk, COptionType<T>);
dyn_extern!(DynDrop, dyn_drop, dyn_drop_thunk, ());
dyn_extern!(
    DynExactNext,
    dyn_exact_next,
    dyn_exact_next_thunk,
    COptionType<T>
);
dyn_extern!(DynExactDrop, dyn_exact_drop, dyn_exact_drop_thunk, ());
dyn_extern!(DynLen, dyn_len, dyn_len_thunk, u64);
dyn_extern!(DynNextValue, dyn_next_value, dyn_next_value_thunk, T);

// =============================================================================
// Reused-storage opaque iterators (no per-call allocation in nested loops)
// =============================================================================
//
// For `for n in nodes { for dst in neighbours(g, n) { .. } }`, the inner
// iterator is created once *per outer element*. Instead of boxing each time, we
// reserve one slot per nesting level (a JIT stack slot) and reconstruct the
// iterator in place. Because the slot is type-erased, it carries its own
// 2-entry vtable (`next`/`drop` fn pointers) that the producer fills.

use crate::{compiler::Compiler, staged::CompilationContext};
use std::mem::MaybeUninit;

/// Inline storage budget (bytes) for a reused-storage iterator. Iterators that
/// fit live in the slot (zero allocation); larger ones fall back to one heap box.
pub const OPAQUE_ITER_INLINE_CAP: usize = 256;

type SlotFn = unsafe extern "C" fn(*const u8, *mut u8);

/// The storage one reused-storage traversal keeps one iterator in: what a producer's
/// `init` extern receives (`&mut SlotInit<T>`) and fills with [`emplace`](Self::emplace).
///
/// Layout (`#[repr(C)]`, storage first so it gets the 16-byte alignment):
/// `[ storage: [u8; CAP] | next: fn | drop: fn | data: *mut u8 ]`.
/// `next`/`drop` are the hand-rolled mini-vtable `emplace` fills; `data` points into
/// `storage` (inline) or at a heap box (fallback). The kernel empties the vtable before
/// the producer runs, so a producer that emplaces nothing yields no items.
#[repr(C, align(16))]
pub struct SlotInit<T> {
    storage: [MaybeUninit<u8>; OPAQUE_ITER_INLINE_CAP],
    next: Option<SlotFn>,
    drop: Option<SlotFn>,
    data: *mut u8,
    _item: PhantomData<T>,
}

impl<T: Copy> SlotInit<T> {
    /// Keep `it` in the slot: inline if it fits [`OPAQUE_ITER_INLINE_CAP`], else in one
    /// heap box. An iterator already there is dropped first.
    pub fn emplace<I: Iterator<Item = T> + 'static>(&mut self, it: I) {
        self.put(it)
    }

    /// [`emplace`](Self::emplace) for an iterator that borrows host data: typically what
    /// the producer was given.
    ///
    /// # Safety
    ///
    /// As [`OwnedIter::borrowing`]: everything `it` borrows stays valid, and is changed by
    /// nothing `it` does not expect, until the kernel drops it.
    pub unsafe fn emplace_borrowed<'a, I: Iterator<Item = T> + 'a>(&mut self, it: I) {
        self.put(it)
    }

    /// `it` into the slot, behind the mini-vtable. Whoever calls `drop` must keep what
    /// `it` borrows alive until then (`emplace`'s bound, or `emplace_borrowed`'s caller).
    fn put<I: Iterator<Item = T>>(&mut self, it: I) {
        // Monomorphic mini-vtable thunks for the concrete `I` (known here in the
        // producer, type-erased on the staged side). Non-capturing → coerce to fn.
        unsafe extern "C" fn next_thunk<T: Copy, I: Iterator<Item = T>>(
            data: *const u8,
            output: *mut u8,
        ) {
            // SAFETY: the kernel passes the address of a slot's `data` and of a
            // `COption<T>`; `data` points at the live `I` this slot's `put` stored.
            unsafe {
                let data = data.cast::<*mut u8>().read();
                let result: COption<T> = (*(data as *mut I)).next().into();
                output.cast::<COption<T>>().write(result);
            }
        }
        unsafe extern "C" fn drop_inline<I>(data: *const u8, _output: *mut u8) {
            // SAFETY: as in `next_thunk`; the `I` is in the slot's storage, dropped once.
            unsafe {
                let data = data.cast::<*mut u8>().read();
                std::ptr::drop_in_place(data as *mut I);
            }
        }
        unsafe extern "C" fn drop_heap<I>(data: *const u8, _output: *mut u8) {
            // SAFETY: as in `next_thunk`; the `I` is a leaked box, freed once.
            unsafe {
                let data = data.cast::<*mut u8>().read();
                drop(Box::from_raw(data as *mut I));
            }
        }

        self.clear();
        let inline = std::mem::size_of::<I>() <= OPAQUE_ITER_INLINE_CAP
            && std::mem::align_of::<I>() <= std::mem::align_of::<Self>();
        let (data, drop): (*mut u8, SlotFn) = if inline {
            let dst = self.storage.as_mut_ptr().cast::<I>();
            // SAFETY: `storage` is at the slot's start, so aligned as the slot is, which
            // is at least `I`'s alignment, and holds `size_of::<I>()` bytes; nothing is
            // there (`clear`).
            unsafe { dst.write(it) };
            (dst.cast(), drop_inline::<I>)
        } else {
            (Box::into_raw(Box::new(it)).cast(), drop_heap::<I>)
        };
        self.data = data;
        self.next = Some(next_thunk::<T, I>);
        self.drop = Some(drop);
    }

    /// Drop the iterator in the slot, if any.
    fn clear(&mut self) {
        if let Some(drop) = self.drop.take() {
            self.next = None;
            let data = &raw const self.data;
            // SAFETY: `drop` is the thunk `put` stored with `data`, for the live
            // iterator there; taken, so it runs once.
            unsafe { drop(data.cast(), std::ptr::null_mut()) };
        }
    }
}

/// A reused-storage opaque-iterator kind: the item type and the producer's `init`
/// extern, `init(args.., slot: &mut SlotInit<R>)`, which calls [`SlotInit::emplace`].
///
/// Safe to implement: a producer that emplaces nothing yields an empty iteration, and
/// the slot's type fixes the item type it may emplace.
pub trait ReusedOpaqueIterKind: 'static {
    /// Copyable element type yielded by the erased iterator.
    type Item: OpaqueIterItem;
    /// `init(args.., slot: &mut SlotInit<R>)`.
    type Init: SafeExternFn<Ret = ()>;
}

/// The staged type of a producer's slot parameter: `&mut SlotInit<R>`.
pub type SlotInitRef<T> = SRefMut<Opaque<SlotInit<Rt<T>>>>;

/// The resolved `init` ref for a kind, via [`Compiler::reused_opaque_iter_fns`].
pub struct ReusedOpaqueIterFns<K: ReusedOpaqueIterKind> {
    init: ExternRef<K::Init>,
}

impl<K: ReusedOpaqueIterKind> Clone for ReusedOpaqueIterFns<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K: ReusedOpaqueIterKind> Copy for ReusedOpaqueIterFns<K> {}

impl<K: ReusedOpaqueIterKind> ReusedOpaqueIterFns<K> {
    /// One-argument producer, e.g. `nodes(g)`.
    pub fn iter1<A, AType>(self, a: A) -> ReusedOpaqueIter<K>
    where
        A: Staged<Out = AType> + 'static,
        AType: StagedType,
        K::Init: ExternFn<Args = (AType, SlotInitRef<K::Item>), Ret = ()>,
    {
        ReusedOpaqueIter {
            init: self.init,
            args: Box::new(move |c| {
                let value = a.codegen(c);
                let mut args = Vec::with_capacity(1);
                let value = c.materialize_value::<AType>(Value::into_raw(value));
                crate::ffi::push_extern_value::<AType>(c, &mut args, value);
                args
            }),
        }
    }

    /// Two-argument producer, e.g. `neighbours(g, n)`.
    pub fn iter2<A, B, AType, BType>(self, a: A, b: B) -> ReusedOpaqueIter<K>
    where
        A: Staged<Out = AType> + 'static,
        B: Staged<Out = BType> + 'static,
        AType: StagedType,
        BType: StagedType,
        K::Init: ExternFn<Args = (AType, BType, SlotInitRef<K::Item>), Ret = ()>,
    {
        ReusedOpaqueIter {
            init: self.init,
            args: Box::new(move |c| {
                let a = a.codegen(c);
                let b = b.codegen(c);
                let mut args = Vec::with_capacity(2);
                let a = c.materialize_value::<AType>(Value::into_raw(a));
                let b = c.materialize_value::<BType>(Value::into_raw(b));
                crate::ffi::push_extern_value::<AType>(c, &mut args, a);
                crate::ffi::push_extern_value::<BType>(c, &mut args, b);
                args
            }),
        }
    }
}

impl Compiler {
    /// Register a reused-storage kind's `init` extern.
    pub fn reused_opaque_iter_fns<K: ReusedOpaqueIterKind>(&mut self) -> ReusedOpaqueIterFns<K> {
        ReusedOpaqueIterFns {
            init: self.extern_fn::<K::Init>(),
        }
    }
}

/// A [`StagedIterator`] backed by reused per-level storage. Each `for_each`
/// reserves one slot, so nested traversals allocate `O(depth)` (or zero, when
/// the iterators fit the inline budget) rather than once per inner set.
/// Codegens a producer's args (everything before the slot ptr) at compile time.
type ArgsCodegen = Box<dyn FnOnce(&mut CompilationContext) -> Vec<ValueId>>;

pub struct ReusedOpaqueIter<K: ReusedOpaqueIterKind> {
    init: ExternRef<K::Init>,
    args: ArgsCodegen,
}

impl<K: ReusedOpaqueIterKind> StagedIterator for ReusedOpaqueIter<K> {
    type Item = K::Item;
    type Cursor = ReusedOpaqueCursor<K>;

    /// Reserve this traversal's slot in the JIT frame (one per nesting level,
    /// reused every outer iteration), empty its mini-vtable, and let the producer build
    /// the iterator into it, which fills the vtable. A producer that builds nothing
    /// leaves it empty: the traversal then has no items.
    fn open(self, ctx: &Ctx) -> ReusedOpaqueCursor<K> {
        let layout = SlotLayout::of::<K>();
        let init_id = self.init.extern_id;
        let args = self.args;
        let slot = ctx.bind_raw::<OpaqueHandle>(move |cctx| {
            let slot = cctx.alloc_stack_slot(layout.size, layout.align_shift);
            let slot_ptr = cctx.stack_addr(slot, 0);
            // Every field but the storage is initialized before the producer sees the
            // slot as `&mut SlotInit`: no iterator (`None`, `None`, null).
            let null = cctx.null_ptr();
            for offset in [layout.next, layout.drop, layout.data] {
                cctx.store(null, slot_ptr, offset);
            }
            let mut a = (args)(cctx);
            crate::ffi::push_extern_value::<OpaqueHandle>(cctx, &mut a, slot_ptr);
            let init_ref = cctx.declare_extern_func(init_id);
            crate::ffi::emit_extern_call::<()>(cctx, init_ref, a);
            RawValue::scalar(slot_ptr)
        });
        // No iterator in the slot: the traversal is closed before it starts.
        let next = ctx.bind_raw::<OpaqueHandle>(move |cctx| {
            let slot = cctx.resolve_var::<OpaqueHandle>(slot.id).leaf();
            RawValue::scalar(cctx.load(ScalarType::Ptr, slot, layout.next))
        });
        ctx.if_then(ptr_is_null(next), move |ctx| {
            ctx.store(slot, zeroed::<OpaqueHandle>())
        });
        // Scratch for the storage-pointer ABI of the indirect calls: the data
        // pointer argument, and the `COption<Item>` result.
        let scratch = ctx.bind_raw::<OpaqueHandle>(|cctx| {
            let s = cctx.alloc_stack_slot(8, 3);
            RawValue::scalar(cctx.stack_addr(s, 0))
        });
        let option = ctx.bind(stack_array::<COptionType<K::Item>>(1));
        ReusedOpaqueCursor {
            slot: SlotVars {
                slot,
                scratch,
                option: ctx.bind(ptr_cast_mut::<(), COptionType<K::Item>, _>(option)),
                layout,
            },
            option,
        }
    }
}

/// Offsets into a `SlotInit<Item::RuntimeValue>`.
#[derive(Clone, Copy)]
struct SlotLayout {
    size: u32,
    align_shift: u8,
    next: i32,
    drop: i32,
    data: i32,
}

impl SlotLayout {
    fn of<K: ReusedOpaqueIterKind>() -> Self {
        type Slot<K> = SlotInit<Rt<<K as ReusedOpaqueIterKind>::Item>>;
        SlotLayout {
            size: std::mem::size_of::<Slot<K>>() as u32,
            align_shift: std::mem::align_of::<Slot<K>>().trailing_zeros() as u8,
            next: std::mem::offset_of!(Slot<K>, next) as i32,
            drop: std::mem::offset_of!(Slot<K>, drop) as i32,
            data: std::mem::offset_of!(Slot<K>, data) as i32,
        }
    }
}

/// The per-traversal stack storage of a reused-slot iterator.
#[derive(Clone, Copy)]
pub struct SlotVars {
    slot: Var<OpaqueHandle>,
    scratch: Var<OpaqueHandle>,
    option: Var<OpaqueHandle>,
    layout: SlotLayout,
}

impl SlotVars {
    /// Call the slot's `next` (`at = next`) or `drop` (`at = drop`) through its
    /// mini-vtable: `f(&slot.data, &option)`.
    fn call_indirect(self, cctx: &mut CompilationContext, fn_off: i32) {
        let slot = cctx.resolve_var::<OpaqueHandle>(self.slot.id).leaf();
        let scratch = cctx.resolve_var::<OpaqueHandle>(self.scratch.id).leaf();
        let option = cctx.resolve_var::<OpaqueHandle>(self.option.id).leaf();
        // Canonical storage-pointer signature: (data slot ptr, output ptr) -> void.
        let sig = cctx.import_signature(&SigSpec {
            params: vec![ScalarType::Ptr, ScalarType::Ptr],
            ret: None,
        });
        let data = cctx.load(ScalarType::Ptr, slot, self.layout.data);
        let f = cctx.load(ScalarType::Ptr, slot, fn_off);
        cctx.store(data, scratch, 0);
        cctx.call_indirect(sig, f, &[scratch, option]);
    }
}

impl Close for SlotVars {
    /// Drop the iterator in place (and free it, if it was heap-boxed), then null the
    /// slot: idempotent, so a second close does nothing and a later `next` sees no items.
    fn close(self, ctx: &Ctx) {
        let slot = self.slot;
        ctx.if_then(not(ptr_is_null(slot)), move |ctx| {
            ctx.emit_raw(move |cctx| self.call_indirect(cctx, self.layout.drop));
            ctx.store(slot, zeroed::<OpaqueHandle>());
        });
    }
}

/// The cursor of a [`ReusedOpaqueIter`]: an indirect `next` per step through the
/// slot's mini-vtable.
///
/// ```text
/// (tag, val) = call_indirect slot.next (slot.data)   ; COption in the scratch
/// if tag == None → done
/// elem = val
/// ```
pub struct ReusedOpaqueCursor<K: ReusedOpaqueIterKind> {
    slot: SlotVars,
    /// The `COption<Item>` each `next` call writes; `slot.option` is its address,
    /// type-erased for the indirect call.
    option: Var<SMutPtr<COptionType<K::Item>>>,
}

impl<K: ReusedOpaqueIterKind> Cursor for ReusedOpaqueCursor<K> {
    type Item = K::Item;
    type Close = SlotVars;

    fn next(self, ctx: &Ctx, done: Label<'_>) -> (Var<K::Item>, SlotVars) {
        let slot = self.slot;
        // A closed slot is null (see `SlotVars::close`).
        ctx.exit_if(ptr_is_null(slot.slot), done);
        ctx.emit_raw(move |cctx| slot.call_indirect(cctx, slot.layout.next));
        // The COption the call wrote, read as a staged value.
        // SAFETY: `option` is this traversal's COption scratch, just written.
        let mut opt = ctx.bind(unsafe { load_mut(self.option) });
        ctx.exit_if(is_none(opt.reborrow()), done);
        // SAFETY: the exit above leaves only the `Some` path.
        let elem = ctx.bind(unsafe { payload_unchecked(opt) });
        (elem, slot)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    struct DropIter<'a> {
        drops: &'a Cell<u32>,
    }

    impl Iterator for DropIter<'_> {
        type Item = u64;

        fn next(&mut self) -> Option<Self::Item> {
            None
        }
    }

    impl ExactSizeIterator for DropIter<'_> {
        fn len(&self) -> usize {
            0
        }
    }

    impl Drop for DropIter<'_> {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    #[test]
    fn an_iterator_no_kernel_takes_is_dropped() {
        let drops = Cell::new(0);
        // SAFETY: `drops` outlives the iterator, dropped right here.
        drop(unsafe { OwnedIter::<u64>::borrowing(DropIter { drops: &drops }) });
        assert_eq!(drops.get(), 1);
        // SAFETY: as above.
        drop(unsafe { OwnedExactIter::<u64>::borrowing(DropIter { drops: &drops }) });
        assert_eq!(drops.get(), 2);
    }

    #[test]
    fn a_handle_is_dropped_by_its_kinds_drop() {
        let drops = Cell::new(0);
        // SAFETY: `drops` outlives the iterator.
        let it = unsafe { OwnedIter::<u64>::borrowing(DropIter { drops: &drops }) };
        let raw = it.raw.as_ptr().cast::<()>();
        std::mem::forget(it);
        assert_eq!(drops.get(), 0);
        // SAFETY: the handle of a live `OwnedIter<u64>`, dropped once.
        unsafe { dyn_drop::<u64>(raw) };
        assert_eq!(drops.get(), 1);
    }

    #[test]
    fn a_second_emplace_drops_the_first() {
        let drops = Cell::new(0);
        let mut slot = SlotInit::<u64> {
            storage: [MaybeUninit::uninit(); OPAQUE_ITER_INLINE_CAP],
            next: None,
            drop: None,
            data: std::ptr::null_mut(),
            _item: PhantomData,
        };
        // SAFETY: `drops` outlives the slot's iterators.
        unsafe { slot.emplace_borrowed(DropIter { drops: &drops }) };
        // SAFETY: as above.
        unsafe { slot.emplace_borrowed(DropIter { drops: &drops }) };
        assert_eq!(drops.get(), 1);
        slot.clear();
        assert_eq!(drops.get(), 2);
    }
}
