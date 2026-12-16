//! [`SVec`] — a growable dynamic array proving **handle indirection**: the kernel
//! holds the address of a [`HostVec`], a parameter of the call, never of the movable
//! buffer; every access reloads the buffer pointer from it, and growth (the
//! [`svec_grow`] extern) reallocs and writes the new pointer back. See the crate docs
//! for the why.

use std::{
    alloc::{Layout, alloc, dealloc, handle_alloc_error, realloc},
    marker::PhantomData,
};

use rust_lms::prelude::*;

/// A growable vector the host owns and kernels push to: the buffer pointer, the element
/// length and the capacity, `#[repr(C)]` so a kernel reads them by field. `T` is the
/// **staged** element type; the buffer holds `T::RuntimeValue`s.
///
/// A kernel takes it as a parameter, `Var<SRefMut<HostVec<T>>>`, and the host passes
/// `&mut host_vec` to each call: the borrow checker proves that the vector is live and
/// unshared for the call, and the parameter's type that its elements are `T`'s. Between
/// calls the vector may move; nothing holds its address.
///
/// The fields are private, and so are their staged field tokens: code outside this
/// module cannot point `ptr` somewhere else and have [`svec_grow`] reallocate it.
///
/// ```compile_fail
/// let _ = rust_lms_std::HostVecType::ptr::<i64>();
/// ```
#[repr(C)]
#[derive(StagedType)]
pub struct HostVec<T: StagedType> {
    #[staged(SMutPtr<T>)]
    ptr: *mut T::RuntimeValue,
    #[staged(u64)]
    len: usize,
    #[staged(u64)]
    cap: usize,
}

/// The layout of `cap` elements of `R`. Aborts on overflow: a capacity that does not
/// fit `isize` bytes cannot have been allocated.
fn allocation_layout<R>(cap: usize) -> Layout {
    let Ok(layout) = Layout::array::<R>(cap) else {
        std::process::abort();
    };
    layout
}

impl<T: StagedType> HostVec<T> {
    /// An empty vec (no allocation until the first `push` grows it).
    pub fn new() -> Self {
        assert!(
            std::mem::size_of::<T::RuntimeValue>() != 0,
            "HostVec does not support zero-sized element types"
        );
        HostVec {
            ptr: std::ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }

    /// The current element count (as the kernel last left it).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The populated elements, for host-side read-back.
    pub fn as_slice(&self) -> &[T::RuntimeValue] {
        if self.ptr.is_null() {
            &[]
        } else {
            // SAFETY: `ptr` holds `cap >= len` elements, the first `len` written by
            // kernels through `SVec::push`, the only writer.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl<T: StagedType> Default for HostVec<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: StagedType> Drop for HostVec<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `ptr`/`cap` came from `svec_grow`, with this layout.
            unsafe {
                dealloc(
                    self.ptr.cast(),
                    allocation_layout::<T::RuntimeValue>(self.cap),
                )
            };
        }
    }
}

/// Grow `v`'s buffer (double the capacity, or 4 from empty), reallocating and
/// writing the new `ptr`/`cap` back. The **cold path** of [`SVec::push`]: the kernel
/// calls this only when `len == cap`.
#[extern_fn]
// Not `pub`: host code has no business growing a vector; kernels reach it through
// `SvecGrowExtern<T>`.
pub(crate) extern "C" fn svec_grow<T: StagedType + 'static>(v: &mut HostVec<T>) {
    let new_cap = if v.cap == 0 {
        4
    } else {
        let Some(new_cap) = v.cap.checked_mul(2) else {
            std::process::abort();
        };
        new_cap
    };
    let new_layout = allocation_layout::<T::RuntimeValue>(new_cap);
    // SAFETY: the element is not zero-sized (`HostVec::new`), so neither layout is
    // empty; the old one is the one `ptr` was allocated with.
    let new_ptr = unsafe {
        if v.ptr.is_null() {
            alloc(new_layout)
        } else {
            let old_layout = allocation_layout::<T::RuntimeValue>(v.cap);
            realloc(v.ptr.cast(), old_layout, new_layout.size())
        }
    };
    if new_ptr.is_null() {
        handle_alloc_error(new_layout);
    }
    v.ptr = new_ptr.cast();
    v.cap = new_cap;
}

/// A shared borrow of an [`SVec`]'s storage.
///
/// The borrow is an ordinary Rust one: holding this blocks growth through the
/// owning handle until non-lexical lifetimes end it at the view's last use.
///
/// The lifetime lives on the *view*, never on the staged expression it derefs
/// to: `Ctx` retains staged expressions under a `'static` bound, so a view that
/// itself implemented `Staged` would have its borrow pinned to `'static` and
/// could never be released.
pub struct SVecSlice<'a, T: StagedType> {
    expr: SVecSliceExpr<T>,
    _borrow: PhantomData<&'a T>,
}

// Manual, so the derives do not impose a spurious `T: Copy` (the element is a
// staged *marker*, not a runtime value).
impl<T: StagedType> Copy for SVecSlice<'_, T> {}

impl<T: StagedType> Clone for SVecSlice<'_, T> {
    /// Shared views coexist, like `&[T]`.
    fn clone(&self) -> Self {
        *self
    }
}

// Lowers exactly as its erased twin does — same reloading `(ptr, len)`.
impl<'a, T: StagedType + 'static> Staged for SVecSlice<'a, T> {
    type Out = BorrowedSlice<'a, T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        self.expr.codegen(ctx)
    }
}

impl<'a, T: StagedType + 'static> LifetimeErased for SVecSlice<'a, T> {
    type Out = BorrowedSlice<'a, T>;
    type ErasedOut = BorrowedSlice<'static, T>;

    fn erase_lifetime(self) -> Box<dyn DynStaged<BorrowedSlice<'static, T>>> {
        Box::new(self.expr)
    }
}

/// A unique borrow of an [`SVec`]'s storage. Neither `Copy` nor `Clone`:
/// duplicating it would duplicate the exclusive capability.
pub struct SVecSliceMut<'a, T: StagedType> {
    expr: SVecSliceExprMut<T>,
    _borrow: PhantomData<&'a mut T>,
}

/// The vector's buffer, typed: reloaded, so it reflects the latest growth.
fn data<T: StagedType + 'static>(
    at: Var<SMutPtr<HostVec<T>>>,
) -> impl Staged<Out = SMutPtr<T>> + Copy {
    // SAFETY: `at` is the address of the `HostVec<T>` an `SVec` was built from, which
    // the kernel's `SRefMut` parameter keeps live and unshared for the call.
    unsafe { load_field_unchecked(at, HostVecType::ptr::<T>()) }
}

/// The vector's length, reloaded.
fn len<T: StagedType + 'static>(at: Var<SMutPtr<HostVec<T>>>) -> impl Staged<Out = u64> + Copy {
    // SAFETY: as `data`.
    unsafe { load_field_unchecked(at, HostVecType::len::<T>()) }
}

/// The staged `(ptr, len)` of the vector's storage, **reloaded**. A raw descriptor:
/// it says nothing about validity, which is what the promotions in
/// [`SVecSliceExpr`]/[`SVecSliceExprMut`] assert.
fn raw_svec_slice<T: StagedType + 'static>(
    at: Var<SMutPtr<HostVec<T>>>,
) -> impl Staged<Out = RawSliceMut<T>> + Copy {
    // SAFETY: `ptr` holds `len` initialized elements: `push` is the only writer.
    unsafe { slice_from_raw_parts_mut::<T, _, _>(data(at), len(at)) }
}

/// A shared staged slice over an [`SVec`]'s storage — the `Deref` target of
/// [`SVecSlice`], and an ordinary [`SRef<Slice<T>>`] expression, so it carries
/// the whole common slice API.
///
/// **Lifetime-free on purpose.** `Ctx` retains staged expressions under a
/// `'static` bound, so a lifetime here would be forced to `'static` and would
/// pin the view's borrow forever. The borrow lives on the guard instead.
///
/// **Reloading on purpose.** Each use re-reads `(ptr, len)` from the vector, so even
/// a copy that outlives its guard observes the current buffer after a growth rather
/// than a stale pointer.
pub(crate) struct SVecSliceExpr<T: StagedType> {
    at: Var<SMutPtr<HostVec<T>>>,
}

impl<T: StagedType> Clone for SVecSliceExpr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: StagedType> Copy for SVecSliceExpr<T> {}

// Lowers to the `(ptr, len)` pair the vector holds.
impl<T: StagedType + 'static> Staged for SVecSliceExpr<T> {
    type Out = BorrowedSlice<'static, T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // SAFETY: the vector is live for the call (the kernel's parameter), and the
        // guard that produced this expression borrows the handle, so no growth can be
        // emitted while it is live.
        unsafe { raw_svec_slice::<T>(self.at).assume_borrowed() }.codegen(ctx)
    }
}

/// The unique twin of [`SVecSliceExpr`] — an [`SRefMut<Slice<T>>`] expression,
/// so it carries the writing ops as well.
pub(crate) struct SVecSliceExprMut<T: StagedType> {
    at: Var<SMutPtr<HostVec<T>>>,
}

impl<T: StagedType> Clone for SVecSliceExprMut<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: StagedType> Copy for SVecSliceExprMut<T> {}

// As `SVecSliceExpr`, and the guard that produced it borrows the handle
// mutably, so no other view of the same handle can coexist.
impl<T: StagedType + 'static> Staged for SVecSliceExprMut<T> {
    type Out = BorrowedSliceMut<'static, T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        // SAFETY: see the type-level note; exclusivity comes from the guard.
        unsafe { raw_svec_slice::<T>(self.at).assume_borrowed_mut() }.codegen(ctx)
    }
}

// As `SVecSlice`, and the guard's `&mut` borrow gives exclusivity.
impl<'a, T: StagedType + 'static> Staged for SVecSliceMut<'a, T> {
    type Out = BorrowedSliceMut<'a, T>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        self.expr.codegen(ctx)
    }
}

impl<'a, T: StagedType + 'static> LifetimeErased for SVecSliceMut<'a, T> {
    type Out = BorrowedSliceMut<'a, T>;
    type ErasedOut = BorrowedSliceMut<'static, T>;

    fn erase_lifetime(self) -> Box<dyn DynStaged<BorrowedSliceMut<'static, T>>> {
        Box::new(self.expr)
    }
}

/// The kernel-side handle to a [`HostVec<T>`] parameter: it pushes, and lends the
/// elements as slices. All ops emit staged code; only `push`'s grow branch calls the
/// extern.
pub struct SVec<T: StagedType + 'static> {
    /// The parameter, kept for the grow call, which takes it back as `&mut HostVec<T>`.
    vec: Var<SRefMut<HostVec<T>>>,
    /// The same address, which the views reload `(ptr, len)` through.
    at: Var<SMutPtr<HostVec<T>>>,
    grow: ExternRef<SvecGrowExtern<T>>,
}

impl<T: StagedType + CopyType + 'static> SVec<T> {
    /// The handle to the kernel's vector parameter `vec`, with the registered grow
    /// extern (`compiler.extern_fn::<SvecGrowExtern<T>>()`). It takes the parameter,
    /// so there is one handle per vector.
    pub fn new(
        ctx: &Ctx,
        mut vec: Var<SRefMut<HostVec<T>>>,
        grow: ExternRef<SvecGrowExtern<T>>,
    ) -> Self {
        let at = ctx.bind(ref_mut_as_ptr(vec.reborrow()));
        SVec { vec, at, grow }
    }

    /// Borrow the storage as a shared view. Blocks growth through this handle
    /// until the view is dropped.
    ///
    /// The borrow rides on the view's staged type, so it survives
    /// [`bind_lt`](rust_lms::prelude::Ctx::bind_lt): a bound slice keeps the
    /// vector borrowed, and growing it underneath is a borrow error rather than
    /// a dangling `(ptr, len)` in the emitted code.
    ///
    /// ```compile_fail
    /// # use rust_lms::prelude::*;
    /// # use rust_lms_std::SVec;
    /// # fn demo(ctx: &Ctx, svec: &mut SVec<i64>, v: Var<i64>) {
    /// let snapshot = ctx.bind_lt(svec.as_slice());
    /// svec.push(ctx, v);                        // error: `svec` is still borrowed
    /// let _n = ctx.bind_lt(snapshot.len());
    /// # }
    /// ```
    ///
    /// The same applies across a loop back-edge, which emission order alone
    /// would miss — the `push` is emitted *after* the use, but the next
    /// iteration reads through the same bound registers:
    ///
    /// ```compile_fail
    /// # use rust_lms::prelude::*;
    /// # use rust_lms_std::SVec;
    /// # fn demo(ctx: &Ctx, svec: &mut SVec<i64>, n: Var<u64>, seen: Var<u64>, i: Var<u64>) {
    /// let snapshot = ctx.bind_lt(svec.as_slice());
    /// ctx.while_loop(lt(i, n), move |ctx| {
    ///     let l = ctx.bind_lt(snapshot.len());  // read on every iteration ...
    ///     ctx.store(seen, add(seen, l));
    ///     let v = ctx.bind(0i64);
    ///     svec.push(ctx, v);                    // ... while this moves the buffer
    /// });
    /// # }
    /// ```
    pub fn as_slice(&self) -> SVecSlice<'_, T> {
        SVecSlice {
            expr: SVecSliceExpr { at: self.at },
            _borrow: PhantomData,
        }
    }

    /// Borrow the storage as a unique view. Blocks growth *and* any further
    /// view through this handle until it is dropped.
    pub fn as_mut_slice(&mut self) -> SVecSliceMut<'_, T> {
        SVecSliceMut {
            expr: SVecSliceExprMut { at: self.at },
            _borrow: PhantomData,
        }
    }

    /// Current element count.
    pub fn len(&self, ctx: &Ctx) -> Var<u64> {
        ctx.bind(len(self.at))
    }

    /// Append `v`, growing the buffer if full. `if len==cap { grow }; data[len]=v; len++`.
    ///
    /// Requires `&mut self`, so growth cannot overlap a view of the same handle:
    /// growth may move the buffer, which would invalidate a `(ptr, len)` a view
    /// had already materialized. A shared view blocks it:
    ///
    /// ```compile_fail
    /// use rust_lms::prelude::*;
    /// use rust_lms_std::{HostVec, SVec, SvecGrowExtern};
    ///
    /// let mut compiler = Compiler::new();
    /// let grow = compiler.extern_fn::<SvecGrowExtern<i64>>();
    /// let _f = compiler.fun1("k", |ctx, v: Var<SRefMut<HostVec<i64>>>| {
    ///     let mut svec = SVec::new(ctx, v, grow);
    ///     let view = svec.as_slice();
    ///     let n = ctx.bind(view.len());
    ///     let v = ctx.bind(int_cast::<i64, u64, _>(n));
    ///     svec.push(ctx, v);
    ///     let _still_live = view.len();
    ///     n
    /// });
    /// ```
    ///
    /// And a unique view excludes every other borrow:
    ///
    /// ```compile_fail
    /// use rust_lms::prelude::*;
    /// use rust_lms_std::{HostVec, SVec, SvecGrowExtern};
    ///
    /// let mut compiler = Compiler::new();
    /// let grow = compiler.extern_fn::<SvecGrowExtern<i64>>();
    /// let _f = compiler.fun1("k", |ctx, v: Var<SRefMut<HostVec<i64>>>| {
    ///     let mut svec = SVec::new(ctx, v, grow);
    ///     let unique = svec.as_mut_slice();
    ///     let shared = svec.as_slice();
    ///     drop((unique, shared));
    ///     unit()
    /// });
    /// ```
    pub fn push(&mut self, ctx: &Ctx, v: Var<T>) {
        let n = self.len(ctx);
        // SAFETY: as `data`.
        let cap = ctx.bind(unsafe { load_field_unchecked(self.at, HostVecType::cap::<T>()) });
        let (vec, grow) = (&mut self.vec, self.grow);
        ctx.if_then(eq(n, cap), move |ctx| ctx.emit(call_extern1(grow, vec)));
        // `grow` leaves `len` unchanged but may move the buffer: `data` reloads it.
        let idx = ctx.bind(int_cast::<i64, u64, _>(n));
        // SAFETY: `n < cap` now, so `data[n]` is inside the allocation.
        ctx.emit(unsafe { store(ptr_offset_mut(data(self.at), idx), v) });
        // SAFETY: `len` is a field of the live vector.
        ctx.emit(unsafe { store(field_addr(self.at, HostVecType::len::<T>()), add(n, 1u64)) });
    }
}
