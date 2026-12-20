//! Values a kernel reads in place, kept alive by the host data they borrow from.
//!
//! A kernel reads host memory through descriptors (`(ptr, len)` pairs, [`FfiSlice`]), and
//! a descriptor is only as good as the memory behind it. Here the descriptor carries
//! that memory's owner along with the view, as [`yoke`] does: [`SharedValues`] is a slice
//! borrowed from a **cart**, an `Arc` of any host value, which it holds. A cart is cheap
//! to clone (one reference count), and the values it derefs to never move while it lives,
//! so a view taken once stays good for as long as any clone of the cart does:
//!
//! ```text
//!  SharedSlice<T> (what a kernel takes, by reference)
//! ┌─────────────────────┐
//! │ raw: FfiSlice<T> ───┼──────────────┐   read by the kernel: (ptr, len)
//! │ values ─────────────┼─▶ Arc<cart> ─┼─▶ the cart's data, e.g. a segment's columns
//! └─────────────────────┘              └──▶ …the slice inside it
//! ```
//!
//! **Correct by construction.** The view is never given beside the cart: it is
//! *projected* from it ([`SharedValues::project`]), by a function that must work for
//! every borrow of the cart, so what it returns can borrow from the cart and nothing
//! else ([`yoke::Yoke::attach_to_cart`]'s rule). A projection may capture plain values,
//! such as which column of the cart to take. So a [`SharedSlice`] cannot point at memory
//! it does not keep alive, and reading it needs no `unsafe`: not on the host
//! ([`SharedSlice::as_slice`]), and not in a kernel ([`SharedSlice::values`]), which is
//! given `&SharedSlice<T>` for the call.
//!
//! **What a cart must be.** Its contents must not change while it is shared: an `Arc`
//! hands out only `&T`, so they do not, unless `T` has interior mutability over the
//! projected memory (a `RefCell<Vec<_>>` that could reallocate, say), which a cart must
//! not have. Memory a cart maps from a file is only as stable as the file: changing it
//! under a live mapping is outside what any of this guards, as for any database's files.

use std::sync::Arc;

use rust_lms_derive::StagedType;
use yoke::{Yoke, erased::ErasedArcCart};

use crate::{
    ffi::FfiSlice,
    refer::{SRef, ptr_cast, ref_as_ptr},
    slice::{RawSliceOps, ReprRawSliceOps, Slice},
    staged::Staged,
    types::StagedType,
};

/// The owner a [`SharedValues`] keeps alive: any `Arc`, its type erased.
pub type Cart = ErasedArcCart;

/// A slice of `X`s borrowed from a [`Cart`], which it holds: valid for as long as it
/// lives. Cloning it clones the cart's `Arc`, never the values.
pub struct SharedValues<X: 'static> {
    values: Yoke<&'static [X], Cart>,
}

impl<X: 'static> Clone for SharedValues<X> {
    fn clone(&self) -> Self {
        Self {
            values: self.values.clone(),
        }
    }
}

impl<X: Send + Sync + 'static> SharedValues<X> {
    /// The values `project` finds in `cart`. `project` can return only what it borrows
    /// from the cart (or `'static` data), so the values live as long as the cart.
    pub fn project<C>(cart: Arc<C>, project: impl for<'a> FnOnce(&'a C) -> &'a [X]) -> Self
    where
        C: Send + Sync + 'static,
    {
        Self {
            values: Yoke::<&'static [X], Arc<C>>::attach_to_cart(cart, project).erase_arc_cart(),
        }
    }

    /// No values.
    pub fn empty() -> Self {
        Vec::new().into()
    }
}

impl<X: Send + Sync + 'static> From<Vec<X>> for SharedValues<X> {
    /// `values`, kept alive by the result and its clones.
    fn from(values: Vec<X>) -> Self {
        Self::project(Arc::new(values), |values| values.as_slice())
    }
}

impl<X: Send + Sync + 'static> From<Arc<[X]>> for SharedValues<X> {
    /// `values`, shared with whoever else holds them.
    fn from(values: Arc<[X]>) -> Self {
        Self::project(Arc::new(values), |values| &values[..])
    }
}

impl<X: 'static> SharedValues<X> {
    /// The values.
    pub fn get(&self) -> &[X] {
        self.values.get()
    }

    /// A part of the same values, under the same cart: `project` borrows from the values
    /// as this holds them.
    pub fn map(self, project: impl for<'a> FnOnce(&'a [X]) -> &'a [X]) -> Self {
        Self {
            values: self.values.map_project(|values, _| project(values)),
        }
    }
}

impl<X> std::fmt::Debug for SharedValues<X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedValues")
            .field("len", &self.values.get().len())
            .finish()
    }
}

/// A slice a kernel reads, with the cart that keeps it alive: [`FfiSlice<T>`] first, at
/// the descriptor's address, then the [`SharedValues`] it describes. A kernel takes it
/// by reference (`SRef<SharedSlice<T>>`, alone or as a field of a larger descriptor) and
/// reads it as a slice with [`values`](Self::values).
#[repr(C)]
#[derive(StagedType)]
#[staged(opaque)]
pub struct SharedSlice<T: StagedType<RuntimeValue: 'static>> {
    /// What a kernel reads: the first field, at the descriptor's address.
    raw: FfiSlice<T>,
    values: SharedValues<T::RuntimeValue>,
}

impl<T: StagedType<RuntimeValue: 'static>> Clone for SharedSlice<T> {
    fn clone(&self) -> Self {
        Self {
            raw: self.raw,
            values: self.values.clone(),
        }
    }
}

impl<T: StagedType<RuntimeValue: 'static>> std::fmt::Debug for SharedSlice<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedSlice")
            .field("len", &self.len())
            .finish()
    }
}

impl<T: StagedType<RuntimeValue: 'static>> From<SharedValues<T::RuntimeValue>> for SharedSlice<T> {
    fn from(values: SharedValues<T::RuntimeValue>) -> Self {
        Self {
            // The values' memory is the cart's, which `values` keeps alive and unchanged.
            raw: FfiSlice::new(values.get()),
            values,
        }
    }
}

impl<T: StagedType<RuntimeValue: Send + Sync + 'static>> SharedSlice<T> {
    /// The values `project` finds in `cart`: see [`SharedValues::project`].
    pub fn project<C>(
        cart: Arc<C>,
        project: impl for<'a> FnOnce(&'a C) -> &'a [T::RuntimeValue],
    ) -> Self
    where
        C: Send + Sync + 'static,
    {
        SharedValues::project(cart, project).into()
    }

    /// No values.
    pub fn empty() -> Self {
        SharedValues::empty().into()
    }
}

impl<T: StagedType<RuntimeValue: 'static>> SharedSlice<T> {
    /// The values, read on the host.
    pub fn as_slice(&self) -> &[T::RuntimeValue] {
        self.values.get()
    }

    /// How many values.
    pub fn len(&self) -> usize {
        self.raw.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values of the descriptor `shared` refers to, as a slice a kernel indexes.
    pub fn values<S>(shared: S) -> impl Staged<Out = SRef<Slice<T>>> + Clone
    where
        S: Staged<Out = SRef<SharedSlice<T>>> + Clone,
        T: 'static,
    {
        // The raw slice is the first field, and the descriptor is aligned for it.
        let raw = ptr_cast::<FfiSlice<T>, SharedSlice<T>, _>(ref_as_ptr(shared));
        // SAFETY: the raw slice of a live `SharedSlice`, built from its own values
        // (`From<SharedValues>`), whose cart keeps them alive and unchanged for as long
        // as the reference lives.
        unsafe { raw.into_raw_slice::<T>().assume_shared() }
    }
}
