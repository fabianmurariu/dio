//! Arrow byte-view arrays (`Utf8View`, `BinaryView`) as kernels read them.
//!
//! A [`FfiByteViewArray<K>`] describes one array: its views (one `u128` per row), its
//! validity, and a window of a buffer table, the array's data buffers by `buf_idx`. Row
//! `i` is `ByteView { views[i], table }`: a copy of the view, never a conversion, so
//! describing an array costs one table entry per data buffer and nothing per row.
//!
//! Arrow's `data_buffers()` is `&[Buffer]`, not `repr(C)`, so the table has to be built.
//! The descriptor owns it, and the Arrow array it points into: both live on the heap, so
//! they stay put when the descriptor moves, and nothing changes them.

use arrow::{
    array::{Array, GenericByteViewArray},
    datatypes::{BinaryViewType, ByteViewType, StringViewType},
};
use rust_lms::prelude::*;

use crate::{
    array::FfiArray,
    validity::{FfiValidity, ValidityView, element},
};

/// A byte kind with its Arrow array type: `Utf8` reads `StringViewArray`, `Binary`
/// reads `BinaryViewArray`.
pub trait ArrowByteKind: ByteKind + 'static {
    type Arrow: ByteViewType + ?Sized;

    #[doc(hidden)]
    fn wrap(array: FfiByteViewArray<Self>) -> FfiArray;

    #[doc(hidden)]
    fn unwrap(array: &FfiArray) -> Option<&FfiByteViewArray<Self>>;
}

macro_rules! arrow_byte_kind {
    ($($kind:ty => $arrow:ty, $variant:ident);*) => {$(
        impl ArrowByteKind for $kind {
            type Arrow = $arrow;

            fn wrap(array: FfiByteViewArray<Self>) -> FfiArray {
                FfiArray::$variant(array)
            }

            fn unwrap(array: &FfiArray) -> Option<&FfiByteViewArray<Self>> {
                match array {
                    FfiArray::$variant(array) => Some(array),
                    _ => None,
                }
            }
        }
    )*};
}

arrow_byte_kind!(Utf8 => StringViewType, Utf8View; Binary => BinaryViewType, BinaryView);

/// The layout of a [`FfiByteViewArray<K>`] a kernel reads, whatever its kind.
#[repr(C)]
#[derive(Clone, Copy, Debug, StagedType)]
struct RawByteViewArray {
    /// One view per row.
    views: FfiSlice<u128>,
    validity: FfiValidity,
    /// The array's data buffers, by `buf_idx`.
    buffers: FfiSlice<ByteBuffer>,
}

/// One Arrow byte-view array of kind `K`, as a kernel reads it. It holds the Arrow array
/// (a reference-counted clone) and the buffer table built for it, so a kernel given
/// `&FfiByteViewArray<K>` reads both for as long as the call borrows it. Built only from
/// an Arrow array of kind `K`, whose values are UTF-8 for `Utf8` (Arrow checks).
#[repr(C)]
#[derive(StagedType)]
#[staged(opaque)]
pub struct FfiByteViewArray<K: ArrowByteKind> {
    /// What a kernel reads: the first field, at the descriptor's address.
    raw: RawByteViewArray,
    array: GenericByteViewArray<K::Arrow>,
    /// One entry per data buffer of `array`, on the heap: its entries stay put when the
    /// descriptor moves (or is cloned), and nothing changes them.
    table: std::sync::Arc<[ByteBuffer]>,
}

impl<K: ArrowByteKind> Clone for FfiByteViewArray<K> {
    fn clone(&self) -> Self {
        Self {
            raw: self.raw,
            array: self.array.clone(),
            table: self.table.clone(),
        }
    }
}

impl<K: ArrowByteKind> std::fmt::Debug for FfiByteViewArray<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FfiByteViewArray")
            .field("len", &self.len())
            .field("num_buffers", &self.num_buffers())
            .finish()
    }
}

impl<K: ArrowByteKind> FfiByteViewArray<K> {
    /// `array`'s views, validity and data buffers. Costs one table entry per data buffer
    /// and nothing per row.
    pub fn new(array: &GenericByteViewArray<K::Arrow>) -> Self {
        let array = array.clone();
        let table: std::sync::Arc<[ByteBuffer]> = (array.data_buffers().iter())
            // SAFETY: the clone holds every data buffer, shared and unchanged (Arrow's
            // buffers are immutable), for as long as the descriptor, and so the table,
            // lives.
            .map(|buffer| unsafe { ByteBuffer::new(buffer.as_slice()) })
            .collect();
        Self {
            // The clone's buffers and the table are what the descriptor keeps alive.
            raw: RawByteViewArray {
                views: FfiSlice::new(array.views().as_ref()),
                validity: FfiValidity::from_nulls(array.nulls()),
                buffers: FfiSlice::new(&table),
            },
            array,
            table,
        }
    }

    /// No rows: what a consumer stands in where a column is missing, so a row lookup
    /// finds no value instead of branching on presence.
    pub fn empty() -> Self {
        Self::new(&GenericByteViewArray::new_null(0))
    }

    /// The row count.
    pub fn len(&self) -> usize {
        self.array.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn null_count(&self) -> u64 {
        self.raw.validity.null_count()
    }

    /// How many data buffers its views index.
    pub fn num_buffers(&self) -> usize {
        self.table.len()
    }
}

// =============================================================================
// Staged reads
// =============================================================================

/// The staged reads behind [`ArrowArray`](crate::ArrowArray), for any kind.
impl<K: ArrowByteKind> FfiByteViewArray<K> {
    /// The array at `array` as its kind-free layout.
    fn raw<P>(array: P) -> impl Staged<Out = SPtr<RawByteViewArray>> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
    {
        ptr_cast::<RawByteViewArray, Self, _>(array)
    }

    /// The views, one per row.
    fn views<P>(array: P) -> impl Staged<Out = SRef<Slice<u128>>> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
    {
        // SAFETY: a descriptor is built only from an Arrow array's views buffer (or
        // empty), which the host keeps alive for the kernel run; the read is shared.
        unsafe {
            field_addr(Self::raw(array), RawByteViewArrayType::views())
                .into_raw_slice::<u128>()
                .assume_shared()
        }
    }

    pub(crate) fn staged_len<P>(array: P) -> impl Staged<Out = u64> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
    {
        Self::views(array).len()
    }

    pub(crate) fn staged_validity<P>(
        array: P,
    ) -> ValidityView<impl Staged<Out = SPtr<FfiValidity>> + Clone>
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
    {
        // SAFETY: part of the descriptor, alive as long as it is.
        unsafe {
            ValidityView::new(field_addr(
                Self::raw(array),
                RawByteViewArrayType::validity(),
            ))
        }
    }

    /// Row `index`: its view and the array's buffer table. A copy of the view, nothing
    /// more.
    ///
    /// # Safety
    ///
    /// At execution, `index` is less than the row count and the row is valid.
    pub(crate) unsafe fn staged_value<P, I>(
        array: P,
        index: I,
    ) -> impl Staged<Out = ByteView<K>> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
        I: IntoStaged<u64>,
        I::Staged: Clone,
    {
        // SAFETY: the descriptor's own table, alive and unchanged while it is.
        let table = || unsafe {
            field_addr(Self::raw(array.clone()), RawByteViewArrayType::buffers())
                .into_raw_slice::<ByteBuffer>()
        };
        let (buffers, nbuf) = (table().into_ptr(), table().len());
        // SAFETY: the table's entries are alive for the call (above). Arrow checked every
        // view against them when the array was built (`GenericByteViewArray::try_new`:
        // each long view's buffer and its range in it), and a `Utf8` array's values as
        // UTF-8; the descriptor is built only from such an array (`new`).
        unsafe {
            ByteView::<K>::from_raw_parts(
                element(Self::views(array), index.into_staged()),
                buffers,
                nbuf,
            )
        }
    }
}
