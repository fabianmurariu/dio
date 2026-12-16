//! Typed Arrow arrays, the [`ArrowArray`] trait over them, and [`FfiArray`], the one
//! that holds any of them.
//!
//! Each Arrow type a kernel reads has its own descriptor, built only from an Arrow array
//! of that type: [`FfiPrimArray<T>`] for the primitive types, [`FfiBoolArray`] for
//! `Boolean`, and [`FfiByteViewArray<K>`] for `Utf8View` and `BinaryView`. Generic code is generic in
//! [`ArrowArray`], at stage 0; a kernel only ever sees one concrete layout.
//!
//! A batch's columns have different types, so a batch holds [`FfiArray`]s: a Rust enum
//! of the descriptors, matched as one on the host. A kernel reads one as the array its
//! column's type says it is ([`FfiArrayOps::downcast`]), a claim that is `unsafe`. A
//! batch makes it once, against its schema ([`SchemaBatch`](crate::SchemaBatch)).

use std::marker::PhantomData;

use arrow::{
    array::{
        Array, BooleanArray, PrimitiveArray,
        types::{
            ArrowPrimitiveType, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
            Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
        },
    },
    datatypes::{ArrowNativeType, ByteViewType, DataType},
};
use rust_lms::prelude::*;

use crate::{
    byte_view::{ArrowByteKind, FfiByteViewArray},
    validity::{BitmapView, FfiValidity, RawBitmap, ValidityView, element},
};

// =============================================================================
// The trait
// =============================================================================

mod sealed {
    pub trait Sealed {}
}

/// An Arrow array descriptor of one type: what generic code reads a column through.
///
/// Its reads take a staged pointer to the descriptor; call them as methods of a staged
/// reference with [`ArrowArrayOps`].
pub trait ArrowArray:
    StagedType<RuntimeValue = Self> + Into<FfiArray> + sealed::Sealed + 'static
{
    /// What a row holds.
    type Value: StagedType;

    /// Whether an Arrow array of `data_type` is described by `Self`.
    fn accepts(data_type: &DataType) -> bool;

    /// `array` as `Self`, if that is what it holds.
    fn downcast_ref(array: &FfiArray) -> Option<&Self>;

    /// The row count.
    fn len_of<P>(array: P) -> impl Staged<Out = u64> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static;

    fn validity_of<P>(array: P) -> ValidityView<impl Staged<Out = SPtr<FfiValidity>> + Clone>
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static;

    /// Row `index`'s value.
    ///
    /// # Safety
    ///
    /// At execution, `index` is less than the row count, and for a byte-view array the
    /// row is valid: Arrow makes no promise about a null row's view.
    unsafe fn value_of<P, I>(array: P, index: I) -> impl Staged<Out = Self::Value> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
        I: IntoStaged<u64>,
        I::Staged: Clone;
}

/// [`ArrowArray`]'s reads, as methods of a staged reference to the array. Its rows are
/// read at the indices of a row range, through a [`Column`](crate::Column).
#[expect(
    clippy::len_without_is_empty,
    reason = "a staged length is compared in the kernel; `is_empty` would only wrap it"
)]
pub trait ArrowArrayOps<A: ArrowArray>: Staged<Out = SRef<A>> + Clone + 'static {
    /// The row count.
    fn len(self) -> impl Staged<Out = u64> + Clone {
        A::len_of(ref_as_ptr(self))
    }

    fn validity(self) -> ValidityView<impl Staged<Out = SPtr<FfiValidity>> + Clone> {
        A::validity_of(ref_as_ptr(self))
    }
}

impl<A: ArrowArray, S> ArrowArrayOps<A> for S where S: Staged<Out = SRef<A>> + Clone + 'static {}

// =============================================================================
// Primitive arrays
// =============================================================================

/// A primitive type an Arrow array holds, with its Arrow type: the integers of 8 to 64
/// bits, `f32` and `f64`.
pub trait ArrowNative:
    StagedType<RuntimeValue = Self> + CopyType + ArrowNativeType + sealed::Sealed + 'static
{
    type Arrow: ArrowPrimitiveType<Native = Self>;

    #[doc(hidden)]
    fn wrap(array: FfiPrimArray<Self>) -> FfiArray;

    #[doc(hidden)]
    fn unwrap(array: &FfiArray) -> Option<&FfiPrimArray<Self>>;
}

/// The layout of an [`FfiPrimArray<T>`] a kernel reads: one `T` per row, and validity.
#[repr(C)]
#[derive(StagedType)]
pub(crate) struct RawPrimArray<T: ArrowNative> {
    values: FfiSlice<T>,
    validity: FfiValidity,
}

impl<T: ArrowNative> Clone for RawPrimArray<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: ArrowNative> Copy for RawPrimArray<T> {}

/// An Arrow primitive array of `T`, as a kernel reads it: one `T` per row, and validity.
/// It holds the Arrow array (a reference-counted clone, no copy of the data), so a kernel
/// given `&FfiPrimArray<T>` reads it for as long as the call borrows it.
#[repr(C)]
#[derive(StagedType)]
#[staged(opaque)]
pub struct FfiPrimArray<T: ArrowNative> {
    /// What a kernel reads: the first field, at the descriptor's address.
    raw: RawPrimArray<T>,
    array: PrimitiveArray<T::Arrow>,
}

impl<T: ArrowNative> Clone for FfiPrimArray<T> {
    fn clone(&self) -> Self {
        Self {
            raw: self.raw,
            array: self.array.clone(),
        }
    }
}

impl<T: ArrowNative> std::fmt::Debug for FfiPrimArray<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FfiPrimArray")
            .field("len", &self.len())
            .field("null_count", &self.null_count())
            .finish()
    }
}

impl<T: ArrowNative> FfiPrimArray<T> {
    /// `array`'s values and validity, from its first row.
    pub fn new(array: &PrimitiveArray<T::Arrow>) -> Self {
        let array = array.clone();
        Self {
            // The clone's buffers are the ones it keeps alive, shared and unchanged.
            raw: RawPrimArray {
                values: FfiSlice::new(array.values().as_ref()),
                validity: FfiValidity::from_nulls(array.nulls()),
            },
            array,
        }
    }

    /// No rows.
    pub fn empty() -> Self {
        Self::new(&PrimitiveArray::new(Vec::<T>::new().into(), None))
    }

    pub fn len(&self) -> usize {
        self.array.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn null_count(&self) -> u64 {
        self.raw.validity.null_count()
    }
}

/// The layout of the primitive array at `array`: its first field.
fn raw_prim<T: ArrowNative, P>(array: P) -> impl Staged<Out = SPtr<RawPrimArray<T>>> + Clone
where
    P: Staged<Out = SPtr<FfiPrimArray<T>>> + Clone,
{
    ptr_cast::<RawPrimArray<T>, FfiPrimArray<T>, _>(array)
}

/// Staged reads only a primitive array has.
pub trait FfiPrimArrayOps<T: ArrowNative>:
    Staged<Out = SRef<FfiPrimArray<T>>> + Clone + 'static
{
    /// The values, one per row, as a **trusted** slice: `len`, `get_or`, `staged_iter`
    /// and the rest of the slice surface, with no claim left to make.
    fn values(
        self,
    ) -> impl Staged<Out = SRef<Slice<T>>>
    + Clone
    + LifetimeErased<Out = SRef<Slice<T>>, ErasedOut = SRef<Slice<T>>> {
        // SAFETY: as `values`.
        unsafe {
            field_addr(raw_prim(ref_as_ptr(self)), RawPrimArrayType::values::<T>())
                .into_raw_slice::<T>()
                .assume_shared()
        }
    }
}

impl<T: ArrowNative, S> FfiPrimArrayOps<T> for S where
    S: Staged<Out = SRef<FfiPrimArray<T>>> + Clone + 'static
{
}

impl<T: ArrowNative> sealed::Sealed for FfiPrimArray<T> {}

impl<T: ArrowNative> From<FfiPrimArray<T>> for FfiArray {
    fn from(array: FfiPrimArray<T>) -> Self {
        T::wrap(array)
    }
}

impl<T: ArrowNative> ArrowArray for FfiPrimArray<T> {
    type Value = T;

    fn accepts(data_type: &DataType) -> bool {
        *data_type == T::Arrow::DATA_TYPE
    }

    fn downcast_ref(array: &FfiArray) -> Option<&Self> {
        T::unwrap(array)
    }

    fn len_of<P>(array: P) -> impl Staged<Out = u64> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
    {
        values::<T, P>(array).len()
    }

    fn validity_of<P>(array: P) -> ValidityView<impl Staged<Out = SPtr<FfiValidity>> + Clone>
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
    {
        // SAFETY: part of the descriptor, alive as long as it is.
        unsafe {
            ValidityView::new(field_addr(
                raw_prim(array),
                RawPrimArrayType::validity::<T>(),
            ))
        }
    }

    unsafe fn value_of<P, I>(array: P, index: I) -> impl Staged<Out = T> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
        I: IntoStaged<u64>,
        I::Staged: Clone,
    {
        // SAFETY: `index` is a row (the caller), and there is a value per row.
        unsafe { element(values::<T, P>(array), index.into_staged()) }
    }
}

/// The values of the primitive array at `array`.
fn values<T: ArrowNative, P>(array: P) -> impl Staged<Out = SRef<Slice<T>>> + Clone
where
    P: Staged<Out = SPtr<FfiPrimArray<T>>> + Clone + 'static,
{
    // SAFETY: the descriptor holds the Arrow array of `T`s its values slice addresses,
    // shared and unchanged, for as long as it lives.
    unsafe {
        field_addr(raw_prim(array), RawPrimArrayType::values::<T>())
            .into_raw_slice::<T>()
            .assume_shared()
    }
}

// =============================================================================
// Boolean arrays
// =============================================================================

/// The layout of an [`FfiBoolArray`] a kernel reads: a bit per row, and validity.
#[repr(C)]
#[derive(Clone, Copy, Debug, StagedType)]
pub(crate) struct RawBoolArray {
    values: RawBitmap<u8>,
    validity: FfiValidity,
}

/// An Arrow `Boolean` array, as a kernel reads it: a bit per row, and validity. It holds
/// the Arrow array, as [`FfiPrimArray`] does.
#[repr(C)]
#[derive(Clone, Debug, StagedType)]
#[staged(opaque)]
pub struct FfiBoolArray {
    /// What a kernel reads: the first field, at the descriptor's address.
    raw: RawBoolArray,
    array: BooleanArray,
}

impl FfiBoolArray {
    /// `array`'s values and validity, from its first row, at whatever bit it starts.
    pub fn new(array: &BooleanArray) -> Self {
        let array = array.clone();
        let values = array.values();
        Self {
            // The clone's buffers are the ones it keeps alive, shared and unchanged.
            raw: RawBoolArray {
                values: RawBitmap::new(values.inner().as_slice(), values.offset(), values.len()),
                validity: FfiValidity::from_nulls(array.nulls()),
            },
            array,
        }
    }

    /// No rows.
    pub fn empty() -> Self {
        Self::new(&BooleanArray::from(Vec::<bool>::new()))
    }

    pub fn len(&self) -> usize {
        self.array.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn null_count(&self) -> u64 {
        self.raw.validity.null_count()
    }
}

/// The layout of the Boolean array at `array`: its first field.
fn raw_bool<P>(array: P) -> impl Staged<Out = SPtr<RawBoolArray>> + Clone
where
    P: Staged<Out = SPtr<FfiBoolArray>> + Clone,
{
    ptr_cast::<RawBoolArray, FfiBoolArray, _>(array)
}

impl sealed::Sealed for FfiBoolArray {}

impl From<FfiBoolArray> for FfiArray {
    fn from(array: FfiBoolArray) -> Self {
        Self::Boolean(array)
    }
}

impl ArrowArray for FfiBoolArray {
    type Value = bool;

    fn accepts(data_type: &DataType) -> bool {
        *data_type == DataType::Boolean
    }

    fn downcast_ref(array: &FfiArray) -> Option<&Self> {
        match array {
            FfiArray::Boolean(array) => Some(array),
            _ => None,
        }
    }

    fn len_of<P>(array: P) -> impl Staged<Out = u64> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
    {
        bool_values(array).len()
    }

    fn validity_of<P>(array: P) -> ValidityView<impl Staged<Out = SPtr<FfiValidity>> + Clone>
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
    {
        // SAFETY: part of the descriptor, alive as long as it is.
        unsafe { ValidityView::new(field_addr(raw_bool(array), RawBoolArrayType::validity())) }
    }

    unsafe fn value_of<P, I>(array: P, index: I) -> impl Staged<Out = bool> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
        I: IntoStaged<u64>,
        I::Staged: Clone,
    {
        // SAFETY: `index` is a row (the caller), and the bitmap has a bit per row.
        unsafe { bool_values(array).bit(index) }
    }
}

/// The values of the Boolean array at `array`.
fn bool_values<P>(array: P) -> BitmapView<impl Staged<Out = SPtr<RawBitmap<u8>>> + Clone, u8>
where
    P: Staged<Out = SPtr<FfiBoolArray>> + Clone + 'static,
{
    // SAFETY: part of the descriptor, built from the `BooleanArray`'s values it holds,
    // shared and unchanged.
    unsafe { BitmapView::new(field_addr(raw_bool(array), RawBoolArrayType::values())) }
}

// =============================================================================
// Byte-view arrays
// =============================================================================

impl<K: ArrowByteKind> sealed::Sealed for FfiByteViewArray<K> {}

impl<K: ArrowByteKind> From<FfiByteViewArray<K>> for FfiArray {
    fn from(array: FfiByteViewArray<K>) -> Self {
        K::wrap(array)
    }
}

impl<K: ArrowByteKind> ArrowArray for FfiByteViewArray<K> {
    type Value = ByteView<K>;

    fn accepts(data_type: &DataType) -> bool {
        *data_type == K::Arrow::DATA_TYPE
    }

    fn downcast_ref(array: &FfiArray) -> Option<&Self> {
        K::unwrap(array)
    }

    fn len_of<P>(array: P) -> impl Staged<Out = u64> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
    {
        Self::staged_len(array)
    }

    fn validity_of<P>(array: P) -> ValidityView<impl Staged<Out = SPtr<FfiValidity>> + Clone>
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
    {
        Self::staged_validity(array)
    }

    unsafe fn value_of<P, I>(array: P, index: I) -> impl Staged<Out = ByteView<K>> + Clone
    where
        P: Staged<Out = SPtr<Self>> + Clone + 'static,
        I: IntoStaged<u64>,
        I::Staged: Clone,
    {
        // SAFETY: forwarded from the caller.
        unsafe { Self::staged_value(array, index) }
    }
}

// =============================================================================
// FfiArray: any of them
// =============================================================================

/// Any array a kernel reads: what a batch holds per column. The host matches it; a
/// kernel reads it as the array its column's type says ([`FfiArrayOps::downcast`]).
///
/// `repr(C, u8)`: a tag (the discriminant below), then the arrays overlaid as a union, so
/// every array starts at the same offset (8 bytes in).
#[repr(C, u8)]
#[derive(Clone, Debug, StagedType)]
#[staged(opaque)]
pub enum FfiArray {
    Int8(FfiPrimArray<i8>) = 0,
    Int16(FfiPrimArray<i16>) = 1,
    Int32(FfiPrimArray<i32>) = 2,
    Int64(FfiPrimArray<i64>) = 3,
    UInt8(FfiPrimArray<u8>) = 4,
    UInt16(FfiPrimArray<u16>) = 5,
    UInt32(FfiPrimArray<u32>) = 6,
    UInt64(FfiPrimArray<u64>) = 7,
    Float32(FfiPrimArray<f32>) = 8,
    Float64(FfiPrimArray<f64>) = 9,
    Boolean(FfiBoolArray) = 10,
    Utf8View(FfiByteViewArray<Utf8>) = 11,
    BinaryView(FfiByteViewArray<Binary>) = 12,
}

macro_rules! arrow_native {
    ($($ty:ty => $arrow:ty, $variant:ident);* $(;)?) => {$(
        impl sealed::Sealed for $ty {}

        impl ArrowNative for $ty {
            type Arrow = $arrow;

            fn wrap(array: FfiPrimArray<Self>) -> FfiArray {
                FfiArray::$variant(array)
            }

            fn unwrap(array: &FfiArray) -> Option<&FfiPrimArray<Self>> {
                match array {
                    FfiArray::$variant(array) => Some(array),
                    _ => None,
                }
            }
        }
    )*};
}

arrow_native!(
    i8 => Int8Type, Int8;
    i16 => Int16Type, Int16;
    i32 => Int32Type, Int32;
    i64 => Int64Type, Int64;
    u8 => UInt8Type, UInt8;
    u16 => UInt16Type, UInt16;
    u32 => UInt32Type, UInt32;
    u64 => UInt64Type, UInt64;
    f32 => Float32Type, Float32;
    f64 => Float64Type, Float64;
);

/// Calls `$f` on the array an [`FfiArray`] holds, whatever its type.
macro_rules! each_array {
    ($array:expr, $a:ident => $f:expr) => {
        match $array {
            FfiArray::Int8($a) => $f,
            FfiArray::Int16($a) => $f,
            FfiArray::Int32($a) => $f,
            FfiArray::Int64($a) => $f,
            FfiArray::UInt8($a) => $f,
            FfiArray::UInt16($a) => $f,
            FfiArray::UInt32($a) => $f,
            FfiArray::UInt64($a) => $f,
            FfiArray::Float32($a) => $f,
            FfiArray::Float64($a) => $f,
            FfiArray::Boolean($a) => $f,
            FfiArray::Utf8View($a) => $f,
            FfiArray::BinaryView($a) => $f,
        }
    };
}

impl FfiArray {
    /// No rows, as an array of `data_type`; `None` if no array has that type.
    pub fn empty(data_type: &DataType) -> Option<Self> {
        macro_rules! empty {
            ($($variant:ident),*) => {
                match data_type {
                    $(DataType::$variant => Some(Self::$variant(FfiPrimArray::empty())),)*
                    DataType::Boolean => Some(Self::Boolean(FfiBoolArray::empty())),
                    DataType::Utf8View => Some(Self::Utf8View(FfiByteViewArray::empty())),
                    DataType::BinaryView => Some(Self::BinaryView(FfiByteViewArray::empty())),
                    _ => None,
                }
            };
        }
        empty!(
            Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64
        )
    }

    /// The array, as `A`, if that is what it holds.
    pub fn downcast_ref<A: ArrowArray>(&self) -> Option<&A> {
        A::downcast_ref(self)
    }

    pub fn len(&self) -> usize {
        each_array!(self, array => array.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn null_count(&self) -> u64 {
        each_array!(self, array => array.null_count())
    }

    /// Its tag: the byte a kernel reads first, which says which array it holds.
    pub(crate) fn tag(&self) -> u8 {
        match self {
            Self::Int8(_) => 0,
            Self::Int16(_) => 1,
            Self::Int32(_) => 2,
            Self::Int64(_) => 3,
            Self::UInt8(_) => 4,
            Self::UInt16(_) => 5,
            Self::UInt32(_) => 6,
            Self::UInt64(_) => 7,
            Self::Float32(_) => 8,
            Self::Float64(_) => 9,
            Self::Boolean(_) => 10,
            Self::Utf8View(_) => 11,
            Self::BinaryView(_) => 12,
        }
    }

    /// The tag of an array of `data_type`; `None` if no array has that type.
    pub(crate) fn tag_of(data_type: &DataType) -> Option<u8> {
        Self::empty(data_type).map(|array| array.tag())
    }
}

/// Where every array starts in an [`FfiArray`]. `repr(C, u8)` lays the enum out as a
/// `u8` tag followed by a union of the variants, at the union's alignment, which is the
/// enum's (the tag's is 1).
pub(crate) const PAYLOAD: usize = std::mem::align_of::<FfiArray>();

/// The array an [`FfiArray`] holds, as a field of it: an `A` at [`PAYLOAD`]. Reading it
/// is valid only when the enum holds an `A` (see [`downcast_ptr`]), so only that unsafe
/// fn makes one.
struct Payload<A>(PhantomData<fn() -> A>);

impl<A> Clone for Payload<A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A> Copy for Payload<A> {}

// SAFETY: every variant's array starts at `PAYLOAD` (see there), inside the enum, and is
// aligned there: the checks below. That it is an `A` is `downcast_ptr`'s contract.
unsafe impl<A: ArrowArray> Field for Payload<A> {
    type Parent = FfiArray;
    type Out = A;
    const OFFSET: usize = {
        assert!(PAYLOAD + std::mem::size_of::<A>() <= std::mem::size_of::<FfiArray>());
        assert!(PAYLOAD.is_multiple_of(std::mem::align_of::<A>()));
        PAYLOAD
    };
    const INDEX: usize = 0;
}

const _: () = {
    // `repr(C, u8)` overlays the arrays, so every one starts at `PAYLOAD`.
    assert!(PAYLOAD == 8);
    assert!(std::mem::align_of::<FfiArray>() == 8);
};

/// An [`FfiArray`]'s tag, as a field of it: the `u8` at its start (`repr(C, u8)`).
#[derive(Clone, Copy)]
pub(crate) struct Tag;

// SAFETY: `repr(C, u8)` puts the `u8` tag at offset 0 of every `FfiArray`.
unsafe impl Field for Tag {
    type Parent = FfiArray;
    type Out = u8;
    const OFFSET: usize = 0;
    const INDEX: usize = 0;
}

/// Staged reads of a `&FfiArray`.
pub trait FfiArrayOps: Staged<Out = SRef<FfiArray>> + Clone + 'static {
    /// The array, read as an `A`.
    ///
    /// # Safety
    ///
    /// At execution, the `FfiArray` holds an `A`.
    unsafe fn downcast<A: ArrowArray>(self) -> impl Staged<Out = SRef<A>> + Clone {
        // SAFETY: forwarded from the caller.
        unsafe { downcast_ptr(ref_as_ptr(self)) }
    }
}

impl<S> FfiArrayOps for S where S: Staged<Out = SRef<FfiArray>> + Clone + 'static {}

/// The array at `array`, read as an `A`.
///
/// # Safety
///
/// At execution, `array` addresses a live `FfiArray` that holds an `A` and that nothing
/// writes while the reference is used.
pub(crate) unsafe fn downcast_ptr<A: ArrowArray, P>(array: P) -> impl Staged<Out = SRef<A>> + Clone
where
    P: Staged<Out = SPtr<FfiArray>> + Clone + 'static,
{
    let payload = field_addr(array, Payload::<A>(PhantomData));
    // SAFETY: the payload is the array the `FfiArray` holds, an `A` (the caller), live
    // and unwritten while the reference is used (the caller).
    unsafe { ptr_as_ref(payload) }
}

/// Staged reads of a batch's columns, a slice of [`FfiArray`].
pub trait ArrayBatchOps: Staged<Out = SRef<Slice<FfiArray>>> + Clone + Sized + 'static {
    /// Column `index`, read as an `A`.
    ///
    /// # Safety
    ///
    /// `index` is a column of every batch the kernel reads, and holds an `A` in each.
    unsafe fn column<A: ArrowArray>(self, index: usize) -> impl Staged<Out = SRef<A>> + Clone {
        let at = ptr_offset(self.into_ptr(), Const::<i64>::new(index as i64));
        // SAFETY: `at` is column `index`, which holds an `A` (the caller).
        unsafe { downcast_ptr(at) }
    }
}

impl<B> ArrayBatchOps for B where B: Staged<Out = SRef<Slice<FfiArray>>> + Clone + Sized + 'static {}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::{array::Int32Array, buffer::NullBuffer};

    #[test]
    fn an_array_is_the_type_it_was_built_from() {
        let nulls = NullBuffer::from(vec![true, false, true]);
        let ints = FfiArray::from(FfiPrimArray::<i32>::new(&Int32Array::new(
            vec![1, 99, 3].into(),
            Some(nulls),
        )));
        assert_eq!((ints.len(), ints.null_count()), (3, 1));
        assert!(ints.downcast_ref::<FfiPrimArray<i32>>().is_some());
        assert!(ints.downcast_ref::<FfiPrimArray<u32>>().is_none());
        assert!(ints.downcast_ref::<FfiBoolArray>().is_none());

        let bools = FfiArray::from(FfiBoolArray::new(&BooleanArray::from(vec![true; 11])));
        assert_eq!((bools.len(), bools.null_count()), (11, 0));
        assert!(bools.downcast_ref::<FfiBoolArray>().is_some());
    }

    #[test]
    fn an_empty_array_has_its_type() {
        for data_type in [
            DataType::Int8,
            DataType::Float64,
            DataType::Boolean,
            DataType::Utf8View,
        ] {
            let empty = FfiArray::empty(&data_type).unwrap();
            assert!(empty.is_empty(), "{data_type}");
        }
        assert!(FfiArray::empty(&DataType::Utf8).is_none());
        let empty = FfiArray::empty(&DataType::Utf8View).unwrap();
        assert!(empty.downcast_ref::<FfiByteViewArray<Utf8>>().is_some());
    }

    #[test]
    fn each_array_accepts_its_own_type() {
        assert!(FfiPrimArray::<i64>::accepts(&DataType::Int64));
        assert!(!FfiPrimArray::<i64>::accepts(&DataType::UInt64));
        assert!(FfiBoolArray::accepts(&DataType::Boolean));
        assert!(FfiByteViewArray::<Utf8>::accepts(&DataType::Utf8View));
        assert!(!FfiByteViewArray::<Utf8>::accepts(&DataType::Utf8));
    }
}
