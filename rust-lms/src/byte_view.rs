//! Byte strings as Arrow's **byte views**: [`ByteView<K>`], the staged `&str` (`Str`) and
//! `&[u8]` (`Bin`).
//!
//! A view is Arrow's 16-byte `u128` (`GenericByteViewArray`), little-endian:
//!
//! ```text
//! len <= 12:  [ len:u32 | data: 12 bytes, zero padded                ]
//! len  > 12:  [ len:u32 | prefix: 4 bytes | buf_idx:u32 | offset:u32  ]
//!              0      31                 63            95          127
//! ```
//!
//! A long value's bytes are `buffers[buf_idx].ptr + offset`, in a table of
//! [`ByteBuffer`]s. A [`ByteView<K>`] is the view **and the table it indexes**, so values
//! from different arrays, or a stored value and a literal, compare without carrying their
//! arrays along, and nothing ever rewrites a view. An inline value never reads its table.
//!
//! The kind `K` is Arrow's `ByteViewType`: [`Utf8`] values are valid UTF-8, [`Binary`]
//! ones any bytes. Byte operations (equality, order, `starts_with`, …) are on every kind;
//! [`len`](Var::len) counts characters and exists for `Utf8` alone.
//!
//! Equality and order follow arrow's `compare_byte_view`: the length and 4-byte prefix
//! first, the inline data next, and the bytes, 8 at a time, last. Everything is staged
//! except a long string's character count, the [`utf8_len`] extern.

use std::marker::PhantomData;

use rust_lms_derive::{StagedType, extern_fn};

use crate::{
    control::assert as check,
    ctx::Ctx,
    ffi::{ExternRef, FatSlice, RawSlice, call_extern1, slice_from_raw_parts, stack_array},
    iter::{StagedIterator, range},
    num::{
        bitand, bitor, bitxor, count_ones, eq, ge, gt, int_cast, le, lt, min, ne, select, shl, shr,
        swap_bytes,
    },
    refer::{
        SPtr, SRef, const_ptr, ptr_as_const, ptr_cast, ptr_offset, ptr_offset_mut, read_unaligned,
        store,
    },
    slice::{Slice, SliceOps},
    staged::{CompilationContext, Const, IntoStaged, RawValue, Staged, Value, Var},
    r#struct::{Field, load_field_unchecked},
    types::{
        ConstantType, CopyType, Leaves, RuntimeParam, RuntimeResult, ScalarType, Shape, StagedType,
    },
};

/// The longest value held in the view itself.
pub const MAX_INLINE_LEN: usize = 12;

// =============================================================================
// Host side: buffers, views and their encoding
// =============================================================================

/// One entry of a buffer table: a block of bytes that long views point into.
///
/// Not `Clone`: an entry is made by the owner of its bytes (a [`BytesPool`], an Arrow
/// array's descriptors) and stays inside it, so the host sees entries only through a
/// borrowed table, `&[ByteBuffer]`, whose every entry is alive for the borrow. That is
/// what makes a table a safe kernel argument (`SRef<Slice<ByteBuffer>>`), and
/// [`ByteView::from_parts`] safe over it.
///
/// [`BytesPool`]: crate::pool::BytesPool
///
/// A table reaches a kernel as `&[ByteBuffer]` (`#[staged(param)]`): a kernel reads its
/// entries, and cannot write one (its fields are private to this module, and it is not
/// `CopyType`) or return one.
#[repr(C)]
#[derive(Debug, PartialEq, Eq, StagedType)]
#[staged(param)]
pub struct ByteBuffer {
    #[staged(SPtr<u8>)]
    ptr: *const u8,
    #[staged(u64)]
    len: u64,
}

// SAFETY: a shared view of bytes that are not changed while it lives (`new`).
unsafe impl Send for ByteBuffer {}
// SAFETY: as above.
unsafe impl Sync for ByteBuffer {}

impl ByteBuffer {
    /// The entry for `bytes`.
    ///
    /// # Safety
    ///
    /// The bytes stay alive, in place and unchanged for as long as the entry does.
    pub unsafe fn new(bytes: &[u8]) -> Self {
        Self {
            ptr: bytes.as_ptr(),
            len: bytes.len() as u64,
        }
    }

    /// The bytes it describes.
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: alive and unchanged while `self` is (`new`'s contract).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len as usize) }
    }

    /// The entry for the `len` bytes at `ptr`.
    ///
    /// # Safety
    ///
    /// As [`new`](Self::new): the bytes stay alive and in place for as long as the entry
    /// does, and are written only while its owner is borrowed mutably.
    pub(crate) unsafe fn from_raw_parts(ptr: *const u8, len: usize) -> Self {
        Self {
            ptr,
            len: len as u64,
        }
    }

    /// A second entry for the same bytes, for the owner that keeps both.
    pub(crate) fn duplicate(&self) -> Self {
        Self {
            ptr: self.ptr,
            len: self.len,
        }
    }
}

/// The view of `bytes`, as Arrow's `make_view`: inline when it fits, else its length,
/// prefix, and `(buffer_index, offset)`, where the caller has put (or will put) them.
pub fn make_view(bytes: &[u8], buffer_index: u32, offset: u32) -> u128 {
    let len = u32::try_from(bytes.len()).expect("a byte view is shorter than 4 GiB");
    let mut view = [0u8; 16];
    view[..4].copy_from_slice(&len.to_le_bytes());
    if bytes.len() <= MAX_INLINE_LEN {
        view[4..4 + bytes.len()].copy_from_slice(bytes);
    } else {
        view[4..8].copy_from_slice(&bytes[..4]);
        view[8..12].copy_from_slice(&buffer_index.to_le_bytes());
        view[12..16].copy_from_slice(&offset.to_le_bytes());
    }
    u128::from_le_bytes(view)
}

/// The view of a long value whose bytes now lie at `(buf_idx, offset)`: `view`'s length
/// and prefix with the new address. The staged twin of [`make_view`] for a value already
/// viewed, so the prefix is never read again from the bytes.
///
/// For a long `view` only: an inline view's data would be overwritten.
pub fn relocate_view<V, B, O>(view: V, buf_idx: B, offset: O) -> impl Staged<Out = u128>
where
    V: Staged<Out = u128>,
    B: Staged<Out = u32>,
    O: Staged<Out = u32>,
{
    let len_and_prefix = bitand(view, u64::MAX as u128);
    let buf_idx = shl(int_cast::<u128, u32, _>(buf_idx), 64u128);
    let offset = shl(int_cast::<u128, u32, _>(offset), 96u128);
    bitor(bitor(len_and_prefix, buf_idx), offset)
}

/// A view's length.
pub fn view_len(view: u128) -> usize {
    view as u32 as usize
}

/// The layout of a [`RawByteView`], lifetime-free: what a kernel reads by field.
#[repr(C)]
#[derive(Clone, Copy, StagedType)]
pub(crate) struct ViewRepr {
    #[staged(u128)]
    view: u128,
    /// The table: `nbuf` entries.
    #[staged(SPtr<ByteBuffer>)]
    buffers: *const ByteBuffer,
    #[staged(u64)]
    nbuf: u64,
}

/// The runtime value of a [`ByteView<K>`]: an Arrow view of kind `K` and the table it
/// indexes, borrowed for `'a`. A kernel argument or result is a `RawByteView<'call, K>`,
/// so a value a kernel returns cannot outlive the arguments it was read from.
///
/// Built safely, a long view names bytes inside its table, and its bytes are of its kind
/// (UTF-8 for [`Utf8`]): [`inline`](Self::inline) and [`in_table`](Self::in_table)
/// check both, so a kernel reads its bytes with no check of its own.
#[repr(transparent)]
pub struct RawByteView<'a, K: ByteKind = Binary> {
    repr: ViewRepr,
    _table: PhantomData<(&'a [ByteBuffer], fn() -> K)>,
}

impl<K: ByteKind> Clone for RawByteView<'_, K> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<K: ByteKind> Copy for RawByteView<'_, K> {}

impl<K: ByteKind> std::fmt::Debug for RawByteView<'_, K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawByteView")
            .field("view", &self.repr.view)
            .finish()
    }
}

/// The empty string: an inline view of no bytes, with no table.
impl<K: ByteKind> Default for RawByteView<'static, K> {
    fn default() -> Self {
        Self::from_repr(0, std::ptr::null(), 0)
    }
}

impl<'a, K: ByteKind> RawByteView<'a, K> {
    fn from_repr(view: u128, buffers: *const ByteBuffer, nbuf: u64) -> Self {
        Self {
            repr: ViewRepr {
                view,
                buffers,
                nbuf,
            },
            _table: PhantomData,
        }
    }

    /// An inline value, with no table. `None` when `bytes` is too long to be one, or not
    /// of kind `K`.
    pub fn inline(bytes: &[u8]) -> Option<RawByteView<'static, K>> {
        (bytes.len() <= MAX_INLINE_LEN && K::holds(bytes))
            .then(|| RawByteView::from_repr(make_view(bytes, 0, 0), std::ptr::null(), 0))
    }

    /// `view` read against `table`. `None` when it is not a value of kind `K` there: a long
    /// view naming bytes outside the table (a `buf_idx` past it, or an `offset + len` past
    /// its entry), an inline view whose padding is not zero, or bytes not of kind `K`.
    pub fn in_table(view: u128, table: &'a [ByteBuffer]) -> Option<Self> {
        let len = view_len(view);
        let value = Self::from_repr(view, table.as_ptr(), table.len() as u64);
        if len > MAX_INLINE_LEN {
            let buffer = table.get((view >> 64) as u32 as usize)?;
            let offset = (view >> 96) as u32 as usize;
            if offset + len > buffer.as_slice().len() {
                return None;
            }
        } else if len < MAX_INLINE_LEN && view >> (32 + 8 * len) != 0 {
            return None;
        }
        K::holds(value.bytes()).then_some(value)
    }

    /// The Arrow view.
    pub fn view(&self) -> u128 {
        self.repr.view
    }

    /// The bytes it stands for: in the view itself when inline, so borrowed from `self`.
    pub fn bytes(&self) -> &[u8] {
        let len = view_len(self.repr.view);
        if len <= MAX_INLINE_LEN {
            // SAFETY: `view` is 16 bytes of `self`, little-endian; the data starts at byte
            // 4, and `len <= 12` of them are the value.
            let data = unsafe { (&raw const self.repr.view as *const u8).add(4) };
            // SAFETY: as above; the slice borrows `self`.
            return unsafe { std::slice::from_raw_parts(data, len) };
        }
        let buf_idx = (self.repr.view >> 64) as u32 as usize;
        let offset = (self.repr.view >> 96) as u32 as usize;
        // SAFETY: the table has `nbuf` entries alive for `'a`, and a long view names
        // bytes inside entry `buf_idx` (every constructor).
        let table =
            unsafe { std::slice::from_raw_parts(self.repr.buffers, self.repr.nbuf as usize) };
        &table[buf_idx].as_slice()[offset..offset + len]
    }
}

impl RawByteView<'_, Utf8> {
    /// The string it stands for.
    pub fn as_str(&self) -> &str {
        // SAFETY: a `Utf8` value's bytes are UTF-8: every safe constructor checks, and
        // every unsafe one requires it.
        unsafe { std::str::from_utf8_unchecked(self.bytes()) }
    }
}

// =============================================================================
// Kinds
// =============================================================================

mod sealed {
    pub trait Sealed {
        /// Whether `bytes` are a value of this kind.
        fn holds(bytes: &[u8]) -> bool;
    }
}

/// What a view's bytes are, as Arrow's `ByteViewType`. `Copy`, like every kind marker,
/// so types generic over a kind derive `Clone` and `Copy`.
pub trait ByteKind: sealed::Sealed + Copy + 'static {}

/// Valid UTF-8, as Arrow's `StringViewType`.
#[derive(Clone, Copy, Debug)]
pub enum Utf8 {}

/// Any bytes, as Arrow's `BinaryViewType`.
#[derive(Clone, Copy, Debug)]
pub enum Binary {}

impl sealed::Sealed for Utf8 {
    fn holds(bytes: &[u8]) -> bool {
        std::str::from_utf8(bytes).is_ok()
    }
}
impl sealed::Sealed for Binary {
    fn holds(_: &[u8]) -> bool {
        true
    }
}
impl ByteKind for Utf8 {}
impl ByteKind for Binary {}

// =============================================================================
// The staged type
// =============================================================================

/// A byte string of kind `K`: an Arrow view and its buffer table (a [`RawByteView`] at
/// run time). `Copy`, no lifetime; the host keeps the table and its blocks alive for the
/// kernel call.
///
/// **Valid by construction.** A long view names bytes inside its table, whatever made
/// it: a kernel argument or constant (checked on the host, [`RawByteView`]), an Arrow
/// array's row (Arrow checks every view when the array is built), a value a pool made
/// ([`StagedPool`](crate::pool::StagedPool)), or [`ByteView::from_parts`], which checks
/// a view of unknown origin once, where it is made. Reading the bytes checks nothing.
#[derive(Clone, Copy)]
pub struct ByteView<K: ByteKind>(PhantomData<fn() -> K>);

/// A staged `&str`: valid UTF-8.
pub type Str = ByteView<Utf8>;

/// A staged `&[u8]`.
pub type Bin = ByteView<Binary>;

// SAFETY: every layout question is answered by `ViewRepr`, the layout of `RawByteView`,
// its runtime value (`repr(transparent)` over it).
unsafe impl<K: ByteKind> StagedType for ByteView<K> {
    type RuntimeValue = RawByteView<'static, K>;

    fn scalar_type() -> ScalarType {
        ViewRepr::scalar_type()
    }

    fn size_of() -> usize {
        ViewRepr::size_of()
    }

    fn align_of() -> usize {
        ViewRepr::align_of()
    }

    fn is_copy_struct() -> bool {
        true
    }

    fn leaves() -> Option<Leaves> {
        ViewRepr::leaves()
    }
}

// SAFETY: a view is 16 plain bytes (`u128`), copied by copying them.
unsafe impl<K: ByteKind> CopyType for ByteView<K> {}

// SAFETY: a `RawByteView<'call, K>` is the runtime value with its table borrowed for the
// call; its every constructor keeps a long view inside the table, and its bytes of kind `K`.
unsafe impl<K: ByteKind> RuntimeParam for ByteView<K> {
    type Arg<'call> = RawByteView<'call, K>;
}

// SAFETY: a kernel's result is built from its arguments (borrowed for the call) or its
// constants (alive while the executable is), so it lives for the call.
unsafe impl<K: ByteKind> RuntimeResult for ByteView<K> {
    type Output<'call> = RawByteView<'call, K>;
}

// SAFETY: the view and the table's address and length, as `RawByteView` lays them out. A
// constant's table lives as long as the program: `'static`.
impl<K: ByteKind> crate::types::constant_sealed::Sealed for ByteView<K> {}
impl<K: ByteKind> ConstantType for ByteView<K> {
    fn codegen_constant(
        value: &RawByteView<'static, K>,
        ctx: &mut CompilationContext<'_>,
    ) -> RawValue {
        let view = u128::codegen_constant(&value.repr.view, ctx);
        let buffers = const_ptr::<ByteBuffer>(value.repr.buffers).codegen(ctx);
        let nbuf = u64::codegen_constant(&value.repr.nbuf, ctx);
        view_value(ctx, view, Value::into_raw(buffers), nbuf)
    }
}

/// A `ByteView` from its three fields' values.
fn view_value(
    ctx: &mut CompilationContext,
    view: RawValue,
    buffers: RawValue,
    nbuf: RawValue,
) -> RawValue {
    ctx.struct_value::<ViewRepr>(&[
        (
            Shape::of::<u128>(),
            ViewReprType::__field_view::OFFSET,
            view,
        ),
        (
            Shape::of::<SPtr<ByteBuffer>>(),
            ViewReprType::__field_buffers::OFFSET,
            buffers,
        ),
        (Shape::of::<u64>(), ViewReprType::__field_nbuf::OFFSET, nbuf),
    ])
}

/// A [`ByteView`] from a view and the table it indexes. See [`ByteView::from_raw_parts`].
#[derive(Clone, Copy)]
pub struct MakeByteView<V, B, N, K> {
    view: V,
    buffers: B,
    nbuf: N,
    _k: PhantomData<fn() -> K>,
}

impl<V, B, N, K> Staged for MakeByteView<V, B, N, K>
where
    V: Staged<Out = u128>,
    B: Staged<Out = SPtr<ByteBuffer>>,
    N: Staged<Out = u64>,
    K: ByteKind,
{
    type Out = ByteView<K>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        let view = Value::into_raw(self.view.codegen(ctx));
        let buffers = Value::into_raw(self.buffers.codegen(ctx));
        let nbuf = Value::into_raw(self.nbuf.codegen(ctx));
        Value::from_raw(view_value(ctx, view, buffers, nbuf))
    }
}

/// `view` against the `nbuf` entries at `buffers`, checked: a long view naming bytes
/// outside them stops the program (a trap). An inline view reads no table.
///
/// # Safety
///
/// At execution, the `nbuf` entries at `buffers` are alive for the kernel call, and for
/// `Utf8` the value's bytes are UTF-8.
pub(crate) unsafe fn checked_view<K: ByteKind>(
    ctx: &Ctx,
    view: Var<u128>,
    buffers: Var<SPtr<ByteBuffer>>,
    nbuf: Var<u64>,
) -> Var<ByteView<K>> {
    let len = ctx.bind(int_cast::<u64, u32, _>(low_u32(view)));
    ctx.if_then(gt(len, MAX_INLINE_LEN as u64), |ctx| {
        let buf_idx = ctx.bind(int_cast::<u64, u32, _>(low_u32(view >> 64u128)));
        let offset = ctx.bind(int_cast::<u64, u32, _>(low_u32(view >> 96u128)));
        ctx.emit(check(
            lt(buf_idx, nbuf),
            "a byte view's buffer is outside its table",
        ));
        let buffer = ctx.bind(ptr_offset(buffers, int_cast::<i64, u64, _>(buf_idx)));
        // SAFETY: entry `buf_idx` is one of the table's `nbuf` (checked above), alive for
        // the call (the caller).
        let size = ctx.bind(unsafe { load_field_unchecked(buffer, ByteBufferType::len()) });
        // Both are below 2^32, so the sum does not wrap.
        ctx.emit(check(
            le(offset + len, size),
            "a byte view's bytes are outside its buffer",
        ));
    });
    // SAFETY: a long view names bytes inside the table (checked above, and an inline one
    // names none); the table is alive and the bytes of kind `K` (the caller).
    ctx.bind(unsafe { ByteView::from_raw_parts(view, buffers, nbuf) })
}

/// [`checked_view`] over a borrowed table, which is alive for the call.
fn parts<V, K>(ctx: &Ctx, view: V, table: Var<SRef<Slice<ByteBuffer>>>) -> Var<ByteView<K>>
where
    V: IntoStaged<u128>,
    V::Staged: 'static,
    K: ByteKind,
{
    let view = ctx.bind(view.into_staged());
    let (buffers, nbuf) = (ctx.bind(table.into_ptr()), ctx.bind(table.len()));
    // SAFETY: a borrowed table's entries are alive for the borrow (`ByteBuffer`); a `Utf8`
    // caller's bytes are UTF-8 (`ByteView::<Utf8>::from_parts`).
    unsafe { checked_view(ctx, view, buffers, nbuf) }
}

impl ByteView<Binary> {
    /// The value of `view` against `table`, the table its `buf_idx` indexes: an Arrow
    /// array's buffers, or a pool's. Safe: a table is borrowed from the owner of its
    /// bytes (see [`ByteBuffer`]), and a long view is checked against it here, once (a
    /// view outside its table stops the program), so its bytes are read with no check.
    ///
    /// For a view whose origin is unknown. A view its owner made is valid already:
    /// read an Arrow array's rows through arrow-lms, a pool's values through the pool.
    pub fn from_parts<V>(ctx: &Ctx, view: V, table: Var<SRef<Slice<ByteBuffer>>>) -> Var<Bin>
    where
        V: IntoStaged<u128>,
        V::Staged: 'static,
    {
        parts(ctx, view, table)
    }
}

impl ByteView<Utf8> {
    /// [`ByteView::<Binary>::from_parts`], as a string.
    ///
    /// # Safety
    ///
    /// At execution, the value's bytes are UTF-8: a [`Str`] promises it to whoever reads
    /// it as `&str` ([`RawByteView::as_str`]). Its memory is checked as a [`Bin`]'s.
    pub unsafe fn from_parts<V>(ctx: &Ctx, view: V, table: Var<SRef<Slice<ByteBuffer>>>) -> Var<Str>
    where
        V: IntoStaged<u128>,
        V::Staged: 'static,
    {
        parts(ctx, view, table)
    }
}

impl<K: ByteKind> ByteView<K> {
    /// [`from_parts`](ByteView::<Binary>::from_parts) over a table by address and
    /// length, as a raw descriptor (an Arrow array's) holds it.
    ///
    /// # Safety
    ///
    /// At execution, the `nbuf` entries at `buffers` are alive for the kernel call, a long
    /// view names bytes inside one of them (nothing checks it again), and for `Utf8` the
    /// value's bytes are UTF-8.
    pub unsafe fn from_raw_parts<V, B, N>(
        view: V,
        buffers: B,
        nbuf: N,
    ) -> MakeByteView<V::Staged, B::Staged, N::Staged, K>
    where
        V: IntoStaged<u128>,
        B: IntoStaged<SPtr<ByteBuffer>>,
        N: IntoStaged<u64>,
    {
        MakeByteView {
            view: view.into_staged(),
            buffers: buffers.into_staged(),
            nbuf: nbuf.into_staged(),
            _k: PhantomData,
        }
    }
}

impl Var<Bin> {
    /// The same value as a string.
    ///
    /// # Safety
    ///
    /// At execution, its bytes are UTF-8 (see [`ByteView::<Utf8>::from_parts`]).
    pub unsafe fn assume_utf8(
        self,
    ) -> MakeByteView<
        impl Staged<Out = u128>,
        impl Staged<Out = SPtr<ByteBuffer>>,
        impl Staged<Out = u64>,
        Utf8,
    > {
        // SAFETY: the view and table of a valid value, alive for the call; UTF-8 is the
        // caller's.
        unsafe { ByteView::from_raw_parts(self.view(), self.buffers(), self.buffer_count()) }
    }
}

/// A byte string baked into a kernel: [`byte_literal`] or [`str_literal`].
pub struct ByteLiteral<K> {
    bytes: Vec<u8>,
    _k: PhantomData<fn() -> K>,
}

/// `bytes` as a constant. A short value is its view; a long one is copied into the
/// executable, with a one-entry table of its own, and freed with its code.
pub fn byte_literal(bytes: &[u8]) -> ByteLiteral<Binary> {
    ByteLiteral {
        bytes: bytes.to_vec(),
        _k: PhantomData,
    }
}

/// `text` as a constant: [`byte_literal`], as a string.
pub fn str_literal(text: &str) -> ByteLiteral<Utf8> {
    ByteLiteral {
        bytes: text.as_bytes().to_vec(),
        _k: PhantomData,
    }
}

impl<K: ByteKind> Staged for ByteLiteral<K> {
    type Out = ByteView<K>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        if let Some(inline) = RawByteView::<K>::inline(&self.bytes) {
            return Const::<ByteView<K>>::new(inline).codegen(ctx);
        }
        let view = make_view(&self.bytes, 0, 0);
        // SAFETY: the bytes are kept with the table below, by the executable, unchanged
        // until after its code is freed. A `Vec`'s buffer does not move with the `Vec`.
        // They are of kind `K`: `str_literal` took them from a `&str`.
        let table = vec![unsafe { ByteBuffer::new(&self.bytes) }];
        let buffers = table.as_ptr();
        ctx.kept.push(Box::new((self.bytes, table)));
        let view = u128::codegen_constant(&view, ctx);
        let buffers = Value::into_raw(const_ptr::<ByteBuffer>(buffers).codegen(ctx));
        let nbuf = u64::codegen_constant(&1, ctx);
        Value::from_raw(view_value(ctx, view, buffers, nbuf))
    }
}

// =============================================================================
// Staged operations
// =============================================================================

/// The low `u32` of a `u128` expression.
fn low_u32<E: Staged<Out = u128>>(e: E) -> impl Staged<Out = u32> {
    int_cast::<u32, u128, _>(e)
}

/// The sign of `a` against `b`: `-1`, `0` or `1`.
fn sign<T: crate::num::Ordered>(a: Var<T>, b: Var<T>) -> impl Staged<Out = i8> + use<T> {
    select(lt(a, b), -1i8, select(gt(a, b), 1i8, 0i8))
}

/// `ptr + i` bytes.
fn byte_at(ptr: Var<SPtr<u8>>, i: Var<u64>) -> impl Staged<Out = SPtr<u8>> {
    ptr_offset(ptr, int_cast::<i64, u64, _>(i))
}

/// The `T` at byte `i` of a value's data `ptr`, read unaligned: every read of a value's
/// bytes. `ptr` is a value's [`data`](Var::data) (or a position in it), and every caller
/// reads inside the value: `i + size_of::<T>() <= len`, or within the zero-padded
/// inline slot.
fn read_at<T: crate::num::Int + 'static>(ctx: &Ctx, ptr: Var<SPtr<u8>>, i: Var<u64>) -> Var<T> {
    // SAFETY: the bytes are the value's own (`ByteView::from_parts`), and the callers
    // stay inside them (above).
    ctx.bind(unsafe { read_unaligned::<T, _>(byte_at(ptr, i)) })
}

/// The word of 8 bytes at `ptr + i`, big-endian: its first byte most significant, so
/// words order as their bytes.
fn word_be(ctx: &Ctx, ptr: Var<SPtr<u8>>, i: Var<u64>) -> Var<u64> {
    ctx.bind(swap_bytes(read_at::<u64>(ctx, ptr, i)))
}

/// The word of 8 bytes at `ptr + i`, little-endian, as a view's inline bytes are.
fn word_le(ctx: &Ctx, ptr: Var<SPtr<u8>>, i: Var<u64>) -> Var<u64> {
    read_at(ctx, ptr, i)
}

/// The byte at `ptr + i`.
fn byte(ctx: &Ctx, ptr: Var<SPtr<u8>>, i: Var<u64>) -> Var<u8> {
    read_at(ctx, ptr, i)
}

/// The first index in `start..end` where the bytes at `a` and `b` differ, `end` if none
/// does: 8 at a time while a word fits, then one at a time (from inside the differing
/// word, if one was found).
fn first_difference(
    ctx: &Ctx,
    a: Var<SPtr<u8>>,
    b: Var<SPtr<u8>>,
    start: Var<u64>,
    end: Var<u64>,
) -> Var<u64> {
    let i = ctx.var(start);
    ctx.iterate(|ctx, done| {
        ctx.exit_if(gt(i + 8u64, end), done);
        ctx.exit_if(ne(word_be(ctx, a, i), word_be(ctx, b, i)), done);
        ctx.store(i, i + 8u64);
    });
    ctx.iterate(|ctx, done| {
        ctx.exit_if(ge(i, end), done);
        ctx.exit_if(ne(byte(ctx, a, i), byte(ctx, b, i)), done);
        ctx.store(i, i + 1u64);
    });
    i
}

/// Whether the bytes at `a` and `b` in `start..end` are equal: 8 at a time while a word
/// fits, then the last 8 (overlapping the words before) if there are that many, else one
/// at a time. Equality needs no byte order, so words are read as they lie.
fn bytes_eq(
    ctx: &Ctx,
    a: Var<SPtr<u8>>,
    b: Var<SPtr<u8>>,
    start: Var<u64>,
    end: Var<u64>,
) -> Var<bool> {
    ctx.join(|ctx, out| {
        let i = ctx.var(start);
        ctx.iterate(|ctx, done| {
            ctx.exit_if(gt(i + 8u64, end), done);
            let differ = ne(word_le(ctx, a, i), word_le(ctx, b, i));
            ctx.if_then(differ, |ctx| ctx.goto(out, false));
            ctx.store(i, i + 8u64);
        });
        ctx.if_then(ge(i, end), |ctx| ctx.goto(out, true));
        ctx.if_then(ge(end - start, 8u64), |ctx| {
            let tail = ctx.bind(end - 8u64);
            ctx.goto(out, eq(word_le(ctx, a, tail), word_le(ctx, b, tail)));
        });
        ctx.iterate(|ctx, done| {
            ctx.exit_if(ge(i, end), done);
            ctx.if_then(ne(byte(ctx, a, i), byte(ctx, b, i)), |ctx| {
                ctx.goto(out, false)
            });
            ctx.store(i, i + 1u64);
        });
        true
    })
}

impl<K: ByteKind> Var<ByteView<K>> {
    /// The Arrow view.
    pub fn view(self) -> impl Staged<Out = u128> {
        // SAFETY: a `ByteView`'s value is a `ViewRepr`.
        unsafe { load_field_unchecked(self, ViewReprType::view()) }
    }

    /// The buffer table the view's `buf_idx` indexes.
    pub fn buffers(self) -> impl Staged<Out = SPtr<ByteBuffer>> {
        // SAFETY: a `ByteView`'s value is a `ViewRepr`.
        unsafe { load_field_unchecked(self, ViewReprType::buffers()) }
    }

    /// The number of entries in the table.
    pub fn buffer_count(self) -> impl Staged<Out = u64> {
        // SAFETY: a `ByteView`'s value is a `ViewRepr`.
        unsafe { load_field_unchecked(self, ViewReprType::nbuf()) }
    }

    /// The length in bytes.
    pub fn byte_len(self) -> impl Staged<Out = u64> {
        int_cast::<u64, u32, _>(low_u32(self.view()))
    }

    /// Whether the bytes are in the view itself.
    pub fn is_inline(self) -> impl Staged<Out = bool> {
        le(self.byte_len(), MAX_INLINE_LEN as u64)
    }

    /// The first 4 bytes, zero padded, as a little-endian `u32`.
    pub fn prefix(self) -> impl Staged<Out = u32> {
        low_u32(shr(self.view(), 32u128))
    }

    /// The address of the first byte. An inline value's bytes are copied to a stack slot
    /// of its own, so a value from a register is addressed like one in a buffer. The slot
    /// is zeroed past the view, so a word read at byte 8 of the data is the last 4 bytes,
    /// zero padded, as [`words`](Self::words) reads it.
    fn data(self, ctx: &Ctx) -> Var<SPtr<u8>> {
        let view = ctx.bind(self.view());
        ctx.join(|ctx, out| {
            ctx.if_then(self.is_inline(), |ctx| {
                let slot = ctx.bind(stack_array::<u128>(2));
                // SAFETY: the slot holds two `u128`s.
                ctx.emit(unsafe { store(slot, view) });
                // SAFETY: as above, the second.
                ctx.emit(unsafe {
                    store(ptr_offset_mut(slot, Const::new(1i64)), Const::new(0u128))
                });
                let bytes = ptr_cast::<u8, u128, _>(ptr_as_const(slot));
                // The data starts 4 bytes into the 16-byte slot.
                ctx.goto(out, ptr_offset(bytes, Const::new(4i64)));
            });
            // SAFETY: not inline (above).
            unsafe { self.long_data(ctx) }
        })
    }

    /// The address of a long value's bytes: `offset` into entry `buf_idx` of its table.
    /// No check: a value's long view names bytes inside its table ([`ByteView`]).
    ///
    /// # Safety
    ///
    /// At execution, the value is long: an inline view's `buf_idx` and `offset` are its
    /// data.
    pub(crate) unsafe fn long_data(self, ctx: &Ctx) -> Var<SPtr<u8>> {
        let view = ctx.bind(self.view());
        let buf_idx = int_cast::<i64, u32, _>(low_u32(view >> 64u128));
        let offset = int_cast::<i64, u32, _>(low_u32(view >> 96u128));
        let buffer = ctx.bind(ptr_offset(self.buffers(), buf_idx));
        // SAFETY: a long value's `buf_idx` is an entry of its table, alive for the call
        // (`ByteView`); the caller promises the value is long.
        let base = ctx.bind(unsafe { load_field_unchecked(buffer, ByteBufferType::ptr()) });
        ctx.bind(ptr_offset(base, offset))
    }

    /// Its bytes, for an extern that reads them during the call. An inline value's
    /// bytes are a copy on this kernel's stack, so the slice is valid only while the
    /// kernel runs.
    pub fn as_slice(self, ctx: &Ctx) -> Var<RawSlice<u8>> {
        let (data, len) = (self.data(ctx), ctx.bind(self.byte_len()));
        // SAFETY: `len` bytes at `data`: the value's own (`ByteView::from_parts`).
        ctx.bind(unsafe { slice_from_raw_parts::<u8, _, _>(data, len) })
    }

    /// Its bytes as little-endian 8-byte words: a short value's 12 data bytes as two
    /// words, zero padded; a long value's 8 at a time, the last word its final 8 bytes
    /// (overlapping the word before it when the length is not a multiple of 8). The
    /// length is not among them; a hash adds it.
    pub fn words(self, ctx: &Ctx) -> impl StagedIterator<Item = u64> {
        let inline = ctx.bind(self.is_inline());
        let len = ctx.bind(self.byte_len());
        // Both kinds read the same way, from one loop with no branch: word `k` at byte
        // `min(8k, last)` of the data. Inline, the data is 20 zero-padded bytes on the
        // stack, read as two words at 0 and 8. Long, a value has more than 8 bytes, so
        // the final word, at `len - 8`, ends at its end.
        let data = self.data(ctx);
        let last = ctx.bind(select(inline, 8u64, len - 8u64));
        let n = select(inline, 2u64, (len + 7u64) / 8u64);
        range(0u64, n)
            .map(move |ctx, k: Var<u64>| word_le(ctx, data, ctx.bind(min(k * 8u64, last))))
    }

    /// Whether the two hold the same bytes. Both are of one kind:
    ///
    /// ```compile_fail
    /// use rust_lms::prelude::*;
    /// fn mixed(ctx: &Ctx, s: Var<Str>, b: Var<Bin>) {
    ///     let _ = s.bytes_eq(ctx, b);
    /// }
    /// ```
    pub fn bytes_eq(self, ctx: &Ctx, other: Self) -> Var<bool> {
        let (a, b) = (ctx.bind(self.view()), ctx.bind(other.view()));
        ctx.join(|ctx, out| {
            // The length and prefix.
            let (lo_a, lo_b) = (int_cast::<u64, u128, _>(a), int_cast::<u64, u128, _>(b));
            ctx.if_then(ne(lo_a, lo_b), |ctx| ctx.goto(out, false));
            // Both inline: the rest of the view.
            ctx.if_then(self.is_inline(), |ctx| ctx.goto(out, eq(a, b)));
            // Both long, of one length: the bytes after the prefix.
            let len = ctx.bind(self.byte_len());
            // SAFETY: neither is inline: they have one length, and not an inline one.
            let (da, db) = unsafe { (self.long_data(ctx), other.long_data(ctx)) };
            bytes_eq(ctx, da, db, ctx.var(4u64), len)
        })
    }

    /// The order of the two's bytes, as `Ord for [u8]`: `-1`, `0` or `1`.
    pub fn compare(self, ctx: &Ctx, other: Self) -> Var<i8> {
        let (a, b) = (ctx.bind(self.view()), ctx.bind(other.view()));
        let (len_a, len_b) = (ctx.bind(self.byte_len()), ctx.bind(other.byte_len()));
        ctx.join(|ctx, out| {
            // Both inline: the data big-endian above the length, as one integer.
            let both_inline = bitand(self.is_inline(), other.is_inline());
            ctx.if_then(both_inline, |ctx| {
                let key =
                    |v: Var<u128>| (swap_bytes(v) << 32u128) | int_cast::<u128, u32, _>(low_u32(v));
                let (ka, kb) = (ctx.bind(key(a)), ctx.bind(key(b)));
                ctx.goto(out, sign(ka, kb));
            });
            // The prefixes, big-endian.
            let (pa, pb) = (
                ctx.bind(swap_bytes(self.prefix())),
                ctx.bind(swap_bytes(other.prefix())),
            );
            ctx.if_then(ne(pa, pb), |ctx| ctx.goto(out, sign(pa, pb)));
            // The first differing byte after the prefix, to the shorter's end; else the
            // lengths.
            let (da, db) = (self.data(ctx), other.data(ctx));
            let n = ctx.bind(min(len_a, len_b));
            let i = first_difference(ctx, da, db, ctx.var(4u64), n);
            ctx.if_then(lt(i, n), |ctx| {
                ctx.goto(out, sign(byte(ctx, da, i), byte(ctx, db, i)));
            });
            sign(len_a, len_b)
        })
    }

    /// Whether its bytes start with `prefix`'s.
    pub fn starts_with(self, ctx: &Ctx, prefix: Self) -> Var<bool> {
        let (len, n) = (ctx.bind(self.byte_len()), ctx.bind(prefix.byte_len()));
        ctx.join(|ctx, out| {
            ctx.if_then(gt(n, len), |ctx| ctx.goto(out, false));
            // The first `min(n, 4)` bytes, from the prefixes; then the rest.
            let checked = ctx.bind(min(n, 4u64));
            let mask = ctx.bind(int_cast::<u32, u64, _>(shl(1u64, checked * 8u64) - 1u64));
            let differ = bitand(bitxor(self.prefix(), prefix.prefix()), mask);
            ctx.if_then(ne(differ, 0u32), |ctx| ctx.goto(out, false));
            let (da, dp) = (self.data(ctx), prefix.data(ctx));
            bytes_eq(ctx, da, dp, checked, n)
        })
    }

    /// Whether its bytes end with `suffix`'s.
    pub fn ends_with(self, ctx: &Ctx, suffix: Self) -> Var<bool> {
        let (len, n) = (ctx.bind(self.byte_len()), ctx.bind(suffix.byte_len()));
        ctx.join(|ctx, out| {
            ctx.if_then(gt(n, len), |ctx| ctx.goto(out, false));
            let (da, ds) = (self.data(ctx), suffix.data(ctx));
            let tail = ctx.bind(byte_at(da, ctx.bind(len - n)));
            bytes_eq(ctx, tail, ds, ctx.var(0u64), n)
        })
    }

    /// Whether `needle`'s bytes occur in its bytes: each start in turn.
    pub fn contains(self, ctx: &Ctx, needle: Self) -> Var<bool> {
        let (len, n) = (ctx.bind(self.byte_len()), ctx.bind(needle.byte_len()));
        ctx.join(|ctx, out| {
            ctx.if_then(gt(n, len), |ctx| ctx.goto(out, false));
            let (dh, dn) = (self.data(ctx), needle.data(ctx));
            let last = ctx.bind(len - n);
            let i = ctx.var(0u64);
            ctx.iterate(|ctx, done| {
                ctx.exit_if(gt(i, last), done);
                let at = ctx.bind(byte_at(dh, i));
                let found = bytes_eq(ctx, at, dn, ctx.var(0u64), n);
                ctx.if_then(found, |ctx| ctx.goto(out, true));
                ctx.store(i, i + 1u64);
            });
            false
        })
    }
}

/// The UTF-8 continuation bytes (`0b10xx_xxxx`) of the 12 data bytes of an inline view:
/// bit 7 set and bit 6 clear, counted 12 at a time.
const DATA_HIGH_BITS: u128 = 0x8080_8080_8080_8080_8080_8080;

impl Var<Str> {
    /// The length in characters, as `str::chars().count()`. An inline string is counted
    /// in staged code; a longer one by the [`utf8_len`] extern.
    ///
    /// Only UTF-8 has characters; binary data has bytes:
    ///
    /// ```compile_fail
    /// use rust_lms::prelude::*;
    /// fn chars(ctx: &Ctx, b: Var<Bin>, utf8_len: ExternRef<Utf8LenExtern>) {
    ///     let _ = b.len(ctx, utf8_len);
    /// }
    /// ```
    pub fn len(self, ctx: &Ctx, utf8_len: ExternRef<Utf8LenExtern>) -> Var<u64> {
        let len = ctx.bind(self.byte_len());
        ctx.join(|ctx, out| {
            ctx.if_then(self.is_inline(), |ctx| {
                // Valid UTF-8 has one non-continuation byte per character. Padding
                // bytes are zero, which are not continuation bytes.
                let data = ctx.bind(shr(self.view(), 32u128));
                let continuation = bitand(
                    bitand(data, bitxor(data << 1u128, u128::MAX)),
                    DATA_HIGH_BITS,
                );
                let continuation = int_cast::<u64, u128, _>(count_ones(continuation));
                ctx.goto(out, len - continuation);
            });
            call_extern1(utf8_len, self.as_slice(ctx))
        })
    }
}

/// The number of characters of valid UTF-8: the bytes that are not continuation bytes.
/// For a [`Str`] longer than [`MAX_INLINE_LEN`]; see [`Var::len`].
#[extern_fn]
// Not `pub`: a safe host call with a stale `FatSlice` would read freed bytes. Staged
// code reaches it through `Utf8LenExtern`.
fn utf8_len(bytes: FatSlice<u8>) -> u64 {
    // SAFETY: `bytes` is a valid `(ptr, len)` produced by staged code for the call.
    let bytes = unsafe { bytes.as_slice() };
    bytes.iter().filter(|&&b| (b as i8) >= -0x40).count() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_round_trip_through_their_bytes() {
        let block = b"0123456789abcdefghijklmnopqrstuvwxyz".to_vec();
        // SAFETY: `block` outlives the table and is not written.
        let table = unsafe { [ByteBuffer::new(b""), ByteBuffer::new(&block)] };
        for (bytes, offset) in [(&block[..0], 0), (&block[3..15], 3), (&block[5..30], 5)] {
            let view =
                RawByteView::<Binary>::in_table(make_view(bytes, 1, offset), &table).unwrap();
            assert_eq!(view.bytes(), bytes);
            assert_eq!(view_len(view.view()), bytes.len());
        }
        // Past the table, and past the entry.
        assert!(RawByteView::<Binary>::in_table(make_view(&block[..20], 2, 0), &table).is_none());
        assert!(RawByteView::<Binary>::in_table(make_view(&block[..20], 1, 20), &table).is_none());
    }

    #[test]
    fn utf8_len_counts_characters() {
        for s in ["", "abc", "café", "日本語のテキスト", "a😀b"] {
            let bytes = FatSlice::from_slice(s.as_bytes());
            assert_eq!(utf8_len(bytes), s.chars().count() as u64, "{s}");
        }
    }
}
