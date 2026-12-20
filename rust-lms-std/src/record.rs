//! Dynamic, but typed, record layouts — the "Tuples" layer of the stack (see
//! `docs/path_to_umbra_group_by.md §4`).
//!
//! A record whose *shape is decided at query-compile time* (e.g. a GROUP BY's
//! aggregate payload: `sum(a)` vs `min(a),max(b),avg(c)` are different tuples)
//! cannot be a Rust `struct`. So we describe it with a [`RecordLayout`] built by
//! reserving fields one at a time. Each reservation returns a **typed token**
//! ([`FieldId<T>`]) — the *set* of fields is dynamic, but each field carries its
//! Rust type. A record's address is a pointer to [`Record`], never to bare bytes.
//! Reads/writes go through a [`DynamicRecord`], which hides that pointer and takes
//! tokens: passing the wrong type is a *compile*
//! error, and a token from a different layout panics at stage 0 (a layout brand),
//! so a mis-addressed field can never reach an unchecked pointer op.
//!
//! This is Umbra's `store(target + layout[slot].offset, value)`, but the offset is
//! never handled by the caller — only a typed, layout-bound token is.

use std::{
    marker::PhantomData,
    sync::atomic::{AtomicU64, Ordering},
};

use rust_lms::prelude::*;

/// The pointee of a record's address: the bytes of one record of some
/// [`RecordLayout`]. A record is `SMutPtr<Record>` / `SPtr<Record>` in generated code
/// and `*mut Record` on the host, so its address cannot be mixed up with one of any
/// other bytes; its fields are reached only through [`DynamicRecord`] / [`RecordRef`].
#[derive(StagedType)]
#[staged(opaque)]
pub struct Record {
    _bytes: [u8; 0],
}

/// Round `offset` up to a multiple of `align` (a power of two).
fn align_up(offset: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (offset + align - 1) & !(align - 1)
}

/// Brands each [`RecordLayout`] with a unique id, so a [`FieldId`] can only be used
/// on a record built from the layout that issued it.
static LAYOUT_SEQ: AtomicU64 = AtomicU64::new(1);

/// A record layout being built up field by field. Tracks the running size and the
/// max field alignment, so [`stride`](Self::stride) pads to pack records in an
/// array. Compute the *same* layout from the same field sequence on the host (to
/// size/init the buffer) and in codegen (to access fields) — they agree by
/// construction, exactly like a `#[repr(C)]` struct would.
///
/// Neither `Copy` nor `Clone`: two copies of one layout would each place their next field
/// at the same offset under the same brand, so two fields would overlap. Share a layout
/// by reference (an `Rc` for closures that outlive the scope). A copy that only reads,
/// for records of the fields reserved so far while the layout grows on, is a
/// [`snapshot`](Self::snapshot).
///
/// ```compile_fail
/// use rust_lms_std::RecordLayout;
///
/// let layout = RecordLayout::new();
/// let fork = layout.clone();
/// ```
#[derive(Debug)]
pub struct RecordLayout {
    id: u64,
    size: usize,
    align: usize,
    count: usize,
    /// A snapshot: it reserves no fields.
    frozen: bool,
}

impl RecordLayout {
    pub fn new() -> Self {
        RecordLayout {
            id: LAYOUT_SEQ.fetch_add(1, Ordering::Relaxed),
            size: 0,
            align: 1,
            count: 0,
            frozen: false,
        }
    }

    /// Reserve the next field of staged type `T`, returning its typed, layout-bound
    /// token. The field is placed at the next `T`-aligned offset.
    ///
    /// `T` must be [`ZeroValid`]: stack records and fresh table entries start zeroed, so
    /// a reference field would start as a null `&T`.
    ///
    /// ```compile_fail
    /// use rust_lms::prelude::*;
    /// use rust_lms_std::RecordLayout;
    ///
    /// let mut layout = RecordLayout::new();
    /// let _f = layout.field::<SRef<i64>>();
    /// ```
    pub fn field<T: StagedType + CopyType + ZeroValid + 'static>(&mut self) -> FieldId<T> {
        assert!(!self.frozen, "a snapshot of a layout reserves no fields");
        let a = T::align_of().max(1);
        let offset = align_up(self.size, a);
        let index = self.count;
        self.size = offset + T::size_of();
        self.align = self.align.max(a);
        self.count += 1;
        FieldId {
            layout: self.id,
            index,
            offset,
            _t: PhantomData,
        }
    }

    /// This layout as it is now, which reserves no fields: for records of the fields
    /// reserved so far (a key's, say), while this layout grows on into a larger record
    /// that starts with them. Its fields' tokens work on both; a field reserved later is
    /// past the end of a record made from the snapshot, which `DynamicRecord` refuses.
    pub fn snapshot(&self) -> RecordLayout {
        RecordLayout {
            frozen: true,
            ..*self
        }
    }

    /// One record's stride in bytes (size padded to the record's alignment, so a
    /// contiguous array of records keeps every field aligned).
    pub fn stride(&self) -> usize {
        align_up(self.size, self.align.max(1))
    }

    /// The record alignment (max field alignment).
    pub fn align(&self) -> usize {
        self.align.max(1)
    }

    /// Number of fields reserved so far.
    pub fn num_fields(&self) -> usize {
        self.count
    }

    /// The layout's brand: equal for every copy of one layout.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The address of record `index` in a packed, read-only array based at `base`: as
    /// [`record_ptr`](Self::record_ptr).
    pub fn record_ref_ptr<B>(&self, ctx: &Ctx, base: B, index: Var<u64>) -> Var<SPtr<Record>>
    where
        B: Staged<Out = SPtr<Record>> + 'static,
    {
        let stride = self.stride() as i64;
        let byte_off = ctx.bind(mul(int_cast::<i64, u64, _>(index), stride));
        ctx.bind(ptr_cast::<Record, u8, _>(ptr_offset(
            ptr_cast::<u8, Record, _>(base),
            byte_off,
        )))
    }

    /// The address of record `index` in a packed array based at `base`:
    /// `base + index * stride`. Address arithmetic only (wrapping, like `ptr_offset`), so
    /// safe; a record at `base` aligned for this layout gives one aligned too.
    pub fn record_ptr<B>(&self, ctx: &Ctx, base: B, index: Var<u64>) -> Var<SMutPtr<Record>>
    where
        B: Staged<Out = SMutPtr<Record>> + 'static,
    {
        let stride = self.stride() as i64;
        let byte_off = ctx.bind(mul(int_cast::<i64, u64, _>(index), stride));
        ctx.bind(ptr_cast_mut::<Record, u8, _>(ptr_offset_mut(
            ptr_cast_mut::<u8, Record, _>(base),
            byte_off,
        )))
    }

    /// A [`DynamicRecord`] for record `index` in a packed array based at `base`
    /// (`base + index * stride`). Use in an emit loop that walks records by index.
    ///
    /// # Safety
    ///
    /// At execution, `base.add(index * self.stride())` must identify a live,
    /// initialized record allocated with this layout and remain writable for
    /// every use of the returned handle.
    pub unsafe fn record<B>(&self, ctx: &Ctx, base: B, index: Var<u64>) -> DynamicRecord
    where
        B: Staged<Out = SMutPtr<Record>> + 'static,
    {
        let ptr = self.record_ptr(ctx, base, index);
        // SAFETY: required by this method's contract.
        unsafe { self.wrap(ptr) }
    }

    /// A [`DynamicRecord`] over an already-computed record pointer (e.g. one an
    /// extern handed back). Brands it with this layout so its tokens are accepted.
    ///
    /// # Safety
    ///
    /// `ptr` must identify a live, initialized record allocated with this
    /// layout and remain writable for every use of the returned handle.
    pub unsafe fn wrap(&self, ptr: Var<SMutPtr<Record>>) -> DynamicRecord {
        DynamicRecord {
            layout_id: self.id,
            size: self.size,
            ptr,
        }
    }
}

impl RecordLayout {
    /// A record of this layout in the kernel's stack frame, every byte zeroed here:
    /// scratch for a value built field by field, such as a group-by's states gathered
    /// before they are merged into the table. The slot is allocated once per call site,
    /// for the whole call, so this is called once and the record reused; zeroing it
    /// again is the caller's, through its fields.
    pub fn stack_record(&self, ctx: &Ctx) -> DynamicRecord {
        const WORD: usize = std::mem::size_of::<u128>();
        assert!(
            self.align() <= WORD,
            "a stack record is aligned to {WORD} bytes"
        );
        let words = self.stride().div_ceil(WORD).max(1);
        let slot = ctx.bind(stack_array::<u128>(words));
        for i in 0..words {
            // SAFETY: word `i` is within the slot just allocated, aligned for a u128.
            ctx.emit(unsafe {
                store(
                    ptr_offset_mut(slot, Const::<i64>::new(i as i64)),
                    Const::<u128>::new(0),
                )
            });
        }
        let ptr = ctx.bind(ptr_cast_mut::<Record, u128, _>(slot));
        DynamicRecord {
            layout_id: self.id,
            size: self.size,
            ptr,
        }
    }

    /// A read-only [`RecordRef`] over a record pointer: what a reader of a record it
    /// does not own takes.
    ///
    /// # Safety
    ///
    /// `ptr` must identify a live, initialized record allocated with this layout, unchanged
    /// for every use of the returned handle.
    pub unsafe fn wrap_ref(&self, ptr: Var<SPtr<Record>>) -> RecordRef {
        RecordRef {
            layout_id: self.id,
            size: self.size,
            ptr,
        }
    }
}

/// What a host struct holding records of a layout carries for a kernel to check on
/// entry, before it reads any record through the layout's tokens: the layout's brand and
/// its stride ([`RecordLayout::brand`], [`RecordLayout::check_brand`]). With both equal,
/// the kernel's field offsets are the records', and every field it reads is inside one.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, StagedType)]
pub struct LayoutBrand {
    #[staged(u64)]
    id: u64,
    #[staged(u64)]
    stride: u64,
}

impl RecordLayout {
    /// This layout's brand, for a host struct of its records to carry.
    pub fn brand(&self) -> LayoutBrand {
        LayoutBrand {
            id: self.id,
            stride: self.stride() as u64,
        }
    }

    /// Checks, where the kernel begins, that `brand`, read from the host struct the kernel
    /// is given, is this layout's: the program stops with `what` if not.
    pub fn check_brand(&self, ctx: &Ctx, brand: Var<LayoutBrand>, what: &'static str) {
        let id = ctx.bind(brand.get(LayoutBrandType::id()));
        let stride = ctx.bind(brand.get(LayoutBrandType::stride()));
        ctx.emit(assert(eq(id, Const::<u64>::new(self.id)), what));
        ctx.emit(assert(
            eq(stride, Const::<u64>::new(self.stride() as u64)),
            what,
        ));
    }
}

impl Default for RecordLayout {
    fn default() -> Self {
        Self::new()
    }
}

/// A typed, layout-bound handle to one field of a record: its byte offset plus the
/// staged type `T`, tagged with the id of the [`RecordLayout`] that issued it.
/// Only a [`RecordLayout::field`] call can make one, so its offset is always valid
/// for that layout; [`DynamicRecord`] checks the brand before touching memory.
///
/// A token holds no `T`, so it is `Send` and `Sync` whatever `T` is (a pointer
/// field's token among them): a layout can be shared by threads that each fill a
/// record of it.
pub struct FieldId<T> {
    layout: u64,
    index: usize,
    offset: usize,
    _t: PhantomData<fn() -> T>,
}

impl<T> Clone for FieldId<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for FieldId<T> {}

impl<T> FieldId<T> {
    /// This field's byte offset within a record (for host-side layout math, e.g.
    /// building an identity template).
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// This field's position in the layout (0-based, reservation order).
    pub fn index(&self) -> usize {
        self.index
    }
}

impl<T: StagedType> FieldId<T> {
    /// This field of the host record at `record`: the host's typed projection, as
    /// [`DynamicRecord`] is the kernel's.
    ///
    /// # Safety
    ///
    /// `record` points to a record of this field's layout, aligned for the layout. The
    /// result is then in the record and aligned for `T`'s runtime type.
    pub unsafe fn host_ptr(self, record: *mut Record) -> *mut T::RuntimeValue {
        // SAFETY: forwarded from this function's contract.
        unsafe { record.byte_add(self.offset).cast() }
    }
}

/// A typed view over one packed record — its address never surfaces.
/// Field access takes a [`FieldId<T>`]: the type is checked at *compile* time, and
/// the layout brand at stage 0, so you can neither read a field at the wrong type
/// nor address a field the record doesn't have. `Copy` — a brand + a pointer `Var`.
#[derive(Clone, Copy)]
pub struct DynamicRecord {
    layout_id: u64,
    /// The layout's size when this record was made: a field reserved afterwards is
    /// beyond the record's storage (see `check`).
    size: usize,
    ptr: Var<SMutPtr<Record>>,
}

impl DynamicRecord {
    /// Load field `field` (its type is inferred from the token).
    pub fn get<T: StagedType + CopyType + 'static>(&self, ctx: &Ctx, field: FieldId<T>) -> Var<T> {
        check_field(self.layout_id, self.size, &field);
        // SAFETY: `DynamicRecord`'s construction contract keeps the record
        // live, while the branded field token proves the offset and type.
        ctx.bind(unsafe { load_mut(self.field_ptr::<T>(field.offset)) })
    }

    /// Store `v` into field `field`.
    pub fn set<T: StagedType + CopyType + 'static>(&self, ctx: &Ctx, field: FieldId<T>, v: Var<T>) {
        check_field(self.layout_id, self.size, &field);
        // SAFETY: `DynamicRecord`'s construction contract keeps the record
        // writable, while the branded field token proves the offset and type.
        ctx.emit(unsafe { store(self.field_ptr::<T>(field.offset), v) });
    }

    /// `(ptr + offset) as *mut T`.
    fn field_ptr<T: StagedType + CopyType + 'static>(
        &self,
        offset: usize,
    ) -> impl Staged<Out = SMutPtr<T>> + use<T> {
        let at = ptr_offset_mut(
            ptr_cast_mut::<u8, Record, _>(self.ptr),
            Const::<i64>::new(offset as i64),
        );
        // SAFETY: aligned for `T`: a record is aligned for its layout (the contract of
        // every constructor), and `RecordLayout::field` aligns each field's offset.
        unsafe { ptr_cast_aligned_mut::<T, u8, _>(at) }
    }
}

/// The field is one of this record's: from its layout, and reserved before the record
/// was made, so it lies inside the record's storage. Both are stage-0 facts, checked
/// while staging at no run-time cost.
#[track_caller]
fn check_field<T: StagedType>(layout_id: u64, size: usize, field: &FieldId<T>) {
    assert_eq!(
        field.layout, layout_id,
        "FieldId (field #{}) is from a different RecordLayout than this record",
        field.index
    );
    assert!(
        field.offset + T::size_of() <= size,
        "FieldId (field #{}) was reserved after this record was made: it is past its end",
        field.index
    );
}

/// A read-only [`DynamicRecord`]: the same typed, layout-bound field reads over a
/// `*const Record`, and no writes.
#[derive(Clone, Copy)]
pub struct RecordRef {
    layout_id: u64,
    /// As [`DynamicRecord`]'s.
    size: usize,
    ptr: Var<SPtr<Record>>,
}

impl RecordRef {
    /// Load field `field` (its type is inferred from the token).
    pub fn get<T: StagedType + CopyType + 'static>(&self, ctx: &Ctx, field: FieldId<T>) -> Var<T> {
        check_field(self.layout_id, self.size, &field);
        let at = ptr_offset(
            ptr_cast::<u8, Record, _>(self.ptr),
            Const::<i64>::new(field.offset as i64),
        );
        // SAFETY: aligned for `T`, as in `DynamicRecord::field_ptr`; `RecordRef`'s
        // construction contract keeps the record live, and the branded field token
        // proves the offset (within the record) and the type.
        ctx.bind(unsafe { load(ptr_cast_aligned::<T, u8, _>(at)) })
    }
}
