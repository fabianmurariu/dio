//! A chained hash table whose lookups run in generated code: [`ChainedTable`].
//!
//! ```text
//!  TableHead                directory: 2^k chain heads    entries: chunks of 256, never moved
//! ┌───────────┐            ┌─────┐
//! │ dir    ───┼───────────▶│  ●──┼──▶ [next ● | hash | key… | state…] ──▶ [next ∅ | …]
//! │ mask      │            │  ∅  │
//! │ len       │            │  ●──┼──▶ [next ∅ | hash | key… | state…]
//! │ chunks ───┼──┐         └─────┘
//! └───────────┘  └──▶ [chunk 0][chunk 1]…   entry k: chunk k / 256, slot k % 256
//! ```
//!
//! An **entry** is a record of an [`EntryLayout`]: the table's own `next` (the chain) and
//! `hash`, then the caller's fields (keys and states). The work is split as in Umbra:
//!
//! - **find, generated, per row:** `dir[hash & mask]`, then along the chain, comparing
//!   `hash` before the caller's key equality;
//! - **insert, host, per new key** ([`chained_table_insert`]): the next entry of the
//!   current chunk, its `hash` set, linked in at the head of its chain, `len + 1`. At a
//!   chunk boundary it first adds a chunk and, when the directory is ¼ full, doubles it and
//!   relinks every entry;
//! - **init, generated:** the caller sets its fields on the new entry.
//!
//! The directory stays ⅛ to ¼ full, so chains are short and a lookup that finds its key
//! rarely walks past another. Entries never move, so an entry the kernel holds survives
//! every insert, except into a table with a cap (below). Every write to the table's
//! structure (`len`, the directory, the chunks) happens on the host; the kernel only reads
//! [`TableHead`]. `docs/chained_table.md` has the design and the measurements behind it.
//!
//! A table made [`with_cap`](ChainedTable::with_cap) **spills** when an insert finds it
//! holding `cap` entries: the host copies every entry out to one of [`PARTITIONS`]
//! in-memory partitions, by the top bits of its hash, empties the table and inserts.
//! [`into_spilled`](ChainedTable::into_spilled) spills what is left and hands the
//! partitions over ([`Spilled`]), with the table's pool, which holds the spilled entries'
//! byte strings; a kernel reads one partition's records back through [`StagedRun`], their
//! strings included ([`SpilledEntry::view`]). This is HyPer's pre-aggregation (`relational/jit_stage7_m4.md`): the
//! same key may be spilled more than once, so whoever reads the partitions merges.
//!
//! **Byte strings.** A table owns a [`BytesPool`], and an entry keeps a byte string as a
//! view into it: a [`PoolView`] field, which only [`Entry::set_view`] writes (copying the
//! value into the table's pool) and [`Entry::view`] reads. Every view in one is the
//! table's own pool's, so a key is compared with no check of its bytes' bounds. A table
//! staged [`with_pool`](StagedTable::with_pool) has them. The pool outlives the table in
//! two ways: [`into_spilled`](ChainedTable::into_spilled) moves it into the [`Spilled`]
//! whose records point into it, and [`into_pool`](ChainedTable::into_pool) hands it to a
//! caller that wrote its output through it ([`StagedTable::pool`]), so an entry's string
//! written out is not copied again.
//!
//! Like a block, the host owns the memory ([`ChainedTable`], one per kernel call) and the
//! kernel reads its [`TableHead`] through typed fields ([`StagedTable`]), built from the
//! same [`EntryLayout`]. The kernel takes the table as a parameter, `&mut ChainedTable`
//! (`SRefMut<Opaque<ChainedTable>>`), so the borrow checker proves it live and the
//! kernel's alone for the call; the kernel checks once, on entry, that the table was built
//! from the layout it was compiled for, and stops (a trap) if not:
//!
//! ```ignore
//! let mut entry = EntryLayout::new();
//! let key = entry.field::<u64>();
//! let count = entry.field::<u64>();
//!
//! // generated code: the table is a parameter, `table: Var<SRefMut<Opaque<ChainedTable>>>`
//! let table = StagedTable::new(ctx, &entry, table, insert);
//! let e = table.find_or_insert(
//!     ctx,
//!     hash_word(ctx, SEED, k),
//!     |ctx, e| ctx.bind(eq(e.get(ctx, key), k)),
//!     |ctx, e| { e.set(ctx, key, k); e.set(ctx, count, ctx.var(0u64)) },
//! );
//! e.set(ctx, count, ctx.bind(add(e.get(ctx, count), 1u64)));
//! table.for_each(ctx, |ctx, e| { /* read e's fields */ });
//!
//! // host, per call
//! let mut table = ChainedTable::new(&entry);
//! compiled.call(&mut table);
//! ```

use std::{
    alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error},
    cell::{RefCell, RefMut},
    marker::PhantomData,
    ops::Deref,
};

use rust_lms::prelude::*;

use crate::{DynamicRecord, FieldId, Record, RecordLayout, RecordRef};

/// Entries per chunk: a power of two, so an entry's chunk and slot are a shift and a mask.
pub const CHUNK_ENTRIES: usize = 256;
const CHUNK_SHIFT: u64 = CHUNK_ENTRIES.trailing_zeros() as u64;
const SLOT_MASK: u64 = CHUNK_ENTRIES as u64 - 1;

/// The directory has at least this many chain heads per entry, so it is ⅛ to ¼ full. Its
/// sizes (`SPARSE · 256 · 2^k`) are all multiples of 256, so it only ever fills at a chunk
/// boundary, where `insert` already calls `make_room`.
const SPARSE: usize = 4;

/// The partitions a spilling table sends its entries to: one per value of the hash's
/// top [`PARTITION_BITS`] bits.
pub const PARTITIONS: usize = 1 << PARTITION_BITS;
const PARTITION_BITS: u32 = 6;

/// The partition of an entry of `hash`: its top bits, independent of the low bits a
/// directory picks a chain by.
fn partition(hash: u64) -> usize {
    (hash >> (u64::BITS - PARTITION_BITS)) as usize
}

/// The layout of a table's entries: the table's `next` and `hash`, then the caller's
/// fields. One layout serves the staged side and every host table of a kernel. Neither
/// `Copy` nor `Clone`, as [`RecordLayout`]: share it by reference.
pub struct EntryLayout {
    record: RecordLayout,
    next: FieldId<SMutPtr<Record>>,
    hash: FieldId<u64>,
}

impl EntryLayout {
    /// A layout with only the table's own fields.
    pub fn new() -> Self {
        let mut record = RecordLayout::new();
        let next = record.field();
        let hash = record.field();
        Self { record, next, hash }
    }

    /// Reserves one of the caller's fields.
    pub fn field<T: StagedType + CopyType + ZeroValid + 'static>(&mut self) -> FieldId<T> {
        self.record.field()
    }

    /// Reserves a byte string of kind `K`, kept in the table's pool: see [`PoolView`].
    pub fn pool_view<K: ByteKind>(&mut self) -> PoolView<K> {
        PoolView {
            view: self.record.field(),
            _k: PhantomData,
        }
    }

    /// An entry in no table, in the kernel's stack frame and zeroed: scratch for the
    /// caller's fields, to be merged into a table's entry (its `next` and `hash` are
    /// unused). See [`RecordLayout::stack_record`].
    pub fn stack_record(&self, ctx: &Ctx) -> DynamicRecord {
        self.record.stack_record(ctx)
    }
}

impl Default for EntryLayout {
    fn default() -> Self {
        Self::new()
    }
}

/// A byte string of kind `K` in an entry: its view into the table's own [`BytesPool`].
/// The field is reached through this token alone, and only [`Entry::set_view`] writes it,
/// with a view the table's pool made; a new entry's is zero, the empty value. So
/// [`Entry::view`] reads it with no check of its bytes' bounds.
pub struct PoolView<K> {
    view: FieldId<u128>,
    _k: PhantomData<fn() -> K>,
}

impl<K> Clone for PoolView<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K> Copy for PoolView<K> {}

/// What the kernel reads of a table: the directory and its mask, the number of entries,
/// the chunks' addresses, and the layout the entries are of. Only [`ChainedTable`] writes
/// it; it is the table's first field, so the table's address is the head's.
#[repr(C)]
#[derive(Clone, Copy, StagedType)]
pub struct TableHead {
    #[staged(SMutPtr<SMutPtr<Record>>)]
    dir: *mut *mut Record,
    #[staged(u64)]
    mask: u64,
    #[staged(u64)]
    len: u64,
    #[staged(SPtr<SMutPtr<Record>>)]
    chunks: *const *mut Record,
    /// The brand of the entries' [`EntryLayout`].
    #[staged(u64)]
    layout: u64,
    /// An entry's size, in bytes.
    #[staged(u64)]
    stride: u64,
}

/// The two facts of a layout the kernel checks on entry: its brand and its stride. With
/// both equal, the kernel's field offsets are the table's, and every field it reads is
/// inside an entry.
fn check_layout(
    ctx: &Ctx,
    layout: &EntryLayout,
    id: Var<u64>,
    stride: Var<u64>,
    what: &'static str,
) {
    ctx.emit(assert(eq(id, Const::<u64>::new(layout.record.id())), what));
    ctx.emit(assert(
        eq(stride, Const::<u64>::new(layout.record.stride() as u64)),
        what,
    ));
}

/// The host owner of a table's memory, and the only writer of its structure: the
/// directory, the chunks of entries, and the entry count. A kernel takes it as a
/// parameter, `&mut ChainedTable`.
#[repr(C)]
pub struct ChainedTable {
    /// First: a kernel reads the head at the table's address.
    head: TableHead,
    /// The bytes of the entries' [`PoolView`]s: appended to by the kernel, never moved.
    pool: BytesPool,
    /// One chunk's allocation: `CHUNK_ENTRIES` entries, aligned for the layout.
    chunk: Layout,
    stride: usize,
    next: FieldId<SMutPtr<Record>>,
    hash: FieldId<u64>,
    /// The most entries the table holds; an insert into a full table spills it first.
    cap: usize,
    /// The entries spilled so far.
    spilled: Spilled,
    dir: Vec<*mut Record>,
    chunks: Vec<*mut Record>,
}

// SAFETY: the table owns its directory and chunks, and every pointer in them points into
// its own chunks; a kernel changes it only through its `&mut ChainedTable` parameter.
unsafe impl Send for ChainedTable {}

// SAFETY: `pool` is a field of the `repr(C)` table, at its offset; a table is aligned for
// every field.
unsafe impl PoolOwner for ChainedTable {
    const POOL_OFFSET: usize = std::mem::offset_of!(ChainedTable, pool);

    fn pool_mut(&mut self) -> &mut BytesPool {
        &mut self.pool
    }
}

impl ChainedTable {
    /// An empty table of `layout`'s entries, which grows without spilling.
    pub fn new(layout: &EntryLayout) -> Self {
        Self::with_cap(layout, usize::MAX)
    }

    /// An empty table of `layout`'s entries that holds at most `cap`: an insert into a
    /// full table first spills every entry, and the table starts again empty. So an
    /// entry the kernel holds stays valid only until its next insert.
    ///
    /// # Panics
    ///
    /// If `cap` is 0.
    pub fn with_cap(layout: &EntryLayout, cap: usize) -> Self {
        assert!(cap > 0, "a table holds at least one entry");
        let stride = layout.record.stride();
        let chunk = Layout::from_size_align(stride * CHUNK_ENTRIES, layout.record.align())
            .expect("a chunk of entries fits in memory");
        let mut table = Self {
            pool: BytesPool::new(),
            chunk,
            stride,
            next: layout.next,
            hash: layout.hash,
            cap,
            spilled: Spilled::new(layout),
            head: TableHead {
                dir: std::ptr::null_mut(),
                mask: 0,
                len: 0,
                chunks: std::ptr::null(),
                layout: layout.record.id(),
                stride: stride as u64,
            },
            dir: Vec::new(),
            chunks: Vec::new(),
        };
        table.relink(SPARSE * CHUNK_ENTRIES);
        table
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.head.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every entry spilled, the table's own included: the table spilled one last time.
    /// The table's pool goes with them, since their [`PoolView`]s point into it.
    pub fn into_spilled(mut self) -> Spilled {
        self.spill();
        let mut spilled = std::mem::replace(&mut self.spilled, Spilled::new(&EntryLayout::new()));
        spilled.keep_pool(std::mem::take(&mut self.pool));
        spilled
    }

    /// The table's pool: its entries' byte strings, and every value a kernel copied in
    /// through [`StagedTable::pool`]. For a caller whose output holds views into the pool
    /// and outlives the table.
    pub fn into_pool(mut self) -> BytesPool {
        std::mem::take(&mut self.pool)
    }

    /// A new entry of `hash`, linked at the head of its chain, after spilling the table
    /// if it is full. Its other fields are zero.
    fn insert(&mut self, hash: u64) -> *mut Record {
        if self.len() == self.cap {
            self.spill();
        }
        let len = self.len();
        // A spilled table reuses its chunks: only a chunk past them is new.
        if len.is_multiple_of(CHUNK_ENTRIES) && len / CHUNK_ENTRIES == self.chunks.len() {
            self.make_room();
        }
        let entry = self.entry(len);
        let slot = &mut self.dir[(hash & self.head.mask) as usize];
        // SAFETY: entry `len` lies in an allocated chunk (made room for above), and
        // `hash` and `next` are fields of it, aligned for their types.
        unsafe {
            self.hash.host_ptr(entry).write(hash);
            self.next.host_ptr(entry).write(*slot);
        }
        *slot = entry;
        self.head.len += 1;
        entry
    }

    /// Room for the entry at `len`, a chunk boundary: a new chunk, and when the directory
    /// is ¼ full, one twice the size.
    fn make_room(&mut self) {
        let len = self.len();
        if SPARSE * len == self.dir.len() {
            self.relink(2 * SPARSE * len);
        }
        // SAFETY: the layout has a non-zero size (every entry holds `next` and `hash`).
        let chunk = unsafe { alloc_zeroed(self.chunk) };
        if chunk.is_null() {
            handle_alloc_error(self.chunk);
        }
        self.chunks.push(chunk.cast());
        self.head.chunks = self.chunks.as_ptr();
    }

    /// Copies every entry to its partition, then empties the table: no entry linked, the
    /// entries' bytes zeroed for the inserts that reuse them, the chunks and the
    /// directory's size kept.
    fn spill(&mut self) {
        for k in 0..self.len() {
            let entry = self.entry(k);
            // SAFETY: entry `k` is below `len`: `stride` initialised bytes, its `hash`
            // written by `insert`. Then nothing reads them until they are zeroed.
            unsafe {
                let hash = self.hash.host_ptr(entry).read();
                let bytes = std::slice::from_raw_parts(entry.cast::<u8>(), self.stride);
                self.spilled.push(partition(hash), bytes);
                entry.cast::<u8>().write_bytes(0, self.stride);
            }
        }
        self.dir.fill(std::ptr::null_mut());
        self.head.len = 0;
    }

    /// A directory of `size` heads with every entry linked into it, by its stored hash.
    fn relink(&mut self, size: usize) {
        let mut dir = vec![std::ptr::null_mut::<Record>(); size];
        let mask = size as u64 - 1;
        for k in 0..self.len() {
            let entry = self.entry(k);
            // SAFETY: entry `k` is below `len`, so its `hash` was written by `insert`.
            unsafe {
                let slot = &mut dir[(self.hash.host_ptr(entry).read() & mask) as usize];
                self.next.host_ptr(entry).write(*slot);
                *slot = entry;
            }
        }
        self.dir = dir;
        self.head.dir = self.dir.as_mut_ptr();
        self.head.mask = mask;
    }

    /// Entry `k`'s address.
    fn entry(&self, k: usize) -> *mut Record {
        // SAFETY: chunk `k / CHUNK_ENTRIES` exists for every `k` a caller passes (at most
        // `len`, made room for), and holds `CHUNK_ENTRIES` entries of `stride` bytes.
        unsafe {
            self.chunks[k / CHUNK_ENTRIES]
                .cast::<u8>()
                .add(k % CHUNK_ENTRIES * self.stride)
                .cast()
        }
    }
}

impl Drop for ChainedTable {
    fn drop(&mut self) {
        for &chunk in &self.chunks {
            // SAFETY: allocated in `make_room` with this layout, freed once.
            unsafe { dealloc(chunk.cast(), self.chunk) };
        }
    }
}

/// The entries spilled from a table, in [`PARTITIONS`] partitions by the top bits of
/// their hash: each partition the records of its entries, in the table's layout, in the
/// order they were spilled. The same key may be in a partition more than once.
pub struct Spilled {
    stride: usize,
    partitions: Vec<SpilledRun>,
    /// The table's pool, which the records' [`PoolView`]s point into: appended to no more.
    pool: BytesPool,
}

/// What the kernel reads of a [`SpilledRun`]: its records, how many, and their layout,
/// and the table of the pool its records' [`PoolView`]s point into. The run's first
/// field, so the run's address is the head's.
#[repr(C)]
#[derive(Clone, Copy, StagedType)]
struct RunHead {
    #[staged(SPtr<Record>)]
    records: *const Record,
    #[staged(u64)]
    len: u64,
    #[staged(u64)]
    layout: u64,
    #[staged(u64)]
    stride: u64,
    /// The [`Spilled`]'s pool's table, set once the pool is final
    /// ([`ChainedTable::into_spilled`]); empty before.
    #[staged(SPtr<ByteBuffer>)]
    buffers: *const ByteBuffer,
    #[staged(u64)]
    nbuf: u64,
}

/// One partition of a [`Spilled`]: records of one stride, packed, 16-byte aligned (the
/// most a field asks). A kernel reads it through [`StagedRun`], taking it as a parameter,
/// `&SpilledRun` (`SRef<Opaque<SpilledRun>>`).
#[repr(C)]
pub struct SpilledRun {
    /// First: a kernel reads the head at the run's address.
    head: RunHead,
    words: Vec<u128>,
}

// SAFETY: `head.records` points into `words`, which the run owns, and `head.buffers`
// into the pool of the `Spilled` that owns the run, which nothing appends to.
unsafe impl Send for SpilledRun {}
// SAFETY: as above.
unsafe impl Sync for SpilledRun {}

impl SpilledRun {
    fn new(layout: u64, stride: usize) -> Self {
        let words = Vec::new();
        Self {
            head: RunHead {
                records: words.as_ptr() as *const Record,
                len: 0,
                layout,
                stride: stride as u64,
                buffers: std::ptr::null(),
                nbuf: 0,
            },
            words,
        }
    }

    /// The number of records.
    pub fn len(&self) -> usize {
        self.head.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.head.len == 0
    }
}

impl Spilled {
    fn new(layout: &EntryLayout) -> Self {
        assert!(
            layout.record.align() <= align_of::<u128>(),
            "a record is aligned to at most 16 bytes"
        );
        let (id, stride) = (layout.record.id(), layout.record.stride());
        Self {
            stride,
            partitions: (0..PARTITIONS)
                .map(|_| SpilledRun::new(id, stride))
                .collect(),
            pool: BytesPool::new(),
        }
    }

    /// Keeps `pool`, the one the records' views point into, and points every run at its
    /// table. Called once no more is appended to it, so the table no longer moves.
    fn keep_pool(&mut self, pool: BytesPool) {
        self.pool = pool;
        let table = self.pool.buffers();
        for run in &mut self.partitions {
            run.head.buffers = table.as_ptr();
            run.head.nbuf = table.len() as u64;
        }
    }

    /// The partitions, by partition; a kernel reads each through [`StagedRun`].
    pub fn runs(&self) -> &[SpilledRun] {
        &self.partitions
    }

    /// Appends `record`, `stride` bytes, to partition `p`.
    fn push(&mut self, p: usize, record: &[u8]) {
        let run = &mut self.partitions[p];
        let at = run.len() * self.stride;
        let words = (at + self.stride).div_ceil(size_of::<u128>());
        if run.words.len() < words {
            // Doubling, so pushes take amortised constant time.
            let grown = words.max(2 * run.words.len());
            run.words.resize(grown, 0);
        }
        // SAFETY: `words` covers bytes `at..at + stride`, and `record` is `stride` bytes
        // of another allocation.
        unsafe {
            let dst = run.words.as_mut_ptr().cast::<u8>().add(at);
            std::ptr::copy_nonoverlapping(record.as_ptr(), dst, self.stride);
        }
        run.head.records = run.words.as_ptr() as *const Record;
        run.head.len += 1;
    }
}

/// A kernel's handle on a [`SpilledRun`] parameter of `layout`'s entries.
pub struct StagedRun<'l> {
    layout: &'l EntryLayout,
    records: Var<SPtr<Record>>,
    len: Var<u64>,
    buffers: Var<SPtr<ByteBuffer>>,
    nbuf: Var<u64>,
}

impl<'l> StagedRun<'l> {
    /// The run `run`, a parameter of the kernel. Checks on entry that its records are of
    /// `layout` (else the program stops).
    pub fn new(ctx: &Ctx, layout: &'l EntryLayout, run: Var<SRef<Opaque<SpilledRun>>>) -> Self {
        // The run's first field is its head, and a run is aligned for it.
        let head = ctx.bind(ptr_cast::<RunHead, Opaque<SpilledRun>, _>(ref_as_ptr(run)));
        // SAFETY: fields of the run's head, live for the call (the parameter).
        let (id, stride, records, len, buffers, nbuf) = unsafe {
            (
                ctx.bind(load_field_unchecked(head, RunHeadType::layout())),
                ctx.bind(load_field_unchecked(head, RunHeadType::stride())),
                ctx.bind(load_field_unchecked(head, RunHeadType::records())),
                ctx.bind(load_field_unchecked(head, RunHeadType::len())),
                ctx.bind(load_field_unchecked(head, RunHeadType::buffers())),
                ctx.bind(load_field_unchecked(head, RunHeadType::nbuf())),
            )
        };
        check_layout(ctx, layout, id, stride, "a spilled run of another layout");
        Self {
            layout,
            records,
            len,
            buffers,
            nbuf,
        }
    }

    /// Calls `f` with each record, in the order spilled. The record's `next` means
    /// nothing here.
    pub fn for_each(&self, ctx: &Ctx, f: impl FnOnce(&Ctx, SpilledEntry<'_, 'l>)) {
        let layout = self.layout;
        let records = self.records;
        range(0u64, self.len).for_each(ctx, move |ctx, k| {
            let at = layout.record.record_ref_ptr(ctx, records, k);
            // SAFETY: `k < len`, so record `k` is one of the run's, of `layout` (checked
            // on entry), and the run is shared and unchanged for the call.
            let record = unsafe { layout.record.wrap_ref(at) };
            let hash = record.get(ctx, layout.hash);
            f(
                ctx,
                SpilledEntry {
                    record,
                    hash,
                    run: self,
                },
            )
        });
    }
}

/// A record of a [`StagedRun`]: its fields ([`RecordRef`], by `Deref`), its hash, and its
/// byte strings, which are in the pool of the [`Spilled`] the run belongs to.
pub struct SpilledEntry<'r, 'l> {
    record: RecordRef,
    hash: Var<u64>,
    run: &'r StagedRun<'l>,
}

impl Deref for SpilledEntry<'_, '_> {
    type Target = RecordRef;

    fn deref(&self) -> &RecordRef {
        &self.record
    }
}

impl SpilledEntry<'_, '_> {
    /// The hash the entry was inserted with.
    pub fn hash(&self) -> Var<u64> {
        self.hash
    }
}

/// A new entry of `hash` in `table`, linked into its chain: the insert of
/// [`StagedTable::find_or_insert`], taken once per new key.
#[extern_fn]
pub fn chained_table_insert(table: &mut ChainedTable, hash: u64) -> *mut Record {
    table.insert(hash)
}

/// A kernel's handle on a [`ChainedTable`] parameter of `layout`'s entries.
pub struct StagedTable<'l> {
    layout: &'l EntryLayout,
    /// The parameter, lent to each insert call: by itself, or held by the table's staged
    /// pool ([`with_pool`](Self::with_pool)), whose cold extern it is lent to as well.
    table: Handle,
    /// The same address, as the head the kernel reads.
    head: Var<SMutPtr<TableHead>>,
    insert: ExternRef<ChainedTableInsertExtern>,
}

impl<'l> StagedTable<'l> {
    /// The table `table`, a parameter of the kernel. Checks on entry that it was built
    /// from `layout` (else the program stops).
    pub fn new(
        ctx: &Ctx,
        layout: &'l EntryLayout,
        mut table: Var<SRefMut<Opaque<ChainedTable>>>,
        insert: ExternRef<ChainedTableInsertExtern>,
    ) -> Self {
        // The table's first field is its head, and a table is aligned for it.
        let head = ctx.bind(ptr_cast_mut::<TableHead, Opaque<ChainedTable>, _>(
            ref_mut_as_ptr(table.reborrow()),
        ));
        // SAFETY: fields of the table's head, live for the call (the parameter).
        let (id, stride) = unsafe {
            (
                ctx.bind(load_field_unchecked(head, TableHeadType::layout())),
                ctx.bind(load_field_unchecked(head, TableHeadType::stride())),
            )
        };
        check_layout(ctx, layout, id, stride, "a table of another layout");
        Self {
            layout,
            table: Handle::Table(RefCell::new(table)),
            head,
            insert,
        }
    }

    /// The table with its pool staged too, so its entries' [`PoolView`]s can be read and
    /// set ([`Entry::view`], [`Entry::set_view`]). `new_block` starts a block of the pool.
    pub fn with_pool(
        self,
        ctx: &Ctx,
        new_block: ExternRef<BytesPoolNewBlockExtern<ChainedTable>>,
    ) -> Self {
        let table = match self.table {
            Handle::Table(table) => table.into_inner(),
            Handle::Pool(_) => panic!("the table's pool is staged already"),
        };
        Self {
            table: Handle::Pool(StagedPool::of(ctx, table, new_block)),
            ..self
        }
    }

    /// The table's pool: where its entries' byte strings are, and where a kernel may copy
    /// other values, such as an output's, so that an entry's string written there is
    /// already in it and [`copy_in`](StagedPool::copy_in) copies nothing. The host takes
    /// the pool with [`ChainedTable::into_pool`].
    pub fn pool(&self) -> &StagedPool<ChainedTable> {
        match &self.table {
            Handle::Pool(pool) => pool,
            Handle::Table(_) => {
                panic!("a table's PoolView is read or set through StagedTable::with_pool")
            }
        }
    }

    /// The number of entries.
    pub fn len(&self, ctx: &Ctx) -> Var<u64> {
        // SAFETY: a field of the live head (the parameter).
        ctx.bind(unsafe { load_field_unchecked(self.head, TableHeadType::len()) })
    }

    /// The entry whose key `same_key` accepts among those of `hash`, or a new one of
    /// `hash` whose fields `init` sets.
    ///
    /// `same_key` reads an entry of the same hash. `init` must set every field the caller
    /// reads later (a new entry's fields are zero) and must not use this table: the new
    /// entry is already linked into its chain when `init` runs.
    ///
    /// In a table with a cap ([`ChainedTable::with_cap`]), the insert may spill and empty
    /// the table first, so an entry returned earlier is valid only until this call.
    pub fn find_or_insert(
        &self,
        ctx: &Ctx,
        hash: Var<u64>,
        same_key: impl FnOnce(&Ctx, &Entry<'_, 'l>) -> Var<bool>,
        init: impl FnOnce(&Ctx, &Entry<'_, 'l>),
    ) -> Entry<'_, 'l> {
        let entry = ctx.join(|ctx, found| {
            // SAFETY: a head of the live directory.
            let at = ctx.var(unsafe { load_mut(self.slot(ctx, hash)) });
            ctx.while_loop(not(ptr_is_null(at)), |ctx| {
                let e = self.entry_at(at);
                ctx.if_then(eq(e.get(ctx, self.layout.hash), hash), |ctx| {
                    ctx.if_then(same_key(ctx, &e), |ctx| ctx.goto(found, at));
                });
                ctx.store(at, e.get(ctx, self.layout.next));
            });
            // The insert may rewrite the head; `slot` and `chunks` read it again each time.
            let at = ctx.bind(call_extern2(
                self.insert,
                &mut *self.table.borrow_mut(),
                hash,
            ));
            init(ctx, &self.entry_at(at));
            at
        });
        self.entry_at(entry)
    }

    /// Calls `f` with every entry that was in the table when the loop began, in the order
    /// they were inserted.
    ///
    /// The chunk directory is read again for every entry: `f` may insert into this
    /// table, and an insert that adds a chunk can move the directory. The chunks
    /// themselves never move or shrink, so every entry below the starting length stays
    /// readable (zeroed, if a spill emptied the table meanwhile).
    pub fn for_each(&self, ctx: &Ctx, f: impl FnOnce(&Ctx, Entry<'_, 'l>)) {
        let len = self.len(ctx);
        range(0u64, len).for_each(ctx, move |ctx, k| {
            let chunks = self.chunks(ctx);
            f(ctx, self.entry_at(self.entry(ctx, chunks, k)))
        });
    }

    /// The directory head `hash` belongs to.
    fn slot(&self, ctx: &Ctx, hash: Var<u64>) -> Var<SMutPtr<SMutPtr<Record>>> {
        // SAFETY: fields of the live head; `hash & mask` is below the directory's size.
        unsafe {
            let dir = ctx.bind(load_field_unchecked(self.head, TableHeadType::dir()));
            let mask = ctx.bind(load_field_unchecked(self.head, TableHeadType::mask()));
            let at = int_cast::<i64, u64, _>(bitand(hash, mask));
            ctx.bind(ptr_offset_mut(dir, at))
        }
    }

    /// The chunks' addresses, read from the head.
    fn chunks(&self, ctx: &Ctx) -> Var<SPtr<SMutPtr<Record>>> {
        // SAFETY: a field of the live head.
        ctx.bind(unsafe { load_field_unchecked(self.head, TableHeadType::chunks()) })
    }

    /// Entry `k`'s address: slot `k % 256` of chunk `k / 256`.
    fn entry(
        &self,
        ctx: &Ctx,
        chunks: Var<SPtr<SMutPtr<Record>>>,
        k: Var<u64>,
    ) -> Var<SMutPtr<Record>> {
        let at = ptr_offset(chunks, int_cast::<i64, u64, _>(shr(k, CHUNK_SHIFT)));
        // SAFETY: `k < len`, so chunk `k / 256` exists.
        let chunk = ctx.bind(unsafe { load(at) });
        // Slot `k % 256` of a chunk is an entry inside it.
        let slot = ctx.bind(bitand(k, SLOT_MASK));
        self.layout.record.record_ptr(ctx, chunk, slot)
    }

    fn entry_at(&self, at: Var<SMutPtr<Record>>) -> Entry<'_, 'l> {
        Entry {
            // SAFETY: `at` is an entry of this table, alive for the call (the parameter),
            // of this layout (checked on entry).
            record: unsafe { self.layout.record.wrap(at) },
            table: self,
        }
    }
}

/// The table parameter, alone or held by the table's staged pool.
enum Handle {
    Table(RefCell<Var<SRefMut<Opaque<ChainedTable>>>>),
    Pool(StagedPool<ChainedTable>),
}

impl Handle {
    /// The parameter, for a call that is being staged.
    fn borrow_mut(&self) -> RefMut<'_, Var<SRefMut<Opaque<ChainedTable>>>> {
        match self {
            Handle::Table(table) => table.borrow_mut(),
            Handle::Pool(pool) => pool.owner(),
        }
    }
}

/// An entry of a [`StagedTable`]: its fields ([`DynamicRecord`], by `Deref`), and its byte
/// strings, which are in that table's pool ([`PoolView`]).
pub struct Entry<'t, 'l> {
    record: DynamicRecord,
    table: &'t StagedTable<'l>,
}

impl Deref for Entry<'_, '_> {
    type Target = DynamicRecord;

    fn deref(&self) -> &DynamicRecord {
        &self.record
    }
}

/// Reading an entry, in its table ([`Entry`]) or spilled from one ([`SpilledEntry`]): its
/// fields, and its byte strings from the pool they are in.
pub trait ReadEntry {
    /// Field `field`.
    fn get<T: StagedType + CopyType + 'static>(&self, ctx: &Ctx, field: FieldId<T>) -> Var<T>;

    /// The byte string in field `field`, read with no check of its bounds.
    fn view<K: ByteKind>(&self, ctx: &Ctx, field: PoolView<K>) -> Var<ByteView<K>>;
}

impl ReadEntry for Entry<'_, '_> {
    fn get<T: StagedType + CopyType + 'static>(&self, ctx: &Ctx, field: FieldId<T>) -> Var<T> {
        self.record.get(ctx, field)
    }

    fn view<K: ByteKind>(&self, ctx: &Ctx, field: PoolView<K>) -> Var<ByteView<K>> {
        Entry::view(self, ctx, field)
    }
}

impl ReadEntry for SpilledEntry<'_, '_> {
    fn get<T: StagedType + CopyType + 'static>(&self, ctx: &Ctx, field: FieldId<T>) -> Var<T> {
        self.record.get(ctx, field)
    }

    fn view<K: ByteKind>(&self, ctx: &Ctx, field: PoolView<K>) -> Var<ByteView<K>> {
        SpilledEntry::view(self, ctx, field)
    }
}

impl SpilledEntry<'_, '_> {
    /// The byte string in field `field`, read with no check of its bounds.
    pub fn view<K: ByteKind>(&self, ctx: &Ctx, field: PoolView<K>) -> Var<ByteView<K>> {
        let view = self.record.get(ctx, field.view);
        // SAFETY: only `Entry::set_view` wrote the field, with a view its table's pool made
        // of a value of kind `K` (or zero, the empty value), and a spill copies it as it
        // is. `into_spilled` moved that pool, whole and final, into the `Spilled` this
        // run belongs to, and set the run's table to the pool's, alive while the run is
        // (the parameter).
        ctx.bind(unsafe { ByteView::from_raw_parts(view, self.run.buffers, self.run.nbuf) })
    }
}

impl Entry<'_, '_> {
    /// The byte string in field `field`, read with no check of its bounds.
    pub fn view<K: ByteKind>(&self, ctx: &Ctx, field: PoolView<K>) -> Var<ByteView<K>> {
        let view = self.record.get(ctx, field.view);
        // SAFETY: only `set_view` writes the field (the token is its only way in), with a
        // view this table's pool made of a value of kind `K`; a new or spilled entry's is
        // zero. The entry is this table's, and the pool is the table's own.
        unsafe { self.table.pool().own_value(ctx, view) }
    }

    /// Copies `value` into the table's pool and keeps its view in field `field`.
    pub fn set_view<K: ByteKind>(&self, ctx: &Ctx, field: PoolView<K>, value: Var<ByteView<K>>) {
        let view = self.table.pool().copy_in(ctx, value);
        self.record.set(ctx, field.view, view);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table of `u64` keys, filled on the host the way the extern fills it.
    fn filled(hashes: impl IntoIterator<Item = u64>) -> ChainedTable {
        let mut table = ChainedTable::new(&EntryLayout::new());
        for h in hashes {
            table.insert(h);
        }
        table
    }

    /// The hashes along the chain of `hash`'s slot.
    fn chain(table: &ChainedTable, hash: u64) -> Vec<u64> {
        let mut at = table.dir[(hash & table.head.mask) as usize];
        let mut hashes = vec![];
        while !at.is_null() {
            // SAFETY: `at` is one of the table's entries.
            unsafe {
                hashes.push(table.hash.host_ptr(at).read());
                at = table.next.host_ptr(at).read();
            }
        }
        hashes
    }

    /// Every entry is in exactly its slot's chain, newest first, after the directory has
    /// doubled twice (1024 → 2048 → 4096 heads), and the head stays ⅛ to ¼ full.
    #[test]
    fn insert_links_every_entry_into_its_chain_across_doublings() {
        let hashes: Vec<u64> = (0..600u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let table = filled(hashes.iter().copied());
        assert_eq!(table.len(), 600);
        assert_eq!(table.dir.len(), 4096);
        assert_eq!(table.head.mask, 4095);
        for &h in &hashes {
            let expected: Vec<u64> = hashes
                .iter()
                .rev()
                .copied()
                .filter(|&o| o & 4095 == h & 4095)
                .collect();
            assert_eq!(chain(&table, h), expected, "chain of {h:#x}");
        }
    }

    /// Each partition's hashes, as the records spilled there hold them.
    fn partition_hashes(spilled: &Spilled) -> Vec<Vec<u64>> {
        let (stride, hash) = (spilled.stride, EntryLayout::new().hash);
        spilled
            .runs()
            .iter()
            .map(|run| {
                (0..run.len())
                    .map(|k| {
                        // SAFETY: record `k` of the run, an entry whose hash sits where
                        // every entry layout's does.
                        unsafe {
                            hash.host_ptr(run.head.records.byte_add(k * stride).cast_mut())
                                .read()
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// 1000 inserts into a table of at most 300 spill three times, each time every entry
    /// to the partition of its hash's top six bits, in insertion order; the last 100
    /// are spilled by `into_spilled`.
    #[test]
    fn a_full_table_spills_every_entry_to_its_partition() {
        let hashes: Vec<u64> = (0..1000u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let mut table = ChainedTable::with_cap(&EntryLayout::new(), 300);
        for &h in &hashes {
            table.insert(h);
        }
        assert_eq!(table.len(), 100);
        let spilled = table.into_spilled();
        let got = partition_hashes(&spilled);
        for (p, got) in got.iter().enumerate() {
            let want: Vec<u64> = hashes
                .iter()
                .copied()
                .filter(|&h| h >> 58 == p as u64)
                .collect();
            assert_eq!(got, &want, "partition {p}");
        }
    }

    /// After a spill the table is as new: no entry in any chain, its chunks reused, and
    /// a new entry's fields zero, though the entry it reuses had them set.
    #[test]
    fn a_spilled_table_starts_again_empty() {
        let mut layout = EntryLayout::new();
        let payload = layout.field::<u64>();
        let mut table = ChainedTable::with_cap(&layout, 300);
        for h in 0..300u64 {
            let entry = table.insert(h);
            // SAFETY: `payload` is a `u64` field of the entry.
            unsafe { payload.host_ptr(entry).write(!h) };
        }
        let (chunks, dir) = (table.chunks.len(), table.dir.len());
        let first = table.entry(0);
        assert_eq!(table.insert(7), first, "the first entry is reused");
        assert_eq!(table.len(), 1);
        assert_eq!((table.chunks.len(), table.dir.len()), (chunks, dir));
        assert_eq!(chain(&table, 7), vec![7]);
        for h in (0..300u64).filter(|&h| h & table.head.mask != 7 & table.head.mask) {
            assert_eq!(chain(&table, h), vec![], "nothing left in {h}'s chain");
        }
        // SAFETY: as above.
        assert_eq!(unsafe { payload.host_ptr(first).read() }, 0);
        assert_eq!(
            table
                .into_spilled()
                .partitions
                .iter()
                .map(SpilledRun::len)
                .sum::<usize>(),
            301
        );
    }

    /// A table without a cap never spills on its own; `into_spilled` spills it whole.
    #[test]
    fn a_table_without_a_cap_spills_only_at_the_end() {
        let table = filled(0..5000u64);
        assert_eq!(table.len(), 5000);
        let spilled = table.into_spilled();
        let got: usize = partition_hashes(&spilled).iter().map(Vec::len).sum();
        assert_eq!(got, 5000);
    }

    /// An entry's address is the same before and after the table grows around it.
    #[test]
    fn an_entry_does_not_move_when_the_table_grows() {
        let mut table = ChainedTable::new(&EntryLayout::new());
        let first = table.insert(7);
        for h in 0..5000 {
            table.insert(h);
        }
        assert_eq!(table.entry(0), first);
        assert_eq!(chain(&table, 7).last(), Some(&7));
    }
}
