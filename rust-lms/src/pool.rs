//! An append-only pool of byte strings, addressed as Arrow **byte views**, that the
//! host and kernels both append to.
//!
//! [`BytesPool`] stores values the way Arrow's `GenericByteViewBuilder` does: a value of
//! at most [`MAX_INLINE_LEN`] bytes is its view and is not stored at all; a longer one is
//! copied into a **block** and its view is `(len, prefix, buf_idx, offset)` into the
//! pool's blocks. [`BytesPool::buffers`] is the table those views index, so a kernel
//! reads a pool's value as it reads a row of an Arrow array: a [`ByteView`] of the view
//! and the table.
//!
//! **Appending.** The host appends with [`BytesPool::append`]; a kernel with
//! [`StagedPool::copy_in`], through the pool's head (the current block's address, bytes
//! used, capacity and index, and the table), which it reads and advances itself. Only a
//! full block leaves the kernel, through the cold [`bytes_pool_new_block`] extern.
//!
//! **Stable addresses.** A block is allocated zeroed at its full size and never
//! reallocated, and its table entry covers all of it, so a view's bytes are readable as
//! soon as they are written, with nothing to settle afterwards. A value never spans two
//! blocks (one that does not fit starts a new block; one larger than the block size gets
//! a block of its own), so the bytes a view names stay where they are for the pool's
//! lifetime. The *table* grows by one entry per block, and moves when it outgrows its
//! allocation; the table it moves from is kept, so a value read through any table the
//! pool has had stays readable for the pool's lifetime.
//!
//! **Borrows.** A kernel that appends takes the pool as `&mut BytesPool`; one that only
//! reads takes its table, `&[ByteBuffer]`; the host reads a value with
//! [`BytesPool::value`]. Each borrows the pool, so nothing appends while a value is read.
//!
//! **Its own views.** A view the pool made names bytes in its table by construction, so
//! [`StagedPool::own_value`] reads it with no check; a view of unknown origin is checked
//! once, where it becomes a value ([`StagedPool::value`]). A pool may live inside another
//! host struct ([`PoolOwner`]), such as a hash table whose entries keep the pool's views:
//! the struct then pairs every view with the pool that made it.

use std::cell::RefCell;

use rust_lms_derive::{StagedType, extern_fn};

use crate::{
    byte_view::{
        Bin, ByteBuffer, ByteKind, ByteView, MAX_INLINE_LEN, RawByteView, checked_view, make_view,
        relocate_view,
    },
    control::not,
    ctx::Ctx,
    ffi::{ExternRef, call_extern2},
    num::{add, gt, int_cast},
    opaque::Opaque,
    refer::{
        SMutPtr, SPtr, SRefMut, copy_bytes, ptr_cast_aligned_mut, ptr_cast_mut, ptr_eq,
        ptr_offset_mut, ref_mut_as_ptr, store,
    },
    staged::{Const, Var},
    r#struct::{field_addr, load_field_unchecked},
};

/// Default block size (64 KiB): large enough that most values share a block, small
/// enough not to over-allocate for a few literals.
const DEFAULT_BLOCK: usize = 64 * 1024;

/// An append-only pool of byte strings with stable addresses, its values Arrow views.
/// See the [module docs](self).
#[repr(C)]
pub struct BytesPool {
    /// Where the next value goes. The first field, so a kernel reads it at the pool's
    /// address.
    head: PoolHead,
    /// Each block is allocated zeroed at its capacity and never reallocated; it is
    /// written only through the head's `cur`, past the bytes used.
    blocks: Vec<Vec<u8>>,
    /// One entry per block, covering all of it: the table the views index.
    buffers: Vec<ByteBuffer>,
    /// The tables `buffers` moved out of, each a prefix of it: views read through them
    /// stay readable.
    retired: Vec<Vec<ByteBuffer>>,
    /// The capacity of a new block (a larger value gets a block of its own size).
    block_size: usize,
}

// SAFETY: the pool owns everything its pointers point into: the head's `cur` and the
// tables' entries are its own blocks, which never move. Appending needs `&mut self` on
// the host, and a kernel appends only when it is given `&mut BytesPool`; through
// `&BytesPool` the blocks are only read.
unsafe impl Send for BytesPool {}
// SAFETY: as above.
unsafe impl Sync for BytesPool {}

/// The block values are appended to: its address, the bytes used of it, its capacity
/// and its index in the table; and the table, which moves when a block is added. The
/// host and kernels append through it alike; only [`BytesPool`] starts a block.
#[repr(C)]
#[derive(Clone, Copy, StagedType)]
pub(crate) struct PoolHead {
    #[staged(SMutPtr<u8>)]
    cur: *mut u8,
    #[staged(u64)]
    used: u64,
    #[staged(u64)]
    cap: u64,
    #[staged(u64)]
    buf_idx: u64,
    #[staged(SPtr<ByteBuffer>)]
    buffers: *const ByteBuffer,
    #[staged(u64)]
    nbuf: u64,
}

impl BytesPool {
    /// A pool with the default block size.
    pub fn new() -> Self {
        Self::with_block_size(DEFAULT_BLOCK)
    }

    /// A pool whose blocks are (at least) `block_size` bytes each.
    ///
    /// # Panics
    ///
    /// If `block_size` is over `u32::MAX`: a view's offset is a `u32`.
    pub fn with_block_size(block_size: usize) -> Self {
        assert!(
            block_size <= u32::MAX as usize,
            "a pool block holds at most u32::MAX bytes"
        );
        BytesPool {
            // No block yet: the first long value starts one.
            head: PoolHead {
                cur: std::ptr::null_mut(),
                used: 0,
                cap: 0,
                buf_idx: 0,
                buffers: std::ptr::null(),
                nbuf: 0,
            },
            blocks: Vec::new(),
            buffers: Vec::new(),
            retired: Vec::new(),
            block_size: block_size.max(1),
        }
    }

    /// The view of `bytes`: inline when short (nothing stored), else a copy in one block,
    /// addressed by `(buf_idx, offset)` into [`buffers`](Self::buffers). The same steps a
    /// kernel's [`StagedPool::copy_in`] takes.
    pub fn append(&mut self, bytes: &[u8]) -> u128 {
        if bytes.len() <= MAX_INLINE_LEN {
            return make_view(bytes, 0, 0);
        }
        let n = bytes.len();
        if self.head.used as usize + n > self.head.cap as usize {
            self.new_block(n);
        }
        let PoolHead {
            cur, used, buf_idx, ..
        } = self.head;
        // SAFETY: `used + n <= cap` (a new block if not), so the bytes land in the
        // current block, apart from `bytes`; nothing borrows the pool (`&mut self`).
        unsafe {
            cur.add(used as usize)
                .copy_from_nonoverlapping(bytes.as_ptr(), n)
        };
        self.head.used = used + n as u64;
        make_view(bytes, buf_idx as u32, used as u32)
    }

    /// Starts a block with room for `len` bytes at least.
    fn new_block(&mut self, len: usize) {
        let size = len.max(self.block_size);
        assert!(
            size <= u32::MAX as usize,
            "a value in a pool is shorter than 4 GiB: a view's offset is a u32"
        );
        let buf_idx = u32::try_from(self.blocks.len()).expect("fewer than 2^32 blocks");
        let mut block = vec![0u8; size];
        let cur = block.as_mut_ptr();
        if self.buffers.len() == self.buffers.capacity() {
            // Move to a larger table, keeping the old one: views may index it.
            let mut grown = Vec::with_capacity((2 * self.buffers.len()).max(4));
            grown.extend(self.buffers.iter().map(ByteBuffer::duplicate));
            self.retired
                .push(std::mem::replace(&mut self.buffers, grown));
        }
        // SAFETY: the block is kept, never reallocated, until the pool is dropped, and is
        // written only through `cur` while the pool is borrowed mutably.
        self.buffers
            .push(unsafe { ByteBuffer::from_raw_parts(cur, size) });
        self.head = PoolHead {
            cur,
            used: 0,
            cap: size as u64,
            buf_idx: u64::from(buf_idx),
            buffers: self.buffers.as_ptr(),
            nbuf: self.buffers.len() as u64,
        };
        self.blocks.push(block);
    }

    /// The table the pool's views index: one entry per block. A kernel that only reads
    /// the pool takes it as `&[ByteBuffer]`.
    pub fn buffers(&self) -> &[ByteBuffer] {
        &self.buffers
    }

    /// `view` read against the pool's table as a value of kind `K`; `None` when it names
    /// bytes outside the table or they are not of kind `K`. The value borrows the pool, so nothing is appended while it is read, and it does not
    /// outlive the pool:
    ///
    /// ```compile_fail,E0597
    /// use rust_lms::prelude::*;
    /// let value = {
    ///     let mut pool = BytesPool::new();
    ///     let view = pool.append(b"a value longer than a view");
    ///     pool.value::<Binary>(view).unwrap()
    /// };
    /// assert_eq!(value.bytes().len(), 26);
    /// ```
    pub fn value<K: ByteKind>(&self, view: u128) -> Option<RawByteView<'_, K>> {
        RawByteView::in_table(view, &self.buffers)
    }
}

/// A host struct that holds a [`BytesPool`], which a kernel given `&mut Self` appends to
/// through [`StagedPool::of`]. [`BytesPool`] is one, the pool itself.
///
/// # Safety
///
/// `Self` holds a `BytesPool` at byte [`POOL_OFFSET`](Self::POOL_OFFSET) (a `repr(C)`
/// field), the one [`pool_mut`](Self::pool_mut) returns, and is aligned for it.
pub unsafe trait PoolOwner: 'static {
    /// Where the pool is in `Self`.
    const POOL_OFFSET: usize;

    /// The pool.
    fn pool_mut(&mut self) -> &mut BytesPool;
}

// SAFETY: the pool is itself, at byte 0.
unsafe impl PoolOwner for BytesPool {
    const POOL_OFFSET: usize = 0;

    fn pool_mut(&mut self) -> &mut BytesPool {
        self
    }
}

/// Starts a block of `owner`'s pool with room for `len` bytes: the cold path of
/// [`StagedPool::copy_in`], taken when the current block is full.
#[extern_fn]
pub fn bytes_pool_new_block<O: PoolOwner>(owner: &mut O, len: u64) {
    owner.pool_mut().new_block(len as usize);
}

/// A kernel's handle on a [`BytesPool`] it is given as `&mut BytesPool`, or inside an
/// `&mut O` ([`PoolOwner`]): copies long values into its current block, and calls
/// [`bytes_pool_new_block`] when one does not fit.
pub struct StagedPool<O: PoolOwner = BytesPool> {
    /// The parameter, lent to the cold extern while a call to it is staged.
    owner: RefCell<Var<SRefMut<Opaque<O>>>>,
    head: Var<SMutPtr<PoolHead>>,
    new_block: ExternRef<BytesPoolNewBlockExtern<O>>,
}

impl StagedPool {
    /// The pool `pool`, a parameter of the kernel.
    pub fn new(
        ctx: &Ctx,
        pool: Var<SRefMut<Opaque<BytesPool>>>,
        new_block: ExternRef<BytesPoolNewBlockExtern<BytesPool>>,
    ) -> Self {
        Self::of(ctx, pool, new_block)
    }
}

impl<O: PoolOwner> StagedPool<O> {
    /// The pool inside `owner`, a parameter of the kernel (or borrowed from one).
    pub fn of(
        ctx: &Ctx,
        mut owner: Var<SRefMut<Opaque<O>>>,
        new_block: ExternRef<BytesPoolNewBlockExtern<O>>,
    ) -> Self {
        let at = ptr_offset_mut(
            ptr_cast_mut::<u8, Opaque<O>, _>(ref_mut_as_ptr(owner.reborrow())),
            Const::<i64>::new(O::POOL_OFFSET as i64),
        );
        // SAFETY: the pool is at `POOL_OFFSET` in an `O`, aligned for it (`PoolOwner`); its
        // first field is its head (`repr(C)`), so the address is the head's, aligned.
        let head = ctx.bind(unsafe { ptr_cast_aligned_mut::<PoolHead, u8, _>(at) });
        Self {
            owner: RefCell::new(owner),
            head,
            new_block,
        }
    }

    /// The owner, for a call to an extern that is being staged.
    pub fn owner(&self) -> std::cell::RefMut<'_, Var<SRefMut<Opaque<O>>>> {
        self.owner.borrow_mut()
    }

    /// The pool's table as it is now: a value appended earlier in the same call is in it,
    /// and so is every one the pool made before.
    fn table(&self, ctx: &Ctx) -> (Var<SPtr<ByteBuffer>>, Var<u64>) {
        // SAFETY: fields of the live head (the parameter).
        unsafe {
            (
                ctx.bind(load_field_unchecked(self.head, PoolHeadType::buffers())),
                ctx.bind(load_field_unchecked(self.head, PoolHeadType::nbuf())),
            )
        }
    }

    /// `view`, of unknown origin, read through the pool's table: checked once, here (a
    /// view naming bytes outside the table stops the program). A pool holds any bytes:
    /// [`assume_utf8`](Var::assume_utf8) for a string.
    pub fn value(&self, ctx: &Ctx, view: Var<u128>) -> Var<Bin> {
        let (buffers, nbuf) = self.table(ctx);
        // SAFETY: the pool's table, alive for the call: a table the pool outgrows is kept.
        unsafe { checked_view(ctx, view, buffers, nbuf) }
    }

    /// A view this pool made, read through its table with no check: the pool's views name
    /// bytes in its table, which only grows.
    ///
    /// # Safety
    ///
    /// At execution, `view` is one this pool returned ([`copy_in`](Self::copy_in),
    /// [`BytesPool::append`]) for a value of kind `K`, or zero (the empty value).
    pub unsafe fn own_value<K: ByteKind>(&self, ctx: &Ctx, view: Var<u128>) -> Var<ByteView<K>> {
        let (buffers, nbuf) = self.table(ctx);
        // SAFETY: the pool's table, alive for the call, names the bytes of each view the
        // pool made, of kind `K` (the caller); zero is the empty inline view.
        ctx.bind(unsafe { ByteView::from_raw_parts(view, buffers, nbuf) })
    }

    /// `value`'s view in this pool: a short value's view as it is, and so is a long value
    /// read through this pool's current table ([`value`](Self::value)), already here; any
    /// other long value's bytes copied to the end of the current block (a new block when
    /// they do not fit) and its view pointed there. [`BytesPool::append`]'s steps, staged.
    /// The result is one of this pool's views ([`own_value`](Self::own_value)).
    pub fn copy_in<K: ByteKind>(&self, ctx: &Ctx, value: Var<ByteView<K>>) -> Var<u128> {
        let view = ctx.var(value.view());
        let n = ctx.bind(value.byte_len());
        let head = self.head;
        let table = move |ctx: &Ctx| {
            // SAFETY: a field of the live head (a parameter of the kernel).
            ctx.bind(unsafe { load_field_unchecked(head, PoolHeadType::buffers()) })
        };
        let long = ctx.bind(gt(n, MAX_INLINE_LEN as u64));
        ctx.if_then(long, |ctx| {
            ctx.if_then(not(ptr_eq(value.buffers(), table(ctx))), |ctx| {
                // SAFETY: a field of the live head (a parameter of the kernel).
                let used = ctx.bind(unsafe { load_field_unchecked(head, PoolHeadType::used()) });
                // SAFETY: a field of the live head (a parameter of the kernel).
                let cap = ctx.bind(unsafe { load_field_unchecked(head, PoolHeadType::cap()) });
                ctx.if_then(gt(add(used, n), cap), |ctx| {
                    // The extern rewrites the head, read again below.
                    ctx.emit(call_extern2(
                        self.new_block,
                        &mut *self.owner.borrow_mut(),
                        n,
                    ));
                });
                // SAFETY: the value is long (above).
                let src = unsafe { value.long_data(ctx) };
                // SAFETY: a field of the live head (a parameter of the kernel).
                let cur = ctx.bind(unsafe { load_field_unchecked(head, PoolHeadType::cur()) });
                // SAFETY: a field of the live head (a parameter of the kernel).
                let used = ctx.bind(unsafe { load_field_unchecked(head, PoolHeadType::used()) });
                // SAFETY: a field of the live head (a parameter of the kernel).
                let buf_idx =
                    ctx.bind(unsafe { load_field_unchecked(head, PoolHeadType::buf_idx()) });
                // SAFETY: `used + n <= cap` after the check (`new_block` starts a block of at
                // least `n`), so the bytes land in the current block, which only this kernel
                // writes (it holds `&mut BytesPool`); the source is a value's own bytes,
                // in a block of another table's or of this pool's before `used`.
                unsafe {
                    let dst = ctx.bind(ptr_offset_mut(cur, int_cast::<i64, u64, _>(used)));
                    copy_bytes(ctx, dst, src, n);
                }
                let relocated = relocate_view(
                    view,
                    int_cast::<u32, u64, _>(buf_idx),
                    int_cast::<u32, u64, _>(used),
                );
                ctx.store(view, relocated);
                // SAFETY: `used` is a writable field of the live head.
                ctx.emit(unsafe { store(field_addr(head, PoolHeadType::used()), add(used, n)) });
            });
        });
        view
    }
}

impl Default for BytesPool {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::byte_view::{Binary, Utf8};

    /// The bytes of `view`, read through the pool's table.
    fn read(pool: &BytesPool, view: u128) -> Vec<u8> {
        pool.value::<Binary>(view)
            .expect("a view of the pool")
            .bytes()
            .to_vec()
    }

    #[test]
    fn short_values_are_inline_and_store_nothing() {
        let mut pool = BytesPool::new();
        let view = pool.append(b"twelve bytes");
        assert!(pool.blocks.is_empty());
        assert_eq!(read(&pool, view), b"twelve bytes");
    }

    #[test]
    fn long_values_share_a_block_until_it_is_full() {
        let mut pool = BytesPool::with_block_size(32);
        let a = pool.append(b"thirteen byte");
        let b = pool.append(b"fourteen bytes");
        let c = pool.append(b"no room left in block 0");

        assert_eq!(pool.blocks.len(), 2);
        assert_eq!(&pool.blocks[0][..27], b"thirteen bytefourteen bytes");
        assert_eq!(pool.buffers().len(), 2);
        assert_eq!(pool.buffers()[0].as_slice(), &pool.blocks[0][..]);
        assert_eq!((b >> 64) as u32, 0, "b is in block 0");
        assert_eq!((b >> 96) as u32, 13, "after a");
        assert_eq!((c >> 64) as u32, 1, "c starts block 1");
        assert_eq!(read(&pool, a), b"thirteen byte");
        assert_eq!(read(&pool, b), b"fourteen bytes");
        assert_eq!(read(&pool, c), b"no room left in block 0");
    }

    #[test]
    fn blocks_never_move() {
        let mut pool = BytesPool::with_block_size(16);
        let first = pool.append(b"the first long value");
        let block = pool.blocks[0].as_ptr();
        for i in 0..100 {
            pool.append(format!("another long value {i}").as_bytes());
        }
        assert_eq!(pool.blocks[0].as_ptr(), block);
        assert_eq!(read(&pool, first), b"the first long value");
    }

    #[test]
    fn an_oversized_value_gets_its_own_block() {
        let mut pool = BytesPool::with_block_size(16);
        pool.append(b"a long-ish value");
        let big = vec![7u8; 100];
        let view = pool.append(&big);
        assert_eq!(pool.blocks.len(), 2);
        assert_eq!(pool.blocks[1].len(), 100);
        assert_eq!(read(&pool, view), big);
    }

    #[test]
    fn a_string_is_utf8() {
        let mut pool = BytesPool::with_block_size(64);
        let text = pool.append("a string longer than a view: é".as_bytes());
        let bytes = pool.append(b"\xff bytes longer than a view");
        assert_eq!(
            pool.value::<Utf8>(text).unwrap().as_str(),
            "a string longer than a view: é"
        );
        assert!(pool.value::<Utf8>(bytes).is_none());
        assert!(pool.value::<Binary>(bytes).is_some());
        assert!(RawByteView::<Utf8>::inline(b"\xff").is_none());
        assert!(RawByteView::<Binary>::inline(b"\xff").is_some());
    }

    #[test]
    fn a_view_outside_the_table_is_not_read() {
        let mut pool = BytesPool::with_block_size(16);
        pool.append(b"a long-ish value");
        // Block 1 does not exist; an offset past block 0's end.
        let value = |view| pool.value::<Binary>(view);
        assert!(value(make_view(b"thirteen byte", 1, 0)).is_none());
        assert!(value(make_view(b"thirteen byte", 0, 8)).is_none());
        assert!(value(make_view(b"thirteen byte", 0, 3)).is_some());
    }
}
