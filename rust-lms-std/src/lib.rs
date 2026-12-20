//! `rust-lms-std` — typed staged data structures for JIT kernels built on
//! [`rust_lms`]. The "Data Structures" and "Tuples" layers of a Tidy-Tuples-style
//! stack (see `docs/path_to_umbra_group_by.md`): growable, host-backed structures a
//! kernel folds into, plus dynamic-but-typed record layouts — reused by GROUP BY,
//! joins, sort, and `DISTINCT`.
//!
//! - [`SVec`] — a growable dynamic array. Proves **handle indirection**: a kernel
//!   structure can grow without dangling the pointer baked into the kernel, because
//!   the baked pointer targets a stable control block, not the movable buffer.
//! - [`RecordLayout`] / [`FieldId`] / [`DynamicRecord`] — a record whose *field set*
//!   is chosen at query-compile time but whose every field *access* stays typed.
//!   Reads/writes take a typed, layout-bound token; the raw `*mut u8` never surfaces.
//! - [`ChainedTable`] / [`StagedTable`] / [`EntryLayout`] — a hash table that generated
//!   code probes, inserts into and iterates itself; the host only adds chunks of entries
//!   and doubles the directory. Keys are hashed with [`hash`]'s folded multiply.
//! - [`ChunkedIterFns`] / [`ChunkedIter`] — Rust iterators driven from staged code a
//!   chunk at a time through a stack-frame slot per nesting level: one extern call
//!   per list of up to [`CHUNK`] items.

pub mod chunked;
pub mod hash;
pub mod record;
pub mod svec;
pub mod table;

pub use chunked::{CHUNK, ChunkStart, ChunkStartRef, ChunkedIter, ChunkedIterFns, ChunkedIterKind};
pub use record::{DynamicRecord, FieldId, LayoutBrand, Record, RecordLayout, RecordRef};
pub use svec::{HostVec, HostVecType, SVec, SvecGrowExtern};
pub use table::{
    CHUNK_ENTRIES, ChainedTable, ChainedTableInsertExtern, Entry, EntryLayout, PARTITIONS,
    PoolView, ReadEntry, Spilled, SpilledEntry, SpilledRun, StagedRun, StagedTable, TableHead,
    chained_table_insert,
};
