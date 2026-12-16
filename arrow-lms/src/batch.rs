//! A batch as a kernel reads it: [`FfiBatch`], its row count and an [`FfiArray`] per
//! column, and [`SchemaBatch`], a staged batch whose columns are read as the types its
//! schema gives them.

use std::any::type_name;

use arrow::datatypes::SchemaRef;
use rust_lms::prelude::*;

use crate::array::{ArrayBatchOps, ArrowArray, FfiArray, Tag};

/// The layout of an [`FfiBatch`] a kernel reads.
#[repr(C)]
#[derive(Clone, Copy, Debug, StagedType)]
pub(crate) struct RawBatch {
    #[staged(u64)]
    num_rows: u64,
    /// One per column.
    arrays: FfiSlice<FfiArray>,
}

/// One batch's columns, as a kernel reads them: its row count and an [`FfiArray`] per
/// column, every one with that many rows. It owns its arrays (each holding its Arrow
/// array), so a kernel given `&FfiBatch` reads them for as long as the call borrows it.
/// Made by [`FfiRecordBatch`](crate::FfiRecordBatch) or the `prepare_*` functions.
#[repr(C)]
#[derive(Debug, StagedType)]
#[staged(opaque)]
pub struct FfiBatch {
    /// What a kernel reads: the first field, at the batch's address.
    raw: RawBatch,
    /// The arrays `raw` addresses, on the heap: they stay put when the batch moves.
    arrays: Box<[FfiArray]>,
}

impl FfiBatch {
    /// A batch of `arrays`, each of `num_rows` rows: a kernel reads a column's rows up to
    /// the batch's row count with no check.
    ///
    /// # Panics
    ///
    /// If an array has another row count (callers check first, to report which).
    pub(crate) fn new(num_rows: usize, arrays: Box<[FfiArray]>) -> Self {
        assert!(
            arrays.iter().all(|array| array.len() == num_rows),
            "every column of a batch has its row count"
        );
        Self {
            raw: RawBatch {
                num_rows: num_rows as u64,
                arrays: FfiSlice::new(&arrays),
            },
            arrays,
        }
    }

    pub fn num_rows(&self) -> usize {
        self.raw.num_rows as usize
    }

    /// How many columns.
    pub fn num_columns(&self) -> usize {
        self.arrays.len()
    }

    /// The columns: `SRef<Slice<FfiArray>>` to a kernel.
    pub fn arrays(&self) -> &[FfiArray] {
        &self.arrays
    }
}

/// The layout of the batch at `batch`: its first field.
fn raw<B>(batch: B) -> impl Staged<Out = SPtr<RawBatch>> + Clone
where
    B: Staged<Out = SRef<FfiBatch>> + Clone,
{
    ptr_cast::<RawBatch, FfiBatch, _>(ref_as_ptr(batch))
}

/// Staged reads of a `&FfiBatch`.
pub trait FfiBatchOps: Staged<Out = SRef<FfiBatch>> + Sized + Clone + 'static {
    /// The row count.
    fn num_rows(self) -> impl Staged<Out = u64> + Clone {
        // SAFETY: a field of a live batch.
        unsafe { load_field_unchecked(raw(self), RawBatchType::num_rows()) }
    }

    /// The columns, as a **trusted** slice. Each is read as the type it holds with
    /// [`ArrayBatchOps::column`], a claim that is `unsafe`; [`SchemaBatch`] checks the
    /// claim once for the whole batch.
    fn arrays(self) -> impl Staged<Out = SRef<Slice<FfiArray>>> + Clone {
        // SAFETY: the batch owns the arrays its slice addresses, shared and unchanged
        // while it lives.
        unsafe {
            field_addr(raw(self), RawBatchType::arrays())
                .into_raw_slice::<FfiArray>()
                .assume_shared()
        }
    }
}

impl<B> FfiBatchOps for B where B: Staged<Out = SRef<FfiBatch>> + Sized + Clone + 'static {}

/// A staged batch with the schema it is read as, so a column is read as its schema type
/// with no `unsafe` at the read: [`column`](Self::column) checks the type while staging.
///
/// The batch is checked against the schema once, where it enters the kernel
/// ([`new`](Self::new)): a batch of other columns stops the program.
#[derive(Clone, Debug)]
pub struct SchemaBatch {
    batch: Var<SRef<FfiBatch>>,
    schema: SchemaRef,
}

impl SchemaBatch {
    /// `batch`, read as a batch of `schema`. Checks, when the kernel reaches here, that it
    /// has as many columns as `schema`, each of its field's data type, and otherwise
    /// stops the program (a trap). Field names and nullability are not compared.
    ///
    /// # Panics
    ///
    /// While staging, if a field's data type is not one a batch holds.
    pub fn new(
        ctx: &Ctx,
        batch: impl Staged<Out = SRef<FfiBatch>> + Clone + 'static,
        schema: SchemaRef,
    ) -> Self {
        // A variable of its own: what is checked here is what the columns are read from.
        let batch = ctx.bind(batch);
        let arrays = ctx.bind(batch.arrays());
        let fields = schema.fields();
        ctx.emit(assert(
            eq(arrays.len(), fields.len() as u64),
            "a batch has another number of columns than its schema",
        ));
        for (index, field) in fields.iter().enumerate() {
            let Some(tag) = FfiArray::tag_of(field.data_type()) else {
                panic!(
                    "column {index} ({}) is {}, which a batch does not hold",
                    field.name(),
                    field.data_type()
                );
            };
            let at = ptr_offset(arrays.into_ptr(), Const::<i64>::new(index as i64));
            // SAFETY: `index` is below the column count (checked above; a trap stops the
            // program before this load), and every `FfiArray` starts with its tag.
            let actual = unsafe { load_field_unchecked(at, Tag) };
            ctx.emit(assert(
                eq(actual, Const::<u8>::new(tag)),
                "a batch column is not of its schema's type",
            ));
        }
        Self { batch, schema }
    }

    /// The schema the batch has.
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// The row count.
    pub fn num_rows(&self) -> impl Staged<Out = u64> + Clone + use<> {
        self.batch.num_rows()
    }

    /// Run `body` with the batch's rows: their indices, and its columns under them with
    /// no check ([`BatchRows::column`](crate::BatchRows::column)).
    pub fn rows<F, X>(&self, ctx: &Ctx, body: F) -> X
    where
        F: for<'s> FnOnce(&Ctx, &crate::BatchRows<'s, '_>) -> X,
    {
        with_len(ctx, self.num_rows(), |ctx, rows| {
            body(ctx, &crate::BatchRows { rows, batch: self })
        })
    }

    /// Column `index`, read as an `A`.
    ///
    /// # Panics
    ///
    /// While staging, if the schema has no column `index`, or its data type is not one an
    /// `A` describes.
    pub fn column<A: ArrowArray>(
        &self,
        index: usize,
    ) -> impl Staged<Out = SRef<A>> + Clone + use<A> {
        let fields = self.schema.fields();
        let Some(field) = fields.get(index) else {
            panic!(
                "column {index} read from a batch of {} columns",
                fields.len()
            );
        };
        assert!(
            A::accepts(field.data_type()),
            "column {index} ({}) is {}, not read as {}",
            field.name(),
            field.data_type(),
            type_name::<A>(),
        );
        // SAFETY: the batch has the schema's columns, checked at `new`, and column
        // `index`'s type is one an `A` describes, so it holds an `A`.
        unsafe { self.batch.arrays().column::<A>(index) }
    }
}
