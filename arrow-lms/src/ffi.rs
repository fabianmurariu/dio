//! Describing Arrow arrays and batches on the host, read-only.
//!
//! Each descriptor holds the Arrow data it describes (reference-counted clones, no copy),
//! so it is read for as long as it lives, and a kernel is given it by reference. A batch's
//! come from [`FfiRecordBatch`] (checked against a schema) or the `prepare_*` functions.

use std::fmt;

use arrow::{
    array::{Array, AsArray},
    datatypes::{
        ArrowPrimitiveType, DataType, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
        Int64Type, Schema, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    },
    record_batch::RecordBatch,
};
use rust_lms::prelude::*;

use crate::{
    array::{FfiArray, FfiBoolArray, FfiPrimArray},
    batch::FfiBatch,
    byte_view::FfiByteViewArray,
};

/// The batch of `arrays`, one batch's columns, all of one length.
fn describe_batch<'a>(
    arrays: impl IntoIterator<Item = &'a dyn Array>,
) -> Result<FfiBatch, FfiError> {
    let arrays: Vec<&dyn Array> = arrays.into_iter().collect();
    let num_rows = arrays.first().map_or(0, |array| array.len());
    let ffi = (arrays.iter().enumerate())
        .map(|(index, array)| {
            if array.len() != num_rows {
                return Err(FfiError::MismatchedLength {
                    index,
                    expected: num_rows,
                    actual: array.len(),
                });
            }
            describe(index, *array)
        })
        .collect::<Result<Box<[FfiArray]>, _>>()?;
    Ok(FfiBatch::new(num_rows, ffi))
}

/// A `RecordBatch` with its descriptors, built against the schema a kernel reads it as.
/// The descriptors hold the batch's arrays; the batch is kept for the host.
#[derive(Debug)]
pub struct FfiRecordBatch {
    batch: FfiBatch,
    record_batch: RecordBatch,
}

impl FfiRecordBatch {
    /// `record_batch`'s descriptors, if its columns have `schema`'s data types. Field
    /// names and nullability are not compared.
    pub fn new(record_batch: RecordBatch, schema: &Schema) -> Result<Self, FfiError> {
        let columns = record_batch.columns();
        if columns.len() != schema.fields().len() {
            return Err(FfiError::ColumnCount {
                expected: schema.fields().len(),
                actual: columns.len(),
            });
        }
        for (index, (column, field)) in columns.iter().zip(schema.fields()).enumerate() {
            if column.data_type() != field.data_type() {
                return Err(FfiError::ColumnType {
                    index,
                    expected: field.data_type().clone(),
                    actual: column.data_type().clone(),
                });
            }
        }
        let batch = describe_batch(record_batch.columns().iter().map(|a| a.as_ref()))?;
        Ok(Self {
            batch,
            record_batch,
        })
    }

    /// What a kernel reads: `SRef<FfiBatch>` to it.
    pub fn batch(&self) -> &FfiBatch {
        &self.batch
    }

    pub fn record_batch(&self) -> &RecordBatch {
        &self.record_batch
    }
}

/// Errors produced while preparing Arrow arrays for the staged FFI ABI.
#[derive(Debug)]
pub enum FfiError {
    UnsupportedDataType {
        index: usize,
        data_type: DataType,
    },
    Downcast {
        index: usize,
        data_type: DataType,
    },
    MismatchedLength {
        index: usize,
        expected: usize,
        actual: usize,
    },
    /// The batch has a different number of columns from the schema it is read as.
    ColumnCount {
        expected: usize,
        actual: usize,
    },
    /// Column `index` is not of its schema field's type.
    ColumnType {
        index: usize,
        expected: DataType,
        actual: DataType,
    },
}

impl fmt::Display for FfiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedDataType { index, data_type } => write!(
                f,
                "array {index} has unsupported data type {data_type}; only primitive, Boolean and byte-view arrays are supported"
            ),
            Self::Downcast { index, data_type } => {
                write!(f, "array {index} could not be downcast as {data_type}")
            }
            Self::MismatchedLength {
                index,
                expected,
                actual,
            } => {
                write!(f, "array {index} has length {actual}, expected {expected}")
            }
            Self::ColumnCount { expected, actual } => {
                write!(f, "the batch has {actual} columns, the schema {expected}")
            }
            Self::ColumnType {
                index,
                expected,
                actual,
            } => write!(f, "column {index} is {actual}, the schema's is {expected}"),
        }
    }
}

impl std::error::Error for FfiError {}

/// Prepare a `RecordBatch` for a compiled kernel.
pub fn prepare_record_batch(rb: &RecordBatch) -> Result<FfiBatch, FfiError> {
    prepare_arrays(rb.columns().iter().map(|array| array.as_ref()))
}

/// Prepare borrowed Arrow [`ArrayRef`] values for a compiled kernel.
#[cfg(test)]
pub fn prepare_array_refs(arrays: &[arrow::array::ArrayRef]) -> Result<FfiBatch, FfiError> {
    prepare_arrays(arrays.iter().map(|array| array.as_ref()))
}

/// Prepare borrowed dynamic Arrow array references for a compiled kernel.
pub fn prepare_dyn_arrays(arrays: &[&dyn Array]) -> Result<FfiBatch, FfiError> {
    prepare_arrays(arrays.iter().copied())
}

/// Prepare borrowed Arrow arrays for a compiled kernel.
pub fn prepare_arrays<'a, I>(arrays: I) -> Result<FfiBatch, FfiError>
where
    I: IntoIterator<Item = &'a dyn Array>,
{
    describe_batch(arrays)
}

/// The descriptor of `array`, column `index`.
fn describe(index: usize, array: &dyn Array) -> Result<FfiArray, FfiError> {
    macro_rules! primitive {
        ($arrow:ty) => {
            FfiPrimArray::<<$arrow as ArrowPrimitiveType>::Native>::new(
                array.as_primitive::<$arrow>(),
            )
            .into()
        };
    }
    Ok(match array.data_type() {
        DataType::Int8 => primitive!(Int8Type),
        DataType::Int16 => primitive!(Int16Type),
        DataType::Int32 => primitive!(Int32Type),
        DataType::Int64 => primitive!(Int64Type),
        DataType::UInt8 => primitive!(UInt8Type),
        DataType::UInt16 => primitive!(UInt16Type),
        DataType::UInt32 => primitive!(UInt32Type),
        DataType::UInt64 => primitive!(UInt64Type),
        DataType::Float32 => primitive!(Float32Type),
        DataType::Float64 => primitive!(Float64Type),
        DataType::Boolean => FfiBoolArray::new(array.as_boolean()).into(),
        DataType::Utf8View => FfiByteViewArray::<Utf8>::new(array.as_string_view()).into(),
        DataType::BinaryView => FfiByteViewArray::<Binary>::new(array.as_binary_view()).into(),
        data_type => {
            return Err(FfiError::UnsupportedDataType {
                index,
                data_type: data_type.clone(),
            });
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{BooleanArray, Int32Array, StringArray, StringViewArray};

    /// Every column is described as its own type, a `Utf8View` one included.
    #[test]
    fn each_column_is_its_own_type() {
        let ints = Int32Array::from(vec![10, 20, 30]);
        let bools = BooleanArray::from(vec![Some(true), None, Some(false)]);
        let strings = StringViewArray::from(vec!["a", "b", "a string past twelve bytes"]);
        let batch = prepare_dyn_arrays(&[&ints, &bools, &strings]).unwrap();
        let arrays = batch.arrays();
        assert!(matches!(arrays[0], FfiArray::Int32(_)));
        assert!(matches!(arrays[1], FfiArray::Boolean(_)));
        assert!(matches!(arrays[2], FfiArray::Utf8View(_)));
        assert_eq!(arrays[1].null_count(), 1);
        assert_eq!(batch.num_rows(), 3);
    }

    /// A record batch is refused unless its column types are the schema's, in order.
    #[test]
    fn a_record_batch_is_checked_against_its_schema() {
        use std::sync::Arc;

        use arrow::datatypes::Field;

        let schema = Schema::new(vec![
            Field::new("n", DataType::Int32, false),
            Field::new("s", DataType::Utf8View, true),
        ]);
        let rb = RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringViewArray::from(vec!["a", "b"])),
            ],
        )
        .unwrap();
        assert!(FfiRecordBatch::new(rb.clone(), &schema).is_ok());

        // Names and nullability are not compared.
        let renamed = Schema::new(vec![
            Field::new("m", DataType::Int32, true),
            Field::new("t", DataType::Utf8View, false),
        ]);
        assert!(FfiRecordBatch::new(rb.clone(), &renamed).is_ok());

        let swapped = Schema::new(vec![
            Field::new("s", DataType::Utf8View, true),
            Field::new("n", DataType::Int32, false),
        ]);
        assert!(matches!(
            FfiRecordBatch::new(rb.clone(), &swapped),
            Err(FfiError::ColumnType {
                index: 0,
                expected: DataType::Utf8View,
                actual: DataType::Int32,
            })
        ));

        let widened = Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("s", DataType::Utf8View, true),
        ]);
        assert!(matches!(
            FfiRecordBatch::new(rb.clone(), &widened),
            Err(FfiError::ColumnType { index: 0, .. })
        ));

        let fewer = Schema::new(vec![Field::new("n", DataType::Int32, false)]);
        assert!(matches!(
            FfiRecordBatch::new(rb, &fewer),
            Err(FfiError::ColumnCount {
                expected: 1,
                actual: 2
            })
        ));
    }

    #[test]
    fn other_types_are_refused() {
        let strings = StringArray::from(vec!["a"]);
        assert!(matches!(
            prepare_dyn_arrays(&[&strings]),
            Err(FfiError::UnsupportedDataType { index: 0, .. })
        ));
    }
}
