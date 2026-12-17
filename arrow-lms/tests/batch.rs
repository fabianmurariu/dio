//! A record batch read through `SchemaBatch`: columns of different types in one kernel,
//! each read as its schema type; a read of the wrong type is a staging panic, and a batch
//! of other columns stops the kernel. Every kernel on each backend.

#![deny(unsafe_code)]

use std::sync::Arc;

use arrow::{
    array::{Array, BooleanArray, Int64Array, StringViewArray},
    datatypes::{DataType, Field, Schema, SchemaRef},
    record_batch::RecordBatch,
};
use arrow_lms::{
    ArrowArrayOps, FfiBatch, FfiBoolArray, FfiByteViewArray, FfiPrimArray, FfiRecordBatch,
    SchemaBatch,
};
use rust_lms::prelude::*;

mod common;
use common::backends;

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("n", DataType::Int64, false),
        Field::new("b", DataType::Boolean, true),
        Field::new("s", DataType::Utf8View, true),
    ]))
}

/// Forty rows: `n` is the row, `b` and `s` have nulls, and `s` has strings either side
/// of the twelve bytes a view holds inline.
fn record_batch() -> RecordBatch {
    let rows = 0..40i64;
    let ints = Int64Array::from_iter_values(rows.clone());
    let bools: BooleanArray = rows
        .clone()
        .map(|i| (i % 5 != 2).then_some(i % 3 == 0))
        .collect();
    let strings: StringViewArray = rows
        .map(|i| (i % 7 != 3).then(|| "abcdefghijklmnopqrstuvwxyz"[..(i % 23) as usize].to_owned()))
        .collect();
    RecordBatch::try_new(
        schema(),
        vec![Arc::new(ints), Arc::new(bools), Arc::new(strings)],
    )
    .unwrap()
}

/// The sum of `n` over the rows whose `b` is true and whose `s` is longer than twelve
/// bytes, reading all three columns in one kernel.
#[test]
fn a_kernel_reads_columns_of_three_types() {
    let rb = record_batch();
    let ints = rb.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
    let bools = rb
        .column(1)
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    let strings = rb
        .column(2)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let want: i64 = (0..rb.num_rows())
        .filter(|&i| bools.is_valid(i) && bools.value(i))
        .filter(|&i| strings.is_valid(i) && strings.value(i).len() > 12)
        .map(|i| ints.value(i))
        .sum();
    assert!(want > 0);

    let batch = FfiRecordBatch::new(rb, &schema()).unwrap();
    for backend in backends() {
        let mut compiler = Compiler::new().with_backend(backend);
        let fun = compiler.fun1("sum_n", |ctx, b: Var<SRef<FfiBatch>>| {
            let batch = SchemaBatch::new(ctx, b, schema());
            let sum = ctx.var(0i64);
            // One row index reads every column: no check per row or per column.
            batch.rows(ctx, |ctx, rows| {
                let n = rows.column::<FfiPrimArray<i64>>(ctx, 0);
                let flag = rows.column::<FfiBoolArray>(ctx, 1);
                let s = rows.column::<FfiByteViewArray<Utf8>>(ctx, 2);
                rows.for_each_index(ctx, |ctx, i| {
                    flag.get(i).eliminate(
                        ctx,
                        |ctx, flagged| {
                            ctx.if_then(flagged, |ctx| {
                                s.get(i).eliminate(
                                    ctx,
                                    |ctx, value| {
                                        ctx.if_then(gt(value.byte_len(), 12u64), |ctx| {
                                            ctx.store(sum, sum + n.value(i));
                                        });
                                    },
                                    |_| {},
                                );
                            });
                        },
                        |_| {},
                    );
                });
            });
            sum
        });
        let compiled = compiler.compile(fun).expect("compile");
        assert_eq!(compiled.as_fn().call(batch.batch()), want);
    }
}

/// A column read as a type its schema field is not described by panics while staging.
#[test]
#[should_panic(expected = "column 2 (s) is Utf8View, not read as")]
fn a_column_read_as_another_type_panics_while_staging() {
    let mut compiler = Compiler::new();
    compiler.fun1("wrong", |ctx, b: Var<SRef<FfiBatch>>| {
        let batch = SchemaBatch::new(ctx, b, schema());
        let n = ctx.bind(batch.column::<FfiPrimArray<i64>>(2));
        n.len()
    });
}

/// A column past the schema's panics while staging.
#[test]
#[should_panic(expected = "column 3 read from a batch of 3 columns")]
fn a_column_past_the_schema_panics_while_staging() {
    let mut compiler = Compiler::new();
    compiler.fun1("past", |ctx, b: Var<SRef<FfiBatch>>| {
        let batch = SchemaBatch::new(ctx, b, schema());
        let n = ctx.bind(batch.column::<FfiPrimArray<i64>>(3));
        n.len()
    });
}

/// The sum of column 0 of a batch of `schema()`: what `a_batch_of_other_columns_stops_the_kernel`
/// runs.
fn sum_first(
    backend: rust_lms::compiler::JitBackend,
) -> Compiled<rust_lms::func::FunType1<SRef<FfiBatch>, i64>> {
    let mut compiler = Compiler::new().with_backend(backend);
    let fun = compiler.fun1("sum_first", |ctx, b: Var<SRef<FfiBatch>>| {
        let batch = SchemaBatch::new(ctx, b, schema());
        let sum = ctx.var(0i64);
        batch.rows(ctx, |ctx, rows| {
            let n = rows.column::<FfiPrimArray<i64>>(ctx, 0);
            rows.for_each_index(ctx, |ctx, i| ctx.store(sum, sum + n.value(i)));
        });
        sum
    });
    compiler.compile(fun).expect("compile")
}

/// A batch whose columns are not the schema's (fewer, or of another type) is checked where
/// it enters the kernel, which stops: the trap ends the process, so each case runs in a
/// child, this test run again with `TRAP_CASE` set.
#[test]
fn a_batch_of_other_columns_stops_the_kernel() {
    let strings = StringViewArray::from(vec!["a", "b"]);
    let ints = Int64Array::from(vec![1, 2]);
    let bools = BooleanArray::from(vec![true, false]);
    let cases = || {
        [
            // Column 0 is a string, not an `Int64`.
            arrow_lms::prepare_dyn_arrays(&[&strings, &bools, &strings]).unwrap(),
            // Two columns, not three.
            arrow_lms::prepare_dyn_arrays(&[&ints, &bools]).unwrap(),
        ]
    };
    if let (Ok(name), Ok(case)) = (std::env::var("TRAP_BACKEND"), std::env::var("TRAP_CASE")) {
        // The child: this call must not return.
        let (_, backend) = backends_named()
            .into_iter()
            .find(|(n, _)| *n == name)
            .unwrap();
        let k = sum_first(backend);
        let batch = &cases()[case.parse::<usize>().unwrap()];
        let _ = k.as_fn().call(batch);
        std::process::exit(0); // reached only if the check did not stop the kernel
    }
    for (_, backend) in backends_named() {
        let good = arrow_lms::prepare_dyn_arrays(&[&ints, &bools, &strings]).unwrap();
        assert_eq!(sum_first(backend).as_fn().call(&good), 3);
    }
    for (name, _) in backends_named() {
        for case in ["0", "1"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "a_batch_of_other_columns_stops_the_kernel",
                    "--nocapture",
                ])
                .env("TRAP_BACKEND", name)
                .env("TRAP_CASE", case)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .unwrap();
            assert!(
                !status.success(),
                "{name}, case {case}: the kernel read a batch of other columns"
            );
        }
    }
}

fn backends_named() -> Vec<(&'static str, rust_lms::compiler::JitBackend)> {
    vec![
        ("cranelift", rust_lms::compiler::JitBackend::Cranelift),
        #[cfg(feature = "llvm")]
        ("llvm", rust_lms::compiler::JitBackend::Llvm),
    ]
}
