//! `FfiByteViewArray<K>`: every row a kernel reads is `GenericByteViewArray::value(i)`.
//! Arrays are built with small blocks, so most long views have `buf_idx > 0`. Nulls,
//! sliced arrays and missing columns included; every kernel on each backend.

#![deny(unsafe_code)]

use arrow::array::{Array, BinaryViewArray, BinaryViewBuilder, StringViewArray, StringViewBuilder};
use arrow_lms::{ArrowArrayOps, ArrowByteKind, Column, ColumnOps, FfiByteViewArray};
use rust_lms::prelude::*;

mod common;
use common::backends;
use rust_lms::compiler::JitBackend;

/// Strings of every length class, several to a 32-byte block.
fn strings(seed: usize) -> Vec<Option<String>> {
    (0..40)
        .map(|i| {
            let n = (i * 7 + seed) % 23;
            (i % 9 != 4).then(|| "abcdefghijklmnopqrstuvwxyz"[..n].to_owned())
        })
        .collect()
}

fn string_array(values: &[Option<String>]) -> StringViewArray {
    let mut builder = StringViewBuilder::new().with_fixed_block_size(32);
    for v in values {
        builder.append_option(v.as_deref());
    }
    builder.finish()
}

/// Three arrays, one sliced, with a missing column between them.
fn columns() -> Vec<Option<StringViewArray>> {
    let sliced = string_array(&strings(2));
    let sliced = sliced.slice(5, 30);
    vec![
        Some(string_array(&strings(0))),
        None,
        Some(string_array(&strings(1))),
        Some(sliced),
    ]
}

/// Run `body` with row `i` of array `a` when both exist: one check each.
fn at_row<K: ArrowByteKind>(
    ctx: &Ctx,
    arrays: Var<SRef<Slice<FfiByteViewArray<K>>>>,
    a: Var<u64>,
    i: Var<u64>,
    body: impl for<'s, 'i> FnOnce(&Ctx, &Column<'s, FfiByteViewArray<K>>, Idx<'s, 'i>),
) {
    arrays.with_indices(ctx, |ctx, arrays| {
        arrays.check(ctx, a, |ctx, a| {
            let array = ctx.bind(arrays.get_ref(a));
            with_len(ctx, array.len(), |ctx, rows| {
                rows.column(ctx, array, |ctx, column| {
                    rows.check(ctx, i, |ctx, i| body(ctx, column, i));
                });
            });
        });
    });
}

/// Row `i` of array `a`: its value, or the empty view when it is null or missing.
fn row_value<K: ArrowByteKind>(
    ctx: &Ctx,
    arrays: Var<SRef<Slice<FfiByteViewArray<K>>>>,
    a: Var<u64>,
    i: Var<u64>,
) -> Var<ByteView<K>> {
    let out = ctx.var(Const::<ByteView<K>>::new(RawByteView::default()));
    at_row(ctx, arrays, a, i, |ctx, column, i| {
        column
            .get(i)
            .eliminate(ctx, |ctx, v| ctx.store(out, v), |_| {});
    });
    out
}

/// Each column's descriptor; a missing one is empty.
fn describe<K: ArrowByteKind>(
    columns: &[Option<arrow::array::GenericByteViewArray<K::Arrow>>],
) -> Vec<FfiByteViewArray<K>> {
    (columns.iter())
        .map(|c| {
            c.as_ref()
                .map_or_else(FfiByteViewArray::empty, FfiByteViewArray::new)
        })
        .collect()
}

/// Row `(a, i)`, read in a kernel: its value, or `None` when the row is null.
fn read_rows(
    backend: JitBackend,
    descriptors: &[FfiByteViewArray<Utf8>],
    a: usize,
    rows: usize,
) -> Vec<Option<Vec<u8>>> {
    let mut compiler = Compiler::new().with_backend(backend);
    let value = compiler.fun3(
        "value",
        |ctx, arrays: Var<SRef<Slice<FfiByteViewArray<Utf8>>>>, a: Var<u64>, i: Var<u64>| {
            row_value(ctx, arrays, a, i)
        },
    );
    let compiled = compiler.compile(value).expect("compile");
    let mut compiler = Compiler::new().with_backend(backend);
    let valid = compiler.fun3(
        "valid",
        |ctx, arrays: Var<SRef<Slice<FfiByteViewArray<Utf8>>>>, a: Var<u64>, i: Var<u64>| {
            let valid = ctx.var(false);
            at_row(ctx, arrays, a, i, |ctx, column, i| {
                ctx.store(valid, column.is_valid(i))
            });
            valid
        },
    );
    let valid = compiler.compile(valid).expect("compile");
    let (value, valid) = (compiled.as_fn(), valid.as_fn());
    (0..rows)
        .map(|i| {
            let args = (descriptors, a as u64, i as u64);
            valid
                .call(args.0, args.1, args.2)
                .then(|| value.call(args.0, args.1, args.2).bytes().to_vec())
        })
        .collect()
}

#[test]
fn rows_are_the_arrays_values() {
    for backend in backends() {
        let columns = columns();
        let descriptors = describe::<Utf8>(&columns);
        assert_eq!(descriptors.len(), columns.len());
        for (a, column) in columns.iter().enumerate() {
            let ffi = &descriptors[a];
            let Some(column) = column else {
                assert!(ffi.is_empty());
                continue;
            };
            assert!(column.data_buffers().len() > 1, "views with buf_idx > 0");
            assert_eq!(ffi.len(), column.len());
            assert_eq!(ffi.num_buffers(), column.data_buffers().len());
            assert_eq!(ffi.null_count(), column.null_count() as u64);
            let want: Vec<_> = (0..column.len())
                .map(|i| {
                    column
                        .is_valid(i)
                        .then(|| column.value(i).as_bytes().to_vec())
                })
                .collect();
            assert_eq!(
                read_rows(backend, &descriptors, a, column.len()),
                want,
                "array {a}"
            );
        }
    }
}

/// The empty column has no rows: a kernel's length check finds nothing there.
#[test]
fn a_missing_column_has_no_rows() {
    for backend in backends() {
        let descriptors = [FfiByteViewArray::<Utf8>::empty()];
        let mut compiler = Compiler::new().with_backend(backend);
        let len = compiler.fun1(
            "len",
            |ctx, arrays: Var<SRef<Slice<FfiByteViewArray<Utf8>>>>| {
                let len = ctx.var(u64::MAX);
                arrays.with_indices(ctx, |ctx, arrays| {
                    arrays.check(ctx, 0u64, |ctx, a| {
                        let array = ctx.bind(arrays.get_ref(a));
                        ctx.store(len, array.len());
                    });
                });
                len
            },
        );
        let compiled = compiler.compile(len).expect("compile");
        assert_eq!(compiled.as_fn().call(&descriptors[..]), 0);
    }
}

/// Equal strings stored in different arrays, so different tables and places, are equal,
/// and order across arrays is byte order.
#[test]
fn rows_of_different_arrays_compare_by_bytes() {
    for backend in backends() {
        let columns = columns();
        let descriptors = describe::<Utf8>(&columns);
        let mut compiler = Compiler::new().with_backend(backend);
        let cmp = compiler.fun5(
            "cmp",
            |ctx,
             arrays: Var<SRef<Slice<FfiByteViewArray<Utf8>>>>,
             a: Var<u64>,
             i: Var<u64>,
             b: Var<u64>,
             j: Var<u64>| {
                let x = row_value(ctx, arrays, a, i);
                let y = row_value(ctx, arrays, b, j);
                x.compare(ctx, y)
            },
        );
        let compiled = compiler.compile(cmp).expect("compile");
        let cmp = compiled.as_fn();
        let present: Vec<(usize, &StringViewArray)> = columns
            .iter()
            .enumerate()
            .filter_map(|(a, c)| c.as_ref().map(|c| (a, c)))
            .collect();
        let mut equal_across = 0;
        for &(a, x) in &present {
            for &(b, y) in &present {
                for i in (0..x.len()).filter(|&i| x.is_valid(i)) {
                    for j in (0..y.len()).filter(|&j| y.is_valid(j)) {
                        let want = x.value(i).as_bytes().cmp(y.value(j).as_bytes()) as i8;
                        equal_across += (a != b && want == 0) as usize;
                        assert_eq!(
                            cmp.call(&descriptors[..], a as u64, i as u64, b as u64, j as u64),
                            want
                        );
                    }
                }
            }
        }
        assert!(equal_across > 0, "some value is in two arrays");
    }
}

#[test]
fn binary_rows_are_the_arrays_values() {
    for backend in backends() {
        let values: Vec<Option<Vec<u8>>> = (0..30u8)
            .map(|i| (i % 7 != 3).then(|| (0..i).map(|b| b.wrapping_mul(37) ^ 0x80).collect()))
            .collect();
        let mut builder = BinaryViewBuilder::new().with_fixed_block_size(32);
        for v in &values {
            builder.append_option(v.as_deref());
        }
        let array: BinaryViewArray = builder.finish();
        let descriptors = [FfiByteViewArray::<Binary>::new(&array)];

        let mut compiler = Compiler::new().with_backend(backend);
        let value = compiler.fun2(
            "value",
            |ctx, arrays: Var<SRef<Slice<FfiByteViewArray<Binary>>>>, i: Var<u64>| {
                row_value(ctx, arrays, ctx.var(0u64), i)
            },
        );
        let compiled = compiler.compile(value).expect("compile");
        let value = compiled.as_fn();
        for (i, want) in values.iter().enumerate() {
            if let Some(want) = want {
                let view = value.call(&descriptors[..], i as u64);
                assert_eq!(view.bytes(), want.as_slice(), "row {i}");
            }
        }
    }
}

/// A descriptor owns its table and holds its array: moving it moves nothing a kernel reads.
#[test]
fn descriptors_can_move() {
    for backend in backends() {
        let columns = columns();
        let descriptors = describe::<Utf8>(&columns);
        let before = read_rows(backend, &descriptors, 2, columns[2].as_ref().unwrap().len());
        let moved = Box::new(descriptors);
        assert_eq!(
            read_rows(backend, &moved, 2, columns[2].as_ref().unwrap().len()),
            before
        );
    }
}

/// A descriptor holds its Arrow array: reading it after the array it was built from is
/// dropped reads the same values (H7: it used to read freed memory).
#[test]
fn a_descriptor_outlives_its_array() {
    for backend in backends() {
        let columns = columns();
        let want = read_rows(backend, &describe::<Utf8>(&columns), 2, 40);
        let descriptors = describe::<Utf8>(&columns);
        drop(columns);
        assert_eq!(read_rows(backend, &descriptors, 2, 40), want);
    }
}
