//! `kmerge_rows`: a number of sorted rows known only at run time, merged by a heap in
//! stack arrays, by one compiled kernel whatever the number; and `dedup_by_key` after
//! it. Cranelift only.

#![deny(unsafe_code)]

use proptest::prelude::*;
use rust_lms::{compiler::JitBackend, iter::kmerge_rows, prelude::*};

type S = SRef<Slice<u64>>;
type Out = SRefMut<Slice<u64>>;
type Kernel = Compiled<rust_lms::func::FunType4<S, S, S, Out, u64>>;

const CAPACITY: usize = 16;

/// Merges the rows of `keys`, with `values` alongside, whose bounds are `offsets`, and
/// writes each value to `out`; with `dedup`, only the first of equal keys.
fn compile(dedup: bool) -> Kernel {
    let mut compiler = Compiler::new().with_backend(JitBackend::Cranelift);
    let f = compiler.fun4(
        "kmerge_rows",
        move |ctx, keys: Var<S>, values: Var<S>, offsets: Var<S>, out: Var<Out>| {
            let merge = kmerge_rows(CAPACITY, move |ctx, heap| {
                // Row `j` is `offsets[j]..offsets[j + 1]`: walk the offsets once,
                // carrying each row's end over as the next row's start.
                let start = ctx.var(offsets.get_or(0u64, 0u64));
                offsets.with_indices(ctx, |ctx, offsets| {
                    offsets.for_each_index_from(ctx, 1u64, |ctx, i| {
                        let end = ctx.bind(offsets.get(i));
                        keys.get_range(start, end).eliminate(
                            ctx,
                            |ctx, keys| {
                                values.get_range(start, end).eliminate(
                                    ctx,
                                    |ctx, values| heap.push(ctx, keys, values),
                                    |_| {},
                                )
                            },
                            |_| {},
                        );
                        ctx.store(start, end);
                    });
                });
            });
            let n = ctx.var(0u64);
            let body = move |ctx: &Ctx, pair: Var<ZipItem<u64, u64>>| {
                ctx.bind(out.set(n, pair.second()));
                ctx.store(n, n + 1u64);
            };
            if dedup {
                merge
                    .dedup_by_key(|_, pair| pair.first())
                    .for_each(ctx, body);
            } else {
                merge.for_each(ctx, body);
            }
            n
        },
    );
    compiler.compile(f).expect("compilation failed")
}

/// The merged values; a value is `key * 16 + row`.
fn run(kernel: &Kernel, rows: &[Vec<u64>]) -> Vec<u64> {
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut offsets = vec![0u64];
    for (j, row) in rows.iter().enumerate() {
        keys.extend(row);
        values.extend(row.iter().map(|k| k * 16 + j as u64));
        offsets.push(keys.len() as u64);
    }
    let mut out = vec![0u64; keys.len()];
    let n = kernel
        .as_fn()
        .call(&keys[..], &values[..], &offsets[..], &mut out[..]);
    out.truncate(n as usize);
    out
}

fn sorted_rows() -> impl Strategy<Value = Vec<Vec<u64>>> {
    prop::collection::vec(
        prop::collection::vec(0u64..40, 0..12).prop_map(|mut row| {
            row.sort();
            row
        }),
        0..=CAPACITY,
    )
}

#[test]
fn merges_any_number_of_rows_with_one_kernel() {
    let kernel = compile(false);
    assert_eq!(run(&kernel, &[]), Vec::<u64>::new());
    assert_eq!(run(&kernel, &[vec![], vec![]]), Vec::<u64>::new());
    let rows = vec![vec![1, 4, 7], vec![2, 5, 8], vec![3, 6, 9]];
    let keys: Vec<u64> = run(&kernel, &rows).iter().map(|v| v >> 4).collect();
    assert_eq!(keys, (1..=9).collect::<Vec<_>>());
}

proptest! {
    #[test]
    fn merge_is_the_sorted_union(rows in sorted_rows()) {
        let kernel = compile(false);
        let merged = run(&kernel, &rows);
        let keys: Vec<u64> = merged.iter().map(|v| v >> 4).collect();
        prop_assert!(keys.windows(2).all(|w| w[0] <= w[1]), "sorted: {keys:?}");
        let mut expected: Vec<u64> = rows
            .iter()
            .enumerate()
            .flat_map(|(j, row)| row.iter().map(move |k| k * 16 + j as u64))
            .collect();
        expected.sort();
        let mut got = merged.clone();
        got.sort();
        prop_assert_eq!(got, expected);
    }

    #[test]
    fn dedup_keeps_each_key_once(rows in sorted_rows()) {
        let kernel = compile(true);
        let keys: Vec<u64> = run(&kernel, &rows).iter().map(|v| v >> 4).collect();
        let mut expected: Vec<u64> = rows.iter().flatten().copied().collect();
        expected.sort();
        expected.dedup();
        prop_assert_eq!(keys, expected);
    }
}

/// A row pushed when the heap is full is dropped, not written past the heap.
#[test]
fn rows_past_the_capacity_are_dropped() {
    let kernel = compile(false);
    let rows: Vec<Vec<u64>> = (0..CAPACITY as u64 + 3).map(|j| vec![j]).collect();
    // A value is `key * 16 + row`, and row `j`'s one key is `j`.
    let mut merged: Vec<u64> = run(&kernel, &rows).iter().map(|v| v >> 4).collect();
    merged.sort();
    assert_eq!(merged, (0..CAPACITY as u64).collect::<Vec<_>>());
}

/// A row merges as many elements as both of its slices hold.
#[test]
fn a_row_is_as_long_as_its_shorter_slice() {
    let mut compiler = Compiler::new().with_backend(JitBackend::Cranelift);
    let f = compiler.fun2("count", |ctx, keys: Var<S>, values: Var<S>| {
        kmerge_rows(CAPACITY, move |ctx, heap| heap.push(ctx, keys, values)).count(ctx)
    });
    let kernel = compiler.compile(f).expect("compile");
    let call = |k: &[u64], v: &[u64]| kernel.as_fn().call(k, v);
    assert_eq!(call(&[1, 2, 3, 4], &[10, 20]), 2);
    assert_eq!(call(&[1, 2], &[10, 20, 30]), 2);
    assert_eq!(call(&[1, 2], &[]), 0);
}
