//! Branded indices: element access with no bounds check and no `unsafe`.

#![deny(unsafe_code)]

use rust_lms::prelude::*;

mod common;
use common::for_each_backend;

#[test]
fn sums_over_its_indices() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun1("sum", |ctx, xs: Var<SRef<Slice<i64>>>| {
            xs.with_indices(ctx, |ctx, xs| {
                let total = ctx.var(0i64);
                xs.for_each_index(ctx, |ctx, i| ctx.store(total, total + xs.get(i)));
                total
            })
        });
        let compiled = compiler.compile(f).expect("compile failed");
        assert_eq!(compiled.call(&[1i64, 2, 3, 4][..]), 10);
        assert_eq!(compiled.call(&[][..]), 0);
    });
}

#[test]
fn writes_each_element_of_a_unique_slice() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun1("square", |ctx, xs: Var<SRefMut<Slice<i64>>>| {
            xs.with_indices(ctx, |ctx, xs| {
                xs.for_each_index(ctx, |ctx, i| {
                    let x = ctx.bind(xs.get(i));
                    ctx.emit(xs.set(i, x * x));
                });
            });
            Const::<()>::new(())
        });
        let compiled = compiler.compile(f).expect("compile failed");
        let mut xs = [1i64, -2, 3];
        compiled.call(&mut xs[..]);
        assert_eq!(xs, [1, 4, 9]);
    });
}

#[test]
fn starts_from_an_index() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2(
            "tail_sum",
            |ctx, xs: Var<SRef<Slice<i64>>>, from: Var<u64>| {
                xs.with_indices(ctx, |ctx, xs| {
                    let total = ctx.var(0i64);
                    xs.for_each_index_from(ctx, from, |ctx, i| ctx.store(total, total + xs.get(i)));
                    total
                })
            },
        );
        let compiled = compiler.compile(f).expect("compile failed");
        let xs = [1i64, 2, 3, 4];
        assert_eq!(compiled.call(&xs[..], 1), 9);
        assert_eq!(compiled.call(&xs[..], 4), 0);
        assert_eq!(compiled.call(&xs[..], 99), 0);
    });
}

/// An index read from data costs one compare, then reads with none.
#[test]
fn checks_an_index_from_data() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2(
            "lookup",
            |ctx, table: Var<SRef<Slice<i64>>>, keys: Var<SRef<Slice<u64>>>| {
                table.with_indices(ctx, |ctx, table| {
                    let total = ctx.var(0i64);
                    keys.staged_iter().for_each(ctx, |ctx, k| {
                        table.check_else(
                            ctx,
                            k,
                            |ctx, i| ctx.store(total, total + table.get(i)),
                            |ctx| ctx.store(total, total - 1000i64),
                        );
                    });
                    total
                })
            },
        );
        let compiled = compiler.compile(f).expect("compile failed");
        let table = [10i64, 20, 30];
        assert_eq!(compiled.call(&table[..], &[0u64, 2, 2][..]), 70);
        assert_eq!(compiled.call(&table[..], &[1u64, 3][..]), 20 - 1000);
    });
}

/// One brand over an input and an output: one loop, no checks in it.
#[test]
fn adopts_an_output_at_least_as_long() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2(
            "double_into",
            |ctx, xs: Var<SRef<Slice<i64>>>, out: Var<SRefMut<Slice<i64>>>| {
                let fit = ctx.var(false);
                xs.with_indices(ctx, |ctx, xs| {
                    xs.adopt(ctx, out, |ctx, out| {
                        ctx.store(fit, true);
                        xs.for_each_index(ctx, |ctx, i| ctx.emit(out.set(i, xs.get(i) * 2i64)));
                    });
                });
                fit
            },
        );
        let compiled = compiler.compile(f).expect("compile failed");
        let mut out = [0i64; 4];
        assert!(compiled.call(&[1i64, 2, 3][..], &mut out[..]));
        assert_eq!(out, [2, 4, 6, 0]);
        let mut short = [0i64; 2];
        assert!(!compiled.call(&[1i64, 2, 3][..], &mut short[..]));
        assert_eq!(short, [0, 0]);
    });
}

#[test]
fn swaps_two_checked_indices() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun3(
            "swap",
            |ctx, xs: Var<SRefMut<Slice<i64>>>, a: Var<u64>, b: Var<u64>| {
                xs.with_indices(ctx, |ctx, xs| {
                    xs.check(ctx, a, |ctx, i| {
                        xs.check(ctx, b, |ctx, j| ctx.emit(xs.swap(i, j)));
                    });
                });
                Const::<()>::new(())
            },
        );
        let compiled = compiler.compile(f).expect("compile failed");
        let mut xs = [1i64, 2, 3];
        compiled.call(&mut xs[..], 0, 2);
        assert_eq!(xs, [3, 2, 1]);
        compiled.call(&mut xs[..], 0, 3);
        assert_eq!(xs, [3, 2, 1]);
    });
}

/// The length and an index read as values, for arithmetic.
#[test]
fn reads_the_length_and_an_index() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun1("weighted", |ctx, xs: Var<SRef<Slice<i64>>>| {
            xs.with_indices(ctx, |ctx, xs| {
                let total = ctx.var(0u64);
                xs.for_each_index(ctx, |ctx, i| {
                    ctx.store(total, total + i.value() * xs.len());
                });
                total
            })
        });
        let compiled = compiler.compile(f).expect("compile failed");
        // (0 + 1 + 2) * 3
        assert_eq!(compiled.call(&[5i64, 5, 5][..]), 9);
    });
}
