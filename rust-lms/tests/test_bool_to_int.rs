//! `bool_to_int`: `true` is 1 and `false` 0 at every int width, on every backend, from a
//! parameter and from a comparison.

#![deny(unsafe_code)]

mod common;

use common::{for_each_backend, with_backends};
use rust_lms::prelude::*;

macro_rules! bool_to_int_is_one_or_zero {
    ($($test:ident $ty:ty),*) => {$(
        #[test]
        fn $test() {
            with_backends(|make| {
                let mut compiler = make();
                let param = compiler.fun1("param", |_ctx, b: Var<bool>| bool_to_int::<$ty, _>(b));
                let param = compiler.compile(param).unwrap();
                assert_eq!((param.call(true), param.call(false)), (1, 0));
                let mut compiler = make();
                let less = compiler.fun2("less", |_ctx, a: Var<i64>, b: Var<i64>| {
                    bool_to_int::<$ty, _>(lt(a, b))
                });
                let less = compiler.compile(less).unwrap();
                assert_eq!((less.call(1, 2), less.call(2, 1)), (1, 0));
            });
        }
    )*};
}

bool_to_int_is_one_or_zero!(
    to_u8 u8, to_u16 u16, to_u32 u32, to_u64 u64, to_i8 i8, to_i32 i32, to_i64 i64
);

/// The trues counted by adding each as a `u64`.
#[test]
fn trues_count_by_adding() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun1("evens", |ctx, n: Var<u64>| {
            let count = ctx.var(0u64);
            let i = ctx.var(0u64);
            ctx.while_loop(lt(i, n), move |ctx| {
                let even = eq(i % 2u64, 0u64);
                ctx.store(count, count + bool_to_int::<u64, _>(even));
                ctx.store(i, i + 1u64);
            });
            count
        });
        let f = compiler.compile(f).unwrap();
        assert_eq!(f.call(9), 5);
    });
}
