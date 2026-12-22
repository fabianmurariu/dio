//! The float functions `sqrt`, `ln`, `exp` and `powf`, and `abs` of the signed numbers:
//! each bit for bit Rust's method of that name, on every backend.

#![deny(unsafe_code)]

mod common;

use common::{for_each_backend, with_backends};
use proptest::{prelude::*, test_runner::TestRunner};
use rust_lms::prelude::*;

fn run_cases<S: Strategy>(strategy: S, test: impl Fn(S::Value) -> Result<(), TestCaseError>) {
    TestRunner::new(ProptestConfig::with_cases(512))
        .run(&strategy, test)
        .unwrap();
}

/// Any `f64`, with the edges drawn often.
fn f64s() -> impl Strategy<Value = f64> {
    prop_oneof![
        any::<f64>(),
        -10.0..10.0f64,
        Just(0.0),
        Just(-0.0),
        Just(1.0),
        Just(-1.0),
        Just(f64::INFINITY),
        Just(f64::NEG_INFINITY),
        Just(f64::NAN),
        Just(f64::MIN_POSITIVE),
    ]
}

fn f32s() -> impl Strategy<Value = f32> {
    prop_oneof![
        any::<f32>(),
        -10.0..10.0f32,
        Just(0.0),
        Just(-0.0),
        Just(f32::INFINITY),
        Just(f32::NAN),
    ]
}

/// Whether two floats are the same bits, any NaN matching any other.
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

macro_rules! float_functions_match_rust {
    ($test:ident $ty:ty, $values:expr) => {
        #[test]
        fn $test() {
            with_backends(|make| {
                let unary = |name, f: fn(Var<$ty>) -> FloatOrAbs<$ty>| {
                    let mut compiler = make();
                    let fun = compiler.fun1(name, move |_ctx, x: Var<$ty>| f(x));
                    compiler.compile(fun).unwrap()
                };
                let sqrt_ = unary("sqrt", |x| Box::new(sqrt(x)));
                let ln_ = unary("ln", |x| Box::new(ln(x)));
                let exp_ = unary("exp", |x| Box::new(exp(x)));
                let abs_ = unary("abs", |x| Box::new(abs(x)));
                let mut compiler = make();
                let powf_ = compiler.fun2("powf", |_ctx, x: Var<$ty>, y: Var<$ty>| powf(x, y));
                let powf_ = compiler.compile(powf_).unwrap();
                run_cases(($values, $values), |(x, y)| {
                    for (name, got, want) in [
                        ("sqrt", sqrt_.call(x), x.sqrt()),
                        ("ln", ln_.call(x), x.ln()),
                        ("exp", exp_.call(x), x.exp()),
                        ("abs", abs_.call(x), x.abs()),
                        ("powf", powf_.call(x, y), x.powf(y)),
                    ] {
                        let (a, b) = (f64::from(got), f64::from(want));
                        prop_assert!(same(a, b), "{name}({x}, {y}): {got} vs {want}");
                    }
                    Ok(())
                });
            });
        }
    };
}

/// A float function or `abs`, boxed so one closure type builds each.
type FloatOrAbs<T> = Box<dyn DynStaged<T>>;

float_functions_match_rust!(f64_functions_match_rust f64, f64s());
float_functions_match_rust!(f32_functions_match_rust f32, f32s());

/// A call in a loop, and several in one kernel: the import is shared.
#[test]
fn functions_compose_in_a_loop() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun1("sum", |ctx, n: Var<i64>| {
            let sum = ctx.var(0f64);
            let i = ctx.var(0i64);
            ctx.while_loop(lt(i, n), move |ctx| {
                let x = ctx.bind(int_to_float::<f64, i64, _>(i));
                ctx.store(sum, sum + ln(exp(x)) + powf(sqrt(x), 2f64));
                ctx.store(i, i + 1i64);
            });
            sum
        });
        let f = compiler.compile(f).unwrap();
        let want: f64 = (0..10)
            .map(|i| i as f64)
            .fold(0.0, |sum, x| sum + x.exp().ln() + x.sqrt().powf(2.0));
        assert!(same(f.call(10), want), "{} vs {want}", f.call(10));
    });
}

macro_rules! int_abs_matches_wrapping_abs {
    ($($test:ident $ty:ty),*) => {$(
        #[test]
        fn $test() {
            for_each_backend(|mut compiler| {
                let f = compiler.fun1("abs", |_ctx, x: Var<$ty>| abs(x));
                let f = compiler.compile(f).unwrap();
                let edges = prop_oneof![any::<$ty>(), Just(<$ty>::MIN), Just(<$ty>::MAX), Just(0)];
                run_cases(edges, |x| {
                    prop_assert_eq!(f.call(x), x.wrapping_abs());
                    Ok(())
                });
            });
        }
    )*};
}

int_abs_matches_wrapping_abs!(i8_abs i8, i16_abs i16, i32_abs i32, i64_abs i64);
