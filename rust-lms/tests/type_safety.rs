//! Tests to verify compile-time type safety guarantees

#![deny(unsafe_code)]

use rust_lms::prelude::*;

mod common;
use common::for_each_backend;

#[test]
fn test_homogeneous_operations() {
    for_each_backend(|compiler| {
        let x = Const::<i64>::new(5);
        let y = Const::<i64>::new(10);

        // These should all work - same types
        let _expr1 = add(x, y);
        let _expr2 = sub(x, y);
        let _expr3 = mul(x, y);
        let _expr4 = div(x, y);

        // Compile to verify it's valid
        let compiled = compiler.compile(add(x, y)).expect("compilation failed");
        assert_eq!(compiled.run(), 15);
    });
}

#[test]
fn test_heterogeneous_operations() {
    for_each_backend(|compiler| {
        let x = Const::<i64>::new(5);
        let y = Const::<i64>::new(10);

        // Comparisons change type to Bool
        let comparison = lt(x, y); // 5 < 10 = true

        // Verify comparison works
        let compiled = compiler.compile(comparison).expect("compilation failed");
        assert!(compiled.run());
    });
}

#[test]
fn test_bool_comparison() {
    // Comparisons produce bool. To combine two booleans we use control
    // flow (`if_then_else`) rather than arithmetic — booleans are no longer
    // a `Num` so `eq(bool, bool)` is intentionally rejected at compile time.
    for_each_backend(|compiler| {
        let x = Const::<i64>::new(5);
        let y = Const::<i64>::new(10);

        // `lt` produces bool; `if_then_else` then yields an i64.
        let expr = if_then_else(lt(x, y), Const::<i64>::new(1), Const::<i64>::new(0));

        let compiled = compiler.compile(expr).expect("compilation failed");
        assert_eq!(compiled.run(), 1); // 5 < 10 → true → 1
    });
}

#[test]
fn test_varref_is_copy() {
    fn assert_copy<T: Copy>() {}

    assert_copy::<Var<SRef<i64>>>();

    for_each_backend(|mut compiler| {
        // Use x multiple times - no clone needed!
        let f = compiler.fun1("f", |_ctx, x: Var<i64>| {
            // x used 4 times in one expression
            add(add(x, x), add(x, x))
        });

        let expr = call1(f, Const::<i64>::new(5));
        let compiled = compiler.compile(expr).expect("compilation failed");
        assert_eq!(compiled.run(), 20); // 5 + 5 + 5 + 5 = 20
    });
}

#[test]
fn test_const_is_copy() {
    for_each_backend(|compiler| {
        let c = Const::<i64>::new(42);

        // Use c multiple times
        let _expr1 = add(c, c);
        let _expr2 = mul(c, c);
        let _expr3 = add(c, Const::new(1));

        let compiled = compiler.compile(add(c, c)).expect("compilation failed");
        assert_eq!(compiled.run(), 84);
    });
}

#[test]
fn test_nested_expressions() {
    for_each_backend(|mut compiler| {
        // Build (x + 3) * (10 - x) where x = 2
        // = (2 + 3) * (10 - 2) = 5 * 8 = 40
        let f = compiler.fun1("f", |_ctx, x: Var<i64>| {
            let a = Const::<i64>::new(3);
            let b = Const::<i64>::new(10);
            let left = add(x, a);
            let right = sub(b, x);
            mul(left, right)
        });

        let expr = call1(f, Const::<i64>::new(2));
        let compiled = compiler.compile(expr).expect("compilation failed");
        assert_eq!(compiled.run(), 40);
    });
}

#[test]
fn test_multiple_types_i64() {
    for_each_backend(|compiler| {
        let expr = add(Const::<i64>::new(10), Const::new(20));
        let compiled = compiler.compile(expr).expect("compilation failed");
        assert_eq!(compiled.run(), 30);
    });
}

#[test]
fn test_multiple_types_u64() {
    for_each_backend(|compiler| {
        let expr = mul(Const::<u64>::new(10), Const::new(20));
        let compiled = compiler.compile(expr).expect("compilation failed");
        assert_eq!(compiled.run(), 200);
    });
}

#[test]
fn test_multiple_types_f64() {
    for_each_backend(|compiler| {
        let expr = div(Const::<f64>::new(10.0), Const::new(4.0));
        let compiled = compiler.compile(expr).expect("compilation failed");
        assert!((compiled.run() - 2.5).abs() < 0.0001);
    });
}

#[test]
fn test_boxing() {
    let c = Const::<i64>::new(42);
    let _boxed: Box<dyn DynStaged<i64>> = c.boxed();

    // Can box operations too
    let expr = add(c, Const::new(5));
    let _boxed_expr: Box<dyn DynStaged<i64>> = expr.boxed();
}

#[test]
fn test_function_reuse() {
    for_each_backend(|mut compiler| {
        // Define a function and call it multiple times
        let double = compiler.fun1("double", |_ctx, x: Var<i64>| add(x, x));

        // Call double twice with different arguments and add results
        // double(3) + double(4) = 6 + 8 = 14
        let expr = add(
            call1(double, Const::<i64>::new(3)),
            call1(double, Const::<i64>::new(4)),
        );

        let compiled = compiler.compile(expr).expect("compilation failed");
        assert_eq!(compiled.run(), 14);
    });
}

#[test]
fn null_pointer_branch_is_typed_on_every_backend() {
    for_each_backend(|mut compiler| {
        let function = compiler.fun0("null_pointer_branch", |ctx| {
            match_opt_ref(
                ctx,
                opt_ref_none::<i64>(),
                |_ctx, _reference| Const::<i64>::new(1),
                Const::<i64>::new(2),
            )
        });
        let compiled = compiler.compile(function).expect("compilation failed");
        assert_eq!(compiled.as_fn().call(), 2);
    });
}

// The following tests are compile-fail tests - they should NOT compile
// Uncomment them to verify that type errors are caught at compile time

// #[test]
// fn test_type_mismatch_fails() {
//     let compiler = Compiler::new();
//     let x = Const::<i64>::new(5);
//     let comparison = lt(x, Const::new(10));
//
//     // This should fail: can't add i64 and bool
//     let _bad = add(x, comparison);
// }

// #[test]
// fn test_mixed_numeric_types_fails() {
//     let compiler = Compiler::new();
//     let i64_val = Const::<i64>::new(5);
//     let f64_val = Const::<f64>::new(3.14);
//
//     // This should fail: can't add i64 and f64
//     let _bad = add(i64_val, f64_val);
// }

/// A baked host pointer must be aligned for its pointee: a staged pointer always is. The
/// address is known at stage 0, so a misaligned one is refused while staging.
#[test]
#[should_panic(expected = "is not aligned for its pointee")]
fn a_misaligned_baked_pointer_panics_while_staging() {
    let words = [0u64; 2];
    let odd = words.as_ptr().cast::<u8>().wrapping_add(1).cast::<u64>();
    let _ = const_ptr::<u64>(odd);
}

#[test]
fn an_aligned_baked_pointer_is_accepted() {
    let words = [0u64; 2];
    let _ = const_ptr::<u64>(words.as_ptr().wrapping_add(1));
    let _ = const_ptr::<u64>(std::ptr::null());
}

// A `Var` is defined only in the scope that binds it. Read after a branch that did not
// run, its backend variable would be zero, so an escaped `Var<SRef<_>>` would be a null
// reference. Using one outside its scope panics while compiling instead.

fn compile_escape(stage: impl Fn(&Ctx, Var<bool>, Var<SRef<i64>>) -> Var<SRef<i64>>) {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("escape", |ctx, flag: Var<bool>, r: Var<SRef<i64>>| {
            load_ref(stage(ctx, flag, r))
        });
        let _ = compiler.compile(f);
    });
}

#[test]
#[should_panic(expected = "is used outside the scope that defines it")]
fn a_var_escaping_a_branch_panics() {
    compile_escape(|ctx, flag, r| {
        let mut stash = None;
        ctx.if_then(flag, |ctx| stash = Some(ctx.bind(r)));
        stash.unwrap()
    });
}

#[test]
#[should_panic(expected = "is used outside the scope that defines it")]
fn a_var_escaping_a_loop_body_panics() {
    compile_escape(|ctx, flag, r| {
        let mut stash = None;
        ctx.while_loop(flag, |ctx| {
            stash = Some(ctx.bind(r));
            ctx.break_loop();
        });
        stash.unwrap()
    });
}

#[test]
#[should_panic(expected = "is used outside the scope that defines it")]
fn a_var_escaping_a_block_panics() {
    compile_escape(|ctx, flag, r| {
        let mut stash = None;
        ctx.block(|ctx, out| {
            ctx.exit_if(flag, out);
            stash = Some(ctx.bind(r));
        });
        stash.unwrap()
    });
}

#[test]
fn a_var_bound_before_a_branch_is_read_after_it() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("in_scope", |ctx, flag: Var<bool>, r: Var<SRef<i64>>| {
            let bound = ctx.bind(r);
            let out = ctx.var(0i64);
            ctx.if_then(flag, |ctx| ctx.store(out, 1i64));
            out + load_ref(bound)
        });
        let compiled = compiler.compile(f).expect("compile failed");
        assert_eq!(compiled.call(true, &7), 8);
        assert_eq!(compiled.call(false, &7), 7);
    });
}
