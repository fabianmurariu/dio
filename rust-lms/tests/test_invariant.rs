//! `Ctx::invariant`: loads of memory nothing writes may be removed when unused, merged
//! when repeated, and hoisted out of loops. Cranelift only: `Compiled::sizes` is empty
//! for LLVM, which keeps such loads plain.

use rust_lms::{compiler::JitBackend, prelude::*};

/// The optimised instruction count of function `name`.
fn size<T: StagedType>(compiled: &rust_lms::func::Compiled<T>, name: &str) -> usize {
    compiled
        .sizes()
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, size)| *size)
        .expect("the function was compiled")
}

/// `arr[0] + arr[0]`, plus a read of `arr[1]` nothing uses, with every read invariant
/// or not; and its size.
fn reads(invariant: bool) -> (i64, usize) {
    let mut compiler = Compiler::new().with_backend(JitBackend::Cranelift);
    let f = compiler.fun1("reads", move |ctx, arr: Var<SRef<Slice<i64>>>| {
        arr.with_indices(ctx, |ctx, arr| {
            let out = ctx.var(0i64);
            arr.check(ctx, 0u64, |ctx, first| {
                arr.check(ctx, 1u64, |ctx, second| {
                    let read = |ctx: &Ctx| {
                        let a = ctx.bind(arr.get(first));
                        let b = ctx.bind(arr.get(first));
                        let _unused = ctx.bind(arr.get(second));
                        ctx.bind(a + b)
                    };
                    let sum = if invariant {
                        // SAFETY: `arr` is never written, and the test passes a slice of
                        // length 2, so both reads are valid above the checks too.
                        unsafe { ctx.invariant(read) }
                    } else {
                        read(ctx)
                    };
                    ctx.store(out, sum);
                });
            });
            out
        })
    });
    let compiled = compiler.compile(f).expect("compilation failed");
    let data = [21i64, 5];
    (compiled.as_fn().call(&data[..]), size(&compiled, "reads"))
}

#[test]
fn invariant_reads_are_merged_and_unused_ones_removed() {
    let (plain, plain_size) = reads(false);
    let (invariant, invariant_size) = reads(true);
    assert_eq!((plain, invariant), (42, 42));
    // Three loads become one; unoptimised, with readable text kept, they stay three.
    if !rust_lms::compiler::debug_ir_source_on() {
        assert!(
            invariant_size + 2 <= plain_size,
            "invariant {invariant_size} vs plain {plain_size} instructions"
        );
    }
}

/// The sum of `arr[0]` over `0..n`, the read inside the loop.
fn hoisted(invariant: bool) -> i64 {
    let mut compiler = Compiler::new().with_backend(JitBackend::Cranelift);
    let f = compiler.fun2(
        "sum",
        move |ctx, arr: Var<SRef<Slice<i64>>>, n: Var<u64>| {
            arr.with_indices(ctx, |ctx, arr| {
                let total = ctx.var(0i64);
                arr.check(ctx, 0u64, |ctx, first| {
                    let sum = range(0u64, n).fold(ctx, 0i64, move |ctx, acc, _| {
                        let read = |ctx: &Ctx| ctx.bind(arr.get(first));
                        // SAFETY: `arr` is never written and has an element 0.
                        let x = if invariant {
                            unsafe { ctx.invariant(read) }
                        } else {
                            read(ctx)
                        };
                        acc + x
                    });
                    ctx.store(total, sum);
                });
                total
            })
        },
    );
    let compiled = compiler.compile(f).expect("compilation failed");
    compiled.as_fn().call(&[3i64][..], 4u64)
}

#[test]
fn invariant_reads_in_loops_compute_the_same() {
    assert_eq!(hoisted(false), 12);
    assert_eq!(hoisted(true), 12);
}

#[rust_lms_derive::extern_fn]
#[unsafe(no_mangle)]
pub extern "C" fn ext_invariant_add(x: i64, y: i64) -> i64 {
    x + y
}

/// `acc = add(acc, i)` over `0..n`, the extern call staged inside an `invariant` scope.
/// The scope covers reads of memory nothing writes; the call's result comes back
/// through a stack slot it writes each time, which must stay a plain load.
#[test]
fn calls_inside_invariant_scopes_read_their_own_results() {
    let mut compiler = Compiler::new().with_backend(JitBackend::Cranelift);
    let add = compiler.extern_fn::<ExtInvariantAddExtern>();
    let f = compiler.fun1("calls", move |ctx, n: Var<u64>| {
        range(0u64, n).fold(ctx, 0i64, move |ctx, acc, i| {
            let i = ctx.bind(int_cast::<i64, u64, _>(i));
            // SAFETY: nothing in the scope reads memory the kernel writes; the call's
            // own result slot is rust-lms's.
            unsafe { ctx.invariant(|ctx| ctx.bind(call_extern2(add, acc, i))) }
        })
    });
    let compiled = compiler.compile(f).expect("compilation failed");
    assert_eq!(compiled.as_fn().call(10u64), 45);
}
