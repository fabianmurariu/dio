//! Integer division and shifts are defined for every input, identically on every
//! backend: a shift amount is taken modulo the bit width, `MIN % -1` is 0, and a zero
//! divisor (or a signed `MIN / -1`) stops the process. The safe `Div`/`Rem`/`Shl`/`Shr`
//! must never be undefined behaviour, whichever backend lowers them.

#![deny(unsafe_code)]

mod common;

use common::for_each_backend;
use rust_lms::prelude::*;

#[test]
fn shift_amounts_wrap_at_the_bit_width() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("shl", |_ctx, x: Var<u64>, n: Var<u64>| shl(x, n));
        let f = compiler.compile(f).unwrap();
        assert_eq!(f.call(1, 1), 2);
        assert_eq!(f.call(1, 64), 1);
        assert_eq!(f.call(1, 65), 2);
    });
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("ushr", |_ctx, x: Var<u64>, n: Var<u64>| shr(x, n));
        let f = compiler.compile(f).unwrap();
        assert_eq!(f.call(4, 1), 2);
        assert_eq!(f.call(4, 64), 4);
        assert_eq!(f.call(4, 65), 2);
    });
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("sshr", |_ctx, x: Var<i32>, n: Var<i32>| shr(x, n));
        let f = compiler.compile(f).unwrap();
        assert_eq!(f.call(-8, 1), -4);
        assert_eq!(f.call(-8, 32), -8);
        assert_eq!(f.call(-8, 33), -4);
    });
}

#[test]
fn signed_min_rem_minus_one_is_zero() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("srem", |_ctx, a: Var<i64>, b: Var<i64>| rem(a, b));
        let f = compiler.compile(f).unwrap();
        assert_eq!(f.call(i64::MIN, -1), 0);
        assert_eq!(f.call(7, -1), 0);
        assert_eq!(f.call(7, 3), 1);
        assert_eq!(f.call(-7, 3), -1);
    });
}

/// Runs `case` in a child process (this test binary, filtered to `test_name`, with
/// `CHILD` set) and asserts that it did not exit normally. A trap is defined behaviour;
/// it just cannot be observed in-process.
fn assert_aborts(test_name: &str, case: impl FnOnce()) {
    const CHILD: &str = "RUST_LMS_ARITH_CHILD";
    if std::env::var_os(CHILD).is_some() {
        case();
        // Reaching here means the kernel returned: report it as a normal exit.
        std::process::exit(0);
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test_name, "--exact", "--test-threads=1", "--nocapture"])
        .env(CHILD, "1")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .unwrap();
    assert!(
        !status.success(),
        "{test_name}: the kernel returned instead of trapping"
    );
    // A panic (say, a failed compile) exits with a code; a trap or `abort` is a signal.
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert!(
            status.signal().is_some(),
            "{test_name}: the child exited with {status}, not a trap"
        );
    }
}

#[test]
fn division_by_zero_traps() {
    assert_aborts("division_by_zero_traps", || {
        for_each_backend(|mut compiler| {
            let f = compiler.fun2("udiv", |_ctx, a: Var<u64>, b: Var<u64>| div(a, b));
            let f = compiler.compile(f).unwrap();
            std::hint::black_box(f.call(1, 0));
        });
    });
}

#[test]
fn remainder_by_zero_traps() {
    assert_aborts("remainder_by_zero_traps", || {
        for_each_backend(|mut compiler| {
            let f = compiler.fun2("srem", |_ctx, a: Var<i64>, b: Var<i64>| rem(a, b));
            let f = compiler.compile(f).unwrap();
            std::hint::black_box(f.call(1, 0));
        });
    });
}

#[test]
fn signed_min_div_minus_one_traps() {
    assert_aborts("signed_min_div_minus_one_traps", || {
        for_each_backend(|mut compiler| {
            let f = compiler.fun2("sdiv", |_ctx, a: Var<i64>, b: Var<i64>| div(a, b));
            let f = compiler.compile(f).unwrap();
            std::hint::black_box(f.call(i64::MIN, -1));
        });
    });
}

/// Each backend on its own: the child above stops at the first trap, so the LLVM pass
/// would never run if Cranelift traps first.
#[cfg(feature = "llvm")]
#[test]
fn division_by_zero_traps_on_llvm() {
    assert_aborts("division_by_zero_traps_on_llvm", || {
        let mut compiler = Compiler::new().with_backend(JitBackend::Llvm);
        let f = compiler.fun2("udiv", |_ctx, a: Var<u64>, b: Var<u64>| div(a, b));
        let f = compiler.compile(f).unwrap();
        std::hint::black_box(f.call(1, 0));
    });
}

#[cfg(feature = "llvm")]
#[test]
fn signed_min_div_minus_one_traps_on_llvm() {
    assert_aborts("signed_min_div_minus_one_traps_on_llvm", || {
        let mut compiler = Compiler::new().with_backend(JitBackend::Llvm);
        let f = compiler.fun2("sdiv", |_ctx, a: Var<i64>, b: Var<i64>| div(a, b));
        let f = compiler.compile(f).unwrap();
        std::hint::black_box(f.call(i64::MIN, -1));
    });
}

#[cfg(feature = "llvm")]
#[test]
fn remainder_by_zero_traps_on_llvm() {
    assert_aborts("remainder_by_zero_traps_on_llvm", || {
        let mut compiler = Compiler::new().with_backend(JitBackend::Llvm);
        let f = compiler.fun2("srem", |_ctx, a: Var<i64>, b: Var<i64>| rem(a, b));
        let f = compiler.compile(f).unwrap();
        std::hint::black_box(f.call(1, 0));
    });
}
