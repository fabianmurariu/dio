//! `assert`: a check the program must pass. It continues when the condition holds, and
//! stops (a trap) when it does not, on every backend. A trap ends the process, so the
//! failing case runs in a child: the test runs itself again with `TRAP_BACKEND` set.

#![deny(unsafe_code)]

use rust_lms::{compiler::JitBackend, prelude::*};

mod common;
use common::for_each_backend;

/// `x * 2`, provided `x < 10`.
fn small_double(mut compiler: Compiler) -> Compiled<rust_lms::func::FunType1<u64, u64>> {
    let f = compiler.fun1("small_double", |ctx, x: Var<u64>| {
        ctx.emit(assert(lt(x, 10u64), "x is small"));
        mul(x, 2u64)
    });
    compiler.compile(f).expect("compile")
}

#[test]
fn a_check_that_holds_lets_the_program_continue() {
    for_each_backend(|compiler| {
        let k = small_double(compiler);
        assert_eq!(k.call(4), 8);
        assert_eq!(k.call(9), 18);
    });
}

fn backends() -> Vec<(&'static str, JitBackend)> {
    vec![
        ("cranelift", JitBackend::Cranelift),
        #[cfg(feature = "llvm")]
        ("llvm", JitBackend::Llvm),
    ]
}

#[test]
fn a_check_that_fails_stops_the_program() {
    if let Ok(name) = std::env::var("TRAP_BACKEND") {
        // The child: this call must not return.
        let backend = backends().into_iter().find(|(n, _)| *n == name).unwrap().1;
        let k = small_double(Compiler::new().with_backend(backend));
        let _ = k.call(10);
        std::process::exit(0); // reached only if the check did not stop the program
    }
    for (name, _) in backends() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "a_check_that_fails_stops_the_program",
                "--nocapture",
            ])
            .env("TRAP_BACKEND", name)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(
            !status.success(),
            "{name}: a failed check let the program continue"
        );
    }
}
