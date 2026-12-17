//! `at` and `range`: Rust's `xs[i]` and `&xs[start..end]`. In bounds they read the
//! element or cut the sub-slice; out of bounds they stop the program (a trap), as Rust's
//! indexing panics. A trap ends the process, so a failing case runs in a child: the test
//! runs itself again with `TRAP_CASE` and `TRAP_BACKEND` set.

#![deny(unsafe_code)]

use rust_lms::{compiler::JitBackend, func::FunType2, func::FunType3, prelude::*};

mod common;
use common::for_each_backend;

type Xs = Var<SRef<Slice<i64>>>;

/// `xs[i]`.
fn at(mut compiler: Compiler) -> Compiled<FunType2<SRef<Slice<i64>>, u64, i64>> {
    let f = compiler.fun2("at", |_ctx, xs: Xs, i: Var<u64>| xs.at(i));
    compiler.compile(f).expect("compile")
}

/// The sum of `xs[start..end]`.
fn range_sum(mut compiler: Compiler) -> Compiled<FunType3<SRef<Slice<i64>>, u64, u64, i64>> {
    let f = compiler.fun3(
        "range_sum",
        |ctx, xs: Xs, start: Var<u64>, end: Var<u64>| xs.range(start, end).staged_iter().sum(ctx),
    );
    compiler.compile(f).expect("compile")
}

const DATA: [i64; 5] = [10, 20, 30, 40, 50];

#[test]
fn at_reads_an_index_in_bounds() {
    for_each_backend(|compiler| {
        let k = at(compiler);
        for (i, x) in DATA.iter().enumerate() {
            assert_eq!(k.call(&DATA[..], i as u64), *x);
        }
    });
}

#[test]
fn range_cuts_a_slice_that_iterates_to_its_own_end() {
    for_each_backend(|compiler| {
        let k = range_sum(compiler);
        assert_eq!(k.call(&DATA[..], 1, 4), 90);
        assert_eq!(k.call(&DATA[..], 0, 5), 150);
        assert_eq!(k.call(&DATA[..], 5, 5), 0); // empty, at the end
        assert_eq!(k.call(&DATA[..], 2, 2), 0); // empty, inside
    });
}

#[test]
fn a_range_of_a_unique_slice_stays_writable() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun1("fill_middle", |ctx, xs: Var<SRefMut<Slice<i64>>>| {
            xs.range(1u64, 3u64).fill(ctx, 7i64);
            Const::<()>::new(())
        });
        let k = compiler.compile(f).expect("compile");
        let mut data = DATA;
        k.call(&mut data[..]);
        assert_eq!(data, [10, 7, 7, 40, 50]);
    });
}

fn backends() -> Vec<(&'static str, JitBackend)> {
    vec![
        ("cranelift", JitBackend::Cranelift),
        #[cfg(feature = "llvm")]
        ("llvm", JitBackend::Llvm),
    ]
}

/// The out-of-bounds calls, each of which must stop the program.
const CASES: &[&str] = &["at_len", "at_far", "range_past_end", "range_reversed"];

fn run_case(case: &str, backend: JitBackend) {
    let compiler = || Compiler::new().with_backend(backend);
    match case {
        "at_len" => drop(at(compiler()).call(&DATA[..], 5)),
        "at_far" => drop(at(compiler()).call(&DATA[..], u64::MAX)),
        "range_past_end" => drop(range_sum(compiler()).call(&DATA[..], 2, 6)),
        "range_reversed" => drop(range_sum(compiler()).call(&DATA[..], 3, 2)),
        other => panic!("unknown case {other}"),
    }
}

#[test]
fn out_of_bounds_stops_the_program() {
    if let (Ok(case), Ok(name)) = (std::env::var("TRAP_CASE"), std::env::var("TRAP_BACKEND")) {
        // The child: the call must not return.
        let backend = backends().into_iter().find(|(n, _)| *n == name).unwrap().1;
        run_case(&case, backend);
        std::process::exit(0); // reached only if the check did not stop the program
    }
    for (name, _) in backends() {
        for case in CASES {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "out_of_bounds_stops_the_program", "--nocapture"])
                .env("TRAP_CASE", case)
                .env("TRAP_BACKEND", name)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .unwrap();
            assert!(
                !status.success(),
                "{case} on {name} did not stop the program"
            );
        }
    }
}
