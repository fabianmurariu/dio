//! A [`Jit`] shared between threads: compiles at once on several threads while kernels
//! compiled earlier run on others; handles stay in their compile; nine parameters.

#![deny(unsafe_code)]

use rust_lms::prelude::*;
use rust_lms_derive::extern_fn;
use std::{
    sync::{Arc, Barrier, Mutex},
    thread,
};

#[extern_fn]
pub fn jit_twice(x: i64) -> i64 {
    x * 2
}

/// A `Jit` for each backend in this build.
fn jits() -> Vec<Jit> {
    vec![
        Jit::new(JitBackend::Cranelift),
        #[cfg(feature = "llvm")]
        Jit::new(JitBackend::Llvm),
    ]
}

/// `2x·k + c`, the doubling through an extern, compiled from `jit`.
fn affine(jit: &Jit, k: i64, c: i64) -> CompiledFn<FunType1<i64, i64>> {
    let mut compiler = jit.compiler();
    let twice = compiler.extern_fn::<JitTwiceExtern>();
    let f = compiler.fun1("affine", move |_ctx, x: Var<i64>| {
        add(mul(call_extern1(twice, x), k), c)
    });
    compiler.compile(f).expect("compiles").as_fn()
}

#[test]
fn a_jit_is_shared_between_threads() {
    fn send_sync_static<T: Send + Sync + 'static>() {}
    send_sync_static::<Jit>();
}

/// Four threads compile from one `Jit` at once; after each compile a thread calls every
/// kernel compiled so far, by any thread, while the others go on compiling. The last
/// owner of each kernel is a worker thread.
#[test]
fn compiles_on_threads_while_earlier_kernels_run() {
    const THREADS: i64 = 4;
    const KERNELS: i64 = 12;
    for jit in jits() {
        let jit = Arc::new(jit);
        let kernels = Arc::new(Mutex::new(Vec::new()));
        let start = Arc::new(Barrier::new(THREADS as usize));
        let workers: Vec<_> = (0..THREADS)
            .map(|t| {
                let (jit, kernels, start) = (jit.clone(), kernels.clone(), start.clone());
                thread::spawn(move || {
                    start.wait();
                    for i in 0..KERNELS {
                        let (k, c) = (t * KERNELS + i, t - i);
                        let kernel = affine(&jit, k, c);
                        kernels.lock().unwrap().push((k, c, kernel));
                        let compiled = kernels.lock().unwrap().clone();
                        for (k, c, kernel) in compiled {
                            assert_eq!(kernel.call(5), 10 * k + c);
                        }
                    }
                })
            })
            .collect();
        drop(kernels);
        for worker in workers {
            worker.join().expect("worker");
        }
    }
}

#[test]
#[should_panic(expected = "function handle")]
fn a_function_from_another_compile_is_refused() {
    let jit = Jit::new(JitBackend::Cranelift);
    let mut first = jit.compiler();
    let f = first.fun1("f", |_ctx, x: Var<i64>| add(x, 1i64));
    let mut second = jit.compiler();
    // `f` is the first function of its compile, as `g` is of this one: unbranded, the
    // call would resolve to `g` itself.
    let g = second.fun1("g", move |_ctx, x: Var<i64>| call1(f, x));
    let _ = second.compile(g);
}

#[test]
#[should_panic(expected = "extern handle")]
fn an_extern_from_another_compile_is_refused() {
    let jit = Jit::new(JitBackend::Cranelift);
    let twice = jit.compiler().extern_fn::<JitTwiceExtern>();
    let mut compiler = jit.compiler();
    let g = compiler.fun1("g", move |_ctx, x: Var<i64>| call_extern1(twice, x));
    let _ = compiler.compile(g);
}

#[test]
fn nine_parameters() {
    for jit in jits() {
        let mut compiler = jit.compiler();
        let f = compiler.fun9(
            "weighted",
            |_ctx,
             a: Var<i64>,
             b: Var<i64>,
             c: Var<i64>,
             d: Var<i64>,
             e: Var<u8>,
             f: Var<i64>,
             g: Var<i64>,
             h: Var<i64>,
             i: Var<i64>| {
                let e = int_cast::<i64, u8, _>(e);
                let low = add(add(add(a, mul(b, 2i64)), mul(c, 3i64)), mul(d, 4i64));
                let high = add(
                    add(add(mul(e, 5i64), mul(f, 6i64)), mul(g, 7i64)),
                    mul(h, 8i64),
                );
                add(add(low, high), mul(i, 9i64))
            },
        );
        let weighted = compiler.compile(f).expect("compiles").as_fn();
        assert_eq!(weighted.call(1, 1, 1, 1, 1, 1, 1, 1, 1), 45);
        assert_eq!(weighted.call(9, 8, 7, 6, 5, 4, 3, 2, 1), 165);
    }
}

/// The process's Mach port count (`top`) and resident memory in KiB (`ps`).
#[cfg(all(feature = "llvm", target_os = "macos"))]
fn ports_and_resident() -> (u64, u64) {
    use std::process::Command;
    let pid = std::process::id().to_string();
    let run = |cmd: &str, args: &[&str]| {
        let out = Command::new(cmd).args(args).output().expect(cmd);
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let top = run("top", &["-l", "1", "-pid", &pid, "-stats", "pid,ports"]);
    let line = (top.lines().rev())
        .find(|line| line.trim_start().starts_with(&pid))
        .expect("top lists the process");
    let digits = |s: &str| s.trim_matches(|c: char| !c.is_ascii_digit()).parse::<u64>();
    let ports = digits(line.split_whitespace().nth(1).expect("ports")).expect("ports");
    let resident = digits(&run("ps", &["-o", "rss=", "-p", &pid])).expect("rss");
    (ports, resident)
}

/// Two threads compile 600 LLVM kernels each, calling an extern (what leaked a thread
/// port per compile before contexts went single-threaded), past two replacements of each
/// thread's MLIR context. Ports and memory are sampled after a warm-up and at the end,
/// with every thread still alive: the port count stays flat, memory within a bound.
#[cfg(all(feature = "llvm", target_os = "macos"))]
#[test]
fn thousands_of_compiles_leak_no_ports() {
    const THREADS: usize = 2;
    const WARM_UP: i64 = 64;
    const COMPILES: i64 = 600;
    let jit = Arc::new(Jit::new(JitBackend::Llvm));
    let sync = Arc::new(Barrier::new(THREADS + 1));
    let workers: Vec<_> = (0..THREADS as i64)
        .map(|t| {
            let (jit, sync) = (jit.clone(), sync.clone());
            thread::spawn(move || {
                let compile = |i| assert_eq!(affine(&jit, i, t).call(3), 6 * i + t);
                (0..WARM_UP).for_each(compile);
                sync.wait(); // sampled
                sync.wait();
                (0..COMPILES).for_each(compile);
                sync.wait(); // sampled
                sync.wait();
            })
        })
        .collect();
    sync.wait();
    let (ports, resident) = ports_and_resident();
    sync.wait();
    sync.wait();
    let (ports_after, resident_after) = ports_and_resident();
    sync.wait();
    for worker in workers {
        worker.join().expect("worker");
    }
    eprintln!("ports {ports} -> {ports_after}, resident {resident} -> {resident_after} KiB");
    assert!(ports_after <= ports + 4, "ports {ports} -> {ports_after}");
    assert!(
        resident_after <= resident + 96 * 1024,
        "resident {resident} -> {resident_after} KiB"
    );
}
