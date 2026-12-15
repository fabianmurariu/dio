//! `SVec` round-trips: a JIT kernel pushes into a host-backed vector that *grows*
//! mid-run (reallocating its buffer), and we verify the data survives — proving the
//! control-block handle indirection keeps the baked pointer valid across growth.

use rust_lms::prelude::*;
mod common;
use common::for_each_backend;

#[cfg(test)]
use rust_lms_std::{HostVec, SVec, SvecGrowExtern};

#[test]
#[should_panic(expected = "HostVec does not support zero-sized element types")]
fn zero_sized_elements_are_rejected() {
    let _ = HostVec::<()>::new();
}

/// Push `0,10,20,…` for `i in 0..n` into an `SVec`, forcing several grows
/// (`cap` 0→4→8→16), then check the host reads back every value and the kernel
/// returns the right length.
#[test]
fn push_grows_and_reads_back() {
    for_each_backend(|mut compiler| {
        let mut host = HostVec::<i64>::new();

        let grow = compiler.extern_fn::<SvecGrowExtern>();
        // SAFETY: `host` owns an i64 control block and outlives compilation and
        // every call through `compiled`.
        let mut svec = unsafe { SVec::<i64>::new(host.handle(), grow) };

        let fill = compiler.fun1("fill", move |ctx, n: Var<u64>| {
            range(0u64, n).for_each(ctx, |ctx, i| {
                let v = ctx.bind(mul(int_cast::<i64, u64, _>(i), 10i64));
                svec.push(ctx, v);
            });
            svec.len(ctx)
        });
        let compiled = compiler.compile(fill).expect("compile");

        let len = compiled.call(10);
        assert_eq!(len, 10);
        assert_eq!(host.len(), 10);
        assert_eq!(host.as_slice(), &[0, 10, 20, 30, 40, 50, 60, 70, 80, 90]);
    });
}

/// Push `0..n`, then read them all back with `get` inside the *same* kernel and
/// return their sum — exercises `get` and confirms the data is intact after the
/// grows that happened during the push loop.
#[test]
fn get_after_grow() {
    for_each_backend(|mut compiler| {
        let mut host = HostVec::<i64>::new();

        let grow = compiler.extern_fn::<SvecGrowExtern>();
        // SAFETY: `host` owns an i64 control block and outlives compilation and
        // every call through `compiled`.
        let mut svec = unsafe { SVec::<i64>::new(host.handle(), grow) };

        let sum_fn = compiler.fun1("sum", move |ctx, n: Var<u64>| {
            // push 0..n
            range(0u64, n).for_each(ctx, |ctx, i| {
                let v = ctx.bind(int_cast::<i64, u64, _>(i));
                svec.push(ctx, v);
            });
            // sum via get
            let acc = ctx.var(0i64);
            let count = svec.len(ctx);
            range(0u64, count).for_each(ctx, |ctx, j| {
                // SAFETY: the range bound is `svec.len()`, so `j < len`.
                let e = unsafe { svec.get(ctx, j) };
                ctx.store(acc, add(acc, e));
            });
            acc
        });
        let compiled = compiler.compile(sum_fn).expect("compile");

        // 0+1+…+99 = 4950
        let sum = compiled.call(100);
        assert_eq!(sum, 4950);
        assert_eq!(host.len(), 100);
    });
}

/// An `SVec` of `u64`, and `set` overwriting earlier elements — a second element
/// type plus the mutable path.
#[test]
fn set_overwrites() {
    for_each_backend(|mut compiler| {
        let mut host = HostVec::<u64>::new();

        let grow = compiler.extern_fn::<SvecGrowExtern>();
        // SAFETY: `host` owns a u64 control block and outlives compilation and
        // every call through `compiled`.
        let mut svec = unsafe { SVec::<u64>::new(host.handle(), grow) };

        let build = compiler.fun0("build", move |ctx| {
            // push 5 zeros
            range(0u64, 5u64).for_each(ctx, |ctx, _i| {
                let zero = ctx.var(0u64);
                svec.push(ctx, zero);
            });
            // set[2] = 42, set[4] = 7
            let (two, forty_two) = (ctx.var(2u64), ctx.var(42u64));
            // SAFETY: five initialized elements were pushed above.
            unsafe { svec.set(ctx, two, forty_two) };
            let (four, seven) = (ctx.var(4u64), ctx.var(7u64));
            // SAFETY: five initialized elements were pushed above.
            unsafe { svec.set(ctx, four, seven) };
            svec.len(ctx)
        });
        let compiled = compiler.compile(build).expect("compile");

        let len = compiled.call();
        assert_eq!(len, 5);
        assert_eq!(host.as_slice(), &[0, 0, 42, 0, 7]);
    });
}

// =============================================================================
// Borrow discipline — refactor plan row 7
// =============================================================================
//
// A view of an `SVec` and a `push` through it cannot overlap: growth may move
// the buffer. The rule is enforced by an ordinary Rust borrow — `as_slice`
// borrows the handle, `as_mut_slice` borrows it mutably, `push` takes
// `&mut self` — so violations are *compile* errors, proven by `compile_fail`
// doctests on `SVec::push`.
//
// The two cases worth exercising at runtime are the ones that must *work*.

#[test]
fn shared_views_coexist() {
    let mut host = HostVec::<i64>::new();
    let mut compiler = Compiler::new();
    let grow = compiler.extern_fn::<SvecGrowExtern>();
    // SAFETY: `host` owns the control block and outlives this staging scope.
    let svec = unsafe { SVec::<i64>::new(host.handle(), grow) };

    let f = compiler.fun0("three_views", |ctx| {
        let a = svec.as_slice();
        let b = svec.as_slice();
        let c = a;
        // All three are live at once, like three `&[T]`.
        // `len()` here is `SliceOps::len` — the same method a function-parameter
        // slice uses, reached through the guard's `Deref`.
        let la = ctx.bind_lt(a.len());
        let lb = ctx.bind_lt(b.len());
        let lc = ctx.bind_lt(c.len());
        ctx.bind(add(add(la, lb), lc))
    });
    let compiled = compiler.compile(f).expect("compile");
    assert_eq!(compiled.call(), 0); // three views of an empty vec

    // The shared borrows ended at their last use, so a unique view is available.
    let mut host2 = HostVec::<i64>::new();
    let mut compiler2 = Compiler::new();
    let grow2 = compiler2.extern_fn::<SvecGrowExtern>();
    // SAFETY: `host2` owns the control block and outlives this scope.
    let mut svec2 = unsafe { SVec::<i64>::new(host2.handle(), grow2) };
    let _unique = svec2.as_mut_slice();
}

/// Take a view, finish with it, then grow. Non-lexical lifetimes end the borrow
/// at the view's last use, so this is accepted — the case the original spike
/// wrongly concluded was unreachable (it had made the *view itself* `Staged`,
/// which forced `ctx.bind`'s `'static` bound onto the borrow).
#[test]
fn view_released_then_grow() {
    for_each_backend(|mut compiler| {
        let mut host = HostVec::<i64>::new();
        let grow = compiler.extern_fn::<SvecGrowExtern>();
        // SAFETY: `host` owns the control block and outlives compilation and the call.
        let mut svec = unsafe { SVec::<i64>::new(host.handle(), grow) };

        let f = compiler.fun0("grow_after_view", |ctx| {
            let n = {
                let view = svec.as_slice();
                ctx.bind_lt(view.len())
            }; // borrow ends here
            let v = ctx.bind(add(int_cast::<i64, u64, _>(n), 7i64));
            svec.push(ctx, v); // allowed again
            svec.len(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        assert_eq!(compiled.call(), 1);
        assert_eq!(host.as_slice(), &[7i64]);
    });
}

// =============================================================================
// SVec views join the common slice API — refactor plan row 8
// =============================================================================

/// Sum any trusted `i64` slice. Written once against the capability traits,
/// with no idea where its storage came from.
///
/// Indexes through a branded view: `with_indices` binds the slice and its length
/// once, and each index from `for_each_index` is already known to be in bounds, so
/// `get` emits no check and needs no `unsafe`.
fn total<S>(ctx: &Ctx, s: S) -> Var<i64>
where
    S: LifetimeErased,
    S::ErasedOut: TrustedSliceType<Elem = i64>,
{
    s.with_indices(ctx, |ctx, v| {
        let acc = ctx.var(0i64);
        v.for_each_index(ctx, |ctx, i| ctx.store(acc, add(acc, v.get(i))));
        acc
    })
}

/// The row-8 exit criterion: the *same* helper drives a function parameter and
/// an `SVec` view, unchanged, on every backend.
#[test]
fn one_helper_serves_a_parameter_and_an_svec_view() {
    for_each_backend(|mut compiler| {
        let mut host = HostVec::<i64>::new();
        let grow = compiler.extern_fn::<SvecGrowExtern>();
        // SAFETY: `host` outlives compilation and the call below.
        let mut svec = unsafe { SVec::<i64>::new(host.handle(), grow) };

        let f = compiler.fun1("both", |ctx, arg: Var<SRef<Slice<i64>>>| {
            for k in 1..=3i64 {
                let v = ctx.var(k);
                svec.push(ctx, v);
            }
            let from_param = total(ctx, arg);
            let from_view = {
                let view = svec.as_slice();
                total(ctx, view)
            };
            add(from_param, from_view)
        });

        let compiled = compiler.compile(f).expect("compile");
        // 30 from the parameter, 1+2+3 from the SVec view
        assert_eq!(compiled.call(&[10i64, 20]), 36);
    });
}

/// The unique half: a mutable view reaches the writing ops by the same route,
/// and the host sees the writes.
#[test]
fn mutable_view_writes_through_the_common_api() {
    for_each_backend(|mut compiler| {
        let mut host = HostVec::<i64>::new();
        let grow = compiler.extern_fn::<SvecGrowExtern>();
        // SAFETY: `host` outlives compilation and the call below.
        let mut svec = unsafe { SVec::<i64>::new(host.handle(), grow) };

        let f = compiler.fun0("fill", |ctx| {
            for _ in 0..3 {
                let z = ctx.var(0i64);
                svec.push(ctx, z);
            }

            {
                let view = svec.as_mut_slice();
                view.with_indices(ctx, |ctx, m| {
                    m.check(ctx, 0u64, |ctx, i| ctx.emit(m.set(i, 7i64)));
                    m.check(ctx, 2u64, |ctx, i| ctx.emit(m.set(i, 9i64)));
                    ctx.bind(m.len())
                })
            }
        });

        let compiled = compiler.compile(f).expect("compile");
        assert_eq!(compiled.call(), 3);
        assert_eq!(host.as_slice(), &[7i64, 0, 9]);
    });
}

/// **G10, `SVec` half.** A view iterates through exactly the same
/// `staged_iter` a function parameter uses — no `SVec`-specific iterator.
#[test]
fn svec_view_iterates() {
    for_each_backend(|mut compiler| {
        let mut host = HostVec::<i64>::new();
        let grow = compiler.extern_fn::<SvecGrowExtern>();
        // SAFETY: `host` outlives compilation and the call below.
        let mut svec = unsafe { SVec::<i64>::new(host.handle(), grow) };

        let f = compiler.fun0("sum_view", |ctx| {
            for k in 1..=5i64 {
                let v = ctx.var(k);
                svec.push(ctx, v);
            }
            let view = svec.as_slice();
            view.staged_iter().sum(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        assert_eq!(compiled.call(), 15); // 1+2+3+4+5
    });
}

// =============================================================================
// Binding an SVec slice: when it is safe, and when it goes stale
// =============================================================================
//
// `SVec::as_slice` hands out a *reloading* expression: each use re-reads
// `(ptr, len)` from the control block, so growth between two uses is harmless.
// `ctx.bind` breaks that — it materialises the pair into SSA registers once, at
// one point in the emitted code. A later `svec_grow` reallocs, which frees the
// old block and moves the data, leaving those registers dangling.
//
// The rule is about **emission order**, not source order: a bound slice is good
// until a `push` is emitted after it. Rust's own scoping covers the loop
// back-edge, because a `Var` created inside a `while_loop` body cannot escape
// the closure that made it.

/// The ordinary reason to want an `SVec` slice: fill the vector, then read it
/// back through the common slice API. No growth is emitted after the view is
/// taken, so nothing can go stale.
#[test]
fn slice_of_a_filled_svec_is_the_normal_use() {
    for_each_backend(|mut compiler| {
        let mut host = HostVec::<i64>::new();
        let grow = compiler.extern_fn::<SvecGrowExtern>();
        // SAFETY: `host` outlives compilation and the call below.
        let mut svec = unsafe { SVec::<i64>::new(host.handle(), grow) };

        let f = compiler.fun1("sum_filled", |ctx, n: Var<u64>| {
            range(0u64, n).for_each(ctx, |ctx, i| {
                let v = ctx.bind(int_cast::<i64, u64, _>(i));
                svec.push(ctx, v);
            });
            // All growth is behind us; the view is the natural way to read back.
            let view = svec.as_slice();
            total(ctx, view)
        });

        let compiled = compiler.compile(f).expect("compile");
        assert_eq!(compiled.call(10), 45); // 0+1+…+9
        assert_eq!(host.len(), 10);
    });
}

/// The shape that must stay expressible: **push, then take the slice, then use
/// it — all inside one loop body.**
///
/// In emission order the `push` precedes the bind, and no further `push` is
/// emitted between the bind and its use. The loop's back-edge re-executes the
/// bind before each use, so every iteration observes the buffer as it stands
/// after that iteration's push. A bound slice here is sound.
#[test]
fn push_then_bind_then_use_inside_a_loop() {
    for_each_backend(|mut compiler| {
        let mut host = HostVec::<i64>::new();
        let grow = compiler.extern_fn::<SvecGrowExtern>();
        // SAFETY: `host` outlives compilation and the call below.
        let mut svec = unsafe { SVec::<i64>::new(host.handle(), grow) };

        // Each iteration appends `i`, then reads back the element just written
        // through a freshly bound slice, accumulating the total.
        let f = compiler.fun1("push_then_read", |ctx, n: Var<u64>| {
            let acc = ctx.var(0i64);
            range(0u64, n).for_each(ctx, |ctx, i| {
                let v = ctx.bind(int_cast::<i64, u64, _>(i));
                svec.push(ctx, v);

                let last = {
                    let view = svec.as_slice();
                    view.with_indices(ctx, |ctx, s| {
                        let last = ctx.var(0i64);
                        // The push above makes `len >= 1`: the check always passes.
                        s.check(ctx, sub(s.len(), 1u64), |ctx, at| {
                            ctx.store(last, s.get(at))
                        });
                        last
                    })
                };
                ctx.store(acc, add(acc, last));
            });
            acc
        });

        let compiled = compiler.compile(f).expect("compile");
        // Reads back 0,1,…,9 across ~3 reallocations.
        assert_eq!(compiled.call(10), 45);
        assert_eq!(host.as_slice(), &[0i64, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    });
}

/// The hoisting shape, made sound: `SVecSlice::bind` keeps the vector borrowed,
/// so the descriptor load is lifted out of the following code *and* no growth
/// can be emitted while the snapshot is reachable. Push, bind, use — all inside
/// one loop body — still works, because the borrow ends with the block.
///
/// The two rejected shapes are `compile_fail` doctests on `SVecSlice::bind`.
#[test]
fn bound_slice_hoists_the_descriptor_load_safely() {
    for_each_backend(|mut compiler| {
        let mut host = HostVec::<i64>::new();
        let grow = compiler.extern_fn::<SvecGrowExtern>();
        // SAFETY: `host` outlives compilation and the call below.
        let mut svec = unsafe { SVec::<i64>::new(host.handle(), grow) };

        let f = compiler.fun1("hoist", |ctx, n: Var<u64>| {
            let acc = ctx.var(0i64);
            range(0u64, n).for_each(ctx, |ctx, i| {
                let v = ctx.bind(int_cast::<i64, u64, _>(i));
                svec.push(ctx, v);
                let last = {
                    let view = svec.as_slice();
                    view.with_indices(ctx, |ctx, s| {
                        let idx = ctx.bind(sub(s.len(), 1u64));
                        let last = ctx.var(0i64);
                        // The push above makes `len >= 1`: the check always passes.
                        s.check(ctx, idx, |ctx, at| ctx.store(last, s.get(at)));
                        last
                    })
                };
                ctx.store(acc, add(acc, last));
            });
            acc
        });

        let compiled = compiler.compile(f).expect("compile");
        assert_eq!(compiled.call(10), 45);
        assert_eq!(host.as_slice(), &[0i64, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    });
}
