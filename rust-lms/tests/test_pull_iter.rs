//! The pull protocol (docs/pull_iter.md): `zip` and `chain` over any iterators —
//! extern streams included — plus `take`/`skip`, and resource safety: every
//! extern handle opened by a pipeline is dropped exactly once, on every exit.

use std::cell::Cell;

use rust_lms::prelude::*;
use rust_lms_derive::extern_fn;

mod common;
use common::for_each_backend;

// =============================================================================
// An extern "graph" whose iterators count how many are alive
// =============================================================================

pub struct Graph {
    nodes: Vec<u64>,
    other: Vec<u64>,
    adj: Vec<Vec<u64>>,
    opened: Cell<u64>,
    live: Cell<i64>,
}

fn graph(nodes: &[u64], other: &[u64]) -> Graph {
    Graph {
        nodes: nodes.to_vec(),
        other: other.to_vec(),
        adj: Vec::new(),
        opened: Cell::new(0),
        live: Cell::new(0),
    }
}

/// A node iterator that reports its own drop back to the graph.
struct Counted<'g> {
    inner: std::iter::Copied<std::slice::Iter<'g, u64>>,
    live: &'g Cell<i64>,
}

impl Iterator for Counted<'_> {
    type Item = u64;
    fn next(&mut self) -> Option<u64> {
        self.inner.next()
    }
}

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.live.set(self.live.get() - 1);
    }
}

fn open_counted<'g>(g: &'g Graph, items: &'g [u64]) -> *mut () {
    g.opened.set(g.opened.get() + 1);
    g.live.set(g.live.get() + 1);
    let it = Counted {
        inner: items.iter().copied(),
        live: &g.live,
    };
    // SAFETY: the generated traversal transfers this handle to the matching
    // `DynIter<u64>` next/drop exactly once, within the kernel call that `g`
    // outlives.
    unsafe { box_dyn_iter(it).into_raw() }
}

#[extern_fn]
#[unsafe(no_mangle)]
pub extern "C" fn pull_graph_nodes(g: &Graph) -> *mut () {
    open_counted(g, &g.nodes)
}

#[extern_fn]
#[unsafe(no_mangle)]
pub extern "C" fn pull_graph_other(g: &Graph) -> *mut () {
    open_counted(g, &g.other)
}

/// Neighbours of node `n` (an adjacency list per node).
#[extern_fn]
#[unsafe(no_mangle)]
pub extern "C" fn pull_graph_nbrs(g: &Graph, n: u64) -> *mut () {
    open_counted(g, &g.adj[n as usize])
}

fn adj_graph(nodes: &[u64], adj: &[&[u64]]) -> Graph {
    let mut g = graph(nodes, &[]);
    g.adj = adj.iter().map(|l| l.to_vec()).collect();
    g
}

type G = SRef<Opaque<Graph>>;
type S = SRef<Slice<u64>>;

/// Every opened handle was dropped (and none twice).
fn assert_all_dropped(g: &Graph, opened: u64) {
    assert_eq!(g.opened.get(), opened, "handles opened");
    assert_eq!(g.live.get(), 0, "handles still alive after the kernel");
}

// =============================================================================
// zip
// =============================================================================

#[test]
fn zip_extern_with_slice() {
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun2("dot", move |ctx, g: Var<G>, w: Var<S>| {
            // SAFETY: a fresh `DynIter<u64>` handle from the producer.
            unsafe { it.iter(call_extern1(nodes, g)) }
                .zip(w)
                .map(|_, p| p.first() * p.second())
                .sum(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();

        let g = graph(&[1, 2, 3], &[]);
        assert_eq!(f.call(&g, &[10u64, 20, 30][..]), 140);
        assert_all_dropped(&g, 1);

        // Stops at the shorter side, whichever it is.
        let g = graph(&[1, 2, 3], &[]);
        assert_eq!(f.call(&g, &[10u64][..]), 10);
        assert_all_dropped(&g, 1);
        let g = graph(&[1], &[]);
        assert_eq!(f.call(&g, &[10u64, 20, 30][..]), 10);
        assert_all_dropped(&g, 1);
    });
}

#[test]
fn zip_slice_with_extern_three_arg_consumer() {
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun2("weighted", move |ctx, g: Var<G>, w: Var<S>| {
            let acc = ctx.var(0u64);
            // SAFETY: a fresh `DynIter<u64>` handle from the producer.
            let nodes = unsafe { it.iter(call_extern1(nodes, g)) };
            w.staged_iter().zip(nodes).for_each(ctx, move |ctx, pair| {
                let wi = ctx.bind(pair.first());
                let n = ctx.bind(pair.second());
                ctx.store(acc, acc * 100u64 + wi * n);
            });
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        let g = graph(&[1, 2, 3], &[]);
        assert_eq!(f.call(&g, &[5u64, 6][..]), 512);
        assert_all_dropped(&g, 1);
    });
}

#[test]
fn zip_extern_with_extern() {
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let other = compiler.extern_fn::<PullGraphOtherExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun1("pairs", move |ctx, g: Var<G>| {
            // SAFETY: fresh `DynIter<u64>` handles from the producers.
            let (a, b) = unsafe {
                (
                    it.iter(call_extern1(nodes, g)),
                    it.iter(call_extern1(other, g)),
                )
            };
            // Count pairs where the two streams agree.
            a.zip(b).count_if(ctx, |_, p| eq(p.first(), p.second()))
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        let g = graph(&[1, 2, 3, 4, 5], &[1, 0, 3, 4]);
        assert_eq!(f.call(&g), 3);
        assert_all_dropped(&g, 2);
    });
}

#[test]
fn zip_filtered_with_indexed() {
    // A filtered stream is not indexed, so this is the pull plan: the filter
    // skips on the left while the right advances once per pair.
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("evens_by_pos", |ctx, a: Var<S>, b: Var<S>| {
            let acc = ctx.var(0u64);
            a.staged_iter()
                .filter(|_, x| eq(rem(x, 2u64), 0u64))
                .zip(b)
                .for_each(ctx, move |ctx, pair| {
                    let x = ctx.bind(pair.first());
                    let y = ctx.bind(pair.second());
                    ctx.store(acc, acc * 100u64 + x * y);
                });
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        // evens of a: 2, 4, 6 ; b: 1, 2 → 2*1, 4*2
        assert_eq!(f.call(&[1u64, 2, 3, 4, 5, 6][..], &[1u64, 2][..]), 208);
    });
}

#[test]
fn zip_of_i64_range_and_slice_is_indexed() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun1("signed", |ctx, s: Var<SRef<Slice<i64>>>| {
            range(-2i64, 10i64)
                .zip(s)
                .map(|_, p| p.first() * p.second())
                .sum(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        // (-2)*1 + (-1)*1 + 0*1 + 1*1 = -2
        assert_eq!(f.call(&[1i64, 1, 1, 1][..]), -2);
        assert_eq!(f.call(&[][..]), 0);
    });
}

#[test]
fn zip_of_mapped_slices() {
    // `map` keeps random access, so this is the shared-counter plan (it did not
    // compile before the pull redesign).
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("mapped", |ctx, a: Var<S>, b: Var<S>| {
            a.staged_iter()
                .map(|_, x| x + 1u64)
                .zip(b.staged_iter().map(|_, y| y * 2u64))
                .map(|_, p| p.first() * p.second())
                .sum(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        // (1+1)*(3*2) + (2+1)*(4*2) = 12 + 24
        assert_eq!(f.call(&[1u64, 2][..], &[3u64, 4, 5][..]), 36);
    });
}

// =============================================================================
// chain
// =============================================================================

#[test]
fn chain_of_slices_preserves_order() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("digits", |ctx, a: Var<S>, b: Var<S>| {
            let acc = ctx.var(0u64);
            a.staged_iter().chain(b).for_each(ctx, move |ctx, x| {
                ctx.store(acc, acc * 10u64 + x);
            });
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        assert_eq!(f.call(&[1u64, 2][..], &[3u64, 4, 5][..]), 12345);
        assert_eq!(f.call(&[][..], &[7u64][..]), 7);
        assert_eq!(f.call(&[8u64][..], &[][..]), 8);
        assert_eq!(f.call(&[][..], &[][..]), 0);
    });
}

#[test]
fn chain_extern_then_slice() {
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun2("mem_then_disk", move |ctx, g: Var<G>, disk: Var<S>| {
            // SAFETY: a fresh `DynIter<u64>` handle from the producer.
            unsafe { it.iter(call_extern1(nodes, g)) }
                .chain(disk)
                .enumerate()
                .map(|_, p| p.first() * p.second())
                .sum(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        let g = graph(&[5, 6], &[]);
        // 0*5 + 1*6 + 2*7 + 3*8
        assert_eq!(f.call(&g, &[7u64, 8][..]), 44);
        assert_all_dropped(&g, 1);
    });
}

#[test]
fn take_while_after_chain_stops_everything() {
    // A downstream `take_while` failing in the *first* half must end the whole
    // chain — the second half must not run (the push-model `break_loop` bug).
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("tw", |ctx, a: Var<S>, b: Var<S>| {
            a.staged_iter()
                .chain(b)
                .take_while(|x| lt(x, 10u64))
                .sum(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        assert_eq!(f.call(&[1u64, 2, 10, 3][..], &[5u64, 6][..]), 3);
        assert_eq!(f.call(&[1u64, 2][..], &[5u64, 60, 6][..]), 8);
    });
}

#[test]
fn take_while_inside_chain_moves_on() {
    // `a.take_while(p).chain(b)`: `a` ends at its first failure, then `b` runs.
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("tw_inner", |ctx, a: Var<S>, b: Var<S>| {
            a.staged_iter()
                .take_while(|x| lt(x, 10u64))
                .chain(b)
                .sum(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        assert_eq!(f.call(&[1u64, 2, 10, 3][..], &[5u64][..]), 8);
    });
}

#[test]
fn early_exit_in_first_half_drops_both_handles() {
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let other = compiler.extern_fn::<PullGraphOtherExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun2("any_big", move |ctx, g: Var<G>, t: Var<u64>| {
            // SAFETY: fresh `DynIter<u64>` handles from the producers.
            let (a, b) = unsafe {
                (
                    it.iter(call_extern1(nodes, g)),
                    it.iter(call_extern1(other, g)),
                )
            };
            a.chain(b).any(ctx, move |_, x| gt(x, t))
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();

        let g = graph(&[1, 50, 2], &[3, 4]);
        assert!(f.call(&g, 10)); // found in the first half
        assert_all_dropped(&g, 2);

        let g = graph(&[1, 2], &[3, 40]);
        assert!(f.call(&g, 10)); // found in the second half
        assert_all_dropped(&g, 2);

        let g = graph(&[1, 2], &[3, 4]);
        assert!(!f.call(&g, 10)); // exhausted
        assert_all_dropped(&g, 2);
    });
}

// =============================================================================
// take / skip
// =============================================================================

#[test]
fn take_and_skip_on_a_slice() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun3("window", |ctx, s: Var<S>, k: Var<u64>, n: Var<u64>| {
            s.staged_iter().skip(k).take(n).sum(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        let s = [1u64, 2, 3, 4, 5];
        assert_eq!(f.call(&s[..], 1, 3), 9);
        assert_eq!(f.call(&s[..], 0, 0), 0);
        assert_eq!(f.call(&s[..], 4, 10), 5);
        assert_eq!(f.call(&s[..], 9, 2), 0);
    });
}

#[test]
fn take_and_skip_on_an_extern_stream() {
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun1("mid", move |ctx, g: Var<G>| {
            let acc = ctx.var(0u64);
            // SAFETY: a fresh `DynIter<u64>` handle from the producer.
            unsafe { it.iter(call_extern1(nodes, g)) }
                .skip(1u64)
                .take(2u64)
                .for_each(ctx, move |ctx, x| ctx.store(acc, acc * 10u64 + x));
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        let g = graph(&[1, 2, 3, 4], &[]);
        assert_eq!(f.call(&g), 23);
        assert_all_dropped(&g, 1);
    });
}

#[test]
fn skip_and_take_keep_the_shared_counter_in_zip() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("shifted", |ctx, a: Var<S>, b: Var<S>| {
            let acc = ctx.var(0u64);
            a.staged_iter()
                .skip(1u64)
                .zip(b.staged_iter().take(2u64))
                .for_each(ctx, move |ctx, pair| {
                    let x = ctx.bind(pair.first());
                    let y = ctx.bind(pair.second());
                    ctx.store(acc, acc * 100u64 + x * y);
                });
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        // a[1..] = 2, 3, 4 ; b.take(2) = 5, 6 → 10, 18
        assert_eq!(f.call(&[1u64, 2, 3, 4][..], &[5u64, 6, 7][..]), 1018);
    });
}

// =============================================================================
// rev on an empty range (length used to wrap)
// =============================================================================

#[test]
fn rev_of_an_empty_range_is_empty() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("rev_count", |ctx, a: Var<u64>, b: Var<u64>| {
            range(a, b).rev().count(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        assert_eq!(f.call(2, 5), 3);
        assert_eq!(f.call(5, 3), 0);
    });
}

// =============================================================================
// flat_map
// =============================================================================

#[test]
fn flat_map_consumed_as_nested_loops() {
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let nbrs = compiler.extern_fn::<PullGraphNbrsExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun1("nbr_sum", move |ctx, g: Var<G>| {
            // SAFETY: fresh `DynIter<u64>` handles from the producers.
            unsafe { it.iter(call_extern1(nodes, g)) }
                .flat_map(move |_, n| unsafe { it.iter(call_extern2(nbrs, g, n)) })
                .sum(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        let g = adj_graph(&[0, 1, 2], &[&[1, 2], &[], &[10]]);
        assert_eq!(f.call(&g), 13);
        assert_all_dropped(&g, 4); // the node list + three neighbour lists
    });
}

#[test]
fn flat_map_early_exit_leaves_the_whole_traversal() {
    // `position` breaks from inside the inner loop: the break must end the
    // outer loop too (not just the current list), and release the open lists.
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let nbrs = compiler.extern_fn::<PullGraphNbrsExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun2("find", move |ctx, g: Var<G>, t: Var<u64>| {
            // SAFETY: fresh `DynIter<u64>` handles from the producers.
            unsafe { it.iter(call_extern1(nodes, g)) }
                .flat_map(move |_, n| unsafe { it.iter(call_extern2(nbrs, g, n)) })
                .position(ctx, move |_, x| eq(x, t))
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();

        let adj: &[&[u64]] = &[&[5, 6], &[], &[7, 8], &[9]];
        let g = adj_graph(&[0, 1, 2, 3], adj);
        assert_eq!(f.call(&g, 8), 3); // in the third list: lists 0 and 2 opened, 1 too
        assert_all_dropped(&g, 4); // node list + lists 0, 1, 2 — list 3 never opened

        let g = adj_graph(&[0, 1, 2, 3], adj);
        assert_eq!(f.call(&g, 5), 0);
        assert_all_dropped(&g, 2);

        let g = adj_graph(&[0, 1, 2, 3], adj);
        assert_eq!(f.call(&g, 42), 5); // not found: the total count
        assert_all_dropped(&g, 5);
    });
}

#[test]
fn flat_map_pulled_by_zip() {
    // Zipped, the flat_map is a state machine; the zip ends with an inner list
    // still open, which the close must release.
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let nbrs = compiler.extern_fn::<PullGraphNbrsExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun2("zip_flat", move |ctx, g: Var<G>, w: Var<S>| {
            let acc = ctx.var(0u64);
            // SAFETY: fresh `DynIter<u64>` handles from the producers.
            unsafe { it.iter(call_extern1(nodes, g)) }
                .flat_map(move |_, n| unsafe { it.iter(call_extern2(nbrs, g, n)) })
                .zip(w)
                .for_each(ctx, move |ctx, pair| {
                    let x = ctx.bind(pair.first());
                    let y = ctx.bind(pair.second());
                    ctx.store(acc, acc * 100u64 + x * y);
                });
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();

        let adj: &[&[u64]] = &[&[1, 2], &[], &[3, 4]];
        let g = adj_graph(&[0, 1, 2], adj);
        // flattened: 1 2 3 4 ; w: 10 1 1 → 10, 2, 3 (list 2 left open)
        assert_eq!(f.call(&g, &[10u64, 1, 1][..]), 100203);
        assert_all_dropped(&g, 4);

        let g = adj_graph(&[0, 1, 2], adj);
        // w longer than the flattened stream: the flat_map is exhausted.
        assert_eq!(f.call(&g, &[1u64, 1, 1, 1, 1][..]), 1020304);
        assert_all_dropped(&g, 4);
    });
}

#[test]
fn flat_map_pulled_by_chain_and_take() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("tri_then", |ctx, n: Var<u64>, tail: Var<S>| {
            let acc = ctx.var(0u64);
            range(0u64, n)
                .flat_map(|_, i| range(0u64, i))
                .chain(tail)
                .take(7u64)
                .for_each(ctx, move |ctx, x| ctx.store(acc, acc * 10u64 + x + 1u64));
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        // n = 4: [], [0], [0 1], [0 1 2] → 0 0 1 0 1 2, then 7 7 → take 7
        // (digits are x + 1, so zeros show)
        assert_eq!(f.call(4, &[7u64, 7][..]), 1121238);
        assert_eq!(f.call(0, &[7u64][..]), 8);
    });
}

#[test]
fn flat_map_counts_triangles_of_ranges() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun1("tri", |ctx, n: Var<u64>| {
            range(0u64, n).flat_map(|_, i| range(0u64, i)).count(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        assert_eq!(f.call(0), 0);
        assert_eq!(f.call(5), 10);
    });
}

// =============================================================================
// merge_by / merge
// =============================================================================

#[test]
fn merge_two_sorted_slices() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("merge", |ctx, a: Var<S>, b: Var<S>| {
            let acc = ctx.var(0u64);
            a.staged_iter()
                .merge(b)
                .for_each(ctx, move |ctx, x| ctx.store(acc, acc * 10u64 + x));
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        assert_eq!(f.call(&[1u64, 4, 6][..], &[2u64, 3, 7, 8][..]), 1234678);
        assert_eq!(f.call(&[][..], &[2u64, 3][..]), 23);
        assert_eq!(f.call(&[5u64][..], &[][..]), 5);
        assert_eq!(f.call(&[][..], &[][..]), 0);
    });
}

#[test]
fn merge_by_is_stable() {
    // Keys `x / 10`, tags `x % 10`: 1 for the left stream, 2 for the right.
    // Equal keys must come out left first.
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("stable", |ctx, a: Var<S>, b: Var<S>| {
            let acc = ctx.var(0u64);
            a.staged_iter()
                .map(|_, x| x * 10u64 + 1u64)
                .merge_by(b.staged_iter().map(|_, x| x * 10u64 + 2u64), |x, y| {
                    le(div(x, 10u64), div(y, 10u64))
                })
                .for_each(ctx, move |ctx, x| {
                    ctx.store(acc, acc * 10u64 + rem(x, 10u64))
                });
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        // a: 1 2 2 ; b: 2 3 → keys 1 2 2 2 3, tags 1 1 1 2 2
        assert_eq!(f.call(&[1u64, 2, 2][..], &[2u64, 3][..]), 11122);
    });
}

#[test]
fn merge_extern_with_slice_and_stop_early() {
    // Memory layer (extern) merged with a disk layer (slice) by time; a
    // downstream `take_while` stops mid-merge and both sides are released.
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun3(
            "window",
            move |ctx, g: Var<G>, disk: Var<S>, t1: Var<u64>| {
                let acc = ctx.var(0u64);
                // SAFETY: a fresh `DynIter<u64>` handle from the producer.
                unsafe { it.iter(call_extern1(nodes, g)) }
                    .merge(disk)
                    .take_while(move |t| lt(t, t1))
                    .for_each(ctx, move |ctx, x| ctx.store(acc, acc * 10u64 + x));
                acc
            },
        );
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();

        let g = graph(&[1, 4, 8], &[]);
        assert_eq!(f.call(&g, &[2u64, 5, 6, 9][..], 7), 12456);
        assert_all_dropped(&g, 1);

        let g = graph(&[1, 4, 8], &[]);
        assert_eq!(f.call(&g, &[2u64][..], 100), 1248);
        assert_all_dropped(&g, 1);
    });
}

#[test]
fn kmerge_of_extern_streams_releases_every_part() {
    // Two extern parts; a downstream `take_while` stops mid-merge, and both handles are
    // released, as when the merge runs to the end.
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun2("kmerge", move |ctx, g: Var<G>, t1: Var<u64>| {
            let acc = ctx.var(0u64);
            let parts = (0..2)
                .map(|_| {
                    let handle = ctx.bind(call_extern1(nodes, g));
                    // SAFETY: a fresh `DynIter<u64>` handle from the producer.
                    unsafe { it.iter(handle) }
                })
                .collect();
            kmerge_by(parts, |_, x| x)
                .take_while(move |t| lt(t, t1))
                .for_each(ctx, move |ctx, x| ctx.store(acc, acc * 10u64 + x));
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();

        let g = graph(&[1, 4, 8], &[]);
        assert_eq!(f.call(&g, 5), 1144);
        assert_all_dropped(&g, 2);

        let g = graph(&[1, 4, 8], &[]);
        assert_eq!(f.call(&g, 100), 114488);
        assert_all_dropped(&g, 2);
    });
}

#[test]
fn three_way_merge() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun3("merge3", |ctx, a: Var<S>, b: Var<S>, c: Var<S>| {
            let acc = ctx.var(0u64);
            a.staged_iter()
                .merge(b)
                .merge(c)
                .for_each(ctx, move |ctx, x| ctx.store(acc, acc * 10u64 + x));
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        assert_eq!(
            f.call(&[1u64, 5][..], &[2u64, 6][..], &[3u64, 4, 7][..]),
            1234567
        );
    });
}

#[test]
fn three_level_flat_map_early_exit() {
    // Two-hop paths: the re-raised break must cross both levels, and every
    // list opened on the way must be released.
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let nbrs = compiler.extern_fn::<PullGraphNbrsExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun2("two_hop_find", move |ctx, g: Var<G>, t: Var<u64>| {
            // SAFETY: fresh `DynIter<u64>` handles from the producers.
            let (pos, found) = unsafe { it.iter(call_extern1(nodes, g)) }
                .flat_map(move |_, n| unsafe { it.iter(call_extern2(nbrs, g, n)) })
                .flat_map(move |_, m| unsafe { it.iter(call_extern2(nbrs, g, m)) })
                .enumerate()
                .find_map(ctx, move |_, p| eq(p.second(), t).then_some(p.first()));
            select(found, pos, 99u64)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();

        // 0 → {1, 2}; 1 → {2}; 2 → {0}. Two-hop from 0: 1→2, 2→0 ; from 1: 2→0.
        let adj: &[&[u64]] = &[&[1, 2], &[2], &[0]];
        let g = adj_graph(&[0, 1], adj);
        assert_eq!(f.call(&g, 0), 1); // second two-hop element
        // nodes, nbrs(0), nbrs(1), nbrs(2) — the search stops inside nbrs(2).
        assert_all_dropped(&g, 4);
        let g = adj_graph(&[0, 1], adj);
        assert_eq!(f.call(&g, 7), 99);
        // Exhausted: nodes, nbrs(0), nbrs(1), nbrs(2), then nbrs(1), nbrs(2).
        assert_all_dropped(&g, 6);
    });
}

// =============================================================================
// intersect_by / intersect
// =============================================================================

#[test]
fn intersect_two_sorted_slices() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("common", |ctx, a: Var<S>, b: Var<S>| {
            a.staged_iter()
                .intersect(b)
                .fold(ctx, 0u64, |_, acc, x| acc * 10u64 + x)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        assert_eq!(
            f.call(&[1u64, 3, 4, 6, 8][..], &[2u64, 3, 6, 7, 8, 9][..]),
            368
        );
        assert_eq!(f.call(&[1u64, 2][..], &[3u64, 4][..]), 0);
        assert_eq!(f.call(&[][..], &[3u64][..]), 0);
        // Multiset: each match is used once.
        assert_eq!(f.call(&[1u64, 1, 2][..], &[1u64, 2, 2][..]), 12);
        assert_eq!(f.call(&[5u64, 5][..], &[5u64, 5, 5][..]), 55);
    });
}

#[test]
fn intersect_by_a_descending_order() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun2("common_desc", |ctx, a: Var<S>, b: Var<S>| {
            a.staged_iter()
                .intersect_by(b, gt)
                .fold(ctx, 0u64, |_, acc, x| acc * 10u64 + x)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        assert_eq!(f.call(&[9u64, 7, 4, 1][..], &[8u64, 7, 4, 2][..]), 74);
    });
}

#[test]
fn intersect_extern_with_slice_releases_the_handle() {
    // The slice runs out first: the extern side is left mid-stream.
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun2("mem_disk", move |ctx, g: Var<G>, disk: Var<S>| {
            // SAFETY: a fresh `DynIter<u64>` handle from the producer.
            unsafe { it.iter(call_extern1(nodes, g)) }
                .intersect(disk)
                .count(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();
        let g = graph(&[1, 2, 3, 5, 8, 13], &[]);
        assert_eq!(f.call(&g, &[2u64, 3, 4][..]), 2);
        assert_all_dropped(&g, 1);
    });
}

#[test]
fn triangle_count_by_intersecting_adjacency_lists() {
    // For each edge u < v, count the w > v adjacent to both: every triangle
    // u < v < w is counted exactly once. All lists are extern iterators.
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let nbrs = compiler.extern_fn::<PullGraphNbrsExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun1("triangles", move |ctx, g: Var<G>| {
            let acc = ctx.var(0u64);
            // SAFETY: fresh `DynIter<u64>` handles from the producers.
            unsafe { it.iter(call_extern1(nodes, g)) }.for_each(ctx, move |ctx, u| {
                unsafe { it.iter(call_extern2(nbrs, g, u)) }
                    .filter(move |_, v| gt(v, u))
                    .for_each(ctx, move |ctx, v| {
                        let c = unsafe { it.iter(call_extern2(nbrs, g, u)) }
                            .intersect(unsafe { it.iter(call_extern2(nbrs, g, v)) })
                            .count_if(ctx, move |_, w| gt(w, v));
                        ctx.store(acc, acc + c);
                    });
            });
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();

        // K4 has 4 triangles.
        let k4: &[&[u64]] = &[&[1, 2, 3], &[0, 2, 3], &[0, 1, 3], &[0, 1, 2]];
        let g = adj_graph(&[0, 1, 2, 3], k4);
        assert_eq!(f.call(&g), 4);
        assert_eq!(g.live.get(), 0, "every adjacency list released");

        // A square with one diagonal (0-2): triangles 0-1-2 and 0-2-3.
        let sq: &[&[u64]] = &[&[1, 2, 3], &[0, 2], &[0, 1, 3], &[0, 2]];
        let g = adj_graph(&[0, 1, 2, 3], sq);
        assert_eq!(f.call(&g), 2);
        assert_eq!(g.live.get(), 0, "every adjacency list released");
    });
}

// =============================================================================
// A close is idempotent
// =============================================================================
//
// `open`, `next` and `close` are public so that iterators can be written outside the
// crate, so nothing stops a caller emitting a close twice, or inside the loop. Either
// must free the iterator once and leave a cursor that yields nothing more, never a
// double free or a `next` on a freed iterator.

#[test]
fn an_opaque_close_frees_once_and_ends_the_iteration() {
    for_each_backend(|mut compiler| {
        let nodes = compiler.extern_fn::<PullGraphNodesExtern>();
        let it = compiler.opaque_iter_fns::<DynIter<u64>>();
        let f = compiler.fun1("close_in_loop", move |ctx, g: Var<G>| {
            let acc = ctx.var(0u64);
            // SAFETY: a fresh `DynIter<u64>` handle from the producer.
            let cursor = unsafe { it.iter(call_extern1(nodes, g)) }.open(ctx);
            ctx.iterate(move |ctx, done| {
                let (x, close) = cursor.next(ctx, done);
                ctx.store(acc, acc * 10u64 + x);
                close.close(ctx);
                close.close(ctx); // again: a Close is Copy
            });
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();

        let g = graph(&[1, 2, 3], &[]);
        assert_eq!(f.call(&g), 1);
        assert_all_dropped(&g, 1);
    });
}

/// A node iterator for a reused slot that reports its drop back to the graph.
///
/// # Safety
///
/// `slot` is the traversal's reserved slot, and `g` outlives the kernel call.
#[extern_fn]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emplace_graph_nodes(g: &Graph, slot: *mut ()) {
    g.opened.set(g.opened.get() + 1);
    g.live.set(g.live.get() + 1);
    let it = Counted {
        inner: g.nodes.iter().copied(),
        live: &g.live,
    };
    // SAFETY: `slot` is the traversal's reserved slot; `g` outlives the kernel call.
    unsafe { emplace_iter(slot as *mut OpaqueIterSlot<u64>, it) }
}

struct GraphNodesK;
unsafe impl ReusedOpaqueIterKind for GraphNodesK {
    type Item = u64;
    type Init = EmplaceGraphNodesExtern;
}

#[test]
fn a_reused_slot_close_frees_once_and_ends_the_iteration() {
    for_each_backend(|mut compiler| {
        let nodes = compiler.reused_opaque_iter_fns::<GraphNodesK>();
        let f = compiler.fun1("slot_close_in_loop", move |ctx, g: Var<G>| {
            let acc = ctx.var(0u64);
            let cursor = nodes.iter1(g).open(ctx);
            ctx.iterate(move |ctx, done| {
                let (x, close) = cursor.next(ctx, done);
                ctx.store(acc, acc * 10u64 + x);
                close.close(ctx);
                close.close(ctx); // again: a Close is Copy
            });
            acc
        });
        let compiled = compiler.compile(f).expect("compile");
        let f = compiled.as_fn();

        let g = graph(&[1, 2, 3], &[]);
        assert_eq!(f.call(&g), 1);
        assert_all_dropped(&g, 1);
    });
}
