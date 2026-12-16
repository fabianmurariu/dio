//! Concept 2: opaque external iterators driven from staged code.
//!
//! Stands in for a graph library (e.g. raphtory): `graph_iter_nodes(&Graph)`
//! returns an `OwnedIter<u64>`, and the staged iterator drives it via `next`/`drop`
//! (storage-pointer loop) or, for an `OwnedExactIter`, `len`/`next_value` (counted
//! loop, one-call `count`).

use rust_lms::prelude::*;
use rust_lms_derive::extern_fn;

mod common;
use common::{for_each_backend, with_backends};

pub struct Graph {
    nodes: Vec<u64>,
}

pub struct SliceGraph {
    rows: Vec<Vec<i64>>,
}

/// Producer: an iterator over a copy of the node ids, which it owns.
#[extern_fn]
#[unsafe(no_mangle)]
pub extern "C" fn graph_iter_nodes(g: &Graph) -> OwnedIter<u64> {
    OwnedIter::new(g.nodes.clone().into_iter())
}

/// The same, knowing its length.
#[extern_fn]
#[unsafe(no_mangle)]
pub extern "C" fn graph_iter_nodes_exact(g: &Graph) -> OwnedExactIter<u64> {
    OwnedExactIter::new(g.nodes.clone().into_iter())
}

#[extern_fn]
#[unsafe(no_mangle)]
pub extern "C" fn graph_iter_slices(g: &SliceGraph) -> OwnedIter<RawSlice<i64>> {
    let rows = g.rows.iter().map(|row| FatSlice::from_slice(row));
    // SAFETY: the kernels below only read `g`, which outlives their call.
    unsafe { OwnedIter::borrowing(rows) }
}

fn graph(nodes: Vec<u64>) -> Graph {
    Graph { nodes }
}

#[test]
fn plain_count_via_next_drop() {
    for_each_backend(|mut compiler| {
        let producer = compiler.extern_fn::<GraphIterNodesExtern>();
        let nodes = compiler.opaque_iter_fns::<OwnedIter<u64>>();

        // fn(&Graph) -> u64 : drive the external iterator and count it.
        let f = compiler.fun1("count_nodes", move |ctx, g: Var<SRef<Opaque<Graph>>>| {
            nodes.iter1(producer, g).count(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let kernel = compiled.as_fn();

        let g = graph(vec![10, 20, 30, 40, 50]);
        assert_eq!(kernel.call(&g), 5);
        assert_eq!(kernel.call(&graph(vec![])), 0);
    });
}

#[test]
fn plain_sum_and_filter() {
    for_each_backend(|mut compiler| {
        let producer = compiler.extern_fn::<GraphIterNodesExtern>();
        let nodes = compiler.opaque_iter_fns::<OwnedIter<u64>>();

        // Sum the node ids > 2, branchlessly.
        let f = compiler.fun1("sum_big", move |ctx, g: Var<SRef<Opaque<Graph>>>| {
            nodes.iter1(producer, g).filter(|_, x| lt(2u64, x)).sum(ctx)
        });
        let compiled = compiler.compile(f).expect("compile");
        let kernel = compiled.as_fn();

        let g = graph(vec![1, 2, 3, 4, 5]);
        assert_eq!(kernel.call(&g), 3 + 4 + 5);
    });
}

#[test]
fn exact_size_count_is_o1_and_sum_works() {
    with_backends(|make| {
        let mut compiler = make();
        let producer = compiler.extern_fn::<GraphIterNodesExactExtern>();
        let nodes = compiler.exact_opaque_iter_fns::<OwnedExactIter<u64>>();

        // count(): O(1), just len(it).
        let count_fn = compiler.fun1("count_exact", move |ctx, g: Var<SRef<Opaque<Graph>>>| {
            nodes.iter1(producer, g).count(ctx)
        });
        let compiled = compiler.compile(count_fn).expect("compile");
        let count = compiled.as_fn();
        assert_eq!(count.call(&graph(vec![7, 8, 9])), 3);

        // sum() over the counted loop (len + next_value).
        let mut compiler = make();
        let producer = compiler.extern_fn::<GraphIterNodesExactExtern>();
        let nodes = compiler.exact_opaque_iter_fns::<OwnedExactIter<u64>>();
        let sum_fn = compiler.fun1("sum_exact", move |ctx, g: Var<SRef<Opaque<Graph>>>| {
            nodes.iter1(producer, g).sum(ctx)
        });
        let compiled = compiler.compile(sum_fn).expect("compile");
        let sum = compiled.as_fn();
        assert_eq!(sum.call(&graph(vec![10, 20, 30, 40])), 100);
    });
}

#[test]
fn opaque_iterator_supports_fat_slice_items() {
    for_each_backend(|mut compiler| {
        let producer = compiler.extern_fn::<GraphIterSlicesExtern>();
        let rows = compiler.opaque_iter_fns::<OwnedIter<RawSlice<i64>>>();
        let total_len = compiler.fun1(
            "total_row_len",
            move |ctx, graph: Var<SRef<Opaque<SliceGraph>>>| {
                let total = ctx.var(0u64);
                rows.iter1(producer, graph).for_each(ctx, move |ctx, row| {
                    ctx.store(total, total + row.len());
                });
                total
            },
        );

        let graph = SliceGraph {
            rows: vec![vec![1], vec![2, 3, 4], vec![]],
        };
        assert_eq!(compiler.compile(total_len).unwrap().call(&graph), 4);
    });
}
