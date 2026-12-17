//! Reused-storage nested iterators: `for n in nodes { for dst in neighbours(n) }`
//! with one slot reserved per level (the hand-rolled mini-vtable), so the inner
//! iterator is reconstructed in place each time — no per-set allocation.
//!
//! A counting global allocator proves the JIT'd nested traversal performs *zero*
//! heap allocations (the slice/range iterators fit the inline budget).

#![allow(clippy::missing_safety_doc)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering},
};

use rust_lms::prelude::*;
use rust_lms_derive::extern_fn;

mod common;
use common::for_each_backend;

// --- counting allocator (this is an integration test = its own binary) ---
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
struct Counting;
// SAFETY: forwards to `System`, adding only a count.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: the caller's contract is `System`'s.
        unsafe {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            System.alloc(l)
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` came from `alloc`, that is from `System`.
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static GA: Counting = Counting;

/// A trivial adjacency-list "graph", opaque to staged code.
pub struct Nums {
    adj: Vec<Vec<u64>>,
}

/// Outer producer: node ids `0..len`. `Range<u64>` (16 B) → lives inline.
#[extern_fn]
pub fn nums_nodes(g: &Nums, slot: &mut SlotInit<u64>) {
    slot.emplace(0u64..g.adj.len() as u64);
}

/// Inner producer: neighbours of `n`. `Copied<slice::Iter<u64>>` (16 B) → inline.
#[extern_fn]
pub fn nums_neighbours(g: &Nums, n: u64, slot: &mut SlotInit<u64>) {
    // SAFETY: the kernel only reads `g`, which outlives its call.
    unsafe { slot.emplace_borrowed(g.adj[n as usize].iter().copied()) };
}

struct NodesK;
impl ReusedOpaqueIterKind for NodesK {
    type Item = u64;
    type Init = NumsNodesExtern;
}

struct NeighK;
impl ReusedOpaqueIterKind for NeighK {
    type Item = u64;
    type Init = NumsNeighboursExtern;
}

#[test]
fn nested_traversal_sums_neighbours_with_zero_allocation() {
    for_each_backend(|mut compiler| {
        let nodes = compiler.reused_opaque_iter_fns::<NodesK>();
        let neigh = compiler.reused_opaque_iter_fns::<NeighK>();

        // sum over all nodes of (sum of that node's neighbour ids)
        let f = compiler.fun1("sum_neighbours", move |ctx, g: Var<SRef<Opaque<Nums>>>| {
            let total = ctx.var(0u64);
            nodes.iter1(g).for_each(ctx, move |ctx, n| {
                neigh.iter2(g, n).for_each(ctx, move |ctx, dst| {
                    ctx.store(total, add(total, dst));
                });
            });
            total
        });
        let compiled = compiler.compile(f).expect("compile");
        let kernel = compiled.as_fn();

        let g = Nums {
            adj: vec![vec![1, 2, 3], vec![4], vec![5, 6], vec![]],
        };
        let expected: u64 = g.adj.iter().flatten().copied().sum(); // 1+2+3+4+5+6

        // Measure allocations *during* the JIT'd nested traversal only.
        let before = ALLOCS.load(Ordering::Relaxed);
        let got = kernel.call(&g);
        let allocs = ALLOCS.load(Ordering::Relaxed) - before;

        assert_eq!(got, expected, "nested traversal produced the wrong sum");
        assert_eq!(
            allocs, 0,
            "nested traversal allocated {allocs} times (expected 0 — iterators live in the reused slots)"
        );
    });
}

/// Emplaces only for even `n`: on odd ones the slot is left empty.
#[extern_fn]
pub fn nums_even_neighbours(g: &Nums, n: u64, slot: &mut SlotInit<u64>) {
    if n.is_multiple_of(2) {
        // SAFETY: the kernel only reads `g`, which outlives its call.
        unsafe { slot.emplace_borrowed(g.adj[n as usize].iter().copied()) };
    }
}

struct EvenNeighK;
impl ReusedOpaqueIterKind for EvenNeighK {
    type Item = u64;
    type Init = NumsEvenNeighboursExtern;
}

/// A producer that emplaces nothing yields no items, even in a slot an earlier
/// traversal filled (the slot is reused for every node).
#[test]
fn an_empty_slot_yields_nothing() {
    for_each_backend(|mut compiler| {
        let nodes = compiler.reused_opaque_iter_fns::<NodesK>();
        let neigh = compiler.reused_opaque_iter_fns::<EvenNeighK>();
        let f = compiler.fun1("sum_even", move |ctx, g: Var<SRef<Opaque<Nums>>>| {
            let total = ctx.var(0u64);
            nodes.iter1(g).for_each(ctx, move |ctx, n| {
                neigh.iter2(g, n).for_each(ctx, move |ctx, dst| {
                    ctx.store(total, add(total, dst));
                });
            });
            total
        });
        let compiled = compiler.compile(f).expect("compile");
        let g = Nums {
            adj: vec![vec![1, 2], vec![40], vec![3], vec![50, 60]],
        };
        assert_eq!(compiled.as_fn().call(&g), 1 + 2 + 3);
    });
}
