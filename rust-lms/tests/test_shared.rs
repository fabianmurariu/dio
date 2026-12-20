//! `SharedSlice<T>`: a slice a kernel reads, holding the cart (an `Arc`) it borrows
//! from, so neither the host nor the kernel needs `unsafe` to read it, and the data
//! lives for as long as the descriptor does.
#![deny(unsafe_code)]

use std::sync::Arc;

use rust_lms::prelude::*;

mod common;
use common::for_each_backend;

/// Host data in CSR form, as a storage layer keeps it: the cart.
struct Segment {
    offsets: Vec<u64>,
    targets: Vec<u32>,
}

/// A descriptor of two slices of one cart, as a kernel takes it.
#[repr(C)]
#[derive(Clone, StagedType)]
pub struct Csr {
    offsets: SharedSlice<u64>,
    targets: SharedSlice<u32>,
}

impl Csr {
    fn new(segment: &Arc<Segment>) -> Self {
        Self {
            offsets: SharedSlice::project(segment.clone(), |s| &s.offsets),
            targets: SharedSlice::project(segment.clone(), |s| &s.targets),
        }
    }
}

/// The sum of each row's targets times its row number: reads both slices through the
/// descriptor, with no `unsafe`.
#[test]
fn a_kernel_reads_slices_its_descriptor_keeps_alive() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun1("weighted", |ctx, csr: Var<SRef<Csr>>| {
            let offsets = ctx.bind(SharedSlice::values(csr.get_ref(CsrType::offsets())));
            let targets = ctx.bind(SharedSlice::values(csr.get_ref(CsrType::targets())));
            let rows = sub(offsets.len(), 1u64);
            let total = ctx.var(0u64);
            range(0u64, rows).for_each(ctx, |ctx, row| {
                let (start, end) = (offsets.at(row), offsets.at(add(row, 1u64)));
                let sum = targets.range(start, end).staged_iter().fold(
                    ctx,
                    Const::<u64>::new(0),
                    |_, acc, x| add(acc, int_cast::<u64, u32, _>(x)),
                );
                ctx.store(total, add(total, mul(sum, row)));
            });
            total
        });
        let compiled = compiler.compile(f).expect("compile");

        let segment = Arc::new(Segment {
            offsets: vec![0, 2, 2, 5],
            targets: vec![1, 2, 10, 20, 30],
        });
        let csr = Csr::new(&segment);
        // The descriptor holds the segment: dropping the host's handle frees nothing.
        drop(segment);
        assert_eq!(csr.offsets.as_slice(), &[0, 2, 2, 5]);
        // Each row's targets summed, times its row: rows 0 and 1 weigh nothing.
        assert_eq!(compiled.call(&csr), 60 * 2);

        // A clone shares the values, and outlives the original.
        let clone = csr.clone();
        drop(csr);
        assert_eq!(compiled.call(&clone), 120);
    });
}

/// A part of the values (`map`) and values a descriptor owns itself (from a `Vec`),
/// read by the same kernel.
#[test]
fn parts_and_owned_values_read_alike() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun1("sum", |ctx, values: Var<SRef<SharedSlice<u64>>>| {
            let values = ctx.bind(SharedSlice::values(values));
            add(values.staged_iter().sum(ctx), mul(values.len(), 1000u64))
        });
        let compiled = compiler.compile(f).expect("compile");

        let all = SharedValues::from(vec![1u64, 2, 3, 4, 5]);
        let middle: SharedSlice<u64> = all.clone().map(|v| &v[1..4]).into();
        assert_eq!(compiled.call(&middle), 9 + 3000);
        assert_eq!(compiled.call(&SharedSlice::<u64>::from(all)), 15 + 5000);
        assert_eq!(compiled.call(&SharedSlice::<u64>::empty()), 0);
    });
}
