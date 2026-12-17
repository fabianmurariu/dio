//! Lent references: extern results valid only until their owner is next used.

#![deny(unsafe_code)]

use rust_lms::{prelude::*, refer::SRefMut};

mod common;
use common::for_each_backend;

/// A record the store keeps in a `Vec`: a push may move every record.
#[derive(StagedType, Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Item {
    key: u64,
    value: i64,
}

/// Host storage whose records move: a reference into it is valid only until the next
/// push.
#[derive(Default)]
pub struct Store {
    items: Vec<Item>,
}

/// Push a record for `key` and lend it, to be filled in.
#[extern_fn]
pub fn store_push(store: &mut Store, key: u64) -> &mut Item {
    store.items.push(Item { key, value: 0 });
    store.items.last_mut().unwrap()
}

/// The record at `i` (clamped), lent.
#[extern_fn]
pub fn store_get(store: &Store, i: u64) -> &Item {
    &store.items[(i as usize).min(store.items.len() - 1)]
}

#[extern_fn]
pub fn item_double(item: &Item) -> i64 {
    item.value * 2
}

/// The store's items as an iterator that borrows it.
#[extern_fn]
pub fn store_keys(store: &Store) -> BorrowedIter<'_, u64> {
    BorrowedIter::new(store.items.iter().map(|item| item.key))
}

/// The store's values, counted without iterating.
#[extern_fn]
pub fn store_values(store: &Store) -> BorrowedExactIter<'_, i64> {
    BorrowedExactIter::new(store.items.iter().map(|item| item.value))
}

/// The values of the items from `from` on: a slice of the store's own memory.
#[extern_fn]
pub fn store_tail(store: &Store, from: u64) -> &[Item] {
    &store.items[(from as usize).min(store.items.len())..]
}

#[extern_fn]
pub fn items_value_sum(items: &[Item]) -> i64 {
    items.iter().map(|item| item.value).sum()
}

/// The item with `key`, if there is one.
#[extern_fn]
pub fn store_find(store: &Store, key: u64) -> Option<&Item> {
    store.items.iter().find(|item| item.key == key)
}

/// The item with `key`, if there is one, to update.
#[extern_fn]
pub fn store_find_mut(store: &mut Store, key: u64) -> Option<&mut Item> {
    store.items.iter_mut().find(|item| item.key == key)
}

/// A key and a value, packed: a result returned by value, not through an out-pointer.
#[extern_fn]
pub fn store_pack(store: &Store, i: u64) -> u128 {
    let item = store.items[i as usize];
    ((item.key as u128) << 64) | item.value as u64 as u128
}

fn three_items() -> Store {
    Store {
        items: (1..=3)
            .map(|key| Item {
                key,
                value: 10 * key as i64,
            })
            .collect(),
    }
}

#[test]
fn a_lent_exact_iterator_counts_and_sums() {
    for_each_backend(|mut compiler| {
        let values = compiler.extern_fn::<StoreValuesExtern>();
        let it = compiler.exact_opaque_iter_fns::<BorrowedExactIter<'static, i64>>();
        let k = compiler.fun1("k", move |ctx, mut store: Var<SRefMut<Opaque<Store>>>| {
            let n = it.iter1_lent(values, &mut store).count(ctx);
            let sum = ctx.var(0i64);
            it.iter1_lent(values, &mut store)
                .for_each(ctx, |ctx, v| ctx.store(sum, sum + v));
            sum + int_cast::<i64, u64, _>(n)
        });
        let k = compiler.compile(k).expect("compilation failed");
        let mut store = Store::default();
        store
            .items
            .extend((1..=3).map(|value| Item { key: 0, value }));
        assert_eq!(k.call(&mut store), 6 + 3);
    });
}

#[test]
fn a_lent_record_is_filled_in_before_the_next_push() {
    for_each_backend(|mut compiler| {
        let push = compiler.extern_fn::<StorePushExtern>();
        let fill = compiler.fun2(
            "fill",
            move |ctx, mut store: Var<SRefMut<Opaque<Store>>>, n: Var<u64>| {
                range(0u64, n).for_each(ctx, |ctx, k| {
                    // Each push may move the records the last one lent.
                    ctx.lend2(push, &mut store, k, |ctx, item| {
                        let mut item = item.typed();
                        let key = ctx.bind(item.get(ItemType::key()));
                        ctx.emit(item.set(ItemType::value(), int_cast::<i64, u64, _>(key * key)));
                    });
                });
                Const::<()>::new(())
            },
        );
        let fill = compiler.compile(fill).expect("compilation failed");
        let mut store = Store::default();
        fill.call(&mut store, 100);
        assert_eq!(store.items.len(), 100);
        for (k, item) in store.items.iter().enumerate() {
            assert_eq!(
                *item,
                Item {
                    key: k as u64,
                    value: (k * k) as i64
                }
            );
        }
    });
}

#[test]
fn a_lent_record_is_read_and_passed_to_an_extern() {
    for_each_backend(|mut compiler| {
        let get = compiler.extern_fn::<StoreGetExtern>();
        let double = compiler.extern_fn::<ItemDoubleExtern>();
        let read = compiler.fun2(
            "read",
            move |ctx, mut store: Var<SRefMut<Opaque<Store>>>, i: Var<u64>| {
                // A result leaves the lend as it leaves a branch: through a variable
                // declared outside it.
                let out = ctx.var(0i64);
                ctx.lend2(get, &mut store, i, |ctx, item| {
                    let value = ctx.bind(item.typed().get(ItemType::value()));
                    let doubled = ctx.bind(call_extern1(double, item));
                    ctx.store(out, value + doubled);
                });
                out
            },
        );
        let read = compiler.compile(read).expect("compilation failed");
        let mut store = Store {
            items: vec![Item { key: 0, value: 5 }, Item { key: 1, value: 7 }],
        };
        assert_eq!(read.call(&mut store, 1), 21);
        assert_eq!(read.call(&mut store, 0), 15);
    });
}

#[test]
fn an_iterator_borrows_its_owner_until_it_is_consumed() {
    for_each_backend(|mut compiler| {
        let keys = compiler.extern_fn::<StoreKeysExtern>();
        let push = compiler.extern_fn::<StorePushExtern>();
        let it = compiler.opaque_iter_fns::<BorrowedIter<'static, u64>>();
        let sum_then_push = compiler.fun1(
            "sum_then_push",
            move |ctx, mut store: Var<SRefMut<Opaque<Store>>>| {
                let sum = ctx.var(0u64);
                it.iter1_lent(keys, &mut store)
                    .for_each(ctx, |ctx, k| ctx.store(sum, sum + k));
                // The iterator is done: the store can change again.
                ctx.lend2(push, &mut store, sum, |_, _| {});
                sum
            },
        );
        let sum_then_push = compiler.compile(sum_then_push).expect("compilation failed");
        let mut store = Store::default();
        store
            .items
            .extend((1..=4).map(|key| Item { key, value: 0 }));
        assert_eq!(sum_then_push.call(&mut store), 10);
        assert_eq!(store.items.last().unwrap().key, 10);
    });
}

/// An expression over a lent value, used after its lend, is a staging panic: its
/// variable was the body's.
#[test]
#[should_panic]
fn a_lent_value_cannot_leave_its_lend() {
    let mut compiler = Compiler::new();
    let get = compiler.extern_fn::<StoreGetExtern>();
    let leak = compiler.fun1(
        "leak",
        move |ctx, mut store: Var<SRefMut<Opaque<Store>>>| {
            let value = ctx.lend2(get, &mut store, Const::<u64>::new(0), |_, item| {
                item.typed().get(ItemType::value())
            });
            ctx.bind(value)
        },
    );
    let _ = compiler.compile(leak);
}

#[test]
fn a_lent_slice_is_counted_iterated_and_passed_on() {
    for_each_backend(|mut compiler| {
        let tail = compiler.extern_fn::<StoreTailExtern>();
        let sum = compiler.extern_fn::<ItemsValueSumExtern>();
        let k = compiler.fun2(
            "tail",
            move |ctx, mut store: Var<SRefMut<Opaque<Store>>>, from: Var<u64>| {
                let out = ctx.var(0i64);
                ctx.lend2(tail, &mut store, from, |ctx, items| {
                    let keys = ctx.var(0u64);
                    items.staged_iter().for_each(ctx, |ctx, item: Var<Item>| {
                        ctx.store(keys, keys + item.get(ItemType::key()));
                    });
                    let n = int_cast::<i64, u64, _>(items.len());
                    let values = ctx.bind(call_extern1(sum, items));
                    // 1000 × count + 100 × the keys + the values.
                    ctx.store(
                        out,
                        n * 1000i64 + int_cast::<i64, u64, _>(keys) * 100i64 + values,
                    );
                });
                out
            },
        );
        let k = compiler.compile(k).expect("compilation failed");
        let mut store = three_items();
        assert_eq!(k.call(&mut store, 1), 2000 + 500 + 50);
        assert_eq!(k.call(&mut store, 3), 0);
    });
}

#[test]
fn an_optional_lent_reference_branches_on_null() {
    for_each_backend(|mut compiler| {
        let find = compiler.extern_fn::<StoreFindExtern>();
        let k = compiler.fun2(
            "find",
            move |ctx, mut store: Var<SRefMut<Opaque<Store>>>, key: Var<u64>| {
                let out = ctx.var(0i64);
                ctx.lend2(find, &mut store, key, |ctx, found| {
                    found.typed().if_some_else(
                        ctx,
                        |ctx, item| ctx.store(out, item.get(ItemType::value())),
                        |ctx| ctx.store(out, -1i64),
                    );
                });
                out
            },
        );
        let k = compiler.compile(k).expect("compilation failed");
        let mut store = three_items();
        assert_eq!(k.call(&mut store, 2), 20);
        assert_eq!(k.call(&mut store, 9), -1);
    });
}

#[test]
fn an_optional_lent_unique_reference_is_updated_when_present() {
    for_each_backend(|mut compiler| {
        let find = compiler.extern_fn::<StoreFindMutExtern>();
        let k = compiler.fun2(
            "bump",
            move |ctx, mut store: Var<SRefMut<Opaque<Store>>>, key: Var<u64>| {
                ctx.lend2(find, &mut store, key, |ctx, found| {
                    found.typed().if_some(ctx, |ctx, mut item| {
                        let value = ctx.bind(item.get(ItemType::value()));
                        ctx.emit(item.set(ItemType::value(), value + 1i64));
                    });
                });
                key
            },
        );
        let k = compiler.compile(k).expect("compilation failed");
        let mut store = three_items();
        assert_eq!(k.call(&mut store, 3), 3);
        assert_eq!(k.call(&mut store, 9), 9);
        let values: Vec<_> = store.items.iter().map(|item| item.value).collect();
        assert_eq!(values, [10, 20, 31]);
    });
}

#[test]
fn a_wide_result_is_returned_by_value() {
    for_each_backend(|mut compiler| {
        let pack = compiler.extern_fn::<StorePackExtern>();
        let k = compiler.fun2(
            "pack",
            move |_ctx, store: Var<SRef<Opaque<Store>>>, i: Var<u64>| call_extern2(pack, store, i),
        );
        let k = compiler.compile(k).expect("compilation failed");
        let store = three_items();
        assert_eq!(k.call(&store, 1), (2u128 << 64) | 20);
    });
}
