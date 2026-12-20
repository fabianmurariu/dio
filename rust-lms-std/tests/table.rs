//! `ChainedTable`: generated code finds and inserts entries, the host adds chunks and
//! doubles the directory, and the kernel reads every entry back in insertion order. Each
//! test counts keys in a kernel and checks the counts against Rust's.

#![deny(unsafe_code)]

use std::collections::HashMap;

use rust_lms::prelude::*;
use rust_lms_std::{
    ChainedTable, ChainedTableInsertExtern, EntryLayout, FieldId, PARTITIONS, SpilledRun,
    StagedRun, StagedTable,
    hash::{SEED, hash_word},
};

mod common;
use common::for_each_backend;

/// A table of `key: u64 → count: u64`.
struct Counts {
    layout: EntryLayout,
    key: FieldId<u64>,
    count: FieldId<u64>,
}

impl Counts {
    fn new() -> Self {
        let mut layout = EntryLayout::new();
        let key = layout.field::<u64>();
        let count = layout.field::<u64>();
        Self { layout, key, count }
    }

    /// Counts `keys` in a kernel, hashing each with `hash`, then writes each entry's key
    /// and count, in insertion order, and returns them.
    fn run(&self, keys: &[u64], hash: fn(&Ctx, Var<u64>) -> Var<u64>) -> Vec<(u64, u64)> {
        let mut result = None;
        for_each_backend(|mut compiler| {
            let insert = compiler.extern_fn::<ChainedTableInsertExtern>();
            let Counts {
                ref layout,
                key,
                count,
            } = *self;
            let kernel = compiler.fun3(
                "count",
                move |ctx,
                      keys: Var<SRef<Slice<u64>>>,
                      mut out: Var<SRefMut<Slice<u64>>>,
                      table: Var<SRefMut<Opaque<ChainedTable>>>| {
                    let table = StagedTable::new(ctx, layout, table, insert);
                    keys.staged_iter().for_each(ctx, |ctx, k| {
                        let e = table.find_or_insert(
                            ctx,
                            hash(ctx, k),
                            |ctx, e| ctx.bind(eq(e.get(ctx, key), k)),
                            |ctx, e| {
                                e.set(ctx, key, k);
                                e.set(ctx, count, ctx.var(0u64));
                            },
                        );
                        e.set(ctx, count, ctx.bind(add(e.get(ctx, count), 1u64)));
                    });
                    let at = ctx.var(0u64);
                    table.for_each(ctx, |ctx, e| {
                        ctx.bind(out.reborrow().set(at, e.get(ctx, key)));
                        ctx.bind(out.reborrow().set(add(at, 1u64), e.get(ctx, count)));
                        ctx.store(at, add(at, 2u64));
                    });
                    table.len(ctx)
                },
            );
            let compiled = compiler.compile(kernel).expect("compile");
            let mut table = ChainedTable::new(&self.layout);
            let mut out = vec![0u64; 2 * keys.len()];
            let len = compiled.as_fn().call(keys, &mut out, &mut table);
            assert_eq!(len as usize, table.len());
            let pairs: Vec<(u64, u64)> = out[..2 * table.len()]
                .chunks(2)
                .map(|p| (p[0], p[1]))
                .collect();
            if let Some(previous) = &result {
                assert_eq!(&pairs, previous, "the backends agree");
            }
            result = Some(pairs);
        });
        result.unwrap()
    }
}

impl Counts {
    /// Counts `keys` in a table of at most `cap` entries, which spills when full and once
    /// more at the end; then merges every partition's records in a second kernel, a
    /// table per partition, summing the counts of a key spilled more than once. Each
    /// key with its count, by key.
    fn spill_and_merge(&self, keys: &[u64], cap: usize) -> Vec<(u64, u64)> {
        let mut result = None;
        for_each_backend(|mut compiler| {
            let insert = compiler.extern_fn::<ChainedTableInsertExtern>();
            let Counts {
                ref layout,
                key,
                count,
            } = *self;
            let count_kernel = compiler.fun2(
                "count",
                move |ctx,
                      keys: Var<SRef<Slice<u64>>>,
                      table: Var<SRefMut<Opaque<ChainedTable>>>| {
                    let table = StagedTable::new(ctx, layout, table, insert);
                    keys.staged_iter().for_each(ctx, |ctx, k| {
                        let e = table.find_or_insert(
                            ctx,
                            mixed(ctx, k),
                            |ctx, e| ctx.bind(eq(e.get(ctx, key), k)),
                            |ctx, e| {
                                e.set(ctx, key, k);
                                e.set(ctx, count, ctx.var(0u64));
                            },
                        );
                        e.set(ctx, count, ctx.bind(add(e.get(ctx, count), 1u64)));
                    });
                    table.len(ctx)
                },
            );
            let count_kernel = compiler.compile(count_kernel).expect("compile");
            let mut table = ChainedTable::with_cap(layout, cap);
            let len = count_kernel.as_fn().call(keys, &mut table);
            assert_eq!(len as usize, table.len());
            assert!(table.len() <= cap, "a table holds at most its cap");
            let spilled = table.into_spilled();
            let runs = spilled.runs();
            assert_eq!(runs.len(), PARTITIONS);
            // The merge on every backend, whichever counted.
            for_each_backend(|mut compiler| {
                let insert = compiler.extern_fn::<ChainedTableInsertExtern>();
                let merge_kernel = compiler.fun3(
                    "merge",
                    move |ctx,
                          run: Var<SRef<Opaque<SpilledRun>>>,
                          mut out: Var<SRefMut<Slice<u64>>>,
                          table: Var<SRefMut<Opaque<ChainedTable>>>| {
                        let table = StagedTable::new(ctx, layout, table, insert);
                        let run = StagedRun::new(ctx, layout, run);
                        run.for_each(ctx, |ctx, record| {
                            let k = record.get(ctx, key);
                            let e = table.find_or_insert(
                                ctx,
                                record.hash(),
                                |ctx, e| ctx.bind(eq(e.get(ctx, key), k)),
                                |ctx, e| {
                                    e.set(ctx, key, k);
                                    e.set(ctx, count, ctx.var(0u64));
                                },
                            );
                            let merged = add(e.get(ctx, count), record.get(ctx, count));
                            e.set(ctx, count, ctx.bind(merged));
                        });
                        let at = ctx.var(0u64);
                        table.for_each(ctx, |ctx, e| {
                            ctx.bind(out.reborrow().set(at, e.get(ctx, key)));
                            ctx.bind(out.reborrow().set(add(at, 1u64), e.get(ctx, count)));
                            ctx.store(at, add(at, 2u64));
                        });
                        table.len(ctx)
                    },
                );
                let merge_kernel = compiler.compile(merge_kernel).expect("compile");
                let mut pairs = Vec::new();
                for run in runs {
                    let mut table = ChainedTable::new(layout);
                    let mut out = vec![0u64; 2 * run.len()];
                    let len = merge_kernel.as_fn().call(run, &mut out, &mut table);
                    pairs.extend(out[..2 * len as usize].chunks(2).map(|p| (p[0], p[1])));
                }
                pairs.sort_unstable();
                if let Some(previous) = &result {
                    assert_eq!(&pairs, previous, "the backends agree");
                }
                result = Some(pairs);
            });
        });
        result.unwrap()
    }
}

/// Rust's answer: each distinct key, in first-seen order, with its count.
fn expected(keys: &[u64]) -> Vec<(u64, u64)> {
    let mut counts: HashMap<u64, u64> = HashMap::new();
    let mut order = Vec::new();
    for &k in keys {
        *counts.entry(k).or_insert_with(|| {
            order.push(k);
            0
        }) += 1;
    }
    order.into_iter().map(|k| (k, counts[&k])).collect()
}

fn mixed(ctx: &Ctx, k: Var<u64>) -> Var<u64> {
    hash_word(ctx, SEED, k)
}

/// 700 keys over 5000 rows: three chunks of entries and two doublings of the directory
/// (256 → 512 → 1024), with every row finding its key again across them.
#[test]
fn counts_every_key_across_chunks_and_doublings() {
    let keys: Vec<u64> = (0..5000u64).map(|i| (i * 7919) % 700).collect();
    assert_eq!(Counts::new().run(&keys, mixed), expected(&keys));
}

/// 700 keys over 5000 rows into a table of at most 100: it spills about fifty times,
/// each key in many of them, and every partition's merge sums its keys' counts back.
#[test]
fn a_capped_table_spills_and_its_partitions_merge_back() {
    let keys: Vec<u64> = (0..5000u64).map(|i| (i * 7919) % 700).collect();
    let mut want = expected(&keys);
    want.sort_unstable();
    for cap in [1, 100, 300, usize::MAX] {
        assert_eq!(Counts::new().spill_and_merge(&keys, cap), want, "cap {cap}");
    }
}

/// Every key has the same hash, so all are one chain: the key equality alone tells them
/// apart.
#[test]
fn equal_hashes_are_told_apart_by_the_key() {
    let keys: Vec<u64> = (0..600u64).map(|i| i % 300).collect();
    let same = |ctx: &Ctx, _: Var<u64>| ctx.var(42u64);
    assert_eq!(Counts::new().run(&keys, same), expected(&keys));
}

/// Hashes that differ only above the directory's mask land in one head until the
/// directory grows past them, then split: relinking must keep every entry findable.
#[test]
fn high_hash_bits_split_chains_when_the_directory_doubles() {
    let keys: Vec<u64> = (0..3000u64).map(|i| i % 1000).collect();
    let high = |ctx: &Ctx, k: Var<u64>| ctx.bind(shl(k, 8u64));
    assert_eq!(Counts::new().run(&keys, high), expected(&keys));
}

/// An entry found before the table grows is still the entry after: a kernel may hold one
/// across any number of inserts.
#[test]
fn an_entry_held_across_growth_stays_put() {
    let Counts { layout, key, count } = Counts::new();
    let layout = &layout;
    for_each_backend(|mut compiler| {
        let insert = compiler.extern_fn::<ChainedTableInsertExtern>();
        let kernel = compiler.fun2(
            "hold",
            move |ctx, n: Var<u64>, table: Var<SRefMut<Opaque<ChainedTable>>>| {
                let table = StagedTable::new(ctx, layout, table, insert);
                let insert = |ctx: &Ctx, k: Var<u64>| {
                    table.find_or_insert(
                        ctx,
                        mixed(ctx, k),
                        |ctx, e| ctx.bind(eq(e.get(ctx, key), k)),
                        |ctx, e| {
                            e.set(ctx, key, k);
                            e.set(ctx, count, ctx.var(1u64));
                        },
                    )
                };
                let first = insert(ctx, ctx.var(0u64));
                range(1u64, n).for_each(ctx, |ctx, k| {
                    insert(ctx, k);
                });
                first.set(ctx, count, ctx.bind(add(first.get(ctx, count), 100u64)));
                // The first entry, found again, has the count written through `first`.
                let again = insert(ctx, ctx.var(0u64));
                again.get(ctx, count)
            },
        );
        let compiled = compiler.compile(kernel).expect("compile");
        let mut table = ChainedTable::new(layout);
        assert_eq!(compiled.as_fn().call(2000, &mut table), 101);
        assert_eq!(table.len(), 2000);
    });
}

/// String keys: each new key's bytes are copied into the table's pool, and equality
/// compares bytes (long keys share their length and first bytes, and differ later): a
/// stored key read back wrong would merge or split groups.
#[test]
fn string_keys_live_in_a_pool() {
    let words: Vec<String> = (0..40)
        .map(|i| match i % 2 {
            0 => format!("k{i}"),
            _ => format!("a long key that differs only at the end: {i:03}"),
        })
        .collect();
    let rows: Vec<&str> = (0..400).map(|i| words[(i * 13) % 40].as_str()).collect();
    let mut source = BytesPool::new();
    let views: Vec<u128> = rows.iter().map(|r| source.append(r.as_bytes())).collect();
    let mut layout = EntryLayout::new();
    let text = layout.pool_view::<Binary>();
    let first = layout.field::<u64>();
    let count = layout.field::<u64>();
    let layout = &layout;
    for_each_backend(|mut compiler| {
        let insert = compiler.extern_fn::<ChainedTableInsertExtern>();
        let new_block = compiler.extern_fn::<BytesPoolNewBlockExtern<ChainedTable>>();
        let kernel = compiler.fun4(
            "words",
            move |ctx,
                  rows: Var<SRef<Slice<u128>>>,
                  source: Var<SRef<Slice<ByteBuffer>>>,
                  mut out: Var<SRefMut<Slice<u64>>>,
                  table: Var<SRefMut<Opaque<ChainedTable>>>| {
                let table = StagedTable::new(ctx, layout, table, insert).with_pool(ctx, new_block);
                rows.staged_iter().enumerate().for_each(ctx, |ctx, row| {
                    let (i, view) = (ctx.bind(row.first()), ctx.bind(row.second()));
                    let s = ByteView::<Binary>::from_parts(ctx, view, source);
                    // The length and first four bytes: long keys collide on purpose.
                    let hash = hash_word(ctx, SEED, int_cast::<u64, u128, _>(view));
                    let e = table.find_or_insert(
                        ctx,
                        hash,
                        |ctx, e| e.view(ctx, text).bytes_eq(ctx, s),
                        |ctx, e| {
                            e.set_view(ctx, text, s);
                            e.set(ctx, first, i);
                            e.set(ctx, count, ctx.var(0u64));
                        },
                    );
                    e.set(ctx, count, ctx.bind(add(e.get(ctx, count), 1u64)));
                });
                let at = ctx.var(0u64);
                table.for_each(ctx, |ctx, e| {
                    ctx.bind(out.reborrow().set(at, e.get(ctx, first)));
                    ctx.bind(out.reborrow().set(add(at, 1u64), e.get(ctx, count)));
                    ctx.store(at, add(at, 2u64));
                });
                table.len(ctx)
            },
        );
        let compiled = compiler.compile(kernel).expect("compile");
        let mut table = ChainedTable::new(layout);
        let mut out = vec![0u64; 2 * rows.len()];
        let len = compiled
            .as_fn()
            .call(&views, source.buffers(), &mut out, &mut table);

        let mut counts: HashMap<&str, u64> = HashMap::new();
        for r in &rows {
            *counts.entry(r).or_default() += 1;
        }
        assert_eq!(len as usize, counts.len());
        for pair in out[..2 * counts.len()].chunks(2) {
            let key = rows[pair[0] as usize];
            assert_eq!(pair[1], counts[key], "{key}");
        }
    });
}

/// String keys across spills: a capped table copies each new key into its pool, spills
/// often, and hands the pool over with the spilled entries (`into_spilled`). A second
/// kernel reads each partition's keys back from that pool (`SpilledEntry::view`) and
/// merges them into a table of its own, whose pool the host then takes (`into_pool`) to
/// read the keys. Keys of 5000 bytes, copied again whenever a spill emptied the table,
/// fill several of the pool's 64 KiB blocks, so its table grows and moves while the
/// first kernel runs. The merge also copies every key into the
/// merged table's pool once more (`StagedTable::pool`): a value already there is not
/// copied again, so the view comes back as it was.
#[test]
fn string_keys_spill_with_their_pool_and_merge_back() {
    let words: Vec<String> = (0..24)
        .map(|i| match i % 3 {
            0 => format!("k{i}"),
            1 => format!("a long key that differs only at the end: {i:03}"),
            _ => format!("{}{i:03}", "x".repeat(5000)),
        })
        .collect();
    let rows: Vec<&str> = (0..300).map(|i| words[(i * 7) % 24].as_str()).collect();
    let mut source = BytesPool::new();
    let views: Vec<u128> = rows.iter().map(|r| source.append(r.as_bytes())).collect();
    let mut want: HashMap<&str, u64> = HashMap::new();
    for r in &rows {
        *want.entry(r).or_default() += 1;
    }

    let mut layout = EntryLayout::new();
    let text = layout.pool_view::<Binary>();
    let count = layout.field::<u64>();
    let layout = &layout;
    // The length and first four bytes: long keys collide on purpose.
    let hash = |ctx: &Ctx, view: Var<u128>| hash_word(ctx, SEED, int_cast::<u64, u128, _>(view));
    for cap in [1, 4, usize::MAX] {
        for_each_backend(|mut compiler| {
            let insert = compiler.extern_fn::<ChainedTableInsertExtern>();
            let new_block = compiler.extern_fn::<BytesPoolNewBlockExtern<ChainedTable>>();
            let count_kernel = compiler.fun3(
                "count",
                move |ctx,
                      rows: Var<SRef<Slice<u128>>>,
                      source: Var<SRef<Slice<ByteBuffer>>>,
                      table: Var<SRefMut<Opaque<ChainedTable>>>| {
                    let table =
                        StagedTable::new(ctx, layout, table, insert).with_pool(ctx, new_block);
                    rows.staged_iter().for_each(ctx, |ctx, view| {
                        let s = ByteView::<Binary>::from_parts(ctx, view, source);
                        let e = table.find_or_insert(
                            ctx,
                            hash(ctx, view),
                            |ctx, e| e.view(ctx, text).bytes_eq(ctx, s),
                            |ctx, e| {
                                e.set_view(ctx, text, s);
                                e.set(ctx, count, ctx.var(0u64));
                            },
                        );
                        e.set(ctx, count, ctx.bind(add(e.get(ctx, count), 1u64)));
                    });
                    table.len(ctx)
                },
            );
            let count_kernel = compiler.compile(count_kernel).expect("compile");
            let mut table = ChainedTable::with_cap(layout, cap);
            count_kernel
                .as_fn()
                .call(&views, source.buffers(), &mut table);
            let spilled = table.into_spilled();
            // The merge on every backend, whichever counted.
            for_each_backend(|mut compiler| {
                let insert = compiler.extern_fn::<ChainedTableInsertExtern>();
                let new_block = compiler.extern_fn::<BytesPoolNewBlockExtern<ChainedTable>>();
                let merge_kernel = compiler.fun4(
                    "merge",
                    move |ctx,
                          run: Var<SRef<Opaque<SpilledRun>>>,
                          mut keys: Var<SRefMut<Slice<u128>>>,
                          mut counts: Var<SRefMut<Slice<u64>>>,
                          table: Var<SRefMut<Opaque<ChainedTable>>>| {
                        let table =
                            StagedTable::new(ctx, layout, table, insert).with_pool(ctx, new_block);
                        StagedRun::new(ctx, layout, run).for_each(ctx, |ctx, record| {
                            let s = record.view(ctx, text);
                            let e = table.find_or_insert(
                                ctx,
                                record.hash(),
                                |ctx, e| e.view(ctx, text).bytes_eq(ctx, s),
                                |ctx, e| {
                                    e.set_view(ctx, text, s);
                                    e.set(ctx, count, ctx.var(0u64));
                                },
                            );
                            let merged = add(e.get(ctx, count), record.get(ctx, count));
                            e.set(ctx, count, ctx.bind(merged));
                        });
                        let at = ctx.var(0u64);
                        table.for_each(ctx, |ctx, e| {
                            let s = e.view(ctx, text);
                            let again = table.pool().copy_in(ctx, s);
                            ctx.emit(assert(
                                eq(again, s.view()),
                                "an entry's string is copied again",
                            ));
                            ctx.bind(keys.reborrow().set(at, again));
                            ctx.bind(counts.reborrow().set(at, e.get(ctx, count)));
                            ctx.store(at, add(at, 1u64));
                        });
                        table.len(ctx)
                    },
                );
                let merge_kernel = compiler.compile(merge_kernel).expect("compile");
                let mut got: HashMap<String, u64> = HashMap::new();
                for run in spilled.runs() {
                    let mut merged = ChainedTable::new(layout);
                    let mut keys = vec![0u128; run.len()];
                    let mut counts = vec![0u64; run.len()];
                    let len = merge_kernel
                        .as_fn()
                        .call(run, &mut keys, &mut counts, &mut merged);
                    let pool = merged.into_pool();
                    for (&view, &n) in keys.iter().zip(&counts).take(len as usize) {
                        let key = pool
                            .value::<Binary>(view)
                            .expect("a view of the merged pool");
                        let key = String::from_utf8(key.bytes().to_vec()).unwrap();
                        assert!(got.insert(key, n).is_none(), "a key in two partitions");
                    }
                }
                let got: HashMap<&str, u64> = got.iter().map(|(k, &n)| (k.as_str(), n)).collect();
                assert_eq!(got, want, "cap {cap}");
            });
        });
    }
}

/// `hash_word` is the folded multiply of the hash and word xor-ed, by the spreading
/// constant: checked against the same arithmetic on the host.
#[test]
fn hash_word_is_the_folded_multiply() {
    for_each_backend(|mut compiler| {
        let kernel = compiler.fun2("hash", |ctx, h: Var<u64>, w: Var<u64>| hash_word(ctx, h, w));
        let compiled = compiler.compile(kernel).expect("compile");
        let hash = compiled.as_fn();
        for (h, w) in [
            (SEED, 0),
            (SEED, 1),
            (0, u64::MAX),
            (u64::MAX, 12345),
            (7, 7),
        ] {
            let product = u128::from(h ^ w) * 0x9e37_79b9_7f4a_7c15u128;
            assert_eq!(hash.call(h, w), (product as u64) ^ ((product >> 64) as u64));
        }
    });
}

/// Inserting from inside `for_each` adds chunks, and adding a chunk can move the table's
/// chunk directory: `for_each` reads it again for every entry, so it still visits every
/// entry that was there when it began (and no new one), from the directory as it is now.
#[test]
fn for_each_visits_the_starting_entries_while_its_body_inserts() {
    for_each_backend(|mut compiler| {
        let insert = compiler.extern_fn::<ChainedTableInsertExtern>();
        let Counts { layout, key, count } = Counts::new();
        let layout = &layout;
        let kernel = compiler.fun2(
            "insert_while_iterating",
            move |ctx, keys: Var<SRef<Slice<u64>>>, table: Var<SRefMut<Opaque<ChainedTable>>>| {
                let table = StagedTable::new(ctx, layout, table, insert);
                let table = &table;
                let upsert = |ctx: &Ctx, k: Var<u64>| {
                    table.find_or_insert(
                        ctx,
                        hash_word(ctx, k, SEED),
                        |ctx, e| ctx.bind(eq(e.get(ctx, key), k)),
                        |ctx, e| {
                            e.set(ctx, key, k);
                            e.set(ctx, count, ctx.var(1u64));
                        },
                    );
                };
                keys.staged_iter().for_each(ctx, |ctx, k| upsert(ctx, k));
                let visited = ctx.var(0u64);
                table.for_each(ctx, |ctx, e| {
                    let k = ctx.bind(e.get(ctx, key));
                    ctx.store(visited, add(visited, k));
                    upsert(ctx, ctx.bind(add(k, 1u64 << 40)));
                });
                visited
            },
        );
        let compiled = compiler.compile(kernel).expect("compile");
        // 2000 entries fill 8 chunks; inserting 2000 more adds 8, past the directory's
        // first allocation.
        let keys: Vec<u64> = (1..=2000).collect();
        let mut table = ChainedTable::new(layout);
        let visited = compiled.as_fn().call(&keys[..], &mut table);
        assert_eq!(visited, keys.iter().sum::<u64>());
        assert_eq!(table.len(), 4000);
    });
}

/// A kernel compiled for one layout, called with a table of another, stops on entry
/// rather than read the table's entries at the wrong offsets. A trap ends the process,
/// so the call runs in a child: the test runs itself again with `WRONG_LAYOUT` set.
#[test]
fn a_table_of_another_layout_stops_the_kernel() {
    let kernel = |table_layout: &EntryLayout| {
        let mut compiler = Compiler::new();
        let insert = compiler.extern_fn::<ChainedTableInsertExtern>();
        let layout = Counts::new().layout;
        let layout = &layout;
        let f = compiler.fun1(
            "len",
            move |ctx, table: Var<SRefMut<Opaque<ChainedTable>>>| {
                StagedTable::new(ctx, layout, table, insert).len(ctx)
            },
        );
        let compiled = compiler.compile(f).expect("compile");
        let mut table = ChainedTable::new(table_layout);
        compiled.as_fn().call(&mut table)
    };
    if std::env::var("WRONG_LAYOUT").is_ok() {
        let mut other = EntryLayout::new();
        let _ = other.field::<u128>();
        kernel(&other);
        std::process::exit(0); // reached only if the check let the call through
    }
    // The right layout passes the same check in every other test here.
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_table_of_another_layout_stops_the_kernel",
            "--nocapture",
        ])
        .env("WRONG_LAYOUT", "1")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .unwrap();
    assert!(!status.success(), "a table of another layout was read");
}

/// A table's byte strings are in its own pool, which a kernel reaches only through the
/// table staged `with_pool`: without it, reading one is refused while staging.
#[test]
#[should_panic(expected = "StagedTable::with_pool")]
fn a_pool_view_needs_the_tables_pool() {
    let mut layout = EntryLayout::new();
    let text = layout.pool_view::<Binary>();
    let mut compiler = Compiler::new();
    let insert = compiler.extern_fn::<ChainedTableInsertExtern>();
    let layout = &layout;
    compiler.fun1(
        "no_pool",
        move |ctx, table: Var<SRefMut<Opaque<ChainedTable>>>| {
            let table = StagedTable::new(ctx, layout, table, insert);
            table.for_each(ctx, |ctx, e| {
                let _ = e.view(ctx, text);
            });
            table.len(ctx)
        },
    );
}
