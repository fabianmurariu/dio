//! Integration tests for slice support.

use rust_lms::prelude::*;
mod common;
use common::{for_each_backend, with_backends};
use proptest::{prelude::*, test_runner::TestRunner};
use std::sync::atomic::{AtomicUsize, Ordering};

static CHECKED_GET_SLICE_CODEGENS: AtomicUsize = AtomicUsize::new(0);
static CHECKED_SET_SLICE_CODEGENS: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone)]
struct CountedSharedSlice<S> {
    inner: S,
}

impl<S> Staged for CountedSharedSlice<S>
where
    S: Staged<Out = SRef<Slice<i64>>>,
{
    type Out = SRef<Slice<i64>>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        CHECKED_GET_SLICE_CODEGENS.fetch_add(1, Ordering::SeqCst);
        self.inner.codegen(ctx)
    }
}

struct CountedMutSlice<S> {
    inner: S,
}

impl<S> Staged for CountedMutSlice<S>
where
    S: Staged<Out = SRefMut<Slice<i64>>>,
{
    type Out = SRefMut<Slice<i64>>;

    fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
        CHECKED_SET_SLICE_CODEGENS.fetch_add(1, Ordering::SeqCst);
        self.inner.codegen(ctx)
    }
}

#[test]
fn test_slice_len() {
    for_each_backend(|mut compiler| {
        let get_len = compiler.fun1("get_len", |_ctx, arr: Var<SRef<Slice<i64>>>| arr.len());
        let compiled = compiler.compile(get_len).expect("compilation failed");
        let f = compiled.as_fn();
        let data: [i64; 5] = [10, 20, 30, 40, 50];
        assert_eq!(f.call(&data[..]), 5);
    });
}

#[test]
fn test_slice_len_empty() {
    for_each_backend(|mut compiler| {
        let get_len = compiler.fun1("get_len", |_ctx, arr: Var<SRef<Slice<i64>>>| arr.len());
        let compiled = compiler.compile(get_len).expect("compilation failed");
        let f = compiled.as_fn();
        assert_eq!(f.call(&[][..]), 0);
    });
}

#[test]
fn test_slice_branded_get() {
    // One check of the index, then a load with no bounds check.
    for_each_backend(|mut compiler| {
        let get_second = compiler.fun1("get_second", |ctx, arr: Var<SRef<Slice<i64>>>| {
            arr.with_indices(ctx, |ctx, arr| {
                let out = ctx.var(-1i64);
                arr.check(ctx, 1u64, |ctx, i| ctx.store(out, arr.get(i)));
                out
            })
        });
        let compiled = compiler.compile(get_second).expect("compilation failed");
        let f = compiled.as_fn();
        let data: [i64; 5] = [10, 20, 30, 40, 50];
        assert_eq!(f.call(&data[..]), 20);
    });
}

#[test]
fn test_slice_sum() {
    for_each_backend(|mut compiler| {
        let sum = compiler.fun1("sum", |ctx, arr: Var<SRef<Slice<i64>>>| {
            arr.staged_iter().sum(ctx)
        });
        let compiled = compiler.compile(sum).expect("compilation failed");
        let f = compiled.as_fn();
        let data: [i64; 5] = [10, 20, 30, 40, 50];
        assert_eq!(f.call(&data[..]), 150);
    });
}

#[test]
fn test_slice_branded_set() {
    for_each_backend(|mut compiler| {
        let set_first = compiler.fun1("set_first", |ctx, arr: Var<SRefMut<Slice<i64>>>| {
            arr.with_indices(ctx, |ctx, arr| {
                arr.check(ctx, 0u64, |ctx, i| ctx.emit(arr.set(i, 999i64)));
            });
            Const::<()>::new(())
        });
        let compiled = compiler.compile(set_first).expect("compilation failed");
        let f = compiled.as_fn();
        let mut data: [i64; 3] = [10, 20, 30];
        f.call(&mut data[..]);
        assert_eq!(data[0], 999);
        assert_eq!(data[1], 20);
    });
}

#[test]
fn test_slice_mutable_fill() {
    for_each_backend(|mut compiler| {
        let fill = compiler.fun1("fill", |ctx, arr: Var<SRefMut<Slice<i64>>>| {
            arr.fill(ctx, 42i64);
            Const::<()>::new(())
        });
        let compiled = compiler.compile(fill).expect("compilation failed");
        let f = compiled.as_fn();
        let mut data: [i64; 4] = [0, 0, 0, 0];
        f.call(&mut data[..]);
        assert_eq!(data, [42, 42, 42, 42]);
    });
}

/// `map_in_place` is the in-place counterpart to `map`: it reads each element,
/// applies the staged function, and writes the result back. Driven here from a
/// mutable parameter and from a mutable sub-slice of it, so the write lands in
/// the caller's buffer either way.
#[test]
fn test_slice_map_in_place() {
    for_each_backend(|mut compiler| {
        let f = compiler.fun1(
            "double_then_bump",
            |ctx, mut arr: Var<SRefMut<Slice<i64>>>| {
                arr.reborrow().map_in_place(ctx, |x| x * 2i64);
                arr.reborrow().get_range(2u64, 4u64).eliminate(
                    ctx,
                    |ctx, sub| sub.map_in_place(ctx, |x| x + 1i64),
                    |_| {},
                );
                Const::<()>::new(())
            },
        );
        let compiled = compiler.compile(f).expect("compilation failed");
        let g = compiled.as_fn();
        let mut data: [i64; 4] = [1, 2, 3, 4];
        g.call(&mut data[..]);
        // all doubled -> [2,4,6,8]; then [2..4] bumped -> [2,4,7,9]
        assert_eq!(data, [2, 4, 7, 9]);
    });
}

#[test]
fn test_slice_subslice() {
    for_each_backend(|mut compiler| {
        let sum_middle = compiler.fun1("sum_middle", |ctx, arr: Var<SRef<Slice<i64>>>| {
            let total = ctx.var(-1i64);
            arr.get_range(1u64, 4u64).eliminate(
                ctx,
                move |ctx, sub| {
                    let s = sub.staged_iter().sum(ctx);
                    ctx.store(total, s);
                },
                |_| {},
            );
            total
        });
        let compiled = compiler.compile(sum_middle).expect("compilation failed");
        let f = compiled.as_fn();
        let data: [i64; 6] = [100, 10, 20, 30, 200, 300];
        assert_eq!(f.call(&data[..]), 60); // arr[1..4] = [10,20,30]
    });
}

#[test]
fn test_slice_swap() {
    for_each_backend(|mut compiler| {
        let swap = compiler.fun1("swap_ends", |ctx, arr: Var<SRefMut<Slice<i64>>>| {
            // swap arr[0] and arr[last]; an empty slice fails the first check
            arr.with_indices(ctx, |ctx, arr| {
                arr.check(ctx, 0u64, |ctx, first| {
                    arr.check(ctx, arr.len() - 1u64, |ctx, last| {
                        ctx.emit(arr.swap(first, last));
                    });
                });
            });
            Const::<()>::new(())
        });
        let compiled = compiler.compile(swap).expect("compilation failed");
        let f = compiled.as_fn();
        let mut data: [i64; 4] = [1, 2, 3, 4];
        f.call(&mut data[..]);
        assert_eq!(data, [4, 2, 3, 1]);
    });
}

#[test]
fn test_slice_of_slice() {
    // Slicing is closed: a sub-slice supports `get_range` again.
    for_each_backend(|mut compiler| {
        let sum = compiler.fun1("sub_of_sub", |ctx, arr: Var<SRef<Slice<i64>>>| {
            // arr[1..5] then [1..3] of that == arr[2..4]
            let total = ctx.var(-1i64);
            arr.get_range(1u64, 5u64).eliminate(
                ctx,
                move |ctx, outer| {
                    outer.get_range(1u64, 3u64).eliminate(
                        ctx,
                        move |ctx, sub| {
                            let s = sub.staged_iter().sum(ctx);
                            ctx.store(total, s);
                        },
                        |_| {},
                    );
                },
                |_| {},
            );
            total
        });
        let compiled = compiler.compile(sum).expect("compilation failed");
        let f = compiled.as_fn();
        let data: [i64; 6] = [0, 1, 2, 3, 4, 5];
        assert_eq!(f.call(&data[..]), 5); // arr[2..4] = [2, 3]
    });
}

#[test]
fn test_mut_subslice_stays_mutable() {
    // A sub-slice of `&mut [T]` is itself `&mut [T]`, so `set` works.
    for_each_backend(|mut compiler| {
        let set = compiler.fun1("mut_sub_set", |ctx, arr: Var<SRefMut<Slice<i64>>>| {
            // sub = &mut arr[1..3]; sub[1] = 777  =>  writes arr[2]
            let wrote = ctx.var(false);
            arr.get_range(1u64, 3u64).eliminate(
                ctx,
                move |ctx, sub| ctx.store(wrote, sub.set(1u64, 777i64)),
                |_| {},
            );
            wrote
        });
        let compiled = compiler.compile(set).expect("compilation failed");
        let f = compiled.as_fn();
        let mut data: [i64; 4] = [10, 20, 30, 40];
        f.call(&mut data[..]);
        assert_eq!(data, [10, 20, 777, 40]);
    });
}

#[test]
fn test_checked_slice_get_or() {
    for_each_backend(|mut compiler| {
        let get = compiler.fun2(
            "checked_get",
            |_ctx, arr: Var<SRef<Slice<i64>>>, index: Var<u64>| arr.get_or(index, -1i64),
        );
        let compiled = compiler.compile(get).expect("compilation failed");
        let data = [10i64, 20, 30];
        assert_eq!(compiled.call(&data, 1), 20);
        assert_eq!(compiled.call(&data, 3), -1);
        assert_eq!(compiled.call(&data, u64::MAX), -1);
    });
}

#[test]
fn test_checked_slice_operations_evaluate_the_slice_once() {
    with_backends(|make| {
        let mut compiler = make();
        CHECKED_GET_SLICE_CODEGENS.store(0, Ordering::SeqCst);
        let get = compiler.fun1("checked_get_once", |_ctx, arr: Var<SRef<Slice<i64>>>| {
            CountedSharedSlice { inner: arr }.get_or(0u64, -1i64)
        });
        let compiled = compiler.compile(get).expect("compilation failed");
        assert_eq!(CHECKED_GET_SLICE_CODEGENS.load(Ordering::SeqCst), 1);
        assert_eq!(compiled.call(&[12i64, 13]), 12);

        CHECKED_SET_SLICE_CODEGENS.store(0, Ordering::SeqCst);
        let mut compiler = make();
        let set = compiler.fun1("checked_set_once", |_ctx, arr: Var<SRefMut<Slice<i64>>>| {
            CountedMutSlice { inner: arr }.set(0u64, 14i64)
        });
        let compiled = compiler.compile(set).expect("compilation failed");
        assert_eq!(CHECKED_SET_SLICE_CODEGENS.load(Ordering::SeqCst), 1);
        let mut data = [12i64, 13];
        assert!(compiled.call(&mut data));
        assert_eq!(data, [14, 13]);
    });
}

#[test]
fn test_slice_as_ptr_is_raw_and_accepts_empty_slices() {
    fn assert_raw_pointer<E: Staged<Out = SPtr<i64>>>(_expr: E) {}

    for_each_backend(|mut compiler| {
        let data_ptr = compiler.fun1("data_ptr", |_ctx, arr: Var<SRef<Slice<i64>>>| {
            let pointer = arr.into_ptr();
            assert_raw_pointer(pointer);
            arr.into_ptr()
        });
        let compiled = compiler.compile(data_ptr).expect("compilation failed");

        let data = [4i64, 5, 6];
        assert_eq!(compiled.call(&data), data.as_ptr());
        let empty: [i64; 0] = [];
        assert_eq!(compiled.call(&empty), empty.as_ptr());
    });
}

#[test]
fn test_checked_mutable_slice_set() {
    for_each_backend(|mut compiler| {
        let set = compiler.fun3(
            "checked_set",
            |_ctx, arr: Var<SRefMut<Slice<i64>>>, index: Var<u64>, value: Var<i64>| {
                arr.set(index, value)
            },
        );
        let compiled = compiler.compile(set).expect("compilation failed");
        let mut data = [10i64, 20, 30];
        assert!(compiled.call(&mut data, 1, 99));
        assert_eq!(data, [10, 99, 30]);
        assert!(!compiled.call(&mut data, 3, 123));
        assert_eq!(data, [10, 99, 30]);
    });
}

#[test]
fn test_subslice_bind_reuse() {
    // `ctx.bind` materializes the sub-slice once; the resulting `Var` is `Copy`,
    // so it can be reused (len + element reads) with no `.clone()`.
    for_each_backend(|mut compiler| {
        let sum = compiler.fun1("bind_sub", |ctx, arr: Var<SRef<Slice<i64>>>| {
            let total = ctx.var(0i64);
            arr.get_range(1u64, 4u64).eliminate(
                ctx,
                move |ctx, sub: Var<SRef<Slice<i64>>>| {
                    // `sub` is used twice: for its indices, then for its length.
                    sub.with_indices(ctx, |ctx, xs| {
                        xs.for_each_index(ctx, |ctx, i| ctx.store(total, total + xs.get(i)));
                    });
                    ctx.store(total, total + int_cast::<i64, u64, _>(sub.len() * 1000u64));
                },
                |_| {},
            );
            total
        });
        let compiled = compiler.compile(sum).expect("compilation failed");
        let f = compiled.as_fn();
        let data: [i64; 6] = [100, 10, 20, 30, 200, 300];
        assert_eq!(f.call(&data[..]), 3060); // arr[1..4] = [10, 20, 30], len 3
    });
}

#[test]
fn test_slice_count_all_larger_than_3() {
    for_each_backend(|mut compiler| {
        let count_greater_than_3 = compiler
            .fun1("count_greater_than_3", |ctx, arr: Var<SRef<Slice<i64>>>| {
                arr.staged_iter().count_if(ctx, |_, x| gt(x, 3i64))
            });
        let compiled = compiler
            .compile(count_greater_than_3)
            .expect("compilation failed");
        let f = compiled.as_fn();
        let data: [i64; 5] = [1, 4, 5, 2, 6];
        assert_eq!(f.call(&data[..]), 3u64); // 4, 5, 6 > 3
    });
}

#[test]
fn test_slice_f64() {
    for_each_backend(|mut compiler| {
        let sum_f64 = compiler.fun1("sum_f64", |ctx, arr: Var<SRef<Slice<f64>>>| {
            arr.staged_iter().sum(ctx)
        });
        let compiled = compiler.compile(sum_f64).expect("compilation failed");
        let f = compiled.as_fn();
        let data: [f64; 4] = [1.5, 2.5, 3.0, 4.0];
        assert!((f.call(&data[..]) - 11.0).abs() < 0.0001);
    });
}

#[test]
fn test_slice_return_subslice_len() {
    for_each_backend(|mut compiler| {
        let get_half_len = compiler.fun1("get_half_len", |ctx, arr: Var<SRef<Slice<i64>>>| {
            let half = arr.len() / 2u64;
            let out = ctx.var(u64::MAX);
            arr.get_range(0u64, half).eliminate(
                ctx,
                move |ctx, sub| ctx.store(out, sub.len()),
                |_| {},
            );
            out
        });
        let compiled = compiler.compile(get_half_len).expect("compilation failed");
        let f = compiled.as_fn();
        let data: [i64; 10] = [0; 10];
        assert_eq!(f.call(&data[..]), 5);
    });
}

#[test]
fn test_internal_call_preserves_fat_slice_return() {
    for_each_backend(|mut compiler| {
        // An input shorter than two is returned whole.
        let head = compiler.fun1("head", |ctx, arr: Var<RawSlice<i64>>| {
            let out = ctx.bind(arr);
            arr.get_range(0u64, 2u64)
                .eliminate(ctx, move |ctx, h| ctx.store(out, h), |_| {});
            out
        });
        let head_len = compiler.fun1("head_len", move |_ctx, arr: Var<RawSlice<i64>>| {
            call1(head, arr).len()
        });

        let compiled = compiler.compile(head_len).expect("compilation failed");
        let data = [10i64, 20, 30, 40];
        assert_eq!(compiled.call(FatSlice::from_slice(&data)), 2);
    });
}

#[test]
fn test_if_then_else_preserves_fat_slice_value() {
    for_each_backend(|mut compiler| {
        let choose_len = compiler.fun2(
            "choose_slice_len",
            |ctx, choose_head: Var<bool>, arr: Var<RawSlice<i64>>| {
                let head = ctx.bind(arr);
                let tail = ctx.bind(arr);
                arr.get_range(0u64, 1u64)
                    .eliminate(ctx, move |ctx, h| ctx.store(head, h), |_| {});
                arr.get_range(1u64, 4u64)
                    .eliminate(ctx, move |ctx, t| ctx.store(tail, t), |_| {});
                let chosen: Var<RawSlice<i64>> = ctx.bind(if_then_else(choose_head, head, tail));
                chosen.len()
            },
        );

        let compiled = compiler.compile(choose_len).expect("compilation failed");
        let data = [10i64, 20, 30, 40];
        assert_eq!(compiled.call(true, FatSlice::from_slice(&data)), 1);
        assert_eq!(compiled.call(false, FatSlice::from_slice(&data)), 3);
    });
}

#[test]
fn test_coption_preserves_fat_slice_payload() {
    for_each_backend(|mut compiler| {
        let some_len = compiler.fun1("some_slice_len", |ctx, arr: Var<RawSlice<i64>>| {
            let value: Var<RawSlice<i64>> = ctx.bind(unwrap_or(c_some(arr), arr));
            value.len()
        });

        let data = [1i64, 2, 3, 4];
        let input = FatSlice::from_slice(&data);
        assert_eq!(compiler.compile(some_len).unwrap().call(input), 4);
    });
    for_each_backend(|mut compiler| {
        let none_len = compiler.fun1("none_slice_len", |ctx, arr: Var<RawSlice<i64>>| {
            let value: Var<RawSlice<i64>> = ctx.bind(unwrap_or(c_none::<RawSlice<i64>>(), arr));
            value.len()
        });

        let data = [1i64, 2, 3, 4];
        let input = FatSlice::from_slice(&data);
        assert_eq!(compiler.compile(none_len).unwrap().call(input), 4);
    });
}

#[test]
fn test_slice_element_can_be_a_fat_slice() {
    for_each_backend(|mut compiler| {
        let inner_len = compiler.fun1(
            "inner_slice_len",
            |ctx, outer: Var<RawSlice<RawSlice<i64>>>| {
                let len = ctx.var(u64::MAX);
                // SAFETY: the test keeps both levels of descriptors alive and unmutated.
                unsafe { outer.assume_shared() }.with_indices(ctx, |ctx, outer| {
                    outer.check(ctx, 1u64, |ctx, i| {
                        let inner: Var<RawSlice<i64>> = ctx.bind(outer.get(i));
                        ctx.store(len, inner.len());
                    });
                });
                len
            },
        );

        let first = [1i64];
        let second = [2i64, 3, 4];
        let inners = [FatSlice::from_slice(&first), FatSlice::from_slice(&second)];
        let outer = FatSlice::from_slice(&inners);
        assert_eq!(compiler.compile(inner_len).unwrap().call(outer), 3);
    });
}

#[test]
fn test_partition_point_matches_std() {
    for_each_backend(|mut compiler| {
        let lower_bound = compiler.fun2(
            "lower_bound",
            |ctx, values: Var<SRef<Slice<i64>>>, key: Var<i64>| {
                values.partition_point(ctx, |_ctx, value| lt(value, key))
            },
        );
        let lower_bound = compiler.compile(lower_bound).expect("compilation failed");

        let inputs: [&[i64]; 6] = [
            &[],
            &[5],
            &[1, 2, 3],
            &[1, 1, 1, 1],
            &[1, 3, 3, 3, 7, 9],
            &[-4, 0, 0, 8],
        ];
        for values in inputs {
            for key in -5..=10 {
                let expected = values.partition_point(|&value| value < key) as u64;
                assert_eq!(
                    lower_bound.call(values, key),
                    expected,
                    "{values:?} < {key}"
                );
            }
        }
    });
}

#[repr(C)]
#[derive(StagedType, Copy, Clone)]
pub struct Stamp {
    #[staged(i64)]
    t: i64,
    #[staged(u64)]
    i: u64,
}

#[test]
fn test_partition_point_on_struct_field() {
    for_each_backend(|mut compiler| {
        let first_at_or_after = compiler.fun2(
            "first_at_or_after",
            |ctx, stamps: Var<SRef<Slice<Stamp>>>, t: Var<i64>| {
                stamps.partition_point(ctx, |_ctx, stamp| lt(stamp.get(StampType::t()), t))
            },
        );
        let first_at_or_after = compiler
            .compile(first_at_or_after)
            .expect("compilation failed");

        let stamps: Vec<Stamp> = [(1, 0), (1, 1), (4, 0), (6, 2), (6, 3)]
            .into_iter()
            .map(|(t, i)| Stamp { t, i })
            .collect();
        for t in 0..=7 {
            let expected = stamps.partition_point(|stamp| stamp.t < t) as u64;
            assert_eq!(first_at_or_after.call(&stamps[..], t), expected, "t = {t}");
        }
    });
}

/// Sorted values: a narrow range forces duplicates, the full range covers the extremes.
fn sorted_i64s() -> impl Strategy<Value = Vec<i64>> {
    let values = prop_oneof![-8i64..8, any::<i64>()];
    prop::collection::vec(values, 0..64).prop_map(|mut values| {
        values.sort();
        values
    })
}

fn run_cases<S: Strategy>(strategy: S, test: impl Fn(S::Value) -> Result<(), TestCaseError>) {
    TestRunner::new(ProptestConfig::with_cases(512))
        .run(&strategy, test)
        .unwrap();
}

#[test]
fn proptest_partition_point_lower_bound() {
    for_each_backend(|mut compiler| {
        let lower_bound = compiler.fun2(
            "lower_bound",
            |ctx, values: Var<SRef<Slice<i64>>>, key: Var<i64>| {
                values.partition_point(ctx, |_ctx, value| lt(value, key))
            },
        );
        let lower_bound = compiler.compile(lower_bound).expect("compilation failed");

        let key = prop_oneof![-10i64..10, any::<i64>()];
        run_cases((sorted_i64s(), key), |(values, key)| {
            let expected = values.partition_point(|&value| value < key) as u64;
            prop_assert_eq!(lower_bound.call(&values[..], key), expected);
            Ok(())
        });
    });
}

#[test]
fn proptest_partition_point_any_partition() {
    // Not an ordering: `pred` is a flag that holds for a prefix of arbitrary length.
    for_each_backend(|mut compiler| {
        let split = compiler.fun1("split", |ctx, flags: Var<SRef<Slice<u64>>>| {
            flags.partition_point(ctx, |_ctx, flag| eq(flag, 1u64))
        });
        let split = compiler.compile(split).expect("compilation failed");

        run_cases(
            (0usize..200).prop_flat_map(|len| (Just(len), 0..=len)),
            |(len, prefix)| {
                let flags: Vec<u64> = (0..len).map(|i| u64::from(i < prefix)).collect();
                prop_assert_eq!(split.call(&flags[..]), prefix as u64);
                Ok(())
            },
        );
    });
}

#[test]
fn proptest_partition_point_on_struct_field() {
    for_each_backend(|mut compiler| {
        let first_at_or_after = compiler.fun2(
            "first_at_or_after",
            |ctx, stamps: Var<SRef<Slice<Stamp>>>, t: Var<i64>| {
                stamps.partition_point(ctx, |_ctx, stamp| lt(stamp.get(StampType::t()), t))
            },
        );
        let first_at_or_after = compiler
            .compile(first_at_or_after)
            .expect("compilation failed");

        run_cases((sorted_i64s(), -10i64..10), |(ts, t)| {
            let stamps: Vec<Stamp> = ts
                .iter()
                .enumerate()
                .map(|(i, &t)| Stamp { t, i: i as u64 })
                .collect();
            let expected = stamps.partition_point(|stamp| stamp.t < t) as u64;
            prop_assert_eq!(first_at_or_after.call(&stamps[..], t), expected);
            Ok(())
        });
    });
}
