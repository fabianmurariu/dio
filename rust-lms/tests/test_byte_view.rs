//! `ByteView<K>`: Arrow byte views as staged `&str` / `&[u8]`. Every operation is
//! checked against Rust's on the bytes, over values of every length class (empty,
//! inside the prefix, inline, just past inline, long), in two pools: the same long
//! string has a different `(buf_idx, offset)` and a different table in each, so equality
//! and order cannot lean on where a value is stored.

use rust_lms::prelude::*;

mod common;
use common::for_each_backend;

/// Byte strings of every length class, and the pairs that trip a careless compare: equal
/// prefixes of different lengths, a NUL after a prefix, a difference only in the last
/// byte, multi-byte UTF-8 and bytes `>= 0x80`.
const STRINGS: &[&str] = &[
    "",
    "a",
    "ab",
    "abc",
    "abcd",
    "abcde",
    "bar",
    "bar\0",
    "b",
    "z",
    "é",
    "zé",
    "twelve bytes",
    "twelve bytez",
    "thirteen byte",
    "thirteen bytes",
    "a string long enough to span words",
    "a string long enough to span wordz",
    "a string long enough to span words and more",
    "a string long enough",
    "日本語のテキスト",
    "日本語のテキストと",
    "\u{80}\u{7ff}\u{800}\u{ffff}\u{10000}",
    "abcdefghijklmnopqrstuvwxyz",
    "abcdefghijklmnopqrstuvwxyA",
    "abcdéfghijklmnop",
    "abcdzfghijklmnop",
];

/// Raw bytes, not UTF-8: high bits set, zeros, `0xff`.
const BYTES: &[&[u8]] = &[
    b"",
    b"\x00",
    b"\x7f",
    b"\x80",
    b"\xff",
    b"\xff\xff\xff\xff\x00",
    b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c",
    b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d",
    b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x80",
    b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10\x11\x12\x13\xff",
    b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10\x11\x12\x13\x00",
    // Long, one prefix, differing in the first byte of the first word after it.
    b"\x01\x02\x03\x04\x80\x06\x07\x08\x09\x0a\x0b\x0c\x0d",
    b"\x01\x02\x03\x04\x7f\x06\x07\x08\x09\x0a\x0b\x0c\x0d",
];

/// A pool holding `values`, small blocks so that later values land in later blocks, and
/// each value's view. The first pool starts with filler so offsets differ between pools.
fn pool_of(values: &[&[u8]], filler: usize) -> (BytesPool, Vec<u128>) {
    let mut pool = BytesPool::with_block_size(48);
    if filler > 0 {
        pool.append(&vec![b'#'; filler]);
    }
    let views = values.iter().map(|v| pool.append(v)).collect();
    (pool, views)
}

/// `view`, one of `pool`'s, as a kernel argument of kind `K`.
fn value<K: ByteKind>(pool: &BytesPool, view: u128) -> RawByteView<'_, K> {
    pool.value(view).expect("a view of the pool, of its kind")
}

fn strings() -> Vec<&'static [u8]> {
    STRINGS.iter().map(|s| s.as_bytes()).collect()
}

/// `-1`, `0` or `1`, as `compare` returns.
fn sign(o: std::cmp::Ordering) -> i8 {
    o as i8
}

/// Every pair of `values`, the left from one pool and the right from another, through a
/// compiled `f(a, b)`, against `host(a, b)`.
fn each_pair<K, R, V>(
    values: &[&[u8]],
    f: impl Fn(&Ctx, Var<ByteView<K>>, Var<ByteView<K>>) -> Var<R> + Copy + 'static,
    host: impl Fn(&[u8], &[u8]) -> V,
) where
    K: ByteKind,
    R: StagedType + for<'c> RuntimeResult<Output<'c> = V> + 'static,
    V: PartialEq + std::fmt::Debug,
{
    let (left, left_views) = pool_of(values, 0);
    let (right, right_views) = pool_of(values, 17);
    // The long values are stored at different places in the two pools: check it.
    assert!(left_views.iter().zip(&right_views).any(|(l, r)| l != r));
    for_each_backend(|mut compiler| {
        let fun = compiler.fun2(
            "pair",
            move |ctx, a: Var<ByteView<K>>, b: Var<ByteView<K>>| f(ctx, a, b),
        );
        let compiled = compiler.compile(fun).expect("compile");
        let fun = compiled.as_fn();
        for (a, &va) in values.iter().zip(&left_views) {
            for (b, &vb) in values.iter().zip(&right_views) {
                let got = fun.call(value(&left, va), value(&right, vb));
                assert_eq!(got, host(a, b), "{:?} vs {:?}", show(a), show(b));
            }
        }
    });
}

fn show(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn equality_is_byte_equality() {
    each_pair::<Utf8, bool, _>(&strings(), |ctx, a, b| a.bytes_eq(ctx, b), |a, b| a == b);
    each_pair::<Binary, bool, _>(BYTES, |ctx, a, b| a.bytes_eq(ctx, b), |a, b| a == b);
}

#[test]
fn order_is_byte_order() {
    each_pair::<Utf8, i8, _>(
        &strings(),
        |ctx, a, b| a.compare(ctx, b),
        |a, b| sign(a.cmp(b)),
    );
    each_pair::<Binary, i8, _>(BYTES, |ctx, a, b| a.compare(ctx, b), |a, b| sign(a.cmp(b)));
}

#[test]
fn starts_with_ends_with_and_contains_match_rust() {
    let strings = strings();
    each_pair::<Utf8, bool, _>(
        &strings,
        |ctx, a, b| a.starts_with(ctx, b),
        |a, b| a.starts_with(b),
    );
    each_pair::<Utf8, bool, _>(
        &strings,
        |ctx, a, b| a.ends_with(ctx, b),
        |a, b| a.ends_with(b),
    );
    each_pair::<Utf8, bool, _>(
        &strings,
        |ctx, a, b| a.contains(ctx, b),
        |a, b| b.is_empty() || a.windows(b.len()).any(|w| w == b),
    );
    each_pair::<Binary, bool, _>(
        BYTES,
        |ctx, a, b| a.starts_with(ctx, b),
        |a, b| a.starts_with(b),
    );
}

/// Needles found at each position of a long haystack, and ones that only nearly occur.
#[test]
fn contains_finds_needles_anywhere() {
    let hay: &[u8] = b"the quick brown fox jumps over the lazy dog";
    let mut values = vec![hay];
    for (start, len) in [
        (0, 3),
        (4, 5),
        (10, 13),
        (30, 13),
        (40, 3),
        (0, 43),
        (35, 8),
    ] {
        values.push(&hay[start..start + len]);
    }
    values.extend([
        &b"lazy cat"[..],
        b"the quick brown fox jumps over the lazy dogs",
        b"dog ",
    ]);
    each_pair::<Utf8, bool, _>(
        &values,
        |ctx, a, b| a.contains(ctx, b),
        |a, b| b.is_empty() || a.windows(b.len()).any(|w| w == b),
    );
}

#[test]
fn lengths_count_bytes_and_characters() {
    let (pool, views) = pool_of(&strings(), 5);
    for_each_backend(|mut compiler| {
        let utf8_len = compiler.extern_fn::<Utf8LenExtern>();
        let fun = compiler.fun1("lens", move |ctx, s: Var<Str>| {
            // Characters in the high half, bytes in the low.
            let chars = s.len(ctx, utf8_len);
            (chars << 32u64) | s.byte_len()
        });
        let compiled = compiler.compile(fun).expect("compile");
        let fun = compiled.as_fn();
        for (s, &view) in STRINGS.iter().zip(&views) {
            let want = ((s.chars().count() as u64) << 32) | s.len() as u64;
            assert_eq!(fun.call(value(&pool, view)), want, "{s:?}");
        }
    });
}

/// A literal baked in as a constant meets a parameter, and literals added while staging
/// do not move the ones added before: each is kept by the executable.
#[test]
fn a_literal_compares_with_a_value() {
    let (pool, views) = pool_of(&strings(), 0);
    for text in ["short", "a literal longer than twelve"] {
        for_each_backend(|mut compiler| {
            let fun = compiler.fun1("vs_literal", |ctx, s: Var<Str>| {
                let literal = ctx.bind(str_literal(text));
                // Another long literal, added after: `literal` must not move.
                let _ = ctx.bind(str_literal("another long literal, never read"));
                s.compare(ctx, literal)
            });
            let compiled = compiler.compile(fun).expect("compile");
            let fun = compiled.as_fn();
            for (s, &view) in strings().iter().zip(&views) {
                assert_eq!(
                    fun.call(value(&pool, view)),
                    sign(s.cmp(&text.as_bytes())),
                    "{:?}",
                    show(s)
                );
            }
        });
    }
}

/// A view and its table read from memory, as a kernel reads an Arrow array's row: the
/// view from a slice of views, the table a parameter.
#[test]
fn a_view_is_read_from_a_column() {
    let (pool, views) = pool_of(&strings(), 3);
    for_each_backend(|mut compiler| {
        // How many rows equal row 0 or start with row 1.
        let fun = compiler.fun2(
            "rows",
            move |ctx, rows: Var<SRef<Slice<u128>>>, table: Var<SRef<Slice<ByteBuffer>>>| {
                let first = row_at(ctx, ctx.bind(rows.get_or(0u64, 0u128)), table);
                let second = row_at(ctx, ctx.bind(rows.get_or(1u64, 0u128)), table);
                let n = ctx.var(0u64);
                rows.staged_iter().for_each(ctx, |ctx, view| {
                    let s = row_at(ctx, view, table);
                    let hit = s.bytes_eq(ctx, first) | s.starts_with(ctx, second);
                    ctx.if_then(hit, |ctx| ctx.store(n, n + 1u64));
                });
                n
            },
        );
        let compiled = compiler.compile(fun).expect("compile");
        let strings = strings();
        let want = strings
            .iter()
            .filter(|s| **s == strings[0] || s.starts_with(strings[1]))
            .count() as u64;
        assert_eq!(compiled.as_fn().call(&views, pool.buffers()), want);
    });
}

/// A row's `view` against `table` (a missing row's 0 is the empty inline view).
fn row_at(ctx: &Ctx, view: Var<u128>, table: Var<SRef<Slice<ByteBuffer>>>) -> Var<Str> {
    // SAFETY: the rows are `STRINGS`, UTF-8.
    ctx.bind(unsafe { ByteView::<Utf8>::from_parts(view, table) })
}

/// A string is an item like any `Copy` value: the greatest of a column, by byte order.
#[test]
fn a_view_is_an_iterator_item() {
    let (pool, views) = pool_of(&strings(), 0);
    let values: Vec<RawByteView<Utf8>> = views.iter().map(|&v| value(&pool, v)).collect();
    for_each_backend(|mut compiler| {
        let fun = compiler.fun1("greatest", |ctx, xs: Var<SRef<Slice<Str>>>| {
            // The empty string is below every other.
            let best = ctx.var(Const::<Str>::new(RawByteView::inline(b"").unwrap()));
            xs.staged_iter().for_each(ctx, move |ctx, x| {
                let greater = gt(x.compare(ctx, best), 0i8);
                ctx.if_then(greater, |ctx| ctx.store(best, x));
            });
            best
        });
        let compiled = compiler.compile(fun).expect("compile");
        let fun = compiled.as_fn();
        let got = fun.call(&values);
        let got = got.bytes();
        assert_eq!(got, strings().into_iter().max().unwrap());
    });
}

/// The words `words` yields, on the host: a short value's 12 bytes zero padded, as
/// two words; a long value's 8 at a time, the last its final 8 bytes.
fn words(bytes: &[u8]) -> Vec<u64> {
    let word = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    if bytes.len() <= 12 {
        let mut data = [0u8; 16];
        data[..bytes.len()].copy_from_slice(bytes);
        return vec![word(&data[..8]), word(&data[8..])];
    }
    let mut out: Vec<u64> = (0..bytes.len() - 8)
        .step_by(8)
        .map(|i| word(&bytes[i..i + 8]))
        .collect();
    out.push(word(&bytes[bytes.len() - 8..]));
    out
}

/// A fold that depends on the order of its words and on every bit of each.
fn mix(acc: u64, word: u64) -> u64 {
    (acc ^ word)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .rotate_left(17)
}

/// `words` yields the words of a value, wherever its bytes are stored, in order.
#[test]
fn words_yields_every_word_in_order() {
    let values: Vec<&[u8]> = strings().into_iter().chain(BYTES.iter().copied()).collect();
    for filler in [0, 17] {
        let (pool, views) = pool_of(&values, filler);
        for_each_backend(|mut compiler| {
            let fun = compiler.fun1("fold", move |ctx, s: Var<ByteView<Binary>>| {
                s.words(ctx).fold(ctx, 7u64, |ctx, acc, word| {
                    let mixed = ctx.bind((acc ^ word) * 0x9e37_79b9_7f4a_7c15u64);
                    ctx.bind((mixed << 17u64) | (mixed >> 47u64))
                })
            });
            let compiled = compiler.compile(fun).expect("compile");
            let fun = compiled.as_fn();
            for (bytes, &view) in values.iter().zip(&views) {
                let want = words(bytes).into_iter().fold(7, mix);
                assert_eq!(fun.call(value(&pool, view)), want, "{:?}", show(bytes));
            }
        });
    }
}

/// A kernel that reads `view`'s bytes against `table`, and returns its length.
fn read_long(
    mut compiler: Compiler,
) -> Compiled<rust_lms::func::FunType2<u128, SRef<Slice<ByteBuffer>>, u64>> {
    let f = compiler.fun2(
        "read_long",
        |ctx, view: Var<u128>, table: Var<SRef<Slice<ByteBuffer>>>| {
            let s = ctx.bind(ByteView::<Binary>::from_parts(view, table));
            let _ = s.long_data(ctx);
            s.byte_len()
        },
    );
    compiler.compile(f).expect("compile")
}

/// The views of `read_long`'s cases against a one-block pool: one inside, one naming a
/// block past the table, one running past the end of its block.
fn long_views(pool: &mut BytesPool) -> [u128; 3] {
    let inside = pool.append(b"a value longer than a view");
    [
        inside,
        make_view(b"a value longer than a view", 1, 0),
        make_view(b"a value longer than a view", 0, 60),
    ]
}

fn trap_backends() -> Vec<(&'static str, rust_lms::compiler::JitBackend)> {
    vec![
        ("cranelift", rust_lms::compiler::JitBackend::Cranelift),
        #[cfg(feature = "llvm")]
        ("llvm", rust_lms::compiler::JitBackend::Llvm),
    ]
}

/// A view a kernel did not get from its table's owner is checked before its bytes are
/// read: inside the table it reads, outside it the kernel stops.
#[test]
fn a_view_outside_its_table_stops_the_kernel() {
    let mut pool = BytesPool::with_block_size(64);
    let views = long_views(&mut pool);
    if let (Ok(name), Ok(case)) = (std::env::var("TRAP_BACKEND"), std::env::var("TRAP_CASE")) {
        // The child: this call must not return.
        let backend = trap_backends()
            .into_iter()
            .find(|(n, _)| *n == name)
            .unwrap()
            .1;
        let k = read_long(Compiler::new().with_backend(backend));
        let _ = k
            .as_fn()
            .call(views[case.parse::<usize>().unwrap()], pool.buffers());
        std::process::exit(0); // reached only if the check did not stop the kernel
    }
    for_each_backend(|compiler| {
        let k = read_long(compiler);
        assert_eq!(k.as_fn().call(views[0], pool.buffers()), 26);
    });
    for (name, _) in trap_backends() {
        for case in ["1", "2"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "a_view_outside_its_table_stops_the_kernel",
                    "--nocapture",
                ])
                .env("TRAP_BACKEND", name)
                .env("TRAP_CASE", case)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .unwrap();
            assert!(
                !status.success(),
                "{name}, case {case}: the kernel read outside its table"
            );
        }
    }
}
