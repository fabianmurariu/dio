//! LLVM/MLIR backend (docs/llvm.md, Phase 1+).
//!
//! **Feature-gated behind `--features llvm`.** This module is the second code
//! generator alongside Cranelift. It needs a system LLVM/MLIR 22 install reachable
//! through melior / mlir-sys (set `MLIR_SYS_220_PREFIX`), so it is compiled *only*
//! when the `llvm` feature is on — the default pure-Rust Cranelift build never pulls
//! melior in.
//!
//! ## Where this is
//!
//! Phase -1 (the `mlir-spike/` crate) proved the JIT/ABI/lowering pipeline against
//! *textual* MLIR. This module proves the same pipeline built **programmatically** through
//! melior's op builders — the alpha-API risk the spike deliberately skipped:
//!
//! - [`make_context`] — the known-good context/dialect/translation setup (from the spike).
//! - [`MlirBackend`] (in [`backend`]) — the MLIR implementation of the shared
//!   [`crate::staged::Backend`] trait: the full op surface (constants, arithmetic, compares,
//!   `select`, casts, memory with a `StackSlotId` model, pointer ops, variables + `cf`
//!   control flow, and id-based calls/externs). The MLIR analogue of `CraneliftBackend`.
//! - [`assemble`] — the MLIR half of `func::compile`: builds `__main__` + the helper functions
//!   (each via the *shared neutral* `emit_function_body` under the storage-pointer ABI),
//!   assembles them into one module, JITs, and returns an [`MlirExecutable`] + the `__main__`
//!   pointer. This is what `Compiler::with_backend(JitBackend::Llvm).compile(..)` routes to —
//!   the public API running the neutral AST through MLIR, differential-tested against Cranelift.
//!
//! ## The value arena (docs/llvm.md §9 — confirmed)
//!
//! The index in each typed [`crate::staged::ValueId`] maps to an MLIR value arena slot.
//! melior's `Value<'c, 'a>` is `#[repr(transparent)]` over a lifetime-free
//! `mlir_sys::MlirValue`, reachable via `ValueLike::to_raw` and reconstructable via
//! `Value::from_raw`. The arena is therefore an ordinary safe `Vec`, with no
//! self-referential-struct problem: every op appends to a block and immediately stashes its
//! raw result. The neutral `ScalarType` stays on `ValueId` and is checked against MLIR when
//! the value is retrieved; it is never reconstructed from the MLIR type.

mod backend;
pub use backend::MlirBackend;

use melior::{
    Context, ExecutionEngine,
    dialect::DialectRegistry,
    ir::{
        Module,
        operation::{Operation, OperationLike},
    },
    pass::{self, PassManager},
    utility::{register_all_dialects, register_all_llvm_translations},
};

use std::collections::HashMap;

use crate::{
    compiler::CompileError,
    func::{ExternFnDef, FunDef, TypeInfo},
    jit::Brand,
    num::MathFn,
    staged::{CompilationContext, Kept, LoadKind, RawValue, ValueId},
    types::ScalarType,
};

/// The optimization level passed to `ExecutionEngine`. Must be ≥ 2 so LLVM's own
/// `mem2reg` promotes our entry-block allocas to SSA (the Phase -1 spike established
/// that mlir-sys 220 exposes no MLIR-level mem2reg constructor — see docs/llvm.md §5).
const JIT_OPT_LEVEL: usize = 2;

/// A context with all dialects and LLVM translations registered — the known-good
/// setup proven by the Phase -1 spike.
///
/// Single-threaded: a threaded context starts a thread pool of its own, and on macOS
/// every pool thread that calls `llvm::get_threadid()` leaks its thread port (LLVM 22's
/// `Threading.inc` deallocates the uninitialised `Self`, not `InitSelf`). A context per
/// compile then leaks a few ports each time, until the process meets the kernel's port
/// limit and is killed. A kernel is one module, so the pool bought nothing measurable.
pub(crate) fn make_context() -> Context {
    let registry = DialectRegistry::new();
    register_all_dialects(&registry);
    let context = Context::new();
    context.enable_multi_threading(false);
    context.append_dialect_registry(&registry);
    context.load_all_available_dialects();
    register_all_llvm_translations(&context);
    context
}

/// Lower, verify, JIT, register host `symbols`, and look up `module`'s function `name`
/// as a native pointer.
///
/// Shared tail of the JIT drivers: verify → `create_to_llvm` → verify → `ExecutionEngine`
/// → `register_symbol` (bind each extern to its host address) → `lookup`. Returns the raw
/// pointer; the caller transmutes to the concrete ABI.
fn jit_lookup(
    context: &Context,
    mut module: Module,
    name: &str,
    symbols: &[(&str, *const u8)],
) -> (ExecutionEngine, *mut ()) {
    if std::env::var_os(crate::compiler::DEBUG_IR).is_some() {
        eprintln!("=== MLIR before lowering ===\n{}", module.as_operation());
    }
    assert!(
        module.as_operation().verify(),
        "MLIR module failed verification before lowering"
    );
    let pass_manager = PassManager::new(context);
    // Iterator terminals with early exits (`take_while`/`all`) leave *unreachable* blocks
    // (no predecessors) whose `cf.br` the dialect-conversion framework skips — they survive
    // to LLVM translation and fail with "missing LLVMTranslationDialectInterface for cf.br".
    // Canonicalization does region simplification (prunes unreachable blocks) so only live
    // branches remain to lower. (Cranelift prunes these itself; MLIR needs the pass.)
    pass_manager.add_pass(pass::transform::create_canonicalizer());
    // `cf` (`cf.br`/`cf.cond_br`, emitted by loops and the surviving branches) is not reliably
    // picked up by the interface-based generic `convert-to-llvm` pass under these melior
    // bindings, so lower `cf` explicitly first — every branch becomes `llvm.br`/`llvm.cond_br`.
    pass_manager.add_pass(pass::conversion::create_control_flow_to_llvm());
    // `math` ops become LLVM intrinsics; LLVM calls libm for those with no instruction.
    pass_manager.add_pass(pass::conversion::create_math_to_llvm());
    pass_manager.add_pass(pass::conversion::create_to_llvm());
    // Resolve the `builtin.unrealized_conversion_cast`s that `func_addr` inserts (function
    // value → `llvm.ptr`) once `func.constant` has become `llvm.mlir.addressof` (docs/llvm.md §7).
    pass_manager.add_pass(pass::conversion::create_reconcile_unrealized_casts());
    pass_manager
        .run(&mut module)
        .expect("lower to the LLVM dialect");
    // The LLVM dialect, before LLVM's own passes: `ExecutionEngine` optimises it
    // internally and does not hand back the optimised IR.
    if std::env::var_os(crate::compiler::DEBUG_IR_OPT).is_some() {
        eprintln!("=== MLIR after lowering ===\n{}", module.as_operation());
    }
    assert!(
        module.as_operation().verify(),
        "MLIR module failed verification after lowering"
    );

    let engine = ExecutionEngine::new(&module, JIT_OPT_LEVEL, &[], false, false);
    // The libm calls bind to the host functions Cranelift calls, for the same results.
    let math = MathFn::symbols();
    for (symbol, address) in symbols.iter().chain(&math) {
        // SAFETY: each `address` is a real `extern "C"` fn pointer supplied by the caller,
        // matching the declared signature of the extern named `symbol`.
        unsafe {
            engine.register_symbol(symbol, *address as *mut ());
        }
    }
    let pointer = engine.lookup(name);
    assert!(
        !pointer.is_null(),
        "ExecutionEngine::lookup found no symbol"
    );
    (engine, pointer)
}

/// A JIT-compiled MLIR module whose `ExecutionEngine` owns its native code.
///
/// The MLIR C API permits the source module to be destroyed once engine creation returns;
/// the same applies to its source `Context`, so neither is retained here. `func` wraps this
/// resource in its private post-finalization `FrozenExecutable`, which supplies the audited
/// shared-ownership/threading boundary without exposing any engine methods.
pub(crate) struct MlirExecutable {
    _engine: ExecutionEngine,
}

/// Assemble a whole compilation — the `functions` (helpers) plus `__main__` — into one MLIR
/// module and JIT it, returning the executable and the native `__main__` pointer.
///
/// This is the MLIR counterpart of the Cranelift shell in `func::compile`: each function is
/// built with the uniform storage-pointer ABI (`N+1` `llvm.ptr` params, `void` return) via
/// the *shared, neutral* [`crate::func::emit_function_body`], so the AST lowers identically to
/// the Cranelift path. Internal/extern references resolve through id-aligned symbol tables
/// pre-registered on each backend; extern host addresses are bound by symbol at JIT time.
pub(crate) fn assemble(
    brand: Brand,
    functions: Vec<Option<FunDef>>,
    externs: &[ExternFnDef],
    main_return_info: &TypeInfo,
    main_body: impl FnOnce(&mut CompilationContext) -> RawValue,
) -> Result<(MlirExecutable, *const u8, Vec<Kept>), CompileError> {
    with_context(|context| {
        assemble_in(
            context,
            brand,
            functions,
            externs,
            main_return_info,
            main_body,
        )
    })
}

/// How many compiles a thread's MLIR context serves before it is replaced: a context
/// interns every type and attribute it has seen, for as long as it lives.
const CONTEXT_COMPILES: usize = 256;

thread_local! {
    /// This thread's MLIR context and how many compiles it has served.
    static CONTEXT: std::cell::Cell<Option<(Context, usize)>> = const { std::cell::Cell::new(None) };
}

/// `f` run with this thread's MLIR context, made on the thread's first compile (building
/// one costs more than a small kernel's compile) and replaced every [`CONTEXT_COMPILES`].
/// A compile never awaits, so a task does not move threads in between. A compile inside a
/// compile, or one that panics, takes a context of its own.
fn with_context<R>(f: impl FnOnce(&Context) -> R) -> R {
    let (context, compiles) = (CONTEXT.take())
        .filter(|(_, compiles)| *compiles < CONTEXT_COMPILES)
        .unwrap_or_else(|| (make_context(), 0));
    let result = f(&context);
    CONTEXT.set(Some((context, compiles + 1)));
    result
}

/// [`assemble`] in `context`.
fn assemble_in(
    context: &Context,
    brand: Brand,
    functions: Vec<Option<FunDef>>,
    externs: &[ExternFnDef],
    main_return_info: &TypeInfo,
    main_body: impl FnOnce(&mut CompilationContext) -> RawValue,
) -> Result<(MlirExecutable, *const u8, Vec<Kept>), CompileError> {
    // Id-aligned metadata so a body's `declare_func(id)`/`declare_extern_func(id)` resolves to
    // the right symbol (the storage-pointer ABI: every callee is `(ptr, …) -> void`).
    let internal_meta: Vec<Option<(String, usize)>> = functions
        .iter()
        .map(|f| {
            f.as_ref()
                .map(|d| (own_symbol(&d.name), d.param_infos.len()))
        })
        .collect();
    let extern_meta: Vec<(String, usize)> = externs
        .iter()
        .map(|e| (e.name.clone(), e.num_params))
        .collect();

    let mut ops = Vec::new();
    let mut kept = Vec::new();
    for def in functions.into_iter().flatten() {
        let (op, _) = build_function(
            context,
            &own_symbol(&def.name),
            &def.param_infos,
            &def.param_var_ids,
            def.body,
            &def.return_info,
            &internal_meta,
            &extern_meta,
            &mut kept,
            brand,
        );
        ops.push(op);
    }
    // `__main__` is a zero-argument function under the same ABI (one output pointer). Every
    // backend registers all externs, so its declaration set is the full one the module needs.
    let (main_op, extern_decls) = build_function(
        context,
        "__main__",
        &[],
        &[],
        main_body,
        main_return_info,
        &internal_meta,
        &extern_meta,
        &mut kept,
        brand,
    );
    ops.push(main_op);

    let module = backend::assemble_module(context, ops, &extern_decls);
    let symbols: Vec<(&str, *const u8)> = externs
        .iter()
        .map(|e| (e.name.as_str(), e.fn_ptr))
        .collect();
    let (engine, pointer) = jit_lookup(context, module, "__main__", &symbols);
    Ok((
        MlirExecutable { _engine: engine },
        pointer as *const u8,
        kept,
    ))
}

/// The symbol of the kernel's own function `name`, which no libm or libc name takes: LLVM
/// lowers some intrinsics to calls by those names (`llvm.pow.f32` to `powf`).
fn own_symbol(name: &str) -> String {
    format!("rust_lms.{name}")
}

/// Build one function body (`name`) into a `func.func` op under the storage-pointer ABI:
/// `N+1` `llvm.ptr` params, `void` return, body emitted by the shared neutral
/// [`crate::func::emit_function_body`]. `internal_meta`/`extern_meta` are pre-registered
/// id-aligned so the body's calls resolve to symbols.
#[allow(clippy::too_many_arguments)]
fn build_function<'c>(
    context: &'c Context,
    name: &str,
    param_infos: &[TypeInfo],
    param_var_ids: &[usize],
    body: impl FnOnce(&mut CompilationContext) -> RawValue,
    return_info: &TypeInfo,
    internal_meta: &[Option<(String, usize)>],
    extern_meta: &[(String, usize)],
    kept: &mut Vec<Kept>,
    brand: Brand,
) -> (Operation<'c>, Vec<backend::FuncDecl>) {
    let num_params = param_infos.len();
    let mut mlir = MlirBackend::new(context, vec![ScalarType::Ptr; num_params + 1]);

    // Register internal functions id-aligned (placeholder for undefined slots) and externs.
    for meta in internal_meta {
        match meta {
            Some((callee_name, callee_params)) => {
                let sig = vec![ScalarType::Ptr; callee_params + 1];
                mlir.declare_internal_func(callee_name, &sig, None);
            }
            None => {
                mlir.declare_internal_func("__undefined__", &[], None);
            }
        }
    }
    for (extern_name, extern_params) in extern_meta {
        let sig = vec![ScalarType::Ptr; extern_params + 1];
        mlir.declare_extern(extern_name, &sig, None);
    }

    let params: Vec<ValueId> = (0..=num_params).map(|i| mlir.param(i)).collect();
    {
        let mut variables = HashMap::new();
        let mut ctx = CompilationContext {
            backend: &mut mlir,
            variables: &mut variables,
            unit_value: None,
            block_params: HashMap::new(),
            loop_exit_stack: Vec::new(),
            labels: HashMap::new(),
            load_kind: LoadKind::Plain,
            declared: Vec::new(),
            scope_depth: 0,
            kept: Vec::new(),
            hoist_depth: None,
            brand,
        };
        crate::func::emit_function_body(
            &mut ctx,
            &params,
            param_infos,
            param_var_ids,
            body,
            return_info,
        );
        kept.append(&mut ctx.kept);
    }
    mlir.ret(None);
    mlir.into_function_op(name, &[])
}
