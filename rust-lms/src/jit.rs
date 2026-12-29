//! A compiler shared between threads, and the brand that keeps a compile's handles its own.
//!
//! A [`Compiler`] is one compile: its functions' bodies are closures run once, over a
//! single-threaded [`Ctx`](crate::ctx::Ctx), so it is neither shared nor reused. A [`Jit`]
//! is what outlives it: the backend, the debug settings and the Cranelift target ISA,
//! nothing that a compile changes, so any number of threads make [`Compiler`]s from one
//! `Jit` (`jit.compiler()`) and compile at once, with no lock. Each compile still builds its
//! own JIT module or execution engine, which its [`Compiled`](crate::func::Compiled) owns:
//! a kernel running touches neither the `Jit` nor any other compile.

use crate::compiler::{CompileError, Compiler, JitBackend};
use cranelift_codegen::{isa::OwnedTargetIsa, settings, settings::Configurable};
use std::sync::{
    OnceLock,
    atomic::{AtomicUsize, Ordering},
};

/// Settings and state shared by every compile made from it, on any thread: see the
/// module docs.
pub struct Jit {
    backend: JitBackend,
    debug_ir_source: bool,
    /// The Cranelift target ISA, made on the first Cranelift compile (`None` if it
    /// failed: each compile then makes its own and reports the error).
    isa: OnceLock<Option<OwnedTargetIsa>>,
}

impl Jit {
    /// Compiles for `backend`.
    pub fn new(backend: JitBackend) -> Self {
        Jit {
            backend,
            debug_ir_source: false,
            isa: OnceLock::new(),
        }
    }

    /// Keeps each function's Cranelift IR as readable text, as
    /// [`Compiler::with_debug_ir_source`] does, in every compile.
    pub fn with_debug_ir_source(mut self, on: bool) -> Self {
        self.debug_ir_source = on;
        self
    }

    /// The backend it compiles for.
    pub fn backend(&self) -> JitBackend {
        self.backend
    }

    /// A compiler for one compile with these settings, sharing the target ISA.
    pub fn compiler(&self) -> Compiler {
        let compiler = Compiler::new()
            .with_backend(self.backend)
            .with_debug_ir_source(self.debug_ir_source);
        let isa = (self.backend == JitBackend::Cranelift)
            .then(|| {
                let debug = compiler.debug_ir_source();
                self.isa.get_or_init(|| make_isa(debug).ok()).clone()
            })
            .flatten();
        compiler.with_isa(isa)
    }
}

/// The host's Cranelift target ISA. With readable text kept (`debug_ir_source`) the code
/// is unoptimised, so every line keeps its instruction id.
pub(crate) fn make_isa(debug_ir_source: bool) -> Result<OwnedTargetIsa, CompileError> {
    let jit_error = |e: &dyn std::fmt::Display| CompileError::JitError(e.to_string());
    let mut flag_builder = settings::builder();
    // Cranelift's optimiser rebuilds pure instructions without their ids, so readable
    // text is kept unoptimised: every line keeps its id, at the cost of running code
    // that differs from the optimised build's.
    let opt_level = if debug_ir_source { "none" } else { "speed" };
    let mut flags = vec![("opt_level", opt_level), ("use_colocated_libcalls", "true")];
    // The IR verifier catches malformed CLIF — mis-ordered `seal_block` above all —
    // which is worth the ~3x compile-time cost while authoring codegen, and not worth it
    // once the emitted shapes are known good. Debug builds keep the net; release builds
    // pay only for what they use.
    if !cfg!(debug_assertions) {
        flags.push(("enable_verifier", "false"));
    }
    // The Spectre guard on a jump table index (`csdb` on aarch64) protects a wasm sandbox
    // from its guest; a kernel is trusted code, and `switch` is in its hot loops.
    flags.push(("enable_table_access_spectre_mitigation", "false"));
    for (name, value) in flags {
        flag_builder.set(name, value).map_err(|e| jit_error(&e))?;
    }
    let isa_builder = cranelift_native::builder().map_err(|e| jit_error(&e))?;
    isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| jit_error(&e))
}

/// How many bits of a handle's id index its compile's tables; the bits above are the
/// compile's [`Brand`].
const INDEX_BITS: u32 = 32;
const _: () = assert!(
    usize::BITS == 64,
    "a handle id packs its brand above 32 bits"
);

/// Which compile a function or extern handle belongs to: the high bits of its id, a
/// number no other [`Compiler`] in the process has (until 2³² compilers have been made).
/// A handle used in another compile is refused while staging, before any code exists,
/// instead of resolving to that compile's function of the same index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Brand(usize);

impl Brand {
    /// A brand no earlier compiler had.
    pub(crate) fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        Brand(NEXT.fetch_add(1, Ordering::Relaxed) << INDEX_BITS)
    }

    /// The id of the handle at `index` in this compile's table.
    pub(crate) fn id(self, index: usize) -> usize {
        assert_eq!(index >> INDEX_BITS, 0, "more than 2³² handles in one compile");
        self.0 | index
    }

    /// The index of the handle `id` in this compile's table; `what` names its kind.
    ///
    /// # Panics
    ///
    /// If `id` belongs to another compile.
    pub(crate) fn index(self, id: usize, what: &str) -> usize {
        assert_eq!((id >> INDEX_BITS) << INDEX_BITS, self.0, "{what} handle {id:#x} belongs to another compile");
        id & ((1 << INDEX_BITS) - 1)
    }
}
