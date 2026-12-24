//! Cranelift backend (docs/llvm.md). The default code generator — it JITs the neutral
//! [`Backend`](crate::staged::Backend) op-stream to native machine code via Cranelift, and
//! is the companion to the [`llvm`](crate::llvm) module.
//!
//! This module holds [`CraneliftBackend`] (the `impl Backend`) and the memcpy helper the
//! `compile()` driver in `func.rs` also uses. The opaque-handle ↔ Cranelift-entity
//! conversions stay in `staged` (they touch the handles private field); this module only
//! calls them. The module/JIT *lifecycle* (building a `JITModule`, finalizing, `lookup`)
//! still lives in the `compile()` driver in `func.rs` (docs/llvm.md: the `Module`/
//! `Executable` boundary).

// Off with `llvm`: its JIT defines the GDB JIT interface's symbols too.
#[cfg(not(feature = "llvm"))]
pub(crate) mod dwarf;
#[cfg(not(feature = "llvm"))]
pub(crate) mod jit_debug;
pub(crate) mod source;

use source::InstIds;

use std::collections::HashMap;

use cranelift_codegen::{
    ir::{
        AbiParam, BlockArg, BlockCall, FuncRef, InstBuilder, JumpTableData, MemFlagsData, SigRef,
        Signature, StackSlotData, StackSlotKind, TrapCode, Value, types,
    },
    isa::TargetFrontendConfig,
};
use cranelift_frontend::{FuncInstBuilder, FunctionBuilder};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module};

use crate::{
    num::MathFn,
    staged::{
        Backend, BlockHandle, FuncRefId, LoadKind, SigRefId, SigSpec, StackSlotId, ValueId,
        VarHandle, expect_arguments,
    },
    types::{FloatCmp, IntCmp, ScalarType},
};

/// Emit an exact copy between non-overlapping, equally aligned runtime slots.
pub(crate) fn emit_copy_nonoverlapping(
    builder: &mut FunctionBuilder<'_>,
    config: TargetFrontendConfig,
    destination: Value,
    source: Value,
    size: usize,
    alignment: usize,
) {
    let alignment = u8::try_from(alignment).expect("runtime alignment exceeds u8");
    builder.emit_small_memory_copy(
        config,
        destination,
        source,
        size as u64,
        alignment,
        alignment,
        true,
        MemFlagsData::trusted(),
    );
}

/// The Cranelift implementation of [`Backend`]: owns the per-function
/// `FunctionBuilder` plus the JIT module.
pub(crate) struct CraneliftBackend<'a, 'b> {
    pub(crate) builder: &'b mut FunctionBuilder<'a>,
    pub(crate) module: &'b mut JITModule,
    /// Module-level maps (our id → Cranelift `FuncId`), shared across all functions.
    pub(crate) func_ids: &'b HashMap<usize, FuncId>,
    pub(crate) extern_func_ids: &'b HashMap<usize, FuncId>,
    /// Per-function caches of imported `FuncRef`s (a fresh backend is built per function).
    pub(crate) func_ref_cache: HashMap<usize, FuncRef>,
    pub(crate) extern_ref_cache: HashMap<usize, FuncRef>,
    /// Imported signatures retain their neutral types, which Cranelift's `I8`/`I64`
    /// representation cannot recover without losing `Bool`/`Ptr` distinctions.
    pub(crate) sig_specs: HashMap<SigRef, SigSpec>,
    /// Per-function imports of the libm functions [`Backend::math`] calls, by name.
    pub(crate) math_refs: HashMap<&'static str, FuncRef>,
    /// Gives each instruction an id when readable text is kept; `None` otherwise.
    pub(crate) ids: Option<&'b mut InstIds>,
}

impl<'a, 'b> CraneliftBackend<'a, 'b> {
    /// Tags the instructions emitted from here on with a fresh id, when ids are kept.
    fn tag(&mut self) {
        if let Some(ids) = self.ids.as_deref_mut() {
            self.builder.set_srcloc(ids.next());
        }
    }

    /// The builder for one new instruction, tagged with a fresh id.
    fn ins(&mut self) -> FuncInstBuilder<'_, 'a> {
        self.tag();
        self.builder.ins()
    }
}

/// The name a kernel imports libm's `name` by, out of the way of the kernel's own
/// functions.
pub(crate) fn math_import(name: &str) -> String {
    format!("__rust_lms_{name}")
}

/// Encode a `Vec<BlockArg>` from opaque `ValueId`s for a branch/jump.
fn block_args(args: &[ValueId]) -> Vec<BlockArg> {
    args.iter()
        .map(|&v| BlockArg::Value(v.cranelift()))
        .collect()
}

impl<'a, 'b> Backend for CraneliftBackend<'a, 'b> {
    // ---- constants ----
    fn iconst(&mut self, ty: ScalarType, imm: i64) -> ValueId {
        if ty == ScalarType::I128 {
            let v = self.ins().iconst(types::I64, imm);
            return ValueId::from_cranelift(self.ins().sextend(types::I128, v), ty);
        }
        ValueId::from_cranelift(self.ins().iconst(ty.to_cranelift(), imm), ty)
    }
    fn null_ptr(&mut self) -> ValueId {
        ValueId::from_cranelift(self.ins().iconst(types::I64, 0), ScalarType::Ptr)
    }
    fn f64const(&mut self, v: f64) -> ValueId {
        ValueId::from_cranelift(self.ins().f64const(v), ScalarType::F64)
    }
    fn f32const(&mut self, v: f32) -> ValueId {
        ValueId::from_cranelift(self.ins().f32const(v), ScalarType::F32)
    }
    // ---- integer arithmetic ----
    fn iadd(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().iadd(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn isub(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().isub(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn imul(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().imul(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn sdiv(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().sdiv(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn udiv(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().udiv(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn srem(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().srem(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn urem(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().urem(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn smulhi(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.builder.ins().smulhi(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn umulhi(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.builder.ins().umulhi(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    // ---- float arithmetic ----
    fn fadd(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().fadd(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn fsub(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().fsub(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn fmul(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().fmul(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn fdiv(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().fdiv(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn sqrt(&mut self, a: ValueId) -> ValueId {
        ValueId::from_cranelift(self.ins().sqrt(a.cranelift()), a.scalar_type())
    }
    fn fabs(&mut self, a: ValueId) -> ValueId {
        ValueId::from_cranelift(self.ins().fabs(a.cranelift()), a.scalar_type())
    }
    fn iabs(&mut self, a: ValueId) -> ValueId {
        ValueId::from_cranelift(self.ins().iabs(a.cranelift()), a.scalar_type())
    }
    fn math(&mut self, f: MathFn, args: &[ValueId]) -> ValueId {
        let ty = args[0].scalar_type();
        expect_arguments("math", args, &vec![ty; f.arity()]);
        let name = f.symbol(ty);
        let func_ref = match self.math_refs.get(name) {
            Some(&func_ref) => func_ref,
            None => {
                let mut signature = self.module.make_signature();
                (signature.params).extend(args.iter().map(|_| AbiParam::new(ty.to_cranelift())));
                signature.returns.push(AbiParam::new(ty.to_cranelift()));
                let id = (self.module)
                    .declare_function(&math_import(name), Linkage::Import, &signature)
                    .expect("a libm function has one signature");
                let func_ref = self.module.declare_func_in_func(id, self.builder.func);
                self.math_refs.insert(name, func_ref);
                func_ref
            }
        };
        let args: Vec<Value> = args.iter().map(|&v| v.cranelift()).collect();
        let inst = self.ins().call(func_ref, &args);
        ValueId::from_cranelift(self.builder.inst_results(inst)[0], ty)
    }
    // ---- bitwise / shift ----
    fn band(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().band(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn bor(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().bor(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn bxor(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().bxor(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn ishl(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().ishl(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn sshr(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().sshr(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn ushr(&mut self, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().ushr(a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    fn ctz(&mut self, a: ValueId) -> ValueId {
        ValueId::from_cranelift(self.ins().ctz(a.cranelift()), a.scalar_type())
    }
    fn clz(&mut self, a: ValueId) -> ValueId {
        ValueId::from_cranelift(self.ins().clz(a.cranelift()), a.scalar_type())
    }
    fn popcnt(&mut self, a: ValueId) -> ValueId {
        ValueId::from_cranelift(self.ins().popcnt(a.cranelift()), a.scalar_type())
    }
    fn bswap(&mut self, a: ValueId) -> ValueId {
        ValueId::from_cranelift(self.ins().bswap(a.cranelift()), a.scalar_type())
    }
    // ---- compare / select ----
    fn icmp(&mut self, cc: IntCmp, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins()
                .icmp(cc.to_cranelift(), a.cranelift(), b.cranelift()),
            ScalarType::Bool,
        )
    }
    fn icmp_imm(&mut self, cc: IntCmp, a: ValueId, imm: i64) -> ValueId {
        ValueId::from_cranelift(
            self.ins().icmp_imm_s(cc.to_cranelift(), a.cranelift(), imm),
            ScalarType::Bool,
        )
    }
    fn fcmp(&mut self, cc: FloatCmp, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins()
                .fcmp(cc.to_cranelift(), a.cranelift(), b.cranelift()),
            ScalarType::Bool,
        )
    }
    fn select(&mut self, cond: ValueId, a: ValueId, b: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins()
                .select(cond.cranelift(), a.cranelift(), b.cranelift()),
            a.scalar_type(),
        )
    }
    // ---- casts ----
    fn sextend(&mut self, to: ScalarType, v: ValueId) -> ValueId {
        ValueId::from_cranelift(self.ins().sextend(to.to_cranelift(), v.cranelift()), to)
    }
    fn uextend(&mut self, to: ScalarType, v: ValueId) -> ValueId {
        ValueId::from_cranelift(self.ins().uextend(to.to_cranelift(), v.cranelift()), to)
    }
    fn bool_to_int(&mut self, to: ScalarType, v: ValueId) -> ValueId {
        // A `Bool` is an `i8` holding 0 or 1: already an 8-bit int, else zero-extended.
        if to.to_cranelift() == v.scalar_type().to_cranelift() {
            ValueId::from_cranelift(v.cranelift(), to)
        } else {
            ValueId::from_cranelift(self.ins().uextend(to.to_cranelift(), v.cranelift()), to)
        }
    }
    fn ireduce(&mut self, to: ScalarType, v: ValueId) -> ValueId {
        ValueId::from_cranelift(self.ins().ireduce(to.to_cranelift(), v.cranelift()), to)
    }
    fn iconcat(&mut self, lo: ValueId, hi: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().iconcat(lo.cranelift(), hi.cranelift()),
            ScalarType::I128,
        )
    }
    fn fcvt_from_sint(&mut self, to: ScalarType, v: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().fcvt_from_sint(to.to_cranelift(), v.cranelift()),
            to,
        )
    }
    fn fcvt_from_uint(&mut self, to: ScalarType, v: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().fcvt_from_uint(to.to_cranelift(), v.cranelift()),
            to,
        )
    }
    fn fpromote(&mut self, to: ScalarType, v: ValueId) -> ValueId {
        ValueId::from_cranelift(self.ins().fpromote(to.to_cranelift(), v.cranelift()), to)
    }
    fn bitcast(&mut self, to: ScalarType, v: ValueId) -> ValueId {
        let to_ty = to.to_cranelift();
        // Neutral types that differ (e.g. `Ptr` vs `I64`) can still lower to the
        // same Cranelift type; a same-type `bitcast` is invalid IR, so no-op it.
        if self.builder.func.dfg.value_type(v.cranelift()) == to_ty {
            return v.with_type(to);
        }
        ValueId::from_cranelift(
            self.ins()
                .bitcast(to_ty, MemFlagsData::new(), v.cranelift()),
            to,
        )
    }
    // ---- memory ----
    fn load(&mut self, ty: ScalarType, ptr: ValueId, offset: i32, kind: LoadKind) -> ValueId {
        // `readonly + notrap + can_move` is what makes a load pure for the e-graph
        // (`is_pure_for_egraph`): removable, mergeable and movable.
        let flags = match kind {
            LoadKind::Plain => MemFlagsData::trusted(),
            LoadKind::Invariant => MemFlagsData::trusted().with_readonly().with_can_move(),
        };
        ValueId::from_cranelift(
            self.ins()
                .load(ty.to_cranelift(), flags, ptr.cranelift(), offset),
            ty,
        )
    }
    fn load_unaligned(
        &mut self,
        ty: ScalarType,
        ptr: ValueId,
        offset: i32,
        kind: LoadKind,
    ) -> ValueId {
        // `trusted()` without `aligned`.
        let flags = match kind {
            LoadKind::Plain => MemFlagsData::new().with_notrap(),
            LoadKind::Invariant => MemFlagsData::new()
                .with_notrap()
                .with_readonly()
                .with_can_move(),
        };
        ValueId::from_cranelift(
            self.ins()
                .load(ty.to_cranelift(), flags, ptr.cranelift(), offset),
            ty,
        )
    }
    fn store(&mut self, val: ValueId, ptr: ValueId, offset: i32) {
        self.ins().store(
            MemFlagsData::trusted(),
            val.cranelift(),
            ptr.cranelift(),
            offset,
        );
    }
    fn store_unaligned(&mut self, val: ValueId, ptr: ValueId, offset: i32) {
        // `trusted()` without `aligned`.
        self.builder.ins().store(
            MemFlagsData::new().with_notrap(),
            val.cranelift(),
            ptr.cranelift(),
            offset,
        );
    }
    fn stack_addr(&mut self, slot: StackSlotId, offset: i32) -> ValueId {
        ValueId::from_cranelift(
            self.ins().stack_addr(types::I64, slot.cranelift(), offset),
            ScalarType::Ptr,
        )
    }
    fn alloc_stack_slot(&mut self, size: u32, align_shift: u8) -> StackSlotId {
        let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            size,
            align_shift,
        ));
        StackSlotId::from_cranelift(slot)
    }
    fn copy_nonoverlapping(&mut self, dst: ValueId, src: ValueId, size: usize, align: usize) {
        let config = self.module.isa().frontend_config();
        self.tag();
        emit_copy_nonoverlapping(
            self.builder,
            config,
            dst.cranelift(),
            src.cranelift(),
            size,
            align,
        );
    }
    // ---- pointers (semantic; §8b) ----
    fn ptr_offset_bytes(&mut self, ptr: ValueId, offset: ValueId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().iadd(ptr.cranelift(), offset.cranelift()),
            ScalarType::Ptr,
        )
    }
    fn ptr_offset_const(&mut self, ptr: ValueId, bytes: i64) -> ValueId {
        ValueId::from_cranelift(
            self.ins().iadd_imm_s(ptr.cranelift(), bytes),
            ScalarType::Ptr,
        )
    }
    fn addr_to_ptr(&mut self, addr: ValueId) -> ValueId {
        addr.with_type(ScalarType::Ptr)
    }
    // ---- blocks & control flow ----
    fn create_block(&mut self) -> BlockHandle {
        BlockHandle::from_cranelift(self.builder.create_block())
    }
    fn append_block_param(&mut self, block: BlockHandle, ty: ScalarType) -> ValueId {
        ValueId::from_cranelift(
            self.builder
                .append_block_param(block.cranelift(), ty.to_cranelift()),
            ty,
        )
    }
    fn block_param(&mut self, block: BlockHandle, idx: usize, ty: ScalarType) -> ValueId {
        ValueId::from_cranelift(self.builder.block_params(block.cranelift())[idx], ty)
    }
    fn switch_to_block(&mut self, block: BlockHandle) {
        self.builder.switch_to_block(block.cranelift());
    }
    fn seal_block(&mut self, block: BlockHandle) {
        self.builder.seal_block(block.cranelift());
    }
    fn jump(&mut self, target: BlockHandle, args: &[ValueId]) {
        let ba = block_args(args);
        self.ins().jump(target.cranelift(), &ba);
    }
    fn brif(
        &mut self,
        cond: ValueId,
        then_block: BlockHandle,
        then_args: &[ValueId],
        else_block: BlockHandle,
        else_args: &[ValueId],
    ) {
        let ta = block_args(then_args);
        let ea = block_args(else_args);
        self.ins().brif(
            cond.cranelift(),
            then_block.cranelift(),
            &ta,
            else_block.cranelift(),
            &ea,
        );
    }
    fn trap_unless(&mut self, ok: ValueId, _message: &str) {
        self.ins().trapz(ok.cranelift(), TrapCode::unwrap_user(1));
    }
    fn br_table(&mut self, index: ValueId, default: BlockHandle, targets: &[BlockHandle]) {
        let pool = &mut self.builder.func.dfg.value_lists;
        let call = |block: BlockHandle, pool: &mut _| BlockCall::new(block.cranelift(), [], pool);
        let default = call(default, pool);
        let table: Vec<_> = targets.iter().map(|&t| call(t, pool)).collect();
        let table = self
            .builder
            .create_jump_table(JumpTableData::new(default, &table));
        self.ins().br_table(index.cranelift(), table);
    }
    // ---- variables ----
    fn declare_var(&mut self, ty: ScalarType) -> VarHandle {
        VarHandle::from_cranelift(self.builder.declare_var(ty.to_cranelift()), ty)
    }
    fn def_var(&mut self, var: VarHandle, val: ValueId) {
        self.builder.def_var(var.cranelift(), val.cranelift());
    }
    fn use_var(&mut self, var: VarHandle) -> ValueId {
        ValueId::from_cranelift(self.builder.use_var(var.cranelift()), var.scalar_type())
    }
    // ---- calls & signatures ----
    fn call(&mut self, func: FuncRefId, args: &[ValueId]) -> Option<ValueId> {
        let signature = self.builder.func.dfg.ext_funcs[func.cranelift()].signature;
        let arity = self.builder.func.dfg.signatures[signature].params.len();
        expect_arguments("call", args, &vec![ScalarType::Ptr; arity]);
        let cargs: Vec<Value> = args.iter().map(|&v| v.cranelift()).collect();
        let inst = self.ins().call(func.cranelift(), &cargs);
        self.builder
            .inst_results(inst)
            .first()
            .copied()
            .map(|value| ValueId::from_cranelift(value, func.return_type().unwrap()))
    }
    fn call_indirect(
        &mut self,
        sig: SigRefId,
        callee: ValueId,
        args: &[ValueId],
    ) -> Option<ValueId> {
        let spec = self
            .sig_specs
            .get(&sig.cranelift())
            .expect("call_indirect: imported signature is not registered");
        expect_arguments("call_indirect", args, &spec.params);
        let cargs: Vec<Value> = args.iter().map(|&v| v.cranelift()).collect();
        let inst = self
            .builder
            .ins()
            .call_indirect(sig.cranelift(), callee.cranelift(), &cargs);
        self.builder
            .inst_results(inst)
            .first()
            .copied()
            .map(|value| ValueId::from_cranelift(value, sig.return_type().unwrap()))
    }
    fn func_addr(&mut self, func: FuncRefId) -> ValueId {
        ValueId::from_cranelift(
            self.ins().func_addr(types::I64, func.cranelift()),
            ScalarType::Ptr,
        )
    }
    fn import_signature(&mut self, sig: &SigSpec) -> SigRefId {
        let mut signature = Signature::new(self.module.isa().default_call_conv());
        for param in &sig.params {
            signature.params.push(AbiParam::new(param.to_cranelift()));
        }
        if let Some(ret) = sig.ret {
            signature.returns.push(AbiParam::new(ret.to_cranelift()));
        }
        let sig_ref = self.builder.import_signature(signature);
        self.sig_specs.insert(sig_ref, sig.clone());
        SigRefId::from_cranelift(sig_ref, sig.ret)
    }
    fn declare_func(&mut self, func_id: usize) -> FuncRefId {
        if let Some(&func_ref) = self.func_ref_cache.get(&func_id) {
            return FuncRefId::from_cranelift(func_ref, None);
        }
        let cranelift_id = *self
            .func_ids
            .get(&func_id)
            .unwrap_or_else(|| panic!("Function {func_id} not found in func map"));
        let func_ref = self
            .module
            .declare_func_in_func(cranelift_id, self.builder.func);
        self.func_ref_cache.insert(func_id, func_ref);
        FuncRefId::from_cranelift(func_ref, None)
    }
    fn declare_extern_func(&mut self, extern_id: usize) -> FuncRefId {
        if let Some(&func_ref) = self.extern_ref_cache.get(&extern_id) {
            return FuncRefId::from_cranelift(func_ref, None);
        }
        let cranelift_id = *self
            .extern_func_ids
            .get(&extern_id)
            .unwrap_or_else(|| panic!("Extern function {extern_id} not found"));
        let func_ref = self
            .module
            .declare_func_in_func(cranelift_id, self.builder.func);
        self.extern_ref_cache.insert(extern_id, func_ref);
        FuncRefId::from_cranelift(func_ref, None)
    }
}
