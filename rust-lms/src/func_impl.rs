//! Multi-parameter function support via macro generation.
//!
//! This module provides:
//! - `TypeInfo`: Runtime type information for parameters/returns
//! - `codegen_call`: Single codegen implementation for all function calls
//! - Macro-generated `FunTypeN`, `FunRefN`, `CallN` for N = 0..8

use crate::{
    staged::{CompilationContext, IntoStaged, RawValue, Staged, Value, ValueId},
    types::{ScalarType, Shape, StagedType},
};
use std::marker::PhantomData;

// =============================================================================
// TypeInfo: Runtime type information for a parameter or return value
// =============================================================================

/// Runtime type information for a single logical parameter or return value.
///
/// This captures the layout needed to marshal a value through canonical storage.
#[derive(Clone, Debug)]
pub struct TypeInfo {
    /// How the staged value is held.
    pub shape: Shape,
    /// Exact runtime size in bytes.
    pub size: u32,
    /// Exact runtime alignment in bytes.
    pub alignment: u32,
}

impl TypeInfo {
    /// Create TypeInfo from a StagedType
    pub fn from_staged_type<T: StagedType>() -> Self {
        TypeInfo {
            shape: Shape::of::<T>(),
            size: T::size_of() as u32,
            alignment: T::align_of() as u32,
        }
    }

    /// Whether the ABI passes this value as a pointer to storage the caller already holds
    /// or materializes ([`CompilationContext::materialize_value`]), rather than a scalar.
    pub(crate) fn by_pointer(&self) -> bool {
        matches!(self.shape, Shape::Leaves(_) | Shape::Memory { .. })
    }

    /// Storage-slot dimensions `(size_bytes, align_shift)` for this value's ABI
    /// slot, ready to pass to [`crate::staged::Backend::alloc_stack_slot`].
    fn slot_dims(&self) -> (u32, u8) {
        (self.size.max(1), self.alignment.trailing_zeros() as u8)
    }
}

// =============================================================================
// Codegen helpers: Single implementation for all function calls
// =============================================================================

/// Generate code for a function call.
///
/// This is THE single codegen implementation for all function calls.
/// Takes:
/// - func_id: The function's ID in the Compiler
/// - param_infos: Type info for each parameter
/// - return_info: Type info for the return value
/// - arg_values: One ABI leaf per logical parameter (storage pointer for aggregates)
pub(crate) fn codegen_call(
    ctx: &mut CompilationContext,
    func_id: usize,
    param_infos: &[TypeInfo],
    return_info: &TypeInfo,
    arg_values: &[ValueId],
) -> RawValue {
    assert_eq!(
        arg_values.len(),
        param_infos.len(),
        "Argument count mismatch: expected {}, got {}",
        param_infos.len(),
        arg_values.len()
    );

    // Declare the callee for calling (resolves our function id inside the backend).
    let func_ref = ctx.declare_func(func_id);

    // The private JIT ABI passes one storage pointer per logical argument.
    let mut call_args: Vec<ValueId> = Vec::with_capacity(arg_values.len() + 1);

    for (arg_value, param_info) in arg_values.iter().zip(param_infos.iter()) {
        if param_info.by_pointer() {
            call_args.push(*arg_value);
        } else {
            let (size, align_shift) = param_info.slot_dims();
            let stack_slot = ctx.alloc_stack_slot(size, align_shift);
            let slot_ptr = ctx.stack_addr(stack_slot, 0);
            if param_info.size != 0 {
                ctx.store(*arg_value, slot_ptr, 0);
            }
            call_args.push(slot_ptr);
        }
    }

    let (ret_size, ret_align_shift) = return_info.slot_dims();
    let result_slot = ctx.alloc_stack_slot(ret_size, ret_align_shift);
    let result_ptr = ctx.stack_addr(result_slot, 0);
    call_args.push(result_ptr);

    // Generate the call
    ctx.call(func_ref, &call_args);

    ctx.load_result(return_info.shape, result_ptr)
}

/// Codegen one call argument to its ABI leaf: a scalar passes through; a value held in
/// leaves is materialized to a stack slot and passed by pointer (the storage-pointer ABI).
pub(crate) fn materialized_arg<S: Staged>(ctx: &mut CompilationContext, arg: S) -> ValueId {
    let value = arg.codegen(ctx);
    ctx.materialize_value::<S::Out>(Value::into_raw(value))
}

/// Generate code to get a function's address (for returning function pointers)
pub(crate) fn codegen_func_addr(ctx: &mut CompilationContext, func_id: usize) -> ValueId {
    let func_ref = ctx.declare_func(func_id);
    ctx.func_addr(func_ref)
}

// =============================================================================
// Macro for generating FunTypeN, FunRefN, CallN, callN
// =============================================================================

/// Macro to generate function types for a specific arity.
///
/// Generates:
/// - `FunTypeN<T0, T1, ..., OUT>` - StagedType for function pointers
/// - `FunRefN<T0, T1, ..., OUT>` - Type-safe function reference (Copy, stores just ID)
/// - `CallN<T0, T1, ..., OUT, ARG0, ARG1, ...>` - Call expression
/// - `callN(func, arg0, arg1, ...)` - Helper to create Call expression
macro_rules! impl_fun_n {
    // Base case: zero parameters
    (0, $FunType:ident, $FunRef:ident, $Call:ident, $call_fn:ident) => {
        /// Function type marker for 0-ary functions
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $FunType<OUT> {
            _phantom: PhantomData<OUT>,
        }

        // SAFETY: a function value is one code address, a `Ptr` scalar, like the runtime
        // `extern "C" fn`.
        unsafe impl<OUT: StagedType> StagedType for $FunType<OUT> {
            type RuntimeValue = extern "C" fn() -> OUT::RuntimeValue;

            fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
        }

        /// Type-safe function reference for 0-ary functions
        #[derive(Clone, Copy)]
        pub struct $FunRef<OUT: StagedType> {
            pub(crate) id: usize,
            _phantom: PhantomData<OUT>,
        }

        impl<OUT: StagedType> $FunRef<OUT> {
            pub fn new(id: usize) -> Self {
                $FunRef {
                    id,
                    _phantom: PhantomData,
                }
            }

            pub fn id(&self) -> usize {
                self.id
            }
        }

        impl<OUT: StagedType> std::fmt::Debug for $FunRef<OUT> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}({})", stringify!($FunRef), self.id)
            }
        }

        impl<OUT: StagedType> Staged for $FunRef<OUT> {
            type Out = $FunType<OUT>;

            fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
                Value::scalar(codegen_func_addr(ctx, self.id))
            }
        }

        /// Call expression for 0-ary functions
        #[derive(Clone, Copy)]
        pub struct $Call<OUT: StagedType> {
            func: $FunRef<OUT>,
        }

        impl<OUT: StagedType> Staged for $Call<OUT> {
            type Out = OUT;

            fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
                let return_info = TypeInfo::from_staged_type::<OUT>();
                Value::from_raw(codegen_call(ctx, self.func.id, &[], &return_info, &[]))
            }
        }

        /// Create a call expression for a 0-ary function
        pub fn $call_fn<OUT: StagedType>(func: $FunRef<OUT>) -> $Call<OUT> {
            $Call { func }
        }
    };

    // N parameters (N >= 1)
    ($n:tt, $FunType:ident, $FunRef:ident, $Call:ident, $call_fn:ident,
     [$($T:ident),+], [$($arg:ident : $Arg:ident),+], [$($idx:tt),+]) => {

        /// Function type marker
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $FunType<$($T,)+ OUT> {
            _phantom: PhantomData<fn($($T,)+) -> OUT>,
        }

        // SAFETY: a function value is one code address, a `Ptr` scalar, like the runtime
        // `extern "C" fn`.
        unsafe impl<$($T: StagedType,)+ OUT: StagedType> StagedType for $FunType<$($T,)+ OUT> {
            type RuntimeValue = extern "C" fn($($T::RuntimeValue,)+) -> OUT::RuntimeValue;

            fn scalar_type() -> ScalarType {
        ScalarType::Ptr
    }
        }

        /// Type-safe function reference (Copy, stores just ID)
        #[derive(Clone, Copy)]
        pub struct $FunRef<$($T: StagedType,)+ OUT: StagedType> {
            pub(crate) id: usize,
            _phantom: PhantomData<fn($($T,)+) -> OUT>,
        }

        impl<$($T: StagedType,)+ OUT: StagedType> $FunRef<$($T,)+ OUT> {
            pub fn new(id: usize) -> Self {
                $FunRef {
                    id,
                    _phantom: PhantomData,
                }
            }

            pub fn id(&self) -> usize {
                self.id
            }
        }

        impl<$($T: StagedType,)+ OUT: StagedType> std::fmt::Debug for $FunRef<$($T,)+ OUT> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}({})", stringify!($FunRef), self.id)
            }
        }

        impl<$($T: StagedType,)+ OUT: StagedType> Staged for $FunRef<$($T,)+ OUT> {
            type Out = $FunType<$($T,)+ OUT>;

            fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
                Value::scalar(codegen_func_addr(ctx, self.id))
            }
        }

        /// Call expression
        #[derive(Clone)]
        pub struct $Call<$($T: StagedType,)+ OUT: StagedType, $($Arg),+> {
            func: $FunRef<$($T,)+ OUT>,
            $($arg: $Arg,)+
        }

        impl<$($T: StagedType,)+ OUT: StagedType, $($Arg),+> Staged for $Call<$($T,)+ OUT, $($Arg),+>
        where
            $($Arg: Staged<Out = $T>,)+
        {
            type Out = OUT;

            fn codegen(self, ctx: &mut CompilationContext) -> Value<Self::Out> {
                // Build type info from type parameters
                let param_infos = [$(TypeInfo::from_staged_type::<$T>()),+];
                let return_info = TypeInfo::from_staged_type::<OUT>();

                // Generate arg leaves (scalars pass through; slices materialize to memory)
                let args = [$(materialized_arg(ctx, self.$arg)),+];

                Value::from_raw(codegen_call(ctx, self.func.id, &param_infos, &return_info, &args))
            }
        }

        /// Create a call expression
        #[allow(clippy::too_many_arguments)]
        pub fn $call_fn<$($T,)+ OUT, $($Arg),+>(
            func: $FunRef<$($T,)+ OUT>,
            $($arg: $Arg,)+
        ) -> $Call<$($T,)+ OUT, $(<$Arg as IntoStaged<$T>>::Staged),+>
        where
            $($T: StagedType,)+
            OUT: StagedType,
            $($Arg: IntoStaged<$T>,)+
        {
            $Call {
                func,
                $($arg: $arg.into_staged(),)+
            }
        }
    };
}

// Generate types for arities 0-9
impl_fun_n!(0, FunType0, FunRef0, Call0, call0);
impl_fun_n!(1, FunType1, FunRef1, Call1, call1, [A], [arg0: Arg0], [0]);
impl_fun_n!(2, FunType2, FunRef2, Call2, call2, [A, B], [arg0: Arg0, arg1: Arg1], [0, 1]);
impl_fun_n!(3, FunType3, FunRef3, Call3, call3, [A, B, C], [arg0: Arg0, arg1: Arg1, arg2: Arg2], [0, 1, 2]);
impl_fun_n!(4, FunType4, FunRef4, Call4, call4, [A, B, C, D], [arg0: Arg0, arg1: Arg1, arg2: Arg2, arg3: Arg3], [0, 1, 2, 3]);
impl_fun_n!(5, FunType5, FunRef5, Call5, call5, [A, B, C, D, E], [arg0: Arg0, arg1: Arg1, arg2: Arg2, arg3: Arg3, arg4: Arg4], [0, 1, 2, 3, 4]);
impl_fun_n!(6, FunType6, FunRef6, Call6, call6, [A, B, C, D, E, F], [arg0: Arg0, arg1: Arg1, arg2: Arg2, arg3: Arg3, arg4: Arg4, arg5: Arg5], [0, 1, 2, 3, 4, 5]);
impl_fun_n!(7, FunType7, FunRef7, Call7, call7, [A, B, C, D, E, F, G], [arg0: Arg0, arg1: Arg1, arg2: Arg2, arg3: Arg3, arg4: Arg4, arg5: Arg5, arg6: Arg6], [0, 1, 2, 3, 4, 5, 6]);
impl_fun_n!(8, FunType8, FunRef8, Call8, call8, [A, B, C, D, E, F, G, H], [arg0: Arg0, arg1: Arg1, arg2: Arg2, arg3: Arg3, arg4: Arg4, arg5: Arg5, arg6: Arg6, arg7: Arg7], [0, 1, 2, 3, 4, 5, 6, 7]);
impl_fun_n!(9, FunType9, FunRef9, Call9, call9, [A, B, C, D, E, F, G, H, I], [arg0: Arg0, arg1: Arg1, arg2: Arg2, arg3: Arg3, arg4: Arg4, arg5: Arg5, arg6: Arg6, arg7: Arg7, arg8: Arg8], [0, 1, 2, 3, 4, 5, 6, 7, 8]);
