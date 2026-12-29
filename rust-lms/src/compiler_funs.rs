//! A [`Compiler`]'s function definitions: `funN` defines a function of `N` parameters
//! (`fun0` to `fun9`), `funN_rec` one whose body also receives its own handle, to call
//! itself.
//!
//! The body is called at once, to build the staged graph; no code is generated until
//! [`Compiler::compile`]. It receives a [`Ctx`], through which it declares local variables
//! and emits statements, and one [`Var`] per parameter. The handle returned
//! (`FunRefN`) is branded with its compile (see [`Brand`](crate::jit::Brand)): called from
//! another compile, staging panics.
//!
//! A parameter of a `#[repr(C)] Copy` struct type is accepted by value at the Rust level
//! (`fn(Point)`) and held as its fields' leaves, or by a pointer to its storage when it has
//! more than [`MAX_LEAVES`](crate::types::MAX_LEAVES).
//!
//! ```ignore
//! let factorial = compiler.fun1_rec("factorial", |f, ctx, x: Var<i64>| {
//!     ctx.if_then_else(le(x, 1i64), || 1i64, || mul(x, call1(f, sub(x, 1i64))))
//! });
//! ```

use crate::{
    compiler::Compiler,
    ctx::Ctx,
    func::{
        FunDef, FunRef0, FunRef1, FunRef2, FunRef3, FunRef4, FunRef5, FunRef6, FunRef7, FunRef8,
        FunRef9, TypeInfo,
    },
    staged::{Staged, Var},
    types::StagedType,
};

impl Compiler {
    /// A fresh variable for a parameter.
    fn param<T: StagedType>(&mut self) -> Var<T> {
        let id = self.next_var_id;
        self.next_var_id += 1;
        Var::new(id)
    }

    /// Reserve the next function's slot: its index and its branded id. Reserved before
    /// the body is staged, so that a recursive body can call it.
    fn reserve(&mut self) -> (usize, usize) {
        let index = self.functions.len();
        self.functions.push(None);
        (index, self.brand.id(index))
    }

    /// Stage `body_fn` in a fresh [`Ctx`] and store the definition in slot `index`.
    fn define<OUT, BODY>(
        &mut self,
        index: usize,
        name: &str,
        param_infos: Vec<TypeInfo>,
        param_var_ids: Vec<usize>,
        body_fn: impl FnOnce(&Ctx) -> BODY,
    ) where
        OUT: StagedType,
        BODY: Staged<Out = OUT> + 'static,
    {
        let ctx = Ctx::new(self.next_var_id, self.debug_ir_source());
        let ret = body_fn(&ctx);
        self.next_var_id = ctx.final_id();
        self.functions[index] = Some(FunDef {
            name: name.to_string(),
            body: ctx.into_body(ret),
            param_infos,
            return_info: TypeInfo::from_staged_type::<OUT>(),
            param_var_ids,
        });
    }
}

macro_rules! define_funs {
    ($($n:literal: $fun:ident, $fun_rec:ident, $FunRef:ident, [$($T:ident $var:ident),*];)+) => {
        impl Compiler {
            $(
                #[doc = concat!("Define a function of ", $n, " parameters (see the [module docs](self)).")]
                pub fn $fun<$($T,)* OUT, FN, BODY>(&mut self, name: &str, body_fn: FN) -> $FunRef<$($T,)* OUT>
                where
                    $($T: StagedType,)*
                    OUT: StagedType,
                    FN: FnOnce(&Ctx, $(Var<$T>),*) -> BODY,
                    BODY: Staged<Out = OUT> + 'static,
                {
                    self.$fun_rec(name, |_, ctx, $($var),*| body_fn(ctx, $($var),*))
                }

                #[doc = concat!("Define a recursive function of ", $n, " parameters: its body receives its own handle first.")]
                pub fn $fun_rec<$($T,)* OUT, FN, BODY>(&mut self, name: &str, body_fn: FN) -> $FunRef<$($T,)* OUT>
                where
                    $($T: StagedType,)*
                    OUT: StagedType,
                    FN: FnOnce($FunRef<$($T,)* OUT>, &Ctx, $(Var<$T>),*) -> BODY,
                    BODY: Staged<Out = OUT> + 'static,
                {
                    let (index, id) = self.reserve();
                    $(let $var = self.param::<$T>();)*
                    let param_infos = vec![$(TypeInfo::from_staged_type::<$T>()),*];
                    let param_var_ids = vec![$($var.id),*];
                    self.define(index, name, param_infos, param_var_ids, |ctx| {
                        body_fn($FunRef::new(id), ctx, $($var),*)
                    });
                    $FunRef::new(id)
                }
            )+
        }
    };
}

define_funs! {
    "0": fun0, fun0_rec, FunRef0, [];
    "1": fun1, fun1_rec, FunRef1, [A a];
    "2": fun2, fun2_rec, FunRef2, [A a, B b];
    "3": fun3, fun3_rec, FunRef3, [A a, B b, C c];
    "4": fun4, fun4_rec, FunRef4, [A a, B b, C c, D d];
    "5": fun5, fun5_rec, FunRef5, [A a, B b, C c, D d, E e];
    "6": fun6, fun6_rec, FunRef6, [A a, B b, C c, D d, E e, F f];
    "7": fun7, fun7_rec, FunRef7, [A a, B b, C c, D d, E e, F f, G g];
    "8": fun8, fun8_rec, FunRef8, [A a, B b, C c, D d, E e, F f, G g, H h];
    "9": fun9, fun9_rec, FunRef9, [A a, B b, C c, D d, E e, F f, G g, H h, I i];
}
