//! Proc macro for deriving StagedType on structs
//!
//! This derive macro generates:
//! - Field token types for accessing struct fields
//! - StagedType implementation with aggregate value semantics
//! - CopyType implementation (if all fields are Copy)
//! - Field accessor methods
//!
//! # Aggregate Value Semantics
//!
//! Structs derived with `StagedType` use pass-by-value semantics at the Rust ABI level:
//! - `Var<Point>` means `fn(Point)` - the struct is passed by value
//! - `Var<SRef<Point>>` means `fn(&Point)` - passed by reference
//! - `Var<SRefMut<Point>>` means `fn(&mut Point)` - passed by mutable reference
//!
//! Internally, structs are stored in stack slots and accessed via pointers for
//! field access, but this is transparent to the user.

use proc_macro::TokenStream;
use quote::{ToTokens, format_ident, quote};
use syn::{
    Data, DeriveInput, Fields, FnArg, ItemFn, Meta, ReturnType, Token, Type, parse_macro_input,
    parse_quote, punctuated::Punctuated,
};

fn is_path(ty: &Type, expected: &str) -> bool {
    matches!(ty, Type::Path(path) if path.qself.is_none() && path.path.is_ident(expected))
}

/// These mappings intentionally erase a Rust field to an integer with the same
/// bits. All other fields must use a staged marker whose `RuntimeValue` is the
/// field's actual Rust type.
///
/// # 64-bit interlock
///
/// This allowlist is only sound because `usize`, `isize`, and every thin/wide
/// data pointer are 8 bytes on the targets rust-lms supports, so erasing them to
/// `u64`/`i64` neither changes size nor alignment. That 8-byte assumption is
/// enforced elsewhere: `rust-lms/build.rs` refuses to compile on any target
/// outside the six 64-bit triples. This function does **not** re-check it.
///
/// The erasure is nonetheless fail-safe rather than trusted: for every field the
/// derive also emits a `LAYOUT_VALID` `const` assertion (see `layout_checks`)
/// comparing `size_of`/`align_of` of the field against its staged marker's
/// `RuntimeValue`. If a future target ever made these types not-8-bytes, that
/// assertion would turn the mismatch into a compile error instead of silent UB —
/// so the worst outcome of the implicit dependency is a failed build, not a
/// miscompile. Keep this allowlist and `build.rs`'s target list in agreement.
fn is_supported_erased_field(field_ty: &Type, staged_ty: &Type) -> bool {
    (is_path(field_ty, "usize") && is_path(staged_ty, "u64"))
        || (is_path(field_ty, "isize") && is_path(staged_ty, "i64"))
        || (matches!(field_ty, Type::Ptr(_)) && is_path(staged_ty, "u64"))
}

fn is_marker_runtime_value(field_ty: &Type, staged_ty: &Type) -> bool {
    quote!(#field_ty).to_string() == quote!(#staged_ty :: RuntimeValue).to_string()
}

/// The struct-level `#[staged(opaque)]` / `#[staged(transparent)]` / `#[staged(param)]`
/// mode, if any.
fn struct_mode(input: &DeriveInput) -> syn::Result<Option<syn::Ident>> {
    let mut mode = None;
    for attr in input.attrs.iter().filter(|a| a.path().is_ident("staged")) {
        let ident: syn::Ident = attr.parse_args()?;
        if ident != "opaque" && ident != "transparent" && ident != "param" {
            return Err(syn::Error::new_spanned(
                &ident,
                "expected #[staged(opaque)], #[staged(transparent)] or #[staged(param)]",
            ));
        }
        if mode.replace(ident).is_some() {
            return Err(syn::Error::new_spanned(
                attr,
                "at most one #[staged(..)] mode",
            ));
        }
    }
    Ok(mode)
}

fn has_repr(input: &DeriveInput, name: &str) -> bool {
    input.attrs.iter().any(|attr| {
        attr.path().is_ident("repr")
            && attr
                .parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
                .map(|items| {
                    items
                        .iter()
                        .any(|item| matches!(item, Meta::Path(path) if path.is_ident(name)))
                })
                .unwrap_or(false)
    })
}

/// `#[staged(opaque)]`: a value kernels hold only by its address, never field by field.
/// Every layout answer is the Rust type's own (`std::mem`), so the derive claims nothing
/// it does not compute: no leaves (it is never in registers), and `CopyType` only when
/// the type is `Copy`. Its contents are reached, if at all, through `unsafe` field
/// tokens or casts the author writes. Any struct or enum.
fn derive_opaque(input: &DeriveInput) -> proc_macro2::TokenStream {
    let name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    // Higher-ranked so the bound is checked per use rather than at the impl: a type that
    // is not `Copy` gets no `CopyType`, instead of a compile error.
    let copy_where = match where_clause {
        Some(w) => quote! { #w, for<'__copy> #name #ty_generics: ::core::marker::Copy },
        None => quote! { where for<'__copy> #name #ty_generics: ::core::marker::Copy },
    };
    quote! {
        // SAFETY: every answer is the runtime type's own layout, from `std::mem`; the
        // value is held by a pointer to its storage, with no leaves.
        #[allow(unsafe_code)]
        unsafe impl #impl_generics ::rust_lms::types::StagedType for #name #ty_generics #where_clause {
            type RuntimeValue = #name #ty_generics;

            fn scalar_type() -> ::rust_lms::types::ScalarType {
                ::rust_lms::types::ScalarType::Ptr
            }

            fn size_of() -> usize {
                ::std::mem::size_of::<#name #ty_generics>()
            }

            fn align_of() -> usize {
                ::std::mem::align_of::<#name #ty_generics>()
            }

            fn is_copy_struct() -> bool {
                true
            }

            fn leaves() -> ::core::option::Option<::rust_lms::types::Leaves> {
                ::core::option::Option::None
            }
        }

        // SAFETY: a bitwise copy of a `Copy` Rust value is that value.
        #[allow(unsafe_code)]
        unsafe impl #impl_generics ::rust_lms::types::CopyType for #name #ty_generics #copy_where {}

        // SAFETY: passed as the Rust value itself, which the caller keeps and drops. A
        // kernel cannot copy a value that is not `Copy` (`CopyType`), return it (no
        // `RuntimeResult`), or hand it to a function by value (`SafeExternFn`), so it
        // only reads it: a non-`Copy` one is lent, in a slice say.
        #[allow(unsafe_code)]
        unsafe impl #impl_generics ::rust_lms::types::RuntimeParam for #name #ty_generics #where_clause {
            type Arg<'call> = #name #ty_generics;
        }

        // SAFETY: as above.
        #[allow(unsafe_code)]
        unsafe impl #impl_generics ::rust_lms::types::RuntimeResult for #name #ty_generics #copy_where {
            type Output<'call> = #name #ty_generics;
        }
    }
}

/// `#[staged(transparent)]` on a `#[repr(transparent)]` struct: one field that is a
/// `StagedType` whose runtime value is itself, and any number of zero-sized ones
/// (`PhantomData` markers). Every layout answer is that field's, and a compile-time check
/// confirms the struct's size and alignment are its.
fn derive_transparent(input: &DeriveInput) -> proc_macro2::TokenStream {
    let name = &input.ident;
    if !has_repr(input, "transparent") {
        return syn::Error::new_spanned(input, "#[staged(transparent)] needs #[repr(transparent)]")
            .to_compile_error();
    }
    let fields = match &input.data {
        Data::Struct(s) => &s.fields,
        _ => {
            return syn::Error::new_spanned(input, "#[staged(transparent)] is for structs")
                .to_compile_error();
        }
    };
    let is_phantom = |ty: &Type| matches!(ty, Type::Path(p) if p.path.segments.last().is_some_and(|s| s.ident == "PhantomData"));
    let inner: Vec<&Type> = fields
        .iter()
        .map(|f| &f.ty)
        .filter(|ty| !is_phantom(ty))
        .collect();
    let [inner] = inner.as_slice() else {
        return syn::Error::new_spanned(
            input,
            "#[staged(transparent)] needs exactly one field that is not a PhantomData",
        )
        .to_compile_error();
    };
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    let mut preds: Vec<proc_macro2::TokenStream> = where_clause
        .map(|w| w.predicates.iter().map(|p| quote! { #p }).collect())
        .unwrap_or_default();
    preds.push(quote! { #inner: ::rust_lms::types::StagedType<RuntimeValue = #inner> });
    let copy_preds = {
        let mut p = preds.clone();
        p.push(quote! { #inner: ::rust_lms::types::CopyType });
        p.push(quote! { #name #ty_generics: ::core::marker::Copy });
        p
    };
    quote! {
        // SAFETY: `repr(transparent)` over `#inner`, whose runtime value is itself; the
        // other fields are zero-sized. `LAYOUT_VALID` confirms size and alignment.
        #[allow(unsafe_code)]
        unsafe impl #impl_generics ::rust_lms::types::StagedType for #name #ty_generics where #(#preds),* {
            type RuntimeValue = #name #ty_generics;

            const LAYOUT_VALID: () = {
                assert!(::std::mem::size_of::<#name #ty_generics>() == ::std::mem::size_of::<#inner>());
                assert!(::std::mem::align_of::<#name #ty_generics>() == ::std::mem::align_of::<#inner>());
            };

            fn scalar_type() -> ::rust_lms::types::ScalarType {
                let () = Self::LAYOUT_VALID;
                <#inner as ::rust_lms::types::StagedType>::scalar_type()
            }

            fn size_of() -> usize {
                let () = Self::LAYOUT_VALID;
                <#inner as ::rust_lms::types::StagedType>::size_of()
            }

            fn align_of() -> usize {
                let () = Self::LAYOUT_VALID;
                <#inner as ::rust_lms::types::StagedType>::align_of()
            }

            fn is_copy_struct() -> bool {
                <#inner as ::rust_lms::types::StagedType>::is_copy_struct()
            }

            fn leaves() -> ::core::option::Option<::rust_lms::types::Leaves> {
                <#inner as ::rust_lms::types::StagedType>::leaves()
            }
        }

        // SAFETY: a copy of the one field is a copy of the struct.
        #[allow(unsafe_code)]
        unsafe impl #impl_generics ::rust_lms::types::CopyType for #name #ty_generics where #(#copy_preds),* {}

        // SAFETY: passed and returned as the Rust value itself.
        #[allow(unsafe_code)]
        unsafe impl #impl_generics ::rust_lms::types::RuntimeParam for #name #ty_generics where #(#copy_preds),* {
            type Arg<'call> = #name #ty_generics;
        }

        // SAFETY: as above.
        #[allow(unsafe_code)]
        unsafe impl #impl_generics ::rust_lms::types::RuntimeResult for #name #ty_generics where #(#copy_preds),* {
            type Output<'call> = #name #ty_generics;
        }
    }
}

/// Derive macro for generating StagedType implementation for structs.
///
/// Requirements:
/// - The struct MUST be annotated with #[repr(C)]
/// - The struct MUST implement Copy (for pass-by-value semantics)
/// - Fields should be actual Rust types (i64, f64, etc.)
/// - Each field should be annotated with #[staged(TypeMarker)] to indicate its staged type
///
/// # Example
/// ```ignore
/// #[derive(StagedType, Copy, Clone)]
/// #[repr(C)]
/// struct Point {
///     #[staged(i64)]
///     x: i64,
///     #[staged(f64)]
///     y: f64,
/// }
/// ```
///
/// This generates:
/// - `PointType` module with field accessors (`PointType::x`, `PointType::y`)
/// - `StagedType` impl with `RuntimeValue = Point` (owned, not reference)
/// - By-value `RuntimeParam` and `RuntimeResult` impls
/// - `CopyType` impl
///
/// # Opaque and transparent types
///
/// Two struct-level modes cover types kernels do not read field by field:
///
/// - `#[staged(opaque)]` (any struct or enum): a value held only by its address. Its
///   layout is the Rust type's own (`std::mem`), it has no leaves, and it is `CopyType`
///   when it is `Copy`. Its contents are reached through `unsafe` casts or field tokens.
/// - `#[staged(transparent)]` (a `#[repr(transparent)]` struct): every layout answer is
///   its one non-`PhantomData` field's, checked at compile time.
///
/// # Borrowed structs
///
/// A struct with exactly one lifetime may borrow through fields `&'a T` (staged as
/// `SRef<_>`, e.g. `&'a [E]` as `SRef<Slice<E>>`), `&'a mut T` (`SRefMut<_>`), and
/// `Option<&'a T>` / `Option<&'a mut T>` (`OptRefType<_>` / `OptMutRefType<_>`). It gets
/// no `StagedType` impl of its own; instead the derive generates the lifetime-free
/// marker `NameStaged`, used as `Var<NameStaged>` in kernels, and each call takes and
/// returns `Name<'call>`. `NameFields` and `IntoFields` split a `Var<NameStaged>` into
/// its fields (`args.into_fields()`), so a `&'a mut` field reaches the kernel as a
/// unique `Var<SRefMut<_>>`:
///
/// ```ignore
/// #[derive(StagedType, Copy, Clone)]
/// #[repr(C)]
/// struct Graph<'a> {
///     #[staged(SRef<Slice<u64>>)]
///     offsets: &'a [u64],
/// }
///
/// let f = compiler.fun1("n", |_ctx, g: Var<GraphStaged>| g.get(GraphType::offsets()).len());
/// let offsets = vec![0u64, 1, 3];
/// compiler.compile(f)?.call(Graph { offsets: &offsets });
/// ```
#[proc_macro_derive(StagedType, attributes(staged))]
pub fn derive_staged_type(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);

    // `#[staged(param)]`: a `repr(C)` struct the host lends to kernels but never copies
    // (it is not `Copy`). It is a kernel argument, in a slice say, whatever its
    // `Copy`-ness, and never a result: a kernel can read it but not copy it (`CopyType`),
    // return it, or hand it to a function by value (`SafeExternFn` needs `CopyType`).
    let mut param_only = false;
    match struct_mode(&input) {
        Err(err) => return err.to_compile_error().into(),
        Ok(Some(mode)) if mode == "opaque" => return derive_opaque(&input).into(),
        Ok(Some(mode)) if mode == "param" => param_only = true,
        Ok(Some(_)) => return derive_transparent(&input).into(),
        Ok(None) => {}
    }

    // Check for repr(C)
    let has_repr_c = input.attrs.iter().any(|attr| {
        if !attr.path().is_ident("repr") {
            return false;
        }
        attr.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            .map(|items| {
                items
                    .iter()
                    .any(|item| matches!(item, Meta::Path(path) if path.is_ident("C")))
            })
            .unwrap_or(false)
    });

    if !has_repr_c {
        return syn::Error::new_spanned(
            &input,
            "StagedType can only be derived for structs with #[repr(C)]",
        )
        .to_compile_error()
        .into();
    }

    // Only support named structs
    let struct_data = match &input.data {
        Data::Struct(s) => s,
        _ => {
            return syn::Error::new_spanned(&input, "StagedType can only be derived for structs")
                .to_compile_error()
                .into();
        }
    };

    let named_fields = match &struct_data.fields {
        Fields::Named(fields) => &fields.named,
        _ => {
            return syn::Error::new_spanned(
                &input,
                "StagedType can only be derived for structs with named fields",
            )
            .to_compile_error()
            .into();
        }
    };

    let struct_name = &input.ident;
    let visibility = &input.vis;

    // Split the struct's generics so every generated impl/type carries them.
    // `<'a, M: StagedType>` -> impl_generics (with bounds), ty_generics (`<'a, M>`),
    // where_clause (the struct's own `where`, if any).
    let generics = &input.generics;
    let (impl_generics, ty_generics, _) = generics.split_for_impl();

    // A PhantomData tuple covering every generic param, so the (generic) field
    // marker structs use all of them (no "unused parameter" error). Const params
    // are out of scope and intentionally skipped.
    let phantom_elems: Vec<proc_macro2::TokenStream> = generics
        .params
        .iter()
        .filter_map(|p| match p {
            syn::GenericParam::Lifetime(l) => {
                let lt = &l.lifetime;
                Some(quote! { & #lt () })
            }
            syn::GenericParam::Type(t) => {
                let id = &t.ident;
                Some(quote! { #id })
            }
            syn::GenericParam::Const(_) => None,
        })
        .collect();
    let phantom_ty = quote! { ::core::marker::PhantomData<( #(#phantom_elems,)* )> };

    // Generate field token module name
    let field_module_name = format_ident!("{}Type", struct_name);

    // Resolve each field's staged type: explicit `#[staged(Ty)]`, else infer it
    // from the field's own Rust type (which must itself be a `StagedType`).
    let resolve_staged_ty = |field: &syn::Field| -> Type {
        field
            .attrs
            .iter()
            .find(|attr| attr.path().is_ident("staged"))
            .and_then(|attr| {
                attr.meta
                    .require_list()
                    .ok()
                    .and_then(|ml| syn::parse2::<Type>(ml.tokens.clone()).ok())
            })
            .unwrap_or_else(|| field.ty.clone())
    };

    // Per-field generated items: a marker type, its Copy/Clone + Field impls, and
    // a constructor fn named after the field (the public call surface,
    // `PointType::x()`), with generic params inferred from the receiver.
    let staged_types: Vec<Type> = named_fields.iter().map(&resolve_staged_ty).collect();
    let field_idents: Vec<_> = named_fields.iter().map(|field| &field.ident).collect();

    // A struct with a lifetime borrows host data: it gets a lifetime-free staged
    // marker instead of a `StagedType` impl of its own (see `derive_borrowed`).
    let mut lifetimes = generics.lifetimes();
    if let Some(first) = lifetimes.next() {
        if let Some(second) = lifetimes.next() {
            return syn::Error::new_spanned(
                second,
                "a borrowed StagedType struct may have only one lifetime parameter",
            )
            .to_compile_error()
            .into();
        }
        if generics.params.len() != 1 || generics.where_clause.is_some() {
            return syn::Error::new_spanned(
                generics,
                "a borrowed StagedType struct cannot also have type or const parameters or a where clause",
            )
            .to_compile_error()
            .into();
        }
        return derive_borrowed(
            struct_name,
            visibility,
            named_fields,
            &staged_types,
            &first.lifetime,
        )
        .unwrap_or_else(syn::Error::into_compile_error)
        .into();
    }

    // The derive itself emits unsafe trait implementations, so safe input must
    // prove the representation facts those traits require. Ordinary fields use
    // exact RuntimeValue equality. The small allowlist above covers the existing
    // pointer/usize-to-integer erasures and is checked by LAYOUT_VALID below.
    //
    // The struct need not be `Copy`: a staged by-value read or write needs `CopyType`,
    // which requires it, and so do passing and returning it by value (`value_where`) and
    // zeroing it. A non-`Copy` struct (one that owns host memory, say) is then only
    // reached through references, and read and written by `Copy` field.
    let mut trusted_generics = input.generics.clone();
    trusted_generics.make_where_clause();
    for (field, staged_ty) in named_fields.iter().zip(&staged_types) {
        let field_ty = &field.ty;
        if !is_supported_erased_field(field_ty, staged_ty)
            && !is_marker_runtime_value(field_ty, staged_ty)
        {
            trusted_generics
                .make_where_clause()
                .predicates
                .push(parse_quote!(
                    #staged_ty: ::rust_lms::types::StagedType<RuntimeValue = #field_ty>
                ));
        }
    }
    let (trusted_impl_generics, _, trusted_where_clause) = trusted_generics.split_for_impl();

    let layout_checks = named_fields.iter().zip(&staged_types).map(|(field, staged_ty)| {
        let field_ty = &field.ty;
        quote! {
            assert!(
                ::core::mem::size_of::<#field_ty>()
                    == ::core::mem::size_of::<<#staged_ty as ::rust_lms::types::StagedType>::RuntimeValue>()
            );
            assert!(
                ::core::mem::align_of::<#field_ty>()
                    == ::core::mem::align_of::<<#staged_ty as ::rust_lms::types::StagedType>::RuntimeValue>()
            );
        }
    });

    let field_markers: Vec<_> = named_fields
        .iter()
        .map(|field| format_ident!("__field_{}", field.ident.as_ref().unwrap()))
        .collect();

    let field_items = named_fields
        .iter()
        .zip(&field_markers)
        .enumerate()
        .map(|(idx, (field, marker))| {
        let field_name = field.ident.as_ref().unwrap();
        let staged_ty = resolve_staged_ty(field);
        let field_visibility = field_token_visibility(&field.vis);

        // The marker is a pure `PhantomData` handle, so it needs no bounds and
        // no `where`; only the `Field` impl references the parent struct (as
        // `Parent` and in `offset_of!`), so the struct's `where` goes there.
        quote! {
            #field_visibility struct #marker #ty_generics ( #phantom_ty );

            impl #impl_generics ::core::clone::Clone for #marker #ty_generics {
                fn clone(&self) -> Self { *self }
            }
            impl #impl_generics ::core::marker::Copy for #marker #ty_generics {}

            #[allow(unsafe_code)]
            unsafe impl #trusted_impl_generics ::rust_lms::_internal::Field for #marker #ty_generics #trusted_where_clause {
                type Parent = #struct_name #ty_generics;
                type Out = #staged_ty;
                const OFFSET: usize = {
                    let () = <#struct_name #ty_generics as ::rust_lms::types::StagedType>::LAYOUT_VALID;
                    ::core::mem::offset_of!(#struct_name #ty_generics, #field_name)
                };
                const INDEX: usize = #idx;
            }

            #field_visibility fn #field_name #impl_generics () -> #marker #ty_generics {
                #marker(::core::marker::PhantomData)
            }
        }
        });

    let mut disjoint_field_impls = Vec::new();
    for (left_index, left) in field_markers.iter().enumerate() {
        for (right_index, right) in field_markers.iter().enumerate() {
            if left_index == right_index {
                continue;
            }
            disjoint_field_impls.push(quote! {
                #[allow(unsafe_code)]
                unsafe impl #trusted_impl_generics
                    ::rust_lms::_internal::DisjointField<#right #ty_generics>
                    for #left #ty_generics
                    #trusted_where_clause
                {}
            });
        }
    }

    // CopyType is conditional: the struct is a staged `CopyType` exactly when all
    // of its field staged types are (merged with the struct's own `where`).
    let copy_where = {
        // `Self: Copy` makes the `CopyType: Copy` supertrait provable for
        // conditionally-`Copy` generic structs (where the inline bounds alone
        // don't imply it), and is trivially true for plain `Copy` structs.
        let mut preds: Vec<proc_macro2::TokenStream> =
            vec![quote! { for<'__copy> Self: ::core::marker::Copy }];
        if let Some(wc) = trusted_where_clause {
            preds.extend(wc.predicates.iter().map(|p| quote! { #p }));
        }
        // `for<'__copy>`, as for `Self`: a field that is not `Copy` (a descriptor that
        // owns what it points at, say) leaves the struct without `CopyType` instead of
        // being a compile error.
        for ty in &staged_types {
            preds.push(quote! { for<'__copy> #ty: ::rust_lms::types::CopyType });
        }
        quote! { where #(#preds),* }
    };

    // All-zero bytes are a valid struct exactly when they are for every field. The
    // `for<'__zv>` keeps a bound on a concrete field type (`SRef<i64>: ZeroValid`, false)
    // from being a hard error: the impl then simply does not apply.
    let value_where = {
        let mut preds: Vec<proc_macro2::TokenStream> =
            vec![quote! { for<'__copy> Self: ::core::marker::Copy }];
        if let Some(wc) = trusted_where_clause {
            preds.extend(wc.predicates.iter().map(|p| quote! { #p }));
        }
        quote! { where #(#preds),* }
    };

    let zero_where = {
        let mut preds: Vec<proc_macro2::TokenStream> =
            vec![quote! { for<'__copy> Self: ::core::marker::Copy }];
        if let Some(wc) = trusted_where_clause {
            preds.extend(wc.predicates.iter().map(|p| quote! { #p }));
        }
        for ty in &staged_types {
            preds.push(quote! { for<'__zv> #ty: ::rust_lms::types::ZeroValid });
        }
        quote! { where #(#preds),* }
    };

    // Generate the output
    let value_impls = if param_only {
        quote! {
            #[allow(unsafe_code)]
            unsafe impl #trusted_impl_generics ::rust_lms::types::RuntimeParam for #struct_name #ty_generics #trusted_where_clause {
                type Arg<'call> = #struct_name #ty_generics;
            }
        }
    } else {
        quote! {
            #[allow(unsafe_code)]
            unsafe impl #trusted_impl_generics ::rust_lms::types::RuntimeParam for #struct_name #ty_generics #value_where {
                type Arg<'call> = #struct_name #ty_generics;
            }

            #[allow(unsafe_code)]
            unsafe impl #trusted_impl_generics ::rust_lms::types::RuntimeResult for #struct_name #ty_generics #value_where {
                type Output<'call> = #struct_name #ty_generics;
            }
        }
    };

    let expanded = quote! {
        // Field token module. The markers are internal (`__field_*`) and the
        // module/marker names trip the case lints, so allow them here.
        #[allow(non_camel_case_types, non_snake_case)]
        #visibility mod #field_module_name {
            use super::*;

            #(#field_items)*
            #(#disjoint_field_impls)*
        }

        #[allow(unsafe_code)]
        unsafe impl #trusted_impl_generics ::rust_lms::types::StagedType for #struct_name #ty_generics #trusted_where_clause {
            type RuntimeValue = #struct_name #ty_generics;

            const LAYOUT_VALID: () = {
                #(#layout_checks)*
            };

            fn scalar_type() -> ::rust_lms::types::ScalarType {
                // A derived struct held in memory is a pointer to its storage (see `leaves`).
                ::rust_lms::types::ScalarType::Ptr
            }

            fn size_of() -> usize {
                let () = Self::LAYOUT_VALID;
                ::std::mem::size_of::<#struct_name #ty_generics>()
            }

            fn align_of() -> usize {
                let () = Self::LAYOUT_VALID;
                ::std::mem::align_of::<#struct_name #ty_generics>()
            }

            fn is_copy_struct() -> bool {
                true
            }

            fn leaves() -> ::core::option::Option<::rust_lms::types::Leaves> {
                let mut leaves = ::rust_lms::types::Leaves::empty();
                #(
                    if !leaves.append_field::<#staged_types>(
                        ::core::mem::offset_of!(#struct_name #ty_generics, #field_idents),
                    ) {
                        return ::core::option::Option::None;
                    }
                )*
                ::core::option::Option::Some(leaves)
            }
        }

        #value_impls

        #[allow(unsafe_code)]
        unsafe impl #trusted_impl_generics ::rust_lms::types::CopyType for #struct_name #ty_generics #copy_where {}

        // SAFETY: every field's staged type is `ZeroValid` and its runtime value is the
        // field's Rust type (`LAYOUT_VALID`), so zero bytes are a valid struct.
        #[allow(unsafe_code)]
        unsafe impl #trusted_impl_generics ::rust_lms::types::ZeroValid for #struct_name #ty_generics #zero_where {}
    };

    TokenStream::from(expanded)
}

// =============================================================================
// Borrowed structs: one lifetime, rebound per call
// =============================================================================

/// The visibility of a field's token inside the generated `…Type` module (one level below
/// the struct): exactly the field's own visibility, re-rooted. A private field's token is
/// `pub(super)`, so only the struct's module can name it; it must never be as public as
/// the struct, or code outside could write a private field through `field_mut`.
fn field_token_visibility(vis: &syn::Visibility) -> proc_macro2::TokenStream {
    match vis {
        syn::Visibility::Public(_) => quote! { pub },
        syn::Visibility::Inherited => quote! { pub(super) },
        syn::Visibility::Restricted(r) => {
            let path = &r.path;
            let first = path.segments.first().map(|s| s.ident.to_string());
            match first.as_deref() {
                Some("crate") if path.segments.len() == 1 => quote! { pub(crate) },
                Some("self") if path.segments.len() == 1 => quote! { pub(super) },
                Some("super") if path.segments.len() == 1 => quote! { pub(in super::super) },
                Some("self") => {
                    let rest = path.segments.iter().skip(1);
                    quote! { pub(in super #(:: #rest)*) }
                }
                Some("super") => quote! { pub(in super :: #path) },
                _ => quote! { pub(in #path) },
            }
        }
    }
}

/// Whether `tokens` mention the lifetime `lt` anywhere, including nested groups.
fn mentions_lifetime(tokens: proc_macro2::TokenStream, lt: &syn::Lifetime) -> bool {
    let mut after_apostrophe = false;
    for token in tokens {
        match token {
            proc_macro2::TokenTree::Group(group) => {
                if mentions_lifetime(group.stream(), lt) {
                    return true;
                }
                after_apostrophe = false;
            }
            proc_macro2::TokenTree::Punct(punct) => after_apostrophe = punct.as_char() == '\'',
            proc_macro2::TokenTree::Ident(ident) => {
                if after_apostrophe && ident == lt.ident {
                    return true;
                }
                after_apostrophe = false;
            }
            proc_macro2::TokenTree::Literal(_) => after_apostrophe = false,
        }
    }
    false
}

/// Whether `tokens` mention the identifier `ident` anywhere, including nested
/// groups.
fn mentions_ident(tokens: proc_macro2::TokenStream, ident: &syn::Ident) -> bool {
    tokens.into_iter().any(|token| match token {
        proc_macro2::TokenTree::Group(group) => mentions_ident(group.stream(), ident),
        proc_macro2::TokenTree::Ident(found) => found == *ident,
        _ => false,
    })
}

/// A field that borrows through the struct's lifetime: `&'lt T`, `&'lt mut T`,
/// `Option<&'lt T>` or `Option<&'lt mut T>`.
struct BorrowedField<'t> {
    pointee: &'t Type,
    mutable: bool,
    optional: bool,
}

/// `&'lt T` / `&'lt mut T` (the pointee and whether it is `mut`).
fn borrowed_ref<'t>(ty: &'t Type, lt: &syn::Lifetime) -> Option<(&'t Type, bool)> {
    match ty {
        Type::Reference(r) if r.lifetime.as_ref() == Some(lt) => {
            Some((&r.elem, r.mutability.is_some()))
        }
        _ => None,
    }
}

fn borrowed_field<'t>(ty: &'t Type, lt: &syn::Lifetime) -> Option<BorrowedField<'t>> {
    if let Some((pointee, mutable)) = borrowed_ref(ty, lt) {
        return Some(BorrowedField {
            pointee,
            mutable,
            optional: false,
        });
    }
    let Type::Path(path) = ty else { return None };
    if path.qself.is_some() {
        return None;
    }
    let last = path.path.segments.last()?;
    if last.ident != "Option" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    let [syn::GenericArgument::Type(inner)] = args.args.iter().collect::<Vec<_>>()[..] else {
        return None;
    };
    let (pointee, mutable) = borrowed_ref(inner, lt)?;
    Some(BorrowedField {
        pointee,
        mutable,
        optional: true,
    })
}

/// `#[derive(StagedType)]` for a struct with one lifetime, `Name<'a>`.
///
/// The struct borrows host data, so it must not become a staged type itself:
/// staging requires `'static` types, and a staged `Name<'static>` would claim
/// the data lives forever. Like `[T]` and its marker `Slice<T>`, the lifetime
/// exists only at the call boundary:
///
/// - `NameStaged`, an uninhabited, lifetime-free marker, is the staged type
///   (`Var<NameStaged>`). Field descriptors (`NameType::field()`) have
///   `Parent = NameStaged`.
/// - Its `RuntimeValue` is a hidden `repr(C)` twin whose fields are the
///   markers' raw `RuntimeValue`s (`*const [E]` for `&'a [E]`). The twin has no
///   constructor, so `SRef`/`SRefMut` parameters over the marker cannot be fed
///   from safe code, and a kernel cannot write a per-call slice into a host
///   `&'static [E]`.
/// - `RuntimeParam::Arg<'call>` / `RuntimeResult::Output<'call>` are
///   `Name<'call>`: every call borrow-checks its own data, and a result cannot
///   outlive the call's arguments.
///
/// Fields may borrow only as `&'a T`, `&'a mut T`, `Option<&'a T>` or
/// `Option<&'a mut T>` (`T` not mentioning `'a`); any other mention of `'a` is
/// rejected. The staged type's runtime value must be `*const T` / `*mut T`, so a shared
/// field cannot be staged as a unique one, and an `Option` field's staged type must be
/// `MayBeNull`. The host struct may have no drop glue (`Copy` is not required: a
/// struct with `&'a mut` fields is not `Copy`, and neither is its marker).
///
/// `NameFields` holds one `TakeField` per field, and `IntoFields::split` builds it from
/// the consumed `Var<NameStaged>`, taking each field once.
fn derive_borrowed(
    struct_name: &syn::Ident,
    visibility: &syn::Visibility,
    named_fields: &Punctuated<syn::Field, Token![,]>,
    staged_types: &[Type],
    lt: &syn::Lifetime,
) -> syn::Result<proc_macro2::TokenStream> {
    let marker_name = format_ident!("{}Staged", struct_name);
    let raw_module = format_ident!("__{}_raw", struct_name);
    let field_module_name = format_ident!("{}Type", struct_name);
    let host_static = quote! { #struct_name<'static> };

    let mut predicates: Vec<proc_macro2::TokenStream> = Vec::new();
    let mut static_field_types = Vec::new();
    for (field, staged_ty) in named_fields.iter().zip(staged_types) {
        let field_ty = &field.ty;
        if mentions_lifetime(quote!(#staged_ty), lt) {
            return Err(syn::Error::new_spanned(
                staged_ty,
                format!("the staged type of a field cannot mention `{lt}`"),
            ));
        }
        let (static_ty, runtime_ty): (Type, Type) = match borrowed_field(field_ty, lt) {
            Some(BorrowedField {
                pointee,
                mutable,
                optional,
            }) if !mentions_lifetime(quote!(#pointee), lt) => {
                let (reference, runtime): (Type, Type) = if mutable {
                    (
                        parse_quote!(&'static mut #pointee),
                        parse_quote!(*mut #pointee),
                    )
                } else {
                    (
                        parse_quote!(&'static #pointee),
                        parse_quote!(*const #pointee),
                    )
                };
                if optional {
                    // `None` is a null address: only a staged type that may be null
                    // can hold it.
                    predicates.push(quote! { #staged_ty: ::rust_lms::_internal::MayBeNull });
                    (parse_quote!(::core::option::Option<#reference>), runtime)
                } else {
                    (reference, runtime)
                }
            }
            _ if mentions_lifetime(quote!(#field_ty), lt) => {
                return Err(syn::Error::new_spanned(
                    field_ty,
                    format!(
                        "a borrowed StagedType struct can borrow only through `&{lt} T`, \
                         `&{lt} mut T`, `Option<&{lt} T>` or `Option<&{lt} mut T>` fields"
                    ),
                ));
            }
            _ => (field_ty.clone(), field_ty.clone()),
        };
        if !is_supported_erased_field(field_ty, staged_ty)
            && !is_marker_runtime_value(field_ty, staged_ty)
        {
            predicates.push(quote! {
                #staged_ty: ::rust_lms::types::StagedType<RuntimeValue = #runtime_ty>
            });
        }
        static_field_types.push(static_ty);
    }

    let fields_name = format_ident!("{}Fields", struct_name);
    let field_vis: Vec<_> = named_fields.iter().map(|field| &field.vis).collect();
    let field_indices = 0..named_fields.len();
    let field_names: Vec<_> = named_fields
        .iter()
        .map(|field| field.ident.as_ref().unwrap())
        .collect();
    let raw_field_types = staged_types
        .iter()
        .map(|staged_ty| quote! { <#staged_ty as ::rust_lms::types::StagedType>::RuntimeValue });

    // The raw twin must match the host struct exactly: every field's size,
    // alignment and offset, and the whole struct's size and alignment.
    let layout_checks = field_names.iter().zip(&static_field_types).zip(staged_types).map(
        |((name, static_ty), staged_ty)| {
            quote! {
                assert!(
                    ::core::mem::size_of::<#static_ty>()
                        == ::core::mem::size_of::<<#staged_ty as ::rust_lms::types::StagedType>::RuntimeValue>()
                );
                assert!(
                    ::core::mem::align_of::<#static_ty>()
                        == ::core::mem::align_of::<<#staged_ty as ::rust_lms::types::StagedType>::RuntimeValue>()
                );
                assert!(
                    ::core::mem::offset_of!(Raw, #name)
                        == ::core::mem::offset_of!(#host_static, #name)
                );
            }
        },
    );

    let field_markers: Vec<_> = field_names
        .iter()
        .map(|name| format_ident!("__field_{}", name))
        .collect();
    let field_items = field_names
        .iter()
        .zip(&field_markers)
        .zip(staged_types)
        .enumerate()
        .map(|(idx, ((name, marker), staged_ty))| {
            let field_visibility = field_token_visibility(&named_fields[idx].vis);
            quote! {
                #field_visibility struct #marker;

                impl ::core::clone::Clone for #marker {
                    fn clone(&self) -> Self { *self }
                }
                impl ::core::marker::Copy for #marker {}

                #[allow(unsafe_code)]
                unsafe impl ::rust_lms::_internal::Field for #marker where #(#predicates),* {
                    type Parent = #marker_name;
                    type Out = #staged_ty;
                    const OFFSET: usize = {
                        let () = <#marker_name as ::rust_lms::types::StagedType>::LAYOUT_VALID;
                        ::core::mem::offset_of!(#host_static, #name)
                    };
                    const INDEX: usize = #idx;
                }

                #field_visibility fn #name() -> #marker {
                    #marker
                }
            }
        });

    let mut disjoint_field_impls = Vec::new();
    for (left_index, left) in field_markers.iter().enumerate() {
        for (right_index, right) in field_markers.iter().enumerate() {
            if left_index != right_index {
                disjoint_field_impls.push(quote! {
                    #[allow(unsafe_code)]
                    unsafe impl ::rust_lms::_internal::DisjointField<#right> for #left
                        where #(#predicates),*
                    {}
                });
            }
        }
    }

    Ok(quote! {
        /// Staged marker for a borrowed struct: use `Var<` this `>` in kernels.
        /// Generated by `#[derive(StagedType)]`; each call passes the borrowed
        /// struct itself.
        #[derive(Clone, Copy)]
        #visibility enum #marker_name {}

        #[doc(hidden)]
        #[allow(non_snake_case)]
        mod #raw_module {
            use super::*;

            /// Layout twin of the host struct with raw fields. It has no
            /// constructor (its fields are private), so safe code never holds one.
            #[repr(C)]
            #[derive(Clone, Copy)]
            pub struct Raw {
                #(#field_names: #raw_field_types,)*
            }

            pub(super) const OFFSETS: &[usize] = &[
                #(::core::mem::offset_of!(Raw, #field_names),)*
            ];

            pub(super) const LAYOUT_VALID: () = {
                #(#layout_checks)*
                // A kernel may copy the struct's bytes (a by-value `Var`): nothing in it
                // may own what a copy would free twice.
                assert!(!::core::mem::needs_drop::<#host_static>());
                assert!(::core::mem::size_of::<Raw>() == ::core::mem::size_of::<#host_static>());
                assert!(::core::mem::align_of::<Raw>() == ::core::mem::align_of::<#host_static>());
            };
        }

        #[allow(non_camel_case_types, non_snake_case)]
        #visibility mod #field_module_name {
            use super::*;

            #(#field_items)*
            #(#disjoint_field_impls)*
        }

        #[allow(unsafe_code)]
        unsafe impl ::rust_lms::types::StagedType for #marker_name where #(#predicates),* {
            type RuntimeValue = #raw_module::Raw;

            const LAYOUT_VALID: () = #raw_module::LAYOUT_VALID;

            fn scalar_type() -> ::rust_lms::types::ScalarType {
                // A derived struct held in memory is a pointer to its storage (see `leaves`).
                ::rust_lms::types::ScalarType::Ptr
            }

            fn size_of() -> usize {
                let () = Self::LAYOUT_VALID;
                ::std::mem::size_of::<#raw_module::Raw>()
            }

            fn align_of() -> usize {
                let () = Self::LAYOUT_VALID;
                ::std::mem::align_of::<#raw_module::Raw>()
            }

            fn is_copy_struct() -> bool {
                true
            }

            fn leaves() -> ::core::option::Option<::rust_lms::types::Leaves> {
                let mut leaves = ::rust_lms::types::Leaves::empty();
                #(
                    if !leaves.append_field::<#staged_types>(#raw_module::OFFSETS[#field_indices]) {
                        return ::core::option::Option::None;
                    }
                )*
                ::core::option::Option::Some(leaves)
            }
        }

        /// The fields of a split `Var<` the marker `>` (`Var::into_fields`), one staged
        /// expression each. Generated by `#[derive(StagedType)]`.
        #visibility struct #fields_name {
            #(#field_vis #field_names: ::rust_lms::prelude::TakeField<#marker_name, #field_module_name::#field_markers>,)*
        }

        impl ::rust_lms::prelude::IntoFields for #marker_name where #(#predicates),* {
            type Fields = #fields_name;

            #[allow(unsafe_code)]
            fn split(parent: ::rust_lms::prelude::Var<Self>) -> #fields_name {
                // SAFETY: `parent` is consumed here, and each field is taken once.
                unsafe {
                    #fields_name {
                        #(#field_names: ::rust_lms::_internal::take_field(&parent, #field_module_name::#field_names()),)*
                    }
                }
            }
        }

        #[allow(unsafe_code)]
        unsafe impl ::rust_lms::types::RuntimeParam for #marker_name where #(#predicates),* {
            type Arg<'call> = #struct_name<'call>;
        }

        #[allow(unsafe_code)]
        unsafe impl ::rust_lms::types::RuntimeResult for #marker_name where #(#predicates),* {
            type Output<'call> = #struct_name<'call>;
        }

        // The struct is `Copy` in a kernel when its fields are. The bound is higher-ranked so
        // that a struct with a unique field (`SRefMut`) gets no impl, rather than an error.
        #[allow(unsafe_code)]
        unsafe impl ::rust_lms::types::CopyType for #marker_name
            where #(#predicates,)* #(for<'__copy> #staged_types: ::rust_lms::types::CopyType),*
        {}
    })
}

// =============================================================================
// #[extern_fn] - Attribute macro for external functions
// =============================================================================

/// `ty` with every `'_` among its path's generic arguments made `'static`, if it is a
/// path with one (`BorrowedIter<'_, T>`); `None` otherwise.
fn elided_to_static(ty: &Type) -> Option<Type> {
    let Type::Path(path) = ty else { return None };
    let mut path = path.clone();
    let mut found = false;
    for segment in &mut path.path.segments {
        if let syn::PathArguments::AngleBracketed(args) = &mut segment.arguments {
            for arg in &mut args.args {
                if let syn::GenericArgument::Lifetime(lt) = arg
                    && lt.ident == "_"
                {
                    *lt = syn::Lifetime::new("'static", lt.apostrophe);
                    found = true;
                }
            }
        }
    }
    found.then_some(Type::Path(path))
}

/// Convert a Rust type to its corresponding StagedType marker.
///
/// Returns a token stream that evaluates to the staged type.
fn rust_type_to_staged_type(ty: &Type) -> Result<proc_macro2::TokenStream, String> {
    match ty {
        Type::Path(type_path) => {
            let path = &type_path.path;

            // Handle primitive types
            if path.is_ident("i8") {
                return Ok(quote! { i8 });
            }
            if path.is_ident("u8") {
                return Ok(quote! { u8 });
            }
            if path.is_ident("i16") {
                return Ok(quote! { i16 });
            }
            if path.is_ident("u16") {
                return Ok(quote! { u16 });
            }
            if path.is_ident("i32") {
                return Ok(quote! { i32 });
            }
            if path.is_ident("u32") {
                return Ok(quote! { u32 });
            }
            if path.is_ident("i64") {
                return Ok(quote! { i64 });
            }
            if path.is_ident("u64") {
                return Ok(quote! { u64 });
            }
            if path.is_ident("f32") {
                return Ok(quote! { f32 });
            }
            if path.is_ident("f64") {
                return Ok(quote! { f64 });
            }
            if path.is_ident("bool") {
                return Ok(quote! { bool });
            }
            if path.is_ident("usize") {
                return Ok(quote! { u64 });
            }
            if path.is_ident("isize") {
                return Ok(quote! { i64 });
            }

            // Handle generic types like COption<T>, FatSlice<T>
            if let Some(segment) = path.segments.last() {
                let ident = &segment.ident;

                if ident == "COption" {
                    if let syn::PathArguments::AngleBracketed(args) = &segment.arguments
                        && let Some(syn::GenericArgument::Type(inner_ty)) = args.args.first()
                    {
                        let inner_staged = rust_type_to_staged_type(inner_ty)?;
                        return Ok(quote! { ::rust_lms::option::COptionType<#inner_staged> });
                    }
                    return Err("COption requires a type argument".to_string());
                }

                if ident == "FatSlice" {
                    if let syn::PathArguments::AngleBracketed(args) = &segment.arguments
                        && let Some(syn::GenericArgument::Type(inner_ty)) = args.args.first()
                    {
                        let inner_staged = rust_type_to_staged_type(inner_ty)?;
                        return Ok(quote! { ::rust_lms::ffi::RawSlice<#inner_staged> });
                    }
                    return Err("FatSlice requires a type argument".to_string());
                }

                if ident == "FatSliceMut" {
                    if let syn::PathArguments::AngleBracketed(args) = &segment.arguments
                        && let Some(syn::GenericArgument::Type(inner_ty)) = args.args.first()
                    {
                        let inner_staged = rust_type_to_staged_type(inner_ty)?;
                        return Ok(quote! { ::rust_lms::ffi::RawSliceMut<#inner_staged> });
                    }
                    return Err("FatSliceMut requires a type argument".to_string());
                }

                // `Option<&T>` / `Option<&mut T>`: a pointer that may be null.
                if ident == "Option"
                    && let syn::PathArguments::AngleBracketed(args) = &segment.arguments
                    && let Some(syn::GenericArgument::Type(Type::Reference(r))) = args.args.first()
                {
                    if matches!(&*r.elem, Type::Slice(_)) {
                        return Err("Option<&[T]> is not supported".to_string());
                    }
                    let elem_ty = &r.elem;
                    return Ok(if r.mutability.is_some() {
                        quote! {
                            ::rust_lms::option::OptMutRefType<::rust_lms::opaque::Opaque<#elem_ty>>
                        }
                    } else {
                        quote! {
                            ::rust_lms::option::OptRefType<::rust_lms::opaque::Opaque<#elem_ty>>
                        }
                    });
                }

                // Assume it's a custom struct type that implements StagedType
                return Ok(quote! { #path });
            }

            Err(format!("Unsupported type: {:?}", ty))
        }
        Type::Ptr(type_ptr) => {
            let elem_ty = &*type_ptr.elem;
            let inner_staged = rust_type_to_staged_type(elem_ty)?;

            if type_ptr.mutability.is_some() {
                // *mut T -> SMutPtr<T>
                Ok(quote! { ::rust_lms::refer::SMutPtr<#inner_staged> })
            } else {
                // *const T -> SPtr<T>
                Ok(quote! { ::rust_lms::refer::SPtr<#inner_staged> })
            }
        }
        Type::Reference(type_ref) => {
            let elem_ty = &*type_ref.elem;

            // Preserve slice references as staged slice references. Their ABI
            // remains the same two-word `(ptr, len)` representation, but the
            // marker now retains Rust's shared/unique distinction.
            if let Type::Slice(slice_ty) = elem_ty {
                let inner_ty = &*slice_ty.elem;
                if !matches!(inner_ty, Type::Path(_) | Type::Ptr(_)) {
                    return Err("a slice's elements must be values or raw pointers".to_string());
                }
                let inner_staged = rust_type_to_staged_type(inner_ty)?;

                if type_ref.mutability.is_some() {
                    return Ok(quote! {
                        ::rust_lms::refer::SRefMut<::rust_lms::slice::Slice<#inner_staged>>
                    });
                } else {
                    return Ok(quote! {
                        ::rust_lms::refer::SRef<::rust_lms::slice::Slice<#inner_staged>>
                    });
                }
            }

            // Generated code does not inspect an arbitrary referenced Rust
            // value, so retain its reference kind over an opaque pointee.
            if type_ref.mutability.is_some() {
                Ok(quote! {
                    ::rust_lms::refer::SRefMut<::rust_lms::opaque::Opaque<#elem_ty>>
                })
            } else {
                Ok(quote! {
                    ::rust_lms::refer::SRef<::rust_lms::opaque::Opaque<#elem_ty>>
                })
            }
        }
        Type::Tuple(tuple) if tuple.elems.is_empty() => {
            // () -> ()
            Ok(quote! { () })
        }
        _ => Err(format!(
            "Unsupported type for extern function: {:?}. \
            Supported types: primitives (i64, u64, f64, etc.), \
            pointers (*const T, *mut T), references (&T, &mut T), \
            slices (&[T], &mut [T]), COption<T>, FatSlice<T>, FatSliceMut<T>, \
            and #[repr(C)] structs with derive(StagedType)",
            ty
        )),
    }
}

/// `&[T]` / `&mut [T]`: the element type, and whether it is unique.
fn slice_elem(ty: &Type) -> Option<(&Type, bool)> {
    match ty {
        Type::Reference(r) => match &*r.elem {
            Type::Slice(slice) => Some((&*slice.elem, r.mutability.is_some())),
            _ => None,
        },
        _ => None,
    }
}

/// `Option<&T>` / `Option<&mut T>`.
fn optional_ref(ty: &Type) -> bool {
    let Type::Path(path) = ty else { return false };
    path.path.segments.last().is_some_and(|segment| {
        segment.ident == "Option"
            && matches!(&segment.arguments, syn::PathArguments::AngleBracketed(args)
                if matches!(args.args.first(), Some(syn::GenericArgument::Type(Type::Reference(_)))))
    })
}

/// The first lifetime other than `'_` that a fn signature names: in its generics, its
/// parameter types or its return type.
fn named_lifetime(sig: &syn::Signature) -> Option<syn::Lifetime> {
    fn scan(tokens: proc_macro2::TokenStream) -> Option<syn::Lifetime> {
        let mut tokens = tokens.into_iter().peekable();
        while let Some(token) = tokens.next() {
            match token {
                proc_macro2::TokenTree::Group(group) => {
                    if let Some(lt) = scan(group.stream()) {
                        return Some(lt);
                    }
                }
                proc_macro2::TokenTree::Punct(p) if p.as_char() == '\'' => {
                    if let Some(proc_macro2::TokenTree::Ident(ident)) = tokens.peek()
                        && ident != "_"
                    {
                        return Some(syn::Lifetime {
                            apostrophe: p.span(),
                            ident: ident.clone(),
                        });
                    }
                }
                _ => {}
            }
        }
        None
    }
    if let Some(lt) = sig.generics.lifetimes().next() {
        return Some(lt.lifetime.clone());
    }
    sig.inputs
        .iter()
        .find_map(|arg| scan(arg.to_token_stream()))
        .or_else(|| scan(sig.output.to_token_stream()))
}

/// Make a Rust fn callable from staged code.
///
/// Generates a marker type (`my_fn` -> `MyFnExtern`) that implements `ExternFn`, and an
/// `extern "C"` thunk the kernel calls: it reads each argument out of the kernel's memory,
/// calls the fn, and writes its result back. So the target is an ordinary `fn`: no
/// `extern "C"`, no `#[no_mangle]` (an `extern "C"` fn is accepted too).
///
/// # Supported types
///
/// - Primitives: `i8`..`u64`, `i128`, `u128`, `f32`, `f64`, `bool`, `usize`, `isize`
/// - Pointers: `*const T`, `*mut T` (the fn must be `unsafe` to read through them)
/// - References: `&T`, `&mut T` (staged as `SRef`/`SRefMut<Opaque<T>>`)
/// - Slices: `&[T]`, `&mut [T]` (staged as `SRef`/`SRefMut<Slice<T>>`; they cross as a
///   `(ptr, len)` pair and the thunk rebuilds the slice)
/// - Results only: `Option<&T>`, `Option<&mut T>` (null is `None`)
/// - `COption<T>`, `FatSlice<T>`, `FatSliceMut<T>`
/// - `#[repr(C)]` structs with `derive(StagedType)`
///
/// # Safety classes
///
/// - A safe fn is a `SafeExternFn`: `call_externN` calls it.
/// - A safe fn whose result borrows from its arguments (`&T`, `&[T]`, `Option<&T>`, a
///   `'_` path) is a `LendingExternFn`: a kernel takes the result through `ctx.lend1`.
/// - An `unsafe fn`, and one returning a `FatSlice`, need `call_externN_unchecked`.
///
/// A signature may not name a lifetime (`&'static T`, `fn f<'a>`): a staged argument
/// lives only for the call.
///
/// # Generic functions
///
/// Type parameters (not lifetime or const parameters) are supported: they become
/// parameters of the marker, and each instantiation gets its own monomorphic
/// thunk. A type parameter used directly as a parameter or return type must be
/// bounded by `StagedType` in the function's own bounds; behind a reference
/// (`&mut Slot<R>`, staged as `SRefMut<Opaque<Slot<R>>>`) it needs no such bound.
///
/// ```ignore
/// #[extern_fn]
/// pub fn widen<T: StagedType + Copy + Into<i64>>(x: T) -> i64 {
///     x.into()
/// }
/// // Usage: compiler.extern_fn::<WidenExtern<i32>>()
/// ```
///
/// # Example
///
/// ```ignore
/// #[extern_fn]
/// pub fn sum_array(data: &[i64]) -> i64 {
///     data.iter().sum()
/// }
///
/// let sum = compiler.extern_fn::<SumArrayExtern>();
/// let total = ctx.bind(call_extern1(sum, slice));
/// ```
#[proc_macro_attribute]
pub fn extern_fn(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let input = parse_macro_input!(item as ItemFn);

    // The target is called by a generated `extern "C"` thunk, so it is an ordinary Rust
    // fn; `extern "C"` is accepted (a symbol that is also exported), no other ABI is.
    if let Some(abi) = &input.sig.abi
        && abi
            .name
            .as_ref()
            .is_some_and(|name| name.value() != "C" && name.value() != "Rust")
    {
        return syn::Error::new_spanned(
            abi,
            "#[extern_fn] targets are plain Rust fns (or extern \"C\")",
        )
        .to_compile_error()
        .into();
    }

    // A named lifetime (`&'static T`, `fn f<'a>`) would let a per-call staged borrow be
    // typed as one that outlives the call: the fn could stash it. Only elided (`&T`,
    // `'_`) lifetimes, which the call bounds, are accepted.
    if let Some(lt) = named_lifetime(&input.sig) {
        return syn::Error::new_spanned(
            lt,
            "#[extern_fn] signatures may not name lifetimes: a staged argument lives only \
             for the call, so write `&T` (or `'_`)",
        )
        .to_compile_error()
        .into();
    }

    let fn_name = &input.sig.ident;
    let fn_name_str = fn_name.to_string();

    // Generate the type name: my_function -> MyFunctionExtern
    let type_name = {
        let chars = fn_name_str.chars();
        let mut result = String::new();
        let mut capitalize_next = true;

        for c in chars {
            if c == '_' {
                capitalize_next = true;
            } else if capitalize_next {
                result.push(c.to_ascii_uppercase());
                capitalize_next = false;
            } else {
                result.push(c);
            }
        }

        format_ident!("{}Extern", result)
    };

    // Type parameters become parameters of the marker, so each instantiation is
    // its own `ExternFn` with a monomorphic thunk. Lifetime and const parameters
    // are not supported.
    let generics = &input.sig.generics;
    if let Some(param) = generics
        .params
        .iter()
        .find(|p| !matches!(p, syn::GenericParam::Type(_)))
    {
        return syn::Error::new_spanned(
            param,
            "#[extern_fn] supports type parameters only (no lifetime or const parameters)",
        )
        .to_compile_error()
        .into();
    }
    let type_params: Vec<_> = generics.type_params().map(|p| &p.ident).collect();
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let static_bounds = quote! { #(#type_params: 'static,)* };
    let impl_where = match where_clause {
        Some(w) => {
            let preds = &w.predicates;
            quote! { where #preds, #static_bounds }
        }
        None if type_params.is_empty() => quote! {},
        None => quote! { where #static_bounds },
    };
    let marker_def = if type_params.is_empty() {
        quote! { pub struct #type_name; }
    } else {
        quote! {
            pub struct #type_name #impl_generics (
                ::core::marker::PhantomData<fn() -> (#(#type_params,)*)>
            ) #where_clause;
        }
    };
    let turbofish = if type_params.is_empty() {
        quote! {}
    } else {
        quote! { ::<#(#type_params),*> }
    };

    // Extract parameter types
    let mut param_staged_types = Vec::new();
    let mut param_rust_types = Vec::new();
    let mut errors = Vec::new();

    for input_arg in &input.sig.inputs {
        match input_arg {
            FnArg::Typed(pat_type) => {
                let ty = &*pat_type.ty;
                param_rust_types.push(ty.clone());
                match rust_type_to_staged_type(ty) {
                    Ok(staged_type) => param_staged_types.push(staged_type),
                    Err(e) => errors.push(syn::Error::new_spanned(ty, e)),
                }
            }
            FnArg::Receiver(_) => {
                errors.push(syn::Error::new_spanned(
                    input_arg,
                    "extern \"C\" functions cannot have self parameters",
                ));
            }
        }
    }

    // A result type with an elided lifetime (`BorrowedIter<'_, T>`) borrows from the
    // arguments, like a reference: its staged type is the `'static` one (lifetimes are
    // erased in staged types), and the fn is lending, not safe (see below).
    let (return_staged_source, returns_elided_path) = match &input.sig.output {
        ReturnType::Type(_, ty) => match elided_to_static(ty) {
            Some(staged) => (Some(staged), true),
            None => (Some((**ty).clone()), false),
        },
        ReturnType::Default => (None, false),
    };

    // Extract return type
    let return_staged_type = match &return_staged_source {
        None => quote! { () },
        Some(ty) => match rust_type_to_staged_type(ty) {
            Ok(staged_type) => staged_type,
            Err(e) => {
                errors.push(syn::Error::new_spanned(ty, e));
                quote! { () }
            }
        },
    };
    let return_rust_type = match &input.sig.output {
        ReturnType::Default => quote! { () },
        ReturnType::Type(_, ty) => quote! { #ty },
    };

    // If there were any errors, return them
    if !errors.is_empty() {
        let compile_errors: proc_macro2::TokenStream =
            errors.into_iter().map(|e| e.to_compile_error()).collect();
        return TokenStream::from(quote! {
            #input
            #compile_errors
        });
    }

    let args_staged_type = if param_staged_types.is_empty() {
        quote! { () }
    } else {
        quote! { (#(#param_staged_types,)*) }
    };

    // A returned `FatSlice`/`FatSliceMut` is a borrow staged code cannot track: it could
    // hold it past a later call that frees its buffer. Return `&[T]` instead, which lends.
    let returns_fat_slice = |ty: &Type| {
        matches!(ty, Type::Path(p) if p.path.segments.last().is_some_and(|s| {
            s.ident == "FatSlice" || s.ident == "FatSliceMut"
        }))
    };
    let return_ty = match &input.sig.output {
        ReturnType::Type(_, ty) => Some(&**ty),
        ReturnType::Default => None,
    };
    // A result that borrows from the reference arguments (`&T`, `&[T]`, `Option<&T>`, a
    // `'_` path: the signature names no lifetime, so elision ties it to them).
    let returns_borrow = returns_elided_path
        || return_ty.is_some_and(|ty| matches!(ty, Type::Reference(_)) || optional_ref(ty));

    // A by-value argument is read out of the kernel's storage into the function, which
    // then owns it: only a `CopyType` value may be, or a kernel could hand away (and
    // the function drop, or keep) a value the host still owns. Higher-ranked, so a type
    // that is not `CopyType` makes the call unchecked rather than a compile error.
    let by_value_copy: Vec<_> = (input.sig.inputs.iter())
        .zip(&param_staged_types)
        .filter(|(arg, _)| matches!(arg, FnArg::Typed(t) if matches!(&*t.ty, Type::Path(_))))
        .map(|(_, staged)| quote! { for<'__by_value> #staged: ::rust_lms::types::CopyType, })
        .collect();
    let safe_where = match where_clause {
        Some(w) => {
            let preds = &w.predicates;
            quote! { where #preds, #static_bounds #(#by_value_copy)* }
        }
        None => quote! { where #static_bounds #(#by_value_copy)* },
    };
    // Reference and slice parameters are safe: `call_externN` receives an `SRef`/`SRefMut`
    // and reborrows it for the call, and the thunk rebuilds a slice from its `(ptr, len)`.
    let safe_extern_impl =
        if input.sig.unsafety.is_some() || return_ty.is_some_and(returns_fat_slice) {
            quote! {}
        } else if returns_borrow {
            // Its result borrows from its reference arguments, so a kernel takes it through
            // a lend.
            quote! {
                #[allow(unsafe_code)]
                unsafe impl #impl_generics ::rust_lms::ffi::LendingExternFn
                    for #type_name #ty_generics #safe_where {}
            }
        } else {
            quote! {
                #[allow(unsafe_code)]
                unsafe impl #impl_generics ::rust_lms::ffi::SafeExternFn
                    for #type_name #ty_generics #safe_where {}
            }
        };

    // The thunk reads each argument (and writes the result) as its declared Rust
    // type, so that type must be the runtime value of the staged type it maps to.
    // Most mappings are to a different marker (`&T` -> `SRef<T>`) whose runtime
    // value is fixed by rust-lms. A type that maps to itself, a struct path, must
    // prove it: this rejects staged markers such as the uninhabited
    // `NameStaged` of a borrowed struct, whose runtime value is a raw twin.
    let self_mapped = |ty: &Type| -> bool {
        let Type::Path(type_path) = ty else {
            return false;
        };
        let Some(last) = type_path.path.segments.last() else {
            return false;
        };
        let special = [
            "usize",
            "isize",
            "COption",
            "FatSlice",
            "FatSliceMut",
            "Option",
        ];
        !special.iter().any(|name| last.ident == name)
            && !type_params
                .iter()
                .any(|param| mentions_ident(quote!(#ty), param))
    };
    let runtime_value_checks: Vec<_> = input
        .sig
        .inputs
        .iter()
        .filter_map(|arg| match arg {
            FnArg::Typed(pat_type) => Some(&*pat_type.ty),
            FnArg::Receiver(_) => None,
        })
        // The result as staged: a `'_` in it is `'static` (the same layout).
        .chain(return_staged_source.as_ref())
        // A slice's elements are read as their declared type too.
        .map(|ty| slice_elem(ty).map_or(ty, |(elem, _)| elem))
        .filter(|ty| self_mapped(ty))
        .map(|ty| quote! { __rust_lms_is_runtime_value::<#ty, #ty>(); })
        .collect();

    let thunk_name = format_ident!("__rust_lms_thunk_{}", fn_name);
    let thunk_args: Vec<_> = (0..param_rust_types.len())
        .map(|index| format_ident!("__rust_lms_arg_{index}"))
        .collect();
    let thunk_arg_ptrs: Vec<_> = (0..param_rust_types.len())
        .map(|index| format_ident!("__rust_lms_arg_ptr_{index}"))
        .collect();

    // A slice crosses as its `(ptr, len)` pair: rebuilt here, not read as a `&[T]`,
    // whose layout Rust does not fix.
    let arg_reads: Vec<_> = (param_rust_types.iter())
        .zip(&thunk_arg_ptrs)
        .map(|(ty, ptr)| match slice_elem(ty) {
            Some((elem, false)) => quote! { ::rust_lms::_internal::slice_arg::<#elem>(#ptr) },
            Some((elem, true)) => quote! { ::rust_lms::_internal::slice_mut_arg::<#elem>(#ptr) },
            None => quote! { #ptr.cast::<#ty>().read() },
        })
        .collect();
    let result_write = match return_ty.and_then(slice_elem) {
        Some((elem, false)) => quote! {
            unsafe { ::rust_lms::_internal::slice_result::<#elem>(__rust_lms_output, __rust_lms_result) }
        },
        Some((elem, true)) => quote! {
            unsafe {
                ::rust_lms::_internal::slice_mut_result::<#elem>(__rust_lms_output, __rust_lms_result)
            }
        },
        None => quote! {
            if ::core::mem::size_of::<#return_rust_type>() != 0 {
                unsafe {
                    __rust_lms_output
                        .cast::<#return_rust_type>()
                        .write(__rust_lms_result);
                }
            }
        },
    };

    // Generate the output
    let expanded = quote! {
        #input

        /// Auto-generated extern function metadata type.
        ///
        /// Use with `compiler.extern_fn::<#type_name>()` to get a callable handle.
        #[allow(non_camel_case_types)]
        #marker_def

        #[doc(hidden)]
        #[allow(unsafe_code)]
        unsafe extern "C" fn #thunk_name #impl_generics (
            #(#thunk_arg_ptrs: *const u8,)*
            __rust_lms_output: *mut u8,
        ) #where_clause {
            fn __rust_lms_is_runtime_value<S, R>()
            where
                S: ::rust_lms::types::StagedType<RuntimeValue = R>,
            {
            }
            #(#runtime_value_checks)*
            #(
                let #thunk_args: #param_rust_types = unsafe { #arg_reads };
            )*
            let __rust_lms_result: #return_rust_type = unsafe {
                #fn_name #turbofish (#(#thunk_args),*)
            };
            #result_write
        }

        #[allow(unsafe_code)]
        unsafe impl #impl_generics ::rust_lms::ffi::ExternFn
            for #type_name #ty_generics #impl_where
        {
            type Args = #args_staged_type;
            type Ret = #return_staged_type;

            const NAME: &'static str = #fn_name_str;
            const FN_PTR: *const u8 = #thunk_name #turbofish as *const u8;
        }

        #safe_extern_impl
    };

    TokenStream::from(expanded)
}
