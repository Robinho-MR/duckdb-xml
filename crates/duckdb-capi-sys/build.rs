//! Generates the bindings of DuckDB's C extension API (v2).
//!
//! A loadable extension cannot link against DuckDB: every call goes through the `duckdb_ext_api_v2` function table the
//! host hands over on load. bindgen produces the types and the plain `extern "C"` declarations of `duckdb_v2.h`; this
//! script turns each declaration into a function with the same signature that calls through the table.
use std::{env, fs, path::PathBuf};

use quote::{format_ident, quote};
use syn::{ForeignItem, Item};

fn main() {
    let include = env::var("DUCKDB_V2_INCLUDE_DIR")
        .unwrap_or_else(|_| format!("{}/../../duckdb/src/include", env::var("CARGO_MANIFEST_DIR").unwrap()));
    println!("cargo:rerun-if-env-changed=DUCKDB_V2_INCLUDE_DIR");
    println!("cargo:rerun-if-changed={include}/duckdb_v2.h");
    println!("cargo:rerun-if-changed={include}/duckdb_extension_v2.h");

    let bindings = bindgen::Builder::default()
        .header(format!("{include}/duckdb_extension_v2.h"))
        .clang_arg("-DDUCKDB_V2_API_ALLOW_UNSTABLE=1")
        .clang_arg("-DDUCKDB_EXTENSION_NAME=xml")
        .allowlist_type("duckdb.*")
        .allowlist_function("duckdb.*")
        .allowlist_var("DUCKDB.*")
        .allowlist_type("idx_t")
        .allowlist_type("sel_t")
        .default_enum_style(bindgen::EnumVariation::Consts)
        .prepend_enum_name(false)
        .derive_default(false)
        .layout_tests(false)
        .generate_comments(true)
        .generate()
        .expect("bindgen failed");
    let code = bindings.to_string();
    let file = syn::parse_file(&code).expect("generated bindings do not parse");

    let mut out_items = Vec::new();
    let mut table_fns = std::collections::HashSet::new();
    for item in &file.items {
        if let Item::Struct(s) = item {
            if s.ident == "duckdb_ext_api_v2" {
                if let syn::Fields::Named(f) = &s.fields {
                    for field in &f.named {
                        table_fns.insert(field.ident.as_ref().unwrap().to_string());
                    }
                }
            }
        }
    }
    for item in file.items {
        match item {
            Item::ForeignMod(m) => {
                for f in m.items {
                    if let ForeignItem::Fn(f) = f {
                        let name = f.sig.ident.to_string();
                        if !table_fns.contains(&name) {
                            continue;
                        }
                        let ident = format_ident!("{}", name);
                        let attrs = f.attrs;
                        let mut sig = f.sig;
                        sig.unsafety = Some(Default::default());
                        let args: Vec<_> = sig
                            .inputs
                            .iter()
                            .map(|a| match a {
                                syn::FnArg::Typed(t) => t.pat.clone(),
                                _ => unreachable!(),
                            })
                            .collect();
                        out_items.push(quote! {
                            #(#attrs)*
                            #[inline]
                            pub #sig {
                                // SAFETY: the table is filled before the extension entry point runs.
                                ((*(*core::ptr::addr_of!(crate::API)).as_ptr()).#ident.unwrap_unchecked())(#(#args),*)
                            }
                        });
                    }
                }
            }
            other => out_items.push(quote! { #other }),
        }
    }
    let tokens = quote! { #(#out_items)* };
    let formatted = prettyplease::unparse(&syn::parse2(tokens).unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("bindings.rs");
    fs::write(out, formatted).unwrap();
}
