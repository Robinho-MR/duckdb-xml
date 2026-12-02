//! The XML extension for DuckDB, written against the C extension API (v2).
pub mod builder;
pub mod options;
pub mod parser;
pub mod scan;
pub mod schema;
pub mod source;

duckdb_ext::entrypoint!(xml, |ext, ctx| {
    let factory = ctx.try_factory()?;
    scan::register(&ext, factory)?;
    Ok(())
});
