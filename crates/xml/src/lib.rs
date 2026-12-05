//! The XML extension for DuckDB, written against the C extension API (v2).
pub mod builder;
pub mod bz2;
pub mod copy;
pub mod functions;
pub mod options;
pub mod parser;
pub mod scan;
pub mod schema;
pub mod source;
pub mod variant;
pub mod xmltable;

duckdb_ext::entrypoint!(xml, |ext, ctx| {
    let factory = ctx.try_factory()?;
    scan::register(&ext, factory)?;
    functions::register(&ext, factory)?;
    copy::register(&ext)?;
    Ok(())
});
