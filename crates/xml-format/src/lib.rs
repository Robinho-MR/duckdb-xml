//! XML primitives for the DuckDB XML extension, independent of DuckDB: a zero-copy tokenizer, unescaping, encoding
//! detection, record splitting, schema inference, an XPath 1.0 engine and an XML writer.
pub mod dom;
pub mod encoding;
pub mod error;
pub mod escape;
pub mod infer;
pub mod records;
pub mod structural;
pub mod tokenizer;
pub mod validate;
pub mod values;
pub mod xpath;
pub mod xsd;
pub mod xsd_regex;

pub use error::{XmlError, XmlResult};
