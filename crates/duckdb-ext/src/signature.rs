//! Function parameter declarations.
//!
//! Declare parameters with [`FunctionParameter`] and collect them in a [`SignatureBuilder`], which is passed to a
//! function builder such as [`TableFunctionBuilder`](crate::table_function::TableFunctionBuilder). A
//! [`FunctionDocumentationBuilder`] optionally describes the function. Callbacks receive the arguments in the
//! parameter-kind order described by [`SignatureBuilder::param`].
//!
//! ```ignore
//! let signature = SignatureBuilder::new()
//!     .param(FunctionParameter::with_type("file", factory.any()?))
//!     .param(FunctionParameter::with_type("limit", factory.bigint()?).default_value(Value::bigint(factory, 10)?))
//!     .documentation(FunctionDocumentationBuilder::new().description("Reads a file."));
//! ```
use std::ptr;

use crate::error::Result;
use crate::logical_type::LogicalType;
use crate::sys;
use crate::table_function::{call, str_parts};
use crate::value::Value;

/// How a caller passes the argument of a parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum FunctionParameterKind {
    /// Passed by position only.
    PositionalOnly = sys::DUCKDB_V2_FUNCTION_PARAMETER_KIND_POSITIONAL_ONLY,
    /// Passed by position or by name.
    Standard = sys::DUCKDB_V2_FUNCTION_PARAMETER_KIND_STANDARD,
    /// `*args`: receives the positional arguments left over.
    PositionalVariadic = sys::DUCKDB_V2_FUNCTION_PARAMETER_KIND_POSITIONAL_VARIADIC,
    /// Passed by name only.
    Named = sys::DUCKDB_V2_FUNCTION_PARAMETER_KIND_NAMED_ONLY,
    /// `**kwargs`: receives the named arguments that match no other parameter.
    NamedVariadic = sys::DUCKDB_V2_FUNCTION_PARAMETER_KIND_NAMED_VARIADIC,
}

/// A parameter of a function: a name, a type, how it is passed and an optional default.
#[derive(Debug)]
pub struct FunctionParameter {
    name: String,
    kind: FunctionParameterKind,
    logical_type: LogicalType,
    default_value: Option<Value>,
}

impl FunctionParameter {
    /// A required parameter of the given type (`ANY` leaves the argument un-cast), passed by position or by name.
    pub fn with_type(name: impl Into<String>, logical_type: LogicalType) -> Self {
        FunctionParameter {
            name: name.into(),
            kind: FunctionParameterKind::Standard,
            logical_type,
            default_value: None,
        }
    }

    /// A `*args` parameter whose arguments have the given type.
    pub fn vararg(name: impl Into<String>, logical_type: LogicalType) -> Self {
        Self::with_type(name, logical_type).kind(FunctionParameterKind::PositionalVariadic)
    }

    /// Makes the parameter optional: when the caller omits it the function receives `value`.
    pub fn default_value(mut self, value: Value) -> Self {
        self.default_value = Some(value);
        self
    }

    /// Sets how the parameter is passed.
    pub fn kind(mut self, kind: FunctionParameterKind) -> Self {
        self.kind = kind;
        self
    }
}

/// The documentation of a function, reported by `duckdb_functions()`.
#[derive(Debug, Default)]
pub struct FunctionDocumentationBuilder {
    description: Option<String>,
    // (title, example) pairs.
    examples: Vec<(String, String)>,
    categories: Vec<String>,
}

impl FunctionDocumentationBuilder {
    /// Starts an empty documentation.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the description.
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Adds an example call (`title` may be empty).
    pub fn add_example(mut self, title: impl Into<String>, example: impl Into<String>) -> Self {
        self.examples.push((title.into(), example.into()));
        self
    }

    /// Adds a category the function belongs to.
    pub fn add_category(mut self, category: impl Into<String>) -> Self {
        self.categories.push(category.into());
        self
    }

    fn build(&self, handle: sys::duckdb_v2_function_docs_handle) -> Result<()> {
        if let Some(description) = &self.description {
            let (text, length) = str_parts(description);
            call!(sys::duckdb_v2_function_docs_set_description, handle, text, length)?;
        }
        for (title, example) in &self.examples {
            let (title, title_length) = str_parts(title);
            let (example, example_length) = str_parts(example);
            call!(sys::duckdb_v2_function_docs_add_example, handle, title, title_length, example, example_length)?;
        }
        for category in &self.categories {
            let (text, length) = str_parts(category);
            call!(sys::duckdb_v2_function_docs_add_category, handle, text, length)?;
        }
        Ok(())
    }
}

/// The parameters, return type and documentation of a function.
#[derive(Debug, Default)]
pub struct SignatureBuilder {
    parameters: Vec<FunctionParameter>,
    return_type: Option<LogicalType>,
    documentation: Option<FunctionDocumentationBuilder>,
}

impl SignatureBuilder {
    /// Starts a signature without parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a parameter. The signature orders its parameters by kind (positional, `*args`, named, `**kwargs`), and
    /// parameters of the same kind in the order they were added; callbacks receive the arguments in that order.
    pub fn param(mut self, parameter: FunctionParameter) -> Self {
        self.parameters.push(parameter);
        self
    }

    /// Sets the return type, for the functions that have one.
    pub fn return_type(mut self, logical_type: LogicalType) -> Self {
        self.return_type = Some(logical_type);
        self
    }

    /// Sets the documentation.
    pub fn documentation(mut self, documentation: FunctionDocumentationBuilder) -> Self {
        self.documentation = Some(documentation);
        self
    }

    pub(crate) fn build(
        self,
        handle: sys::duckdb_v2_function_signature_handle,
        docs_handle: sys::duckdb_v2_function_docs_handle,
    ) -> Result<()> {
        if let Some(return_type) = &self.return_type {
            call!(sys::duckdb_v2_function_signature_set_return_type, handle, return_type.raw())?;
        }
        for parameter in &self.parameters {
            let (name, name_length) = str_parts(&parameter.name);
            call!(
                sys::duckdb_v2_function_signature_add_parameter,
                handle,
                name,
                name_length,
                parameter.logical_type.raw(),
                parameter.default_value.as_ref().map_or(ptr::null_mut(), |value| value.raw()),
                parameter.kind as sys::DUCKDB_V2_FUNCTION_PARAMETER_KIND
            )?;
        }
        match &self.documentation {
            Some(documentation) => documentation.build(docs_handle),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_match_the_c_values() {
        assert_eq!(FunctionParameterKind::Standard as u32, 1);
        assert_eq!(FunctionParameterKind::Named as u32, 3);
    }
}
