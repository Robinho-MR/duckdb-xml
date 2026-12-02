//! The arguments of a call being bound.
use std::marker::PhantomData;
use std::ptr;

use crate::error::Result;
use crate::logical_type::LogicalType;
use crate::sys;
use crate::table_function::{call, out, out_string, str_parts};
use crate::value::Value;

/// The sizes of the four parts of a call's argument list, which follow each other in this order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArgumentCounts {
    /// One argument per positional-only and standard parameter, in declaration order.
    pub positional_fixed: usize,
    /// The arguments `*args` received.
    pub positional_variadic: usize,
    /// One argument per named-only parameter, in declaration order.
    pub named_fixed: usize,
    /// The arguments `**kwargs` received.
    pub named_variadic: usize,
}

impl ArgumentCounts {
    /// The index of the first named argument.
    pub fn named_offset(&self) -> usize {
        self.positional_fixed + self.positional_variadic
    }

    /// The number of arguments in all four parts.
    pub fn total(&self) -> usize {
        self.named_offset() + self.named_fixed + self.named_variadic
    }
}

/// The arguments of the call being bound, ordered as positional fixed parameters, `*args`, named-only parameters, then
/// `**kwargs`. A standard parameter passed by name is at its declared position, and an omitted parameter carries its
/// default. [`Self::value`] folds constant arguments on demand and returns any evaluation errors.
#[derive(Debug)]
pub struct BindArguments<'a> {
    handle: sys::duckdb_v2_function_bind_info_handle,
    _callback: PhantomData<&'a ()>,
}

/// An owned argument type and constant value supplied to a table function's bind callback.
#[derive(Debug)]
pub struct BindArgument {
    /// The argument's resolved logical type.
    pub logical_type: LogicalType,
    /// The constant value, if the argument can be folded at bind time.
    ///
    /// SQL NULL is represented by `Some` containing a null [`Value`], not `None`.
    pub value: Option<Value>,
    /// The declared parameter name; empty for positional `*args`.
    pub name: String,
}

impl<'a> BindArguments<'a> {
    pub(crate) fn new(handle: sys::duckdb_v2_function_bind_info_handle) -> Self {
        Self { handle, _callback: PhantomData }
    }

    /// Returns the number of arguments.
    pub fn len(&self) -> Result<usize> {
        self.counts().map(|counts| counts.total())
    }

    /// Returns the sizes of the four consecutive argument-list parts.
    pub fn counts(&self) -> Result<ArgumentCounts> {
        let (mut positional_fixed, mut positional_variadic, mut named_fixed, mut named_variadic) = (0, 0, 0, 0);
        call!(
            sys::duckdb_v2_function_bind_get_arg_count,
            self.handle,
            &mut positional_fixed,
            &mut positional_variadic,
            &mut named_fixed,
            &mut named_variadic
        )?;
        Ok(ArgumentCounts {
            positional_fixed: positional_fixed as usize,
            positional_variadic: positional_variadic as usize,
            named_fixed: named_fixed as usize,
            named_variadic: named_variadic as usize,
        })
    }

    /// Returns whether the call site has no arguments.
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// Returns the resolved logical type of argument `index`.
    pub fn logical_type(&self, index: usize) -> Result<LogicalType> {
        let handle =
            out!(ptr::null_mut(), sys::duckdb_v2_function_bind_get_arg_type, self.handle, index as sys::idx_t)?;
        // SAFETY: the returned type is owned by the caller
        Ok(unsafe { LogicalType::from_raw(handle) })
    }

    /// Folds argument `index` to a constant, or returns `None` when it is not constant.
    ///
    /// SQL NULL is represented by `Some` containing a null [`Value`]. Errors raised while evaluating a constant
    /// argument, such as a failing cast, are returned.
    pub fn value(&self, index: usize) -> Result<Option<Value>> {
        match out!(ptr::null_mut(), sys::duckdb_v2_function_bind_get_arg_value, self.handle, index as sys::idx_t) {
            // SAFETY: the returned value is owned by the caller
            Ok(handle) => Ok(Some(unsafe { Value::from_raw(handle) })),
            // Not foldable: a non-constant argument, or an unbound prepared parameter
            Err(error)
                if error.code == sys::DUCKDB_V2_ERROR_QUERY_BINDER
                    || error.code == sys::DUCKDB_V2_ERROR_QUERY_PARAMETER_NOT_RESOLVED =>
            {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Returns the declared parameter name, the caller's name for `**kwargs`, or empty for `*args`.
    pub fn name(&self, index: usize) -> Result<String> {
        out_string!(sys::duckdb_v2_function_bind_get_arg_name, self.handle, index as sys::idx_t)
    }

    /// Finds an argument case-insensitively, skipping positional-only parameters. Returns `Ok(None)` if no argument
    /// matches the name.
    pub fn index(&self, name: &str) -> Result<Option<usize>> {
        let (name, name_length) = str_parts(name);
        let (mut index, mut found) = (0, false);
        call!(sys::duckdb_v2_function_bind_get_arg_index, self.handle, name, name_length, &mut index, &mut found)?;
        Ok(found.then_some(index as usize))
    }

    /// Collects every argument with its folded value.
    pub(crate) fn collect(&self) -> Result<Vec<BindArgument>> {
        (0..self.len()?)
            .map(|index| {
                Ok(BindArgument {
                    logical_type: self.logical_type(index)?,
                    value: self.value(index)?,
                    name: self.name(index)?,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argument_counts() {
        let counts = ArgumentCounts { positional_fixed: 2, positional_variadic: 1, named_fixed: 3, named_variadic: 4 };
        assert_eq!(counts.named_offset(), 3);
        assert_eq!(counts.total(), 10);
    }
}
