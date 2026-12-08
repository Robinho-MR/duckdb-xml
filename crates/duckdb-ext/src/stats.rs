//! Column statistics: what the engine knows (or is told) about the values of a column.
//!
//! A [`Stats`] is either *borrowed* from the engine (the result statistics handed to a stats callback, valid for the
//! callback only, tracked by the lifetime parameter) or *owned* ([`Stats::new`], destroyed on drop). Owned
//! statistics describe a group of rows (a stripe, a row group) and are checked against a predicate with
//! [`Expression::check_statistics`](crate::expression::Expression::check_statistics).
use std::marker::PhantomData;
use std::ptr;

use crate::context::Factory;
use crate::error::Result;
use crate::logical_type::LogicalType;
use crate::sys;
use crate::table_function::{call, out};
use crate::value::Value;

/// The statistics of a column. See the [module documentation](self).
pub struct Stats<'a> {
    raw: sys::duckdb_v2_stats_handle,
    owned: bool,
    _borrow: PhantomData<&'a ()>,
}

impl Stats<'static> {
    /// Creates owned statistics for a column of type `ty`, starting out unknown (every kind of value possible).
    /// Narrow them with the setters, then check a predicate against them.
    pub fn new(factory: Factory, ty: &LogicalType) -> Result<Self> {
        let raw = out!(ptr::null_mut(), sys::duckdb_v2_stats_create, factory.raw(), ty.raw())?;
        Ok(Self { raw, owned: true, _borrow: PhantomData })
    }
}

impl<'a> Stats<'a> {
    /// Wraps borrowed statistics.
    ///
    /// # Safety
    /// `raw` must be a valid statistics handle that stays valid for `'a` and is not destroyed by anybody else while
    /// this wrapper exists.
    pub unsafe fn from_raw_borrowed(raw: sys::duckdb_v2_stats_handle) -> Self {
        Self { raw, owned: false, _borrow: PhantomData }
    }

    /// The raw handle.
    pub fn raw(&self) -> sys::duckdb_v2_stats_handle {
        self.raw
    }

    /// Whether a value can be NULL. `false` guarantees every value is non-NULL.
    pub fn can_have_null(&self) -> Result<bool> {
        out!(false, sys::duckdb_v2_stats_can_have_null, self.raw)
    }

    /// Whether a value can be valid (non-NULL). `false` guarantees every value is NULL. When this and
    /// [`Self::can_have_null`] are both false there are no values at all.
    pub fn can_have_valid(&self) -> Result<bool> {
        out!(false, sys::duckdb_v2_stats_can_have_valid, self.raw)
    }

    /// Sets whether a value can be NULL. `false` is a guarantee the engine relies on; `true` is always safe. Fails
    /// for read-only statistics, such as those of an argument.
    pub fn set_can_have_null(&self, value: bool) -> Result<()> {
        call!(sys::duckdb_v2_stats_set_can_have_null, self.raw, value)
    }

    /// Sets whether a value can be valid (non-NULL). `false` is a guarantee the engine relies on; `true` is always
    /// safe. Fails for read-only statistics.
    pub fn set_can_have_valid(&self, value: bool) -> Result<()> {
        call!(sys::duckdb_v2_stats_set_can_have_valid, self.raw, value)
    }

    /// The statistics as a STRUCT value with one field per known statistic, the shape of the SQL function `stats()`:
    /// `min` and `max`, `has_null`, `has_no_null`, `approx_unique`, `child_stats` for nested types, ... A field is
    /// absent when that statistic is unknown. An owned value.
    pub fn get_value(&self) -> Result<Value> {
        let handle = out!(ptr::null_mut(), sys::duckdb_v2_stats_get_value, self.raw)?;
        // SAFETY: the returned value is owned by the caller
        Ok(unsafe { Value::from_raw(handle) })
    }

    /// Narrows the statistics from a STRUCT value in the shape [`Self::get_value`] returns: a field that is set
    /// replaces that statistic, a NULL or absent field leaves it unchanged. `{'min': 20, 'max': 30, 'has_null':
    /// false}` on an INTEGER column reports exactly those bounds and the absence of NULLs. A bound is a value of the
    /// column's type, or one that casts to it. Every statistic states what can occur: a bound that excludes a value
    /// the scan then produces, or `has_null: false` for a column with NULLs, produces wrong query results. Fails for
    /// read-only statistics or an ill-formed value.
    pub fn set_value(&self, value: &Value) -> Result<()> {
        call!(sys::duckdb_v2_stats_set_value, self.raw, value.raw())
    }

    /// Merges `other` into these statistics: afterwards they describe the values of both. Both must describe the
    /// same type.
    pub fn merge(&self, other: &Stats<'_>) -> Result<()> {
        call!(sys::duckdb_v2_stats_merge, self.raw, other.raw)
    }

    /// Makes these statistics equal to `other`.
    pub fn assign(&self, other: &Stats<'_>) -> Result<()> {
        call!(sys::duckdb_v2_stats_assign, self.raw, other.raw)
    }
}

impl Drop for Stats<'_> {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: owned statistics are destroyed exactly once
            unsafe { sys::duckdb_v2_stats_destroy(&mut self.raw) };
        }
    }
}
