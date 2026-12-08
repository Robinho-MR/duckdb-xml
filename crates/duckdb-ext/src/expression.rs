//! Bound expression trees, as handed to filter pushdown callbacks.
//!
//! An [`Expression`] is a read-only, borrowed node of a bound expression: every column and function of it has been
//! resolved by the engine. It is only valid for the duration of the callback that handed it out (the lifetime
//! parameter keeps it from escaping), and children share the lifetime of their parent. Nothing here owns or destroys
//! engine memory, except the values, types and names the getters return, which are owned copies.
//!
//! Walking a predicate looks like
//!
//! ```ignore
//! fn column_of(input: &FilterPushdownInput, expression: &Expression) -> Result<Option<usize>> {
//!     if expression.expression_type()? == ExpressionType::BoundColumnRef {
//!         return Ok(Some(input.column_index(expression.column_index()?)?));
//!     }
//!     for child in expression.children()? {
//!         if let Some(column) = column_of(input, &child)? {
//!             return Ok(Some(column));
//!         }
//!     }
//!     Ok(None)
//! }
//! ```
use std::marker::PhantomData;
use std::ptr;

use crate::context::Context;
use crate::error::{Error, Result};
use crate::logical_type::LogicalType;
use crate::replacement_scan::QualifiedName;
use crate::stats::Stats;
use crate::sys;
use crate::table_function::{out, out_string};
use crate::value::Value;

/// The type of an expression node: it decides what the children mean and which accessors apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExpressionType {
    /// A node type this API does not model. Its children can still be walked.
    Invalid,
    /// A cast. One child; [`Expression::cast_mode`] tells a `TRY_CAST` apart.
    OperatorCast,
    /// Logical `NOT`. One child.
    OperatorNot,
    /// `IS NULL`. One child.
    OperatorIsNull,
    /// `IS NOT NULL`. One child.
    OperatorIsNotNull,
    /// `=`. Two children.
    CompareEqual,
    /// `<>`. Two children.
    CompareNotEqual,
    /// `<`. Two children.
    CompareLessThan,
    /// `>`. Two children.
    CompareGreaterThan,
    /// `<=`. Two children.
    CompareLessThanOrEqualTo,
    /// `>=`. Two children.
    CompareGreaterThanOrEqualTo,
    /// `IN`. The first child is the value tested, the remaining children are the candidates.
    CompareIn,
    /// `NOT IN`. The first child is the value tested, the remaining children are the candidates.
    CompareNotIn,
    /// `IS DISTINCT FROM`. Two children.
    CompareDistinctFrom,
    /// `BETWEEN`. Three children: the value tested, the lower bound and the upper bound.
    CompareBetween,
    /// `IS NOT DISTINCT FROM`. Two children.
    CompareNotDistinctFrom,
    /// Logical `AND`. Two or more children.
    ConjunctionAnd,
    /// Logical `OR`. Two or more children.
    ConjunctionOr,
    /// A constant. No children; read it with [`Expression::constant_value`].
    ValueConstant,
    /// A prepared statement parameter whose value is not known yet. No children.
    ValueParameter,
    /// A call to a scalar function other than the ones above. The children are its arguments; read the name with
    /// [`Expression::function_name`].
    BoundFunction,
    /// A `CASE` expression: each `WHEN` condition followed by its `THEN` result, then the `ELSE` result.
    CaseExpr,
    /// `COALESCE`. One or more children.
    OperatorCoalesce,
    /// A reference to a column. No children; read it with [`Expression::column_index`].
    BoundColumnRef,
}

impl ExpressionType {
    /// Maps the raw value of the C API; a value this crate does not know is [`ExpressionType::Invalid`].
    pub fn from_raw(raw: sys::DUCKDB_V2_EXPRESSION_TYPE) -> Self {
        use ExpressionType::*;
        match raw {
            sys::DUCKDB_V2_EXPRESSION_TYPE_OPERATOR_CAST => OperatorCast,
            sys::DUCKDB_V2_EXPRESSION_TYPE_OPERATOR_NOT => OperatorNot,
            sys::DUCKDB_V2_EXPRESSION_TYPE_OPERATOR_IS_NULL => OperatorIsNull,
            sys::DUCKDB_V2_EXPRESSION_TYPE_OPERATOR_IS_NOT_NULL => OperatorIsNotNull,
            sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_EQUAL => CompareEqual,
            sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_NOTEQUAL => CompareNotEqual,
            sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_LESSTHAN => CompareLessThan,
            sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_GREATERTHAN => CompareGreaterThan,
            sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_LESSTHANOREQUALTO => CompareLessThanOrEqualTo,
            sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_GREATERTHANOREQUALTO => CompareGreaterThanOrEqualTo,
            sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_IN => CompareIn,
            sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_NOT_IN => CompareNotIn,
            sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_DISTINCT_FROM => CompareDistinctFrom,
            sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_BETWEEN => CompareBetween,
            sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_NOT_DISTINCT_FROM => CompareNotDistinctFrom,
            sys::DUCKDB_V2_EXPRESSION_TYPE_CONJUNCTION_AND => ConjunctionAnd,
            sys::DUCKDB_V2_EXPRESSION_TYPE_CONJUNCTION_OR => ConjunctionOr,
            sys::DUCKDB_V2_EXPRESSION_TYPE_VALUE_CONSTANT => ValueConstant,
            sys::DUCKDB_V2_EXPRESSION_TYPE_VALUE_PARAMETER => ValueParameter,
            sys::DUCKDB_V2_EXPRESSION_TYPE_BOUND_FUNCTION => BoundFunction,
            sys::DUCKDB_V2_EXPRESSION_TYPE_CASE_EXPR => CaseExpr,
            sys::DUCKDB_V2_EXPRESSION_TYPE_OPERATOR_COALESCE => OperatorCoalesce,
            sys::DUCKDB_V2_EXPRESSION_TYPE_BOUND_COLUMN_REF => BoundColumnRef,
            _ => Invalid,
        }
    }

    /// Whether this is one of the two-child comparisons `=`, `<>`, `<`, `>`, `<=`, `>=`.
    pub fn is_comparison(self) -> bool {
        use ExpressionType::*;
        matches!(
            self,
            CompareEqual
                | CompareNotEqual
                | CompareLessThan
                | CompareGreaterThan
                | CompareLessThanOrEqualTo
                | CompareGreaterThanOrEqualTo
        )
    }

    /// The comparison with its operands swapped (`a < b` is `b > a`), or `None` for a type without one.
    pub fn flipped(self) -> Option<Self> {
        use ExpressionType::*;
        match self {
            CompareEqual | CompareNotEqual => Some(self),
            CompareLessThan => Some(CompareGreaterThan),
            CompareGreaterThan => Some(CompareLessThan),
            CompareLessThanOrEqualTo => Some(CompareGreaterThanOrEqualTo),
            CompareGreaterThanOrEqualTo => Some(CompareLessThanOrEqualTo),
            _ => None,
        }
    }
}

/// Whether a cast is a regular `CAST` or a `TRY_CAST`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastMode {
    /// A failing conversion fails the query.
    Normal,
    /// A failing conversion yields NULL.
    Try,
}

/// What the statistics of a column decide about a predicate, see [`Expression::check_statistics`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterPropagateResult {
    /// Nothing can be told: some rows may pass.
    NoPruningPossible,
    /// Every row passes the predicate.
    AlwaysTrue,
    /// No row passes the predicate.
    AlwaysFalse,
    /// Every row passes the predicate or evaluates it to NULL.
    TrueOrNull,
    /// No row passes the predicate: each evaluates it to false or to NULL.
    FalseOrNull,
}

impl FilterPropagateResult {
    fn from_raw(raw: sys::DUCKDB_V2_FILTER_PROPAGATE_RESULT) -> Result<Self> {
        Ok(match raw {
            sys::DUCKDB_V2_FILTER_PROPAGATE_RESULT_NO_PRUNING_POSSIBLE => Self::NoPruningPossible,
            sys::DUCKDB_V2_FILTER_PROPAGATE_RESULT_ALWAYS_TRUE => Self::AlwaysTrue,
            sys::DUCKDB_V2_FILTER_PROPAGATE_RESULT_ALWAYS_FALSE => Self::AlwaysFalse,
            sys::DUCKDB_V2_FILTER_PROPAGATE_RESULT_TRUE_OR_NULL => Self::TrueOrNull,
            sys::DUCKDB_V2_FILTER_PROPAGATE_RESULT_FALSE_OR_NULL => Self::FalseOrNull,
            other => return Err(Error::internal(format!("unknown filter propagation result {other}"))),
        })
    }

    /// Whether no row can pass the predicate, so what the statistics describe can be skipped.
    pub fn excludes_all_rows(self) -> bool {
        matches!(self, Self::AlwaysFalse | Self::FalseOrNull)
    }
}

/// A borrowed node of a bound expression tree. See the [module documentation](self).
#[derive(Clone, Copy)]
pub struct Expression<'a> {
    raw: sys::duckdb_v2_expression_handle,
    _borrow: PhantomData<&'a ()>,
}

impl<'a> Expression<'a> {
    /// Wraps a borrowed handle.
    ///
    /// # Safety
    /// `raw` must be a valid expression handle that stays valid for `'a` (the duration of the callback that handed it
    /// out). The expression is never destroyed by this wrapper.
    pub unsafe fn from_raw(raw: sys::duckdb_v2_expression_handle) -> Self {
        Self { raw, _borrow: PhantomData }
    }

    /// The raw handle.
    pub fn raw(&self) -> sys::duckdb_v2_expression_handle {
        self.raw
    }

    /// The type of the node, which decides what its children mean and which of the accessors apply.
    pub fn expression_type(&self) -> Result<ExpressionType> {
        out!(0, sys::duckdb_v2_expression_get_type, self.raw).map(ExpressionType::from_raw)
    }

    /// The logical type the node evaluates to; for a cast, the target type. An owned copy.
    pub fn return_type(&self) -> Result<LogicalType> {
        let handle = out!(ptr::null_mut(), sys::duckdb_v2_expression_get_return_type, self.raw)?;
        // SAFETY: the returned type is owned by the caller
        Ok(unsafe { LogicalType::from_raw(handle) })
    }

    /// How many children the node has. Works for every type, including [`ExpressionType::Invalid`].
    pub fn child_count(&self) -> Result<usize> {
        out!(0, sys::duckdb_v2_expression_get_child_count, self.raw).map(|count| count as usize)
    }

    /// A child, ordered as [`ExpressionType`] describes. Fails when the index is out of bounds. The child is
    /// borrowed from the same tree.
    pub fn child(&self, index: usize) -> Result<Expression<'a>> {
        let handle = out!(ptr::null_mut(), sys::duckdb_v2_expression_get_child, self.raw, index as sys::idx_t)?;
        // SAFETY: a child shares the lifetime of its parent
        Ok(unsafe { Expression::from_raw(handle) })
    }

    /// All children, in order.
    pub fn children(&self) -> Result<Vec<Expression<'a>>> {
        (0..self.child_count()?).map(|index| self.child(index)).collect()
    }

    /// The value of a [`ExpressionType::ValueConstant`] node. An owned value.
    pub fn constant_value(&self) -> Result<Value> {
        let handle = out!(ptr::null_mut(), sys::duckdb_v2_expression_constant_get_value, self.raw)?;
        // SAFETY: the returned value is owned by the caller
        Ok(unsafe { Value::from_raw(handle) })
    }

    /// The column a [`ExpressionType::BoundColumnRef`] node points at. The index counts the columns of the operator
    /// the predicate is evaluated against; resolve it through whatever handed out the expression, e.g.
    /// `FilterPushdownInput::column_index`.
    pub fn column_index(&self) -> Result<usize> {
        out!(0, sys::duckdb_v2_expression_column_ref_get_index, self.raw).map(|index| index as usize)
    }

    /// The name of the scalar function a function node calls: [`ExpressionType::BoundFunction`], the comparisons,
    /// `BETWEEN` and casts. A comparison's name is its operator (e.g. `<`); `BETWEEN` and casts carry internal names,
    /// so dispatch on the type for those.
    pub fn function_name(&self) -> Result<String> {
        out_string!(sys::duckdb_v2_expression_function_get_name, self.raw)
    }

    /// The name of [`Self::function_name`], qualified with the catalog and schema the function was resolved in where
    /// known.
    pub fn function_qualified_name(&self) -> Result<QualifiedName> {
        let handle = out!(ptr::null_mut(), sys::duckdb_v2_expression_function_get_qname, self.raw)?;
        // SAFETY: the returned name is owned by the caller
        Ok(unsafe { QualifiedName::from_raw(handle) })
    }

    /// Whether an [`ExpressionType::OperatorCast`] node is a regular `CAST` or a `TRY_CAST`.
    pub fn cast_mode(&self) -> Result<CastMode> {
        match out!(0, sys::duckdb_v2_expression_cast_get_mode, self.raw)? {
            sys::DUCKDB_V2_CAST_MODE_NORMAL => Ok(CastMode::Normal),
            sys::DUCKDB_V2_CAST_MODE_TRY => Ok(CastMode::Try),
            other => Err(Error::internal(format!("unknown cast mode {other}"))),
        }
    }

    /// Checks this predicate, written over a single column, against the statistics of that column (the expression's
    /// column references all stand for the column `stats` describes): the statistics are propagated through the
    /// expression to find out whether every row they describe passes, none does, or nothing can be told. Use it to
    /// skip a row group or a file whose statistics rule a pushed-down filter out. `context` is the context of the
    /// query; it derives the statistics of the function calls in the predicate.
    pub fn check_statistics(&self, context: Context, stats: &Stats<'_>) -> Result<FilterPropagateResult> {
        let raw = out!(0, sys::duckdb_v2_expression_check_statistics, context.raw(), self.raw, stats.raw())?;
        FilterPropagateResult::from_raw(raw)
    }
}

impl std::fmt::Debug for Expression<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Expression").field("type", &self.expression_type()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expression_types_map_from_the_c_values() {
        assert_eq!(
            ExpressionType::from_raw(sys::DUCKDB_V2_EXPRESSION_TYPE_COMPARE_EQUAL),
            ExpressionType::CompareEqual
        );
        assert_eq!(
            ExpressionType::from_raw(sys::DUCKDB_V2_EXPRESSION_TYPE_BOUND_COLUMN_REF),
            ExpressionType::BoundColumnRef
        );
        assert_eq!(ExpressionType::from_raw(sys::DUCKDB_V2_EXPRESSION_TYPE_INVALID), ExpressionType::Invalid);
        assert_eq!(ExpressionType::from_raw(9999), ExpressionType::Invalid);
    }

    #[test]
    fn flipping_comparisons() {
        use ExpressionType::*;
        assert_eq!(CompareLessThan.flipped(), Some(CompareGreaterThan));
        assert_eq!(CompareGreaterThanOrEqualTo.flipped(), Some(CompareLessThanOrEqualTo));
        assert_eq!(CompareEqual.flipped(), Some(CompareEqual));
        assert_eq!(CompareIn.flipped(), None);
        assert!(CompareNotEqual.is_comparison());
        assert!(!CompareBetween.is_comparison());
    }

    #[test]
    fn propagation_results() {
        assert!(FilterPropagateResult::AlwaysFalse.excludes_all_rows());
        assert!(FilterPropagateResult::FalseOrNull.excludes_all_rows());
        assert!(!FilterPropagateResult::NoPruningPossible.excludes_all_rows());
        assert!(FilterPropagateResult::from_raw(77).is_err());
    }
}
