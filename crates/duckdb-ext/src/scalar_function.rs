//! User-defined scalar functions.
//!
//! Implement [`ScalarFunctionCallbacks`] and register it with [`ScalarFunctionBuilder`]. The lifecycle of a call site
//! is
//!
//! 1. **resolve types** ([`ScalarFunctionCallbacks::return_type`]), optional, while the query is planned: decides the
//!    return type from the argument types and constant arguments, for functions whose signature returns `ANY`;
//! 2. **bind** ([`ScalarFunctionCallbacks::bind`]), once per call site: creates the *bind data* from the constant
//!    arguments (a compiled pattern, a parsed schema, ...);
//! 3. **init** ([`ScalarFunctionCallbacks::init`]), once per executing thread: creates the *local state*;
//! 4. **exec** ([`ScalarFunctionCallbacks::exec`]), per batch of rows: reads the argument vectors and fills the
//!    result vector.
use std::any::Any;
use std::marker::PhantomData;
use std::ptr;

use crate::bind_arguments::{BindArgument, BindArguments};
use crate::context::Context;
use crate::error::{self, owned_handle, Result};
use crate::extension::Extension;
use crate::logical_type::LogicalType;
use crate::signature::SignatureBuilder;
use crate::sys;
use crate::table_function::{call, install, out, slot_mut, slot_ref, str_parts};
use crate::vector::Vector;

owned_handle!(
    /// A scalar function handle being configured for registration.
    ScalarFunctionHandle,
    sys::duckdb_v2_scalar_function_handle,
    sys::duckdb_v2_scalar_function_destroy
);

/// Whether a function returns the same result for the same input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stability {
    Consistent,
    Volatile,
    ConsistentWithinQuery,
}

/// How a function treats NULL arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NullHandling {
    /// A NULL argument makes the result NULL without calling the function.
    Default,
    /// The function is called for NULL arguments too.
    Special,
}

/// The input rows of an exec call.
pub struct ScalarInput<'a> {
    handle: sys::duckdb_v2_scalar_function_exec_info_handle,
    _callback: PhantomData<&'a ()>,
}

impl<'a> ScalarInput<'a> {
    /// The number of rows to compute.
    pub fn row_count(&self) -> Result<usize> {
        Ok(out!(0, sys::duckdb_v2_scalar_function_exec_get_row_count, self.handle)? as usize)
    }

    /// The number of argument vectors.
    pub fn arg_count(&self) -> Result<usize> {
        let (mut positional_fixed, mut positional_variadic, mut named_fixed, mut named_variadic) = (0, 0, 0, 0);
        call!(
            sys::duckdb_v2_scalar_function_exec_get_arg_count,
            self.handle,
            &mut positional_fixed,
            &mut positional_variadic,
            &mut named_fixed,
            &mut named_variadic
        )?;
        Ok((positional_fixed + positional_variadic + named_fixed + named_variadic) as usize)
    }

    /// The vector of argument `index`. Borrowed for the duration of the call.
    pub fn arg(&self, index: usize) -> Result<Vector<'a>> {
        let handle =
            out!(ptr::null_mut(), sys::duckdb_v2_scalar_function_exec_get_arg, self.handle, index as sys::idx_t)?;
        Ok(Vector::from_raw(handle))
    }
}

/// The result type being resolved for a call site.
pub struct ReturnTypeInput<'a> {
    handle: sys::duckdb_v2_scalar_function_resolve_types_info_handle,
    _callback: PhantomData<&'a ()>,
}

impl ReturnTypeInput<'_> {
    pub fn set_return_type(&self, ty: &LogicalType) -> Result<()> {
        call!(sys::duckdb_v2_scalar_function_resolve_types_set_return_type, self.handle, ty.raw())
    }
}

/// The implementation of a scalar function. See the [module documentation](self).
pub trait ScalarFunctionCallbacks: Send + Sync + 'static {
    /// Data computed once per call site from its constant arguments.
    type BindData: Any + Send + Sync;
    /// State of one executing thread.
    type LocalState: Any + Send;

    /// **Resolve types:** decides the return type. Only called when registered with
    /// [`ScalarFunctionBuilder::with_return_type`].
    fn return_type(&self, _context: &Context, _arguments: Vec<BindArgument>) -> Result<Option<LogicalType>> {
        Ok(None)
    }

    /// **Bind:** creates the bind data. Constant arguments have a value.
    fn bind(&self, context: &Context, arguments: Vec<BindArgument>) -> Result<Self::BindData>;

    /// **Init:** creates the state of an executing thread.
    fn init(&self, bind_data: &Self::BindData, context: &Context) -> Result<Self::LocalState>;

    /// **Exec:** computes `input.row_count()` rows into `result`.
    fn exec(
        &self,
        bind_data: &Self::BindData,
        local_state: &mut Self::LocalState,
        context: &Context,
        input: ScalarInput<'_>,
        result: Vector<'_>,
    ) -> Result<()>;
}

unsafe extern "C" fn resolve_types_callback<T: ScalarFunctionCallbacks>(
    info: sys::duckdb_v2_function_bind_info_handle,
    result: sys::duckdb_v2_scalar_function_resolve_types_info_handle,
    context: sys::duckdb_v2_context_handle,
    err: *mut sys::duckdb_v2_error_info_handle,
) {
    let _ = error::guard(err, || {
        let ptr = out!(ptr::null_mut(), sys::duckdb_v2_function_bind_get_user_data, info)?;
        // SAFETY: the user data of the function is the implementation installed at registration
        let function: &T = unsafe { slot_ref(ptr, "function")? };
        let context = Context::from_raw(context);
        if let Some(ty) = function.return_type(&context, BindArguments::new(info).collect()?)? {
            ReturnTypeInput { handle: result, _callback: PhantomData }.set_return_type(&ty)?;
        }
        Ok(())
    });
}

unsafe extern "C" fn bind_callback<T: ScalarFunctionCallbacks>(
    info: sys::duckdb_v2_function_bind_info_handle,
    result: sys::duckdb_v2_scalar_function_bind_info_handle,
    context: sys::duckdb_v2_context_handle,
    err: *mut sys::duckdb_v2_error_info_handle,
) {
    let _ = error::guard(err, || {
        let ptr = out!(ptr::null_mut(), sys::duckdb_v2_function_bind_get_user_data, info)?;
        // SAFETY: the user data of the function is the implementation installed at registration
        let function: &T = unsafe { slot_ref(ptr, "function")? };
        let bind_data = function.bind(&Context::from_raw(context), BindArguments::new(info).collect()?)?;
        install(bind_data, |opaque| call!(sys::duckdb_v2_scalar_function_bind_set_bind_data, result, opaque))
    });
}

unsafe extern "C" fn init_callback<T: ScalarFunctionCallbacks>(
    info: sys::duckdb_v2_scalar_function_init_info_handle,
    context: sys::duckdb_v2_context_handle,
    err: *mut sys::duckdb_v2_error_info_handle,
) {
    let _ = error::guard(err, || {
        let ptr = out!(ptr::null_mut(), sys::duckdb_v2_scalar_function_init_get_user_data, info)?;
        // SAFETY: see bind_callback
        let function: &T = unsafe { slot_ref(ptr, "function")? };
        let ptr = out!(ptr::null_mut(), sys::duckdb_v2_scalar_function_init_get_bind_data, info)?;
        // SAFETY: the bind data was installed by bind_callback and outlives execution
        let bind_data: &T::BindData = unsafe { slot_ref(ptr, "bind data")? };
        let state = function.init(bind_data, &Context::from_raw(context))?;
        install(state, |opaque| call!(sys::duckdb_v2_scalar_function_init_set_init_data, info, opaque))
    });
}

unsafe extern "C" fn exec_callback<T: ScalarFunctionCallbacks>(
    info: sys::duckdb_v2_scalar_function_exec_info_handle,
    context: sys::duckdb_v2_context_handle,
    err: *mut sys::duckdb_v2_error_info_handle,
) {
    let _ = error::guard(err, || {
        let ptr = out!(ptr::null_mut(), sys::duckdb_v2_scalar_function_exec_get_user_data, info)?;
        // SAFETY: see bind_callback
        let function: &T = unsafe { slot_ref(ptr, "function")? };
        let ptr = out!(ptr::null_mut(), sys::duckdb_v2_scalar_function_exec_get_bind_data, info)?;
        // SAFETY: see init_callback
        let bind_data: &T::BindData = unsafe { slot_ref(ptr, "bind data")? };
        let ptr = out!(ptr::null_mut(), sys::duckdb_v2_scalar_function_exec_get_init_data, info)?;
        // SAFETY: the init data belongs to the executing thread and outlives the call; nothing else borrows it
        let local_state: &mut T::LocalState = unsafe { slot_mut(ptr, "local state")? };
        let result = out!(ptr::null_mut(), sys::duckdb_v2_scalar_function_exec_get_result, info)?;
        function.exec(
            bind_data,
            local_state,
            &Context::from_raw(context),
            ScalarInput { handle: info, _callback: PhantomData },
            Vector::from_raw(result),
        )
    });
}

/// Registers a [`ScalarFunctionCallbacks`] implementation.
pub struct ScalarFunctionBuilder<T> {
    name: String,
    signature: SignatureBuilder,
    implementation: T,
    resolve_types: bool,
    stability: Option<Stability>,
    null_handling: Option<NullHandling>,
    fallible: Option<bool>,
}

impl<T: ScalarFunctionCallbacks> ScalarFunctionBuilder<T> {
    pub fn new(name: &str, signature: SignatureBuilder, implementation: T) -> Self {
        ScalarFunctionBuilder {
            name: name.to_string(),
            signature,
            implementation,
            resolve_types: false,
            stability: None,
            null_handling: None,
            fallible: None,
        }
    }

    /// Lets [`ScalarFunctionCallbacks::return_type`] decide the return type.
    pub fn with_return_type(mut self) -> Self {
        self.resolve_types = true;
        self
    }

    pub fn with_stability(mut self, stability: Stability) -> Self {
        self.stability = Some(stability);
        self
    }

    pub fn with_null_handling(mut self, null_handling: NullHandling) -> Self {
        self.null_handling = Some(null_handling);
        self
    }

    /// Declares whether the function can raise an error at runtime (the default is fallible).
    pub fn with_fallible(mut self, fallible: bool) -> Self {
        self.fallible = Some(fallible);
        self
    }

    /// Registers on the database of an extension.
    pub fn register(self, extension: &Extension) -> Result<()> {
        let factory = extension.factory()?.raw();
        let created = out!(ptr::null_mut(), sys::duckdb_v2_scalar_function_create, factory)?;
        // SAFETY: the function was just created and is owned by the guard
        let handle = unsafe { ScalarFunctionHandle::from_raw(created) };
        let function = handle.raw();
        let (name, name_length) = str_parts(&self.name);
        call!(sys::duckdb_v2_scalar_function_set_name, function, name, name_length)?;
        let signature = out!(ptr::null_mut(), sys::duckdb_v2_scalar_function_get_signature, function)?;
        let docs = out!(ptr::null_mut(), sys::duckdb_v2_scalar_function_get_docs, function)?;
        self.signature.build(signature, docs)?;
        if self.resolve_types {
            call!(
                sys::duckdb_v2_scalar_function_set_resolve_types_callback,
                function,
                Some(resolve_types_callback::<T>)
            )?;
        }
        call!(sys::duckdb_v2_scalar_function_set_bind_callback, function, Some(bind_callback::<T>))?;
        call!(sys::duckdb_v2_scalar_function_set_init_callback, function, Some(init_callback::<T>))?;
        call!(sys::duckdb_v2_scalar_function_set_exec_callback, function, Some(exec_callback::<T>))?;
        if let Some(stability) = self.stability {
            let value = match stability {
                Stability::Consistent => sys::DUCKDB_V2_FUNCTION_PROPERTY_STABILITY_CONSISTENT,
                Stability::Volatile => sys::DUCKDB_V2_FUNCTION_PROPERTY_STABILITY_VOLATILE,
                Stability::ConsistentWithinQuery => sys::DUCKDB_V2_FUNCTION_PROPERTY_STABILITY_CONSISTENT_WITHIN_QUERY,
            };
            call!(
                sys::duckdb_v2_scalar_function_set_property,
                function,
                sys::DUCKDB_V2_FUNCTION_PROPERTY_STABILITY,
                value
            )?;
        }
        if let Some(null_handling) = self.null_handling {
            let value = match null_handling {
                NullHandling::Default => sys::DUCKDB_V2_FUNCTION_PROPERTY_NULL_HANDLING_DEFAULT,
                NullHandling::Special => sys::DUCKDB_V2_FUNCTION_PROPERTY_NULL_HANDLING_SPECIAL,
            };
            call!(
                sys::duckdb_v2_scalar_function_set_property,
                function,
                sys::DUCKDB_V2_FUNCTION_PROPERTY_NULL_HANDLING,
                value
            )?;
        }
        if let Some(fallible) = self.fallible {
            let value = if fallible {
                sys::DUCKDB_V2_FUNCTION_PROPERTY_FALLIBILITY_FALLIBLE
            } else {
                sys::DUCKDB_V2_FUNCTION_PROPERTY_FALLIBILITY_INFALLIBLE
            };
            call!(
                sys::duckdb_v2_scalar_function_set_property,
                function,
                sys::DUCKDB_V2_FUNCTION_PROPERTY_FALLIBILITY,
                value
            )?;
        }
        install(self.implementation, |opaque| call!(sys::duckdb_v2_scalar_function_set_user_data, function, opaque))?;
        call!(sys::duckdb_v2_extension_register_scalar_function, extension.raw(), function)
    }
}
