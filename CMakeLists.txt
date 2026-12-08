cmake_minimum_required(VERSION 3.5...3.29)

# Set extension name here
set(TARGET_NAME xml)

project(${TARGET_NAME})

# The extension is a Rust crate (crates/xml) written against DuckDB's unstable C extension API (v2). Cargo builds the
# shared library; it is then turned into a loadable extension by appending DuckDB's metadata footer, which is what
# build_loadable_extension_capi_unstable does for the C++ extensions.
find_program(CARGO_EXECUTABLE cargo HINTS $ENV{HOME}/.cargo/bin $ENV{CARGO_HOME}/bin REQUIRED)

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(XML_CARGO_PROFILE debug)
  set(XML_CARGO_PROFILE_ARGS "")
else()
  set(XML_CARGO_PROFILE release)
  set(XML_CARGO_PROFILE_ARGS --release)
endif()

if(WIN32)
  set(XML_CARGO_LIBRARY xml.dll)
elseif(APPLE)
  set(XML_CARGO_LIBRARY libxml.dylib)
else()
  set(XML_CARGO_LIBRARY libxml.so)
endif()

set(XML_CARGO_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/cargo)
set(XML_EXTENSION_DIR ${CMAKE_BINARY_DIR}/extension/${TARGET_NAME})
set(XML_EXTENSION_FILE ${XML_EXTENSION_DIR}/${TARGET_NAME}.duckdb_extension)
string(TOUPPER ${TARGET_NAME} XML_NAME_UPPERCASE)

add_custom_target(
  ${TARGET_NAME}_loadable_extension ALL
  COMMAND
    ${CMAKE_COMMAND} -E env
    DUCKDB_V2_INCLUDE_DIR=${DUCKDB_MODULE_BASE_DIR}/src/include
    ${CARGO_EXECUTABLE} build ${XML_CARGO_PROFILE_ARGS} --locked -p xml
    --manifest-path ${CMAKE_CURRENT_LIST_DIR}/Cargo.toml
    --target-dir ${XML_CARGO_TARGET_DIR}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${XML_EXTENSION_DIR}
  COMMAND
    ${CMAKE_COMMAND} -E copy
    ${XML_CARGO_TARGET_DIR}/${XML_CARGO_PROFILE}/${XML_CARGO_LIBRARY}
    ${XML_EXTENSION_FILE}
  COMMAND
    ${CMAKE_COMMAND} -DABI_TYPE=C_STRUCT_UNSTABLE
    -DEXTENSION=${XML_EXTENSION_FILE}
    -DPLATFORM_FILE=${DuckDB_BINARY_DIR}/duckdb_platform_out
    -DVERSION_FIELD="${DUCKDB_NORMALIZED_VERSION}"
    -DEXTENSION_VERSION="${DUCKDB_EXTENSION_${XML_NAME_UPPERCASE}_EXT_VERSION}"
    -DNULL_FILE=${DUCKDB_MODULE_BASE_DIR}/scripts/null.txt -P
    ${DUCKDB_MODULE_BASE_DIR}/scripts/append_metadata.cmake
  BYPRODUCTS ${XML_EXTENSION_FILE}
  WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
  USES_TERMINAL)
add_dependencies(${TARGET_NAME}_loadable_extension duckdb_platform)

if(LOCAL_EXTENSION_REPO)
  add_dependencies(duckdb_local_extension_repo ${TARGET_NAME}_loadable_extension)
endif()
