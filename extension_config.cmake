# This file is included by DuckDB's build system. It specifies which extension to load

# Extension from this repo
duckdb_extension_load(xml
    SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}
    LOAD_TESTS
)

# The JSON extension is used by tests that compare against JSON conversions, and
# Parquet by the round-trip tests
duckdb_extension_load(json)
duckdb_extension_load(parquet)
