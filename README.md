# DuckDB XML extension

Reads and writes XML from DuckDB, written in Rust against DuckDB's C extension API. Records are mapped to rows the way
Spark's XML data source maps them, schemas are inferred, and large files are split and parsed by all threads.

```sql
LOAD xml;

-- every child of the document element is a row; its attributes and children are columns
FROM 'books.xml';
FROM read_xml('feeds/*.xml.gz', row_tag = 'entry', union_by_name = true, filename = true);

-- the XPath functions of Spark and Hive
SELECT xpath_string(doc, '/order/customer/name'), xpath_int(doc, 'sum(//item/@qty)') FROM orders;

COPY (FROM books) TO 'books.xml' (FORMAT xml, root_tag 'catalog', row_tag 'book');
```

## Reading

`read_xml(files, ...)` reads one row per record, `read_xml_objects(files, ...)` the text of each record. Both take
a file, a list of files or a glob, and the options of DuckDB's multi-file readers (`filename`, `union_by_name`,
`hive_partitioning`, the `file_row_number` virtual column, ...). Files ending in `.xml`, `.xml.gz`, `.xml.zst` and
`.xml.bz2` can be queried by name. Without `union_by_name` the columns are those of the first file, and a later file
that lacks one (an optional element no record of it has) is an error; `union_by_name` or `columns` read such files.
With `union_by_name`, each file's columns are inferred on their own and DuckDB
casts them to the combined types, which fails where an element repeats (a LIST) in one file but not in another, or has
children in one and only text in another: declare such columns with `columns`.

How a record maps onto a row:

| XML                                            | Column                                         |
|------------------------------------------------|------------------------------------------------|
| `<price>5.95</price>`                          | `price DOUBLE`                                 |
| `<book id="bk101">`                            | `_id VARCHAR` (attributes get `attribute_prefix`) |
| `<title lang="en">Rain</title>`                | `title STRUCT(_lang VARCHAR, _VALUE VARCHAR)`  |
| `<tag>a</tag><tag>b</tag>`                     | `tag VARCHAR[]` (repeated elements are lists)  |
| `<a>1</a><A>2</A>`, `<r a="1" A="2">`          | `a BIGINT[]`, `_a BIGINT[]` (column names ignore case, so these repeat) |
| `<address><city>Paris</city></address>`        | `address STRUCT(city VARCHAR)`                 |
| `<note/>`, `<note></note>`                     | NULL                                           |
| `<![CDATA[...]]>`, `&amp;`, `&#65;`, DTD entities | text                                        |

Types are inferred from a sample of records: BIGINT, HUGEINT, DOUBLE, BOOLEAN, DATE, TIME, TIMESTAMP and TIMESTAMPTZ,
else VARCHAR. Numbers with leading zeros (`00100`) stay VARCHAR. Declared types can be any DuckDB type, including DECIMAL,
UUID, the TIME types, BLOB, nested STRUCTs and LISTs, and MAPs, which read the attributes and child elements of an
element by name (for elements whose children vary; a name that repeats keeps its first value, or for a LIST value collects them all); a VARCHAR (or BLOB) column for an element with children holds its inner XML, which other primitive types do not convert:
such a record is a bad record, not the text of the children run together.

With `xsd`, the columns come from an XML Schema rather than a sample: the declaration of the row tag's elements
(or, without a row tag, of the only child element of the document element) gives its attributes and child elements
with their types, from the built-in ones (`xs:int` is INTEGER, `xs:decimal` with `totalDigits` and `fractionDigits`
a DECIMAL of that precision, `xs:dateTime` TIMESTAMP, ...), named and inline types, `ref`s, groups and extensions.
Repeated elements are LISTs, types defined in terms of themselves VARCHAR, and the text of mixed content the
value tag column. Included, imported and redefined schemas are read from their `schemaLocation`, relative to the
schema (but not by the functions, which take a schema's text). `column_types` can still change the type of some columns.

```sql
FROM read_xml('books.xml', xsd = 'books.xsd');
```

With `row_validation_xsd` (Spark's `rowValidationXSDPath`), every record is validated against an XML Schema, and one
that is not valid is a bad record: an error, skipped with `ignore_errors`, or kept as text in the
`corrupt_record_column`. The record is checked against the declaration of the row tag (or of its own name): its
attributes (declared, `required`, `fixed`, of their type), its content model (`sequence`, `choice`, `all`, `group`,
`any`, `minOccurs`/`maxOccurs`, substitution groups, mixed, empty and simple content, `nillable`, `xsi:type`,
extensions and restrictions), and its
values (the built-in types, lists, unions, and the facets `enumeration`, `length`, `minLength`, `maxLength`, the
inclusive and exclusive bounds, `totalDigits`, `fractionDigits` and `pattern`, whose regular expressions are matched
in linear time, with Unicode properties approximated; a pattern that is not a regular expression is an error, one
using a block this engine does not know is not checked). Names are matched by their local part, and a wildcard's `namespace` by namespace URI (a record does not have the
namespace declarations of its ancestors: an element whose prefix the record does not declare matches any wildcard);
identity constraints and the content of wildcards are not checked. `xml_validate(xml, xsd)` says why a
document is not valid.

```sql
SELECT * FROM read_xml('books.xml', row_validation_xsd = 'books.xsd', mode = 'PERMISSIVE');
SELECT xml_validate(xml, (SELECT content FROM read_text('books.xsd'))) FROM read_xml_objects('books.xml');
```

For data without a fixed shape, a VARIANT column (or STRUCT field, or list item) holds an element as a whole, and
`single_variant_column` reads every record as one VARIANT, as Spark's `singleVariantColumn` does. Attributes and child
elements become the fields of an object, repeated elements an array, the text of an element with either the
`value_tag` field, and a text-only element a scalar, typed like the inference types text (dates stay VARCHAR). A JSON
column holds the same as JSON text, and both are written back as such elements. This needs the json extension, which
DuckDB autoloads.

```sql
SELECT book.title, book.price::DOUBLE, variant_typeof(book.tags.tag)
FROM read_xml('books.xml', single_variant_column = 'book');
```

| Option | Default | |
|---|---|---|
| `row_tag` | children of the root | The records: a tag name (`'book'`), or a path (`'/catalog/book'`, `'//book'`) |
| `columns` | | `{'name': 'TYPE', ...}`: the columns to read, instead of inferring them |
| `column_types` | | `{'name': 'TYPE', ...}`: types for some of the inferred columns |
| `auto_detect` | true | Infer the schema; without it, `columns` is required |
| `sample_size` | 20480 | Records inference reads, -1 for all (samples of 100000 records and more are inferred by all threads) |
| `all_varchar` | false | Infer every value as VARCHAR |
| `prefer_decimal` | false | Infer numbers with a fractional part as DECIMAL (of their scale, at least 18 digits wide) rather than DOUBLE |
| `attribute_prefix` | `_` | Prefix of attribute columns |
| `value_tag` | `_VALUE` | Column for the text of an element that also has attributes or children |
| `exclude_attributes` | false | Leave attributes out |
| `ignore_namespaces` | false | Match and name elements by their local names |
| `trim_whitespace` | true | Trim the text of elements |
| `null_value` | | A string (or list of strings) read as NULL |
| `date_format`, `timestamp_format` | ISO 8601 | strptime formats for dates and timestamps (which replace ISO 8601; empty is ISO 8601) |
| `ignore_errors` | false | Skip records that are malformed or do not convert |
| `corrupt_record_column` | | Keep such records instead, as text in a VARCHAR column of this name, with the other columns NULL (Spark's PERMISSIVE mode); must not be the name of a field the records have, unless `columns` declares it |
| `mode` | `FAILFAST` | Spark's: `PERMISSIVE` is `corrupt_record_column = '_corrupt_record'`, `DROPMALFORMED` is `ignore_errors` |
| `wildcard_column` | | A VARCHAR (or VARCHAR[]) column, or STRUCT field, of this name collects the child elements no other column reads, as XML (Spark's `wildcardColName`); added as VARCHAR when not declared, which a field the records have must not be |
| `xsd` | | An XML Schema file to take the columns from, as Spark's `XSDToSchema` derives them (see below) |
| `row_validation_xsd` | | An XML Schema file to validate the records against; invalid ones are bad records (see below) |
| `single_variant_column` | | Read each record as one VARIANT column of this name, instead of inferring columns |
| `encoding` | detected | The encoding of the file (UTF-8, UTF-16, Latin-1, Shift_JIS, ...); detected from the byte order mark and the XML declaration otherwise; UTF-32 is not supported |
| `compression` | `auto` | `none`, `gzip`, `zstd`, `bzip2`; detected from the file name and its first bytes otherwise |
| `maximum_record_size` | 256 MiB | Bound of a record, at least 1024 bytes |
| `buffer_size` | 4 MiB | Size of the reads, and of the pieces of a file the threads take |
| `parallel` | true | Let threads split a file themselves (see below) |

Errors name the file, the record and the byte offset. The elements of a record that no column reads are skipped
by counting their tags, so a mistake inside them (an end tag that does not match, a malformed attribute) is only
found with `ignore_errors` or a `corrupt_record_column`, which check every record in full:

```
Conversion Error: XML: record 2 of "rows.xml" (at byte 39): could not convert "oops" in field "a" to INTEGER.
```

### Parallel reading

A file is cut into `buffer_size` pieces, and each thread finds the records of its piece itself, starting at the first
`<row_tag` in it, like Spark's and Hadoop's XML input formats do. Compressed files and other encodings are split the
same way, by the offsets of the decoded document, which one thread decodes ahead of the others. bzip2 files of many
streams, as pbzip2 and lbzip2 write them (and the writer below), are also decoded in parallel. Unlike those formats,
every piece is checked against the one before it: when a piece started at a `<row_tag` that is inside a comment, a
CDATA section or another record, the records it missed are read again, and when it produced records it should not
have, the query fails rather than return them. That only happens when the row tag is nested in itself, where
`parallel = false` reads the file sequentially. Scans of `file_row_number` are split in parallel too, and each piece is
numbered once the pieces before it are, from where their records end, so the numbers are exact (and such scans also
handle nested row tags).

## Functions

| Function | |
|---|---|
| `xpath(xml, path)` | The string values of the nodes an XPath 1.0 expression selects, `VARCHAR[]` |
| `xpath_string`, `xpath_boolean`, `xpath_double`/`xpath_number`, `xpath_float`, `xpath_long`/`xpath_bigint`, `xpath_int`, `xpath_short` | The value of an expression, as in Spark and Hive (as there, no match is 0, and a match that is not a number NaN, or 0 for the integer ones; a number out of range of an integer result is NULL) |
| `xpath_exists(xml, path)`, `xpath_count(xml, path)` | Whether an expression selects anything, and how many nodes |
| `xml_extract(xml, path)` | The selected nodes as XML, `VARCHAR[]` |
| `xml_valid(xml)`, `xml_well_formed(xml)` | Whether text is a well-formed XML 1.0 document (namespaces and the DTD are not checked). Reading is more lenient: it does not check the characters of names and text, `<` in attribute values, `--` in comments, `]]>` in text or the XML declaration's pseudo-attributes |
| `from_xml(xml, schema)` | A document as a STRUCT of the given type, `'a INT, b VARCHAR[]'`, or as a VARIANT or JSON with `'VARIANT'` or `'JSON'`; NULL if it does not fit |
| `xml_table(xml, row_path, columns)` | SQL/XML's `XMLTABLE`: a `LIST` of `STRUCT`s, one per node `row_path` selects, for `unnest` (see below) |
| `schema_of_xml(xml)` | The type `read_xml` would infer for a document |
| `xml_valid(xml, xsd)`, `xml_validate(xml, xsd)` | Whether a document is valid against an XML Schema (the XSD's text), and why not (NULL when it is) |
| `schema_of_xsd(xsd [, row_tag])` | The STRUCT type an XML Schema declares for the `row_tag` elements, for `from_xml` |
| `to_xml(value [, row_tag])` | A value as XML, the inverse of `from_xml` |
| `xml_to_json(xml)` | A document as JSON (`@` attributes, `#text`) |
| `xml_escape(text)`, `xml_unescape(text)` | Escape text for an element or attribute (a character XML 1.0 cannot represent is an error), and undo it |

Documents stored in a column become rows with `from_xml` and `unnest`:

```sql
SELECT order_id, unnest(from_xml(doc, 'item STRUCT(_sku VARCHAR, qty INT)[]').item, recursive := true)
FROM orders;
```

XPath supports all axes but `namespace` (always empty), predicates, the operators and the XPath 1.0 function library
except `id()`. Name tests compare names as written: `p:a` matches elements written `p:a` whatever namespace `p` is
bound to, as prefixes cannot be bound; use `*[local-name()='a' and namespace-uri()='urn:x']` to match by namespace.

### xml_table

`xml_table` is `XMLTABLE` as PostgreSQL, Oracle and DB2 have it. The columns are written as in PostgreSQL:
`name type [PATH 'xpath'] [DEFAULT 'value'] [NOT NULL | NULL]`, or `name FOR ORDINALITY`. Each column's XPath is
evaluated with the row node as the context; without a `PATH` a column reads the child element of its name. A NULL in a
`NOT NULL` column is an error.

```sql
SELECT unnest(xml_table(doc, '/catalog/book',
    'n FOR ORDINALITY, id INTEGER PATH ''@id'', title VARCHAR, tags VARCHAR[] PATH ''tag'',
     author STRUCT(first VARCHAR, last VARCHAR), ntags INTEGER PATH ''count(tag)'''), recursive := true)
FROM docs;
```

A path that selects nothing gives the `DEFAULT`, or NULL. A primitive column takes the string value of the one node
selected; selecting more than one is an error, as in PostgreSQL, unless the column is a `LIST`, which takes them all.
`STRUCT`, `MAP` and `VARIANT` columns read the selected element as `from_xml` does. A `VARIANT` column takes an attribute, text or value the expression selects as a scalar. `XMLTABLE` is a keyword in DuckDB's
grammar, so the function is `xml_table` (or `"xmltable"`, quoted).

## Writing

`COPY ... TO 'file.xml' (FORMAT xml)` writes a row per element. Columns and STRUCT fields named with the attribute
prefix are attributes (but for nested types, and a name that is the prefix alone: these are elements),
the value tag column is the text, the others are child elements; STRUCTs are elements, LISTs repeated elements, NULLs
are left out. What `read_xml` reads, it writes back. A value holding a character XML 1.0 cannot represent (a control
character but tab, newline and carriage return, or U+FFFE or U+FFFF) is an error, here, in `to_xml` and in `xml_escape`.

| Option | Default | |
|---|---|---|
| `root_tag` | `ROWS` | The root element; may carry attributes, `'ROWS xmlns="urn:x"'` |
| `row_tag` | `ROW` | |
| `attribute_prefix`, `value_tag` | `_`, `_VALUE` | |
| `array_element_name` | `item` | Element of each inner list of a list of lists |
| `declaration` | true | Write `<?xml version="1.0" encoding="UTF-8"?>` |
| `pretty` | true | One element per line, indented |
| `null_value` | | Write NULLs, in lists and structs too, as elements holding this text (read them back with `null_value`); a NULL list is still omitted |
| `compression` | from the file name | `none`, `gzip`, `zstd`, `bzip2` |
| `batch_size` | 100000 | Rows rendered (and compressed) per thread at a time |

`PARTITION_BY` writes a file per partition, named `.xml` whatever the compression: `FILE_EXTENSION 'xml.gz'` names
(and so compresses) them otherwise. The rows of a file are written in order, so `PER_THREAD_OUTPUT` still
writes one file, and `FILE_SIZE_BYTES` is not supported (the C API's copy functions cannot start a new file).

## Security

External entities are never resolved, and expanding the entities a document declares is bounded in depth and size
(no "billion laughs"). Inference and nested columns follow elements at most 512 levels deep, and a VARIANT 63 levels;
a record nested deeper is an error, which `ignore_errors` skips (NULL in `from_xml`).

## Building

```sh
make release                        # DuckDB and the test runner
cargo build --release -p xml        # the extension
build/release/test/unittest --test-dir . "test/sql/xml/*"
```
