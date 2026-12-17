#
# Copyright (c) 2012-2025 Snowflake Computing Inc. All rights reserved.
#

"""Reads and writes XML with Spark's XML data source (spark-xml), run by Snowflake.

A read is two table functions: ``INFER_STAGE_FILE_SCHEMA`` infers the Spark schema of
the staged files (skipped when the user gives a schema), and ``STAGE_FILE_READER``
parses the files into typed columns. A write is a ``COPY INTO <location>`` whose
``SPARK_WRITE_OPTIONS`` carries the schema, options and save mode for the Spark writer.

Both describe a column by its Spark type in ``DataType.json()`` form, so this module
maps Snowpark types to Spark types and back, without pyspark.
"""

import base64
import json
import logging
import re
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import snowflake.snowpark
from snowflake.snowpark._internal.analyzer.analyzer_utils import (
    create_file_format_statement,
    quote_name_without_upper_casing,
    unquote_if_quoted,
)
from snowflake.snowpark._internal.analyzer.snowflake_plan_node import SaveMode
from snowflake.snowpark._internal.type_utils import convert_sp_to_sf_type
from snowflake.snowpark._internal.utils import (
    TempObjectType,
    random_name_for_temp_object,
)
from snowflake.snowpark.types import (
    ArrayType,
    BinaryType,
    BooleanType,
    ByteType,
    DataType,
    DateType,
    DecimalType,
    DoubleType,
    FloatType,
    IntegerType,
    LongType,
    MapType,
    ShortType,
    StringType,
    StructField,
    StructType,
    TimestampTimeZone,
    TimestampType,
)

_logger = logging.getLogger(__name__)

ENGINE_OPTION = "ENGINE"
SPARK_ENGINE = "spark"

# A parsed Spark ``DataType.json()``: a name such as "long" for an atomic type, an
# object for an array, map or struct.
SparkType = Union[str, Dict[str, Any]]

# spark-xml looks its options up in a case-sensitive map, so they are sent with these
# spellings. The keys are lower-cased option names, including the spellings of
# Snowpark's own XML reader where they differ from spark-xml's.
_READER_OPTIONS = {
    "rowtag": "rowTag",
    "samplingratio": "samplingRatio",
    "sampling_ratio": "samplingRatio",
    "inferschema": "inferSchema",
    "infer_schema": "inferSchema",
    "excludeattribute": "excludeAttribute",
    "excludeattributes": "excludeAttribute",
    "mode": "mode",
    "columnnameofcorruptrecord": "columnNameOfCorruptRecord",
    "attributeprefix": "attributePrefix",
    "valuetag": "valueTag",
    "ignoresurroundingspaces": "ignoreSurroundingSpaces",
    "ignoresurroundingwhitespace": "ignoreSurroundingSpaces",
    "rowvalidationxsdpath": "rowValidationXSDPath",
    "ignorenamespace": "ignoreNamespace",
    "nullvalue": "nullValue",
    "charset": "charset",
    "encoding": "charset",
    "dateformat": "dateFormat",
    "date_format": "dateFormat",
    "timestampformat": "timestampFormat",
    "timestamp_format": "timestampFormat",
    "timestampntzformat": "timestampNTZFormat",
    "timezone": "timezone",
    "treatemptyvaluesasnulls": "treatEmptyValuesAsNulls",
    "wildcardcolname": "wildcardColName",
}
# Only schema inference reads these.
_INFER_ONLY_OPTIONS = ("samplingRatio", "inferSchema")
# Read by DataFrameReader, not by spark-xml.
_CLIENT_READER_OPTIONS = ("engine", "cacheresult")
# Snowpark options that pick files out of the path. The table functions read every file
# under it, so they are rejected rather than ignored.
_FILE_FILTER_OPTIONS = ("pattern", "pathglobfilter", "filenamepattern", "files")
_PARSE_MODES = ("PERMISSIVE", "DROPMALFORMED", "FAILFAST")

# spark-xml 0.17's write options, keyed as DataFrameWriter.option stores them:
# upper-cased, with its aliases applied (nullValue is NULL_IF, dateFormat is
# DATE_FORMAT, ...).
_WRITER_OPTIONS = {
    "ROWTAG": "rowTag",
    "ROOTTAG": "rootTag",
    "DECLARATION": "declaration",
    "ARRAYELEMENTNAME": "arrayElementName",
    "ATTRIBUTEPREFIX": "attributePrefix",
    "VALUETAG": "valueTag",
    "NULL_IF": "nullValue",
    "DATE_FORMAT": "dateFormat",
    "TIMESTAMP_FORMAT": "timestampFormat",
    "TIMEZONE": "timezone",
    "COMPRESSION": "compression",
    "CODEC": "codec",
}
# COPY INTO <location> options the Spark writer has no equivalent for: it names and
# sizes the files it writes.
_COPY_ONLY_OPTIONS = ("SINGLE", "MAX_FILE_SIZE", "INCLUDE_QUERY_ID", "DETAILED_OUTPUT")
_SAVE_MODES = {
    SaveMode.ERROR_IF_EXISTS: "errorifexists",
    SaveMode.OVERWRITE: "overwrite",
    SaveMode.APPEND: "append",
    SaveMode.IGNORE: "ignore",
}

_SPARK_ATOMIC_TYPES = (
    (StringType, "string"),
    (BooleanType, "boolean"),
    (ByteType, "byte"),
    (ShortType, "short"),
    (IntegerType, "integer"),
    (LongType, "long"),
    (FloatType, "float"),
    (DoubleType, "double"),
    (DateType, "date"),
    (BinaryType, "binary"),
)
_SF_ATOMIC_TYPES = {
    "string": "VARCHAR",
    "boolean": "BOOLEAN",
    # The reader returns integral columns as NUMBER(38,0), whatever their Spark width.
    "byte": "NUMBER(38,0)",
    "short": "NUMBER(38,0)",
    "integer": "NUMBER(38,0)",
    "long": "NUMBER(38,0)",
    "float": "FLOAT",
    "double": "DOUBLE",
    "date": "DATE",
    "binary": "BINARY",
    "timestamp": "TIMESTAMP_LTZ",
    "timestamp_ntz": "TIMESTAMP_NTZ",
}
_DECIMAL_TYPE = re.compile(r"decimal\((\d+),\s*(\d+)\)")
# spark-xml 0.17 has no XML encoding for these.
_XML_UNWRITABLE_TYPES = {
    "binary": "Cast it to a string first, for example with BASE64_ENCODE.",
    "timestamp_ntz": "Cast it to TIMESTAMP_LTZ first.",
}


class SparkColumn(NamedTuple):
    name: str
    spark_type: SparkType


class XmlWrite(NamedTuple):
    """A COPY INTO <location> that writes XML with the Spark writer."""

    location: str
    spark_write_options: str


def is_spark_engine(options: Dict[str, Any]) -> bool:
    """Whether reader options, as DataFrameReader stores them, ask for the Spark reader."""
    engine = options.get(ENGINE_OPTION)
    if engine is None:
        return False
    if str(engine).strip().lower() == SPARK_ENGINE:
        return True
    raise ValueError(
        f"Unsupported XML engine '{engine}'. The supported engine is '{SPARK_ENGINE}'; "
        "omit the option to use the default XML reader."
    )


def to_spark_type(datatype: DataType, *, structured_only: bool = False) -> SparkType:
    """The Spark type for a Snowpark type. Raises ``TypeError`` naming the part of
    ``datatype`` that has no Spark type.

    ``structured_only`` rejects semi-structured ARRAY and OBJECT values: the writer
    needs the type of every element and field.
    """
    for snowpark_class, name in _SPARK_ATOMIC_TYPES:
        if isinstance(datatype, snowpark_class):
            return name
    if isinstance(datatype, DecimalType):
        return f"decimal({datatype.precision},{datatype.scale})"
    if isinstance(datatype, TimestampType):
        # Spark's TIMESTAMP is an instant, like TIMESTAMP_LTZ. Snowflake's TIMESTAMP is
        # TIMESTAMP_NTZ unless TIMESTAMP_TYPE_MAPPING says otherwise.
        if datatype.tz in (TimestampTimeZone.NTZ, TimestampTimeZone.DEFAULT):
            return "timestamp_ntz"
        return "timestamp"
    if isinstance(datatype, ArrayType):
        if datatype.element_type is None or (
            structured_only and not datatype.structured
        ):
            raise TypeError("a semi-structured ARRAY")
        return {
            "type": "array",
            "elementType": to_spark_type(
                datatype.element_type, structured_only=structured_only
            ),
            "containsNull": bool(datatype.contains_null),
        }
    if isinstance(datatype, MapType):
        if (
            datatype.key_type is None
            or datatype.value_type is None
            or (structured_only and not datatype.structured)
        ):
            raise TypeError("a semi-structured OBJECT")
        return {
            "type": "map",
            "keyType": to_spark_type(
                datatype.key_type, structured_only=structured_only
            ),
            "valueType": to_spark_type(
                datatype.value_type, structured_only=structured_only
            ),
            "valueContainsNull": bool(datatype.value_contains_null),
        }
    if isinstance(datatype, StructType):
        if structured_only and not datatype.structured:
            raise TypeError("a semi-structured OBJECT")
        if not datatype.fields:
            raise TypeError("an OBJECT without fields")
        return {
            "type": "struct",
            "fields": [
                {
                    "name": field_name(field),
                    "type": to_spark_type(
                        field.datatype, structured_only=structured_only
                    ),
                    "nullable": bool(field.nullable),
                    "metadata": {},
                }
                for field in datatype.fields
            ],
        }
    raise TypeError(datatype.__class__.__name__)


def _spark_type_names(spark_type: SparkType) -> List[str]:
    """The names of the atomic types in a Spark type, at any depth."""
    if isinstance(spark_type, str):
        return [spark_type]
    nested = [
        spark_type[key]
        for key in ("elementType", "keyType", "valueType")
        if key in spark_type
    ] + [f["type"] for f in spark_type.get("fields", [])]
    return [name for t in nested for name in _spark_type_names(t)]


def to_sf_type(spark_type: SparkType) -> str:
    """The Snowflake type the reader returns for a Spark type, structured if nested."""
    if isinstance(spark_type, str):
        if spark_type in _SF_ATOMIC_TYPES:
            return _SF_ATOMIC_TYPES[spark_type]
        decimal = _DECIMAL_TYPE.fullmatch(spark_type)
        if decimal:
            return f"NUMBER({decimal[1]},{decimal[2]})"
    elif spark_type.get("type") == "array":
        return f"ARRAY({to_sf_type(spark_type['elementType'])})"
    elif spark_type.get("type") == "map":
        return (
            f"MAP({to_sf_type(spark_type['keyType'])}, "
            f"{to_sf_type(spark_type['valueType'])})"
        )
    elif spark_type.get("type") == "struct" and spark_type["fields"]:
        fields = ", ".join(
            f"{quote_name_without_upper_casing(f['name'])} {to_sf_type(f['type'])}"
            for f in spark_type["fields"]
        )
        return f"OBJECT({fields})"
    raise TypeError(f"Unsupported Spark type: {json.dumps(spark_type)}")


def field_name(field: StructField) -> str:
    """The name of a field as the user wrote it, which spark-xml matches to XML names."""
    return unquote_if_quoted(field._name)


def _read_type(spark_type: SparkType) -> SparkType:
    """A Spark type as the reader parses it: nullable at every level, as in Spark's
    file sources, and with NullType (which has no Snowflake type) as a string."""
    if spark_type == "void":
        return "string"
    if isinstance(spark_type, str):
        return spark_type
    kind = spark_type.get("type")
    if kind == "array":
        return {
            **spark_type,
            "elementType": _read_type(spark_type["elementType"]),
            "containsNull": True,
        }
    if kind == "map":
        return {
            **spark_type,
            "keyType": _read_type(spark_type["keyType"]),
            "valueType": _read_type(spark_type["valueType"]),
            "valueContainsNull": True,
        }
    if kind == "struct":
        return {
            **spark_type,
            "fields": [
                {**f, "type": _read_type(f["type"]), "nullable": True}
                for f in spark_type["fields"]
            ],
        }
    return spark_type


def _string_literal(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _json_literal(payload: Dict[str, Any]) -> str:
    text = json.dumps(payload, ensure_ascii=False)
    # Dollar-quoted strings are taken verbatim, but names and option values may hold $$.
    return f"$${text}$$" if "$$" not in text else _string_literal(text)


def _option_value(value: Any) -> str:
    # Spark's DataFrameReader.option(key, True) stores "true".
    return str(value).lower() if isinstance(value, bool) else str(value)


def _sampling_ratio(value: Any) -> float:
    ratio = float(value)
    if ratio <= 0:
        raise ValueError(f"samplingRatio ({ratio}) should be greater than 0")
    # Spark reads any ratio above 1 as "no sampling"; the table function takes (0, 1].
    return min(ratio, 1.0)


def _xsd_data_uri(session: "snowflake.snowpark.Session", path: Any) -> str:
    path = str(path)
    if not path.startswith("@"):
        raise ValueError(
            f"rowValidationXSDPath must be a stage path (@stage/path/schema.xsd), got '{path}'."
        )
    # The reader has no access to stages, so the XSD travels in the options.
    stream = session.file.get_stream(path)
    try:
        contents = stream.read()
    finally:
        stream.close()
    encoded = base64.standard_b64encode(contents).decode("ascii")
    return f"data:application/xml;base64,{encoded}"


def reader_options(
    session: "snowflake.snowpark.Session", options: Dict[str, Any]
) -> Tuple[Dict[str, str], Dict[str, Any], str]:
    """Splits the user's reader options into the spark-xml options of the read, the
    options only schema inference takes, and the compression of the files."""
    read_options: Dict[str, Any] = {}
    infer_options: Dict[str, Any] = {}
    compression = "AUTO"
    ignored = []
    for key, value in options.items():
        lowered = key.lower()
        if lowered in _CLIENT_READER_OPTIONS:
            continue
        if lowered == "compression":
            compression = str(value).strip().upper()
            if not compression.isalnum():
                raise ValueError(f"Invalid compression: {value}")
            continue
        if lowered in _FILE_FILTER_OPTIONS:
            raise ValueError(
                f"Option '{key}' is not supported when reading XML with engine='spark'. "
                "Pass the path of a file or of a directory instead."
            )
        name = _READER_OPTIONS.get(lowered)
        if name is None:
            ignored.append(key)
        elif name == "samplingRatio":
            infer_options[name] = _sampling_ratio(value)
        elif name in _INFER_ONLY_OPTIONS:
            infer_options[name] = _option_value(value)
        elif name == "mode":
            mode = str(value).upper()
            if mode not in _PARSE_MODES:
                raise ValueError(
                    f"Invalid mode: {value}. Must be one of {', '.join(_PARSE_MODES)}."
                )
            read_options[name] = mode
        elif name == "rowValidationXSDPath":
            read_options[name] = _xsd_data_uri(session, value)
        else:
            read_options[name] = _option_value(value)
    if ignored:
        _logger.warning(
            "Ignoring options that the Spark XML reader does not use: %s",
            ", ".join(ignored),
        )
    if not read_options.get("rowTag"):
        raise ValueError("Reading XML with engine='spark' requires the rowTag option.")
    return read_options, infer_options, compression


def spark_conf(session: "snowflake.snowpark.Session") -> Dict[str, str]:
    """The Spark session settings of a read or write.

    Column names are case-sensitive, like quoted Snowflake identifiers, and the Spark
    session time zone is the Snowflake session's. spark-xml itself reads and writes a
    timestamp without an offset as UTC, unless the ``timezone`` option is set with a
    ``timestampFormat``.
    """
    conf = {"spark.sql.caseSensitive": "true"}
    time_zone = session._conn._get_client_side_session_parameter("TIMEZONE", None)
    if time_zone:
        conf["spark.sql.session.timeZone"] = time_zone
    return conf


def _relative_path(path: str) -> str:
    """The path after the stage: ``a/b.xml`` for ``@db.sch."my stage"/a/b.xml``."""
    in_quotes = False
    for i, char in enumerate(path):
        if char == '"':
            in_quotes = not in_quotes
        elif char == "/" and not in_quotes:
            return path[i + 1 :]
    return ""


def location_argument(session: "snowflake.snowpark.Session", path: str) -> str:
    """The LOCATION or LOCATIONS argument that both table functions read ``path`` from.

    A path names a file or a directory, as in Spark. A location without a trailing
    ``/`` matches by prefix (``@s/a.xml`` also matches ``@s/a.xml.gz``), so a file is
    sent as its directory and its name in FILES, and anything else as a directory.
    """
    listed = [
        row[0]
        for row in session._conn.run_query(f"LIST {_string_literal(path)}")["data"]
    ]
    if not listed:
        raise FileNotFoundError(f"Given path: '{path}' could not be found or is empty.")
    relative = _relative_path(path)
    if (
        relative
        and not path.endswith("/")
        # LIST names a file by its path in the stage, after any stage name or URL.
        and any(name == relative or name.endswith("/" + relative) for name in listed)
    ):
        directory, _, file_name = path.rpartition("/")
        locations = [{"LOCATION": f"{directory}/", "FILES": [file_name]}]
        return f"LOCATIONS => {_string_literal(json.dumps(locations))}"
    directory = path if path.endswith("/") else f"{path}/"
    return f"LOCATION => {_string_literal(directory)}"


def _create_file_format(session: "snowflake.snowpark.Session", compression: str) -> str:
    # The table functions take the compression of the files from a named file format. It
    # outlives the call: the DataFrame reads with it whenever it is evaluated.
    name = session.get_fully_qualified_name_if_possible(
        random_name_for_temp_object(TempObjectType.FILE_FORMAT)
    )
    session._conn.run_query(
        create_file_format_statement(
            name,
            "XML",
            {"COMPRESSION": compression},
            temp=True,
            if_not_exist=True,
            use_scoped_temp_objects=session._use_scoped_temp_objects,
            is_generated=True,
        ),
        is_ddl_on_temp_object=True,
    )
    return name


def infer_columns(
    session: "snowflake.snowpark.Session",
    location: str,
    file_format: str,
    options: Dict[str, Any],
    conf: Dict[str, str],
) -> List[SparkColumn]:
    payload = {"sparkConf": conf, "readerOptions": options}
    rows = session._conn.run_query(
        "SELECT COLUMN_NAME, SPARK_TYPE FROM TABLE(INFER_STAGE_FILE_SCHEMA("
        f"{location}, FILE_FORMAT => {_string_literal(file_format)}, "
        f"OPTIONS_JSON => {_json_literal(payload)}))"
    )["data"]
    columns = [SparkColumn(name, _read_type(json.loads(t))) for name, t in rows]
    # spark-xml orders a merged schema by name, comparing Java strings (UTF-16 code
    # units). Across files, the table function orders columns by their position in each
    # file instead.
    return sorted(columns, key=lambda c: c.name.encode("utf-16-be"))


def read_query(
    location: str,
    file_format: str,
    columns: List[SparkColumn],
    options: Dict[str, Any],
    conf: Dict[str, str],
) -> str:
    data_schema = [
        {
            "COLUMN_NAME": c.name,
            "SPARK_DATA_TYPE": c.spark_type,
            "SF_DATA_TYPE": to_sf_type(c.spark_type),
            "NULLABLE": True,
            "ORDER_ID": i,
        }
        for i, c in enumerate(columns)
    ]
    payload = {
        "DATA_SCHEMA": data_schema,
        "READER_OPTIONS": options,
        "SPARK_CONF": conf,
    }
    # The table function upper-cases the names of its columns: rename them by position.
    projection = ", ".join(
        f"${i} AS {quote_name_without_upper_casing(c.name)}"
        for i, c in enumerate(columns, start=1)
    )
    return (
        f"SELECT {projection} FROM TABLE(STAGE_FILE_READER({location}, "
        f"FILE_FORMAT => {_string_literal(file_format)}, "
        f"OPTIONS => {_json_literal(payload)}))"
    )


def read_xml(
    session: "snowflake.snowpark.Session",
    path: str,
    options: Dict[str, Any],
    schema: Optional[StructType],
) -> "snowflake.snowpark.DataFrame":
    """A DataFrame of the XML records under ``path``, parsed by spark-xml.

    ``options`` are the reader options as the user spelled them. The schema is
    inferred, as Spark infers it, unless ``schema`` is given.
    """
    read_options, infer_options, compression = reader_options(session, options)
    location = location_argument(session, path)
    file_format = _create_file_format(session, compression)
    conf = spark_conf(session)
    if schema is None:
        columns = infer_columns(
            session, location, file_format, {**read_options, **infer_options}, conf
        )
        if not columns:
            raise ValueError(
                f"Found no XML records with rowTag '{read_options['rowTag']}' in '{path}'."
            )
    else:
        columns = []
        for field in schema.fields:
            try:
                spark_type = to_spark_type(field.datatype)
            except TypeError as e:
                raise ValueError(
                    f"Column {field_name(field)} has type {field.datatype}, which the Spark "
                    f"XML reader cannot read: {e} has no Spark type."
                ) from None
            columns.append(SparkColumn(field_name(field), _read_type(spark_type)))
    return session.sql(
        read_query(location, file_format, columns, read_options, conf),
        _emit_ast=False,
    )


def _writable_spark_type(datatype: DataType, column: str) -> SparkType:
    try:
        spark_type = to_spark_type(datatype, structured_only=True)
    except TypeError as e:
        raise ValueError(
            f"Column {column} has type {datatype}, which the Spark XML writer cannot write: "
            f"{e} has no Spark type. Cast it to a structured type or to a string first."
        ) from None
    for name in _spark_type_names(spark_type):
        if name in _XML_UNWRITABLE_TYPES:
            raise ValueError(
                f"Column {column} has type {datatype}, which the Spark XML writer cannot "
                f"write: spark-xml has no XML form for {name.upper()} values. "
                f"{_XML_UNWRITABLE_TYPES[name]}"
            )
    return spark_type


def _max_records_per_file(value: Any) -> int:
    try:
        records = int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"maxRecordsPerFile must be an integer, got '{value}'."
        ) from None
    # As in Spark, zero or less means no limit.
    return max(records, 0)


def plan_xml_write(
    session: "snowflake.snowpark.Session",
    schema: StructType,
    location: str,
    options: Dict[str, Any],
    save_mode: SaveMode,
) -> XmlWrite:
    """Plans writing a DataFrame with ``schema`` as XML files in the stage directory
    ``location``.

    ``options`` are the writer and copy options, upper-cased and aliased as
    DataFrameWriter stores them.
    """
    location = location.strip()
    if not location.startswith("@"):
        raise ValueError(
            f"XML can only be written to a stage location (@stage/path), got '{location}'."
        )
    mode = _SAVE_MODES.get(save_mode)
    if mode is None:
        raise ValueError(
            f"Save mode '{save_mode.value}' is not supported when writing XML. Use one of "
            f"{', '.join(_SAVE_MODES.values())}."
        )
    writer_options = {}
    max_records_per_file = 0
    ignored = []
    for key, value in options.items():
        if key == "OVERWRITE":
            if str(value).lower() != "true":
                continue
            if mode not in ("errorifexists", "overwrite"):
                raise ValueError(f"overwrite=True conflicts with save mode '{mode}'.")
            mode = "overwrite"
        elif key == "MAXRECORDSPERFILE":
            max_records_per_file = _max_records_per_file(value)
        elif key in _COPY_ONLY_OPTIONS:
            raise ValueError(
                f"Option '{key}' is not supported when writing XML: the Spark XML writer "
                "names and sizes the files itself. Use maxRecordsPerFile to limit their size."
            )
        elif key in _WRITER_OPTIONS:
            writer_options[_WRITER_OPTIONS[key]] = _option_value(value)
        else:
            ignored.append(key)
    if ignored:
        _logger.warning(
            "Ignoring options that the Spark XML writer does not use: %s",
            ", ".join(ignored),
        )
    write_schema = []
    for i, field in enumerate(schema.fields):
        # The COPY matches each column to its entry by the name Snowflake reports.
        name = unquote_if_quoted(field.name)
        write_schema.append(
            {
                "COLUMN_NAME": name,
                "SPARK_DATA_TYPE": _writable_spark_type(field.datatype, name),
                "SF_DATA_TYPE": convert_sp_to_sf_type(field.datatype),
                "NULLABLE": bool(field.nullable),
                "ORDER_ID": i,
            }
        )
    payload = {
        "format": "xml",
        "writeDataSchema": write_schema,
        "writerOptions": writer_options,
        "sparkConf": spark_conf(session),
        "maxRecordsPerFile": max_records_per_file,
        "mode": mode,
    }
    # Spark writes a directory of part files.
    directory = location if location.endswith("/") else f"{location}/"
    return XmlWrite(
        directory,
        _string_literal(json.dumps(payload, separators=(",", ":"), ensure_ascii=False)),
    )
