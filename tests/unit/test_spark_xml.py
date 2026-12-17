#
# Copyright (c) 2012-2025 Snowflake Computing Inc. All rights reserved.
#
import base64
import io
import json
import logging
import re
from unittest import mock

import pytest

from snowflake.snowpark import Session
from snowflake.snowpark._internal import spark_xml
from snowflake.snowpark._internal.analyzer.snowflake_plan_node import SaveMode
from snowflake.snowpark.types import (
    ArrayType,
    BinaryType,
    BooleanType,
    DateType,
    DecimalType,
    DoubleType,
    IntegerType,
    LongType,
    MapType,
    StringType,
    StructField,
    StructType,
    TimestampTimeZone,
    TimestampType,
    VariantType,
)

BOOKS_DIR = ["stage/books/a.xml", "stage/books/b.xml"]


def fake_session(responses=None, time_zone="America/Los_Angeles"):
    """A session whose queries return the rows of the first matching pattern in
    ``responses``, and that records them in ``session.queries``."""
    session = mock.MagicMock()
    session.queries = []
    session._use_scoped_temp_objects = False
    session.get_fully_qualified_name_if_possible.side_effect = lambda name: name

    def run_query(query, **kwargs):
        session.queries.append(query)
        for pattern, rows in (responses or {}).items():
            if re.search(pattern, query):
                return {"data": rows}
        return {"data": []}

    session._conn.run_query.side_effect = run_query
    session._conn._get_client_side_session_parameter.side_effect = (
        lambda name, default: time_zone if name == "TIMEZONE" else default
    )
    return session


def options_payload(query, argument):
    """The JSON payload of a table function argument in ``query``."""
    match = re.search(rf"{argument} => \$\$(.*)\$\$", query)
    return json.loads(match.group(1))


def test_is_spark_engine():
    assert not spark_xml.is_spark_engine({})
    assert spark_xml.is_spark_engine({"ENGINE": "spark"})
    assert spark_xml.is_spark_engine({"ENGINE": " Spark "})
    with pytest.raises(ValueError, match="Unsupported XML engine 'lxml'"):
        spark_xml.is_spark_engine({"ENGINE": "lxml"})


@pytest.mark.parametrize(
    "datatype, spark_type",
    [
        (StringType(), "string"),
        (StringType(10), "string"),
        (BooleanType(), "boolean"),
        (IntegerType(), "integer"),
        (LongType(), "long"),
        (DoubleType(), "double"),
        (DateType(), "date"),
        (BinaryType(), "binary"),
        (DecimalType(10, 2), "decimal(10,2)"),
        (TimestampType(), "timestamp_ntz"),
        (TimestampType(TimestampTimeZone.NTZ), "timestamp_ntz"),
        (TimestampType(TimestampTimeZone.LTZ), "timestamp"),
        (TimestampType(TimestampTimeZone.TZ), "timestamp"),
        (
            ArrayType(LongType(), structured=True),
            {"type": "array", "elementType": "long", "containsNull": True},
        ),
        (
            MapType(StringType(), DoubleType(), structured=True),
            {
                "type": "map",
                "keyType": "string",
                "valueType": "double",
                "valueContainsNull": True,
            },
        ),
    ],
)
def test_to_spark_type(datatype, spark_type):
    assert spark_xml.to_spark_type(datatype) == spark_type


def test_to_spark_type_struct_keeps_field_names():
    datatype = StructType(
        [
            StructField("_VALUE", DoubleType()),
            StructField("_unit", StringType(), nullable=False),
            StructField('"Mixed ""Case"""', LongType()),
        ],
        structured=True,
    )
    assert spark_xml.to_spark_type(datatype) == {
        "type": "struct",
        "fields": [
            {"name": "_VALUE", "type": "double", "nullable": True, "metadata": {}},
            {"name": "_unit", "type": "string", "nullable": False, "metadata": {}},
            {"name": 'Mixed "Case"', "type": "long", "nullable": True, "metadata": {}},
        ],
    }


@pytest.mark.parametrize(
    "datatype, error",
    [
        (VariantType(), "VariantType"),
        (ArrayType(StringType(), structured=False), "a semi-structured ARRAY"),
        (MapType(StringType(), StringType(), structured=False), "semi-structured"),
        (
            StructType([StructField("a", VariantType())], structured=True),
            "VariantType",
        ),
        (StructType([], structured=True), "an OBJECT without fields"),
    ],
)
def test_to_spark_type_structured_only(datatype, error):
    with pytest.raises(TypeError, match=error):
        spark_xml.to_spark_type(datatype, structured_only=True)


def test_to_spark_type_semi_structured_for_reads():
    assert spark_xml.to_spark_type(ArrayType(StringType())) == {
        "type": "array",
        "elementType": "string",
        "containsNull": True,
    }


@pytest.mark.parametrize(
    "spark_type, sf_type",
    [
        ("string", "VARCHAR"),
        ("integer", "NUMBER(38,0)"),
        ("long", "NUMBER(38,0)"),
        ("double", "DOUBLE"),
        ("decimal(10,2)", "NUMBER(10,2)"),
        ("timestamp", "TIMESTAMP_LTZ"),
        ("timestamp_ntz", "TIMESTAMP_NTZ"),
        (
            {
                "type": "struct",
                "fields": [
                    {"name": "_VALUE", "type": "double", "nullable": True},
                    {
                        "name": 'a "b"',
                        "type": {
                            "type": "array",
                            "elementType": "long",
                            "containsNull": True,
                        },
                        "nullable": True,
                    },
                ],
            },
            'OBJECT("_VALUE" DOUBLE, "a ""b""" ARRAY(NUMBER(38,0)))',
        ),
        (
            {
                "type": "map",
                "keyType": "string",
                "valueType": "date",
                "valueContainsNull": True,
            },
            "MAP(VARCHAR, DATE)",
        ),
    ],
)
def test_to_sf_type(spark_type, sf_type):
    assert spark_xml.to_sf_type(spark_type) == sf_type


@pytest.mark.parametrize(
    "spark_type",
    ["interval day", {"type": "udt"}, {"type": "struct", "fields": []}],
)
def test_to_sf_type_unsupported(spark_type):
    with pytest.raises(TypeError, match="Unsupported Spark type"):
        spark_xml.to_sf_type(spark_type)


def test_reader_options():
    read_options, infer_options, compression = spark_xml.reader_options(
        fake_session(),
        {
            "ROWTAG": "book",
            "engine": "spark",
            "cacheResult": True,
            "excludeAttributes": True,
            "ignoreSurroundingWhitespace": False,
            "nullValue": "N/A",
            "mode": "dropMalformed",
            "inferSchema": False,
            "samplingRatio": 5,
            "compression": "gzip",
            "timestampFormat": "yyyy-MM-dd",
        },
    )
    assert read_options == {
        "rowTag": "book",
        "excludeAttribute": "true",
        "ignoreSurroundingSpaces": "false",
        "nullValue": "N/A",
        "mode": "DROPMALFORMED",
        "timestampFormat": "yyyy-MM-dd",
    }
    # Spark reads a ratio above 1 as "no sampling", the table function takes at most 1.
    assert infer_options == {"inferSchema": "false", "samplingRatio": 1.0}
    assert compression == "GZIP"


def test_reader_options_ignores_unknown_options(caplog):
    with caplog.at_level(logging.WARNING):
        read_options, _, _ = spark_xml.reader_options(
            fake_session(), {"rowTag": "row", "skip_header": 1}
        )
    assert read_options == {"rowTag": "row"}
    assert "skip_header" in caplog.text


@pytest.mark.parametrize(
    "options, error",
    [
        ({}, "requires the rowTag option"),
        ({"rowTag": ""}, "requires the rowTag option"),
        ({"rowTag": "r", "mode": "lenient"}, "Invalid mode: lenient"),
        ({"rowTag": "r", "samplingRatio": 0}, "should be greater than 0"),
        ({"rowTag": "r", "pathGlobFilter": "*.xml"}, "'pathGlobFilter' is not"),
        ({"rowTag": "r", "compression": "gz'ip"}, "Invalid compression"),
        ({"rowTag": "r", "rowValidationXSDPath": "/tmp/a.xsd"}, "stage path"),
    ],
)
def test_reader_options_errors(options, error):
    with pytest.raises(ValueError, match=error):
        spark_xml.reader_options(fake_session(), options)


def test_reader_options_xsd_from_stage():
    session = fake_session()
    session.file.get_stream.return_value = io.BytesIO(b"<xs:schema/>")
    read_options, _, _ = spark_xml.reader_options(
        session, {"rowTag": "row", "rowValidationXSDPath": "@stage/books.xsd"}
    )
    session.file.get_stream.assert_called_once_with("@stage/books.xsd")
    prefix, encoded = read_options["rowValidationXSDPath"].split(",")
    assert prefix == "data:application/xml;base64"
    assert base64.b64decode(encoded) == b"<xs:schema/>"


@pytest.mark.parametrize(
    "path, listed, argument",
    [
        (
            "@stage/books",
            BOOKS_DIR,
            "LOCATION => '@stage/books/'",
        ),
        ("@stage/books/", BOOKS_DIR, "LOCATION => '@stage/books/'"),
        ("@stage", BOOKS_DIR, "LOCATION => '@stage/'"),
        (
            "@stage/books/a.xml",
            ["stage/books/a.xml", "stage/books/a.xml.gz"],
            """LOCATIONS => '[{"LOCATION": "@stage/books/", "FILES": ["a.xml"]}]'""",
        ),
        # A directory whose name only ends like the path is not the file.
        ("@stage/a.xml", ["stage/aa.xml/b.xml"], "LOCATION => '@stage/a.xml/'"),
        (
            '@db.sch."my/stage"/it\'s.xml',
            ["s3://bucket/data/it's.xml"],
            # The SQL literal escapes the backslashes of the JSON and the quote.
            r"""LOCATIONS => '[{"LOCATION": "@db.sch.\\"my/stage\\"/", """
            r""""FILES": ["it\'s.xml"]}]'""",
        ),
        ("@~/books.xml", ["books.xml"], "LOCATIONS => "),
    ],
)
def test_location_argument(path, listed, argument):
    session = fake_session({"^LIST": [(name,) for name in listed]})
    assert spark_xml.location_argument(session, path).startswith(argument)


def test_location_argument_missing_path():
    with pytest.raises(FileNotFoundError, match="'@stage/nothing' could not be found"):
        spark_xml.location_argument(fake_session(), "@stage/nothing")


def test_infer_columns_orders_by_name():
    rows = [
        ("b", '"string"'),
        ("\U0001F600", '"string"'),
        ("A", '"long"'),
        ("ﬁ", '"string"'),
        ("_id", '"void"'),
        (
            "tags",
            '{"type":"array","elementType":"string","containsNull":false}',
        ),
    ]
    session = fake_session({"INFER_STAGE_FILE_SCHEMA": rows})
    columns = spark_xml.infer_columns(
        session, "LOCATION => '@s/'", "FF", {"rowTag": "row"}, {"a": "b"}
    )
    # Java orders strings by UTF-16 code unit: a surrogate pair sorts before U+FB01.
    assert [c.name for c in columns] == ["A", "_id", "b", "tags", "\U0001F600", "ﬁ"]
    assert columns[1].spark_type == "string"
    assert columns[3].spark_type["containsNull"] is True
    query = session.queries[0]
    assert options_payload(query, "OPTIONS_JSON") == {
        "sparkConf": {"a": "b"},
        "readerOptions": {"rowTag": "row"},
    }
    assert "FILE_FORMAT => 'FF'" in query


def test_read_query():
    columns = [
        spark_xml.SparkColumn("_id", "string"),
        spark_xml.SparkColumn('my "col"', "long"),
        spark_xml.SparkColumn(
            "price",
            {
                "type": "struct",
                "fields": [
                    {"name": "_VALUE", "type": "double", "nullable": True},
                    {"name": "_unit", "type": "string", "nullable": True},
                ],
            },
        ),
    ]
    query = spark_xml.read_query(
        "LOCATION => '@s/'", "FF", columns, {"rowTag": "book"}, {"x": "y"}
    )
    assert query.startswith(
        'SELECT $1 AS "_id", $2 AS "my ""col""", $3 AS "price" FROM TABLE('
        "STAGE_FILE_READER(LOCATION => '@s/', FILE_FORMAT => 'FF', OPTIONS => $$"
    )
    payload = options_payload(query, "OPTIONS")
    assert payload["READER_OPTIONS"] == {"rowTag": "book"}
    assert payload["SPARK_CONF"] == {"x": "y"}
    assert [
        (c["COLUMN_NAME"], c["SF_DATA_TYPE"], c["ORDER_ID"])
        for c in payload["DATA_SCHEMA"]
    ] == [
        ("_id", "VARCHAR", 0),
        ('my "col"', "NUMBER(38,0)", 1),
        ("price", 'OBJECT("_VALUE" DOUBLE, "_unit" VARCHAR)', 2),
    ]


def test_read_query_with_dollar_quotes_in_payload():
    query = spark_xml.read_query(
        "LOCATION => '@s/'",
        "FF",
        [spark_xml.SparkColumn("a$$b", "string")],
        {"rowTag": "it's"},
        {},
    )
    literal = query[query.index("OPTIONS => ") + len("OPTIONS => ") : -2]
    assert literal.startswith("'") and literal.endswith("'")
    assert "it\\'s" in literal


def test_read_xml_infers_schema():
    session = fake_session(
        {
            "^LIST": [(name,) for name in BOOKS_DIR],
            "INFER_STAGE_FILE_SCHEMA": [("title", '"string"'), ("_id", '"long"')],
        }
    )
    spark_xml.read_xml(
        session, "@stage/books", {"rowTag": "book", "samplingRatio": 0.5}, None
    )
    list_query, file_format_query, infer_query = session.queries
    assert re.match(
        r"CREATE\s+TEMPORARY\s+FILE\s+FORMAT\s+IF\s+NOT\s+EXISTS\s+SNOWPARK_TEMP_FILE_FORMAT_\w+"
        r"\s+TYPE\s*=\s*XML\s+COMPRESSION\s*=\s*'AUTO'",
        file_format_query.strip(),
        re.IGNORECASE,
    )
    assert options_payload(infer_query, "OPTIONS_JSON") == {
        "sparkConf": {
            "spark.sql.caseSensitive": "true",
            "spark.sql.session.timeZone": "America/Los_Angeles",
        },
        "readerOptions": {"rowTag": "book", "samplingRatio": 0.5},
    }
    (read_query,), kwargs = session.sql.call_args
    assert kwargs == {"_emit_ast": False}
    assert read_query.startswith('SELECT $1 AS "_id", $2 AS "title" FROM TABLE(')
    payload = options_payload(read_query, "OPTIONS")
    # Only schema inference samples.
    assert payload["READER_OPTIONS"] == {"rowTag": "book"}


def test_read_xml_with_schema_skips_inference():
    session = fake_session({"^LIST": [(name,) for name in BOOKS_DIR]})
    schema = StructType(
        [
            StructField("_id", LongType(), nullable=False),
            StructField(
                "price",
                StructType([StructField("_VALUE", DecimalType(10, 2))]),
            ),
        ]
    )
    spark_xml.read_xml(session, "@stage/books/", {"rowTag": "book"}, schema)
    assert not any("INFER_STAGE_FILE_SCHEMA" in q for q in session.queries)
    (read_query,), _ = session.sql.call_args
    columns = options_payload(read_query, "OPTIONS")["DATA_SCHEMA"]
    assert [(c["COLUMN_NAME"], c["SPARK_DATA_TYPE"]) for c in columns] == [
        ("_id", "long"),
        (
            "price",
            {
                "type": "struct",
                "fields": [
                    {
                        "name": "_VALUE",
                        "type": "decimal(10,2)",
                        "nullable": True,
                        "metadata": {},
                    }
                ],
            },
        ),
    ]
    assert all(c["NULLABLE"] for c in columns)


def test_read_xml_errors():
    session = fake_session({"^LIST": [(name,) for name in BOOKS_DIR]})
    with pytest.raises(ValueError, match="Found no XML records with rowTag 'book'"):
        spark_xml.read_xml(session, "@stage/books", {"rowTag": "book"}, None)
    schema = StructType([StructField("v", VariantType())])
    with pytest.raises(
        ValueError, match="Column v has type VariantType.*cannot read: VariantType"
    ):
        spark_xml.read_xml(session, "@stage/books", {"rowTag": "book"}, schema)


def write_payload(xml_write):
    literal = xml_write.spark_write_options
    assert literal.startswith("'") and literal.endswith("'")
    return json.loads(literal[1:-1].replace("\\'", "'").replace("\\\\", "\\"))


WRITE_SCHEMA = StructType(
    [
        StructField('"_id"', StringType()),
        StructField("TITLE", StringType(), nullable=False),
        StructField(
            '"price"',
            StructType(
                [
                    StructField("_VALUE", DoubleType()),
                    StructField('"_unit"', StringType()),
                ],
                structured=True,
            ),
        ),
        StructField('"ts"', TimestampType(TimestampTimeZone.LTZ)),
    ]
)


def test_plan_xml_write():
    xml_write = spark_xml.plan_xml_write(
        fake_session(),
        WRITE_SCHEMA,
        "@stage/out",
        {
            "ROWTAG": "book",
            "ROOTTAG": "catalog",
            "NULL_IF": "N/A",
            "DATE_FORMAT": "yyyy",
            "DECLARATION": "",
            "MAXRECORDSPERFILE": "100",
        },
        SaveMode.ERROR_IF_EXISTS,
    )
    assert xml_write.location == "@stage/out/"
    payload = write_payload(xml_write)
    assert payload == {
        "format": "xml",
        "writeDataSchema": [
            {
                "COLUMN_NAME": "_id",
                "SPARK_DATA_TYPE": "string",
                "SF_DATA_TYPE": "STRING",
                "NULLABLE": True,
                "ORDER_ID": 0,
            },
            {
                "COLUMN_NAME": "TITLE",
                "SPARK_DATA_TYPE": "string",
                "SF_DATA_TYPE": "STRING",
                "NULLABLE": False,
                "ORDER_ID": 1,
            },
            {
                "COLUMN_NAME": "price",
                "SPARK_DATA_TYPE": {
                    "type": "struct",
                    "fields": [
                        {
                            "name": "_VALUE",
                            "type": "double",
                            "nullable": True,
                            "metadata": {},
                        },
                        {
                            "name": "_unit",
                            "type": "string",
                            "nullable": True,
                            "metadata": {},
                        },
                    ],
                },
                "SF_DATA_TYPE": payload["writeDataSchema"][2]["SF_DATA_TYPE"],
                "NULLABLE": True,
                "ORDER_ID": 2,
            },
            {
                "COLUMN_NAME": "ts",
                "SPARK_DATA_TYPE": "timestamp",
                "SF_DATA_TYPE": "TIMESTAMP_LTZ",
                "NULLABLE": True,
                "ORDER_ID": 3,
            },
        ],
        "writerOptions": {
            "rowTag": "book",
            "rootTag": "catalog",
            "nullValue": "N/A",
            "dateFormat": "yyyy",
            "declaration": "",
        },
        "sparkConf": {
            "spark.sql.caseSensitive": "true",
            "spark.sql.session.timeZone": "America/Los_Angeles",
        },
        "maxRecordsPerFile": 100,
        "mode": "errorifexists",
    }


@pytest.mark.parametrize(
    "save_mode, options, mode",
    [
        (SaveMode.OVERWRITE, {}, "overwrite"),
        (SaveMode.APPEND, {}, "append"),
        (SaveMode.IGNORE, {}, "ignore"),
        (SaveMode.ERROR_IF_EXISTS, {"OVERWRITE": True}, "overwrite"),
        (SaveMode.APPEND, {"OVERWRITE": False}, "append"),
    ],
)
def test_plan_xml_write_save_modes(save_mode, options, mode):
    xml_write = spark_xml.plan_xml_write(
        fake_session(), WRITE_SCHEMA, "@stage/out/", options, save_mode
    )
    assert xml_write.location == "@stage/out/"
    assert write_payload(xml_write)["mode"] == mode


def test_plan_xml_write_escapes_options():
    xml_write = spark_xml.plan_xml_write(
        fake_session(),
        WRITE_SCHEMA,
        "@stage/out",
        {"ROWTAG": "it's", "NULL_IF": "\\N"},
        SaveMode.OVERWRITE,
    )
    assert "it\\'s" in xml_write.spark_write_options
    assert write_payload(xml_write)["writerOptions"] == {
        "rowTag": "it's",
        "nullValue": "\\N",
    }


@pytest.mark.parametrize(
    "schema, location, options, save_mode, error",
    [
        (WRITE_SCHEMA, "s3://bucket/out", {}, SaveMode.APPEND, "stage location"),
        (WRITE_SCHEMA, "@s/out", {}, SaveMode.TRUNCATE, "Save mode 'truncate'"),
        (
            WRITE_SCHEMA,
            "@s/out",
            {"OVERWRITE": True},
            SaveMode.APPEND,
            "overwrite=True conflicts with save mode 'append'",
        ),
        (WRITE_SCHEMA, "@s/out", {"SINGLE": True}, SaveMode.APPEND, "'SINGLE'"),
        (
            WRITE_SCHEMA,
            "@s/out",
            {"MAXRECORDSPERFILE": "many"},
            SaveMode.APPEND,
            "maxRecordsPerFile must be an integer",
        ),
        (
            StructType([StructField("V", VariantType())]),
            "@s/out",
            {},
            SaveMode.APPEND,
            "Column V has type VariantType.*Cast it to a structured type",
        ),
        (
            StructType([StructField("A", ArrayType(StringType(), structured=False))]),
            "@s/out",
            {},
            SaveMode.APPEND,
            "a semi-structured ARRAY has no Spark type",
        ),
        (
            StructType([StructField("B", BinaryType())]),
            "@s/out",
            {},
            SaveMode.APPEND,
            "no XML form for BINARY values",
        ),
        (
            StructType(
                [
                    StructField(
                        "A",
                        ArrayType(
                            TimestampType(TimestampTimeZone.NTZ), structured=True
                        ),
                    )
                ]
            ),
            "@s/out",
            {},
            SaveMode.APPEND,
            "no XML form for TIMESTAMP_NTZ values. Cast it to TIMESTAMP_LTZ",
        ),
    ],
)
def test_plan_xml_write_errors(schema, location, options, save_mode, error):
    with pytest.raises(ValueError, match=error):
        spark_xml.plan_xml_write(fake_session(), schema, location, options, save_mode)


def test_plan_xml_write_ignores_unknown_options(caplog):
    with caplog.at_level(logging.WARNING):
        xml_write = spark_xml.plan_xml_write(
            fake_session(time_zone=None),
            WRITE_SCHEMA,
            "@s/out",
            {"FIELD_DELIMITER": ","},
            SaveMode.APPEND,
        )
    payload = write_payload(xml_write)
    assert payload["writerOptions"] == {}
    assert payload["sparkConf"] == {"spark.sql.caseSensitive": "true"}
    assert "FIELD_DELIMITER" in caplog.text


@pytest.fixture
def local_session():
    session = Session.builder.config("local_testing", True).create()
    yield session
    session.close()


def test_spark_engine_not_supported_in_local_testing(local_session):
    with pytest.raises(NotImplementedError):
        local_session.read.option("engine", "spark").option("rowTag", "r").xml(
            "@stage/a.xml"
        )


def test_xml_write_not_supported_in_local_testing(local_session):
    df = local_session.create_dataframe([[1]], schema=["a"])
    with pytest.raises(NotImplementedError):
        df.write.xml("@stage/out")
    with pytest.raises(NotImplementedError):
        df.write.format("xml").save("@stage/out")


def test_writer_format_accepts_xml(local_session):
    df = local_session.create_dataframe([[1]], schema=["a"])
    assert df.write.format("XML")._format == "xml"
    with pytest.raises(ValueError, match="Unsupported file format"):
        df.write.format("avro")
