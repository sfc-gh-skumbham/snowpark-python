#
# Copyright (c) 2012-2025 Snowflake Computing Inc. All rights reserved.
#
import datetime
import io
import json
import os
from decimal import Decimal

import pytest

from snowflake.snowpark import Row
from snowflake.snowpark.exceptions import SnowparkSQLException
from snowflake.snowpark.functions import col, parse_json
from snowflake.snowpark.types import (
    BooleanType,
    DateType,
    DecimalType,
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampTimeZone,
    TimestampType,
)
from tests.utils import TestFiles, Utils

pytestmark = [
    pytest.mark.skipif(
        "config.getoption('local_testing_mode', default=False)",
        reason="the Spark XML reader and writer are not supported in local testing",
    ),
]

# The server-side features are off by default while they are in preview.
FEATURE_PARAMETERS = {
    "ENABLE_STAGE_FILE_READER_TVF": "TRUE",
    "ENABLE_INFER_STAGE_FILE_SCHEMA_TVF": "TRUE",
    "ENABLE_FIX_3715057_STAGE_FILE_READER_SPARK_BACKEND": "TRUE",
    "JAVA_UDF_ENABLE_STRUCTURED_TYPE_SERIALIZATION": "TRUE",
    "NSS_UNLOAD_SUPPORTED_FORMATS": "'JSON,CSV,PARQUET,XML'",
}

CASE_XML = b"""<?xml version="1.0"?>
<rows>
  <row id="1" ID="one"><a>x</a><A>X</A></row>
  <row id="2" ID="two"><a>y</a><A>Y</A></row>
</rows>
"""

stage = Utils.random_stage_name()


def spark_xml(session, row_tag, **options):
    reader = session.read.option("engine", "spark").option("rowTag", row_tag)
    return reader.options(options) if options else reader


@pytest.fixture(scope="module", autouse=True)
def setup(session, resources_path):
    for name, value in FEATURE_PARAMETERS.items():
        try:
            session.sql(f"alter session set {name} = {value}").collect()
        except SnowparkSQLException:
            pass
    test_files = TestFiles(resources_path)
    Utils.create_stage(session, stage, is_temporary=True)
    for file in (test_files.test_books_xml, test_files.test_books_xsd):
        Utils.upload_to_stage(session, f"@{stage}/books/", file, compress=False)
    session.file.put_stream(
        io.BytesIO(b"<catalog><book><x>1</x></book></catalog>"),
        f"@{stage}/books/books.xml.bak",
        auto_compress=False,
    )
    for name in ("xml_infer_types.xml", "malformed_record.xml"):
        Utils.upload_to_stage(
            session,
            f"@{stage}/{name.split('.')[0]}/",
            os.path.join(resources_path, name),
            compress=False,
        )
    session.file.put_stream(
        io.BytesIO(CASE_XML), f"@{stage}/case/case.xml", auto_compress=False
    )
    try:
        spark_xml(session, "book").xml(f"@{stage}/books/books.xml")
    except SnowparkSQLException as e:
        pytest.skip(f"The Spark XML reader is not available: {e.message}")
    yield
    session.sql(f"drop stage if exists {stage}").collect()


def test_read_infers_schema(session):
    df = spark_xml(session, "book").xml(f"@{stage}/books/books.xml")
    # Spark's order (by name) and the case of the XML names.
    assert df.schema == StructType(
        [
            StructField('"_id"', StringType()),
            StructField('"author"', StringType()),
            StructField('"description"', StringType()),
            StructField('"genre"', StringType()),
            StructField('"price"', DoubleType()),
            StructField('"publish_date"', DateType()),
            StructField('"title"', StringType()),
        ]
    )
    rows = df.select('"_id"', '"price"', '"publish_date"').sort('"_id"').collect()
    assert len(rows) == 12
    assert rows[0] == Row(
        _id="bk101", price=44.95, publish_date=datetime.date(2000, 10, 1)
    )


def test_read_file_or_directory(session):
    # books.xml.bak shares the name of books.xml as a prefix: reading the file skips it.
    assert spark_xml(session, "book").xml(f"@{stage}/books/books.xml").count() == 12
    assert spark_xml(session, "book").xml(f"@{stage}/books").count() == 13
    assert spark_xml(session, "book").xml(f"@{stage}/books/").count() == 13


def test_read_nested_types(session):
    df = spark_xml(session, "item").xml(f"@{stage}/xml_infer_types/")
    types = {f.name: f.datatype for f in df.schema.fields}
    assert types['"_id"'] == LongType()
    assert types['"in_stock"'] == BooleanType()
    assert types['"last_updated"'] == TimestampType(TimestampTimeZone.LTZ)
    assert isinstance(types['"price"'], StructType) and types['"price"'].structured
    rows = (
        df.select(
            '"_id"',
            col('"price"')["_VALUE"].alias("value"),
            col('"price"')["_unit"].alias("unit"),
            col('"tags"')["tag"].alias("tags"),
            col('"specs"')["dimensions"]["width"].alias("width"),
        )
        .sort('"_id"')
        .collect()
    )
    assert [(r[0], r[1], r[2], json.loads(r[3]), r[4]) for r in rows] == [
        (1, 44.95, "$", ["electronics", "gadget"], 5),
        (2, 29.99, None, ["home"], 10),
        (3, 15.0, "EUR", ["office", "supplies", "paper"], None),
    ]
    # spark-xml reads a timestamp without an offset as UTC.
    last_updated = df.filter(col('"_id"') == 1).select('"last_updated"').collect()[0][0]
    assert last_updated.astimezone(datetime.timezone.utc) == datetime.datetime(
        2015, 1, 1, tzinfo=datetime.timezone.utc
    )


def test_read_with_schema(session):
    schema = StructType(
        [
            StructField("_id", StringType()),
            StructField("Title", StringType()),
            StructField("price", DecimalType(10, 2)),
            StructField("extra", StringType()),
        ]
    )
    df = spark_xml(session, "book").schema(schema).xml(f"@{stage}/books/books.xml")
    assert df.columns == ['"_id"', '"Title"', '"price"', '"extra"']
    rows = df.sort('"_id"').limit(2).collect()
    # XML names match the schema case-sensitively, as in Spark.
    assert rows == [
        Row(_id="bk101", Title=None, price=Decimal("44.95"), extra=None),
        Row(_id="bk102", Title=None, price=Decimal("5.95"), extra=None),
    ]


def test_read_names_that_differ_by_case(session):
    df = spark_xml(session, "row").xml(f"@{stage}/case/case.xml")
    assert df.columns == ["A", "_ID", '"_id"', '"a"']
    assert df.sort('"_id"').collect() == [
        Row(A="X", _ID="one", _id=1, a="x"),
        Row(A="Y", _ID="two", _id=2, a="y"),
    ]


def test_read_modes(session):
    path = f"@{stage}/malformed_record/"
    permissive = spark_xml(session, "record").xml(path)
    assert permissive.columns == ['"_corrupt_record"', '"email"', '"id"', '"name"']
    rows = permissive.sort('"id"').collect()
    assert len(rows) == 2 and rows[0]["id"] is None and "Jane Doe" in rows[0][0]
    dropped = spark_xml(session, "record", mode="DROPMALFORMED").xml(path)
    assert dropped.select('"id"', '"name"').collect() == [Row(id=41, name="Joe Biden")]
    with pytest.raises(SnowparkSQLException, match="(?i)malformed"):
        spark_xml(session, "record", mode="FAILFAST").xml(path).collect()


def test_read_xsd_validation(session):
    df = spark_xml(
        session,
        "book",
        rowValidationXSDPath=f"@{stage}/books/books.xsd",
        mode="DROPMALFORMED",
    ).xml(f"@{stage}/books/books.xml")
    # Only bk101 has the author books.xsd allows.
    assert df.select('"_id"').collect() == [Row(_id="bk101")]


def test_read_errors(session):
    with pytest.raises(ValueError, match="requires the rowTag option"):
        session.read.option("engine", "spark").xml(f"@{stage}/books/books.xml")
    with pytest.raises(FileNotFoundError):
        spark_xml(session, "book").xml(f"@{stage}/missing.xml")
    with pytest.raises(ValueError, match="Found no XML records with rowTag 'nothing'"):
        spark_xml(session, "nothing").xml(f"@{stage}/books/books.xml")


def test_cache_result(session):
    df = spark_xml(session, "book", cacheResult=True).xml(f"@{stage}/books/books.xml")
    assert "STAGE_FILE_READER" not in df.queries["queries"][-1]
    assert df.count() == 12


def files_in(session, path):
    return sorted(
        row[0].rsplit("/", 1)[1] for row in session.sql(f"ls {path}").collect()
    )


def test_write_round_trip(session):
    books = spark_xml(session, "book").xml(f"@{stage}/books/books.xml")
    out = f"@{stage}/write_round_trip"
    result = (
        books.write.mode("overwrite")
        .option("rowTag", "book")
        .option("rootTag", "catalog")
        .xml(out)
    )
    assert result[0].rows_unloaded == 12
    assert all(
        name.startswith("part-") and name.endswith(".xml")
        for name in files_in(session, out + "/")
    )
    back = spark_xml(session, "book").xml(out)
    assert back.schema == books.schema
    assert back.sort('"_id"').collect() == books.sort('"_id"').collect()

    # The save mode decides what happens to the files already there, as in Spark.
    with pytest.raises(SnowparkSQLException, match="Files already existing"):
        books.write.mode("errorifexists").option("rowTag", "book").xml(out)
    books.write.mode("append").format("xml").option("rowTag", "book").save(out)
    assert spark_xml(session, "book").xml(out).count() == 24
    assert books.write.mode("ignore").xml(out)[0].rows_unloaded == 0
    books.write.mode("errorifexists").option("rowTag", "book").xml(out, overwrite=True)
    assert spark_xml(session, "book").xml(out).count() == 12


def test_write_nested_round_trip(session):
    items = spark_xml(session, "item").xml(f"@{stage}/xml_infer_types/")
    out = f"@{stage}/write_nested/"
    items.write.mode("overwrite").option("rowTag", "item").xml(out)
    back = spark_xml(session, "item").xml(out)
    assert back.schema == items.schema
    assert back.sort('"_id"').collect() == items.sort('"_id"').collect()


def test_write_options(session):
    df = session.create_dataframe(
        [[i, f"name {i}", None] for i in range(10)], schema=["ID", "NAME", "NOTE"]
    ).select("ID", "NAME", col("NOTE").cast(StringType()).alias("NOTE"))
    out = f"@{stage}/write_options/"
    df.write.mode("overwrite").options(
        rowTag="r", nullValue="null", compression="gzip", maxRecordsPerFile=4
    ).xml(out)
    files = files_in(session, out)
    assert len(files) == 3 and all(name.endswith(".xml.gz") for name in files)
    back = spark_xml(session, "r", nullValue="null").xml(out)
    assert back.columns == ["ID", "NAME", "NOTE"]
    assert back.sort("ID").collect() == df.sort("ID").collect()


def test_write_unsupported_types(session):
    df = session.create_dataframe([['{"x": 1}']], schema=["A"]).select(
        parse_json("A").alias("V")
    )
    with pytest.raises(ValueError, match="Column V has type VariantType"):
        df.write.xml(f"@{stage}/unsupported/")
    df = session.sql("select '2020-01-01 10:00:00'::timestamp_ntz as TS")
    with pytest.raises(ValueError, match="Cast it to TIMESTAMP_LTZ"):
        df.write.xml(f"@{stage}/unsupported/")
    assert files_in(session, f"@{stage}/unsupported/") == []
    with pytest.raises(ValueError, match="'header' is not supported"):
        df.write.format("xml").save(f"@{stage}/unsupported/", header=True)
    with pytest.raises(ValueError, match="'SINGLE' is not supported"):
        df.write.xml(f"@{stage}/unsupported/", single=True)


@pytest.mark.udf
def test_reads_the_records_of_the_default_reader(session):
    path = f"@{stage}/books/books.xml"
    # Without cacheResult, which fails before xml() adds the AST when the AST is enabled.
    default = (
        session.read.option("rowTag", "book").option("cacheResult", False).xml(path)
    )
    spark = spark_xml(session, "book").xml(path)
    assert sorted(r[0] for r in spark.select('"_id"').collect()) == sorted(
        json.loads(r[0]) for r in default.select("'_id'").collect()
    )
