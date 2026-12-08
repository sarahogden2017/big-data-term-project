import json
import sys
from datetime import datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, explode, input_file_name, udf
from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)


DEFAULT_INPUT = "hdfs://namenode:9000/openmeteo"
DEFAULT_OUTPUT = "hdfs://namenode:9000/user/spark/openmeteo_stream_filetime"
DEFAULT_CHECKPOINT = (
    "hdfs://namenode:9000/user/spark/openmeteo_checkpoint_filetime"
)

RECORD_SCHEMA = StructType(
    [
        StructField("timestamp", StringType(), True),
        StructField("timestamp_epoch_ms", LongType(), True),
        StructField("timestamp_source", StringType(), True),
        StructField("source_time", StringType(), True),
        StructField("latitude", DoubleType(), True),
        StructField("longitude", DoubleType(), True),
        StructField("elevation_m", DoubleType(), True),
        StructField("timezone", StringType(), True),
        StructField("utc_offset_seconds", IntegerType(), True),
        StructField("generation_time_ms", DoubleType(), True),
        StructField("temperature_2m", DoubleType(), True),
        StructField("temperature_2m_unit", StringType(), True),
        StructField("relative_humidity_2m", DoubleType(), True),
        StructField("relative_humidity_2m_unit", StringType(), True),
        StructField("precipitation", DoubleType(), True),
        StructField("precipitation_unit", StringType(), True),
        StructField("wind_speed_10m", DoubleType(), True),
        StructField("wind_speed_10m_unit", StringType(), True),
        StructField("weather_code", IntegerType(), True),
        StructField("weather_code_unit", StringType(), True),
    ]
)


def _number(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _integer(value):
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _series_value(series, name, index):
    values = series.get(name)
    if isinstance(values, list) and index < len(values):
        return values[index]
    return None


def _file_timestamp(source_file):
    filename = source_file.rsplit("/", 1)[-1]
    timestamp_token = filename.rsplit(".", 1)[0].rsplit("_", 1)[-1]
    if not timestamp_token.isdigit():
        return None, None

    if len(timestamp_token) == 13:
        timestamp_epoch_ms = int(timestamp_token)
    elif len(timestamp_token) == 10:
        timestamp_epoch_ms = int(timestamp_token) * 1000
    else:
        return None, None

    try:
        timestamp = datetime.fromtimestamp(
            timestamp_epoch_ms / 1000, timezone.utc
        ).isoformat(timespec="milliseconds")
    except (OverflowError, OSError, ValueError) as error:
        raise ValueError(
            "Invalid timestamp in Open-Meteo file name {}".format(source_file)
        ) from error
    return timestamp_epoch_ms, timestamp


def _normalize_document(contents, source_file):
    if not contents or not contents.strip():
        return []

    try:
        document = json.loads(contents)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Invalid Open-Meteo JSON in {}: {}".format(source_file, error)
        ) from error

    if not isinstance(document, dict):
        raise ValueError("Expected an Open-Meteo JSON object in {}".format(source_file))

    series = document.get("minutely_15")
    if not isinstance(series, dict):
        raise ValueError(
            "Missing minutely_15 data in Open-Meteo file {}".format(source_file)
        )

    times = series.get("time")
    if not isinstance(times, list):
        raise ValueError(
            "Missing minutely_15.time array in Open-Meteo file {}".format(source_file)
        )

    units = document.get("minutely_15_units") or {}
    timestamp_epoch_ms, filename_timestamp = _file_timestamp(source_file)
    records = []
    for index, observed_at in enumerate(times):
        records.append(
            {
                "timestamp": filename_timestamp or observed_at,
                "timestamp_epoch_ms": timestamp_epoch_ms,
                "timestamp_source": (
                    "filename" if filename_timestamp is not None else "payload"
                ),
                "source_time": observed_at,
                "latitude": _number(document.get("latitude")),
                "longitude": _number(document.get("longitude")),
                "elevation_m": _number(document.get("elevation")),
                "timezone": document.get("timezone"),
                "utc_offset_seconds": _integer(
                    document.get("utc_offset_seconds")
                ),
                "generation_time_ms": _number(
                    document.get("generationtime_ms")
                ),
                "temperature_2m": _number(
                    _series_value(series, "temperature_2m", index)
                ),
                "temperature_2m_unit": units.get("temperature_2m"),
                "relative_humidity_2m": _number(
                    _series_value(series, "relative_humidity_2m", index)
                ),
                "relative_humidity_2m_unit": units.get("relative_humidity_2m"),
                "precipitation": _number(
                    _series_value(series, "precipitation", index)
                ),
                "precipitation_unit": units.get("precipitation"),
                "wind_speed_10m": _number(
                    _series_value(series, "wind_speed_10m", index)
                ),
                "wind_speed_10m_unit": units.get("wind_speed_10m"),
                "weather_code": _integer(
                    _series_value(series, "weather_code", index)
                ),
                "weather_code_unit": units.get("weather_code"),
            }
        )
    return records


normalize_documents = udf(
    _normalize_document, ArrayType(RECORD_SCHEMA, containsNull=False)
)


def start_stream(
    spark,
    input_path=DEFAULT_INPUT,
    output_path=DEFAULT_OUTPUT,
    checkpoint_path=DEFAULT_CHECKPOINT,
):
    files = (
        spark.readStream.option("maxFilesPerTrigger", 100)
        .text(input_path, wholetext=True)
    )
    records = (
        files.withColumn("source_file", input_file_name())
        .withColumn(
            "weather_records",
            normalize_documents(col("value"), col("source_file")),
        )
        .select("source_file", explode(col("weather_records")).alias("record"))
        .select("source_file", "record.*")
    )
    return (
        records.writeStream.format("parquet")
        .outputMode("append")
        .option("path", output_path)
        .option("checkpointLocation", checkpoint_path)
        .start()
    )


def main():
    if len(sys.argv) > 4:
        raise SystemExit(
            "Usage: process_openmeteo.py "
            "[hdfs_input_path] [hdfs_output_path] [hdfs_checkpoint_path]"
        )

    input_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT
    output_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT
    checkpoint_path = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_CHECKPOINT

    spark = SparkSession.builder.appName("ProcessOpenMeteoStream").getOrCreate()
    try:
        start_stream(spark, input_path, output_path, checkpoint_path).awaitTermination()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
