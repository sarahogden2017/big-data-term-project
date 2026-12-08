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


DEFAULT_INPUT = "hdfs://namenode:9000/openweather"
DEFAULT_OUTPUT = "hdfs://namenode:9000/user/spark/openweather_stream_filetime"
DEFAULT_CHECKPOINT = (
    "hdfs://namenode:9000/user/spark/openweather_checkpoint_filetime"
)

RECORD_SCHEMA = StructType(
    [
        StructField("timestamp", StringType(), True),
        StructField("timestamp_epoch_ms", LongType(), True),
        StructField("timestamp_source", StringType(), True),
        StructField("observed_at", StringType(), True),
        StructField("timestamp_epoch", LongType(), True),
        StructField("city_name", StringType(), True),
        StructField("country_code", StringType(), True),
        StructField("latitude", DoubleType(), True),
        StructField("longitude", DoubleType(), True),
        StructField("temperature", DoubleType(), True),
        StructField("feels_like", DoubleType(), True),
        StructField("temperature_min", DoubleType(), True),
        StructField("temperature_max", DoubleType(), True),
        StructField("pressure", IntegerType(), True),
        StructField("humidity", IntegerType(), True),
        StructField("visibility_m", IntegerType(), True),
        StructField("wind_speed", DoubleType(), True),
        StructField("wind_direction_degrees", DoubleType(), True),
        StructField("wind_gust", DoubleType(), True),
        StructField("cloud_cover_percent", IntegerType(), True),
        StructField("weather_id", IntegerType(), True),
        StructField("weather_main", StringType(), True),
        StructField("weather_description", StringType(), True),
        StructField("weather_icon", StringType(), True),
        StructField("timezone_offset_seconds", IntegerType(), True),
        StructField("sunrise_epoch", LongType(), True),
        StructField("sunset_epoch", LongType(), True),
        StructField("api_status", StringType(), True),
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


def _object(document, key):
    value = document.get(key) or {}
    if not isinstance(value, dict):
        raise ValueError("OpenWeather field '{}' must be an object".format(key))
    return value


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
            "Invalid timestamp in OpenWeather file name {}".format(source_file)
        ) from error
    return timestamp_epoch_ms, timestamp


def _normalize_document(contents, source_file):
    if not contents or not contents.strip():
        return []

    try:
        document = json.loads(contents)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Invalid OpenWeather JSON in {}: {}".format(source_file, error)
        ) from error

    if not isinstance(document, dict):
        raise ValueError("Expected an OpenWeather JSON object in {}".format(source_file))

    coord = _object(document, "coord")
    main = _object(document, "main")
    wind = _object(document, "wind")
    clouds = _object(document, "clouds")
    system = _object(document, "sys")
    weather = document.get("weather") or []
    if not isinstance(weather, list):
        raise ValueError("OpenWeather field 'weather' must be an array")
    condition = weather[0] if weather else {}
    if not isinstance(condition, dict):
        raise ValueError("OpenWeather weather entry must be an object")

    timestamp = _integer(document.get("dt"))
    observed_at = None
    if timestamp is not None:
        observed_at = datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
    timestamp_epoch_ms, filename_timestamp = _file_timestamp(source_file)

    return [
        {
            "timestamp": filename_timestamp or observed_at,
            "timestamp_epoch_ms": timestamp_epoch_ms,
            "timestamp_source": (
                "filename" if filename_timestamp is not None else "payload"
            ),
            "observed_at": observed_at,
            "timestamp_epoch": timestamp,
            "city_name": document.get("name"),
            "country_code": system.get("country"),
            "latitude": _number(coord.get("lat")),
            "longitude": _number(coord.get("lon")),
            "temperature": _number(main.get("temp")),
            "feels_like": _number(main.get("feels_like")),
            "temperature_min": _number(main.get("temp_min")),
            "temperature_max": _number(main.get("temp_max")),
            "pressure": _integer(main.get("pressure")),
            "humidity": _integer(main.get("humidity")),
            "visibility_m": _integer(document.get("visibility")),
            "wind_speed": _number(wind.get("speed")),
            "wind_direction_degrees": _number(wind.get("deg")),
            "wind_gust": _number(wind.get("gust")),
            "cloud_cover_percent": _integer(clouds.get("all")),
            "weather_id": _integer(condition.get("id")),
            "weather_main": condition.get("main"),
            "weather_description": condition.get("description"),
            "weather_icon": condition.get("icon"),
            "timezone_offset_seconds": _integer(document.get("timezone")),
            "sunrise_epoch": _integer(system.get("sunrise")),
            "sunset_epoch": _integer(system.get("sunset")),
            "api_status": (
                str(document["cod"]) if document.get("cod") is not None else None
            ),
        }
    ]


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
            "Usage: process_openweather.py "
            "[hdfs_input_path] [hdfs_output_path] [hdfs_checkpoint_path]"
        )

    input_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT
    output_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT
    checkpoint_path = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_CHECKPOINT

    spark = SparkSession.builder.appName("ProcessOpenWeatherStream").getOrCreate()
    try:
        start_stream(spark, input_path, output_path, checkpoint_path).awaitTermination()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
