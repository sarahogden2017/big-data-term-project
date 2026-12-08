import json
import sys

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, explode, input_file_name, udf
from pyspark.sql.types import (
    ArrayType,
    BooleanType,
    DoubleType,
    StringType,
    StructField,
    StructType,
)


DEFAULT_INPUT = "hdfs://namenode:9000/weathergov"
DEFAULT_OUTPUT = "hdfs://namenode:9000/user/spark/weathergov_stream"
DEFAULT_CHECKPOINT = "hdfs://namenode:9000/user/spark/weathergov_checkpoint"

WEATHER_SCHEMA = StructType(
    [
        StructField("record_type", StringType(), True),
        StructField("station_id", StringType(), True),
        StructField("timestamp", StringType(), True),
        StructField("period_name", StringType(), True),
        StructField("start_time", StringType(), True),
        StructField("end_time", StringType(), True),
        StructField("is_daytime", BooleanType(), True),
        StructField("temperature", DoubleType(), True),
        StructField("temperature_unit", StringType(), True),
        StructField("temperature_trend", StringType(), True),
        StructField("wind_speed", StringType(), True),
        StructField("wind_speed_unit", StringType(), True),
        StructField("wind_direction", StringType(), True),
        StructField("wind_direction_unit", StringType(), True),
        StructField("precipitation_probability", DoubleType(), True),
        StructField("short_forecast", StringType(), True),
        StructField("detailed_forecast", StringType(), True),
        StructField("text_description", StringType(), True),
        StructField("latitude", DoubleType(), True),
        StructField("longitude", DoubleType(), True),
    ]
)


def _number(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _measurement_value(value):
    if isinstance(value, dict):
        return value.get("value"), value.get("unitCode")
    return value, None


def _features(document):
    if isinstance(document, list):
        return document
    if not isinstance(document, dict):
        raise ValueError("Expected a JSON object or array")
    if document.get("type") == "FeatureCollection":
        features = document.get("features")
        if not isinstance(features, list):
            raise ValueError("FeatureCollection must contain a features array")
        return features
    return [document]


def _normalize_feature(feature):
    if not isinstance(feature, dict):
        raise ValueError("Weather feature must be a JSON object")

    properties = feature.get("properties") or {}
    if not isinstance(properties, dict):
        raise ValueError("Weather feature properties must be a JSON object")

    coordinates = (feature.get("geometry") or {}).get("coordinates") or []
    longitude = _number(coordinates[0]) if len(coordinates) > 0 else None
    latitude = _number(coordinates[1]) if len(coordinates) > 1 else None
    temperature_value, temperature_unit = _measurement_value(
        properties.get("temperature")
    )
    periods = properties.get("periods")

    if isinstance(periods, list) and periods:
        records = []
        for period in periods:
            if not isinstance(period, dict):
                raise ValueError("Forecast period must be a JSON object")
            period_temperature = period.get("temperature")
            probability, _ = _measurement_value(
                period.get("probabilityOfPrecipitation")
            )
            wind_speed, wind_speed_unit = _measurement_value(
                period.get("windSpeed")
            )
            wind_direction, wind_direction_unit = _measurement_value(
                period.get("windDirection")
            )
            records.append(
                {
                    "record_type": "forecast_period",
                    "station_id": properties.get("stationIdentifier"),
                    "timestamp": properties.get("timestamp"),
                    "period_name": period.get("name"),
                    "start_time": period.get("startTime"),
                    "end_time": period.get("endTime"),
                    "is_daytime": period.get("isDaytime"),
                    "temperature": _number(period_temperature),
                    "temperature_unit": period.get("temperatureUnit"),
                    "temperature_trend": period.get("temperatureTrend"),
                    "wind_speed": (
                        str(wind_speed) if wind_speed is not None else None
                    ),
                    "wind_speed_unit": wind_speed_unit,
                    "wind_direction": (
                        str(wind_direction) if wind_direction is not None else None
                    ),
                    "wind_direction_unit": wind_direction_unit,
                    "precipitation_probability": _number(probability),
                    "short_forecast": period.get("shortForecast"),
                    "detailed_forecast": period.get("detailedForecast"),
                    "text_description": None,
                    "latitude": latitude,
                    "longitude": longitude,
                }
            )
        return records

    wind_speed, wind_speed_unit = _measurement_value(properties.get("windSpeed"))
    wind_direction, wind_direction_unit = _measurement_value(
        properties.get("windDirection")
    )
    return [
        {
            "record_type": (
                "observation"
                if properties.get("timestamp") or temperature_value is not None
                else "weather"
            ),
            "station_id": properties.get("stationIdentifier"),
            "timestamp": properties.get("timestamp"),
            "period_name": None,
            "start_time": None,
            "end_time": None,
            "is_daytime": None,
            "temperature": _number(temperature_value),
            "temperature_unit": temperature_unit,
            "temperature_trend": None,
            "wind_speed": (
                str(wind_speed) if wind_speed is not None else None
            ),
            "wind_speed_unit": wind_speed_unit,
            "wind_direction": (
                str(wind_direction) if wind_direction is not None else None
            ),
            "wind_direction_unit": wind_direction_unit,
            "precipitation_probability": None,
            "short_forecast": None,
            "detailed_forecast": None,
            "text_description": properties.get("textDescription"),
            "latitude": latitude,
            "longitude": longitude,
        }
    ]


def _normalize_document(contents, source_file):
    if not contents or not contents.strip():
        return []

    try:
        documents = [json.loads(contents)]
    except json.JSONDecodeError:
        documents = []
        for line_number, line in enumerate(contents.splitlines(), start=1):
            if line.strip():
                try:
                    documents.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(
                        "Invalid JSON in {} at line {}: {}".format(
                            source_file, line_number, error
                        )
                    )

    records = []
    for document in documents:
        for feature in _features(document):
            records.extend(_normalize_feature(feature))
    return records


normalize_documents = udf(
    _normalize_document, ArrayType(WEATHER_SCHEMA, containsNull=False)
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
            "Usage: process_weathergov.py "
            "[hdfs_input_path] [hdfs_output_path] [hdfs_checkpoint_path]"
        )

    input_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT
    output_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT
    checkpoint_path = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_CHECKPOINT

    spark = SparkSession.builder.appName("ProcessWeatherGovStream").getOrCreate()
    try:
        start_stream(spark, input_path, output_path, checkpoint_path).awaitTermination()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
