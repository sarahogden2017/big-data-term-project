import os

from pyspark.sql import SparkSession

import process_openmeteo
import process_openweather
import process_weathergov


def main():
    spark = SparkSession.builder.appName("ProcessWeatherStreams").getOrCreate()
    app_directory = os.path.dirname(os.path.abspath(__file__))
    modules = (
        ("process_weathergov.py", process_weathergov.start_stream),
        ("process_openmeteo.py", process_openmeteo.start_stream),
        ("process_openweather.py", process_openweather.start_stream),
    )

    try:
        for module_file, start_stream in modules:
            spark.sparkContext.addPyFile(
                os.path.join(app_directory, module_file)
            )
            start_stream(spark)
        spark.streams.awaitAnyTermination()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
