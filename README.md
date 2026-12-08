# Data Science DSC499 Term Project

# Weather Classification and Prediction Project
Final project for DSC499 Big Data course. A project that incorporates collecting 'big' data, developing a data pipeline, and an ML classification model.

## Usage
### Docker
Start docker containers.  
```
docker compose up -d --scale datanode=4
```
Each scaled DataNode gets its own Docker-managed storage volume.

### NiFi to HDFS
The custom NiFi image includes the Hadoop extension that provides `PutHDFS`. The
`hadoop-conf` directory is mounted read-only in NiFi at `/opt/nifi/hadoop-conf`.
In the NiFi `PutHDFS` processor, set **Hadoop Configuration Resources** to:

```
/opt/nifi/hadoop-conf/core-site.xml,/opt/nifi/hadoop-conf/hdfs-site.xml
```

Set the processor's **Directory** to the HDFS destination, for example `/weather/raw`.
Build and recreate NiFi after changing its image or mount with:

```
docker compose up -d --build --force-recreate nifi
```

### Process weather data with Spark
The combined stream watches all three HDFS input directories and writes
normalized Parquet records to separate output and checkpoint paths. It uses
the existing Spark worker and starts up to 100 input files per micro-batch.
Files present on startup are processed as well as new files; each input must
be written as a new file because changes to an already processed file are not
picked up.

```
docker compose exec -d spark sh -c "/opt/spark/bin/spark-submit --master spark://spark:7077 /opt/spark-apps/process_weather_streams.py > /tmp/weather-streams.log 2>&1"
```

Follow its logs with `docker compose exec spark tail -f /tmp/weather-streams.log`.

The streams read `/weathergov`, `/openmeteo`, and `/openweather`. Their
respective Parquet outputs are `/user/spark/weathergov_stream`,
`/user/spark/openmeteo_stream_filetime`, and
`/user/spark/openweather_stream_filetime`. Open-Meteo and OpenWeather use
the timestamp suffix in each filename as the `timestamp` column and keep the
API timestamp separately. Filenames without a parseable timestamp fall back to
the API timestamp. The corresponding checkpoints are under `/user/spark` with
names `weathergov_checkpoint`, `openmeteo_checkpoint_filetime`, and
`openweather_checkpoint_filetime`. The earlier Open-Meteo and OpenWeather
outputs are left unchanged.

### Train a classifier using Open-Meteo and OpenWeather
One Spark ML pipeline combines the Open-Meteo and OpenWeather Parquet outputs.
It predicts a precipitation yes/no label using temperature, wind speed,
humidity, and source. Temperature and wind are normalized to Celsius and
meters per second. The labels are Open-Meteo precipitation above zero and
OpenWeather rain, drizzle, thunderstorm, or snow condition codes.

The current weather.gov Parquet data contains alert/keepalive records without
usable weather measurements, so it is intentionally excluded from training.
The pipeline removes exact duplicate records and measurements outside broad
physical ranges (-90 to 60 C, 0 to 120 m/s, and 0 to 100% humidity); missing
humidity is imputed with the training data mean. It makes a chronological
80/20 train/test split within each usable source, then runs three expanding-
window temporal cross-validation folds within the training period. It reports
mean cross-validation metrics and final test accuracy, precision, recall,
positive-class and weighted F1, probability RMSE, ROC AUC, and confusion
counts, then saves the model and metrics to HDFS. After training, CSV metric
tables and SVG confusion-matrix and ROC-curve graphs are written to
`data/model-evaluation/` on the host. The reported RMSE is calculated from
predicted precipitation probabilities and binary labels.

Run it from the existing Spark container:

```
docker compose exec spark /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 512m /opt/spark-apps/train_weather_classifier.py
```

To regenerate the test metrics and graphs from the saved model without
retraining:

```
docker compose exec spark /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 512m /opt/spark-apps/train_weather_classifier.py --evaluate-saved-model
```

Metrics are saved as JSON at
`/user/spark/weather_classifier_results`. View them with:

```
docker exec namenode sh -c "hdfs dfs -cat /user/spark/weather_classifier_results/part-*.json"
```

The combined model is saved to `/user/spark/openmeteo_openweather_model`.
The final Spark model-fit time is included in the CSV and JSON metrics. A
Spark-vs-scikit-learn benchmark is not included: scikit-learn is not installed,
and the documented run uses Spark `local[2]`, not a distributed cluster, so a
local timing comparison would not demonstrate distributed scalability.

### Exported HDFS snapshot
An export of the current HDFS outputs is included in `data/hdfs-export/`:
the `weathergov_stream`, `openmeteo_stream_filetime`, and
`openweather_stream_filetime` directories are Spark Parquet tables. The folder
also contains the saved classifier model and JSON training metrics. The
streaming checkpoints are not included; use the HDFS paths above to continue
the live streams.

Read a local exported table from PySpark (the project `data` directory is
mounted into the Spark container at `/data`):

```
docker compose exec spark /opt/spark/bin/pyspark --master "local[2]"
```

Then, at the PySpark prompt:

```python
df = spark.read.parquet("/data/hdfs-export/openmeteo_stream_filetime")
df.count()
df.printSchema()
df.show(5, truncate=False)
```

To check the exported training metrics in PowerShell:

```
Get-Content .\data\hdfs-export\weather_classifier_results\part-*.json
```
