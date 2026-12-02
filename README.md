# Data Science DSC499 Term Project

# Weather Classification and Prediction Project
Final project for DSC499 Big Data course. A project that incorporates collecting 'big' data, developing a data pipeline, and an ML classification model.

## Usage
### Docker
Start docker containers.  
```
docker compose up -d --scale datanode=4
```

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
