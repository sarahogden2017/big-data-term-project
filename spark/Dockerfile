FROM apache/spark:3.5.1

USER root
COPY requirements.txt /tmp/spark-requirements.txt
RUN python3 -m pip install --no-cache-dir --timeout 300 -r /tmp/spark-requirements.txt \
    && rm /tmp/spark-requirements.txt
USER spark
