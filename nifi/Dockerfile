FROM apache/nifi:2.13.0

ADD https://repo.maven.apache.org/maven2/org/apache/nifi/nifi-hadoop-libraries-nar/2.13.0/nifi-hadoop-libraries-nar-2.13.0.nar /opt/nifi/nifi-current/lib/
ADD https://repo.maven.apache.org/maven2/org/apache/nifi/nifi-hadoop-nar/2.13.0/nifi-hadoop-nar-2.13.0.nar /opt/nifi/nifi-current/lib/

USER root
RUN chmod 0644 /opt/nifi/nifi-current/lib/nifi-hadoop-*-2.13.0.nar
USER nifi
