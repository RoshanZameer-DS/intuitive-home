"""Spark version of the gold-layer ETL (same features as lake.build_gold, proven equal by a test).

shortcut: Spark's Hadoop file layer needs winutils on Windows, so Parquet I/O goes through Arrow/pandas and
Spark does the transforms; on Linux/cluster read and write Parquet with spark.read/write directly.
"""
from pyspark.sql import SparkSession

SQL = """
WITH hourly AS (
  SELECT home_key, date_trunc('hour', ts) AS hour,
    avg(CASE WHEN entity_id = 'sensor.indoor_temp' THEN value END) AS temp_mean,
    max(CASE WHEN entity_id = 'sensor.indoor_temp' THEN value END) AS temp_max,
    avg(CASE WHEN entity_id = 'sensor.energy_kw' THEN value END) AS kw_mean,
    max(CASE WHEN entity_id = 'sensor.energy_kw' THEN value END) AS kw_max,
    count(CASE WHEN entity_id = 'binary_sensor.motion_living' AND state = 'on' THEN 1 END) AS motion_on_events,
    count(CASE WHEN entity_id = 'binary_sensor.front_door' AND state = 'on' THEN 1 END) AS door_opens,
    count(CASE WHEN entity_id = 'vacuum.robot' THEN 1 END) AS vacuum_events,
    count(*) AS events
  FROM silver GROUP BY home_key, date_trunc('hour', ts)),
timeline AS (  -- person changes (kind 0) sort before hour rows (kind 1) at equal ts, like an as-of join
  SELECT home_key, ts, 0 AS kind, state FROM silver WHERE entity_id = 'person.resident'
  UNION ALL SELECT home_key, hour AS ts, 1 AS kind, CAST(NULL AS STRING) FROM hourly),
carried AS (
  SELECT home_key, ts AS hour, kind,
    last(state, true) OVER (PARTITION BY home_key ORDER BY ts, kind ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS st
  FROM timeline)
SELECT h.*, coalesce(c.st = 'home', false) AS present, hour(h.hour) AS hod, dayofweek(h.hour) - 1 AS dow
FROM hourly h JOIN carried c ON c.home_key = h.home_key AND c.hour = h.hour AND c.kind = 1
"""


def spark_session(cores="*"):
    return (SparkSession.builder.master(f"local[{cores}]").appName("intuitive-home")
            .config("spark.ui.enabled", "false").config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .config("spark.sql.shuffle.partitions", "8").getOrCreate())


def gold_spark(silver_pdf, spark):
    """silver_pdf: pandas frame of the silver layer. Returns the gold feature frame (pandas)."""
    spark.createDataFrame(silver_pdf).createOrReplaceTempView("silver")
    return spark.sql(SQL).toPandas().sort_values(["home_key", "hour"]).reset_index(drop=True)
