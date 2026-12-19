"""Scale benchmark: how ETL time grows from 10 to 10,000 homes (1 simulated day each), DuckDB vs Spark."""
import shutil
import time
from datetime import date

import pandas as pd

from . import lake, simulate
from .spark_etl import gold_spark, spark_session


def run(sizes=(10, 100, 1000, 10000), work="scale_tmp"):
    spark = spark_session()
    gold_spark(pd.DataFrame({"home_key": ["w"], "ts": pd.to_datetime(["2026-06-01"]), "entity_id": ["x"], "state": ["s"], "value": [1.0]}), spark)  # warm-up
    rows = []
    for n in sizes:
        shutil.rmtree(work, ignore_errors=True)
        t = time.perf_counter()
        ev = list(simulate.simulate(n, date(2026, 6, 1), 1))
        t_sim = time.perf_counter() - t
        t = time.perf_counter()
        lake.to_bronze(ev, f"{work}/b")
        lake.build_silver(f"{work}/b", f"{work}/s", "salt")
        lake.build_gold(f"{work}/s", f"{work}/g")
        t_duck = time.perf_counter() - t
        silver = pd.read_parquet(f"{work}/s")
        t = time.perf_counter()
        gold_spark(silver, spark)
        t_spark = time.perf_counter() - t
        rows.append({"homes": n, "events": len(ev), "simulate_s": round(t_sim, 1), "duckdb_bronze_to_gold_s": round(t_duck, 1),
                     "duckdb_events_per_s": round(len(ev) / t_duck), "spark_silver_to_gold_s": round(t_spark, 1)})
        print(rows[-1], flush=True)
    spark.stop()
    shutil.rmtree(work, ignore_errors=True)
    return rows
