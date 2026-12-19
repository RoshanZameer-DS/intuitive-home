from datetime import date

import pandas as pd

from intuitive_home import lake, simulate
from intuitive_home.spark_etl import gold_spark, spark_session


def test_spark_gold_equals_duckdb_gold(tmp_path):
    lake.to_bronze(list(simulate.simulate(3, date(2026, 6, 1), 3)), tmp_path / "b")
    lake.build_silver(tmp_path / "b", tmp_path / "s", "salt")
    lake.build_gold(tmp_path / "s", tmp_path / "g")
    duck = pd.read_parquet(tmp_path / "g" / "hourly_features.parquet").sort_values(["home_key", "hour"]).reset_index(drop=True)
    spark = spark_session(2)
    try:
        sp = gold_spark(pd.read_parquet(tmp_path / "s"), spark)
    finally:
        spark.stop()
    cols = list(duck.columns)
    pd.testing.assert_frame_equal(sp[cols], duck[cols], check_dtype=False, check_exact=False, rtol=1e-9)
