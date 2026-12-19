"""Data lake on Parquet + DuckDB: bronze (raw) -> silver (clean, pseudonymised) -> gold (hourly features)."""
import hashlib
import shutil
import uuid
from pathlib import Path

import duckdb
import pandas as pd

from .simulate import EVENT_COLS

# Plausible physical ranges; rows outside them are sensor faults, dropped in silver and counted.
TEMP_RANGE = (-10, 60)
KW_RANGE = (0, 30)


def _con():
    return duckdb.connect()


def _write_partitioned(con, query, out_dir, params=()):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY ({query}) TO '{Path(out_dir).as_posix()}' "
        f"(FORMAT parquet, PARTITION_BY (dt), OVERWRITE_OR_IGNORE, FILENAME_PATTERN 'b_{uuid.uuid4().hex}_{{i}}')",
        list(params),
    )


def to_bronze(events, bronze_dir):
    """Append raw events as-is (at-least-once: duplicates are allowed here, removed in silver)."""
    df = pd.DataFrame(events, columns=EVENT_COLS)
    if df.empty:
        return 0
    con = _con()
    con.register("ev", df)
    _write_partitioned(con, "SELECT *, left(ts, 10) AS dt FROM ev", bronze_dir)
    return len(df)


def pseudonym(home_id, salt):
    """Stable salted hash; the salt lives outside the lake so the mapping cannot be rebuilt from data alone."""
    return hashlib.sha256(f"{salt}:{home_id}".encode()).hexdigest()[:12]


def build_silver(bronze_dir, silver_dir, salt):
    """Dedupe, type, range-check and pseudonymise. Returns counts for the data-quality report."""
    shutil.rmtree(silver_dir, ignore_errors=True)  # silver is derived: rebuild in full so re-runs never stack copies
    con = _con()
    con.create_function("pseudo", lambda h: pseudonym(h, salt), [str], str)
    con.execute(
        f"CREATE VIEW raw AS SELECT * EXCLUDE dt FROM read_parquet('{Path(bronze_dir).as_posix()}/**/*.parquet', hive_partitioning=true)"
    )
    n_raw = con.execute("SELECT count(*) FROM raw").fetchone()[0]
    con.execute(f"""
        CREATE VIEW clean AS
        SELECT DISTINCT ON (home_id, entity_id, ts) *
        FROM raw WHERE ts IS NOT NULL AND home_id IS NOT NULL AND entity_id IS NOT NULL
        ORDER BY home_id, entity_id, ts""")
    con.execute(f"""
        CREATE VIEW valid AS SELECT * FROM clean WHERE
          (entity_id <> 'sensor.indoor_temp' OR value BETWEEN {TEMP_RANGE[0]} AND {TEMP_RANGE[1]})
          AND (entity_id <> 'sensor.energy_kw' OR value BETWEEN {KW_RANGE[0]} AND {KW_RANGE[1]})
          AND (value IS NOT NULL OR state IS NOT NULL)""")
    n_clean = con.execute("SELECT count(*) FROM clean").fetchone()[0]
    n_valid = con.execute("SELECT count(*) FROM valid").fetchone()[0]
    _write_partitioned(
        con,
        "SELECT CAST(ts AS TIMESTAMP) AS ts, pseudo(home_id) AS home_key, entity_id, domain, state, value, source, "
        "left(ts, 10) AS dt FROM valid",
        silver_dir,
    )
    return {"raw": n_raw, "duplicates": n_raw - n_clean, "out_of_range": n_clean - n_valid, "silver": n_valid}


GOLD_SQL = """
SELECT home_key, date_trunc('hour', ts) AS hour,
  avg(value) FILTER (WHERE entity_id = 'sensor.indoor_temp') AS temp_mean,
  max(value) FILTER (WHERE entity_id = 'sensor.indoor_temp') AS temp_max,
  avg(value) FILTER (WHERE entity_id = 'sensor.energy_kw') AS kw_mean,
  max(value) FILTER (WHERE entity_id = 'sensor.energy_kw') AS kw_max,
  count(*) FILTER (WHERE entity_id = 'binary_sensor.motion_living' AND state = 'on') AS motion_on_events,
  count(*) FILTER (WHERE entity_id = 'binary_sensor.front_door' AND state = 'on') AS door_opens,
  count(*) FILTER (WHERE entity_id = 'vacuum.robot') AS vacuum_events,
  count(*) AS events
FROM read_parquet('{silver}/**/*.parquet', hive_partitioning=true)
GROUP BY home_key, hour
"""

# "Present" is state carried forward from the last person.resident change, so a quiet hour is not mislabelled.
PRESENCE_SQL = """
WITH hrs AS (SELECT DISTINCT home_key, date_trunc('hour', ts) AS hour
             FROM read_parquet('{silver}/**/*.parquet', hive_partitioning=true)),
chg AS (SELECT home_key, ts, state FROM read_parquet('{silver}/**/*.parquet', hive_partitioning=true)
        WHERE entity_id = 'person.resident')
SELECT h.home_key, h.hour, (c.state = 'home') AS present
FROM hrs h ASOF LEFT JOIN chg c ON h.home_key = c.home_key AND h.hour >= c.ts
"""


def build_gold(silver_dir, gold_dir):
    """Hourly feature table per home. Returns row count."""
    con = _con()
    s = Path(silver_dir).as_posix()
    con.execute(
        f"CREATE TABLE gold AS SELECT g.*, coalesce(p.present, false) AS present, "
        f"hour(g.hour) AS hod, dayofweek(g.hour) AS dow "
        f"FROM ({GOLD_SQL.format(silver=s)}) g JOIN ({PRESENCE_SQL.format(silver=s)}) p USING (home_key, hour)"
    )
    Path(gold_dir).mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY gold TO '{(Path(gold_dir) / 'hourly_features.parquet').as_posix()}' (FORMAT parquet)")
    return con.execute("SELECT count(*) FROM gold").fetchone()[0]


def query(sql, **paths):
    """Ad-hoc SQL over the lake; {silver}/{gold} placeholders are filled from paths."""
    return _con().execute(sql.format(**{k: Path(v).as_posix() for k, v in paths.items()})).df()
