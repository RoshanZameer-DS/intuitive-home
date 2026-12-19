from datetime import date

import numpy as np
import pandas as pd

from intuitive_home import lake, memory, privacy, simulate

SALT = "salt"


def test_k_anonymity_generalisation_reaches_k():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"home_key": range(60), "kw": rng.uniform(0.3, 2.5, 60).round(2), "temp": rng.uniform(21, 30, 60).round(2)})
    assert privacy.k_anonymity(df, ["kw", "temp"]) == 1
    steps = {"kw": [lambda v: round(v, 1), lambda v: float(round(v)), lambda v: v // 2 * 2],
             "temp": [lambda v: round(v, 1), lambda v: float(round(v)), lambda v: v // 3 * 3]}
    out, k, levels, suppressed = privacy.generalise_to_k(df, steps, 5)
    assert k >= 5 and sum(levels.values()) > 0 and len(out) + suppressed == len(df)


def test_laplace_mean_is_unbiased_and_noisier_at_low_epsilon():
    rng = np.random.default_rng(1)
    v = rng.uniform(0, 3, 200)
    lo_eps = [privacy.laplace_mean(v, 0, 3, 0.1, rng) for _ in range(2000)]
    hi_eps = [privacy.laplace_mean(v, 0, 3, 5.0, rng) for _ in range(2000)]
    assert abs(np.mean(hi_eps) - v.mean()) < 0.01 and np.std(lo_eps) > 5 * np.std(hi_eps)


def test_erase_leaves_no_trace_anywhere(tmp_path):
    lake_dir = tmp_path / "lake"
    lake.to_bronze(list(simulate.simulate(3, date(2026, 6, 1), 10)), lake_dir / "bronze")
    lake.build_silver(lake_dir / "bronze", lake_dir / "silver", SALT)
    lake.build_gold(lake_dir / "silver", lake_dir / "gold")
    gold = pd.read_parquet(lake_dir / "gold" / "hourly_features.parquet")
    store = memory.VectorStore()
    memory.build_memory(gold, store)
    key = lake.pseudonym("home_00001", SALT)
    assert store.count_home(key) > 0
    res = privacy.erase_home("home_00001", SALT, lake_dir, store)
    assert all(v > 0 for v in res.values())
    q = lambda layer, col, v: lake.query(f"SELECT count(*) AS n FROM read_parquet('{{p}}/**/*.parquet') WHERE {col} = '{v}'", p=lake_dir / layer).n[0]
    assert q("bronze", "home_id", "home_00001") == 0 and q("silver", "home_key", key) == 0 and q("gold", "home_key", key) == 0
    assert store.count_home(key) == 0
    assert q("bronze", "home_id", "home_00000") > 0  # other homes untouched
    assert privacy.erase_home("home_00001", SALT, lake_dir, store) == {"bronze": 0, "silver": 0, "gold": 0, "vector_chunks": 0}


def test_retention_drops_only_old_partitions(tmp_path):
    lake.to_bronze(list(simulate.simulate(1, date(2026, 6, 1), 10)), tmp_path / "bronze")
    r = privacy.apply_retention(tmp_path, date(2026, 6, 20), bronze_days=15)
    assert r["bronze"] == 4 and len(list((tmp_path / "bronze").glob("dt=*"))) == 6  # 1-4 Jun gone, 5-10 Jun kept
