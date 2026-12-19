"""Privacy tooling: k-anonymity for releases, Laplace noise for aggregates, right-to-erase, retention."""
import datetime as dt
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .lake import pseudonym


def k_anonymity(df, quasi):
    """Smallest group of rows sharing the same quasi-identifier values (a release is k-anonymous if this >= k)."""
    return int(df.groupby(quasi).size().min())


def generalise_to_k(df, quasi_steps, k):
    """Coarsen quasi-identifiers (most distinctive column first) until k holds; if the levels run out, suppress
    the rows in groups still smaller than k. quasi_steps: {column: [fn_level1, fn_level2, ...]}.
    Returns (released_df, k_reached, levels_used, rows_suppressed); k_reached >= k whenever any rows remain.
    """
    out, levels = df.copy(), {c: 0 for c in quasi_steps}
    quasi = list(quasi_steps)
    while k_anonymity(out, quasi) < k:
        movable = [c for c in quasi if levels[c] < len(quasi_steps[c])]
        if not movable:
            break
        c = max(movable, key=lambda c: out[c].nunique())
        out[c] = df[c].map(quasi_steps[c][levels[c]])
        levels[c] += 1
    suppressed = 0
    if k_anonymity(out, quasi) < k:
        size = out.groupby(quasi)[quasi[0]].transform("size")
        suppressed = int((size < k).sum())
        out = out[size >= k]
    return out, (k_anonymity(out, quasi) if len(out) else 0), levels, suppressed


def laplace_mean(values, lo, hi, epsilon, rng):
    """epsilon-differentially-private mean of values clipped to [lo, hi] (sensitivity (hi-lo)/n)."""
    v = np.clip(np.asarray(values, dtype=float), lo, hi)
    return float(v.mean() + rng.laplace(0, (hi - lo) / len(v) / epsilon))


def _rewrite(path, home_col, value):
    """Remove one subject's rows from a Parquet file; delete the file if nothing is left. Returns rows removed."""
    con = duckdb.connect()
    p = Path(path).as_posix()
    total = con.execute(f"SELECT count(*) FROM read_parquet('{p}')").fetchone()[0]
    keep = con.execute(f"SELECT count(*) FROM read_parquet('{p}') WHERE {home_col} <> ?", [value]).fetchone()[0]
    if keep == total:
        return 0
    if keep == 0:
        Path(path).unlink()
    else:
        tmp = Path(path).with_suffix(".tmp")
        con.execute(f"COPY (SELECT * FROM read_parquet('{p}') WHERE {home_col} <> ?) TO '{tmp.as_posix()}' (FORMAT parquet)", [value])
        tmp.replace(path)
    return total - keep


def erase_home(home_id, salt, lake_dir, store=None):
    """Right to erasure: remove a home from bronze (raw id), silver, gold (pseudonym) and the vector store.

    Returns rows removed per layer. Re-runs are safe. Backups and exports outside the lake are the caller's duty.
    """
    key = pseudonym(home_id, salt)
    res = {"bronze": 0, "silver": 0, "gold": 0, "vector_chunks": 0}
    for layer, col, val in (("bronze", "home_id", home_id), ("silver", "home_key", key), ("gold", "home_key", key)):
        for f in (Path(lake_dir) / layer).rglob("*.parquet"):
            res[layer] += _rewrite(f, col, val)
    if store is not None:
        res["vector_chunks"] = store.delete_home(key)
    return res


def apply_retention(lake_dir, today, bronze_days=30, silver_days=365):
    """Drop whole day partitions older than the window. Raw (identifiable) data is kept shortest. Returns dirs removed."""
    removed = {"bronze": 0, "silver": 0}
    for layer, days in (("bronze", bronze_days), ("silver", silver_days)):
        for d in (Path(lake_dir) / layer).glob("dt=*"):
            if dt.date.fromisoformat(d.name[3:]) < today - dt.timedelta(days=days):
                shutil.rmtree(d)
                removed[layer] += 1
    return removed


def home_profiles(gold):
    """One row per home with quasi-identifiers a data buyer could link: typical energy, temperature, return hour."""
    g = gold.groupby("home_key").agg(avg_kw=("kw_mean", "mean"), avg_temp=("temp_mean", "mean")).round(2)
    return g.reset_index()
