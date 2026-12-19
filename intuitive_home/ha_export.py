"""Load a Home Assistant history export (CSV: entity_id,state,last_changed) into bronze."""
import pandas as pd

from .lake import to_bronze


def load_ha_export(csv_path, home_id, bronze_dir):
    df = pd.read_csv(csv_path, dtype=str)
    missing = {"entity_id", "state", "last_changed"} - set(df.columns)
    if missing:
        raise ValueError(f"not a Home Assistant history export, missing columns: {sorted(missing)}")
    ts = pd.to_datetime(df["last_changed"], utc=True, errors="coerce")
    df = df[ts.notna()].copy()
    ts = ts[ts.notna()]
    num = pd.to_numeric(df["state"], errors="coerce")
    events = [
        {"ts": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "home_id": home_id, "entity_id": e,
         "domain": e.split(".")[0], "state": None if pd.notna(v) else s, "value": None if pd.isna(v) else float(v),
         "source": "ha_export"}
        for t, e, s, v in zip(ts, df["entity_id"], df["state"], num)
    ]
    return to_bronze(events, bronze_dir)
