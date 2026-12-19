"""Build the small data files the dashboard reads (so the deployed app needs only pandas, plotly and streamlit)."""
import json
import os
import shutil
from datetime import date

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from . import ml, simulate

SALT = "demo-salt"


def build(out="dashboard_data", lake="lake_ml"):
    os.makedirs(out, exist_ok=True)
    gold = pd.read_parquet(f"{lake}/gold/hourly_features.parquet")
    labels = {k: f"Home {i + 1:02d}" for i, k in enumerate(sorted(gold.home_key.unique()))}
    flat, _, y, meta = ml.make_dataset(gold)
    tr, te = ml.time_split(meta)
    cut_test = meta.hour[te].min()
    cut_val = cut_test - pd.Timedelta(days=4)
    fit = tr & (meta.hour < cut_val - pd.Timedelta(hours=ml.HORIZON)).to_numpy()
    scored = (meta.hour >= cut_val).to_numpy()
    gb = HistGradientBoostingClassifier(random_state=0).fit(flat[fit], y[fit])
    d = meta[scored].copy()
    d["y"], d["p"] = y[scored], gb.predict_proba(flat[scored])[:, 1]
    d["day"] = d.hour.dt.strftime("%Y-%m-%d")
    d["is_test"] = d.hour >= cut_test
    daily = []
    for day, x in d.groupby("day"):
        yy = x.y.to_numpy().astype(bool)
        ok = x.yesterday.notna().to_numpy()
        daily.append({"day": day, "split": "test" if x.is_test.iloc[0] else "validation", "n": len(x),
                      "model_accuracy": round(float(((x.p > 0.5) == yy).mean()), 4), "model_auc": round(float(roc_auc_score(yy, x.p)), 4),
                      "persistence_accuracy": round(float(((x.persist > 0.5) == yy).mean()), 4),
                      "yesterday_accuracy": round(float(((x.yesterday[ok] > 0.5).to_numpy() == yy[ok]).mean()), 4)})
    bins = np.linspace(0, 1, 11)
    d["bin"] = pd.cut(d.p, bins, include_lowest=True)
    calib = [{"predicted": round(float(g.p.mean()), 3), "observed": round(float(g.y.mean()), 3), "n": len(g)}
             for _, g in d.groupby("bin", observed=True)]
    per_home = (d.assign(ok=((d.p > 0.5) == d.y.astype(bool))).groupby("home_key").ok.mean().rename("accuracy").reset_index())
    per_home["home"] = per_home.home_key.map(labels)
    per_home[["home", "accuracy"]].round(4).to_json(f"{out}/per_home.json", orient="records")
    json.dump(daily, open(f"{out}/model_daily.json", "w"), indent=1)
    json.dump(calib, open(f"{out}/calibration.json", "w"), indent=1)

    # one week of one home's forecast vs reality, for six homes
    ts = d[d.home_key.isin(sorted(gold.home_key.unique())[:6])].copy()
    ts["target_hour"] = ts.hour + pd.Timedelta(hours=ml.HORIZON)
    ts = ts.merge(gold[["home_key", "hour", "kw_mean", "temp_mean"]], on=["home_key", "hour"])
    ts["home"] = ts.home_key.map(labels)
    ts[["home", "hour", "target_hour", "p", "y", "kw_mean", "temp_mean"]].rename(columns={"p": "p_home_in_3h", "y": "home_in_3h"}) \
        .to_parquet(f"{out}/home_timeseries.parquet")

    truth = []
    list(simulate.simulate(60, date(2026, 6, 1), 28, truth=truth))
    g, ya, s_iso, s_thr = ml.anomaly_scores(gold, truth, SALT)
    top = np.argsort(-s_iso)[:30]
    alerts = pd.DataFrame({"home": g.home_key.iloc[top].map(labels).to_numpy(), "hour": g.hour.iloc[top].dt.strftime("%Y-%m-%d %H:00").to_numpy(),
                           "peak_kw": g.kw_max.iloc[top].round(2).to_numpy(), "score": s_iso[top].round(3), "real_fault": ya[top]})
    alerts.to_json(f"{out}/anomaly_alerts.json", orient="records")

    con = duckdb.connect()
    cnt = lambda p: con.execute(f"SELECT count(*) FROM read_parquet('{lake}/{p}/**/*.parquet', hive_partitioning=true)").fetchone()[0]  # noqa: E731
    json.dump({"bronze_rows": cnt("bronze"), "silver_rows": cnt("silver"), "gold_rows": len(gold), "homes": int(gold.home_key.nunique()),
               "days": 28, "hours_per_home": int(len(gold) / gold.home_key.nunique()),
               "missing_values_in_gold": {c: int(gold[c].isna().sum()) for c in ("temp_mean", "kw_mean", "present")}},
              open(f"{out}/lake_health.json", "w"), indent=1)
    for f in ("phase2_results.json", "phase3_results.json", "agent_tuning.json"):
        shutil.copy(f"results/{f}", f"{out}/{f}")
    return {"daily_rows": len(daily), "alerts": len(alerts), "ts_rows": len(ts)}


if __name__ == "__main__":
    print(build())
