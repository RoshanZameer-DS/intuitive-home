"""Run every Phase 2 experiment on the 60-home x 28-day lake and write results/phase2_results.json."""
import json
import os
from datetime import date

import numpy as np
import pandas as pd

from . import lake, ml, optimize, rl, simulate

SALT = "demo-salt"


def main(out="results"):
    os.makedirs(out, exist_ok=True)
    truth = []
    lake.to_bronze(list(simulate.simulate(60, date(2026, 6, 1), 28, truth=truth)), "lake_ml/bronze")
    lake.build_silver("lake_ml/bronze", "lake_ml/silver", SALT)
    lake.build_gold("lake_ml/silver", "lake_ml/gold")
    gold = pd.read_parquet("lake_ml/gold/hourly_features.parquet")
    forecast, (gru, mu, sd, seq, y, _) = ml.forecast_report(gold)
    Q = rl.train()
    costs = {n: [] for n in ("always cool to 23", "rule: 23 home / 27 away", "learned Q policy")}
    pols = {"always cool to 23": lambda k, p, i: 1, "rule: 23 home / 27 away": lambda k, p, i: 1 if p else 3,
            "learned Q policy": lambda k, p, i: int(Q[rl.state(k, p, i)].argmax())}
    for d in range(300):
        for n, f in pols.items():
            costs[n].append(rl.run_day(f, np.random.default_rng([123, d])))
    diff = np.array(costs["rule: 23 home / 27 away"]) - np.array(costs["learned Q policy"])
    rl_res = {n: round(float(np.mean(c)), 3) for n, c in costs.items()}
    rl_res["learned saves vs rule (mean cost per day, 95% CI)"] = [round(float(diff.mean() - 1.96 * diff.std() / len(diff) ** .5), 3),
                                                                     round(float(diff.mean() + 1.96 * diff.std() / len(diff) ** .5), 3)]
    res = {"data": {"homes": 60, "days": 28, "synthetic": True}, "forecast_3h_ahead_presence": forecast,
           "anomaly_detection": ml.anomaly_report(gold, truth, SALT), "rl_climate_cost_per_day": rl_res,
           "inference": optimize.benchmark(gru, mu, sd, seq, y, "models")}
    if os.path.exists("results_scale.json"):
        res["scale"] = json.load(open("results_scale.json"))
    json.dump(res, open(f"{out}/phase2_results.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
