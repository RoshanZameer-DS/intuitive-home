"""Tune the agent's PRECOOL rule on a VALIDATION window, then score it once on the untouched test window.

Rule family: PRECOOL if away now and ((forecast >= a and routine says back within 1..w hours) or forecast >= b).
b > 1 switches the forecast-only branch off (the Phase 3 "both signals" rule).
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import memory, ml

GRID = {"a": (0.3, 0.4, 0.5, 0.6), "b": (0.5, 0.6, 0.7, 0.8, 0.9, 1.01), "w": (3, 4, 5, 6)}


def _f1(y, pred):
    tp, fp, fn = int((y & pred).sum()), int((~y & pred).sum()), int((y & ~pred).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(p + r, 1e-9), 3)}


def rule(p, htr, a, b, w):
    ok = ~np.isnan(htr)
    return ((p >= a) & ok & (htr > 0) & (htr <= w)) | (p >= b)


def _away_rows(gold, flat, y, meta, fit_idx, idx, routine_cut):
    gb = HistGradientBoostingClassifier(random_state=0).fit(flat[fit_idx], y[fit_idx])
    routines = {k: memory.routine(g[g.hour < routine_cut]) for k, g in gold.groupby("home_key")}
    sel = np.where(idx & (meta.persist.to_numpy() == 0))[0]
    p = gb.predict_proba(flat[sel])[:, 1]
    htr = np.full(len(sel), np.nan)
    for j, i in enumerate(sel):
        h, k = meta.hour.iloc[i], meta.home_key.iloc[i]
        run = routines[k]["weekend" if h.dayofweek in (5, 6) else "weekday"]
        if run:
            htr[j] = (run[1] - h.hour) % 24
    return p, htr, y[sel].astype(bool)


def tune(gold, val_days=4):
    flat, _, y, meta = ml.make_dataset(gold)
    tr, te = ml.time_split(meta)
    cut_test = meta.hour[te].min()
    cut_val = cut_test - pd.Timedelta(days=val_days)
    gap = pd.Timedelta(hours=ml.HORIZON)
    fit = tr & (meta.hour < cut_val - gap).to_numpy()
    val = tr & (meta.hour >= cut_val).to_numpy()
    pv, hv, yv = _away_rows(gold, flat, y, meta, fit, val, cut_val)
    scored = [(_f1(yv, rule(pv, hv, a, b, w))["f1"], b, -w, -a, (a, b, w)) for a, b, w in itertools.product(*GRID.values())]
    best = max(scored)[-1]  # ties: prefer larger b (forecast-only branch off), smaller w, smaller a
    pt, ht, yt = _away_rows(gold, flat, y, meta, tr, te, cut_test)  # test: model on all training days, routine before test
    show = {"best_a_b_w": best, "validation_rows": len(yv), "test_rows": len(yt)}
    for name, prm in (("tuned rule", best), ("both signals (Phase 3 rule)", (0.5, 1.01, 4)), ("forecast only", (0.5, 0.5, 6)), ("reactive", (2, 2, 0))):
        show[name] = {"validation": _f1(yv, rule(pv, hv, *prm)), "test": _f1(yt, rule(pt, ht, *prm))}
    return best, show
