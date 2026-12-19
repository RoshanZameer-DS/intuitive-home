"""Presence forecasting (will someone be home in 3 hours?) and energy-spike detection.

Split is by time, never random, so a model cannot see the future. Baselines are reported next to every model.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

HORIZON, WINDOW = 3, 24  # dow follows DuckDB: 0 = Sunday ... 6 = Saturday, so weekend = {0, 6}
SEQ_COLS = ["present", "motion_on_events", "door_opens", "temp_mean", "kw_mean"]


def make_dataset(gold):
    """One row per (home, hour): flat features for boosting, a 24 h window for the sequence model, target t+3 h."""
    g = gold.sort_values(["home_key", "hour"]).reset_index(drop=True)
    g["present"] = g["present"].astype(float)
    flat, seqs, y, meta = [], [], [], []
    ang, wk = 2 * np.pi * g.hod / 24, 2 * np.pi * g.dow / 7
    g["hs"], g["hc"], g["ds"], g["dc"] = np.sin(ang), np.cos(ang), np.sin(wk), np.cos(wk)
    for key, h in g.groupby("home_key"):
        assert (h.hour.diff().dropna() == pd.Timedelta(hours=1)).all(), "gaps in hourly series"
        p = h.present.to_numpy()
        n = len(h)
        sc = h[SEQ_COLS].to_numpy(dtype=np.float32)
        tm = h[["hs", "hc", "ds", "dc"]].to_numpy(dtype=np.float32)
        for t in range(WINDOW - 1, n - HORIZON):
            lag = lambda k: p[t - k] if t - k >= 0 else np.nan  # noqa: E731
            flat.append([p[t], lag(1), lag(2), lag(3), lag(24), lag(168), *sc[t, 1:], *tm[t], h.dow.iloc[t] in (0, 6)])
            seqs.append(np.concatenate([sc[t - WINDOW + 1: t + 1], tm[t - WINDOW + 1: t + 1]], axis=1))
            y.append(p[t + HORIZON])
            meta.append((key, h.hour.iloc[t], p[t], p[t + HORIZON - 24] if t + HORIZON - 24 >= 0 else np.nan,
                         p[t + HORIZON - 168] if t + HORIZON - 168 >= 0 else np.nan))
    meta = pd.DataFrame(meta, columns=["home_key", "hour", "persist", "yesterday", "last_week"])
    return np.array(flat, dtype=np.float32), np.array(seqs, dtype=np.float32), np.array(y), meta


def time_split(meta, test_days=5):
    cut = meta.hour.max().normalize() - pd.Timedelta(days=test_days - 1)
    test = (meta.hour >= cut).to_numpy()
    train = (meta.hour < cut - pd.Timedelta(hours=HORIZON)).to_numpy()  # gap so no target overlaps the test window
    return train, test


def _scores(y, pred, prob=None):
    out = {"accuracy": round(accuracy_score(y, pred), 4), "f1": round(f1_score(y, pred), 4)}
    if prob is not None:
        out["auc"] = round(roc_auc_score(y, prob), 4)
    return out


class GRU(torch.nn.Module):
    def __init__(self, n_in, hid=32):
        super().__init__()
        self.rnn = torch.nn.GRU(n_in, hid, batch_first=True)
        self.out = torch.nn.Linear(hid, 1)

    def forward(self, x):
        return self.out(self.rnn(x)[0][:, -1]).squeeze(-1)


def fit_gru(seq_tr, y_tr, epochs=6, seed=0):
    torch.manual_seed(seed)
    mu, sd = seq_tr.reshape(-1, seq_tr.shape[-1]).mean(0), seq_tr.reshape(-1, seq_tr.shape[-1]).std(0) + 1e-6
    m = GRU(seq_tr.shape[-1])
    X, Y = torch.tensor((seq_tr - mu) / sd), torch.tensor(y_tr, dtype=torch.float32)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(256):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(m(X[idx]), Y[idx]).backward()
            opt.step()
    return m.eval(), mu, sd


def gru_proba(model, mu, sd, seq):
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor((seq - mu) / sd))).numpy()


def forecast_report(gold):
    flat, seq, y, meta = make_dataset(gold)
    tr, te = time_split(meta)
    res = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "test_share_home": round(float(y[te].mean()), 3)}
    res["persistence (home now = home in 3h)"] = _scores(y[te], meta.persist[te].to_numpy() > 0.5)
    ok = meta.yesterday[te].notna().to_numpy()
    res["same hour yesterday"] = _scores(y[te][ok], meta.yesterday[te].to_numpy()[ok] > 0.5)
    gb = HistGradientBoostingClassifier(random_state=0).fit(flat[tr], y[tr])
    pg = gb.predict_proba(flat[te])[:, 1]
    res["gradient boosting"] = _scores(y[te], pg > 0.5, pg)
    gru, mu, sd = fit_gru(seq[tr], y[tr])
    pn = gru_proba(gru, mu, sd, seq[te])
    res["PyTorch GRU (24h window)"] = _scores(y[te], pn > 0.5, pn)
    return res, (gru, mu, sd, seq[te], y[te], pn)


def anomaly_scores(gold, truth, salt):
    """Per home-hour: truth label y plus Isolation Forest and plain-threshold scores. truth = [(home_id, ts)]."""
    from .lake import pseudonym
    g = gold.copy().reset_index(drop=True)
    g["bucket"] = g.present.astype(int).astype(str) + "_" + g.hod.astype(str)
    base = g.groupby(["home_key", "bucket"]).kw_mean.transform("median")  # what this home normally draws then
    g["kw_excess"], g["kw_peak_excess"] = g.kw_mean - base, g.kw_max - base
    keys = {(pseudonym(h, salt), pd.Timestamp(t).tz_localize(None).floor("h")) for h, t in truth}
    y = np.array([(k, h) in keys for k, h in zip(g.home_key, g.hour)])
    feats = ["kw_mean", "kw_max", "kw_excess", "kw_peak_excess", "temp_mean", "hod"]
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=0).fit(g[feats])
    return g, y, -iso.score_samples(g[feats]), g.kw_max.to_numpy()


def anomaly_report(gold, truth, salt):
    """Isolation Forest on context-aware features vs a plain threshold, scored against the injected spikes."""
    g, y, s_iso, s_thr = anomaly_scores(gold, truth, salt)
    out = {"hours": len(g), "injected_spike_hours": int(y.sum())}
    for name, s in [("isolation forest", s_iso), ("plain kW threshold", s_thr)]:
        top = np.argsort(-s)[: int(y.sum())]  # alert on the k highest scores
        out[name] = {"avg_precision": round(average_precision_score(y, s), 4), "auc": round(roc_auc_score(y, s), 4),
                     "precision_at_k": round(float(y[top].mean()), 4)}
    return out
