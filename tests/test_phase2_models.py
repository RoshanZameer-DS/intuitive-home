from datetime import date

import numpy as np
import pandas as pd
import torch

from intuitive_home import lake, ml, optimize, rl, simulate

SALT = "salt"


def _gold(tmp_path, homes=12, days=20):
    truth = []
    lake.to_bronze(list(simulate.simulate(homes, date(2026, 6, 1), days, truth=truth)), tmp_path / "b")
    lake.build_silver(tmp_path / "b", tmp_path / "s", SALT)
    lake.build_gold(tmp_path / "s", tmp_path / "g")
    return pd.read_parquet(tmp_path / "g" / "hourly_features.parquet"), truth


def test_forecast_split_has_no_leakage_and_model_beats_persistence(tmp_path):
    gold, _ = _gold(tmp_path)
    flat, seq, y, meta = ml.make_dataset(gold)
    tr, te = ml.time_split(meta)
    assert meta.hour[tr].max() + pd.Timedelta(hours=ml.HORIZON) < meta.hour[te].min()
    from sklearn.ensemble import HistGradientBoostingClassifier
    acc = (HistGradientBoostingClassifier(random_state=0).fit(flat[tr], y[tr]).predict(flat[te]) == y[te]).mean()
    assert acc > ((meta.persist[te].to_numpy() > 0.5) == y[te]).mean()


def test_anomaly_truth_aligns_and_detector_finds_spikes(tmp_path):
    gold, truth = _gold(tmp_path, homes=30, days=20)
    rep = ml.anomaly_report(gold, truth, SALT)
    assert rep["injected_spike_hours"] > 0 and rep["isolation forest"]["auc"] > 0.9


def test_rl_training_beats_untrained_policy():
    Q = rl.train(episodes=4000)
    untrained = rl.evaluate(np.zeros_like(Q), days=60)["learned Q policy"]
    assert rl.evaluate(Q, days=60)["learned Q policy"] < untrained


def test_onnx_matches_torch(tmp_path):
    torch.manual_seed(0)
    m = ml.GRU(9).eval()
    x = np.random.default_rng(0).normal(size=(5, 24, 9)).astype(np.float32)
    import onnxruntime as ort
    optimize.export_onnx(m, 9, 24, str(tmp_path / "m.onnx"))
    out = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert np.allclose(out, m(torch.from_numpy(x)).detach().numpy(), atol=1e-4)
