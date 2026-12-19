"""Inference optimisation for the presence GRU: ONNX export, int8 quantisation, latency and size, accuracy kept honest."""
import os
import time

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic


def export_onnx(model, n_in, window, path):
    torch.onnx.export(model, torch.zeros(1, window, n_in), path, input_names=["x"], output_names=["logit"],
                      dynamic_axes={"x": {0: "batch"}, "logit": {0: "batch"}}, dynamo=False)
    return path


def _lat(fn, x, n=300):
    for _ in range(20):
        fn(x)
    t = []
    for _ in range(n):
        s = time.perf_counter()
        fn(x)
        t.append((time.perf_counter() - s) * 1000)
    return {"p50_ms": round(float(np.percentile(t, 50)), 3), "p95_ms": round(float(np.percentile(t, 95)), 3)}


def benchmark(model, mu, sd, seq, y, out_dir):
    """Compare torch fp32, torch int8, ONNX fp32, ONNX int8 on the same test windows (batch 1 latency)."""
    os.makedirs(out_dir, exist_ok=True)
    x = ((seq - mu) / sd).astype(np.float32)
    onnx_fp, onnx_q = f"{out_dir}/gru_fp32.onnx", f"{out_dir}/gru_int8.onnx"
    export_onnx(model, x.shape[-1], x.shape[1], onnx_fp)
    quantize_dynamic(onnx_fp, onnx_q, weight_type=QuantType.QInt8)
    tq = torch.ao.quantization.quantize_dynamic(model, {torch.nn.GRU, torch.nn.Linear}, dtype=torch.qint8)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    s_fp, s_q = (ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]) for p in (onnx_fp, onnx_q))
    torch.set_num_threads(1)
    runners = {
        "torch fp32": (lambda a: model(torch.from_numpy(a)).detach().numpy(), None),
        "torch int8 (dynamic)": (lambda a: tq(torch.from_numpy(a)).detach().numpy(), None),
        "onnx fp32": (lambda a: s_fp.run(None, {"x": a})[0], onnx_fp),
        "onnx int8 (dynamic)": (lambda a: s_q.run(None, {"x": a})[0], onnx_q),
    }
    ref = runners["torch fp32"][0](x)
    out = {}
    for name, (fn, path) in runners.items():
        logits = fn(x)
        out[name] = {"accuracy": round(float(((logits > 0) == (y > 0.5)).mean()), 4),
                     "max_abs_logit_diff_vs_torch": round(float(np.abs(logits - ref).max()), 5),
                     "size_kb": round(os.path.getsize(path) / 1024, 1) if path else None, **_lat(fn, x[:1])}
    return out
