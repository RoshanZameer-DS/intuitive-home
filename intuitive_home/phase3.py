"""Phase 3 experiments: memory retrieval, agent anticipation, privacy, LLM wording -> results/phase3_results.json."""
import json
import os
import time
import shutil
import tempfile
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import agent, memory, ml, privacy

SALT = "demo-salt"


def _prf(y, pred):
    tp, fp, fn = int((y & pred).sum()), int((~y & pred).sum()), int((y & ~pred).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(p + r, 1e-9), 3)}


T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def main(out="results"):
    os.makedirs(out, exist_ok=True)
    gold = pd.read_parquet("lake_ml/gold/hourly_features.parquet")
    flat, _seq, y, meta = ml.make_dataset(gold)
    tr, te = ml.time_split(meta)
    cut = meta.hour[te].min()
    gb = HistGradientBoostingClassifier(random_state=0).fit(flat[tr], y[tr])
    probs = dict(zip(zip(meta.home_key[te], meta.hour[te]), gb.predict_proba(flat[te])[:, 1]))
    res = {"memory_built_from": f"days before {cut:%Y-%m-%d}"}

    log("forecast model trained")
    store = memory.VectorStore()
    res["memory_chunks"] = memory.build_memory(gold[gold.hour < cut], store)
    log(f"memory built: {res['memory_chunks']} chunks")
    keys = sorted(gold.home_key.unique())
    res["retrieval_hit_at_1"], res["retrieval_hit_at_3"] = memory.retrieval_eval(store, keys, 1), memory.retrieval_eval(store, keys, 3)

    log("retrieval evaluated")
    app = agent.build_agent(store, lambda k, h: probs[(k, h)])
    rows = [(k, h, yy) for (k, h), yy, pr in zip(zip(meta.home_key[te], meta.hour[te]), y[te], meta.persist[te]) if pr == 0]
    truth, mem_pred, fc_pred, ag_pred = [], [], [], []
    for k, h, yy in rows:
        s = app.invoke({"home_key": k, "hour": h, "present_now": False})
        htr = agent.hours_to_return(s["memory"], h)
        truth.append(bool(yy)); fc_pred.append(s["p_home_3h"] >= 0.5)
        mem_pred.append(htr is not None and 0 < htr <= 3); ag_pred.append(s["action"] == "PRECOOL")
    log(f"agent evaluated on {len(rows)} rows")
    t = np.array(truth)
    res["agent_precool_decisions"] = {"away_hours_evaluated": len(rows), "home_3h_later_share": round(float(t.mean()), 3),
                                      "reactive (never anticipates)": _prf(t, np.zeros(len(t), bool)),
                                      "routine memory only": _prf(t, np.array(mem_pred)),
                                      "forecast model only": _prf(t, np.array(fc_pred)),
                                      "agent (memory + forecast, tuned rule)": _prf(t, np.array(ag_pred))}

    prof = privacy.home_profiles(gold)
    steps = {"avg_kw": [lambda v: round(v, 1), lambda v: round(v * 2) / 2], "avg_temp": [lambda v: float(round(v)), lambda v: round(v / 2) * 2.0]}
    rel, k, levels, supp = privacy.generalise_to_k(prof, steps, 3)
    res["k_anonymity_profile_release"] = {"homes": len(prof), "k_before": privacy.k_anonymity(prof, ["avg_kw", "avg_temp"]),
                                          "target_k": 3, "k_after": k, "levels": levels, "rows_suppressed": supp}
    rng = np.random.default_rng(0)
    res["dp_mean_kw"] = {"true": round(float(gold.kw_mean.mean()), 4),
                         **{f"eps={e}": round(privacy.laplace_mean(gold.kw_mean, 0, 8, e, rng), 4) for e in (0.1, 1.0, 10.0)}}
    tmp = tempfile.mkdtemp()
    try:
        shutil.copytree("lake_ml", f"{tmp}/lake", ignore=shutil.ignore_patterns("*.tmp"))
        res["right_to_erase_home_00007"] = privacy.erase_home("home_00007", SALT, f"{tmp}/lake", store)
        res["retention_30d_bronze_removed"] = privacy.apply_retention(f"{tmp}/lake", date(2026, 7, 10))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    try:
        samples = []
        agent.ollama("Reply with OK.")  # fail loudly if the local model is not answering, never record template text as LLM output
        for k, h, _ in rows[:: max(len(rows) // 3, 1)][:3]:
            s = agent.build_agent(store, lambda kk, hh: probs[(kk, hh)], agent.ollama).invoke({"home_key": k, "hour": h, "present_now": False})
            samples.append({"action": s["action"], "reason": s["reason"], "llm_sentence": s["explanation"]})
        res["llm_explanations_gemma3_4b"] = samples
    except Exception as e:  # Ollama not running: the rest of the results still stand
        res["llm_explanations_gemma3_4b"] = f"skipped: {type(e).__name__}"
    json.dump(res, open(f"{out}/phase3_results.json", "w"), indent=1, default=str)
    return res


if __name__ == "__main__":
    main()
