# Intuitive Home

A predictive-intelligence stack for smart-home telemetry, built end to end: device events over MQTT, a Parquet data lake queried with DuckDB SQL, a Spark version of the feature job, forecasting, anomaly detection, a learned climate policy, ONNX inference, a vector-store memory, a LangGraph agent with a local LLM, privacy tooling and a model-health dashboard.

**All data is synthetic.** A simulator generates Home Assistant-style events (presence, motion, temperature, energy, door, robot vacuum) for residents with weekday and weekend routines, and injects energy faults so the alarms can be scored. No real homes, people or companies. Not affiliated with any company.

**Live dashboard:** https://intuitive-home.streamlit.app/ (precomputed results on simulated data). Locally: `streamlit run streamlit_app.py` (reads the small files in `dashboard_data/`).
**Everything else:** `pip install -r requirements-full.txt`, then `pytest` (18 tests).

```
simulator / Home Assistant CSV export
   |  MQTT  homes/<home>/<entity>, QoS 1 (at-least-once)
   v
bronze  raw Parquet, partitioned by day, duplicates allowed
   |  DuckDB SQL: dedupe, range-check, pseudonymise home id (salted SHA-256)
   v
silver  clean, typed, rebuilt in full on every run
   |  DuckDB SQL (or Spark): hourly features per home, presence carried forward
   v
gold -> forecast (boosting, PyTorch GRU) | anomaly (Isolation Forest) | climate policy (Q-learning)
        agent memory (ChromaDB) -> LangGraph agent (recall, forecast, decide, explain)
        ONNX export | privacy (k-anonymity, noise, erasure, retention) | dashboard
```

## Results (60 homes x 28 days; last 5 days held out; every number is in `results/*.json`)

| Task | Result |
|---|---|
| Presence forecast, 3 h ahead | Persistence 81.5% accuracy, same hour yesterday 86.3%, gradient boosting 95.4%, PyTorch GRU 96.0% (AUC 0.992). Time split with a gap, so nothing leaks. |
| Energy-spike alarm | Isolation Forest ranks better (AUC 0.980 vs 0.969) but at the alert cut-off a plain kW threshold is more precise (93% vs 72%). On this data the simple rule is the better alarm. |
| Climate policy (Q-learning) | 15.6 per day vs 17.0 for a 23/27 C rule and 18.8 for always-23; saving 1.05 to 1.76 per day (95% interval, 300 paired days). Cost is simulated energy plus discomfort, not money. |
| Agent: when to pre-cool | On 2,036 held-out away hours: reactive F1 0.00; routine memory alone 0.70; forecast alone 0.84; requiring both signals 0.69; rule tuned on a validation window 0.85 (precision 0.85, recall 0.86). Memory adds a little accuracy and the explanations. |
| Inference | ONNX fp32 runs one window in 0.11 ms vs 3.4 ms in PyTorch (about 30x), same accuracy. int8 quantisation gave no gain on a model this small and cost a little accuracy, so fp32 is the one to ship. |
| Scale (one simulated day per home, one laptop) | 10 / 100 / 1,000 / 10,000 homes = 2.5k / 24k / 241k / 2.4M events. DuckDB raw to features 0.5 / 0.7 / 3.1 / 26 s (about 92k events/s at the top). Spark clean to features 4.1 / 3.8 / 10.2 / 38 s: it pays off on a cluster, not one machine. |
| Privacy | k-anonymity of a home-profile release from 1 to 29 by rounding two columns, no homes suppressed. Right to erasure removed one home from raw (6,720 rows), clean (6,720), features (672) and memory (27 chunks), with zero left afterwards and other homes untouched. Retention: raw 30 days, clean 365. Laplace-noise means. |

The agent decision is a plain, auditable rule over memory plus the forecast. A local model (Ollama, gemma3:4b) only words the explanation, and a test proves an LLM failure cannot change the action. Memory is 1,620 chunks in ChromaDB built from the training days only. Retrieval returned the right kind of memory first every time, but that test is easy (three very different questions); treat it as a smoke test.

## Mistakes found and fixed along the way (kept in the history on purpose)
- Cooling was too weak to ever beat the heat gain, so the learned policy first lost to the rules; the physics was fixed in both the simulator and the learner.
- A weekend flag used the wrong weekday numbering in the forecast features.
- Rebuilding the clean layer stacked duplicate copies; it is now rebuilt in full each time, with a regression test.
- The first agent design (both signals required) scored worse than the forecast alone; the combination was re-tuned on validation days only.

## Limits
- Simulated residents are simpler than real life (one resident per home, fixed device set); results are on synthetic data only.
- Parquet I/O in the Spark job goes through Arrow because Spark's Hadoop layer needs winutils on Windows; transforms run in Spark. Flink is not built.
- The hosted dashboard shows precomputed results: the MQTT broker and local LLM cannot run on a hosted page. The full stack runs locally.
- Only Chroma is implemented behind `VectorStore`; Pinecone or Weaviate would plug in there.
- The salt defaults to a demo value; set `INTUITIVE_HOME_SALT` for anything real.

## Run it
`python -m intuitive_home --homes 10 --days 14 --out lake --via-mqtt` (ingest through a real in-process broker), `python -m intuitive_home.phase2`, `python -m intuitive_home.phase3` (needs Ollama running for the wording step), `python -m intuitive_home.phase4` (rebuilds `dashboard_data/`).
