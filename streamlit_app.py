"""Intuitive Home: model-health dashboard. Reads the small files in dashboard_data/ (built by intuitive_home.phase4).

Everything shown is simulated smart-home data; see the About tab.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
import style  # noqa: E402

D = ROOT / "dashboard_data"
st.set_page_config(page_title="Intuitive Home: model health", layout="wide")
st.markdown(style.CSS, unsafe_allow_html=True)
st.markdown(style.hero_html(), unsafe_allow_html=True)


@st.cache_data
def load():
    j = lambda n: json.loads((D / n).read_text())  # noqa: E731
    return dict(p2=j("phase2_results.json"), p3=j("phase3_results.json"), tune=j("agent_tuning.json"), daily=pd.DataFrame(j("model_daily.json")),
                calib=pd.DataFrame(j("calibration.json")), homes=pd.DataFrame(j("per_home.json")), alerts=pd.DataFrame(j("anomaly_alerts.json")),
                health=j("lake_health.json"), ts=pd.read_parquet(D / "home_timeseries.parquet"))


X = load()
p2, p3, tune, health = X["p2"], X["p3"], X["tune"], X["health"]
fc, an, rl, inf, sc = p2["forecast_3h_ahead_presence"], p2["anomaly_detection"], p2["rl_climate_cost_per_day"], p2["inference"], p2["scale"]
GOOD, WARN, BAD = style.GOOD, style.WARN, style.BAD
acc = fc["gradient boosting"]["accuracy"]
save = 1 - rl["learned Q policy"] / rl["rule: 23 home / 27 away"]
big = sc[-1]
st.markdown(style.kpi_strip([
    ("Presence forecast, 3 h ahead", f"{acc:.1%}", f"vs {fc['same hour yesterday']['accuracy']:.1%} for 'same as yesterday'", GOOD),
    ("Agent pre-cool F1", f"{tune['tuned rule']['test']['f1']:.2f}", "tuned on validation, scored on test", GOOD),
    ("Spike alarm precision", f"{an['plain kW threshold']['precision_at_k']:.0%}", f"plain threshold; forest {an['isolation forest']['precision_at_k']:.0%}", WARN),
    ("Climate cost vs rule", f"-{save:.0%}", "learned policy, simulated cost", GOOD),
    ("Inference, one window", f"{inf['onnx fp32']['p50_ms']:.2f} ms", f"ONNX; PyTorch {inf['torch fp32']['p50_ms']:.1f} ms", GOOD),
    ("Largest benchmark", f"{big['homes']:,} homes", f"{big['events'] / 1e6:.1f}M events, {big['duckdb_bronze_to_gold_s']:.0f} s", GOOD),
]), unsafe_allow_html=True)

tabs = st.tabs(["Forecast health", "Anomalies", "Agent", "Climate policy", "Pipeline", "Privacy", "About"])

with tabs[0]:
    st.markdown("#### Does the forecast still hold up day after day?")
    d = X["daily"]
    fig = go.Figure()
    for col, name, color, sym in (("model_accuracy", "Model", style.AMBER, "circle"), ("yesterday_accuracy", "Same hour yesterday", style.MUTED, "diamond"),
                                   ("persistence_accuracy", "Persistence (home now = home in 3 h)", "#6b8fb8", "square")):
        fig.add_trace(go.Scatter(x=d.day, y=d[col], name=name, mode="lines+markers", line=dict(color=color), marker=dict(symbol=sym, size=9)))
    first_test = d[d.split == "test"].day.iloc[0]
    fig.add_vline(x=first_test, line_dash="dash", line_color=style.MUTED, annotation_text="test window starts", annotation_font_color=style.MUTED)
    fig.update_yaxes(title="accuracy", tickformat=".0%", range=[0.7, 1.0])
    st.plotly_chart(style.style_fig(fig), use_container_width=True)
    st.markdown('<div class="honest"><b>How to read it.</b> The model was trained on the first 19 days and scored on the 9 that follow '
                '(4 validation days, then 5 untouched test days). Flat lines mean no drift. Shapes differ as well as colours.</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    c = X["calib"]
    f2 = go.Figure([go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=style.MUTED), name="perfect"),
                    go.Scatter(x=c.predicted, y=c.observed, mode="lines+markers", marker=dict(size=c.n.pow(.5) / 3 + 5, color=style.AMBER), name="model")])
    f2.update_xaxes(title="predicted chance someone is home in 3 h"); f2.update_yaxes(title="how often it was true")
    left.markdown("**Calibration**: when it says 80%, is it right 80% of the time?")
    left.plotly_chart(style.style_fig(f2), use_container_width=True)
    h = X["homes"].sort_values("accuracy")
    f3 = go.Figure(go.Bar(x=h.home, y=h.accuracy, marker_color=[BAD if a < .9 else style.AMBER for a in h.accuracy]))
    f3.update_yaxes(tickformat=".0%", range=[0.7, 1.0])
    right.markdown("**Per home**: any home the model struggles with?")
    right.plotly_chart(style.style_fig(f3), use_container_width=True)
    st.markdown("#### One home, forecast against reality")
    t = X["ts"]
    home = st.selectbox("Home", sorted(t.home.unique()))
    t = t[t.home == home].sort_values("target_hour")
    f4 = go.Figure([go.Scatter(x=t.target_hour, y=t.home_in_3h, name="actually home", mode="lines", line=dict(color=style.MUTED, shape="hv")),
                    go.Scatter(x=t.target_hour, y=t.p_home_in_3h, name="forecast made 3 h earlier", mode="lines", line=dict(color=style.AMBER))])
    f4.update_yaxes(title="home", range=[-0.05, 1.05])
    st.plotly_chart(style.style_fig(f4), use_container_width=True)

with tabs[1]:
    st.markdown("#### Energy spikes: who raised the right alarms?")
    fi, th = an["isolation forest"], an["plain kW threshold"]
    st.markdown(f'<div class="honest"><b>Honest result.</b> {an["injected_spike_hours"]} spike hours were injected into {an["hours"]:,} home-hours. '
                f'The Isolation Forest ranks better overall (AUC {fi["auc"]:.3f} vs {th["auc"]:.3f}) but at the alert cut-off the plain kW threshold is '
                f'more precise ({th["precision_at_k"]:.0%} vs {fi["precision_at_k"]:.0%}). On this data, the simple rule is the better alarm.</div>', unsafe_allow_html=True)
    a = X["alerts"].copy()
    a["verdict"] = a.real_fault.map({True: "real fault", False: "false alarm"})
    st.dataframe(a[["home", "hour", "peak_kw", "score", "verdict"]], hide_index=True, use_container_width=True)
    st.caption(f"Top 30 Isolation Forest alerts: {int(a.real_fault.sum())} real faults, {int((~a.real_fault).sum())} false alarms.")

with tabs[2]:
    st.markdown("#### The agent: when should the home start cooling?")
    r = tune
    rows = [("Reactive thermostat", r["reactive"]), ("Both signals required (first design)", r["both signals (Phase 3 rule)"]),
            ("Forecast only", r["forecast only"]), ("Tuned rule: memory + forecast", r["tuned rule"])]
    f5 = go.Figure([go.Bar(name=s, x=[n for n, _ in rows], y=[v[s]["f1"] for _, v in rows], marker_color=col, marker_pattern_shape=sh)
                    for s, col, sh in (("validation", "#6b8fb8", "/"), ("test", style.AMBER, ""))])
    f5.update_layout(barmode="group"); f5.update_yaxes(title="F1 on away hours", range=[0, 1])
    st.plotly_chart(style.style_fig(f5), use_container_width=True)
    a_, b_, w_ = r["best_a_b_w"]
    st.markdown(f'<div class="honest"><b>What happened.</b> Requiring both signals scored F1 {r["both signals (Phase 3 rule)"]["test"]["f1"]:.2f}, worse than the '
                f'forecast alone ({r["forecast only"]["test"]["f1"]:.2f}). I tuned the combination on validation days only: pre-cool when the forecast is at least {a_:.0%} and the '
                f'routine says back within {w_} h, or when the forecast alone reaches {b_:.0%}. On the untouched test days that gives {r["tuned rule"]["test"]["f1"]:.2f}, '
                f'a modest gain over the forecast alone. The LLM never decides; it only words the decision.</div>', unsafe_allow_html=True)
    ex = p3["llm_explanations_gemma3_4b"]
    if isinstance(ex, list):
        st.markdown("**Explanations written by a local model (gemma3:4b) for real decisions**")
        st.dataframe(pd.DataFrame(ex).rename(columns={"llm_sentence": "sentence"}), hide_index=True, use_container_width=True)
    rt = p3["retrieval_hit_at_1"]
    st.caption(f"Memory: {p3['memory_chunks']:,} chunks in a vector store; the right kind of memory came back first {min(rt.values()):.0%} of the time "
               "(an easy test of three very different questions, so a smoke test, not proof).")

with tabs[3]:
    st.markdown("#### Learned climate policy vs fixed rules")
    names = ["always cool to 23", "rule: 23 home / 27 away", "learned Q policy"]
    f6 = go.Figure(go.Bar(x=names, y=[rl[n] for n in names], marker_color=["#6b8fb8", style.MUTED, style.AMBER], text=[f"{rl[n]:.1f}" for n in names], textposition="outside"))
    f6.update_yaxes(title="mean daily cost (kWh + discomfort)", range=[0, 22])
    st.plotly_chart(style.style_fig(f6), use_container_width=True)
    lo, hi = rl["learned saves vs rule (mean cost per day, 95% CI)"]
    st.markdown(f'<div class="honest"><b>Result.</b> The learned policy saves {lo:.2f} to {hi:.2f} per day against the rule (95% interval over 300 paired days), '
                'mostly by cooling before the resident arrives. The cost is simulated energy plus a discomfort penalty, not money.</div>', unsafe_allow_html=True)

with tabs[4]:
    st.markdown("#### Data flow: where does the time go?")
    s = pd.DataFrame(sc)
    f7 = go.Figure([go.Scatter(x=s.homes, y=s.duckdb_bronze_to_gold_s, name="DuckDB, raw to features", mode="lines+markers", line=dict(color=style.AMBER), marker=dict(symbol="circle", size=9)),
                    go.Scatter(x=s.homes, y=s.spark_silver_to_gold_s, name="Spark, clean to features", mode="lines+markers", line=dict(color="#6b8fb8"), marker=dict(symbol="square", size=9))])
    f7.update_xaxes(type="log", title="homes (log scale)"); f7.update_yaxes(type="log", title="seconds (log scale)")
    st.plotly_chart(style.style_fig(f7), use_container_width=True)
    st.markdown(f'<div class="honest"><b>Honest read.</b> One day of data per home, on one laptop. DuckDB handles {big["events"] / 1e6:.1f}M events in '
                f'{big["duckdb_bronze_to_gold_s"]:.0f} s (about {big["duckdb_events_per_s"]:,} events/s). Spark is slower here; it pays off on a cluster, not on one machine.</div>', unsafe_allow_html=True)
    i = pd.DataFrame(inf).T.reset_index().rename(columns={"index": "runtime"})[["runtime", "accuracy", "p50_ms", "p95_ms", "size_kb"]]
    st.markdown("**Inference** (one 24-hour window): ONNX fp32 is the one to ship; int8 gave no gain on a model this small.")
    st.dataframe(i, hide_index=True, use_container_width=True)
    st.markdown("**Lake health**")
    st.json(health)

with tabs[5]:
    st.markdown("#### Privacy checks")
    k = p3["k_anonymity_profile_release"]
    e = p3["right_to_erase_home_00007"]
    st.markdown(f"- **k-anonymity:** a home-profile release had k = {k['k_before']} (every home unique); after rounding two columns it has k = {k['k_after']} "
                f"with {k['rows_suppressed']} homes suppressed.\n"
                f"- **Right to erasure:** one home removed from raw ({e['bronze']:,} rows), clean ({e['silver']:,}), features ({e['gold']:,}) and memory ({e['vector_chunks']} chunks); "
                "a check found zero left, and other homes were untouched.\n"
                f"- **Retention:** raw data kept 30 days (a dry run removed {p3['retention_30d_bronze_removed']['bronze']} day partitions), clean data 365.\n"
                f"- **Noisy averages:** Laplace noise for released means; at this sample size the noise is tiny (true {p3['dp_mean_kw']['true']} kW, "
                f"eps 0.1 gave {p3['dp_mean_kw']['eps=0.1']}).\n"
                "- Home ids are replaced by salted hashes before anything leaves the raw layer. Backups outside the lake are the operator's job.")

with tabs[6]:
    st.markdown("#### About")
    st.markdown("**Everything here is simulated.** A simulator generates smart-home events (presence, motion, temperature, energy, door, robot vacuum) for "
                f"{health['homes']} homes over {health['days']} days, with energy faults injected so the alarms can be scored. No real homes, people or companies. "
                "A portfolio project, not affiliated with any company.\n\n"
                "**Pipeline:** MQTT broker, Parquet data lake (raw, clean, features) with DuckDB SQL, a Spark version of the feature job, forecasting (gradient boosting "
                "and a PyTorch GRU), anomaly detection, Q-learning climate control, ONNX inference, ChromaDB memory, a LangGraph agent with a local LLM for wording, "
                "and privacy tooling.\n\n"
                "**Limits:** simple residents (one per home), a fixed device set, results on synthetic data only, and the live page shows precomputed results because "
                "the broker and local LLM cannot run on a hosted dashboard. The full stack runs locally from the README.")
