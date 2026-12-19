import pandas as pd

from intuitive_home import agent, memory


def _store(tmp_gold):
    s = memory.VectorStore()
    memory.build_memory(tmp_gold, s)
    return s


def _gold():
    hrs = pd.date_range("2026-06-01", periods=24 * 14, freq="h")  # weekday-style: away 09-18
    g = pd.DataFrame({"home_key": "k", "hour": hrs, "hod": hrs.hour, "dow": (hrs.dayofweek + 1) % 7})  # pandas Mon=0 -> DuckDB Sun=0
    g["present"] = ~((g.hod >= 9) & (g.hod < 18) & g.dow.isin([1, 2, 3, 4, 5]))
    g["temp_mean"], g["temp_max"], g["kw_mean"], g["kw_max"] = 24.0, 25.0, 0.5, 0.6
    return g


def test_routine_memory_recovers_the_schedule():
    r = memory.routine(_gold())
    assert r["weekday"] == (9, 18) and r["weekend"] is None


def test_decision_rule_and_graph_with_and_without_llm():
    assert agent.decide(True, 0.9, 2)[0] == "HOLD_COMFORT"
    assert agent.decide(False, 0.9, 2)[0] == "PRECOOL"
    assert agent.decide(False, 0.4, 9)[0] == "HOLD_SETBACK"  # weak forecast and routine says far off: not enough to act on
    assert agent.decide(False, 0.1, 2)[0] == "SETBACK"
    s = _store(_gold())
    hour = pd.Timestamp("2026-06-15 15:00")  # a Monday, away, back at 18
    state = agent.build_agent(s, lambda k, h: 0.8).invoke({"home_key": "k", "hour": hour, "present_now": False})
    assert state["action"] == "PRECOOL" and "PRECOOL" in state["explanation"]
    broken = agent.build_agent(s, lambda k, h: 0.8, lambda p: 1 / 0).invoke({"home_key": "k", "hour": hour, "present_now": False})
    assert broken["action"] == "PRECOOL" and broken["explanation"].startswith("PRECOOL")  # LLM failure never changes the action
