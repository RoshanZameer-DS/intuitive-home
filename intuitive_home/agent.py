"""Anticipatory home agent (LangGraph): recall memory -> forecast -> decide -> explain.

The decision is deterministic and auditable (memory + forecast). The LLM (local Ollama) only words the explanation,
so a bad or missing LLM can never change what the home does.
"""
import json
import urllib.request
from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph

WEEKEND = (0, 6)


class State(TypedDict, total=False):
    home_key: str
    hour: object  # pandas Timestamp
    present_now: bool
    memory: dict
    p_home_3h: float
    action: str
    reason: str
    explanation: str


def ollama(prompt, model="gemma3:4b", url="http://127.0.0.1:11434/api/generate", timeout=90):
    req = urllib.request.Request(url, json.dumps({"model": model, "prompt": prompt, "stream": False,
                                                  "options": {"temperature": 0, "num_predict": 80}}).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))["response"].strip()


ACTION_TEXT = {
    "PRECOOL": "start cooling the home now because someone is about to arrive",
    "SETBACK": "let the home run warmer to save energy because nobody is expected soon",
    "HOLD_COMFORT": "keep the home at the comfortable temperature because someone is home",
    "HOLD_SETBACK": "keep the warmer energy-saving setting for now",
}


def hours_to_return(mem, hour):
    r = mem.get("return_hour", -1)
    return None if r < 0 else (r - hour.hour) % 24


RULE = {"a": 0.3, "b": 0.5, "w": 3}  # chosen on a validation window, scored once on the test window (tune.py, results/agent_tuning.json)


def decide(present_now, p, htr, rule=None):
    """Pure decision rule, shared by the graph and the offline evaluation."""
    r = rule or RULE
    if present_now:
        return "HOLD_COMFORT", "someone is home"
    if p >= r["a"] and htr is not None and 0 < htr <= r["w"]:
        return "PRECOOL", f"forecast {p:.0%} home in 3 h and routine says back in {htr} h"
    if p >= r["b"]:
        return "PRECOOL", f"forecast {p:.0%} home in 3 h"
    if p < 0.3:
        return "SETBACK", f"forecast only {p:.0%} home in 3 h"
    return "HOLD_SETBACK", "no clear return signal yet"


def build_agent(store, prob_fn, llm: Optional[callable] = None):
    cache = {}  # routine memory only changes when the store does, so one lookup per (home, day type)

    def recall(s):
        day = "weekend" if s["hour"].dayofweek in (5, 6) else "weekday"  # pandas: Mon=0
        if (s["home_key"], day) not in cache:
            hits = store.query(f"usual leave and return on {day}s", s["home_key"], k=2, kind="routine")
            cache[(s["home_key"], day)] = next((h for h in hits if h.get("day_type") == day), hits[0] if hits else {})
        return {"memory": cache[(s["home_key"], day)]}

    def forecast(s):
        return {"p_home_3h": float(prob_fn(s["home_key"], s["hour"]))}

    def act(s):
        a, why = decide(s["present_now"], s["p_home_3h"], hours_to_return(s["memory"], s["hour"]))
        return {"action": a, "reason": why}

    def explain(s):
        fallback = f"{s['action']}: {s['reason']}."
        if llm is None:
            return {"explanation": fallback}
        try:
            return {"explanation": llm(f"In one short plain sentence with no quotes, tell a homeowner the smart home decided to "
                                       f"{ACTION_TEXT[s['action']]}. The reason: {s['reason']}. Use only these facts; never mention "
                                       f"weather or anything else.").strip(' "\u201c\u201d')}
        except Exception:  # LLM down or slow: the decision stands, the wording degrades
            return {"explanation": fallback}

    g = StateGraph(State)
    for name, fn in (("recall", recall), ("forecast", forecast), ("decide", act), ("explain", explain)):
        g.add_node(name, fn)
    g.add_edge(START, "recall"); g.add_edge("recall", "forecast"); g.add_edge("forecast", "decide"); g.add_edge("decide", "explain"); g.add_edge("explain", END)
    return g.compile()
