"""Synthetic smart-home telemetry in Home Assistant state-change shape.

All data is simulated. Each home has one resident with a weekday/weekend routine; devices
react to it. Deterministic for a given (seed, home index).
"""
import math
from datetime import datetime, timedelta, timezone

import numpy as np

STEP_MIN = 5
COOL_C_PER_H = 6.0  # AC capacity; shared with rl.py so the policy is trained on the same physics
EVENT_COLS = ["ts", "home_id", "entity_id", "domain", "state", "value", "source"]


def _ev(ts, home, entity, state=None, value=None, source="mqtt"):
    return {"ts": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "home_id": home, "entity_id": entity,
            "domain": entity.split(".")[0], "state": state, "value": value, "source": source}


def simulate_home(home_idx, start, days, seed=7, anomaly_rate=0.002, truth=None):
    """Return a list of events for one home, oldest first. Anomalies are injected as energy spikes;
    if `truth` is a list, (home_id, ts) of every injected spike is appended for scoring detectors."""
    rng = np.random.default_rng([seed, home_idx])
    home = f"home_{home_idx:05d}"
    hot = rng.uniform(0, 1) < 0.5  # half the homes run hotter outdoors (warm-climate profile)
    out = []
    indoor, present_prev = 24.0, None
    lights_prev, motion_prev = "off", "off"
    t0 = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
    for d in range(days):
        day = t0 + timedelta(days=d)
        weekend = day.weekday() >= 5
        wake = 6.5 + rng.normal(0, 0.5) + (1.5 if weekend else 0)
        leave = 8.5 + rng.normal(0, 0.5)
        back = 18.0 + rng.normal(0, 1.0)
        sleep = 22.5 + rng.normal(0, 0.7)
        away_day = (not weekend) or rng.uniform(0, 1) < 0.35
        clean_hour = 10 if rng.uniform(0, 1) < 0.5 else None
        for k in range(24 * 60 // STEP_MIN):
            ts = day + timedelta(minutes=k * STEP_MIN)
            h = k * STEP_MIN / 60
            home_now = not (away_day and leave <= h < back)
            awake = home_now and wake <= h < sleep
            present = "home" if home_now else "not_home"
            if present != present_prev:
                out.append(_ev(ts, home, "person.resident", present))
                if present_prev is not None:
                    out.append(_ev(ts, home, "binary_sensor.front_door", "on"))
                    out.append(_ev(ts + timedelta(seconds=30), home, "binary_sensor.front_door", "off"))
                present_prev = present
            motion = "on" if awake and rng.uniform(0, 1) < 0.6 else "off"
            if motion != motion_prev:
                out.append(_ev(ts, home, "binary_sensor.motion_living", motion))
                motion_prev = motion
            dark = h < 6.5 or h >= 18
            lights = "on" if awake and dark else "off"
            if lights != lights_prev:
                out.append(_ev(ts, home, "light.living", lights))
                lights_prev = lights
            outdoor = (36 if hot else 26) + 6 * math.sin((h - 9) / 24 * 2 * math.pi) + rng.normal(0, 0.4)
            setpoint = 23.0 if home_now else 27.0
            cooling = indoor > setpoint
            indoor += 0.25 * (outdoor - indoor) * STEP_MIN / 60 - (COOL_C_PER_H if cooling else 0) * STEP_MIN / 60
            indoor += rng.normal(0, 0.05)
            if clean_hour is not None and h == clean_hour and not home_now:
                out.append(_ev(ts, home, "vacuum.robot", "cleaning"))
            if k % 3 == 0:  # sensors report every 15 min
                kw = 0.25 + (1.4 if cooling else 0) + (0.15 if lights == "on" else 0) + abs(rng.normal(0, 0.03))
                if rng.uniform(0, 1) < anomaly_rate:
                    kw += rng.uniform(1.0, 6.0)  # injected fault: energy spike, small ones overlap normal load
                    if truth is not None:
                        truth.append((home, ts.strftime("%Y-%m-%dT%H:%M:%SZ")))
                out.append(_ev(ts, home, "sensor.indoor_temp", None, round(indoor, 2)))
                out.append(_ev(ts, home, "sensor.energy_kw", None, round(kw, 3)))
    return out


def simulate(n_homes, start, days, seed=7, truth=None):
    for i in range(n_homes):
        yield from simulate_home(i, start, days, seed, truth=truth)
