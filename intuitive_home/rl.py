"""Tabular Q-learning climate policy: learn WHEN to cool, trading energy against comfort.

Same physics as the simulator (outdoor coupling 0.25/h, cooling 6 C/h at 1.4 kW). The resident is away on a
weekday-style schedule and returns around 18:00, so a good policy pre-cools before arrival instead of reacting.
Cost per day = energy (kWh) + comfort penalty (0.6 per degree above 25 C per present hour).
"""
import numpy as np

STEP_H = 0.25
from .simulate import COOL_C_PER_H
SLOTS = 96
T_MIN, T_BINS = 20.0, 16  # indoor temp bins of 1 C from 20 to 36
ACTIONS = (None, 23.0, 25.0, 27.0)  # cooling off, or cool whenever indoor > setpoint


def outdoor(h):
    return 36 + 6 * np.sin((h - 9) / 24 * 2 * np.pi)


def schedule(rng):
    return 8.5 + rng.normal(0, 0.5), 18.0 + rng.normal(0, 1.0)  # leave, return (weekday)


def step(indoor, h, present, action, rng):
    cool = action is not None and indoor > action
    indoor += 0.25 * (outdoor(h) - indoor) * STEP_H - (COOL_C_PER_H * STEP_H if cool else 0) + rng.normal(0, 0.05)
    cost = (1.4 * STEP_H if cool else 0) + (0.6 * max(0.0, indoor - 25.0) * STEP_H if present else 0)
    return indoor, cost


def state(slot, present, indoor):
    return slot, int(present), int(np.clip(indoor - T_MIN, 0, T_BINS - 1))


def run_day(policy, rng, learn=None):
    """Simulate one day under policy(slot, present, indoor)->action index. Returns total cost."""
    leave, back = schedule(rng)
    indoor, total = 26.0, 0.0
    for k in range(SLOTS):
        h = k * STEP_H
        present = not (leave <= h < back)
        s = state(k, present, indoor)
        a = policy(k, present, indoor)
        indoor, cost = step(indoor, h, present, ACTIONS[a], rng)
        total += cost
        if learn is not None:
            h2 = (k + 1) * STEP_H
            s2 = state((k + 1) % SLOTS, not (leave <= h2 < back), indoor)
            learn(s, a, -cost, s2)
    return total


def train(episodes=25000, seed=0, alpha=0.1, gamma=0.98):
    rng = np.random.default_rng(seed)
    Q = np.zeros((SLOTS, 2, T_BINS, len(ACTIONS)))

    def learn(s, a, r, s2):
        Q[s][a] += alpha * (r + gamma * Q[s2].max() - Q[s][a])

    for ep in range(episodes):
        eps = max(0.05, 1 - ep / (0.6 * episodes))
        run_day(lambda k, p, i: rng.integers(len(ACTIONS)) if rng.random() < eps else int(Q[state(k, p, i)].argmax()), rng, learn)
    return Q


def evaluate(Q, days=300, seed=123):
    """Mean daily cost per policy on fresh days (same seeds for every policy)."""
    pols = {
        "always cool to 23": lambda k, p, i: 1,
        "rule: 23 home / 27 away": lambda k, p, i: 1 if p else 3,
        "learned Q policy": lambda k, p, i: int(Q[state(k, p, i)].argmax()),
    }
    return {n: round(float(np.mean([run_day(f, np.random.default_rng([seed, d])) for d in range(days)])), 3) for n, f in pols.items()}
