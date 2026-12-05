"""Stage 2 engine: Red vs Blue under Bayesian uncertainty.

Each side is High / Medium / Low capability and knows only its OWN type. It holds a
belief (probability) about the other side's type.

    Red actions : Attack, Hold
    Blue actions: Defend, Withdraw, Counterattack

Payoffs are general-sum and depend on both types. A strategy assigns one action to each
of a player's types.  A Bayesian Nash equilibrium is a pair of strategies in which every
type of every player is already playing a best response to its belief.

Array conventions
    PR[rt, bt, ra, ba] = Red's payoff   (Red type rt, Blue type bt, Red action ra, Blue action ba)
    PB[rt, bt, ra, ba] = Blue's payoff
    p_blue = Red's belief about Blue's type   (length 3, order High/Medium/Low)
    p_red  = Blue's belief about Red's type
Types are independent and the beliefs are the common prior (Harsanyi), so the chance
that the pair is (rt, bt) is p_red[rt] * p_blue[bt].
"""
from __future__ import annotations

import copy
import itertools

import numpy as np
import pandas as pd

LEVELS = ["High", "Medium", "Low"]
RED_ACTIONS = ["Attack", "Hold"]
BLUE_ACTIONS = ["Defend", "Withdraw", "Counterattack"]
OUTCOMES = [f"{r}/{b}" for r in RED_ACTIONS for b in BLUE_ACTIONS]
DEFAULT_SCORES = {"High": 3.0, "Medium": 2.0, "Low": 1.0}
TOL = 1e-9


def pair_name(red_type: str, blue_type: str) -> str:
    return f"Red {red_type} vs Blue {blue_type}"


PAIRS = [pair_name(r, b) for r in LEVELS for b in LEVELS]


# ----------------------------------------------------------------- payoffs / config
def generate_payoffs(scores: dict) -> dict:
    """Default payoffs from capability scores.  d = Red score - Blue score.

    Fighting pays the stronger side and costs both; the weaker side's best reply to an
    attack is to withdraw only if it is badly outmatched; a clearly stronger Blue is
    tempted to counterattack."""
    out = {}
    for rt in LEVELS:
        for bt in LEVELS:
            d = scores[rt] - scores[bt]
            cells = {
                "Attack/Defend": [2 * d - 1.5, -2 * d - 2],
                "Attack/Withdraw": [5, -5],
                "Attack/Counterattack": [3 * d - 4, -3 * d - 2.5],
                "Hold/Defend": [0, -1],
                "Hold/Withdraw": [1, -2],
                "Hold/Counterattack": [2 * d - 3.5, -2 * d - 2.5],
            }
            out[pair_name(rt, bt)] = {k: [round(float(v[0]), 1), round(float(v[1]), 1)]
                                      for k, v in cells.items()}
    return out


def default_config() -> dict:
    return {
        "scores": dict(DEFAULT_SCORES),
        "payoffs": generate_payoffs(DEFAULT_SCORES),
        # raw weights, normalised later
        "red_belief": {"High": 30, "Medium": 40, "Low": 30},    # Red's belief about Blue
        "blue_belief": {"High": 40, "Medium": 40, "Low": 20},   # Blue's belief about Red
        "fog": 0.0,
    }


def payoff_arrays(payoffs: dict) -> tuple[np.ndarray, np.ndarray]:
    PR = np.zeros((3, 3, 2, 3))
    PB = np.zeros((3, 3, 2, 3))
    for i, rt in enumerate(LEVELS):
        for j, bt in enumerate(LEVELS):
            cell = payoffs[pair_name(rt, bt)]
            for a, ra in enumerate(RED_ACTIONS):
                for b, ba in enumerate(BLUE_ACTIONS):
                    PR[i, j, a, b], PB[i, j, a, b] = cell[f"{ra}/{ba}"]
    return PR, PB


# ----------------------------------------------------------------- beliefs
def normalise(weights) -> np.ndarray:
    w = np.array([weights[k] for k in LEVELS], dtype=float) if isinstance(weights, dict) \
        else np.asarray(weights, dtype=float)
    w = np.clip(w, 0, None)
    return w / w.sum() if w.sum() > 0 else np.full(3, 1 / 3)


def apply_fog(p: np.ndarray, fog: float) -> np.ndarray:
    """Extra uncertainty: blend the belief toward 'completely unsure' (1/3 each)."""
    return (1 - fog) * np.asarray(p) + fog * np.full(3, 1 / 3)


def beliefs(cfg: dict, fog: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(Red's belief about Blue, Blue's belief about Red) after normalising and fog."""
    f = cfg["fog"] if fog is None else fog
    return (apply_fog(normalise(cfg["red_belief"]), f),
            apply_fog(normalise(cfg["blue_belief"]), f))


# ----------------------------------------------------------------- utilities
def red_util(PR: np.ndarray, t: int, s_blue) -> np.ndarray:
    """U[b, a]: Red type t's payoff for action a against Blue type b playing s_blue[b]."""
    return np.array([[PR[t, b, a, s_blue[b]] for a in range(2)] for b in range(3)])


def blue_util(PB: np.ndarray, b: int, s_red) -> np.ndarray:
    """U[t, a]: Blue type b's payoff for action a against Red type t playing s_red[t]."""
    return np.array([[PB[t, b, s_red[t], a] for a in range(3)] for t in range(3)])


def expected_utility(U: np.ndarray, belief: np.ndarray) -> np.ndarray:
    """Belief-weighted utility of each action (U is opponent-type x own-action)."""
    return np.asarray(belief) @ U


# ----------------------------------------------------------------- equilibrium
RED_STRATS = list(itertools.product(range(2), repeat=3))
BLUE_STRATS = list(itertools.product(range(3), repeat=3))


def _profile(PR, PB, p_blue, p_red, i, j) -> dict:
    sR, sB = RED_STRATS[i], BLUE_STRATS[j]
    red_int = [float(sum(p_blue[b] * PR[t, b, sR[t], sB[b]] for b in range(3))) for t in range(3)]
    blue_int = [float(sum(p_red[t] * PB[t, b, sR[t], sB[b]] for t in range(3))) for b in range(3)]
    return {"red": sR, "blue": sB, "red_interim": red_int, "blue_interim": blue_int,
            "red_ev": float(np.dot(p_red, red_int)), "blue_ev": float(np.dot(p_blue, blue_int))}


def solve(PR, PB, p_blue, p_red) -> dict:
    """Pure-strategy Bayesian Nash equilibria by exhaustive check of all 8 x 27 strategy
    pairs.  If none exists, returns the pair with the smallest regret (an epsilon-equilibrium)."""
    UR = np.array([[[sum(p_blue[b] * PR[t, b, a, sB[b]] for b in range(3)) for a in range(2)]
                    for sB in BLUE_STRATS] for t in range(3)])            # (3, 27, 2)
    UB = np.array([[[sum(p_red[t] * PB[t, b, sR[t], a] for t in range(3)) for a in range(3)]
                    for sR in RED_STRATS] for b in range(3)])             # (3, 8, 3)
    regret = np.zeros((len(RED_STRATS), len(BLUE_STRATS)))
    for i, sR in enumerate(RED_STRATS):
        for j, sB in enumerate(BLUE_STRATS):
            regret[i, j] = max(
                max(UR[t, j].max() - UR[t, j, sR[t]] for t in range(3)),
                max(UB[b, i].max() - UB[b, i, sB[b]] for b in range(3)))
    pure = [(i, j) for i, j in zip(*np.where(regret <= TOL))]
    if pure:
        eqs = [_profile(PR, PB, p_blue, p_red, i, j) for i, j in pure]
        primary = max(eqs, key=lambda e: e["red_ev"] + e["blue_ev"])
        return {"kind": "pure", "equilibria": eqs, "primary": primary, "epsilon": 0.0}
    i, j = np.unravel_index(np.argmin(regret), regret.shape)
    prof = _profile(PR, PB, p_blue, p_red, i, j)
    return {"kind": "approximate", "equilibria": [prof], "primary": prof,
            "epsilon": float(regret[i, j])}


def analyze(cfg: dict, fog: float | None = None) -> dict:
    PR, PB = payoff_arrays(cfg["payoffs"])
    p_blue, p_red = beliefs(cfg, fog)
    return {"PR": PR, "PB": PB, "p_blue": p_blue, "p_red": p_red,
            **solve(PR, PB, p_blue, p_red)}


def strategy_text(strat, actions) -> str:
    return " / ".join(actions[a] for a in strat)


# ----------------------------------------------------------------- transition curves
def belief_path(current: np.ndarray, vary: int, x: float) -> np.ndarray:
    """Set P(type `vary`) = x and split the remaining 1-x over the other two types in
    the same ratio as the current belief (equally if both are zero)."""
    others = [k for k in range(3) if k != vary]
    rest = np.array([current[k] for k in others], dtype=float)
    rest = rest / rest.sum() if rest.sum() > 0 else np.array([0.5, 0.5])
    p = np.zeros(3)
    p[vary] = x
    p[others] = (1 - x) * rest
    return p


def transition_curve(U: np.ndarray, actions: list[str], current: np.ndarray,
                     vary: int, n: int = 201) -> tuple[pd.DataFrame, list[dict]]:
    """Expected utility of each action as the belief in one type moves from 0 to 1, and
    the points where the best action changes."""
    xs = np.linspace(0, 1, n)
    eu = np.array([belief_path(current, vary, x) @ U for x in xs])     # (n, actions)
    df = pd.DataFrame(eu, columns=actions)
    df.insert(0, "x", xs)
    best = eu.argmax(axis=1)
    switches = []
    for k in range(1, n):
        if best[k] != best[k - 1]:
            a, b = best[k - 1], best[k]
            d0 = eu[k - 1, a] - eu[k - 1, b]
            d1 = eu[k, a] - eu[k, b]
            frac = d0 / (d0 - d1) if abs(d0 - d1) > 1e-12 else 0.5
            switches.append({"x": float(xs[k - 1] + frac * (xs[k] - xs[k - 1])),
                             "from": actions[a], "to": actions[b]})
    return df, switches


def best_action_grid(U: np.ndarray, n: int = 21) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best action over every belief (P(High), P(Medium), P(Low) = rest). Cells that are
    not valid probabilities are NaN."""
    xs = np.linspace(0, 1, n)
    z = np.full((n, n), np.nan)
    for r, pm in enumerate(xs):
        for c, ph in enumerate(xs):
            if ph + pm <= 1 + 1e-9:
                p = np.array([ph, pm, max(0.0, 1 - ph - pm)])
                z[r, c] = float((p @ U).argmax())
    return xs, xs, z


# ----------------------------------------------------------------- sensitivity
def fog_sweep(cfg: dict, n: int = 21) -> pd.DataFrame:
    """Re-solve the equilibrium as extra uncertainty goes from 0 to 1."""
    rows = []
    for f in np.linspace(0, 1, n):
        r = analyze(cfg, fog=float(f))
        p = r["primary"]
        rows.append({"fog": float(f), "red_ev": p["red_ev"], "blue_ev": p["blue_ev"],
                     "kind": r["kind"], "n_eq": len(r["equilibria"]),
                     "red_strategy": strategy_text(p["red"], RED_ACTIONS),
                     "blue_strategy": strategy_text(p["blue"], BLUE_ACTIONS)})
    return pd.DataFrame(rows)
