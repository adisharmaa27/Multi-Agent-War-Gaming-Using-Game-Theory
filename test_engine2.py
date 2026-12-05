import itertools

import numpy as np
import pytest

import engine2 as E


def test_payoffs_cover_all_nine_pairs_and_six_outcomes():
    p = E.generate_payoffs(E.DEFAULT_SCORES)
    assert set(p) == set(E.PAIRS) and len(E.PAIRS) == 9
    for cell in p.values():
        assert set(cell) == set(E.OUTCOMES) and all(len(v) == 2 for v in cell.values())


def test_stronger_red_does_better_in_a_fight():
    p = E.generate_payoffs(E.DEFAULT_SCORES)
    hi = p["Red High vs Blue Low"]["Attack/Defend"][0]
    lo = p["Red Low vs Blue High"]["Attack/Defend"][0]
    assert hi > lo


def test_normalise_and_fog():
    assert E.normalise({"High": 30, "Medium": 40, "Low": 30}) == pytest.approx([.3, .4, .3])
    assert E.normalise([0, 0, 0]) == pytest.approx([1 / 3] * 3)
    p = np.array([1.0, 0, 0])
    assert E.apply_fog(p, 0) == pytest.approx(p)
    assert E.apply_fog(p, 1) == pytest.approx([1 / 3] * 3)
    assert E.apply_fog(p, 0.5).sum() == pytest.approx(1)


def test_expected_utility_matches_hand_calculation():
    U = np.array([[2.0, 0.0], [-1.0, 1.0], [4.0, -2.0]])        # opponent type x action
    eu = E.expected_utility(U, np.array([0.5, 0.25, 0.25]))
    assert eu[0] == pytest.approx(0.5 * 2 + 0.25 * -1 + 0.25 * 4)
    assert eu[1] == pytest.approx(0.25 * 1 + 0.25 * -2)


def _is_equilibrium(PR, PB, p_blue, p_red, sR, sB):
    """Independent check written without the solver's tables."""
    for t in range(3):
        mine = [sum(p_blue[b] * PR[t, b, a, sB[b]] for b in range(3)) for a in range(2)]
        if mine[sR[t]] < max(mine) - 1e-9:
            return False
    for b in range(3):
        mine = [sum(p_red[t] * PB[t, b, sR[t], a] for t in range(3)) for a in range(3)]
        if mine[sB[b]] < max(mine) - 1e-9:
            return False
    return True


def test_every_reported_equilibrium_is_a_real_equilibrium():
    for hb, hr in itertools.product([0, 30, 70], repeat=2):
        cfg = E.default_config()
        cfg["red_belief"] = {"High": hb, "Medium": 20, "Low": 100 - hb - 20}
        cfg["blue_belief"] = {"High": hr, "Medium": 20, "Low": 100 - hr - 20}
        r = E.analyze(cfg)
        if r["kind"] == "pure":
            for e in r["equilibria"]:
                assert _is_equilibrium(r["PR"], r["PB"], r["p_blue"], r["p_red"], e["red"], e["blue"])


def test_solver_finds_all_equilibria():
    """Brute-force enumeration with the independent checker must agree on the count."""
    r = E.analyze(E.default_config())
    found = sum(_is_equilibrium(r["PR"], r["PB"], r["p_blue"], r["p_red"], sR, sB)
                for sR in E.RED_STRATS for sB in E.BLUE_STRATS)
    assert found == len(r["equilibria"])


def test_primary_has_best_joint_payoff():
    for hb in (10, 50, 90):
        cfg = E.default_config()
        cfg["red_belief"] = {"High": hb, "Medium": 5, "Low": 95 - hb}
        r = E.analyze(cfg)
        best = max(e["red_ev"] + e["blue_ev"] for e in r["equilibria"])
        assert r["primary"]["red_ev"] + r["primary"]["blue_ev"] == pytest.approx(best)


def test_interim_payoffs_average_to_ex_ante():
    r = E.analyze(E.default_config())
    p = r["primary"]
    assert p["red_ev"] == pytest.approx(float(np.dot(r["p_red"], p["red_interim"])))
    assert p["blue_ev"] == pytest.approx(float(np.dot(r["p_blue"], p["blue_interim"])))


def test_no_pure_equilibrium_falls_back_to_epsilon():
    """Matching pennies on Attack/Hold vs Defend/Withdraw for every type; Counterattack is awful."""
    PR = np.zeros((3, 3, 2, 3))
    PB = np.zeros((3, 3, 2, 3))
    for t, b in itertools.product(range(3), repeat=2):
        PR[t, b, :, :2] = [[1, -1], [-1, 1]]
        PB[t, b, :, :2] = -PR[t, b, :, :2]
        PR[t, b, :, 2], PB[t, b, :, 2] = -9, -9
    res = E.solve(PR, PB, np.full(3, 1 / 3), np.full(3, 1 / 3))
    assert res["kind"] == "approximate" and res["epsilon"] > 0


def test_transition_threshold_matches_algebra():
    U = np.array([[2.0, 0.0], [2.0, 0.0], [-3.0, 1.0]])         # only the Low type matters
    cur = np.array([0.5, 0.0, 0.5])
    df, sw = E.transition_curve(U, ["A", "B"], cur, vary=2)     # vary P(Low)=x, rest all High
    # EU(A) = 2(1-x) - 3x = 2 - 5x ; EU(B) = x ; equal at x = 1/3
    assert len(sw) == 1 and sw[0]["x"] == pytest.approx(1 / 3, abs=1e-3)
    assert sw[0]["from"] == "A" and sw[0]["to"] == "B"


def test_belief_path_sums_to_one_and_keeps_ratio():
    p = E.belief_path(np.array([0.2, 0.6, 0.2]), vary=0, x=0.5)
    assert p.sum() == pytest.approx(1) and p[0] == 0.5
    assert p[1] / p[2] == pytest.approx(3)


def test_best_action_grid_masks_invalid_beliefs():
    U = np.array([[1.0, 0], [0, 1.0], [0, 0.5]])
    xs, ys, z = E.best_action_grid(U, n=11)
    assert np.isnan(z[10, 10]) and not np.isnan(z[0, 0])


def test_fog_sweep_shape_and_columns():
    df = E.fog_sweep(E.default_config(), n=5)
    assert len(df) == 5 and {"fog", "red_ev", "blue_ev", "red_strategy"} <= set(df.columns)
