"""Fly to's route planner (figs/route_plan.py) on made-up rooms, and its path against FiGS's own solver."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fly_to as ft  # noqa: E402
import route_plan as rp  # noqa: E402

BOX = {"lo": [0.0, -1.5, -1.5], "hi": [5.0, 1.5, -0.8]}
START, GOAL, FACE = [0.3, 0.0, -1.1], [4.7, 0.0, -1.1], [5.7, 0.0, -1.1]


@pytest.fixture(autouse=True)
def small_search(monkeypatch):
    """These rooms need no 300 rounds."""
    monkeypatch.setattr(rp, "ROUNDS", 60)
    monkeypatch.setattr(rp, "MAX_VIA", 2)


def wall(x, y0, y1, z=(-3.0, 0.0), step=0.08):
    y, z = np.meshgrid(np.arange(y0, y1, step), np.arange(*z, step))
    return np.stack([np.full(y.size, x), y.ravel(), z.ravel()], 1)


def planner(*parts):
    return rp.Planner(cKDTree(np.vstack([[[99.0, 99.0, 99.0]] * 5, *parts])), BOX)


def keyframes(vias):
    c = ft.course_through(START, vias, GOAL, FACE)[0]["waypoints"]["keyframes"]
    ft.add_hold(c)
    return c


def test_the_fast_path_is_the_one_figs_flies():
    pytest.importorskip("figs")
    from figs.tsplines.min_time_snap import MinTimeSnap
    for vias in ([], [[1.0, 0.8, -1.4]], [[0.9, 0.9, -1.3], [3.4, -0.7, -0.9]]):       # legs of unequal length
        kf = keyframes(vias)
        T, F = MinTimeSnap({"keyframes": kf}, 20, None, False).get_desired_trajectory()
        t, P, v = (x[0] for x in rp.smooth_paths([kf, kf], 2))
        m = T <= t[-1]
        assert np.abs(PchipInterpolator(t, P)(T[m]) - F[m, :3, 0]).max() < 2e-3
        assert np.abs(PchipInterpolator(t, v)(T[m]) - F[m, :3, 1]).max() < 5e-3
        yaw = rp.smooth_paths([kf], rows=(3,), least=2)[1][0, :, 0]
        assert np.abs(PchipInterpolator(t, yaw)(T[m]) - F[m, 3, 0]).max() < 2e-3


def test_open_space_is_flown_straight():
    course, dist, t, vias = ft.route(START, GOAL, FACE, BOX, planner())
    kf = course["waypoints"]["keyframes"]
    assert vias == [] and list(kf) == ["start", "goal", "goal_hold"] and dist == pytest.approx(4.4)
    assert kf["goal_hold"]["t"] == t == pytest.approx(kf["goal"]["t"] + 2.0)


def test_goes_around_two_walls_and_measures_the_course_with_its_hover():
    pl = planner(wall(1.8, -3, 0.5), wall(3.4, -0.5, 3))                                  # a slalom
    course, _d, _t, vias = ft.route(START, GOAL, FACE, BOX, pl)
    kf = course["waypoints"]["keyframes"]
    P = rp.smooth_paths([kf])[1][0]
    assert list(kf)[-1] == "goal_hold" and 1 <= len(vias) <= rp.MAX_VIA
    straight = pl.gap(rp.smooth_paths([keyframes([])])[1][0]).min()
    assert straight < 0 and pl.gap(P).min() > 0.25
    assert np.allclose(P[0], START) and np.allclose(P[-1], GOAL)
    assert (P > np.array(BOX["lo"]) - rp.OUT - 0.01).all() and (P < np.array(BOX["hi"]) + rp.OUT + 0.01).all()
    t = [k["t"] for k in kf.values()]
    assert min(np.diff(t)) >= rp.MIN_DT
    assert ft.route(START, GOAL, FACE, BOX, pl)[0] == course                              # the same answer every time


def test_a_tight_goal_does_not_spoil_the_rest_of_the_route():
    """The goal itself has 0.15 m: nothing can change that, but the wall on the way is still passed with room."""
    shelf = wall(GOAL[0] + 0.15 + rp.BODY, -0.3, 0.3)
    pl = planner(wall(2.5, -3, 0.5), shelf)
    a = pl.anchors([START, GOAL])
    assert a[1][1] == pytest.approx(0.15, abs=0.02)
    course = ft.route(START, GOAL, FACE, BOX, pl)[0]
    P = rp.smooth_paths([course["waypoints"]["keyframes"]])[1][0]
    lack, least, _length, strain = (x[0] for x in pl.measure([[course]], a, exact=True))
    assert lack < 0.05 and strain < 0.05 and least == pytest.approx(pl.gap(P).min())
    assert pl.gap(P[P[:, 0] < 4.2]).min() > 0.25


def test_via_points_on_one_spot_are_no_course():
    pl = planner()
    c = ft.course_through(START, [[2.0, 0.0, -1.1]] * 2, GOAL, FACE)[0]
    assert np.isinf(pl.measure([[c]], [])[0][0])


def test_gaps_from_the_grid_are_close_and_exact_outside_it():
    pl = planner(wall(1.8, -3, 0.5))
    P = np.random.default_rng(0).uniform([-0.2, -1.7, -1.7], [5.2, 1.7, -0.6], (400, 3))
    assert np.abs(pl.gap_fast(P) - pl.gap(P)).max() < 0.03
    far = np.array([[1.8, -2.9, -1.0], [9.0, 0.0, -1.0]])
    assert np.allclose(pl.gap_fast(far), pl.gap(far))


def test_several_goals_are_planned_on_the_courses_that_are_flown():
    """Stop behind a wall, then come back: no leg's own course (the one its student trains on) may touch either."""
    pl = planner(wall(2.5, -3, 0.5))
    goals = [{"phrase": "shelf", "stop": True, "goal": {"approach": [4.5, -0.6, -1.1], "position": [5.5, -0.6, -1.1]}}]
    pts = ft.plan_points(START, goals, True, 1.0, pl)
    pts, n = ft.refine_points(pts, pl)
    courses = ft.flown(pts)
    assert len(courses) == 3 and [p["name"] for p in pts if p["kind"] != "via"] == ["start", "goal1", "end"]
    for c in courses:
        assert pl.gap(rp.smooth_paths([c["waypoints"]["keyframes"]])[1][0]).min() > 0.25
    hops = ft.hop_summary(pts, goals, pl)
    assert [h["to"] for h in hops] == ["shelf", "start"] and all(h["vias"] and h["min_gap_m"] > 0.25 for h in hops)
