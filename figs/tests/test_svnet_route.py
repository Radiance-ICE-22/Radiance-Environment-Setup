"""svnet_route.py: distance to the course and clearance lost, on flights whose answer is known."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
cKDTree = pytest.importorskip("scipy.spatial").cKDTree
import svnet_route as sr  # noqa: E402

T = np.linspace(0, 5, 101)


def flight(shift=(0, 0, 0), late=0.0):
    """Course: 5 m along x at 1 m/s. Flight: the same path, moved sideways and late."""
    course = np.zeros((18, len(T)))
    course[0], course[1] = T, T
    x = np.zeros((10, len(T)))
    x[0] = np.clip(T - late, 0, None)
    x[:3] += np.array(shift, float)[:, None]
    return {"Tro": T, "Xro": x.T, "tXUd": course}


def wall(y):
    """Dense points on a wall beside the course, from x = 2 to 3."""
    g = np.stack(np.meshgrid(np.linspace(2, 3, 101), [y], np.linspace(-.5, .5, 101)), -1).reshape(-1, 3)
    return cKDTree(g)


def test_late_flight_on_the_route_loses_nothing():
    f = sr.follow(flight(late=1.0), wall(0.5))
    assert f["off"].max() < 1e-6 and abs(sr.lost(f)) < 1e-6


@pytest.mark.parametrize("side", (0.1, 0.35))
def test_sideways_flight_loses_what_it_moves(side):
    f = sr.follow(flight(shift=(0, side, 0)), wall(0.5))
    assert f["off"].max() == pytest.approx(side, abs=1e-6)
    assert sr.lost(f) == pytest.approx(side, abs=0.02)
    assert (f["gap"].min() < 0) == (side > 0.31)              # the course has 0.5 - 0.19 m: gone at 0.31 m


def test_far_from_everything_there_is_nothing_to_lose():
    assert sr.lost(sr.follow(flight(shift=(0, 0.3, 0)), wall(3.0))) is None


def test_course_array_may_be_stored_either_way_round():
    tr = flight(shift=(0, 0.1, 0))
    other = dict(tr, tXUd=tr["tXUd"].T)
    assert np.allclose(sr.follow(tr, wall(0.5))["off"], sr.follow(other, wall(0.5))["off"])
