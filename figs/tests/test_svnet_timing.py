"""Timing report (figs/svnet_timing.py) on made-up flights: a pure time shift is a lead, not a wrong place."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import svnet_timing as st  # noqa: E402


def course(T=8.0, hover=2.0, hz=20):
    """5 m along x from rest to rest, then a hover."""
    t = np.arange(0, T + hover + 1e-9, 1 / hz)
    r = np.clip(t / T, 0, 1)
    X = np.zeros((len(t), 15))
    X[:, 0], X[:, 1], X[:, 10] = t, 5 * (10 * r**3 - 15 * r**4 + 6 * r**5), 1
    X[:, 4] = np.gradient(X[:, 1], t)
    return X


def flight(X, lead=0.0, side=0.0, q=(0, 0, 0, 1)):
    x = np.zeros((len(X), 10))
    x[:, 0], x[:, 1], x[:, 6:10] = np.interp(X[:, 0] + lead, X[:, 0], X[:, 1]), side, q
    return {"Tro": X[:, 0].copy(), "Xro": x, "tXUd": X}


@pytest.mark.parametrize("lead", [-0.8, 0.0, 0.6])
def test_a_time_shift_is_found_and_leaves_no_error_on_its_own_clock(lead):
    tr = flight(course(), lead, side=0.1)
    assert st.lead_at(tr, [1.0, 2.5, 4.0]) == pytest.approx([lead] * 3, abs=0.03)
    assert st.own_clock_error(tr) == pytest.approx(0.1, abs=0.02)
    assert (st.worst_error(tr) > 0.3) is (lead != 0)


def test_a_flight_in_the_wrong_place_stays_wrong_and_one_that_stops_has_no_lead():
    X = course()
    assert st.own_clock_error(flight(X, side=1.5)) >= 1.5
    tr = flight(X)
    tr["Xro"][:, 0] = np.minimum(tr["Xro"][:, 0], 2.0)
    lead = st.lead_at(tr, [1.0, 4.0])
    assert lead[0] == pytest.approx(0, abs=0.03) and np.isnan(lead[1])


def test_forward_tilt_has_the_sign_of_the_push():
    a = np.radians(10) / 2                         # thrust is -z of the body: -10 deg about y leans it towards +x
    X = course()
    assert st.forward_tilt(flight(X, q=(0, -np.sin(a), 0, np.cos(a)))) == pytest.approx(10, abs=0.1)
    assert st.forward_tilt(flight(X, q=(np.sin(a), 0, 0, np.cos(a)))) == pytest.approx(0, abs=0.1)
