"""figs/svnet_patches.py's thrust-gain estimate from the vertical speed (no GPU, no upstream)."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

FIGS = Path(__file__).resolve().parents[3] / "figs"
if not (FIGS / "svnet_patches.py").exists():
    pytest.skip("figs/svnet_patches.py not in this checkout", allow_module_level=True)
sys.path.insert(0, str(FIGS))
import svnet_patches as sp  # noqa: E402

sys.path.remove(str(FIGS))


def fly(est, c, seconds, noise=0.0, tilt=0.3, sign=1.0, rng=random.Random(0)):
    vz, u, dt = 0.0, [-9.81 / c], 0.05
    for i in range(int(seconds / dt) + 1):
        t = i * dt
        a = tilt * math.sin(t)
        x = [0, 0, 0, 0, 0, vz + rng.gauss(0, noise), sign * math.sin(a / 2), 0, 0, sign * math.cos(a / 2)]
        est.update(t, x, u)
        u = [-9.81 / c * (1 + 0.2 * math.sin(3 * t))]
        n = 50                                         # the plant, finely integrated
        for j in range(n):
            vz += (9.81 + c * u[0] * math.cos(tilt * math.sin(t + j * dt / n))) * dt / n


def test_measures_c_for_any_frame_and_attitude_sign():
    for c in (14.0, 22.0, 39.0):
        for sign in (1.0, -1.0):
            est = sp.VelocityC()
            fly(est, c, 3.0, sign=sign)
            assert est.estimate()[0] == pytest.approx(c, rel=0.005)
            assert est.h[-1][0] - est.h[0][0] == pytest.approx(2.0, abs=0.06)


def test_noise_and_reset():
    errs = []
    for k in range(50):
        est = sp.VelocityC()
        fly(est, 30.0, 1.0, noise=0.03, rng=random.Random(k))
        errs.append(abs(est.estimate()[0] / 30.0 - 1))
    assert sorted(errs)[47] < 0.015
    est.reset()
    assert est.estimate() is None


def test_a_new_flight_starts_over():
    est = sp.VelocityC()
    fly(est, 20.0, 1.0)
    fly(est, 30.0, 1.0)
    assert est.estimate()[0] == pytest.approx(30.0, rel=0.005)


def test_fuse():
    assert sp.fuse(20.0, None) == 20.0
    assert sp.fuse(20.0, (22.0, 0.005)) == pytest.approx(22.0, abs=0.03)       # a good measurement wins
    assert sp.fuse(20.0, (30.0, 0.5)) == pytest.approx(20.0, abs=0.15)         # a poor one does not


def test_velocity_is_the_default_and_can_be_turned_off(monkeypatch):
    monkeypatch.delenv("SVNET_C_EST", raising=False)
    assert sp.c_est() == "velocity"
    monkeypatch.setenv("SVNET_C_EST", "histnet")
    assert sp.c_est() == "histnet"
