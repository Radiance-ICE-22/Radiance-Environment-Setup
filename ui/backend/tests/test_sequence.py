"""figs/svnet_sequence.py's sequencer and scoring, with fake students (no GPU, no upstream)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
FIGS = Path(__file__).resolve().parents[3] / "figs"
if not (FIGS / "svnet_sequence.py").exists():
    pytest.skip("figs/svnet_sequence.py not in this checkout", allow_module_level=True)
sys.path.insert(0, str(FIGS))
import svnet_sequence as sq  # noqa: E402

sys.path.remove(str(FIGS))


class Fake:
    hz = 20

    def __init__(self, n):
        self.n, self.calls, self.resets = n, [], 0

    def reset_memory(self, x0, *a, **kw):
        self.resets += 1
        self.calls = []

    def update_frame(self, frame):
        self.frame = frame

    def control(self, t, x, *a):
        self.calls.append(t)
        return self.n, {}


def fly(seq, speed, until=30.0):
    """Which pilot steers at each step, given speed(t)."""
    seq.reset_memory(np.zeros(10))
    out = []
    for i in range(int(until * 20)):
        x = np.zeros(10)
        x[3] = speed(i / 20)
        out.append(seq.control(i / 20, x, None, None, None, None)[0])
    return out


def test_holds_the_pause_whenever_the_drone_arrives():
    for arrive in (4.0, 5.0, 6.5):                        # early, on time, late; planned 5 s
        ps = [Fake(0), Fake(1)]
        seq = sq.Sequencer(ps, [5.0, 5.0], pause=1.0)
        out = fly(seq, lambda t: 0.0 if t < 0.5 or t > arrive else 1.0)
        (h,) = seq.handovers
        assert not h["timeout"] and h["rest_s"] == pytest.approx(1.0, abs=0.06)
        assert arrive + 1.0 <= h["t"] <= arrive + 1.6      # the pause plus the speed window
        assert out.index(1) == round(h["t"] * 20) and set(out[out.index(1):]) == {1}
        assert ps[1].resets == 1 and ps[1].calls[0] == pytest.approx(h["t"] - 1.0, abs=0.06)   # heard the pause


def test_rest_at_the_start_does_not_count_and_pause_restarts():
    seq = sq.Sequencer([Fake(0), Fake(1)], [5.0, 5.0], pause=1.0)
    fly(seq, lambda t: 0.0 if t < 2.5 or 4.0 < t < 4.8 or t > 5.4 else 1.0)
    assert seq.handovers[0]["t"] > 6.4 and not seq.handovers[0]["timeout"]


def test_timeout_and_max_time():
    seq = sq.Sequencer([Fake(0), Fake(1), Fake(2)], [5.0, 4.0, 3.0], pause=1.0, patience=3.0)
    fly(seq, lambda t: 1.0)
    assert [h["timeout"] for h in seq.handovers] == [True, True]
    assert [h["t"] for h in seq.handovers] == pytest.approx([9.0, 17.0])
    assert seq.max_time() == pytest.approx(20.0)
    seq.reset_memory(np.zeros(10))
    assert seq.k == 0 and seq.handovers == []


def _ref(x0, x1, T, hold):
    t = np.arange(0, T + hold + 1e-9, 0.05)
    p = x0 + (x1 - x0) * np.clip(t / T, 0, 1)
    return np.stack([t, p, 0 * t, 0 * t - 1.0], axis=1)


def test_scoring_restarts_the_clock_at_the_handover():
    refs = [_ref(0, 4, 4, 2), _ref(4, 0, 4, 2)]
    T = np.arange(0, 15 + 1e-9, 0.05)
    x = np.where(T < 9, np.clip(T, 0, 4), np.clip(4 - (T - 9), 0, 4))       # leaves the stop at 9 s, whenever planned
    X = np.zeros((len(T), 10))
    X[:, 0], X[:, 2] = x, -1.0
    good = {"Tro": T, "Xro": X, "handovers": [{"t": 9.0, "timeout": False, "rest_s": 1.0}]}
    r = sq.score_sequence(good, refs, 1.0, 0.5)
    assert r["ok"] and r["ta_max"] < 0.06 and r["stops_held"] == 1 and len(r["legs"]) == 2
    assert r["ok_own"] and r["own_ta_max"] <= r["ta_max"]
    slow = {**good, "Xro": X.copy()}                       # leg 1 leaves 1.5 s late, then keeps the course's speed
    slow["Xro"][:, 0] = np.where(T < 9, np.clip(T - 1.5, 0, 4), X[:, 0])
    r = sq.score_sequence(slow, refs, 1.0, 0.5)
    assert not r["ok"] and r["ok_own"] and r["legs"][0]["lead_s"] == pytest.approx(-1.5) and r["lead_s"] == 0
    late = {**good, "handovers": [{"t": 9.0, "timeout": True, "rest_s": 0.0}]}
    r = sq.score_sequence(late, refs, 1.0, 0.5)
    assert not r["ok"] and not r["ok_own"]                                                 # a missed stop stays a miss
    assert not sq.score_sequence({**good, "handovers": []}, refs, 1.0, 0.5)["ok"]         # never left the stop
    off = {**good, "Xro": X + np.r_[0, 0.7, np.zeros(8)]}
    assert not sq.score_sequence(off, refs, 1.0, 0.5)["ok"]                               # 0.7 m from the stop


def test_each_pilot_sees_the_attitude_in_its_training_sign():
    class Seen(Fake):
        def reset_memory(self, x0, *a, **kw):
            super().reset_memory(x0)
            self.q = [x0[6:10].copy()]

        def control(self, t, x, *a):
            self.q.append(x[6:10].copy())
            return super().control(t, x)

    q = np.array([0.0, 0.0, 0.6, 0.8])
    for timeout in (False, True):
        ps = [Seen(0), Seen(1), Seen(2)]
        seq = sq.Sequencer(ps, [5.0, 5.0, 5.0], pause=1.0, q0=[q, -q, q])
        x = np.r_[np.zeros(6), q]
        x[3] = 1.0 if timeout else 0.0
        seq.reset_memory(x)
        for i in range(int(20 * 20)):
            seq.control(i / 20, x, None, None, None, None)
        assert seq.k == 2
        for p, want in zip(ps, (q, -q, q)):
            assert np.allclose(p.q, want)
        assert np.allclose(x[6:10], q)                    # the simulator's own state is untouched
