"""The own-clock pass in svnet_eval.py's scores: it forgives a wrong time only, and is added without touching the rest."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import svnet_eval as ev  # noqa: E402
from test_svnet_timing import course, flight  # noqa: E402


def score(tr):
    return ev.score_rollout(tr, 1.0, 0.5)


def test_own_clock_forgives_a_wrong_time_only():
    X = course(T=4.0)
    on, early, off = score(flight(X)), score(flight(X, lead=1.0)), score(flight(X, side=1.2))
    assert on["ok"] and on["ok_own"] and on["lead_s"] == 0
    assert not early["ok"] and early["ok_own"] and early["lead_s"] == pytest.approx(1.0)
    assert not off["ok"] and not off["ok_own"]
    short = flight(X)
    short["Xro"][:, 0] = np.minimum(short["Xro"][:, 0], 4.3)        # stops 0.7 m before the goal
    assert not score(short)["ok_own"]
    stop = course(T=4.0, hover=4.0)                                 # 2.5 m, 2 s at rest, 2.5 m; the drone skips the rest
    s = np.interp(stop[:, 0], [0, 2, 4, 6], [0, 2.5, 2.5, 5])
    skipped = flight(stop)
    stop[:, 1], skipped["Xro"][:, 0] = s, np.interp(stop[:, 0], [0, 4], [0, 5])
    assert not score(skipped)["ok"] and not score(skipped)["ok_own"]


def test_summary_counts_it_and_old_scores_have_none(capsys):
    X = course(T=4.0)
    rows = [score(flight(X)), score(flight(X, lead=1.0))]
    s = ev.aggregate(rows)
    assert (s["success"], s["success_own"], s["lead_s"]["median"]) == (1, 2, 0.5)
    old = [{k: v for k, v in r.items() if k not in ev.OWN} for r in rows]
    assert "success_own" not in ev.aggregate(old)
    ev.print_summary({"c__m": {"pilots": {"new": {"summary": s}, "old": {"summary": ev.aggregate(old)}}}})
    new, old_line = capsys.readouterr().out.splitlines()[-2:]
    assert " 1/2   2/2" in new and " 1/2      -" in old_line


def test_rescoring_only_adds_and_refuses_other_flights():
    X = course(T=4.0)
    new = [score(flight(X, lead=1.0))]
    old = [{k: v for k, v in new[0].items() if k not in ev.OWN}]
    got = ev.add_own(old, new)
    assert {k: got[0][k] for k in old[0]} == old[0] and got[0]["ok_own"]
    with pytest.raises(ValueError, match="ta_max"):
        ev.add_own(old, [score(flight(X, lead=0.7))])
    with pytest.raises(ValueError, match="flights scored"):
        ev.add_own(old, new * 2)
