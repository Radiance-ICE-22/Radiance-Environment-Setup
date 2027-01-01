"""Contacts with the scenery next to the scores (svnet_contact.py): measured, counted, never part of a pass."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import svnet_contact as sc  # noqa: E402
import svnet_eval as ev  # noqa: E402
from test_svnet_timing import course, flight  # noqa: E402


def write_ply(path, P):
    path.parent.mkdir(parents=True)
    path.write_text("ply\nformat ascii 1.0\n" + f"element vertex {len(P)}\n"
                    + "property float x\nproperty float y\nproperty float z\nend_header\n"
                    + "".join("%f %f %f\n" % tuple(p) for p in P))


@pytest.fixture
def scene(tmp_path):
    """A post of 20 points at (2.5, 0.3) beside the path along x, and one stray point right on the path."""
    from figs_pipeline import splat_to_course
    X = course(T=4.0)
    z = float(X[0, 3])
    post = np.c_[np.full(20, 2.5), np.full(20, 0.3), z + np.linspace(-0.05, 0.05, 20)]
    P = np.r_[post, [[1.0, 0.0, z]]]
    ply = tmp_path / "SousVide" / "gsplats" / "workspace" / "room" / "sparse_pc.ply"
    write_ply(ply, np.asarray(splat_to_course(P.T)).T)            # the file is in the splat frame; (x, -y, -z) undoes itself
    return tmp_path, X


def score(tr, tree):
    return {**ev.score_rollout(tr, 1.0, 0.5), **sc.contact(tr, tree)}


def test_gap_is_the_fifth_point_minus_the_sphere(scene):
    root, X = scene
    tree = sc.scenery(root, "room")
    past, through = score(flight(X), tree), score(flight(X, side=0.2), tree)
    assert past["gap_min_m"] == pytest.approx(0.3 - 0.19, abs=0.02) and not past["touch"]     # the stray point does not count
    assert through["touch"] and through["gap_min_m"] == pytest.approx(0.1 - 0.19, abs=0.02)
    by = tree.query(flight(X)["Xro"][:, :3], k=5)[0][:, -1].min()
    tr = {**flight(X), "Xro": flight(X)["Xro"] + 0.0}
    sc_body, sc.BODY = sc.BODY, by + 4e-5                                                     # 0.04 mm inside: still a contact
    try:
        assert sc.contact(tr, tree)["touch"] and sc.contact(tr, tree)["gap_min_m"] == 0
    finally:
        sc.BODY = sc_body
    at = np.abs(X[:, 1] - 2.5).argmin()
    assert through["gap_t"] == pytest.approx(X[at, 0] - X[0, 0], abs=0.15)
    assert through["ok"] and through["ok_own"]                                                # a contact changes no pass


def test_no_scenery_and_lost_flights(scene):
    root, X = scene
    assert sc.scenery(root, "elsewhere") is None and sc.contact(flight(X), None) == {}
    tr = flight(X, side=0.2)
    tr["Xro"][-3:] = np.nan                                                                    # a flight that diverged at the end
    assert sc.contact(tr, sc.scenery(root, "room"))["touch"]
    tr["Xro"][:] = np.inf
    assert sc.contact(tr, sc.scenery(root, "room")) == {}


def test_summary_and_rescoring(scene, capsys):
    root, X = scene
    tree = sc.scenery(root, "room")
    rows = [score(flight(X), tree), score(flight(X, side=0.2), tree), score(flight(X, side=1.2), tree)]
    s = ev.aggregate(rows)
    assert (s["success"], s["touch"], s["success_clear"]) == (2, 1, 1) and s["gap_min_m"]["worst"] < 0
    old = [{k: v for k, v in r.items() if k not in sc.FIELDS + ev.OWN} for r in rows]
    assert "touch" not in ev.aggregate(old) and "touch" not in ev.aggregate([rows[0], old[1]])
    got = ev.add_own(old, rows)
    assert [g["touch"] for g in got] == [False, True, False]
    assert all({k: g[k] for k in o} == o for g, o in zip(got, old))
    bare = [{k: v for k, v in r.items() if k not in sc.FIELDS} for r in rows]                   # a scene without sparse points
    assert not any(k in g for g in ev.add_own(old, bare) for k in sc.FIELDS)
    ev.print_summary({"c__m": {"pilots": {"new": {"summary": s}, "old": {"summary": ev.aggregate(old)}}}})
    new, line = capsys.readouterr().out.splitlines()[-2:]
    assert " 1/3   -0.0" in new and line.rstrip().endswith("-      -")
