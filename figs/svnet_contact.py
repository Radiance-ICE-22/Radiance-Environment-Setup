#!/usr/bin/env python3
"""
svnet_contact.py — does a flight touch the scenery?

FiGS has no collisions: a drone flies through a shelf as if it were air, and neither pass of svnet_eval.py notices.
Here every flown position is measured against the scene's sparse points (SfM, sparse_pc.ply), exactly as
course_tools.py checks a course: gap = distance from the drone's centre to the 5th-nearest point, so that a lone stray
point does not count, minus the 0.19 m sphere around the drone (propeller guards included). Gap below 0 = contact.

An estimate in both directions: the sphere overstates a flat drone above and below a surface, and plain walls and
floors have few sparse points, so "no contact" is not proof of free space.

svnet_eval.py and svnet_sequence.py store it with every flight: gap_min_m, gap_t (s after the start), touch.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

BODY = 0.19        # m: the drone's bounding sphere, as fly_to.py's course check
K = 5              # the 5th-nearest sparse point, as course_tools.py --clearance-k
FIELDS = ("gap_min_m", "gap_t", "touch")


def scenery(root, scene):
    """KD-tree of a scene's sparse points in the course frame; None when the scene has too few or none."""
    from scipy.spatial import cKDTree

    from course_tools import read_ply, scene_files, to_course
    ply = scene_files(root, scene)[1]
    if not ply.exists():
        return None
    xyz = to_course(read_ply(ply)[0])
    return cKDTree(xyz) if len(xyz) >= K else None


def contact(tr, tree):
    """{"gap_min_m", "gap_t", "touch"} of one saved flight ({"Tro", "Xro"}); {} without scenery."""
    import numpy as np
    if tree is None:
        return {}
    T, P = np.asarray(tr["Tro"], float), np.asarray(tr["Xro"], float)[:, 0:3]
    ok = np.isfinite(P).all(1)
    if not ok.any():
        return {}
    gap = tree.query(P[ok], k=K)[0][:, -1] - BODY
    i = int(gap.argmin())
    return {"gap_min_m": round(float(gap[i]), 4), "gap_t": round(float(T[ok][i] - T[0]), 2),
            "touch": bool(gap[i] < 0)}                 # before rounding: -0.04 mm is a contact, not a gap of 0


def aggregate_contact(rows):
    """The contact part of a summary: flights that touch, passes that do not, gaps; empty if a flight was not measured."""
    import numpy as np
    if not rows or any("touch" not in r for r in rows):
        return {}
    g = np.array([r["gap_min_m"] for r in rows])
    return {"touch": sum(r["touch"] for r in rows), "success_clear": sum(r["ok"] and not r["touch"] for r in rows),
            "gap_min_m": {"median": round(float(np.median(g)), 4), "worst": round(float(g.min()), 4)}}
