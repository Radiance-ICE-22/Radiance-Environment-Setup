#!/usr/bin/env python3
"""
svnet_route.py — how closely do a cohort's stored flights follow the course, and how much clearance do they lose?

    python svnet_route.py fly_swivel_chair fly_cart [--pilot Maverick_cn] [--solid]

CPU, seconds. Reads the 43 evaluation flights of each cohort (svnet_eval.py: clean, and nominal, challenged and extreme
on seeds 0 and 1). Every flown position is compared with the nearest point of the course, so being early or late does
not count, only being beside the route:

  off    distance to the course (m), largest per flight
  lost   the course's gap there minus the flight's gap (m), largest per flight where the course has under 0.5 m; the
         gap is svnet_contact.py's. A flight touches the scenery when it loses all of the gap at one place.

The second table does the same for each leg between two keyframes. --solid measures the flights against the splat's
solid Gaussians too, which also cover plain walls (needs the kitchen environment and the scene's semantic table).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import svnet_contact as sc  # noqa: E402

NEAR = 0.5         # m: clearance only matters where the course has less than this
SKIP = ("offset", "scale", "check")                         # trial evaluations: not the 43 flights


def evaluations(root, cohort, pilot):
    """(name, record, saved flights) of the cohort's standard evaluations."""
    import torch
    for k, e in json.load(open(root / f".svnet_pipeline_state/{cohort}/evals.json")).items():
        f = root / "SousVide" / e["dir"] / f"{pilot}.pt"
        if e["method"].startswith("eval_") and e["seed"] in (0, 1) and pilot in e["pilots"] \
                and not any(s in k for s in SKIP) and f.exists():
            yield k, e, torch.load(f, map_location="cpu")


def follow(tr, tree):
    """One flight against its course: time of the nearest course point, distance to it, both gaps (arrays over time)."""
    from scipy.spatial import cKDTree
    P, U = np.asarray(tr["Xro"], float)[:, :3], np.asarray(tr["tXUd"], float)
    U = U if U.shape[0] < U.shape[1] else U.T
    off, i = cKDTree(U[1:4].T).query(P)
    return dict(t=U[0][i], off=off, P=P, course=sc_gap(tree, U[1:4].T)[i], gap=sc_gap(tree, P))


def sc_gap(tree, P):
    return tree.query(P, k=sc.K)[0][:, -1] - sc.BODY


def lost(f):
    """Most clearance a flight loses where the course is near something; None if it never is."""
    near = f["course"] < NEAR
    return float((f["course"] - f["gap"])[near].max()) if near.any() else None


def solid_gap(root, scene):
    """f(points) = distance to the nearest solid voxel of the splat minus the 0.19 m sphere (within ~2 cm)."""
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("semantics", "semantics/scripts")]
    import critique_view_exact as cv
    from radiance_semantics import query as q
    from scipy.spatial import cKDTree
    grid = q.solid_grid(cv.read_table(cv.find_scene_run(root, scene).backend_dir("lift", "")))
    ijk = np.argwhere(grid.full.reshape(grid.dims))
    tree = cKDTree(grid.lo + (ijk + 0.5) * grid.cell)
    return lambda P: tree.query(q.to_splat(P))[0] - sc.BODY - grid.cell / 2


def report(root, cohort, pilot, solid=False):
    F, R, tree, hard, course = [], [], None, None, None
    for k, e, flights in evaluations(root, cohort, pilot):
        if tree is None:
            tree = sc.scenery(root, e["scene"])
            hard = solid_gap(root, e["scene"]) if solid else None
            course = json.load(open(root / f"SousVide/configs/courses/{e['course']}.json"))
        for tr, r in zip(flights, e["pilots"][pilot]["rollouts"]):
            F.append(dict(follow(tr, tree), method=e["method"]))
            R.append(r)
    if not F:
        print(f"{cohort}: no stored flights of {pilot}")
        return None
    L = np.array([x for x in map(lost, F) if x is not None])
    off = np.array([f["off"].max() for f in F])
    print(f"\n{cohort}, {pilot}, {len(F)} flights: on schedule {sum(r['ok'] for r in R)}, own clock "
          f"{sum(r['ok_own'] for r in R)}, touch {sum(r['touch'] for r in R)}; course gap {min(f['course'].min() for f in F):.3f} m, "
          f"smallest flown {min(r['gap_min_m'] for r in R):.3f} m; end at most {max(r['end_dist_m'] for r in R):.2f} m from the goal")
    q = lambda x: " / ".join(f"{v:.2f}" for v in (*np.percentile(x, [50, 90]), x.max()))  # noqa: E731
    print(f"  median / 90 % / worst flight: off {q(off)} m, lost {q(L) if len(L) else '-'} m")
    kf = course["waypoints"]["keyframes"]
    names, t = list(kf), [v["t"] for v in kf.values()]
    print(f"  {'leg':20s} {'course gap':>10s}   off, median/90 %/worst    gap flown, median/worst   touch")
    for a, b, na, nb in zip(t, t[1:], names, names[1:]):
        M = [(f, (f["t"] >= a) & (f["t"] <= b)) for f in F]
        M = [(f, m) for f, m in M if m.any()]
        if not M or kf[na]["fo"][0][0] == kf[nb]["fo"][0][0] and kf[na]["fo"][1][0] == kf[nb]["fo"][1][0]:
            continue                                         # a hover: the nearest course point is its start
        g = np.array([f["gap"][m].min() for f, m in M])
        print(f"  {na + ' → ' + nb:20s} {min(f['course'][m].min() for f, m in M):8.2f} m   "
              f"{q(np.array([f['off'][m].max() for f, m in M])):>22s}   {np.median(g):14.2f} / {g.min():.2f}   {(g < 0).sum():8d}")
    if hard:
        h = np.array([hard(f["P"]).min() for f in F])
        print(f"  against solid Gaussians: flown gap median {np.median(h):.2f} m, smallest {h.min():.2f} m, flights below 0: {(h < 0).sum()}")
    return dict(flights=F, scores=R, lost=L, off=off)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cohorts", nargs="+")
    ap.add_argument("--project-root", type=Path, default=Path.home() / "Radiance/figs")
    ap.add_argument("--pilot", default="Maverick_cn")
    ap.add_argument("--solid", action="store_true")
    a = ap.parse_args()
    for c in a.cohorts:
        report(a.project_root, c, a.pilot, a.solid)
