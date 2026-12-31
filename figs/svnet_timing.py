#!/usr/bin/env python3
"""
svnet_timing.py — when do a cohort's saved flights gain or lose time against the course? (CPU, seconds)

svnet_eval.py's pass asks a flight to stay within 1 m of where the course is at the same moment. This script
separates "at the wrong time" from "in the wrong place", from the trajectories svnet_eval.py saved:

  lead          course time minus flight time where the drone passes a point of the path (s, + = early)
  own clock     largest distance to the course after the one constant time shift that suits the flight best
  forward tilt  tilt of the thrust along the first 0.5 m of the path, at the start of the flight

    source ~/Radiance/figs/figs_env.sh
    python figs/svnet_timing.py --cohort fly_purple_foam_mat_view
    python figs/svnet_timing.py --cohort p6_sem_cart --match '_?_velc$'      # flights with c measured in flight

The expert is shown on eval_nominal only: 3 m of position noise (challenged, extreme) makes it fail, while a student
gets no position. For courses that start from rest; a course with a stop on the way has no single time shift.
"""
import argparse
import re
from pathlib import Path

import numpy as np

MATCH = r"__eval_(single|nominal|challenged|extreme)(__seed\d+_s\d+)?$"


def arc(tXUd):
    """times, positions, speeds and arc length of the course."""
    P = tXUd[:, 1:4]
    return (tXUd[:, 0], P, np.linalg.norm(tXUd[:, 4:7], axis=1),
            np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def lead_at(tr, S, n=2000, reach=0.35, start=1.2):
    """Lead (s) at the first crossing of each arc length in S; nan where the flight never gets there.
    The nearest path point is searched within `reach` metres of the last one, so a loop can't make it jump."""
    t, P, _, s = arc(tr["tXUd"])
    k = int(np.argmax(s >= s[-1] - 0.05)) + 1                       # up to where the course stops (no end hover)
    keep = np.r_[True, np.diff(s[:k]) > 1e-9]
    sg = np.linspace(0, s[k - 1], n)
    tg = np.interp(sg, s[:k][keep], t[:k][keep])
    Pg = np.stack([np.interp(sg, s[:k][keep], P[:k][keep][:, j]) for j in range(3)], 1)
    D = np.linalg.norm(tr["Xro"][:, None, :3] - Pg[None], axis=2)
    w, i, at = int(reach / sg[1]), int(np.argmin(D[0][:int(start / sg[1])])), []
    for d in D:
        a = max(0, i - w)
        i = a + int(np.argmin(d[a:i + w + 1]))
        at.append(sg[i])
    T, at, out = tr["Tro"] - tr["Tro"][0] + t[0], np.array(at), []
    for x in S:
        j = int(np.argmax(at >= x))
        if at[j] < x:
            out.append(np.nan)
            continue
        Tx = T[j] if j == 0 else np.interp(x, at[j - 1:j + 1], T[j - 1:j + 1])
        out.append(np.interp(x, sg, tg) - Tx)
    return np.array(out)


def worst_error(tr, shift=0.0):
    """Largest distance to the course at the same time, with the flight's clock moved by `shift` seconds."""
    X, T = tr["tXUd"], tr["Tro"] + shift
    des = np.stack([np.interp(T, X[:, 0], X[:, j]) for j in (1, 2, 3)], 1)
    return float(np.linalg.norm(tr["Xro"][:, :3] - des, axis=1).max())


def own_clock(tr, span=3.0, step=0.1):
    """(largest distance to the course on the flight's own clock, its lead): the one constant shift up to `span`
    seconds that suits the flight best (+ = the flight is early). Never worse than the course's clock (shift 0)."""
    n = round(span / step)
    return min(((worst_error(tr, k * step), k * step) for k in range(-n, n + 1)), key=lambda e: (e[0], abs(e[1])))


def forward_tilt(tr):
    """Degrees by which the thrust leans along the first 0.5 m of the path at the start (+ = forward)."""
    _, P, _, s = arc(tr["tXUd"])
    u = P[int(np.argmax(s >= 0.5))] - P[0]
    u[2] = 0
    u = u / np.linalg.norm(u)
    x, y, z, w = tr["Xro"][0, 6:10] / np.linalg.norm(tr["Xro"][0, 6:10])
    thrust = -np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    return float(np.degrees(np.arcsin(np.clip(thrust @ u, -1, 1))))


def report(name, trs, ok_m, goal_m):
    _, P, _, s = arc(trs[0]["tXUd"])
    L = np.array([lead_at(tr, s[-1] * np.array([0.12, 0.5, 0.8])) for tr in trs])
    end = np.array([np.linalg.norm(tr["Xro"][-1, :3] - P[-1]) for tr in trs]) < goal_m
    err, own = np.array([worst_error(tr) for tr in trs]), np.array([own_clock(tr)[0] for tr in trs])
    g = ~np.isnan(L).any(1)
    late = (err >= ok_m) & g
    print(f"{name}: {len(trs)} flights")
    print(f"  pass {int(((err < ok_m) & end).sum())}, with its own clock {int(((own < ok_m) & end).sum())} "
          f"(error then: median {np.median(own):.2f}, worst {own.max():.2f} m); "
          f"off schedule {int((err >= ok_m).sum())}: {int((late & (L[:, 1] > 0)).sum())} early, "
          f"{int((late & (L[:, 1] < 0)).sum())} late")
    if g.sum() > 2:
        tilt = np.array([forward_tilt(tr) for tr in trs])[g]
        f = lambda v: " / ".join(f"{x:.2f}" for x in v)
        print(f"  lead at 12 / 50 / 80 % of the way: mean {f(L[g].mean(0))} s, spread {f(L[g].std(0))} s; "
              f"1 s at 12 % becomes {np.polyfit(L[g][:, 0], L[g][:, 2], 1)[0]:.2f} s at 80 %")
        print(f"  10 deg of forward tilt at the start: {10 * np.polyfit(tilt, L[g][:, 1], 1)[0]:+.2f} s of lead "
              f"(r = {np.corrcoef(tilt, L[g][:, 1])[0, 1]:.2f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--project-root")
    ap.add_argument("--match", default=MATCH, help="regular expression on the eval folder names")
    ap.add_argument("--ok-m", type=float, default=1.0)
    ap.add_argument("--goal-m", type=float, default=0.5)
    a = ap.parse_args()
    import sys
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from figs_pipeline import resolve_project_root
    ev = Path(resolve_project_root(a.project_root)) / "SousVide" / "cohorts" / a.cohort / "deployment_data" / "evals"
    by = {}
    for d in sorted(p for p in ev.glob("*") if re.search(a.match, p.name)):
        for f in sorted(d.glob("*.pt")):
            if f.stem == "expert" and "__eval_nominal" not in d.name:
                continue
            key = (d.name.split("__")[0], "expert (nominal starts)" if f.stem == "expert" else f.stem)
            by.setdefault(key, []).extend(torch.load(f, map_location="cpu"))
    if not by:
        raise SystemExit(f"no saved flights under {ev} match {a.match!r}")
    for (course, pilot), trs in by.items():
        _, _, v, s = arc(trs[0]["tXUd"])
        t = trs[0]["tXUd"][:, 0]
        print(f"[{course}: {s[-1]:.1f} m, {np.interp(t[0] + 1, t, v):.2f} m/s after 1 s, top {v.max():.1f} m/s = "
              f"{a.ok_m / v.max():.2f} s off costs {a.ok_m:g} m]")
        report(pilot, trs, a.ok_m, a.goal_m)


if __name__ == "__main__":
    main()
