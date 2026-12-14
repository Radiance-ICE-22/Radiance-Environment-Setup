"""Visibility of a goal-check candidate from its own Gaussians, and the goal check replayed with it (14 Dec 2026).

view_diag.py measures a view's visible fraction with 64 points spread through the candidate's axis-aligned box, so the
empty space in a chair's or tripod's box reads as occluded (SEMANTIC_EXPERIMENTS.md §4j, addendum). Here the candidate is
its member Gaussians (recovered by re-running the query: relevancy, τ, voxel clusters; the cluster whose centroid is the
evaluated top goal). In each view they are projected onto the cached splat depth grid (owlv2/depth, 320 px wide); for
every grid cell they cover, the nearest member depth z_min is compared with the splat depth D there:

    cell visible  ⇔  D == 0 (nothing opaque rendered)  or  D ≥ z_min − max(tol_m, tol_rel · z_min)

so the object's own back side never counts as occluded. vis = visible cells / covered cells; vis_px = visible cells /
all cells (visible size). Then the current view rule is replayed with these numbers in place of view_diag's.

  python view_diag.py view_diag.json                  # kitchen, CPU
  python gauss_vis.py view_diag.json gauss_vis.json   # kitchen, CPU, a few minutes
"""
import contextlib
import glob
import io
import json
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

SEM = Path.home() / "Radiance/Radiance-Environment-Setup/semantics"
sys.path.insert(0, str(SEM))
sys.path.insert(0, str(SEM / "scripts"))
from radiance_semantics.paths import find_scene_run, resolve_project_root
from radiance_semantics.query import Settings, TextEncoder, _cluster, table_relevancy, to_course, voxel_labels
from radiance_semantics.store import read_table
from radiance_semantics.verify import OwlVerifier

WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"
TOL_M, TOL_REL = 0.05, 0.03


def members(table, enc, rec, s):
    """Splat-frame xyz of the top candidate's Gaussians, or None when no cluster reproduces its centroid."""
    rel, _, _ = table_relevancy(table, rec["text"], enc, s)
    geom = np.asarray(table.geom, np.float32)
    opac = geom[:, 3]
    sel = (opac >= s.min_opacity) & (rel > 0) & (rel >= rec["tau"])
    pts = geom[sel, :3].astype(np.float64)
    scores = ((rel[sel] - rec["tau"]) * opac[sel]).astype(np.float64)
    lab, k, _ = voxel_labels(pts, s.voxel)
    want = np.asarray(rec["top"]["centroid"], float)
    best = None
    for i in range(1, k + 1):
        m = lab == i
        if m.sum() < s.min_gaussians:
            continue
        d = float(np.linalg.norm(to_course(_cluster(pts[m], scores[m])["centroid"]) - want))
        if best is None or d < best[0]:
            best = (d, m)
    if best is None or best[0] > 0.01:
        return None
    return pts[best[1]]


def visibility(v, stem, P):
    c2w, fx, fy, cx, cy, W, H = v.cams[stem]
    D = v.depth(stem)
    u, vv, z = v.project(stem, P)
    ok = (z > 0.1) & np.isfinite(u) & (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
    if not ok.any():
        return 0.0, 0.0
    sy, sx = D.shape[0] / H, D.shape[1] / W
    y = np.clip((vv[ok] * sy).astype(int), 0, D.shape[0] - 1)
    x = np.clip((u[ok] * sx).astype(int), 0, D.shape[1] - 1)
    cell = y * D.shape[1] + x
    zmin = np.full(D.size, np.inf)
    np.minimum.at(zmin, cell, z[ok])
    cov = np.flatnonzero(np.isfinite(zmin))
    d = D.reshape(-1)[cov].astype(np.float64)
    zm = zmin[cov]
    vis = (d == 0) | (d >= zm - np.maximum(TOL_M, TOL_REL * zm))
    return float(vis.mean()), float(vis.sum() / D.size)


def main():
    R = json.load(open(sys.argv[1]))
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "gauss_vis.json")
    enc = TextEncoder()
    root = resolve_project_root(None)
    by_key = {(r["scene"], r["text"]): r for r in R}
    for f in sorted(glob.glob(str(WS / "*/semantics/*/eval/folded/L-C.json"))):
        d = json.load(open(f))
        scene = d["scene"]
        run = find_scene_run(root, scene)
        table = read_table(run.backend_dir("lift"))
        s = replace(Settings(), **{k: v for k, v in d["settings"].items() if k in {f.name for f in fields(Settings)}})
        v = OwlVerifier(WS / scene)
        for rec in d["records"]:
            r = by_key.get((scene, rec["text"]))
            if r is None or not rec.get("top"):
                continue
            P = members(table, enc, rec, s)
            r["n_members"] = None if P is None else int(len(P))
            r["n_top"] = rec["top"]["n"]
            for w in r["views"]:
                w["vis_box"] = w["vis"]
                w["gvis"], w["gvis_px"] = visibility(v, w["stem"], P) if P is not None else (None, None)
            print(scene, r["kind"], rec["text"], "members", r["n_members"], "of", r["n_top"], flush=True)
    out.write_text(json.dumps(R))
    print("wrote", out)


if __name__ == "__main__":
    main()
