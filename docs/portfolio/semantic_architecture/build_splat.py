#!/usr/bin/env python3
"""Gaussian splat view for the portfolio page: the backroom .splat that Galley's web viewer loads, unchanged, plus the
REAL relevancy of every Gaussian for the six queries of build_pointcloud.py (kitchen env, CPU):

  source ~/Radiance/figs/figs_env.sh && CUDA_VISIBLE_DEVICES= python docs/portfolio/semantic_architecture/build_splat.py

Writes
  data/backroom.splat            byte-identical copy of Galley's .splat (antimatter15 format, 32 B per Gaussian:
                                 float32 xyz[3], float32 scale[3] (linear), uint8 rgba[4], uint8 quat[4] (q*128+128, w x y z)),
                                 in the ORIGINAL splat frame (z up). Record i = semantic table row i.
  data/backroom_relevancy.bin    uint8 [Q, N] relevancy, round(rel x 255), query order = backroom_points.json "queries",
                                 Gaussian order = backroom.splat record order.
  data/backroom_splat.json       counts, frame, the rotation to the point cloud's three.js frame, checksums.
"""
import hashlib
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "semantics"), str(REPO / "figs"), str(HERE)]
import radiance_semantics.query as Q  # noqa: E402
from radiance_semantics.evaluate import load_scene  # noqa: E402
from radiance_semantics.paths import find_scene_run  # noqa: E402
from radiance_semantics.store import read_table  # noqa: E402
from build_pointcloud import NEG, QUERIES  # noqa: E402


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    run = find_scene_run(Path.home() / "Radiance/figs", "backroom")
    t = read_table(run.semantics_dir / run.run / "lift")
    src = sorted((Path.home() / ".local/share/galley/splats/backroom").glob(f"{run.run}*.splat"))[-1]
    n = src.stat().st_size // 32
    assert n * 32 == src.stat().st_size and n == t.n, (n, t.n)
    # the table rows must be the .splat records: positions agree
    xyz = np.fromfile(src, np.uint8).reshape(-1, 32)[:, :12].copy().view(np.float32).reshape(-1, 3)
    out = HERE / "data"
    shutil.copyfile(src, out / "backroom.splat")
    assert sha256(src) == sha256(out / "backroom.splat")
    sc, enc = load_scene(run.scene_dir), Q.TextEncoder.for_table(t)
    rels = []
    for text, neg, floor, _ in QUERIES:
        s = replace(Q.Settings(), negatives=NEG[neg], threshold=floor)
        res, rel = Q.run_query(t, sc, text, enc, s, return_relevancy=True)
        assert len(rel) == n
        r8 = np.round(np.clip(rel, 0, 1) * 255).astype(np.uint8)
        rels.append(r8)
        print(f"{text} [{neg}]: peak {res['peak']:.3f} tau {res['tau']:.3f} selected {res['n_selected']}", flush=True)
    rel_all = np.stack(rels)
    rel_all.tofile(out / "backroom_relevancy.bin")
    # cross-check against the point cloud's subsample (same seed, same selection)
    pts = json.loads((out / "backroom_points.json").read_text())
    rng = np.random.default_rng(20261207)
    cand = np.flatnonzero(np.asarray(t.geom[:, 3], np.float32) >= 0.3)
    keep = np.sort(rng.choice(cand, size=min(pts["n_points"], len(cand)), replace=False))
    pb = np.fromfile(out / "backroom_points.bin", np.uint8)
    N = pts["n_points"]
    prel = pb[N * 15:].reshape(len(QUERIES), N)
    pxyz = pb[:N * 12].view(np.float32).reshape(N, 3)
    exp = np.stack([xyz[keep, 0], xyz[keep, 2], -xyz[keep, 1]], 1)
    max_rel_diff = int(np.abs(prel.astype(int) - rel_all[:, keep].astype(int)).max())
    max_pos_diff = float(np.abs(pxyz - exp).max())
    print("point-cloud cross-check: max relevancy diff", max_rel_diff, "max position diff", max_pos_diff)
    assert max_rel_diff <= 1 and max_pos_diff < 1e-6
    (out / "backroom_splat.json").write_text(json.dumps({
        "scene": pts["scene"], "run": run.run, "source": src.name, "n_gaussians": int(n),
        "splat_file": "backroom.splat", "splat_bytes": int(n * 32), "splat_sha256": sha256(out / "backroom.splat"),
        "splat_layout": ["float32 xyz[3] (metres)", "float32 scale[3] (linear, not log)", "uint8 rgba[4] (a = opacity)",
                         "uint8 rot[4] = round(q*128+128), q = (w, x, y, z) normalised"],
        "order": "most visible first (volume x opacity), opacity >= 0.05; record i = semantic table row i = relevancy column i",
        "frame": "original splat frame, z up (NOT the point cloud's frame)",
        "to_point_cloud_frame": {"map": "(x, y, z) -> (x, z, -y)",
                                 "matrix4_row_major": [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
                                 "three_js": "splatMesh.rotation.x = -Math.PI / 2  (equivalently quaternion [-0.7071068, 0, 0, 0.7071068] xyzw)"},
        "relevancy_file": "backroom_relevancy.bin", "relevancy_layout": "uint8 [Q, N] = round(rel x 255), row q = queries[q]",
        "queries": [{"text": q[0], "negatives": q[1], "floor": q[2]} for q in QUERIES],
        "cross_check": {"vs_point_cloud_max_relevancy_diff": max_rel_diff, "vs_point_cloud_max_position_diff_m": max_pos_diff},
    }, indent=1) + "\n")
    for f in ("backroom.splat", "backroom_relevancy.bin"):
        print(f, (out / f).stat().st_size)


if __name__ == "__main__":
    main()
