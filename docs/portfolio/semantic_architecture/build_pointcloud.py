#!/usr/bin/env python3
"""3D data for the portfolio page: a downsampled point cloud of the backroom splat with REAL per-query relevancy and the
verified candidates of the default query (kitchen env, CPU):

  source ~/Radiance/figs/figs_env.sh && CUDA_VISIBLE_DEVICES= python docs/portfolio/semantic_architecture/build_pointcloud.py

Writes data/backroom_points.bin + data/backroom_points.json. Binary layout (little-endian, N points):
  float32 xyz [N, 3]    position in THREE.JS coordinates (metres, y up): (x, z, -y) of the splat frame (z up)
  uint8   rgb [N, 3]    colour from the .splat record
  uint8   rel [Q, N]    relevancy per query, round(rel x 255), in the order of points.json "queries"
Candidates (boxes, centroid) are given in the same three.js frame.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "semantics"), str(REPO / "figs")]
import radiance_semantics.query as Q  # noqa: E402
from radiance_semantics.evaluate import load_scene  # noqa: E402
from radiance_semantics.paths import find_scene_run  # noqa: E402
from radiance_semantics.store import read_table  # noqa: E402
from radiance_semantics.verify import QueryVerifier  # noqa: E402

N_KEEP = 90_000
QUERIES = [  # (text, negatives, floor, what it shows)
    ("red tool chest", "struct+", 0.50, "a clear hit: one large confident cluster, accepted"),
    ("hose reel", "struct+", 0.50, "re-rank: relevancy ranks a tool cabinet first; OWLv2 moves the real hose reel up from #2"),
    ("ceiling fan", "lerf", 0.55, "absent object, LERF's 4 negatives: the ceiling lights up (false positive)"),
    ("ceiling fan", "struct+", 0.50, "same query with structure negatives: the ceiling goes quiet"),
    ("toaster", "struct+", 0.50, "absent look-alike: candidates exist, the OWLv2 goal check rejects them"),
    ("whiteboard", "struct+", 0.50, "a flat object on a wall"),
]
NEG = {"lerf": list(Q.LERF_NEGATIVES), "struct+": list(Q.NEGATIVES)}


def to_three(p):
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def main():
    run = find_scene_run(Path.home() / "Radiance/figs", "backroom")
    t = read_table(run.semantics_dir / run.run / "lift")
    splat = sorted((Path.home() / ".local/share/galley/splats/backroom").glob(f"{run.run}*.splat"))[-1]
    raw = np.fromfile(splat, np.uint8).reshape(-1, 32)
    assert len(raw) == t.n, (len(raw), t.n)
    xyz = raw[:, :12].copy().view(np.float32).reshape(-1, 3)
    rgb = raw[:, 24:27]
    opac = np.asarray(t.geom[:, 3], np.float32)
    rng = np.random.default_rng(20261207)
    cand = np.flatnonzero(opac >= 0.3)
    keep = np.sort(rng.choice(cand, size=min(N_KEEP, len(cand)), replace=False))
    sc, enc, qv = load_scene(run.scene_dir), Q.TextEncoder.for_table(t), QueryVerifier()
    rels, meta = [], []
    for text, neg, floor, why in QUERIES:
        s = replace(Q.Settings(), negatives=NEG[neg], threshold=floor)
        res, rel = Q.run_query(t, sc, text, enc, s, return_relevancy=True)
        qv.apply(res, run.scene_dir, text, s)
        rels.append(np.round(np.clip(rel[keep], 0, 1) * 255).astype(np.uint8))
        cands = []
        for c in res["candidates"]:
            lo, hi = Q.to_splat(np.array(c["box"]["lo"])), Q.to_splat(np.array(c["box"]["hi"]))
            a, b = to_three(lo), to_three(hi)
            cands.append({"rank": c["rank"], "relevancy_rank": c.get("relevancy_rank"), "score": c["score"], "n": c["n"],
                          "centroid": to_three(c["centroid_splat"]).round(3).tolist(),
                          "box_min": np.minimum(a, b).round(3).tolist(), "box_max": np.maximum(a, b).round(3).tolist(),
                          "owl": c.get("owl"), "contrast": c.get("contrast"),
                          "approach": to_three(Q.to_splat(np.array(c["approach"]))).round(3).tolist()})
        meta.append({"text": text, "negatives": NEG[neg], "floor": floor, "shows": why, "peak": res["peak"], "tau": res["tau"],
                     "n_selected": res["n_selected"], "candidates": cands, "verify": res.get("verify"),
                     "accepted": res.get("accepted")})
        print(f"{text} [{neg}]: {len(cands)} candidates, accepted {res.get('accepted')}, "
              f"{(res.get('verify') or {}).get('accept_score')}", flush=True)
    P = to_three(xyz[keep]).astype(np.float32)
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    with open(out / "backroom_points.bin", "wb") as f:
        f.write(P.astype("<f4").tobytes())
        f.write(np.ascontiguousarray(rgb[keep]).tobytes())
        for r in rels:
            f.write(r.tobytes())
    cams = to_three(np.asarray(sc.cam_c2w)[:, :3, 3])
    (out / "backroom_points.json").write_text(json.dumps({
        "scene": "backroom (Stanford MSL lab capture, SOUS-VIDE)", "run": run.run, "n_gaussians": int(t.n), "n_points": int(len(keep)),
        "sampling": f"random {len(keep):,} of the Gaussians with opacity >= 0.3 (seed 20261207)",
        "frame": "three.js, metres, y up: (x, z, -y) of the splat frame",
        "layout": ["float32 xyz [N,3]", "uint8 rgb [N,3]", "uint8 relevancy [Q,N] (x/255)"],
        "bounds": {"min": P.min(0).round(3).tolist(), "max": P.max(0).round(3).tolist()},
        "camera_positions": cams.round(3).tolist()[::3],
        "queries": meta}, indent=1) + "\n")
    print("bytes", (out / "backroom_points.bin").stat().st_size)


if __name__ == "__main__":
    main()
