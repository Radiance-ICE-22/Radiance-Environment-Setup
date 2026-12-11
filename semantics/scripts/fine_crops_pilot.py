"""Finer teacher crops, pilot (11 Dec 2026): do CLIP crops smaller than the current finest scale (5 % of the short side)
make thin objects stand out in 2D?

Same objects and views as thin_diag.py (12 views each; object pixels = splat-depth pixels in the annotated box). Per view,
CLIP crops at each pilot scale are embedded (GPU) and resampled onto the teacher's common grid, then scored with the
default negatives. Reported per scale: how often the image's best cell is on the object, and the best object cell's
percentile in the image (median over views). The cached finest group (clip_s0: scales 0.05 and 0.125) is the reference.
GPU (~15 min).   python scripts/fine_crops_pilot.py [object text ...]
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.annotations import instance_boxes, instances, load, path_for  # noqa: E402
from radiance_semantics.paths import find_scene_run  # noqa: E402
from radiance_semantics.query import NEGATIVES, TextEncoder, relevancy  # noqa: E402
from radiance_semantics.store import read_table  # noqa: E402
from radiance_semantics.evaluate import parse_variant  # noqa: E402
from radiance_semantics.teachers import TeacherSettings, clip_pyramid, default_encoders, load_image  # noqa: E402

PROJECT = Path.home() / "Radiance/figs"
OBJECTS = [("flightroom", "floor lamp"), ("mid_gate", "floor lamp"), ("flightroom", "drone gate"),
           ("backroom", "camera tripod"), ("mid_gate", "camera tripod"), ("flightroom", "keyboard"),
           ("flightroom", "microwave"), ("flightroom", "armchair"), ("mid_gate", "garden cart"),
           ("backroom", "grandfather clock")]
SCALES = (0.025, 0.035, 0.05)
MAX_VIEWS = 12


def object_views(run, q):
    boxes = [(np.array(b["lo"]), np.array(b["hi"])) if b else (np.array(p) - 0.15, np.array(p) + 0.15)
             for p, b in zip(instances(q), instance_boxes(q))]
    tf = json.loads((run.scene_dir / "transforms.json").read_text())
    ddir = run.scene_dir / "semantics" / "owlv2" / "depth"
    views = []
    for f in tf["frames"]:
        stem = Path(f["file_path"]).stem
        dp = ddir / f"{stem}.npy"
        if not dp.exists():
            continue
        g = lambda k: float(f.get(k, tf.get(k)))          # noqa: E731
        c2w = np.array(f["transform_matrix"], float)
        fx, fy, cx, cy, W, H = g("fl_x"), g("fl_y"), g("cx"), g("cy"), g("w"), g("h")
        D = np.load(dp).astype(np.float32)
        dh, dw = D.shape
        vv, uu = np.mgrid[0:dh, 0:dw]
        u, v = (uu + 0.5) * W / dw, (vv + 0.5) * H / dh
        pc = np.stack([(u - cx) / fx * D, -(v - cy) / fy * D, -D], -1)
        pcourse = (pc @ c2w[:3, :3].T + c2w[:3, 3]) * np.array([1, -1, -1])
        m = np.zeros(D.shape, bool)
        for lo, hi in boxes:
            m |= np.all((pcourse >= lo) & (pcourse <= hi), -1)
        if m.mean() >= 0.0015:
            views.append((m.sum(), stem, f["file_path"], m))
    return sorted(views, key=lambda x: -x[0])[::max(1, len(views) // MAX_VIEWS)][:MAX_VIEWS]


def score(G, m, E):
    gh, gw = G.shape[:2]
    G = G / (np.linalg.norm(G, axis=-1, keepdims=True) + 1e-8)
    r = relevancy(G.reshape(-1, G.shape[-1]), np.ones(gh * gw), E[0], E[1:]).reshape(gh, gw)
    ys, xs = np.nonzero(m)
    oc = np.zeros((gh, gw), bool)
    oc[ys * gh // m.shape[0], xs * gw // m.shape[1]] = True
    return float((r < r[oc].max()).mean()), bool(oc[np.unravel_index(r.argmax(), r.shape)])


def main(objects):
    import torch
    enc = TextEncoder()
    ts = TeacherSettings(teachers=("clip",), clip_mode="scales")
    clip = default_encoders("cuda", ts)["clip"]
    for scene, text in objects:
        run = find_scene_run(PROJECT, scene)
        q = next(q for q in load(path_for(run))["queries"] if q["text"] == text and q.get("set") in ("phase5", "pool"))
        b, over, suf = parse_variant("L-C")
        tdir = run.scene_dir / "semantics" / "teachers" / read_table(run.backend_dir(b, suf)).index["teacher_tag"]
        E = enc.encode([text] + list(NEGATIVES))
        res = {k: [] for k in ["cached s0"] + [f"{sc}" for sc in SCALES] + ["fine mix"]}
        for _, stem, fp, m in object_views(run, q):
            res["cached s0"].append(score(np.load(tdir / "clip_s0" / f"{stem}.npy").astype(np.float32), m, E))
            img = load_image(run.scene_dir / fp, "cuda")
            grids = []
            for sc in SCALES:
                g, _ = clip_pyramid(clip, img, replace(ts, scales=[sc]))
                g = g.cpu().numpy()
                grids.append(g)
                res[f"{sc}"].append(score(g, m, E))
            res["fine mix"].append(score(np.mean(grids, 0), m, E))
            torch.cuda.empty_cache()
        line = "  ".join(f"{k}: top {np.mean([t for _, t in v]):.2f} pct {np.median([p for p, _ in v]):.3f}"
                         for k, v in res.items())
        print(f"{scene:10s} {text:18s} n={len(res['cached s0'])}  {line}", flush=True)


if __name__ == "__main__":
    main([o for o in OBJECTS if o[1] in sys.argv[1:]] if sys.argv[1:] else OBJECTS)
