"""Thin objects (11 Dec 2026): is the miss in the 2D CLIP teacher or in the lift?

For each object, in the training views that see it (object pixels = splat-depth pixels whose back-projected point falls in
the annotated 3D box), compare per crop-scale group g:
  2D  the teacher's relevancy on the object's cells vs the rest of the image: the best object cell's percentile in the
      image, and whether the image's best cell is on the object (median over views)
  3D  the lifted relevancy of the Gaussians in the box: the best one's rank among all Gaussians, and its value vs the
      group's peak (mean of the top 100) and the 0.50 floor
CPU.   python scripts/thin_diag.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.annotations import load, path_for  # noqa: E402
from radiance_semantics.paths import find_scene_run  # noqa: E402
from radiance_semantics.query import NEGATIVES, TextEncoder, relevancy  # noqa: E402
from radiance_semantics.evaluate import parse_variant  # noqa: E402
from radiance_semantics.store import read_table  # noqa: E402

PROJECT = Path.home() / "Radiance/figs"
OBJECTS = [("flightroom", "floor lamp"), ("mid_gate", "floor lamp"), ("flightroom", "drone gate"),
           ("backroom", "camera tripod"), ("mid_gate", "camera tripod"), ("flightroom", "keyboard"),
           # controls (found)
           ("flightroom", "microwave"), ("flightroom", "armchair"), ("mid_gate", "garden cart"), ("backroom", "grandfather clock")]
MAX_VIEWS = 12


def teacher_dir(run, tag):
    return run.scene_dir / "semantics" / "teachers" / tag


def main(objects=OBJECTS):
    enc = TextEncoder()
    rows = []
    for scene, text in objects:
        run = find_scene_run(PROJECT, scene)
        q = next(q for q in load(path_for(run))["queries"] if q["text"] == text and q.get("set") in ("phase5", "pool"))
        from radiance_semantics.annotations import instance_boxes, instances
        boxes = [(np.array(b["lo"]), np.array(b["hi"])) if b else (np.array(p) - 0.15, np.array(p) + 0.15)
                 for p, b in zip(instances(q), instance_boxes(q))]          # no box: a 0.3 m cube at the point
        b, over, suf = parse_variant("L-C")
        t = read_table(run.backend_dir(b, suf))
        tdir = teacher_dir(run, t.index["teacher_tag"])
        E = enc.encode([text] + list(NEGATIVES))
        # 3D
        P = np.asarray(t.geom[:, :3], np.float32) * np.array([1, -1, -1]); op = np.asarray(t.geom[:, 3])
        inb = np.zeros(len(P), bool)
        for lo, hi in boxes:
            inb |= np.all((P >= lo - 0.02) & (P <= hi + 0.02), 1)
        inb &= op >= 0.1
        d3 = []
        for g in range(t.clip_scales.shape[1]):
            r = relevancy(t.clip_scales[:, g, :], t.weight, E[0], E[1:])
            v = r[(op >= 0.1) & (r > 0)]; pk = np.sort(v)[-100:].mean()
            mx = r[inb].max() if inb.any() else 0
            d3.append(dict(peak=round(float(pk), 3), obj=round(float(mx), 3), rank=int((r > mx).sum())))
        # 2D
        tf = json.loads((run.scene_dir / "transforms.json").read_text())
        ddir = run.scene_dir / "semantics" / "owlv2" / "depth"
        views = []
        for f in tf["frames"]:
            stem = Path(f["file_path"]).stem
            dp = ddir / f"{stem}.npy"
            if not dp.exists() or not (tdir / "clip_s0" / f"{stem}.npy").exists():
                continue
            g = lambda k: float(f.get(k, tf.get(k)))          # noqa: E731
            c2w = np.array(f["transform_matrix"], float); fx, fy, cx, cy, W, H = g("fl_x"), g("fl_y"), g("cx"), g("cy"), g("w"), g("h")
            D = np.load(dp).astype(np.float32); dh, dw = D.shape
            vv, uu = np.mgrid[0:dh, 0:dw]
            u = (uu + 0.5) * W / dw; v = (vv + 0.5) * H / dh
            pc = np.stack([(u - cx) / fx * D, -(v - cy) / fy * D, -D], -1)
            pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
            pcourse = pw * np.array([1, -1, -1])
            m = np.zeros(D.shape, bool)
            for lo, hi in boxes:
                m |= np.all((pcourse >= lo) & (pcourse <= hi), -1)
            if m.mean() < 0.0015:
                continue
            views.append((m.sum(), stem, m))
        views = sorted(views, key=lambda x: -x[0])[::max(1, len(views) // MAX_VIEWS)][:MAX_VIEWS]
        d2 = []
        for g in range(3):
            pct, top = [], []
            for _, stem, m in views:
                G = np.load(tdir / f"clip_s{g}" / f"{stem}.npy").astype(np.float32)
                gh, gw = G.shape[:2]
                G /= np.linalg.norm(G, axis=-1, keepdims=True) + 1e-8
                r = relevancy(G.reshape(-1, G.shape[-1]), np.ones(gh * gw), E[0], E[1:]).reshape(gh, gw)
                # object cells: any object pixel in the cell
                ys, xs = np.nonzero(m)
                cy_, cx_ = (ys * gh // m.shape[0]), (xs * gw // m.shape[1])
                oc = np.zeros((gh, gw), bool); oc[cy_, cx_] = True
                pct.append(float((r < r[oc].max()).mean())); top.append(bool(oc[np.unravel_index(r.argmax(), r.shape)]))
            d2.append(dict(pct=round(float(np.median(pct)), 3), top=round(float(np.mean(top)), 2)))
        rows.append(dict(scene=scene, text=text, views=len(views), n3d=int(inb.sum()), d2=d2, d3=d3))
        print(f"{scene:10s} {text:18s} views {len(views):2d} gaussians {int(inb.sum()):5d}")
        for g in range(3):
            print(f"    g{g}  2D: best object cell at image pct {d2[g]['pct']:.3f}, image argmax on object {d2[g]['top']:.2f}"
                  f"   | 3D: best in box {d3[g]['obj']:.3f} (rank {d3[g]['rank']}), group peak {d3[g]['peak']:.3f}", flush=True)
    print(json.dumps(rows))


if __name__ == "__main__":
    main([o for o in OBJECTS if o[1] in sys.argv[1:]] if sys.argv[1:] else OBJECTS)
