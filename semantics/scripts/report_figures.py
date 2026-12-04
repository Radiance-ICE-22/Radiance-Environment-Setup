#!/usr/bin/env python3
"""Figures for the experiment report (kitchen env, GPU for the renders, one scene model at a time).

A spec JSON lists figures; each is rendered from REAL training photos of the frozen splat:
  {"name": "...", "kind": "heat", "scene": "flightroom", "query": "armchair", "frame": "auto" | "0034",
   "tables": [["Per-query-scale pyramid", "lift"], ["LangSplat levels", "lift_ls"], ...],
   "negatives": "lerf" | "struct" | "struct+", "floor": 0.55, "cols": 4, "width": 560,
   "frame_from": "gt" | "<table dir>"   # auto frame: best unoccluded view of the annotation, or of that table's top goal
  }
  {"name": "...", "kind": "owl", "scene": ..., "query": ..., "table": "lift", "negatives": "struct+", "floor": 0.50}

"heat": per method, the query's LERF relevancy rendered through the splat (per-Gaussian value, alpha-normalised) over the
photo, shown where it clears 0.5, plus the annotated instance boxes (green, or a green cross for a point), the method's top
goal (box in white, centroid cross) and the verdict (box rule). "owl": the top goal's verification views with the projected
goal box (yellow), the best matching OWLv2 box (magenta) and its score.

  source ~/Radiance/figs/figs_env.sh && cd semantics
  python scripts/report_figures.py spec.json --out <dir>         # mid_gate figures need RADIANCE_POSES=raw
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "figs"))

GREEN, WHITE, YELLOW, MAGENTA, RED = (40, 220, 90), (255, 255, 255), (255, 210, 0), (255, 60, 220), (255, 80, 80)


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def tag(d, xy, text, size=15, fill=WHITE, bg=(0, 0, 0)):
    f = font(size)
    bb = d.textbbox(xy, text, font=f)
    d.rectangle([bb[0] - 3, bb[1] - 2, bb[2] + 3, bb[3] + 2], fill=bg)
    d.text(xy, text, font=f, fill=fill)


def corners(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    C = np.array([[(hi if i & 1 else lo)[0], (hi if i & 2 else lo)[1], (hi if i & 4 else lo)[2]] for i in range(8)])
    E = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    return C, E


class Scene:
    """Model, views and renderer of one scene (GPU)."""

    def __init__(self, scene, width):
        import torch
        from course_tools import splat_order
        from radiance_semantics.cameras import in_workspace, load_pipeline, train_views
        from radiance_semantics.evaluate import load_scene
        from radiance_semantics.lift import gaussians_from_model, views_from_pipeline
        from radiance_semantics.paths import find_scene_run, resolve_project_root
        self.torch = torch
        self.run = find_scene_run(resolve_project_root(None), scene)
        with in_workspace(self.run):
            _, pipe, _, _ = load_pipeline(self.run)
            cams, files, _ = train_views(pipe)
            self.views = {v.stem: v for v in views_from_pipeline(pipe.model, cams, files)}
            m = pipe.model
            self.g = gaussians_from_model(m)
            self.order = splat_order(m.means.detach().cpu().numpy(), m.scales.detach().cpu().numpy(),
                                     m.opacities.detach().cpu().numpy())
            del pipe
        self.scene = load_scene(self.run.scene_dir)
        self.width = width
        tf = json.loads((self.run.scene_dir / "transforms.json").read_text())
        self.paths = {Path(f["file_path"]).stem: self.run.scene_dir / f["file_path"] for f in tf["frames"]}
        self.queries = json.loads((self.run.semantics_dir / "queries.json").read_text())["queries"]

    def table(self, name):
        from radiance_semantics.store import check_order, read_table
        t = read_table(self.run.semantics_dir / self.run.run / name)
        check_order(t, self.order)
        return t

    def query_gt(self, text):
        from radiance_semantics.annotations import instance_boxes, instances
        for s in ("pool", "phase5"):
            for q in self.queries:
                if q["text"] == text and q.get("set") == s:
                    return q, instances(q), instance_boxes(q)
        raise KeyError(text)

    def cam(self, stem):
        from radiance_semantics.lift import render_size, view_K
        from radiance_semantics.render import viewmat_from_c2w
        v = self.views[stem]
        W, H = render_size(v, self.width)
        dev = self.g.means.device
        return v, W, H, viewmat_from_c2w(v.c2w.to(dev).float()), view_K(v, W, H).to(dev)

    def render_scalar(self, stem, values_table_order):
        from radiance_semantics.render import render_features
        torch = self.torch
        v, W, H, vm, K = self.cam(stem)
        full = np.zeros(len(self.g.means), np.float32)
        full[self.order] = values_table_order
        f = torch.from_numpy(full).to(self.g.means.device)[:, None]
        with torch.no_grad():
            img, alpha = render_features(self.g, f.contiguous(), vm, K, W, H)
        a = alpha[..., 0].cpu().numpy()
        return (img[..., 0].cpu().numpy() / np.maximum(a, 1e-6)), a

    def depth(self, stem):
        from radiance_semantics.render import render_features
        v, W, H, vm, K = self.cam(stem)
        z = (self.g.means @ vm[:3, :3].T + vm[:3, 3])[:, 2:3]
        with self.torch.no_grad():
            img, alpha = render_features(self.g, z.contiguous(), vm, K, W, H)
        return (img / alpha.clamp_min(1e-6))[..., 0].cpu().numpy()

    def project(self, stem, course_pts):
        v, W, H, _, _ = self.cam(stem)
        P = np.atleast_2d(course_pts) * np.array([1.0, -1.0, -1.0])
        c2w = v.c2w.cpu().numpy()
        pc = (P - c2w[:3, 3]) @ c2w[:3, :3]
        z = -pc[:, 2]
        sx, sy = W / v.width, H / v.height
        zz = np.where(z > 1e-6, z, np.nan)
        return (v.cx + v.fx * pc[:, 0] / zz) * sx, (v.cy - v.fy * pc[:, 1] / zz) * sy, z

    def best_view(self, course_pt, exclude=()):
        """Training view that sees the point near the image centre, unoccluded, 1–7 m away."""
        cands = []
        for stem in self.views:
            if stem in exclude:
                continue
            u, v, z = self.project(stem, course_pt)
            _, W, H, _, _ = self.cam(stem)
            if 1.0 <= z[0] <= 7.0 and 0.1 * W < u[0] < 0.9 * W and 0.12 * H < v[0] < 0.88 * H:
                cands.append((np.hypot(u[0] / W - 0.5, v[0] / H - 0.5) + 0.04 * z[0], stem, u[0], v[0], z[0]))
        for _, stem, u, v, z in sorted(cands)[:25]:
            D = self.depth(stem)
            if D[int(v), int(u)] >= 0.85 * z:
                return stem
        return sorted(cands)[0][1] if cands else next(iter(self.views))

    def photo(self, stem):
        _, W, H, _, _ = self.cam(stem)
        return Image.open(self.paths[stem]).convert("RGB").resize((W, H), Image.BILINEAR)


def heat_overlay(photo, rel, alpha, lo=0.5, hi=None):
    import matplotlib
    cmap = matplotlib.colormaps["inferno"]
    hi = hi or max(lo + 0.01, float(np.nanpercentile(np.where(alpha > 0.3, rel, lo), 99.8)))
    x = np.clip((rel - lo) / max(hi - lo, 1e-6), 0, 1) * (alpha > 0.3)
    col = (cmap(x)[..., :3] * 255).astype(np.float32)
    base = np.asarray(photo, np.float32) * 0.55
    w = (0.85 * x)[..., None]
    return Image.fromarray(np.clip(base * (1 - w) + col * w, 0, 255).astype(np.uint8))


def draw_box(d, S, stem, lo, hi, color, width=2):
    C, E = corners(lo, hi)
    u, v, z = S.project(stem, C)
    for a, b in E:
        if z[a] > 0.1 and z[b] > 0.1:
            d.line([(u[a], v[a]), (u[b], v[b])], fill=color, width=width)


def draw_cross(d, S, stem, p, color, r=9):
    u, v, z = S.project(stem, p)
    if z[0] > 0.1:
        d.line([(u[0] - r, v[0]), (u[0] + r, v[0])], fill=color, width=3)
        d.line([(u[0], v[0] - r), (u[0], v[0] + r)], fill=color, width=3)
        d.ellipse([u[0] - r, v[0] - r, u[0] + r, v[0] + r], outline=color, width=2)


def neg_list(name):
    from neg_sweep import NEGSETS
    return list(NEGSETS[name])


def fig_heat(S, spec, out):
    from radiance_semantics.evaluate import score_instances
    import radiance_semantics.query as Q
    s = replace(Q.Settings(), negatives=neg_list(spec.get("negatives", "lerf")), threshold=spec.get("floor", 0.55))
    try:
        q, ins, bx = S.query_gt(spec["query"])
        negative = bool(q.get("negative"))
    except KeyError:
        q, ins, bx, negative = None, [], [], True
    results = []
    for entry in spec["tables"]:
        label, tname = entry[0], entry[1]
        st = replace(s, negatives=neg_list(entry[2])) if len(entry) > 2 else s
        t = S.table(tname)
        enc = Q.TextEncoder.for_table(t)
        res, rel = Q.run_query(t, S.scene, spec["query"], enc, st, return_relevancy=True)
        results.append((label, tname, res, np.asarray(rel, np.float32)))
    stem = spec.get("frame", "auto")
    if stem == "auto":
        ref = spec.get("frame_from", "gt")
        if ref == "gt" and ins:
            stem = S.best_view(ins[0])
        else:
            r = next((r for _, tn, r, _ in results if tn == ref and r["candidates"]), None) or \
                next((r for _, _, r, _ in results if r["candidates"]), None)
            stem = S.best_view(r["candidates"][0]["centroid"]) if r else next(iter(S.views))
    else:
        stem = next(k for k in S.views if k.endswith(stem))
    photo = S.photo(stem)
    panels, meta = [], []
    for label, tname, res, rel in results:
        r_img, a_img = S.render_scalar(stem, rel)
        im = heat_overlay(photo, r_img, a_img)
        d = ImageDraw.Draw(im)
        for p, b in zip(ins, bx):
            if b:
                draw_box(d, S, stem, b["lo"], b["hi"], GREEN)
            else:
                draw_cross(d, S, stem, p, GREEN, r=7)
        verdict, top = "no goal", None
        if res["candidates"]:
            top = res["candidates"][0]
            draw_box(d, S, stem, top["box"]["lo"], top["box"]["hi"], WHITE, 2)
            draw_cross(d, S, stem, top["centroid"], WHITE if not negative else RED)
            if negative:
                verdict = "absent object FIRES"
            else:
                sc = score_instances(res, ins, bx)
                verdict = ("HIT" if sc["hit_box"] else "MISS") + (f" {sc['error_box']:.2f} m" if sc["error_box"] else "")
        elif negative:
            verdict = "correctly silent"
        good = verdict.startswith("HIT") or verdict == "correctly silent"
        tag(d, (8, 8), label, size=16)
        tag(d, (8, im.height - 30), f"peak {res['peak']:.3f} · {verdict}", size=15,
            fill=(140, 255, 160) if good else (255, 150, 150))
        panels.append(im)
        meta.append({"method": label, "table": tname, "peak": res["peak"], "verdict": verdict,
                     "top": top and {"centroid": top["centroid"], "box": top["box"]}})
    cols = spec.get("cols", min(4, len(panels)))
    rows = (len(panels) + cols - 1) // cols
    W, H = panels[0].size
    sheet = Image.new("RGB", (cols * W + (cols - 1) * 6, rows * H + (rows - 1) * 6), (24, 26, 28))
    for i, im in enumerate(panels):
        sheet.paste(im, ((i % cols) * (W + 6), (i // cols) * (H + 6)))
    p = out / f"{spec['name']}.jpg"
    sheet.save(p, quality=86)
    return {"file": p.name, "frame": stem, "query": spec["query"], "scene": spec["scene"], "absent": negative,
            "negatives": spec.get("negatives", "lerf"), "floor": s.threshold, "panels": meta}


def fig_owl(S, spec, out):
    import radiance_semantics.query as Q
    from radiance_semantics.verify import OwlVerifier
    s = replace(Q.Settings(), negatives=neg_list(spec.get("negatives", "struct+")), threshold=spec.get("floor", 0.50))
    t = S.table(spec.get("table", "lift"))
    res = Q.run_query(t, S.scene, spec["query"], Q.TextEncoder.for_table(t), s)
    if not res["candidates"]:
        return {"file": None, "query": spec["query"], "note": "no candidate"}
    ver = OwlVerifier(S.run.scene_dir)
    cand = res["candidates"][0]
    ex = ver.explain(cand, spec["query"])
    tiles = []
    for e in ex[:4]:
        im = Image.open(S.paths[e["frame"]]).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle(e["projected"], outline=YELLOW, width=4)
        if e["owl_box"]:
            d.rectangle(e["owl_box"], outline=MAGENTA, width=4)
        x0, y0, x1, y1 = e["projected"]
        pad = max(x1 - x0, y1 - y0) * 0.9 + 60
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = [int(max(0, cx - pad)), int(max(0, cy - pad * 0.75)), int(min(im.width, cx + pad)), int(min(im.height, cy + pad * 0.75))]
        c = im.crop(box).resize((420, 315), Image.BILINEAR)
        dc = ImageDraw.Draw(c)
        tag(dc, (6, 6), f"view {e['frame']}", size=14)
        tag(dc, (6, 288), f"OWLv2 {e['score']:.2f}", size=15, fill=(255, 170, 240))
        tiles.append(c)
    sheet = Image.new("RGB", (len(tiles) * 426 - 6, 315), (24, 26, 28))
    for i, c in enumerate(tiles):
        sheet.paste(c, (i * 426, 0))
    p = out / f"{spec['name']}.jpg"
    sheet.save(p, quality=86)
    sc = ver.score(cand, spec["query"])["score"]
    return {"file": p.name, "query": spec["query"], "scene": spec["scene"], "peak": res["peak"], "owl": sc,
            "product": round(res["peak"] * sc, 4), "views": ex}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene", help="only the figures of this scene")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = json.loads(Path(a.spec).read_text())
    meta_p = out / "figures.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    for scene in dict.fromkeys(s["scene"] for s in specs):
        if a.scene and scene != a.scene:
            continue
        S = Scene(scene, max(s.get("width", 560) for s in specs if s["scene"] == scene))
        for spec in [s for s in specs if s["scene"] == scene]:
            fn = fig_heat if spec.get("kind", "heat") == "heat" else fig_owl
            meta[spec["name"]] = fn(S, spec, out)
            print(f"{spec['name']}: {meta[spec['name']].get('file')}", flush=True)
            meta_p.write_text(json.dumps(meta, indent=1) + "\n")
        del S
    return 0


if __name__ == "__main__":
    sys.exit(main())
