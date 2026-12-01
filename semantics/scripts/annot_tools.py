#!/usr/bin/env python3
"""Annotation helpers for enlarging the query pool (docs/HANDOVER.md §5): look at a scene's training photos, read
pixel coordinates off them, place points with the splat's depth and check every point by reprojection.

  sheet    contact sheets of the training photos (every k-th), frame names burned in: survey a scene, find
           objects, and check that an "absent" object really is absent (CPU)
  grid     one photo with a labelled pixel grid (full-resolution coordinates), optionally cropped (CPU)
  tile     several photos with grids, two per row (CPU)
  reproj   project course-frame points (or a query file's annotations) into photos and draw them (CPU);
           --auto N picks the N photos that see the point best (in front, inside the image, near the centre)
  check    verification sheet: crops around each placed point in the K photos that see it best, other than
           the photos it was picked in (CPU)
  boxsheet crops around each object in several photos with full-resolution grids, for reading 2D boxes (CPU)
  box      3D extents (course-frame boxes) from 2D boxes drawn in 2+ photos, via splat depth (GPU)
  batch    splat-depth placement of many objects in one model load (GPU, like `annotations locate --depth`):
           picks JSON {"object": [[frame, u, v], ...], ...} → per-pick and mean course positions + spread

Images go to --out (default: a scratch dir). Poses for sheet/grid/reproj are transforms.json's (not the refined
ones; reprojection is a visual check, a few pixels off is fine), lens distortion ignored.

  python scripts/annot_tools.py sheet  --scene flightroom --every 10 --out /tmp/ann
  python scripts/annot_tools.py grid   --scene flightroom 0034 --crop 400 200 1000 600
  python scripts/annot_tools.py reproj --scene flightroom --point "jug" 0.32 -2.032 -0.302 --auto 3
  python scripts/annot_tools.py reproj --scene flightroom --queries docs/phase5_queries/flightroom.json --frames 0034
  python scripts/annot_tools.py batch  --scene flightroom picks.json --json placed.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def label(draw, xy, text, size=20, fill=(255, 255, 0)):
    f = font(size)
    x, y = xy
    bb = draw.textbbox((x, y), text, font=f)
    draw.rectangle([bb[0] - 2, bb[1] - 1, bb[2] + 2, bb[3] + 1], fill=(0, 0, 0))
    draw.text((x, y), text, font=f, fill=fill)


class Frames:
    def __init__(self, scene, ws=WS):
        self.dir = Path(ws) / scene
        self.tf = json.loads((self.dir / "transforms.json").read_text())
        self.frames = sorted(self.tf["frames"], key=lambda f: f["file_path"])
        self.by_stem = {Path(f["file_path"]).stem: f for f in self.frames}

    def stem(self, name):
        """Accept '34', '0034', 'frame_00034' … and return the real stem."""
        if name in self.by_stem:
            return name
        if name.isdigit():
            for s in self.by_stem:
                if s.split("_")[-1].isdigit() and int(s.split("_")[-1]) == int(name):
                    return s
        raise KeyError(f"no frame {name!r} (e.g. {next(iter(self.by_stem))})")

    def image(self, stem):
        return Image.open(self.dir / self.by_stem[stem]["file_path"]).convert("RGB")

    def camera(self, stem):
        f = self.by_stem[stem]
        g = lambda k: float(f.get(k, self.tf.get(k)))          # noqa: E731
        return np.array(f["transform_matrix"], float), g("fl_x"), g("fl_y"), g("cx"), g("cy"), int(g("w")), int(g("h"))

    def project(self, stem, P_splat):
        """Pixels (u, v) and depth of splat-frame points [n, 3] in a photo (OpenGL camera, distortion ignored)."""
        c2w, fx, fy, cx, cy, W, H = self.camera(stem)
        pc = (np.atleast_2d(P_splat) - c2w[:3, 3]) @ c2w[:3, :3]
        d = -pc[:, 2]
        dd = np.where(d > 1e-6, d, np.nan)
        return cx + fx * pc[:, 0] / dd, cy - fy * pc[:, 1] / dd, d


def course_to_splat(p):
    p = np.asarray(p, float)
    return p * np.array([1.0, -1.0, -1.0])                     # the map is its own inverse


def cmd_sheet(fr, a, out):
    stems = list(fr.by_stem)[a.start::a.every]
    tw = a.thumb
    per = a.cols * a.rows
    paths = []
    for k in range(0, len(stems), per):
        chunk = stems[k:k + per]
        im0 = fr.image(chunk[0])
        th = int(round(tw * im0.height / im0.width))
        sheet = Image.new("RGB", (a.cols * tw, a.rows * th), (30, 30, 30))
        d = ImageDraw.Draw(sheet)
        for i, s in enumerate(chunk):
            im = fr.image(s).resize((tw, th), Image.BILINEAR)
            x, y = (i % a.cols) * tw, (i // a.cols) * th
            sheet.paste(im, (x, y))
            label(d, (x + 4, y + 2), s, size=max(12, tw // 18))
        p = out / f"sheet_{a.scene}_{k // per:02d}.jpg"
        sheet.save(p, quality=88)
        paths.append(p)
    print("\n".join(map(str, paths)))


def grid_image(fr, s, crop=None, max_width=1600, step=None):
    """Photo `s` (optionally cropped to x0 y0 x1 y1) with a labelled grid in full-resolution pixel coordinates."""
    im = fr.image(s)
    x0, y0, x1, y1 = crop if crop else (0, 0, im.width, im.height)
    im = im.crop((x0, y0, x1, y1))
    scale = min(1.0, max_width / im.width)
    im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    step = step or (100 if (x1 - x0) > 800 else 50)
    fs = max(11, int(15 * scale ** 0.5))
    for u in range((x0 // step + 1) * step, x1, step):
        X = (u - x0) * scale
        d.line([(X, 0), (X, im.height)], fill=(0, 255, 255), width=1)
        label(d, (X + 2, 2), str(u), size=fs)
    for v in range((y0 // step + 1) * step, y1, step):
        Y = (v - y0) * scale
        d.line([(0, Y), (im.width, Y)], fill=(0, 255, 255), width=1)
        label(d, (2, Y + 2), str(v), size=fs)
    label(d, (im.width - 9 * fs, im.height - 2 * fs), s, size=int(fs * 1.4), fill=(255, 128, 0))
    return im


def cmd_tile(fr, a, out):
    """Several photos with grids, tiled 2 per row (each scaled to --max-width / 2)."""
    stems = [fr.stem(f) for f in a.frames]
    ims = [grid_image(fr, s, max_width=a.max_width // 2, step=a.step) for s in stems]
    w, h = ims[0].size
    rows = (len(ims) + 1) // 2
    sheet = Image.new("RGB", (2 * w, rows * h), (30, 30, 30))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % 2) * w, (i // 2) * h))
    p = out / f"tile_{a.scene}_{'_'.join(stems)[:80]}.jpg"
    sheet.save(p, quality=90)
    print(p)


def cmd_grid(fr, a, out):
    s = fr.stem(a.frame)
    im = grid_image(fr, s, a.crop, a.max_width, a.step)
    tag = f"_{a.crop[0]}_{a.crop[1]}" if a.crop else ""
    p = out / f"grid_{a.scene}_{s}{tag}.jpg"
    im.save(p, quality=90)
    print(p)


def visible_rank(fr, P):
    """Frames ranked by how well they see splat point P: in front, inside, near the image centre, nearer first."""
    ranks = []
    for s in fr.by_stem:
        u, v, d = fr.project(s, P[None])
        _, _, _, cx, cy, W, H = fr.camera(s)
        if not (d[0] > 0.3 and 0 <= u[0] < W and 0 <= v[0] < H):
            continue
        off = np.hypot((u[0] - cx) / W, (v[0] - cy) / H)
        ranks.append((off + 0.05 * d[0], s))
    return [s for _, s in sorted(ranks)]


def cmd_reproj(fr, a, out):
    pts = []                                                    # (name, [course xyz], ...)
    for name, *xyz in a.point or []:
        pts.append((name, [float(v) for v in xyz]))
    if a.queries:
        from radiance_semantics.annotations import instances
        for q in json.loads(Path(a.queries).read_text())["queries"]:
            if q.get("negative") or (a.only and q["text"] not in a.only):
                continue
            for i, p in enumerate(instances(q)):
                pts.append((q["text"] + (f"#{i}" if len(instances(q)) > 1 else ""), p))
    if not pts:
        raise SystemExit("give --point NAME X Y Z and/or --queries FILE")
    frames = [fr.stem(f) for f in a.frames or []]
    if a.auto:
        for _, p in pts:
            frames += [s for s in visible_rank(fr, course_to_splat(p)) if s not in frames][:a.auto]
    for s in dict.fromkeys(frames):
        im = fr.image(s)
        d = ImageDraw.Draw(im)
        r = max(6, im.width // 160)
        n = 0
        for name, p in pts:
            u, v, z = fr.project(s, course_to_splat(p)[None])
            if not (z[0] > 0.1 and -50 <= u[0] < im.width + 50 and -50 <= v[0] < im.height + 50):
                continue
            n += 1
            d.ellipse([u[0] - r, v[0] - r, u[0] + r, v[0] + r], outline=(255, 0, 255), width=3)
            d.line([(u[0] - 2 * r, v[0]), (u[0] + 2 * r, v[0])], fill=(255, 0, 255), width=1)
            d.line([(u[0], v[0] - 2 * r), (u[0], v[0] + 2 * r)], fill=(255, 0, 255), width=1)
            label(d, (u[0] + r + 3, v[0] - r), f"{name} ({u[0]:.0f},{v[0]:.0f}) {z[0]:.1f}m", size=max(14, im.width // 90))
        label(d, (8, im.height - 34), s, size=22, fill=(255, 128, 0))
        scale = min(1.0, a.max_width / im.width)
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
        tag = "_".join(sorted({nm.split("#")[0][:12].replace(" ", "-") for nm, _ in pts}))[:60] if len(pts) <= 3 else "set"
        pth = out / f"reproj_{a.scene}_{s}_{tag}.jpg"
        im.save(pth, quality=90)
        print(f"{pth}  ({n} point(s) in view)")


def box_corners(lo, hi):
    """The 8 corners of an axis-aligned box and its 12 edges (index pairs)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    C = np.array([[(hi if i & 1 else lo)[0], (hi if i & 2 else lo)[1], (hi if i & 4 else lo)[2]] for i in range(8)])
    E = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    return C, E


def draw_box(d, fr, s, lo, hi, off=(0, 0), fill=(0, 255, 0)):
    """Wireframe of a course-frame box projected into photo s, drawn on d (shifted by -off for a crop)."""
    C, E = box_corners(lo, hi)
    u, v, z = fr.project(s, course_to_splat(C))
    for a_, b_ in E:
        if z[a_] > 0.1 and z[b_] > 0.1:
            d.line([(u[a_] - off[0], v[a_] - off[1]), (u[b_] - off[0], v[b_] - off[1])], fill=fill, width=2)


def object_points(src, only=None):
    """[(name, course xyz, used frames, box or None)] from a query file, a batch/box json, or {name: [x, y, z]}."""
    if "queries" in src:
        from radiance_semantics.annotations import instance_boxes, instances
        out = []
        for q in src["queries"]:
            if q.get("negative"):
                continue
            ins, bx = instances(q), instance_boxes(q)
            for i, p in enumerate(ins):
                out.append((q["text"] + (f"#{i}" if len(ins) > 1 else ""), p, set(), bx[i]))
    else:
        out = []
        for k, v in src.items():
            if isinstance(v, list):
                out.append((k, v, set(), None))
            else:
                c = v.get("course") or v.get("center")
                used = {p["frame"] for p in v.get("picks", [])}
                b = {"lo": v["lo"], "hi": v["hi"]} if "lo" in v else None
                out.append((k, c, used, b))
    return [p for p in out if not only or p[0].split("#")[0] in only or p[0] in only]


def cmd_check(fr, a, out):
    """Verification sheet: for every placed point (a `batch --json` file, or a query file), crops around its
    projection in the K photos that see it best, skipping the photos it was picked in; one row per point."""
    pts = object_points(json.loads(Path(a.placed).read_text()), a.only)
    cw, ch = a.crop_size
    rows = []
    for name, p, used, gbox in pts:
        P = course_to_splat(p)
        views = [s for s in visible_rank(fr, P) if s not in used]
        if a.spread:                                              # spread the K views over the trajectory
            views = views[:max(a.k, len(views) // 3)]
            views = [views[int(i)] for i in np.linspace(0, len(views) - 1, a.k)] if len(views) > a.k else views
        cells = []
        for s in views[:a.k]:
            im = fr.image(s)
            u, v, z = fr.project(s, P[None])
            u, v = float(u[0]), float(v[0])
            r = max(10, int(0.25 * fr.camera(s)[1] / max(z[0], 0.3)))      # ~0.25 m radius at that depth
            box = (int(u - cw / 2), int(v - ch / 2), int(u + cw / 2), int(v + ch / 2))
            c = im.crop(box)
            d = ImageDraw.Draw(c)
            x, y = u - box[0], v - box[1]
            d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 0, 255), width=2)
            d.line([(x - 6, y), (x + 6, y)], fill=(255, 0, 255), width=2)
            d.line([(x, y - 6), (x, y + 6)], fill=(255, 0, 255), width=2)
            if gbox:
                draw_box(d, fr, s, gbox["lo"], gbox["hi"], off=box[:2])
            label(d, (3, ch - 20), f"{s} {z[0]:.1f}m", size=14, fill=(255, 128, 0))
            cells.append(c)
        rows.append((name, cells))
    lw = 170
    sheet = Image.new("RGB", (lw + a.k * cw, max(1, len(rows)) * ch), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for i, (name, cells) in enumerate(rows):
        label(d, (4, i * ch + 4), name[:22], size=15)
        for j, c in enumerate(cells):
            sheet.paste(c, (lw + j * cw, i * ch))
    scale = min(1.0, a.max_width / sheet.width)
    sheet = sheet.resize((int(sheet.width * scale), int(sheet.height * scale)), Image.BILINEAR)
    pth = out / f"check_{a.scene}_{Path(a.placed).stem}{'_' + a.tag if a.tag else ''}.jpg"
    sheet.save(pth, quality=88)
    print(pth)


def cmd_boxsheet(fr, a, out):
    """Sheets for drawing 2D boxes: for every object, crops around it in --views photos (best, then spread over the
    trajectory), each with a grid in FULL-RESOLUTION pixel coordinates, so x0 y0 x1 y1 can be read off directly."""
    pts = object_points(json.loads(Path(a.placed).read_text()), a.only)
    vis = visibility(fr, a, pts) if a.visible else None
    per = a.per_sheet
    pw = a.max_width // a.views
    paths = []
    chosen = {}
    for k in range(0, len(pts), per):
        panels = []
        for name, p, used, _ in pts[k:k + per]:
            P = course_to_splat(p)
            views = visible_rank(fr, P)
            if vis is not None:                                    # unoccluded views, then angularly diverse
                views = [v for v in views if vis.get((name, v))]
                picked = []
                for v in views:
                    d = fr.camera(v)[0][:3, 3] - P
                    d = d / np.linalg.norm(d)
                    if all(np.dot(d, e) < np.cos(np.radians(40)) for e in picked_dirs(picked, P)):
                        picked.append(v)
                    if len(picked) == a.views:
                        break
                views = picked + [v for v in views if v not in picked]
            elif len(views) > a.views:
                pool = views[:max(a.views, len(views) // 2)]
                views = [pool[int(i)] for i in np.linspace(0, len(pool) - 1, a.views)]
            row = []
            for s in views[:a.views]:
                c2w, fx, fy, cx, cy, W, H = fr.camera(s)
                u, v, z = fr.project(s, P[None])
                hw = int(np.clip(a.extent * fx / max(z[0], 0.3), 120, W / 2))
                hh = int(hw * 0.75)
                x0, y0 = int(np.clip(u[0] - hw, 0, W - 2 * hw)), int(np.clip(v[0] - hh, 0, H - 2 * hh))
                crop = (x0, y0, min(W, x0 + 2 * hw), min(H, y0 + 2 * hh))
                im = grid_image(fr, s, crop, max_width=pw, step=50 if hw < 400 else 100)
                d = ImageDraw.Draw(im)
                sc = im.width / (crop[2] - crop[0])
                X, Y = (u[0] - crop[0]) * sc, (v[0] - crop[1]) * sc
                d.ellipse([X - 5, Y - 5, X + 5, Y + 5], outline=(255, 0, 255), width=2)
                row.append(im.resize((pw, int(pw * 0.75))))
            panels.append((name, row))
            chosen[name] = list(views[:a.views])
        ph = int(pw * 0.75)
        sheet = Image.new("RGB", (pw * a.views, ph * len(panels)), (30, 30, 30))
        d = ImageDraw.Draw(sheet)
        for i, (name, row) in enumerate(panels):
            for j, im in enumerate(row):
                sheet.paste(im, (j * pw, i * ph))
            label(d, (4, i * ph + ph - 28), name[:40], size=18, fill=(0, 255, 0))
        pth = out / f"boxsheet_{a.scene}_{a.tag or Path(a.placed).stem}_{k // per:02d}.jpg"
        sheet.save(pth, quality=88)
        paths.append(pth)
    (out / f"boxsheet_{a.scene}_{a.tag or Path(a.placed).stem}_views.json").write_text(json.dumps(chosen, indent=1) + "\n")
    print("\n".join(map(str, paths)))
    for k_, v_ in chosen.items():
        print(f"  {k_}: {' '.join(v_)}")


def picked_dirs(stems, P, fr=None):
    out = []
    for v in stems:
        d = FR_CACHE[0].camera(v)[0][:3, 3] - P
        out.append(d / np.linalg.norm(d))
    return out


FR_CACHE = [None]


def visibility(fr, a, pts, tol=0.25, max_views=40):
    """{(name, stem): True} where the object's point is not occluded in that training view: the splat's rendered
    depth at its projection is at least (point depth − tol·depth). GPU (one model load)."""
    from radiance_semantics.paths import find_scene_run, resolve_project_root
    FR_CACHE[0] = fr
    run = find_scene_run(resolve_project_root(a.project_root), a.scene)
    want = {}
    for name, p, _, _ in pts:
        for v in visible_rank(fr, course_to_splat(p))[:max_views]:
            want.setdefault(v, []).append((name, course_to_splat(p)))
    D = render_depths(run, list(want))
    out = {}
    for v, items in want.items():
        if v not in D:
            continue
        depth, alpha, vw, su, sv = D[v]
        c2w = vw.c2w.cpu().numpy()
        for name, P in items:
            pc = (P - c2w[:3, 3]) @ c2w[:3, :3]
            z = -pc[2]
            if z <= 0.3:
                continue
            x, y = int((vw.cx + vw.fx * pc[0] / z) * su), int((vw.cy - vw.fy * pc[1] / z) * sv)
            if 0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]:
                patch = depth[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
                out[(name, v)] = bool(np.median(patch) >= z * (1 - tol))
    return out


def render_depths(run, stems, width=960):
    """{stem: (depth [H, W] m, alpha [H, W], view, scale_u, scale_v)} from the frozen splat, for training views
    (poses as lift.views_from_pipeline: refined, or raw with RADIANCE_POSES=raw). GPU."""
    import torch
    from radiance_semantics.cameras import in_workspace, load_pipeline, train_views
    from radiance_semantics.lift import gaussians_from_model, render_size, view_K, views_from_pipeline
    from radiance_semantics.render import render_features, viewmat_from_c2w
    with in_workspace(run):
        _, pipeline, _, _ = load_pipeline(run)
        cams, files, _ = train_views(pipeline)
        views = {v.stem: v for v in views_from_pipeline(pipeline.model, cams, files)}
        g = gaussians_from_model(pipeline.model)
        del pipeline
    dev = g.means.device
    out = {}
    for stem in dict.fromkeys(stems):
        if stem not in views:
            print(f"  {stem} is not a training view — skipped")
            continue
        vw = views[stem]
        W, H = render_size(vw, width)
        vm, K = viewmat_from_c2w(vw.c2w.to(dev).float()), view_K(vw, W, H).to(dev)
        z = (g.means @ vm[:3, :3].T + vm[:3, 3])[:, 2:3]
        with torch.no_grad():
            img, alpha = render_features(g, z.contiguous(), vm, K, W, H)
        out[stem] = ((img / alpha.clamp_min(1e-6))[..., 0].cpu().numpy(), alpha[..., 0].cpu().numpy(), vw,
                     W / vw.width, H / vw.height)
    return out


def cmd_box(a):
    """3D extents from 2D boxes: JSON {name: {"center": [course], "views": [[frame, x0, y0, x1, y1], ...],
    "band": m (default 0.6), "radius": m (default 2.0)}}. Per view, splat-depth pixels inside the 2D box whose depth
    is within band of the center's depth and whose 3D point lies within radius of the center are unprojected; the
    box is the 2nd-98th percentile extent of all views' points (course frame)."""
    from radiance_semantics.paths import find_scene_run, resolve_project_root
    from radiance_semantics.query import to_course
    spec = json.loads(Path(a.spec).read_text())
    fr = Frames(a.scene)
    run = find_scene_run(resolve_project_root(a.project_root), a.scene)
    stems = [fr.stem(str(v[0])) for o in spec.values() for v in o["views"]]
    D = render_depths(run, stems)
    res = {}
    for name, o in spec.items():
        Pc = course_to_splat(o["center"])
        band, radius = float(o.get("band", 0.6)), float(o.get("radius", 2.0))
        pts, used = [], []
        for f, x0, y0, x1, y1 in o["views"]:
            s = fr.stem(str(f))
            if s not in D:
                continue
            depth, alpha, vw, su, sv = D[s]
            c2w = vw.c2w.cpu().numpy()
            zc = float(-((Pc - c2w[:3, 3]) @ c2w[:3, :3])[2])           # center depth along the view axis
            X0, X1 = int(max(0, x0 * su)), int(min(depth.shape[1], x1 * su))
            Y0, Y1 = int(max(0, y0 * sv)), int(min(depth.shape[0], y1 * sv))
            yy, xx = np.mgrid[Y0:Y1, X0:X1]
            dz, al = depth[Y0:Y1, X0:X1], alpha[Y0:Y1, X0:X1]
            m = (al >= 0.5) & (np.abs(dz - zc) <= band)
            u, v, zz = (xx[m] + 0.5) / su, (yy[m] + 0.5) / sv, dz[m]
            pc = np.stack([(u - vw.cx) / vw.fx * zz, -(v - vw.cy) / vw.fy * zz, -zz], 1)
            P = pc @ c2w[:3, :3].T + c2w[:3, 3]
            P = P[np.linalg.norm(P - Pc, axis=1) <= radius]
            pts.append(P)
            used.append(s)
        if not pts or sum(len(p) for p in pts) < 20:
            print(f"{name:<30} too few points — no box")
            continue
        C = np.array([to_course(p) for p in np.concatenate(pts)])
        lo, hi = np.percentile(C, 2, axis=0), np.percentile(C, 98, axis=0)
        res[name] = {"center": o["center"], "lo": np.round(lo, 3).tolist(), "hi": np.round(hi, 3).tolist(),
                     "size": np.round(hi - lo, 2).tolist(), "n": int(len(C)), "views": used,
                     "picks": [{"frame": s} for s in used]}
        print(f"{name:<30} size {np.round(hi - lo, 2).tolist()} m  lo {res[name]['lo']} hi {res[name]['hi']}  "
              f"({len(C)} px, {len(used)} views)")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")


def cmd_batch(a):
    import torch  # noqa: F401  (GPU)
    from radiance_semantics.annotations import locate_depth
    from radiance_semantics.paths import find_scene_run, resolve_project_root
    from radiance_semantics.query import to_course
    picks = json.loads(Path(a.picks).read_text())
    fr = Frames(a.scene)
    run = find_scene_run(resolve_project_root(a.project_root), a.scene)
    flat = [(name, fr.stem(str(f)), float(u), float(v)) for name, ps in picks.items() for f, u, v in ps]
    res = locate_depth(run, [(s, u, v) for _, s, u, v in flat], log=print, skip_missing=True)
    out = {}
    for (name, s, u, v), r in zip(flat, res):
        if r is None:
            continue
        P, z = r
        out.setdefault(name, []).append({"frame": s, "u": u, "v": v, "course": np.round(to_course(P), 3).tolist(),
                                         "depth": round(float(z), 2)})
    for name, ps in out.items():
        C = np.array([p["course"] for p in ps])
        m = C.mean(0)
        spread = float(max(np.linalg.norm(C - m, axis=1)))
        out[name] = {"picks": ps, "course": np.round(m, 3).tolist(), "spread_m": round(spread, 3)}
        print(f"{name:<28} {np.round(m, 3).tolist()}  spread {spread:.2f} m over {len(ps)}  "
              + "  ".join(f"{p['frame']}:{p['course']}@{p['depth']}m" for p in ps))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sheet", "grid", "tile", "reproj", "check", "boxsheet", "box", "batch"):
        p = sub.add_parser(name)
        p.add_argument("--scene", required=True)
        p.add_argument("--out", default="/tmp/annot")
        p.add_argument("--max-width", type=int, default=1600)
    sp = sub.choices["sheet"]
    sp.add_argument("--every", type=int, default=10)
    sp.add_argument("--start", type=int, default=0)
    sp.add_argument("--cols", type=int, default=4)
    sp.add_argument("--rows", type=int, default=4)
    sp.add_argument("--thumb", type=int, default=480)
    gp = sub.choices["grid"]
    gp.add_argument("frame")
    gp.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    gp.add_argument("--step", type=int)
    tp = sub.choices["tile"]
    tp.add_argument("frames", nargs="+")
    tp.add_argument("--step", type=int)
    rp = sub.choices["reproj"]
    rp.add_argument("--point", nargs=4, action="append", metavar=("NAME", "X", "Y", "Z"), help="course frame")
    rp.add_argument("--queries", help="a query JSON (docs/phase5_queries/*.json or queries.json)")
    rp.add_argument("--only", nargs="+", help="with --queries: just these query texts")
    rp.add_argument("--frames", nargs="+")
    rp.add_argument("--auto", type=int, default=0, help="add the N photos that see each point best")
    cp = sub.choices["check"]
    cp.add_argument("placed", help="a batch --json output or a query file")
    cp.add_argument("--only", nargs="+")
    cp.add_argument("-k", type=int, default=4, help="views per point")
    cp.add_argument("--crop-size", type=int, nargs=2, default=(360, 240))
    cp.add_argument("--spread", action="store_true", help="spread the views over the trajectory, not just the best")
    cp.add_argument("--tag", default="")
    xp = sub.choices["boxsheet"]
    xp.add_argument("placed", help="a query file, batch/box json or {name: [x, y, z]}")
    xp.add_argument("--only", nargs="+")
    xp.add_argument("--views", type=int, default=3)
    xp.add_argument("--per-sheet", type=int, default=4)
    xp.add_argument("--extent", type=float, default=1.3, help="half-width of the crop in metres at the object")
    xp.add_argument("--tag", default="")
    xp.add_argument("--visible", action="store_true", help="only unoccluded training views, >= 40 deg apart (GPU)")
    bx = sub.choices["box"]
    bx.add_argument("spec")
    bx.add_argument("--json")
    bp = sub.choices["batch"]
    bp.add_argument("picks")
    bp.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "batch":
        return cmd_batch(a) or 0
    if a.cmd == "box":
        return cmd_box(a) or 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fr = Frames(a.scene)
    {"sheet": cmd_sheet, "grid": cmd_grid, "tile": cmd_tile, "reproj": cmd_reproj, "check": cmd_check, "boxsheet": cmd_boxsheet}[a.cmd](fr, a, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
