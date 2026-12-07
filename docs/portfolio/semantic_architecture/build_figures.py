#!/usr/bin/env python3
"""Extra figures for the portfolio page (kitchen env, CPU), from real photos and the real default query:

  source ~/Radiance/figs/figs_env.sh && CUDA_VISIBLE_DEVICES= python docs/portfolio/semantic_architecture/build_figures.py

img/inputs_<scene>.jpg     one training photo per scene
img/pyramid_crops.jpg      the CLIP crop pyramid on a photo: one crop per scale, coloured by scale group
img/rerank_hosereel.jpg    the two candidates of "hose reel": relevancy #1 (rejected by OWLv2) vs #2 (chosen)
data/contrast_examples.json  query logit vs the best COCO labels on the candidate's best OWLv2 box
"""
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "semantics"), str(REPO / "figs")]
import radiance_semantics.query as Q  # noqa: E402
from radiance_semantics.evaluate import load_scene  # noqa: E402
from radiance_semantics.paths import find_scene_run  # noqa: E402
from radiance_semantics.store import read_table  # noqa: E402
from radiance_semantics.teachers import SCALE_GROUPS, TeacherSettings  # noqa: E402
from radiance_semantics.verify import QueryVerifier, iou_many  # noqa: E402

IMG, DATA = HERE / "img", HERE / "data"
GROUP_RGB = [(80, 200, 255), (255, 200, 40), (255, 80, 140)]


def font(n):
    p = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    return ImageFont.truetype(str(p), n) if p.exists() else ImageFont.load_default()


def tag(d, xy, text, n=18, fill=(255, 255, 255)):
    f = font(n)
    bb = d.textbbox(xy, text, font=f)
    d.rectangle([bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3], fill=(0, 0, 0))
    d.text(xy, text, font=f, fill=fill)


def photo(run, stem):
    tf = json.loads((run.scene_dir / "transforms.json").read_text())
    for f in tf["frames"]:
        if Path(f["file_path"]).stem == stem:
            return Image.open(run.scene_dir / f["file_path"]).convert("RGB")
    raise KeyError(stem)


def frames(run):
    tf = json.loads((run.scene_dir / "transforms.json").read_text())
    return sorted(Path(f["file_path"]).stem for f in tf["frames"])


def inputs():
    for scene in ("backroom", "flightroom", "mid_gate"):
        run = find_scene_run(Path.home() / "Radiance/figs", scene)
        st = frames(run)
        im = photo(run, st[len(st) // 3])
        im.thumbnail((1280, 1280))
        im.save(IMG / f"inputs_{scene}.jpg", quality=85)


def pyramid():
    run = find_scene_run(Path.home() / "Radiance/figs", "backroom")
    im = photo(run, frames(run)[60])
    im.thumbnail((1280, 1280))
    W, H = im.size
    d = ImageDraw.Draw(im, "RGBA")
    s = TeacherSettings()
    short = min(W, H)
    cx, cy = W * 0.5, H * 0.58
    for sc in s.scales:
        g = next(i for i, (lo, hi) in enumerate(SCALE_GROUPS) if lo <= sc < hi)
        side = sc * short
        x0, y0 = cx - side / 2, cy - side / 2
        d.rectangle([x0, y0, x0 + side, y0 + side], outline=GROUP_RGB[g] + (255,), width=3)
    side = s.scales[2] * short                      # the stride grid of one scale: crops overlap by half
    for k in range(-3, 4):
        x0 = cx - side / 2 + k * side * s.stride_frac
        d.rectangle([x0, H * 0.12, x0 + side, H * 0.12 + side], outline=(255, 255, 255, 70), width=1)
    tag(d, (12, 12), "CLIP crop pyramid: 7 square crop sizes, 5–50 % of the short side, stride = half a crop", 18)
    for g, (name, rgb) in enumerate(zip(("small (5, 12.5 %)", "medium (20, 27.5, 35 %)", "large (42.5, 50 %)"), GROUP_RGB)):
        tag(d, (12, H - 34 - 30 * (2 - g)), f"scale group {g}: {name}", 16, rgb)
    im.save(IMG / "pyramid_crops.jpg", quality=86)


def views_tile(run, qv, cand, text, label, n=2, h=300):
    v = qv.verifier(run.scene_dir)
    q = qv.text.encode([text])[0]
    ex = sorted(v.explain(cand, q), key=lambda e: -e["score"])[:n]
    tiles = []
    for e in ex:
        im = photo(run, e["frame"])
        d = ImageDraw.Draw(im)
        d.rectangle(e["projected"], outline=(255, 210, 0), width=5)
        if e["owl_box"]:
            d.rectangle(e["owl_box"], outline=(255, 60, 220), width=5)
        r = h / im.height
        im = im.resize((int(im.width * r), h))
        tiles.append(im)
    W = sum(t.width for t in tiles) + 8 * (len(tiles) - 1)
    row = Image.new("RGB", (W, h), (16, 16, 16))
    x = 0
    for t in tiles:
        row.paste(t, (x, 0))
        x += t.width + 8
    tag(ImageDraw.Draw(row), (10, 10), label, 17)
    return row


def rerank():
    run = find_scene_run(Path.home() / "Radiance/figs", "backroom")
    t = read_table(run.semantics_dir / run.run / "lift")
    sc, enc, qv = load_scene(run.scene_dir), Q.TextEncoder.for_table(t), QueryVerifier()
    s = Q.Settings()
    res = qv.apply(Q.run_query(t, sc, "hose reel", enc, s), run.scene_dir, "hose reel", s)
    by_rel = {c["relevancy_rank"]: c for c in res["candidates"]}
    a, b = by_rel[1], res["candidates"][0]
    r1 = views_tile(run, qv, a, "hose reel", f"relevancy #1 · cluster score {a['score']:.1f} · OWLv2 {a['owl']:.3f} · contrast {a['contrast']}")
    r2 = views_tile(run, qv, b, "hose reel", f"relevancy #{b['relevancy_rank']} · cluster score {b['score']:.1f} · OWLv2 {b['owl']:.3f}"
                                             f" · contrast {b['contrast']}  → chosen")
    W = max(r1.width, r2.width)
    out = Image.new("RGB", (W, r1.height + r2.height + 10), (16, 16, 16))
    out.paste(r1, (0, 0))
    out.paste(r2, (0, r1.height + 10))
    out.save(IMG / "rerank_hosereel.jpg", quality=86)
    s0 = a["score"]
    return {"query": "hose reel", "scene": "backroom", "beta": s.rerank_beta,
            "candidates": [{"relevancy_rank": c["relevancy_rank"], "cluster_score": c["score"], "owl": c["owl"], "contrast": c["contrast"],
                            "prod": round((c["score"] / s0) ** s.rerank_beta * c["owl"], 4)} for c in sorted(res["candidates"], key=lambda c: c["relevancy_rank"])],
            "verify": res["verify"]}


def contrast_examples():
    out = []
    qv = QueryVerifier()
    for scene, text in (("flightroom", "toaster"), ("flightroom", "microwave"), ("mid_gate", "basketball"), ("mid_gate", "beach ball")):
        run = find_scene_run(Path.home() / "Radiance/figs", scene)
        t = read_table(run.semantics_dir / run.run / "lift")
        s = Q.Settings()
        res = qv.apply(Q.run_query(t, load_scene(run.scene_dir), text, Q.TextEncoder.for_table(t), s), run.scene_dir, text, s)
        c = res["candidates"][0]
        v = qv.verifier(run.scene_dir)
        q = qv.text.encode([text])[0]
        best = max(v.explain(c, q), key=lambda e: e["score"])
        f = v.frame(best["frame"])
        k = int(np.argmin(np.abs(f["boxes"] - np.asarray(best["owl_box"], np.float32)).sum(1)))
        e = f["emb"][k].astype(np.float32)
        logit = lambda E: (E @ e + f["shift"][k]) * f["scale"][k]            # noqa: E731
        Vn = v.vocab_emb / np.linalg.norm(v.vocab_emb, axis=1, keepdims=True)
        syn = (Vn @ (q / np.linalg.norm(q))) >= v.syn_cos
        lv = logit(v.vocab_emb)
        order = np.argsort(-lv)[:6]
        out.append({"scene": scene, "query": text, "frame": best["frame"], "query_logit": round(float(logit(q)), 3),
                    "query_owl": round(float(1 / (1 + np.exp(-logit(q)))), 4),
                    "top_vocab": [{"label": v.vocab[i], "logit": round(float(lv[i]), 3), "synonym_ignored": bool(syn[i])} for i in order],
                    "candidate_contrast": c["contrast"], "accept_score": res["verify"]["accept_score"],
                    "accepted": res["verify"]["accepted"], "threshold": s.accept_threshold})
        print(text, out[-1]["query_logit"], out[-1]["top_vocab"][:2], out[-1]["accepted"], flush=True)
    return out


def main():
    IMG.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    for p in (HERE / "figspec" / "out").glob("*.jpg"):
        shutil.copy(p, IMG / p.name)
    inputs()
    pyramid()
    rr = rerank()
    ce = contrast_examples()
    (DATA / "examples.json").write_text(json.dumps({"rerank_hosereel": rr, "contrast": ce}, indent=1) + "\n")
    print("done")


if __name__ == "__main__":
    main()
