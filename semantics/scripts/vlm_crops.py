"""VLM judge, part 1 (kitchen env, CPU; 24 Dec 2026): crops of each chosen goal in the goal check's views.

For every record of `evaluate --out ROOT`, the chosen goal is projected into the views OwlVerifier.views_for picks, and
two crops are saved, long side 512 px: "box" (2 x the projected box's longer side, the box outlined in red) and "plain" (1.2 x, no
outline). The manifest holds what part 3 needs.   python scripts/vlm_crops.py --root ROOT --sets folded absent2 --out DIR
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.verify import OwlVerifier  # noqa: E402

WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"
SIDE = 512


def crop(im, b, pad, outline):
    """Square crop of pad x the box's longer side, clipped to the image, resized to SIDE on its longer side."""
    W, H = im.size
    cx, cy, half = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) * pad / 2
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(round(min(W, cx + half))), int(round(min(H, cy + half)))
    f = SIDE / max(x1 - x0, y1 - y0)
    out = im.crop((x0, y0, x1, y1)).resize((max(1, round((x1 - x0) * f)), max(1, round((y1 - y0) * f))), Image.BICUBIC)
    if outline:
        ImageDraw.Draw(out).rectangle([(b[0] - x0) * f, (b[1] - y0) * f, (b[2] - x0) * f - 1, (b[3] - y0) * f - 1],
                                      outline=(255, 0, 0), width=4)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--sets", nargs="+", default=["folded", "absent2"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", nargs="+", default=["backroom", "flightroom", "mid_gate"])
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    man = []
    a.tiers = {(c, q["text"]): q.get("tier") for c in a.scenes
               for q in json.loads((WS / c / "semantics/queries.json").read_text())["queries"] if q.get("set") in a.sets}
    for scene in a.scenes:
        v = OwlVerifier(WS / scene)
        tf = json.loads((WS / scene / "transforms.json").read_text())
        paths = {Path(fr["file_path"]).stem: WS / scene / fr["file_path"] for fr in tf["frames"]}
        for s in a.sets:
            for i, r in enumerate(json.loads((Path(a.root) / scene / s / "L-C.json").read_text())["records"]):
                t = r.get("top")
                rec = dict(scene=scene, set=s, text=r["text"], negative=bool(r["negative"]), hit_box=bool(r.get("hit_box")),
                           accept_score=r.get("owl_score", r.get("accept_score")), peak=r.get("peak"), views=[], tier=r.get("tier") or a.tiers.get((scene, r["text"])))
                for k, (stem, b) in enumerate(v.views_for(t["centroid"], t["box"]["lo"], t["box"]["hi"]) if t else []):
                    im = Image.open(paths[stem]).convert("RGB")
                    sx, sy = im.size[0] / v.cams[stem][5], im.size[1] / v.cams[stem][6]
                    b = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
                    names = {}
                    for kind, pad, line in (("box", 2.0, True), ("plain", 1.2, False)):
                        names[kind] = f"{scene}__{s}__{i:03d}__{k}__{kind}.jpg"
                        crop(im, b, pad, line).save(out / "crops" / names[kind], quality=95)
                    rec["views"].append(dict(frame=stem, **names))
                man.append(rec)
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=float))
    print(len(man), "records,", sum(len(m["views"]) for m in man), "views")


if __name__ == "__main__":
    main()
