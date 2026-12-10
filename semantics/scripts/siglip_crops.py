"""Third-scorer probe, part 1 (kitchen env, CPU; 11 Dec 2026): export square crops of each goal in the goal check's views.

For every record of the given eval sets (L-C), the chosen goal ("top": centroid + box, course frame) is projected into
the views OwlVerifier.views_for picks (the same views the OWLv2 check uses); a square crop of 1.2x the projected box's
longer side, clipped to the image, is saved. Part 2 (siglip_score.py, owlv2 env) scores the crops.

  python scripts/siglip_crops.py --sets folded absent2 pool2 --out <dir>
"""
import argparse
import glob
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.verify import OwlVerifier  # noqa: E402

WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["folded", "absent2"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=float, default=1.2)
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    manifest = []
    for set_name in a.sets:
        for f in sorted(glob.glob(str(WS / f"*/semantics/*/eval/{set_name}/L-C.json"))):
            d = json.loads(Path(f).read_text())
            scene = d["scene"]
            v = OwlVerifier(WS / scene)
            tf = json.loads((WS / scene / "transforms.json").read_text())
            paths = {Path(fr["file_path"]).stem: WS / scene / fr["file_path"] for fr in tf["frames"]}
            for r in d["records"]:
                t = r.get("top")
                rec = dict(scene=scene, set=set_name, text=r["text"], negative=bool(r["negative"]),
                           hit_box=r.get("hit_box"), accepted=r.get("accepted"), accept_score=r.get("accept_score"),
                           peak=r.get("peak"), owl=(t or {}).get("owl"), contrast=(t or {}).get("contrast"), crops=[])
                if t:
                    for k, (stem, b) in enumerate(v.views_for(t["centroid"], t["box"]["lo"], t["box"]["hi"])):
                        im = Image.open(paths[stem]).convert("RGB")
                        W, H = im.size
                        _, _, _, _, _, w0, h0 = v.cams[stem]
                        sx, sy = W / w0, H / h0                     # transforms.json size vs the stored image size
                        cx, cy = (b[0] + b[2]) / 2 * sx, (b[1] + b[3]) / 2 * sy
                        side = max((b[2] - b[0]) * sx, (b[3] - b[1]) * sy) * a.pad
                        box = (max(0, cx - side / 2), max(0, cy - side / 2), min(W, cx + side / 2), min(H, cy + side / 2))
                        name = f"{scene}__{set_name}__{r['text'].replace(' ', '_').replace('/', '_')}__{k}.jpg"
                        im.crop(tuple(int(round(x)) for x in box)).save(out / "crops" / name, quality=92)
                        rec["crops"].append(dict(file=name, frame=stem))
                manifest.append(rec)
            print(scene, set_name, len(d["records"]), flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float))
    print("wrote", out / "manifest.json", len(manifest), "records,", sum(len(m["crops"]) for m in manifest), "crops")


if __name__ == "__main__":
    main()
