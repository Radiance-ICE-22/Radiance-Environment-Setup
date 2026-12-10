"""Store, for every top candidate on the folded dev set, the OWLv2 boxes its goal-check views match (embeddings, shift,
scale), so contrast vocabularies and margin rules can be replayed offline with margin_sim.py (10 Dec 2026).

  python scripts/margin_diag.py margin_diag.npz [--sets folded absent2]   # kitchen env, CPU
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.verify import OwlTextEncoder, OwlVerifier, iou_many  # noqa: E402

WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"


def main(out, sets=("folded",)):
    enc = OwlTextEncoder()
    meta, embs, shs, scs, owner, view = [], [], [], [], [], []
    files = [(s, f) for s in sets for f in sorted(glob.glob(str(WS / f"*/semantics/*/eval/{s}/L-C.json")))]
    for set_name, f in files:
        d = json.load(open(f))
        v = OwlVerifier(WS / d["scene"])
        for r in d["records"]:
            t = r.get("top")
            if not t:
                continue
            i = len(meta)
            meta.append(dict(scene=d["scene"], set=set_name, text=r["text"], centroid=t["centroid"], peak=r["peak"], owl=t["owl"], contrast=t["contrast"],
                             accept=r["accept_score"],
                             kind="absent" if r["negative"] else ("right" if r["hit_box"] else "wrong")))
            for k, (stem, b) in enumerate(v.views_for(t["centroid"], t["box"]["lo"], t["box"]["hi"])):
                fr = v.frame(stem)
                iou, inside, rel = iou_many(b, fr["boxes"])
                m = np.flatnonzero((iou >= 0.2) | ((inside >= 0.8) & (rel >= 0.10)))
                for j in m:
                    embs.append(fr["emb"][j].astype(np.float16)); shs.append(fr["shift"][j]); scs.append(fr["scale"][j])
                    owner.append(i); view.append(k)
            print(d["scene"], meta[-1]["kind"], r["text"], flush=True)
    texts = sorted({m["text"] for m in meta})
    np.savez_compressed(out, emb=np.array(embs), shift=np.array(shs, np.float32), scale=np.array(scs, np.float32),
                        owner=np.array(owner), view=np.array(view), texts=np.array(texts),
                        text_emb=enc.encode(texts), meta=json.dumps(meta))
    print("wrote", out, len(embs), "boxes")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="margin_diag.npz")
    ap.add_argument("--sets", nargs="+", default=["folded"])
    a = ap.parse_args()
    main(a.out, a.sets)
