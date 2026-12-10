"""H2 (11 Dec 2026): some query words get high OWLv2 scores on ordinary boxes, so one global threshold is unfair.

For every dev query (folded + absent2) the query's OWLv2 logit is computed on every precomputed box of every frame of
its scene (owlv2/frames, ~450k-750k boxes per scene). The background of a query = percentiles of that distribution.

  1. The test: are the background levels of the absents that score high (and get accepted) higher than those of other
     queries? Does the candidate's logit stand further above its own background for right goals than for absents?
  2. M3: replace the OWLv2 score sigmoid(l) by a calibrated one, sigmoid(l - P_q + b), where P_q is the query's
     background percentile in this scene and b a constant (b only rescales; the threshold is re-fitted at <= 2 % of the
     dev absents), or use the gap l - P_q alone with the peak and contrast.

  python scripts/h2_prior.py margin_diag2.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.verify import VOCAB_FILE, OwlTextEncoder  # noqa: E402
from margin_sim import load, sig  # noqa: E402
from h1_lookalike import best_views, logits, fit, n_absents  # noqa: E402

WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"
PCTS = (50, 90, 99, 99.5, 99.9)


def backgrounds(scene, texts, T):
    """{text: {pct: logit}} over all boxes of the scene's frames."""
    Q = np.stack([T[t] for t in texts]).T.astype(np.float32)          # 512 x n
    parts = []
    for f in sorted((WS / scene / "semantics" / "owlv2" / "frames").glob("*.npz")):
        z = np.load(f)
        E = z["emb"].astype(np.float32)
        parts.append(((E @ Q) + z["shift"][:, None]) * z["scale"][:, None])
    L = np.concatenate(parts)
    P = np.percentile(L, PCTS, axis=0)
    return {t: {p: float(P[k, i]) for k, p in enumerate(PCTS)} | {"max": float(L[:, i].max()), "n": len(L)}
            for i, t in enumerate(texts)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diag")
    a = ap.parse_args(argv)
    d = load(a.diag)
    enc = OwlTextEncoder()
    coco = [w.strip() for w in VOCAB_FILE.read_text().splitlines() if w.strip()]
    C = enc.encode(coco)
    scenes = sorted({m["scene"] for m in d["meta"]})
    bg = {}
    for s in scenes:
        texts = sorted({m["text"] for m in d["meta"] if m["scene"] == s})
        bg[s] = backgrounds(s, texts, d["T"])
        print(s, len(texts), "queries over", next(iter(bg[s].values()))["n"], "boxes", flush=True)

    rows = []
    for i, m in enumerate(d["meta"]):
        q = d["T"][m["text"]]
        qn = q / np.linalg.norm(q)
        J = best_views(d, i, q)
        b = bg[m["scene"]][m["text"]]
        if not J:
            rows.append(dict(m, l=-20.0, c_coco=0.0, bg=b)); continue
        lq = logits(d, J, q[None])[:, 0]
        lc = logits(d, J, C)
        keep = C @ qn < 0.8
        rows.append(dict(m, l=float(lq.mean()), c_coco=float(np.mean(lq - lc[:, keep].max(1))), bg=b))

    # ---- 1. the test
    print("\n== H2: background level of each query (logit percentiles over all boxes of its scene)")
    for kind in ("right", "wrong", "absent"):
        R = [r for r in rows if r["kind"] == kind]
        for p in (99, 99.9):
            v = np.array([r["bg"][p] for r in R])
            g = np.array([r["l"] - r["bg"][p] for r in R])
            print(f"  {kind:6s} P{p:<5}: median {np.median(v):+.2f} (IQR {np.percentile(v, 25):+.2f}..{np.percentile(v, 75):+.2f}); "
                  f"candidate - P{p}: median {np.median(g):+.2f}")
    print("  high-scoring absents vs their background:")
    for r in sorted([r for r in rows if r["kind"] == "absent"], key=lambda r: -(r["accept"] or 0))[:8]:
        print(f"    {r['text']:14s} {r['scene']:10s} acc {r['accept']:.4f}  l {r['l']:+.2f}  P99 {r['bg'][99]:+.2f}  "
              f"P99.9 {r['bg'][99.9]:+.2f}  max {r['bg']['max']:+.2f}  l-P99.9 {r['l'] - r['bg'][99.9]:+.2f}")
    absP = np.array([r["bg"][99.9] for r in rows if r["kind"] == "absent"])
    absA = np.array([r["accept"] for r in rows if r["kind"] == "absent"])
    print(f"  absents: Spearman(P99.9, accept score) = {np.corrcoef(np.argsort(np.argsort(absP)), np.argsort(np.argsort(absA)))[0, 1]:+.2f}")

    # ---- 2. M3
    nn = n_absents()
    kind = [r["kind"] for r in rows]
    peak = np.array([r["peak"] for r in rows]); l = np.array([r["l"] for r in rows]); cc = np.array([r["c_coco"] for r in rows])
    print(f"\n== M3: calibrated OWLv2 score (threshold re-fitted at <= 2 % of {nn} dev absents)")
    print(f"  {'current, replayed':34s} {fit(peak * sig(l) * sig(cc), kind, nn)}")
    for p in PCTS:
        P = np.array([r["bg"][p] for r in rows])
        for bshift in (-2.0, 0.0, 2.0):
            print(f"  {f'sig(l - P{p} {bshift:+.0f})':34s} {fit(peak * sig(l - P + bshift) * sig(cc), kind, nn)}")
        print(f"  {f'sig(l) * sig(l - P{p})':34s} {fit(peak * sig(l) * sig(l - P) * sig(cc), kind, nn)}")
    out = Path(a.diag).with_suffix(".h2.json")
    out.write_text(json.dumps(rows, default=float))
    print("rows →", out)


if __name__ == "__main__":
    main()
