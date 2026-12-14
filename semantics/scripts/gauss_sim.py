"""Replay the goal check's view rules with the Gaussian-based visibility of gauss_vis.py (14 Dec 2026).

  python gauss_sim.py gauss_vis.json
Rules: the current views; the current rule (centre offset, 4 views >= 20 deg apart, mean of best 2) keeping only views with
Gaussian visibility >= t; and largest-visible-size ranking (vis_px). Accept score = peak x OWLv2 x sigmoid(contrast) as in
verify.verify_result; reports right / absent / wrong accepted at 0.072, right goals above the highest absent, and the
right-vs-absent AUROC over the 89 folded dev candidates (22 absents have a candidate). Re-ranking among the top 5 is not
replayed.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "Radiance/Radiance-Environment-Setup/semantics/scripts"))
src = sys.argv[1]
with contextlib.redirect_stdout(io.StringIO()):
    import view_sim as V            # reuses its select / agg / evaluate (its own report is discarded)
from sklearn.metrics import roc_auc_score

R = json.load(open(src))
skip = [(r["scene"], r["text"]) for r in R if r.get("n_members") is None]
print(f"{len(R)} candidates; members not recovered for {len(skip)}: {skip}")
for r in R:
    for w in r["views"]:
        w["vis"] = w["gvis"] if w.get("gvis") is not None else w["vis_box"]
        w["vis_px"] = w.get("gvis_px") or 0.0
V.R = R
off = lambda w: w["off"] + 0.03 * w["z"]


def report(name, rule):
    m, acc = V.evaluate(rule)
    y = [1 if k == "right" else 0 for k, a in acc.values() if k in ("right", "absent")]
    s = [a for k, a in acc.values() if k in ("right", "absent")]
    print(f"{name:40s} right {m['right_at_072']:2d}  absent {m['absent_at_072']}  wrong {m['wrong_at_072']}  "
          f"max_absent {m['max_absent']:.4f}  right>max_absent {m['right_above_max_absent']}  auroc {roc_auc_score(y, s):.4f}")


report("current (chosen views)", lambda r: V.agg([w for w in r["views"] if w["chosen"]]))
for t in (0.0, 0.25, 0.5, 0.75, 0.9):
    report(f"current rule, gauss vis >= {t}", lambda r, t=t: V.agg(V.select(r, off, 4, 20, t)))
for n in (4, 6, 8):
    for t in (0.0, 0.5):
        report(f"largest visible n={n}, vis >= {t}, best 2", lambda r, n=n, t=t: V.agg(V.select(r, lambda w: -w["vis_px"], n, 20, t)))
        report(f"largest visible n={n}, vis >= {t}, mean", lambda r, n=n, t=t: V.agg(V.select(r, lambda w: -w["vis_px"], n, 20, t), top=n))

print("\nrejected right goals: chosen views (box vis, gauss vis, owl); best owl among views with gauss vis >= 0.5")
for r in R:
    if r["kind"] == "right" and not r["accepted"]:
        ch = [(round(w["vis_box"], 2), round(w["vis"], 2), round(w["score"], 3)) for w in r["views"] if w["chosen"]]
        good = [w for w in r["views"] if w["vis"] >= 0.5]
        b = max((w["score"] for w in good), default=None)
        print(f"  {r['scene']:10s} {r['text']:22s} members {r['n_members']}  chosen {ch}  views gvis>=0.5 {len(good)}/{len(r['views'])}  best owl {b and round(b, 3)}")

for k in ("right", "absent"):
    vb = np.array([w["vis_box"] for r in R if r["kind"] == k for w in r["views"] if w["chosen"]])
    vg = np.array([w["vis"] for r in R if r["kind"] == k for w in r["views"] if w["chosen"]])
    print(f"{k}: chosen views {len(vg)}, mean vis box {vb.mean():.2f} / gauss {vg.mean():.2f}, gauss vis < 0.5 {(vg < 0.5).mean():.0%}")
