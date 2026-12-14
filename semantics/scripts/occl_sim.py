"""Goal-check views with a stricter occlusion filter, and which rejected right goals are occlusion cases (14 Dec 2026).

Replays the current view rule (centre offset, 4 views >= 20 deg apart, mean of best 2) keeping only views whose
visible fraction (view_diag.py: 64 points inside the candidate box vs the cached splat depth) is at least 0.25 / 0.5 / 0.75.
  python view_diag.py view_diag.json   # kitchen, CPU
  python occl_sim.py view_diag.json
"""
import json, sys
from pathlib import Path
import numpy as np
sys.argv = [sys.argv[0], sys.argv[1]]
sys.path.insert(0, str(Path.home() / "Radiance/Radiance-Environment-Setup/semantics/scripts"))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import view_sim as V          # runs its own report; we only reuse select/agg/evaluate
from sklearn.metrics import roc_auc_score
R = V.R
off = lambda w: w["off"] + 0.03 * w["z"]
def report(name, rule):
    m, acc = V.evaluate(rule)
    y = [1 if k == "right" else 0 for k, a in acc.values() if k in ("right", "absent")]
    s = [a for k, a in acc.values() if k in ("right", "absent")]
    print(f"{name:34s} right {m['right_at_072']}  absent {m['absent_at_072']}  wrong {m['wrong_at_072']}  max_absent {m['max_absent']}  right>max_absent {m['right_above_max_absent']}  auroc {roc_auc_score(y, s):.4f}")
report("current (chosen views)", lambda r: V.agg([w for w in r["views"] if w["chosen"]]))
for vm in (0.0, 0.25, 0.5, 0.75):
    report(f"current rule, vis >= {vm}", lambda r, vm=vm: V.agg(V.select(r, off, 4, 20, vm)))
print()
print("rejected right goals: chosen views' visible fraction and score; best view with vis >= 0.5")
for r in R:
    if r["kind"] == "right" and not r["accepted"]:
        ch = [(round(w["vis"], 2), round(w["score"], 3)) for w in r["views"] if w["chosen"]]
        good = [w for w in r["views"] if w["vis"] >= 0.5]
        b = max(good, key=lambda w: w["score"]) if good else None
        print(f"  {r['scene']:10s} {r['text']:22s} accept {r['accept']:.3f}  chosen (vis, owl) {ch}  views vis>=0.5: {len(good)}/{len(r['views'])}  best owl {b['score'] if b else None}")
print()
vis = np.array([w["vis"] for r in R for w in r["views"] if w["chosen"]])
print(f"chosen views: {len(vis)}, with vis < 0.25: {(vis < 0.25).sum()}, < 0.5: {(vis < 0.5).sum()}")
for k in ("right", "absent"):
    v = np.array([w["vis"] for r in R if r["kind"] == k for w in r["views"] if w["chosen"]])
    print(f"  {k}: {len(v)} chosen views, mean vis {v.mean():.2f}, vis<0.5 {(v < 0.5).mean():.0%}")
