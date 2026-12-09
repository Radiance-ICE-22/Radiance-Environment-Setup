"""Replay goal-check view-selection rules over view_diag.py output (no OWLv2 runs), 9 Dec 2026.

Each rule picks views of the top candidate (filters, a ranking key, n views >= 20 deg apart) and combines their OWLv2 scores;
the accept score is peak x OWLv2 x sigmoid(contrast) as in verify.verify_result. Reports right goals / absents accepted at
0.072, right goals above the highest absent, and the right-vs-absent AUROC. Re-ranking among the top 5 is not replayed.

  python view_diag.py view_diag.json   # kitchen env, CPU, ~10 min
  python view_sim.py view_diag.json
"""
import json, sys, itertools
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.home() / "Radiance/Radiance-Environment-Setup/semantics"))
from radiance_semantics.verify import OwlVerifier

WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"
R = json.load(open(sys.argv[1]))
cams = {s: OwlVerifier(WS / s).cams for s in {r["scene"] for r in R}}
cents = {}
for f in WS.glob("*/semantics/*/eval/folded/L-C.json"):
    d = json.load(open(f))
    for r in d["records"]:
        if r.get("top"):
            cents[(d["scene"], r["text"])] = np.array(r["top"]["centroid"]) * [1, -1, -1]
sig = lambda x: 1 / (1 + np.exp(-x))


def select(r, key, n, sep_deg, vis_min, in_min=0.6, z_max=9.0, area_min=0.0):
    P = cents[(r["scene"], r["text"])]
    V = [w for w in r["views"] if w["vis"] >= vis_min and w["inside"] >= in_min and 0.5 <= w["z"] <= z_max
         and w["area"] >= area_min]
    V.sort(key=key)
    out, dirs = [], []
    for w in V:
        d = cams[r["scene"]][w["stem"]][0][:3, 3] - P
        d = d / np.linalg.norm(d)
        if all(np.degrees(np.arccos(np.clip(d @ e, -1, 1))) >= sep_deg for e in dirs):
            out.append(w); dirs.append(d)
        if len(out) == n:
            break
    return out


def agg(views, top=2):
    t = sorted(views, key=lambda w: -w["score"])[:top]
    if not t:
        return 0.0, 0.0
    cs = [w["contrast"] for w in t if w["contrast"] is not None]
    return float(np.mean([w["score"] for w in t])), float(np.mean(cs)) if cs else 0.0


def evaluate(rule):
    acc = {}
    for r in R:
        o, c = rule(r)
        acc[(r["scene"], r["text"])] = (r["kind"], r["peak"] * o * sig(c))
    right = sorted(a for k, a in acc.values() if k == "right")
    absent = sorted(a for k, a in acc.values() if k == "absent")
    wrong = [a for k, a in acc.values() if k == "wrong"]
    thr = 0.072
    mx = max(absent)
    return dict(right_at_072=sum(a >= thr for a in right), absent_at_072=sum(a >= thr for a in absent),
                wrong_at_072=sum(a >= thr for a in wrong), max_absent=round(mx, 4),
                right_above_max_absent=sum(a > mx for a in right),
                right_above_2nd_absent=sum(a > absent[-2] for a in right)), acc



def agg2(views, how):
    if not views: return 0.0, 0.0
    s=np.array([w['score'] for w in views]); c=np.array([0.0 if w['contrast'] is None else w['contrast'] for w in views])
    if how=='mean': return float(s.mean()), float(c.mean())
    if how=='median': return float(np.median(s)), float(np.median(c))
    if how=='vismean':
        wt=np.array([w['vis'] for w in views])+1e-3; return float((s*wt).sum()/wt.sum()), float((c*wt).sum()/wt.sum())
    if how=='geo2':  # top-2 by score, but contrast from all
        o=np.sort(s)[::-1][:2].mean(); return float(o), float(c.mean())
rules={"current(chosen)": lambda r: agg([w for w in r["views"] if w["chosen"]])}
keys={"offcentre": lambda w: w["off"] + 0.03 * w["z"], "area*vis": lambda w: -w["area"]*w["vis"], "vis,off": lambda w: -w["vis"]+w["off"]}
for (kn,k),n,vm,how in itertools.product(keys.items(),[4,6,8,12],[0.0,0.5],['mean','median','vismean','geo2']):
    rules[f"{kn} n={n} vis>={vm} {how}"]=(lambda k,n,vm,how: lambda r: agg2(select(r,k,n,20,vm),how))(k,n,vm,how)
out=[]
for name,rule in rules.items():
    m,acc=evaluate(rule)
    pos=[a for k,a in acc.values() if k=='right']; neg=[a for k,a in acc.values() if k=='absent']
    m['auroc']=round(np.mean([p>q for p in pos for q in neg]),4)
    out.append((name,m))
out.sort(key=lambda t:(-t[1]['right_above_max_absent'],-t[1]['auroc']))
for name,m in [o for o in out if o[0]=='current(chosen)']+out[:15]: print(f"{name:35s} {m}")
