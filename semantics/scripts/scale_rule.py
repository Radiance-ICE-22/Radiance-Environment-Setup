#!/usr/bin/env python3
"""Crop-scale choice rules, replayed on the per-group dump of scale_choice.py (12 Dec 2026, dev only, CPU).

The default keeps the crop-scale group with the highest relevancy peak. Groups may differ in how high they peak on
anything (a coarse crop averages more context), so the raw peak can favour one group whatever the phrase. Rules, fixed
before any result was looked at:

  default      highest raw peak, floor 0.50 (= the shipped query; scale_choice.py rule "default")
  calib        per scene and group g, b_g = median peak of the absent2 phrases (36 COCO-80 names per scene, a fixed
               vocabulary, so it can be computed for any new scene); keep the group with the highest peak_g - b_g,
               floor 0.50 in that group
  calib@0.45   as calib, floor 0.45 in the chosen group
  fallback     the default; if its goal scores under 0.072, the other groups' goals (floor 0.50, the default re-rank
               inside each) are tried and the one with the highest accept score kept

Accept score = the chosen group's peak x OWLv2 x sigmoid(contrast); threshold re-fitted at <= 1 / 2 / 5 % of the 139 dev
absents. Because absent2 calibrates `calib`, its absents are in-sample for it: the folded absents (31) are reported too.

  python scripts/scale_rule.py <scale_dump.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scale_choice import acc_of, pick_in, rule as base_rule  # noqa: E402,F401

RULES = ("default", "calib", "calib@0.45", "fallback")


def baselines(rows):
    b = {}
    for scene in {r["scene"] for r in rows}:
        A = [r for r in rows if r["scene"] == scene and r["set"] == "absent2"]
        G = len(A[0]["groups"])
        b[scene] = [float(np.median([r["groups"][g]["0.50"]["peak"] for r in A])) for g in range(G)]
    return b


def choose(r, name, B):
    G = r["groups"]
    if name == "default":
        return pick_in(G[int(np.argmax([gr["0.50"]["peak"] for gr in G]))]["0.50"])
    if name.startswith("calib"):
        f = name.split("@")[1] if "@" in name else "0.50"
        g = int(np.argmax([gr["0.50"]["peak"] - B[r["scene"]][i] for i, gr in enumerate(G)]))
        return pick_in(G[g][f])
    if name == "fallback":
        d = choose(r, "default", B)
        if d is not None and d[1] >= 0.072:
            return d
        picks = [p for p in (pick_in(gr["0.50"]) for gr in G) if p]
        return max(picks, key=lambda p: p[1]) if picks else d
    raise ValueError(name)


def summary(rows, B, label, absent_sets):
    pres = [r for r in rows if not r["negative"]]
    negs = [r for r in rows if r["negative"] and r["set"] in absent_sets]
    print(f"\n{label}: {len(pres)} present, {len(negs)} absents ({'+'.join(absent_sets)})")
    for name in RULES:
        P = [choose(r, name, B) for r in pres]
        N = np.sort([(p[1] if (p := choose(r, name, B)) else -1.0) for r in negs])[::-1]
        right = np.array([p[1] for p in P if p and p[0]["hit_box"]])
        wrong = np.array([p[1] for p in P if p and not p[0]["hit_box"]])
        line = f"  {name:11s} right goal {len(right):2d}"
        for fa in (0.01, 0.02, 0.05):
            t = N[int(np.floor(fa * len(N)))] + 1e-6
            line += f" | <={fa:.0%}: {int((right >= t).sum()):2d} · {int((wrong >= t).sum())} · {int((N >= t).sum())}"
        line += f" | @0.072: {int((right >= 0.072).sum()):2d} · {int((wrong >= 0.072).sum())} · {int((N >= 0.072).sum())}"
        print(line)


def main(path):
    rows = json.loads(Path(path).read_text())
    B = baselines(rows)
    for s, b in sorted(B.items()):
        print(f"baseline peaks {s:10s} (fine / middle / coarse):", " / ".join(f"{x:.3f}" for x in b))
    dev = [r for r in rows if r["set"] in ("folded", "absent2")]
    summary(dev, B, "dev, right · wrong · absents at the re-fitted threshold", ("folded", "absent2"))
    summary(dev, B, "dev, folded absents only (not used for calibration)", ("folded",))
    print("\nchosen group and outcome changes vs default (dev present):")
    for r in dev:
        if r["negative"]:
            continue
        out = []
        for name in RULES:
            p = choose(r, name, B)
            out.append("none" if p is None else f"{'hit' if p[0]['hit_box'] else 'MISS'} {p[1]:.3f}")
        if len({o.split()[0] for o in out}) > 1 or len({(o.split() + ['0'])[1] >= '0.072' for o in out}) > 1:
            print(f"  {r['scene'][:10]:10s} {r['text'][:24]:24s}", " | ".join(f"{n}: {o}" for n, o in zip(RULES, out)))


if __name__ == "__main__":
    main(sys.argv[1])
