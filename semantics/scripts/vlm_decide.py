"""pool4: default goal check vs default x VLM judge, by the rule frozen with the set (docs/phase5_queries/build_pool4.py).
  python scripts/vlm_decide.py POOL4_DIR
"""
import sys
from math import comb

import numpy as np
from vlm_eval import RULES, load

T_DEFAULT, T_JUDGE = 0.072, 0.03725
man = load(sys.argv[1])
f0, f1 = RULES["default goal check"], RULES["PRIMARY accept x VLM (box)"]
value = {"right": 1, "wrong": -1, "absent": -1}
for m in man:
    m["a0"], m["a1"] = f0(m) >= T_DEFAULT, f1(m) >= T_JUDGE
    m["d"] = value[m["kind"]] * (int(m["a1"]) - int(m["a0"]))


def row(name, ms):
    n = {k: sum(m["kind"] == k for m in ms) for k in value}
    c = lambda a: " · ".join(str(sum(m[a] and m["kind"] == k for m in ms)) for k in value)  # noqa: E731
    print(f"{name:32s} present {n['right'] + n['wrong']:3d} (right goal {n['right']:3d})  absent {n['absent']:3d} | default {c('a0'):12s}| judge "
          f"{c('a1'):12s}| better {sum(m['d'] > 0 for m in ms)} worse {sum(m['d'] < 0 for m in ms)}")


print("accepted: right · wrong · absents")
row("ALL", man)
for key in ("tier", "scene"):
    for v in sorted({m[key] for m in man}):
        row(v, [m for m in man if m[key] == v])
for s in sorted({m["scene"] for m in man}):
    row(f"{s} absents", [m for m in man if m["scene"] == s and m["tier"] == "absent"])
for name, f in (("default", f0), ("judge", f1)):
    p = np.array([f(m) for m in man if m["kind"] == "right"])
    q = np.array([f(m) for m in man if m["negative"]])
    print(name, "AUROC right goals vs absents", round(float(np.mean((p[:, None] > q) + 0.5 * (p[:, None] == q))), 4))
b, w = sum(m["d"] > 0 for m in man), sum(m["d"] < 0 for m in man)
pv = sum(comb(b + w, k) for k in range(b, b + w + 1)) / 2 ** (b + w)
R = [sum(m[a] and m["kind"] == "right" for m in man) for a in ("a0", "a1")]
F = [sum(m[a] and m["kind"] != "right" for m in man) for a in ("a0", "a1")]
ok = R[1] >= R[0] and F[1] <= F[0]
print(f"right {R[0]} -> {R[1]}, false {F[0]} -> {F[1]}, better {b} worse {w}, one-sided sign test p = {pv:.4f}  =>",
      "REFUTED" if not ok else "CONFIRMED" if pv <= 0.05 else "NOT CONFIRMED")
for m in sorted(man, key=lambda m: (m["d"], m["kind"], m["scene"])):
    if m["d"] or m["a0"] and m["kind"] != "right" or (m["kind"] != "absent" and not (m["a0"] and m["a1"] and m["kind"] == "right")):
        print(f"  {m['d']:+d} {m['kind']:6s} {m['scene']:14s} {m['tier']:12s} {m['text']:36s} accept "
              f"{m['accept_score'] if m['accept_score'] is not None else -1:.4f} P(yes) {m['box']:.3f}  default {'ACC' if m['a0'] else 'rej'} judge {'ACC' if m['a1'] else 'rej'}")
