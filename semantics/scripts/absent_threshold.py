"""Fit the goal check's acceptance threshold on dev: present queries from the folded set, absents from the folded set
plus absent2 (10 Dec 2026). Reads the eval files written by `evaluate --set folded|absent2 --variants L-C`.

For each threshold candidate (the current 0.072, and the smallest that keeps the absent false-accept rate at or below
0, 1, 2, 5 %): right goals accepted, wrong goals accepted, absents accepted. An absent with no candidate is never accepted.

  python scripts/absent_threshold.py [--test pool2]     # --test also reports a seen test set at each threshold
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"


def records(set_name, file="L-C", root=None):
    out = []
    pat = Path(root) / f"*/{set_name}/{file}.json" if root else WS / f"*/semantics/*/eval/{set_name}/{file}.json"
    for f in sorted(glob.glob(str(pat))):
        d = json.loads(Path(f).read_text())
        for r in d["records"]:
            out.append(dict(r, scene=d["scene"]))
    if not out:
        raise SystemExit(f"no eval files for {set_name}")
    return out


def score(r):
    return r["accept_score"] if r.get("accept_score") is not None else -1.0


def at(recs, t):
    pos = [r for r in recs if not r["negative"]]
    neg = [r for r in recs if r["negative"]]
    return dict(right=sum(r["hit_box"] and score(r) >= t for r in pos), wrong=sum((not r["hit_box"]) and score(r) >= t
                for r in pos), n_pos=len(pos), absent=sum(score(r) >= t for r in neg), n_neg=len(neg))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", help="also report this (already seen) set at each threshold")
    ap.add_argument("--file", default="L-C", help="eval file stem, e.g. L-C.samgrow (scripts/eval_config.py)")
    ap.add_argument("--root", help="read DIR/<scene>/<set>/ (evaluate --out DIR) instead of the runs' eval folders")
    a = ap.parse_args(argv)
    dev = records("folded", a.file, a.root) + records("absent2", a.file, a.root)
    neg = np.sort([score(r) for r in dev if r["negative"]])[::-1]
    print(f"dev: {sum(not r['negative'] for r in dev)} present, {len(neg)} absents "
          f"({int((neg >= 0).sum())} with a candidate)")
    print("highest absents:", ", ".join(f"{r['text']} ({r['scene']}) {score(r):.4f}" for r in
                                        sorted([r for r in dev if r['negative']], key=score, reverse=True)[:8]))
    cands = {"current 0.072": 0.072}
    for fa in (0.0, 0.01, 0.02, 0.05):
        k = int(np.floor(fa * len(neg)))            # absents allowed above the threshold
        cands[f"<= {fa:.0%} absents"] = float(neg[k]) + 1e-4 if neg[k] >= 0 else 0.0
    test = records(a.test, a.file, a.root) if a.test else None
    for name, t in cands.items():
        m = at(dev, t)
        line = (f"{name:16s} t={t:.4f}  dev: right {m['right']}/{m['n_pos']}, wrong {m['wrong']}, "
                f"absents {m['absent']}/{m['n_neg']}")
        if test:
            mt = at(test, t)
            line += f"  | {a.test}: right {mt['right']}/{mt['n_pos']}, wrong {mt['wrong']}, absents {mt['absent']}/{mt['n_neg']}"
        print(line)


if __name__ == "__main__":
    main()
