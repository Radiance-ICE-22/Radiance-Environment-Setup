"""Third-scorer probe, part 3 (any env; 11 Dec 2026): does SigLIP reject OWLv2's confusions and keep the right goals?

Rule fixed before looking: a candidate's SigLIP score = mean of its best two views (as the OWLv2 score); combined with
the current accept score by product (AND). Threshold re-fitted so that at most 2 % of all dev absents (folded + absent2,
with or without a candidate) are accepted. pool2 (seen) is reported at the dev threshold, apart.

  python scripts/siglip_eval.py <dir>
"""
import json
import sys
from pathlib import Path

import numpy as np


def cand_score(m, key="siglip", top=2):
    v = sorted((c[key] for c in m["crops"] if key in c), reverse=True)[:top]
    return float(np.mean(v)) if v else None


def kind(m):
    return "absent" if m["negative"] else ("right" if m["hit_box"] else "wrong")


def main(d):
    man = json.loads((Path(d) / "manifest.json").read_text())
    for m in man:
        m["sg"] = cand_score(m)
        m["acc"] = m["accept_score"] if m["accept_score"] is not None else -1.0
    dev = [m for m in man if m["set"] in ("folded", "absent2")]
    test = [m for m in man if m["set"] == "pool2"]
    n_neg = sum(m["negative"] for m in dev)

    print("== probe: the cases that motivated it")
    show = [m for m in dev if kind(m) == "absent" and m["acc"] >= 0.04] + [m for m in dev if kind(m) == "wrong" and m["sg"] is not None] \
        + [m for m in dev if kind(m) == "right" and not m["accepted"]]
    for m in show:
        views = ", ".join(f"{c['siglip']:.3f}" for c in m["crops"])
        print(f"  {kind(m):6s} {m['scene']:10s} {m['text']:22s} accept {m['acc']:.4f} {'ACC' if m['accepted'] else 'rej'}  "
              f"SigLIP {m['sg'] if m['sg'] is None else round(m['sg'], 4)}  views [{views}]")

    def summary(S, label):
        kinds = [kind(m) for m in dev]
        s = np.array([x if x is not None else -1.0 for x in S])
        pos = s[[k == "right" for k in kinds]]
        wr = s[[k == "wrong" for k in kinds]]
        neg = np.sort(s[[k == "absent" for k in kinds]])[::-1]
        neg = np.concatenate([neg, -np.ones(max(0, n_neg - len(neg)))])
        t = neg[int(np.floor(0.02 * n_neg))] + 1e-9
        au = float(np.mean(pos[:, None] > neg[None, :]))
        print(f"  {label:34s} dev: right {int((pos >= t).sum())}/{len(pos) + len(wr)}, wrong {int((wr >= t).sum())}, "
              f"absents {int((neg >= t).sum())}/{n_neg}, AUROC {au:.4f}  (t={t:.3g})")
        return t

    print(f"\n== dev (threshold at <= 2 % of {n_neg} absents)")
    t0 = summary([m["acc"] if m["acc"] >= 0 else None for m in dev], "current accept score")
    t1 = summary([m["sg"] for m in dev], "SigLIP alone")
    t2 = summary([m["acc"] * m["sg"] if (m["sg"] is not None and m["acc"] >= 0) else None for m in dev],
                 "current x SigLIP (AND)")
    t3 = summary([m["peak"] * m["sg"] if m["sg"] is not None else None for m in dev], "peak x SigLIP (SigLIP for OWLv2)")

    print("\n== pool2 (seen test), at the dev thresholds")
    for label, f, t in (("current accept score", lambda m: m["acc"], t0),
                        ("current x SigLIP (AND)", lambda m: m["acc"] * m["sg"] if m["sg"] is not None and m["acc"] >= 0 else -1, t2),
                        ("peak x SigLIP", lambda m: m["peak"] * m["sg"] if m["sg"] is not None else -1, t3)):
        k = [kind(m) for m in test]
        s = np.array([f(m) for m in test])
        print(f"  {label:34s} right {int(((s >= t) & np.array([x == 'right' for x in k])).sum())}/{sum(x != 'absent' for x in k)}, "
              f"wrong {int(((s >= t) & np.array([x == 'wrong' for x in k])).sum())}, "
              f"absents {int(((s >= t) & np.array([x == 'absent' for x in k])).sum())}/{sum(x == 'absent' for x in k)}")
    out = Path(d) / "siglip_eval.json"
    out.write_text(json.dumps([{k: m[k] for k in ("scene", "set", "text", "negative", "hit_box", "acc", "sg", "peak")}
                               for m in man], default=float))


if __name__ == "__main__":
    main(sys.argv[1])
