#!/usr/bin/env python3
"""Why does the per-query-scale CLIP pyramid match or beat the SAM region methods under the goal check?

Reads the 5 Dec recalibration records (folded dev, 67 present / 31 absent; owl_eval.py + owl_contrast.py, floor 0.50)
for the pyramid, LangSplat SAM ViT-H levels (our lift) and Occam's LGS, applies the 7 Dec rule (re-rank by
(S_k/S_1)^0.5 * OWLv2, accept score = peak * OWLv2 * sigmoid(contrast)) and splits every present query into:
  cand_miss   no top-5 candidate is on the object (a relevancy / localisation miss)
  choice_miss a top-5 candidate is on the object but the re-rank picks another
  right       the chosen candidate is on the object
and prints, per method: those counts, accepted right goals at the threshold just above the highest absent, that
threshold, which absents set it, and the queries where the methods disagree.
  python3 semantics/scripts/sam_vs_pyramid.py
"""
import gzip
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "Research notes" / "experiment results" / "2026-12-05_recalibration"
METHODS = ("pyramid", "langsplat", "occam")
sig = lambda x: 1.0 / (1.0 + np.exp(-x))          # noqa: E731


def evaluate(r):
    """Chosen candidate, its acceptance score, and the outcome class."""
    if not r["n_candidates"]:
        return {"s": 0.0, "cls": "absent" if r["negative"] else "no_cand", "peak": r.get("peak") or 0.0, "owl": 0.0, "c": None, "j": None}
    s0 = max(r["cands"][0]["score"], 1e-12)
    j = int(np.argmax([(c["score"] / s0) ** 0.5 * o for c, o in zip(r["cands"], r["owl"])]))
    c = (r.get("contrast") or [0.0] * (j + 1))[j] or 0.0
    s = r["peak"] * r["owl"][j] * sig(c)
    if r["negative"]:
        cls = "absent"
    elif r["cand_hitbox"][j]:
        cls = "right"
    elif any(r["cand_hitbox"]):
        cls = "choice_miss"
    else:
        cls = "cand_miss"
    return {"s": float(s), "cls": cls, "peak": r["peak"], "owl": r["owl"][j], "c": c, "j": j,
            "n_cands": r["n_candidates"], "hit_rank": next((k + 1 for k, h in enumerate(r.get("cand_hitbox") or []) if h), None),
            "box_vol": float(np.prod(np.subtract(r["cands"][j]["box"]["hi"], r["cands"][j]["box"]["lo"]))),
            "n_gauss": r["cands"][j]["n"]}


def main():
    d = json.load(gzip.open(RES / "owl_devtest_c.json.gz"))
    E = {m: {(r["scene"], r["text"]): evaluate(r) for r in d["records"][f"{m}|0.5"]} for m in METHODS}
    keys = sorted(E["pyramid"])
    print("per method (folded dev, floor 0.50, 7 Dec rule)")
    for m in METHODS:
        e = E[m]
        pos = [k for k in keys if e[k]["cls"] != "absent"]
        neg = [k for k in keys if e[k]["cls"] == "absent"]
        cnt = {c: sum(e[k]["cls"] == c for k in pos) for c in ("right", "choice_miss", "cand_miss", "no_cand")}
        top_abs = sorted(neg, key=lambda k: -e[k]["s"])[:3]
        t = e[top_abs[0]]["s"] + 1e-9
        acc = sum(e[k]["cls"] == "right" and e[k]["s"] >= t for k in pos)
        wrong = sum(e[k]["cls"] != "right" and e[k]["s"] >= t for k in pos)
        acc72 = sum(e[k]["cls"] == "right" and e[k]["s"] >= 0.072 for k in pos)
        rs = np.array([e[k]["s"] for k in pos if e[k]["cls"] == "right"])
        ns = np.array([e[k]["s"] for k in neg])
        auc = float(np.mean([[a > b for b in ns] for a in rs]))
        print(f"\n{m:9s} right {cnt['right']} · choice miss {cnt['choice_miss']} · candidate miss {cnt['cand_miss']} · no candidate {cnt['no_cand']}")
        print(f"          accepted right at 0 absents {acc} (threshold {t:.4f}, wrong {wrong}) · at 0.072: {acc72} · AUROC right-vs-absent {auc:.3f}")
        print("          highest absents:", ", ".join(f"{k[0][:4]}/{k[1]} {e[k]['s']:.3f}" for k in top_abs))
        print(f"          median over right goals: peak {np.median([e[k]['peak'] for k in pos if e[k]['cls']=='right']):.3f}, "
              f"OWLv2 {np.median([e[k]['owl'] for k in pos if e[k]['cls']=='right']):.3f}, score {np.median(rs):.3f}; "
              f"median absent score {np.median(ns):.4f}; candidates per query {np.mean([e[k].get('n_cands',0) for k in keys]):.2f}")
    print("\nqueries where the methods disagree (present):")
    print(f"{'scene/query':42s}" + "".join(f"{m:>26s}" for m in METHODS))
    for k in keys:
        if E["pyramid"][k]["cls"] == "absent":
            continue
        cl = [E[m][k]["cls"] for m in METHODS]
        acc = [E[m][k]["cls"] == "right" and E[m][k]["s"] >= 0.072 for m in METHODS]
        if len(set(cl)) > 1 or len(set(acc)) > 1:
            print(f"{(k[0][:5] + '/' + k[1])[:42]:42s}" + "".join(
                f"{E[m][k]['cls'][:11]:>12s} {E[m][k]['s']:.3f} r{E[m][k].get('hit_rank') or '-'}{'*' if a else ' '}" .rjust(26) for m, a in zip(METHODS, acc)))
    print("\n(* = right and accepted at 0.072; rN = relevancy rank of the first candidate on the object)")
    print("\nabsents, top 8 per method:")
    for m in METHODS:
        neg = sorted([k for k in keys if E[m][k]["cls"] == "absent"], key=lambda k: -E[m][k]["s"])[:8]
        print(f"{m:9s}", ", ".join(f"{k[1]} {E[m][k]['s']:.3f}" for k in neg))


if __name__ == "__main__":
    main()
