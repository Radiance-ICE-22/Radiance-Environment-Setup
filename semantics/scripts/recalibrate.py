#!/usr/bin/env python3
"""Recalibrate goal choice and acceptance on the folded dev set (5 Dec 2026; numpy only, reads owl_eval.py output).

Input: owl_eval.py --split devtest records (top-k candidates per query with their cluster score, OWLv2 score and
per-candidate hit flags). For every method/floor and every goal-choice rule it reports:
  * hits with every candidate accepted, absent firing;
  * acceptance by s = peak x OWLv2(chosen): threshold-free hits at 0 absent firing and hit_auc;
  * the operating threshold by two rules, fitted on ALL queries:
      max0   just above the highest absent object (the 1 Dec rule)
      cost   maximise hits - wrong goals - LAMBDA * absent firing (LAMBDA = 2: an accepted absent costs two hits)
  * leave-one-scene-out (LOSO): fit the threshold on two scenes, apply to the third, pooled. This is the honest
    estimate of how a threshold transfers to an unseen scene.

Goal-choice rules (k = the top-k from the query, ranked by cluster score):
  top1     the relevancy top candidate (today)
  owl      the candidate with the highest OWLv2 score
  prod     argmax over candidates of (cluster score / top score) ** BETA x OWLv2
  prodc    prod x sigmoid(vocabulary contrast)
  guard    keep top1 unless another candidate's OWLv2 beats it by >= MARGIN and top1's OWLv2 < LOW

  python scripts/recalibrate.py owl_devtest.json --out recal.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.evaluate import accept_curve  # noqa: E402

LAMBDA = 2.0


def choose(r, rule, beta=0.5, margin=0.15, low=0.10):
    n = r["n_candidates"]
    if not n:
        return None
    owl = r["owl"]
    if rule == "top1":
        return 0
    if rule == "owl":
        return int(np.argmax(owl))
    if rule == "prod":
        s0 = max(r["cands"][0]["score"], 1e-12)
        v = [(c["score"] / s0) ** beta * o for c, o in zip(r["cands"], owl)]
        return int(np.argmax(v))
    if rule == "prodc":                          # prod with the vocabulary contrast folded in (owl_contrast.py)
        s0 = max(r["cands"][0]["score"], 1e-12)
        cs = r.get("contrast") or [None] * n
        v = [(c["score"] / s0) ** beta * o * sig(x or 0.0) for c, o, x in zip(r["cands"], owl, cs)]
        return int(np.argmax(v))
    if rule == "guard":
        j = int(np.argmax(owl))
        return j if (owl[0] < low and owl[j] - owl[0] >= margin) else 0
    raise ValueError(rule)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


SCORES = {
    "po": lambda r, j: r["peak"] * r["owl"][j],
    # vocabulary contrast (owl_contrast.py): peak x OWLv2 x sigmoid(contrast); no vocabulary match = no change
    "poc": lambda r, j: r["peak"] * r["owl"][j] * sig((r.get("contrast") or [None] * (j + 1))[j] or 0.0),
}


def records_for(recs, rule, hit_key="cand_hitbox", score="po", **kw):
    out = []
    for r in recs:
        j = choose(r, rule, **kw)
        o = {"scene": r["scene"], "text": r["text"], "negative": r["negative"], "subset": r["subset"],
             "n_candidates": r["n_candidates"]}
        o["s"] = -1.0 if j is None else float(SCORES[score](r, j))
        o["chosen"] = j
        if not r["negative"]:
            o["hit"] = bool(j is not None and r[hit_key][j])
        out.append(o)
    return out


def at(R, thr):
    pos = [r for r in R if not r["negative"]]
    neg = [r for r in R if r["negative"]]
    return {"hits": sum(r["hit"] and r["s"] >= thr for r in pos),
            "wrong": sum((not r["hit"]) and r["n_candidates"] > 0 and r["s"] >= thr for r in pos),
            "fire": sum(r["n_candidates"] > 0 and r["s"] >= thr for r in neg), "n_pos": len(pos), "n_neg": len(neg)}


def fit(R, how):
    neg = [r["s"] for r in R if r["negative"] and r["n_candidates"]]
    if how == "max0":
        return round(max(neg) + 1e-4, 4) if neg else 0.0
    cands = sorted({0.0} | {round(r["s"] + 1e-4, 4) for r in R if r["s"] >= 0})
    best = max(cands, key=lambda t: (lambda m: m["hits"] - m["wrong"] - LAMBDA * m["fire"])(at(R, t)))
    return best


def loso(R, how):
    tot = defaultdict(int)
    per = {}
    for sc in sorted({r["scene"] for r in R}):
        thr = fit([r for r in R if r["scene"] != sc], how)
        m = at([r for r in R if r["scene"] == sc], thr)
        per[sc] = {"threshold": thr, **m}
        for k, v in m.items():
            tot[k] += v
    return dict(tot), per


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="owl_eval.py --split devtest output(s)")
    ap.add_argument("--rules", nargs="+", default=["top1", "owl", "prod", "guard"])
    ap.add_argument("--scores", nargs="+", default=["po"], choices=list(SCORES))
    ap.add_argument("--keys", nargs="*", help="only these method|floor keys")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    recs = {}
    for p in a.inputs:
        recs.update(json.loads(Path(p).read_text())["records"])
    out = {}
    print(f"{'method|floor':<26} {'rule':<6} {'hits':>6} {'fire':>6} {'@0abs':>6} {'auc':>6} | "
          f"{'max0 thr':>8} h/w/f      {'cost thr':>8} h/w/f      | LOSO max0 h/w/f   LOSO cost h/w/f")
    for key, rs in recs.items():
      if a.keys and key not in a.keys:
          continue
      for score in a.scores:
        for rule in a.rules:
            R = records_for(rs, rule, score=score)
            pts, s = accept_curve(R, "s", "hit")
            row = {"hits_all": pts[-1]["hits"], "fire_all": pts[-1]["fire"], "n_pos": s["n_pos"], "n_neg": s["n_neg"],
                   "hits_at_0_absent": s.get("hits_at_0_absent"), "hit_auc": s.get("hit_auc")}
            for how in ("max0", "cost"):
                thr = fit(R, how)
                row[how] = {"threshold": thr, **at(R, thr)}
                tot, per = loso(R, how)
                row[f"loso_{how}"] = {**tot, "per_scene": per}
            row["misses"] = [r["text"] + f" ({r['scene']})" for r in R if not r["negative"] and not r["hit"]]
            out[f"{key}|{rule}|{score}"] = row
            f = lambda m: f"{m['hits']}/{m['wrong']}/{m['fire']}"       # noqa: E731
            print(f"{key:<26} {rule:<5} {score:<4}{row['hits_all']:>3}/{row['n_pos']:<2} {row['fire_all']:>3}/{row['n_neg']:<2} "
                  f"{row['hits_at_0_absent']:>6} {row['hit_auc']:>6} | {row['max0']['threshold']:>8} {f(row['max0']):<10} "
                  f"{row['cost']['threshold']:>8} {f(row['cost']):<10} | {f(row['loso_max0']):<17} {f(row['loso_cost'])}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
