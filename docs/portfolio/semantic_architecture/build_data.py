#!/usr/bin/env python3
"""Chart data for the portfolio scrollytelling page, from the REAL recalibration records (5 Dec 2026).

Reads Research notes/experiment results/2026-12-05_recalibration/owl_devtest_c.json.gz (owl_eval.py --split devtest +
owl_contrast.py; 67 present / 31 absent queries over backroom, flightroom, mid_gate; per-query-scale CLIP pyramid)
and writes data/charts.json. numpy only:  python3 docs/portfolio/semantic_architecture/build_data.py
"""
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RES = REPO / "Research notes" / "experiment results" / "2026-12-05_recalibration"
sig = lambda x: 1.0 / (1.0 + np.exp(-x))          # noqa: E731


def choose_prod(r, beta=0.5):
    s0 = max(r["cands"][0]["score"], 1e-12)
    return int(np.argmax([(c["score"] / s0) ** beta * o for c, o in zip(r["cands"], r["owl"])]))


def rows(recs, rule, score):
    out = []
    for r in recs:
        if not r["n_candidates"]:
            out.append({"text": r["text"], "scene": r["scene"], "absent": r["negative"], "s": None, "hit": False if not r["negative"] else None})
            continue
        j = 0 if rule == "top1" else choose_prod(r)
        c = (r.get("contrast") or [None] * (j + 1))[j]
        s = r["peak"] * r["owl"][j] * (sig(c or 0.0) if score == "poc" else 1.0)
        out.append({"text": r["text"], "scene": r["scene"], "absent": r["negative"], "s": round(float(s), 4),
                    "peak": r["peak"], "owl": r["owl"][j], "contrast": c, "relevancy_rank": j + 1,
                    "hit": None if r["negative"] else bool(r["cand_hitbox"][j])})
    return out


def curve(R):
    ts = sorted({x["s"] for x in R if x["s"] is not None}, reverse=True)
    pos = [x for x in R if not x["absent"]]
    neg = [x for x in R if x["absent"]]
    pts = [{"t": None, "hits": 0, "wrong": 0, "fire": 0}]
    for t in ts:
        ok = lambda x: x["s"] is not None and x["s"] >= t           # noqa: E731
        pts.append({"t": t, "hits": sum(ok(x) and x["hit"] for x in pos), "wrong": sum(ok(x) and not x["hit"] for x in pos),
                    "fire": sum(ok(x) for x in neg)})
    return {"n_pos": len(pos), "n_neg": len(neg), "points": pts}


def main():
    d = json.load(gzip.open(RES / "owl_devtest_c.json.gz"))
    recs = d["records"]["pyramid|0.5"]
    old, new = rows(recs, "top1", "po"), rows(recs, "prod", "poc")
    recal = json.loads((RES / "recal_c.json").read_text())
    methods = []
    for label, key in (("Per-query-scale CLIP pyramid", "pyramid|0.5|prod|poc"), ("LangSplat SAM ViT-H levels", "langsplat|0.5|prod|poc"),
                       ("Occam's LGS", "occam|0.5|prod|poc"), ("Pyramid + LangSplat fused", "pyramid+langsplat|0.5|prod|poc"),
                       ("Pyramid + Occam fused", "pyramid+occam|0.5|prod|poc"), ("All three fused", "pyramid+langsplat+occam|0.5|prod|poc")):
        r = recal[key]
        methods.append({"method": label, "goals": r["hits_all"], "n_pos": r["n_pos"], "hits_at_0_absent": r["hits_at_0_absent"],
                        "hit_auc": r["hit_auc"], "threshold": r["max0"]["threshold"],
                        "at_threshold": {k: r["max0"][k] for k in ("hits", "wrong", "fire")},
                        "loso": {k: r["loso_max0"][k] for k in ("hits", "wrong", "fire")},
                        "loso_thresholds": {s: v["threshold"] for s, v in r["loso_max0"]["per_scene"].items()}})
    ladder = []
    for label, key in (("1 Dec config: relevancy top-1, peak × OWLv2", "pyramid|0.5|top1|po"),
                       ("+ re-rank top 5 (prod)", "pyramid|0.5|prod|po"),
                       ("+ vocabulary contrast, no re-rank", "pyramid|0.5|top1|poc"),
                       ("Proposed: re-rank + contrast", "pyramid|0.5|prod|poc")):
        r = recal[key]
        ladder.append({"step": label, "goals": r["hits_all"], "hits_at_0_absent": r["hits_at_0_absent"], "hit_auc": r["hit_auc"],
                       "threshold": r["max0"]["threshold"], "at_threshold": {k: r["max0"][k] for k in ("hits", "wrong", "fire")},
                       "loso": {k: r["loso_max0"][k] for k in ("hits", "wrong", "fire")}})
    out = {
        "source": "Research notes/experiment results/2026-12-05_recalibration (intellisense08, branch semantic/pool, commit c7a0141)",
        "set": "folded dev: 67 present / 31 absent queries, backroom + flightroom + mid_gate; in-sample (no held-out test)",
        "acceptance_curve": {"old_1dec": curve(old), "proposed": curve(new),
                             "note": "x = absent queries accepted (false positives), y = correct goals accepted, as the acceptance threshold falls"},
        "scores": {"old_1dec": old, "proposed": new,
                   "note": "one dot per query: acceptance score of the chosen candidate; absent = false-positive risk; threshold 0.159 (old) / 0.072 (proposed)"},
        "contrast_strip": [{"text": x["text"], "scene": x["scene"], "absent": x["absent"], "hit": x["hit"], "contrast": x["contrast"]}
                           for x in new if x["s"] is not None and x["contrast"] is not None],
        "methods": methods,
        "ladder": ladder,
        "progress": [
            {"date": "2026-10-08", "label": "October default (per-query-scale pyramid, LERF negatives, floor 0.55, accept by peak)", "set": "29 present / 6 absent (old dev)",
             "goal_rate": 22 / 29, "accepted_rate_at_0_absent": 13 / 29},
            {"date": "2026-12-01", "label": "Structure negatives, box rule, floor 0.50, peak × OWLv2", "set": "43 present / 15 absent (dev)",
             "goal_rate": 40 / 43, "accepted_rate_at_0_absent": 33 / 43},
            {"date": "2026-12-01", "label": "Frozen config on the test split (run once)", "set": "24 present / 16 absent (test)",
             "goal_rate": 24 / 24, "accepted_rate_at_0_absent": 20 / 24},
            {"date": "2026-12-05", "label": "Re-rank + vocabulary contrast (now the default)", "set": "67 present / 31 absent (folded dev)",
             "goal_rate": 65 / 67, "accepted_rate_at_0_absent": 60 / 67}],
        "progress_note": "different query sets per row; read as a trajectory, not a controlled comparison",
    }
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "charts.json").write_text(json.dumps(out, indent=1) + "\n")
    print("charts.json:", {k: (len(v) if isinstance(v, list) else "obj") for k, v in out.items()})


if __name__ == "__main__":
    main()
