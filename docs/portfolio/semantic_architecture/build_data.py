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


# Held-out tests and the 8–11 Dec studies (added 11 Dec 2026). Counts copied from docs/SEMANTIC_EXPERIMENTS.md §4h, §4i,
# §4l, §4s, §4w–4z and SEMANTICS.md §22–§39; rows are the 7 Dec default (re-rank + contrast, threshold 0.072)
# unless they say "with the judge" (added 30 Dec 2026).
HELDOUT = {
    "heldout": {
        "note": "phrases naming objects that are in the room: what the drone would be sent to. Held-out sets were frozen in "
                "the repo before any method ran on them, then scored once. All rows are the 7 Dec gate (threshold 0.072) except the last, which adds the VLM judge (0.03725).",
        "rows": [
            {"set": "Development (folded dev)", "split": "dev, tuned on", "frozen": None, "n": 67, "right": 60, "wrong": 1, "not_found": 6,
             "source": "SEMANTIC_EXPERIMENTS.md §4h"},
            {"set": "New objects (pool2)", "split": "held out, run once 8 Dec", "frozen": "609c8ec", "n": 10, "right": 8, "wrong": 0, "not_found": 2,
             "source": "§4i"},
            {"set": "New phrasings of dev objects (pool2)", "split": "held out, run once 8 Dec", "frozen": "609c8ec", "n": 45, "right": 36, "wrong": 2,
             "not_found": 7, "source": "§4i"},
            {"set": "New wordings of dev objects (pool3)", "split": "held out, run once 11 Dec", "frozen": "91a99d3", "n": 52, "right": 42, "wrong": 0,
             "not_found": 10, "source": "§4s"},
            {"set": "pool4, without the judge", "split": "held out, run once 24 Dec", "frozen": "f1a4877", "n": 92, "right": 69, "wrong": 3, "not_found": 20, "source": "§4z"},
            {"set": "pool4, with the judge (now the default)", "split": "held out, run once 24 Dec", "frozen": "f1a4877", "n": 92, "right": 72, "wrong": 2, "not_found": 18,
             "source": "§4z"}],
    },
    "absent_rates": {
        "note": "phrases for objects that are NOT in the room, accepted by mistake (the false-accept rate). Every accepted one is a look-alike.",
        "rows": [
            {"set": "Development (31 folded + 108 COCO-80 names, absent2)", "split": "dev", "n": 139, "accepted": 3,
             "examples": ["umbrella → umbrella-style softbox light", "baseball bat → near the camera tripod", "cat → plush toy on a chair"], "source": "§4l"},
            {"set": "pool2 new absents", "split": "held out", "n": 20, "accepted": 2, "examples": ["toilet → backroom 0.086", "toilet → flightroom 0.089"],
             "source": "§4i"},
            {"set": "pool3 ImageNet absents", "split": "held out", "n": 168, "accepted": 4,
             "examples": ["rugby ball → beach ball (×2)", "assault rifle (backroom)", "binoculars (flightroom)"], "source": "§4s"},
            {"set": "pool4 ImageNet absents, without the judge", "split": "held out", "n": 164, "accepted": 16,
             "examples": ["tricycle → garden cart", "chainsaw → toy helicopter", "crutch → camera tripod"], "source": "§4z"},
            {"set": "pool4 ImageNet absents, with the judge (now the default)", "split": "held out", "n": 164, "accepted": 7,
             "examples": ["shopping cart → garden cart (×2)", "croquet ball → beach ball"], "source": "§4z"}],
        "threshold_tradeoff": [
            {"threshold": 0.072, "dev_right": 60, "dev_absents": 3, "note": "the gate without the judge"},
            {"threshold": 0.0876, "dev_right": 58, "dev_absents": 1, "note": "≈ 1 % false accepts"},
            {"threshold": 0.0479, "dev_right": 62, "dev_absents": 6, "note": "≈ 5 %"},
            {"threshold": 0.2471, "dev_right": 36, "dev_absents": 0, "note": "0 %, above 'umbrella'"}],
    },
    "studies": [
        {"date": "2026-12-09", "idea": "Choose better views for the goal check", "result": "best rule 61 vs 60 right goals, lower AUROC: better views lift absents as much as right goals",
         "adopted": False, "source": "SEMANTICS.md §22"},
        {"date": "2026-12-10", "idea": "Broader contrast vocabulary (ImageNet-1k) and other acceptance rules", "result": "no gain on dev", "adopted": False, "source": "§23"},
        {"date": "2026-12-11", "idea": "H1: accepted absents are look-alikes missing from the vocabulary", "result": "refuted: they are OWLv2 confusions; even an oracle scene inventory gains 1 right goal",
         "adopted": False, "source": "§25"},
        {"date": "2026-12-11", "idea": "H2: per-word OWLv2 prior (some words score high everywhere)", "result": "real, but calibrating for it lifts right goals equally", "adopted": False, "source": "§26"},
        {"date": "2026-12-11", "idea": "H3: wrong goals come from choosing the wrong instance", "result": "holds for 1 of 3 wrong goals; re-rank weight β = 0.5 stays", "adopted": False, "source": "§27"},
        {"date": "2026-12-11", "idea": "SigLIP as a third scorer on the goal crops", "result": "no help at ≈ 2 % false accepts; a SigLIP veto reaches 0 dev absents at 56/67 right", "adopted": False, "source": "§28"},
        {"date": "2026-12-11", "idea": "Floor lamp: pool crop-scale groups / prompt ensembling", "result": "57 and 47 vs 60 right goals: a CLIP recognition miss for these words", "adopted": False, "source": "§29"},
        {"date": "2026-12-11", "idea": "OWLv2 boxes that enclose a candidate's fragment (drone gate)", "result": "dev 62 vs 60 right, but held-out pool3 42 vs 42 right and 5 vs 4 absents: not confirmed",
         "adopted": False, "source": "§30–§31"},
        {"date": "2026-12-11", "idea": "Is the 3D lift losing thin objects?", "result": "no: where the 2D teacher sees a thin object the lift keeps it; misses come from crop-scale choice, the teacher and OWLv2 fragments",
         "adopted": False, "source": "§32"},
        {"date": "2026-12-24", "idea": "Let the detector propose goals from its boxes in every photo", "result": "56 vs 60 right goals at ≤ 2 % false accepts, 3 wrong vs 1", "adopted": False, "source": "§37"},
        {"date": "2026-12-24", "idea": "Compress the CLIP features (PCA)", "result": "even 256 of 512 dimensions change the chosen goal on 20 of 206 phrases", "adopted": False, "source": "§37"},
        {"date": "2026-12-24", "idea": "A bigger detector (OWLv2-large) in the goal check", "result": "59 vs 60 right goals on dev; stricter, not better: the same confusions stay", "adopted": False, "source": "§37"},
        {"date": "2026-12-24", "idea": "Faster search: convert once, score the fixed negatives once per scene", "result": "2.8 → 0.46 s on backroom, the same answer on 501 of 501 phrases", "adopted": True, "source": "§37"},
        {"date": "2026-12-24", "idea": "Keep the lift's sums on the GPU when they fit", "result": "1,064 → 383 s on backroom, the same features up to rounding", "adopted": True, "source": "§37"},
        {"date": "2026-12-24", "idea": "Phrases longer than about 11 words", "result": "they crashed the detector check; now cut to its limit", "adopted": True, "source": "§37"},
        {"date": "2026-12-24", "idea": "A small vision-language model as yes/no judge (Qwen3-VL-2B)", "result": "held-out pool4: 72 vs 69 right goals, 9 vs 19 false ones, p = 0.0005", "adopted": True, "source": "§38–§39"}],
    "studies_note": "tuned or diagnosed on dev only; the judge is the only change to the answers, and it was decided by a held-out test",
}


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
        **HELDOUT,
    }
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "charts.json").write_text(json.dumps(out, indent=1) + "\n")
    print("charts.json:", {k: (len(v) if isinstance(v, list) else "obj") for k, v in out.items()})


if __name__ == "__main__":
    main()
