#!/usr/bin/env python3
"""OWLv2 verifier on the DEV queries (CPU; kitchen env). Test queries are never loaded.

Dev = old Phase 5 sets + the pool's dev split, over backroom / flightroom / mid_gate. For every query, method table and
relevancy floor, the top-k candidates of query.run_query (structure negatives, HANDOVER §10 / SEMANTIC_EXPERIMENTS §4d)
are scored by radiance_semantics.verify.OwlVerifier, and three strategies are compared:
  A  relevancy top-1, accepted by peak relevancy            (today)
  B  relevancy top-1, accepted by its OWLv2 score
  C  top-k re-ranked by OWLv2 score, accepted by that score
Each is reported under the old hit rule and the box rule: hits with every candidate accepted, absent firing, hits at
0 absent firing, hit_auc (evaluate.accept_curve).

  CUDA_VISIBLE_DEVICES= python scripts/owl_eval.py --out owl_eval.json
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import radiance_semantics.query as Q  # noqa: E402
from neg_sweep import NEGSETS, TABLES, split_queries  # noqa: E402
from radiance_semantics.annotations import instance_boxes, instances  # noqa: E402
from radiance_semantics.evaluate import accept_curve, load_scene, score_instances  # noqa: E402
from radiance_semantics.paths import find_scene_run  # noqa: E402
from radiance_semantics.store import read_table  # noqa: E402
from radiance_semantics.verify import OwlVerifier  # noqa: E402


def summarise(recs, score, hit_key):
    pts, s = accept_curve(recs, score, hit_key)
    return {"hits": pts[-1]["hits"], "fire": pts[-1]["fire"], "n_pos": s["n_pos"], "n_neg": s["n_neg"],
            "hits_at_0_absent": s.get("hits_at_0_absent"), "hit_auc": s.get("hit_auc")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", default=str(Path.home() / "Radiance/figs"))
    ap.add_argument("--scenes", nargs="+", default=["backroom", "flightroom", "mid_gate"])
    ap.add_argument("--tables", nargs="+", default=list(TABLES))
    ap.add_argument("--negset", default="struct+")
    ap.add_argument("--floors", nargs="+", type=float, default=[0.55, 0.50])
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--fuse", choices=["mean", "max"], default="mean", help="how fused tables (a+b) combine relevancy")
    ap.add_argument("--split", choices=["dev", "test", "devtest"], default="dev",
                    help="dev (default) or test: the pool's test split, to be run ONCE with the frozen config")
    ap.add_argument("--config", help="frozen config JSON: report its operating thresholds (operating_threshold)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = {"negatives": NEGSETS[a.negset], "topk": a.topk, "split": a.split, "rows": {}, "records": {}}
    cfg = json.loads(Path(a.config).read_text()) if a.config else None
    for scene in a.scenes:
        run = find_scene_run(Path(a.project_root), scene)
        qs = split_queries(run, a.split)
        sc = load_scene(run.scene_dir)
        ver = OwlVerifier(run.scene_dir)
        loaded = {}
        for tname in a.tables:
            parts = tname.split("+")                    # "pyramid+langsplat" = per-row mean of the two relevancies
            if not all((run.semantics_dir / run.run / TABLES[p] / "index.json").exists() for p in parts):
                continue
            for p in parts:
                if p not in loaded:
                    tp = read_table(run.semantics_dir / run.run / TABLES[p])
                    loaded[p] = (tp, Q.TextEncoder.for_table(tp))
            t, enc = loaded[parts[0]]
            for floor in a.floors:
                s = replace(Q.Settings(), negatives=list(NEGSETS[a.negset]), threshold=floor, top=a.topk)
                t0 = time.time()
                for q in qs:
                    rel = None
                    if len(parts) > 1:
                        rel, _ = Q.fused_relevancy([loaded[p][0] for p in parts], q["text"],
                                                   [loaded[p][1] for p in parts], s, mode=a.fuse)
                    res = Q.run_query(t, sc, q["text"], enc, s, rel=rel)
                    cands = res["candidates"][:a.topk]
                    owl = [ver.score(c, q["text"]) for c in cands]
                    rec = {"scene": scene, "text": q["text"], "subset": q["subset"], "negative": bool(q.get("negative")),
                           "n_candidates": len(cands), "peak": res["peak"],
                           "owl": [o["score"] for o in owl], "owl_views": [len(o["views"]) for o in owl],
                           "cands": [{k: c[k] for k in ("centroid", "box", "score", "n")} for c in cands]}
                    rec["owl_top"] = rec["owl"][0] if cands else None
                    best = max(range(len(cands)), key=lambda i: owl[i]["score"]) if cands else None
                    rec["owl_best"] = rec["owl"][best] if cands else None
                    rec["best_rank"] = best + 1 if cands else None
                    if not rec["negative"]:
                        ins, bx = instances(q), instance_boxes(q)
                        base = score_instances(res, ins, bx)
                        rr = {"candidates": ([cands[best]] + [c for i, c in enumerate(cands) if i != best]) if cands else []}
                        rer = score_instances(rr, ins, bx)
                        per = [score_instances({"candidates": [c]}, ins, bx) for c in cands]
                        rec["cand_hit"] = [p["hit"] for p in per]
                        rec["cand_hitbox"] = [p["hit_box"] for p in per]
                        rec.update(hit_A=base["hit"], hitbox_A=base["hit_box"], hit_C=rer["hit"], hitbox_C=rer["hit_box"],
                                   err_A=base["error"], err_C=rer["error"])
                    out["records"].setdefault(f"{tname}|{floor}", []).append(rec)
                print(f"{scene:<10} {tname:<9} floor {floor}: {len(qs)} queries ({time.time() - t0:.0f} s)", flush=True)
                Path(a.out).write_text(json.dumps(out) + "\n")
    print(f"\nPOOLED {a.split.upper()} (all scenes) — hits (all accepted) · absent firing · hits at 0 absent firing · hit_auc")
    for key, recs in out["records"].items():
        for strat, hk, score in (("A", "A", "peak"), ("B", "A", "owl_top"), ("C", "C", "owl_best")):
            R = [dict(r, hit=r.get(f"hit_{hk}"), hit_box=r.get(f"hitbox_{hk}")) for r in recs]
            o, b = summarise(R, score, "hit"), summarise(R, score, "hit_box")
            out["rows"][f"{key}|{strat}"] = {"old": o, "box": b}
            print(f"  {key:<16} {strat}  old: {o['hits']:>2}/{o['n_pos']} · {o['fire']}/{o['n_neg']} · @0abs {o['hits_at_0_absent']:>2} · "
                  f"{o['hit_auc']}    box: {b['hits']:>2} · @0abs {b['hits_at_0_absent']:>2} · {b['hit_auc']}")
    if cfg:
        print("\nFROZEN OPERATING POINTS — acceptance score peak x OWLv2 >= threshold (from dev)")
        for key, recs in out["records"].items():
            tname, floor = key.split("|")
            thr = cfg["operating_threshold"].get(tname)
            if thr is None or float(floor) != cfg["query"]["floor"]:
                continue
            sc = lambda r: r["peak"] * r["owl_top"] if r["n_candidates"] else -1      # noqa: E731
            pos = [r for r in recs if not r["negative"]]
            neg = [r for r in recs if r["negative"]]
            row = {"threshold": thr, "n_pos": len(pos), "n_neg": len(neg),
                   "fire": sum(sc(r) >= thr for r in neg)}
            for rule, hk in (("box", "hitbox_A"), ("old", "hit_A")):
                row[f"hits_{rule}"] = sum(bool(r.get(hk)) and sc(r) >= thr for r in pos)
                row[f"wrong_{rule}"] = sum((not r.get(hk)) and r["n_candidates"] > 0 and sc(r) >= thr for r in pos)
            out["rows"][f"{key}|frozen"] = row
            print(f"  {tname:<9} t={thr}: box hits {row['hits_box']}/{row['n_pos']}, wrong goals {row['wrong_box']}, "
                  f"absent firing {row['fire']}/{row['n_neg']}   (old rule: hits {row['hits_old']}, wrong {row['wrong_old']})")
    Path(a.out).write_text(json.dumps(out) + "\n")
    print("ALL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
