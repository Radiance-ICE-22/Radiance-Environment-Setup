#!/usr/bin/env python3
"""Canonical-negative sweep on the DEV queries only (CPU): does adding scene-structure phrases ("ceiling", "wall",
"floor", …) to LERF's canonical negatives stop region features from firing on bare surfaces, and at what cost in hits?

Dev = the old Phase 5 sets (seen many times, now dev; HANDOVER §3) + the enlarged pool's dev split. Test queries are
never loaded. Every other query setting stays at its default (floor 0.55).

  CUDA_VISIBLE_DEVICES= python scripts/neg_sweep.py --out /tmp/neg_sweep.json
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import radiance_semantics.query as Q  # noqa: E402
from radiance_semantics.annotations import load, path_for  # noqa: E402
from radiance_semantics.evaluate import accept_curve, aggregate, evaluate, load_scene  # noqa: E402
from radiance_semantics.paths import find_scene_run  # noqa: E402
from radiance_semantics.store import read_table  # noqa: E402

LERF = ["object", "things", "stuff", "texture"]
NEGSETS = {
    "lerf": LERF,
    "struct": LERF + ["ceiling", "wall", "floor"],
    "struct+": LERF + ["ceiling", "wall", "floor", "ceiling light", "window"],
}
TABLES = {"pyramid": "lift", "langsplat": "lift_ls", "occam": "lift_occamfull"}


def split_queries(run, split="dev"):
    """dev = the old Phase 5 sets (subset "old") + the pool's dev split; test = the pool's test split only;
    devtest = both (5 Dec 2026: the 1 Dec test split, run once, was folded into dev for recalibration; Suhan)."""
    qs = load(path_for(run))["queries"]
    keep = []
    for q in qs:
        if not (q.get("negative") or q.get("position") is not None):
            continue
        if q.get("set") == "phase5" and split in ("dev", "devtest"):
            keep.append(dict(q, split="dev", subset="old"))
        elif q.get("set") == "pool" and (q.get("split") == split or split == "devtest"):
            keep.append(dict(q, subset="pool" if q.get("split") == "dev" else "pool_test"))
    return keep


def dev_queries(run):
    return split_queries(run, "dev")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", default=str(Path.home() / "Radiance/figs"))
    ap.add_argument("--scenes", nargs="+", default=["backroom", "flightroom", "mid_gate"])
    ap.add_argument("--tables", nargs="+", default=list(TABLES))
    ap.add_argument("--negsets", nargs="+", default=list(NEGSETS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = {"negsets": {k: NEGSETS[k] for k in a.negsets}, "records": {}}
    for scene in a.scenes:
        run = find_scene_run(Path(a.project_root), scene)
        qs = dev_queries(run)
        sc = load_scene(run.scene_dir)
        for tname in a.tables:
            tdir = run.semantics_dir / run.run / TABLES[tname]
            if not (tdir / "index.json").exists():
                print(f"{scene} {tname}: no table — skipped", flush=True)
                continue
            t = read_table(tdir)
            enc = Q.TextEncoder.for_table(t)
            for ns in a.negsets:
                t0 = time.time()
                recs = evaluate(t, sc, qs, enc, replace(Q.Settings(), negatives=list(NEGSETS[ns])), log=lambda _: None)
                for r, q in zip(recs, qs):
                    r["subset"], r["scene"] = q["subset"], scene
                out["records"].setdefault(f"{tname}|{ns}", []).extend(recs)
                m = aggregate(recs)
                print(f"{scene:<10} {tname:<9} {ns:<8} hits {m['hits']}/{m['n_pos']}  absent firing "
                      f"{sum(r['n_candidates'] > 0 for r in recs if r['negative'])}/{m['n_neg']}  ({time.time() - t0:.0f} s)",
                      flush=True)
                Path(a.out).write_text(json.dumps(out) + "\n")
    print("\nPOOLED (all dev queries, all scenes)")
    print(f"{'table|negatives':<20} {'subset':<6} {'pos':>4} {'abs':>4} {'hits':>5} {'fire':>5} {'@0abs':>6} {'hitAUC':>7}   (old rule)")
    summary = {}
    for key, recs in out["records"].items():
        for subset in ("all", "old", "pool"):
            rs = recs if subset == "all" else [r for r in recs if r["subset"] == subset]
            pts, s = accept_curve(rs)
            ptb, sb = accept_curve(rs, hit_key="hit_box")
            summary[f"{key}|{subset}"] = {"hits": pts[-1]["hits"], "fire": pts[-1]["fire"], **s,
                                          "hits_box": ptb[-1]["hits"], "hits_at_0_absent_box": sb.get("hits_at_0_absent"),
                                          "hit_auc_box": sb.get("hit_auc")}
            print(f"{key:<20} {subset:<6} {s['n_pos']:>4} {s['n_neg']:>4} {pts[-1]['hits']:>5} {pts[-1]['fire']:>5} "
                  f"{s.get('hits_at_0_absent', ''):>6} {str(s.get('hit_auc', '')):>7}   box rule: hits {ptb[-1]['hits']}, "
                  f"@0abs {sb.get('hits_at_0_absent')}, hitAUC {sb.get('hit_auc')}")
    out["summary"] = summary
    Path(a.out).write_text(json.dumps(out) + "\n")
    print("ALL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
