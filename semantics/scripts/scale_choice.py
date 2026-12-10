"""Floor lamp (11 Dec 2026): is the per-query crop-scale choice a cause of misses?

The default query (per-query-scale CLIP pyramid) keeps only the crop-scale group whose relevancy peak (mean of the top
100) is highest. For "floor lamp" (flightroom) that is the coarsest group, where a light stand by the netting outscores
the lamp; in the finest group the lamp is near the top of the scene but that group's peak (0.467) is under the 0.50 floor.

  dump:   for every query of the given sets and every scale group g, run the query on that group's relevancy alone at
          each floor, score every candidate with OWLv2 (score, contrast) and the box hit rule.   CPU, ~20-30 min.
  replay: rules for choosing the goal across groups, accept with peak_g x OWLv2 x sigmoid(contrast), threshold re-fitted
          at <= 2 % of the dev absents (folded + absent2); pool2 (seen) reported apart.
            default    group with the highest peak, floor 0.50, re-rank within it (= the shipped query)
            pool@f     candidates of all groups at floor f, re-rank across them with (score / top of own group) ** 0.5
                       x OWLv2, accept with the chosen candidate's group peak   <- the rule fixed before any result
            bestacc@f  per group the default choice; keep the group with the highest accept score
            group g    one group only (0 = finest crops)

  python scripts/scale_choice.py dump --sets folded absent2 pool2 --out scale_dump.json
  python scripts/scale_choice.py replay scale_dump.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROJECT = Path.home() / "Radiance/figs"
FLOORS = (0.50, 0.45)
BETA = 0.5


def dump(sets, out, scenes=("backroom", "flightroom", "mid_gate")):
    from dataclasses import replace
    from radiance_semantics.annotations import instance_boxes, instances, load, path_for
    from radiance_semantics.evaluate import load_scene, parse_variant, score_instances, select_queries
    from radiance_semantics.paths import find_scene_run
    from radiance_semantics.query import Settings, TextEncoder, relevancy, run_query
    from radiance_semantics.store import read_table
    from radiance_semantics.verify import QueryVerifier
    qv = QueryVerifier()
    rows = []
    for scene in scenes:
        run = find_scene_run(PROJECT, scene)
        data = load(path_for(run))
        backend, over, suffix = parse_variant("L-C")
        table = read_table(run.backend_dir(backend, suffix))
        sc = load_scene(run.scene_dir)
        enc = TextEncoder()
        ver = qv.verifier(run.scene_dir)
        base = replace(Settings(), verify=False, **over)
        cs = table.clip_scales
        for set_name in sets:
            for q in select_queries(data["queries"], set_name):
                E = enc.encode([q["text"]] + list(base.negatives))
                q_emb = qv.text.encode([q["text"]])[0]
                groups = []
                for g in range(cs.shape[1]):
                    rel = relevancy(cs[:, g, :], table.weight, E[0], E[1:])
                    per_floor = {}
                    for f in FLOORS:
                        res = run_query(table, sc, q["text"], enc, replace(base, threshold=f), rel=rel)
                        cands = []
                        for c in res["candidates"]:
                            v = ver.score(c, q_emb)
                            cc = dict(score=c["score"], n=c["n"], centroid=c["centroid"], owl=v["score"],
                                      contrast=v.get("contrast"))
                            if not q.get("negative"):
                                one = dict(res, candidates=[dict(c, rank=1)])
                                s1 = score_instances(one, instances(q), instance_boxes(q))
                                cc.update(hit_box=bool(s1["hit_box"]), error_box=s1["error_box"])
                            cands.append(cc)
                        per_floor[f"{f:.2f}"] = dict(peak=res["peak"], tau=res["tau"], cands=cands)
                    groups.append(per_floor)
                rows.append(dict(scene=scene, set=set_name, text=q["text"], negative=bool(q.get("negative")),
                                 split=q.get("split"), kind=q.get("kind"), groups=groups))
                print(scene, set_name, q["text"], [len(gr["0.50"]["cands"]) for gr in groups], flush=True)
    Path(out).write_text(json.dumps(rows, default=float))
    print("wrote", out, len(rows))


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def acc_of(peak, c):
    return peak * (c["owl"] or 0.0) * float(sig(c["contrast"] or 0.0))


def pick_in(gr):
    """Default choice inside one group/floor: (score / top) ** beta x OWLv2. Returns (cand, accept) or None."""
    C = gr["cands"]
    if not C:
        return None
    s0 = max(C[0]["score"], 1e-12)
    c = C[int(np.argmax([(x["score"] / s0) ** BETA * (x["owl"] or 0.0) for x in C]))]
    return c, acc_of(gr["peak"], c)


def rule(r, name):
    G = r["groups"]
    if name == "default":
        g = int(np.argmax([gr["0.50"]["peak"] for gr in G]))
        return pick_in(G[g]["0.50"])
    if name.startswith("group"):
        return pick_in(G[int(name[5:])]["0.50"])
    kind, f = name.split("@")
    if kind == "pool":
        best = None
        for gr in G:
            C = gr[f]["cands"]
            if not C:
                continue
            s0 = max(C[0]["score"], 1e-12)
            for c in C:
                v = (c["score"] / s0) ** BETA * (c["owl"] or 0.0)
                if best is None or v > best[0]:
                    best = (v, c, acc_of(gr[f]["peak"], c))
        return None if best is None else best[1:]
    if kind == "bestacc":
        picks = [p for p in (pick_in(gr[f]) for gr in G) if p]
        return max(picks, key=lambda p: p[1]) if picks else None
    raise ValueError(name)


def table(rows, names, n_neg, fa=0.02, label=""):
    pres = [r for r in rows if not r["negative"]]
    print(f"\n{label}: {len(pres)} present, {n_neg} absent")
    for name in names:
        acc, kind = [], []
        for r in rows:
            p = rule(r, name)
            if p is None:
                acc.append(-1.0); kind.append("absent" if r["negative"] else "none"); continue
            c, a = p
            acc.append(a)
            kind.append("absent" if r["negative"] else ("right" if c["hit_box"] else "wrong"))
        acc, kind = np.array(acc), np.array(kind)
        neg = np.sort(acc[kind == "absent"])[::-1]
        neg = np.concatenate([neg, -np.ones(max(0, n_neg - len(neg)))])
        t = neg[int(np.floor(fa * n_neg))] + 1e-6
        pos, wr = acc[kind == "right"], acc[kind == "wrong"]
        y = np.r_[np.ones(len(pres)), np.zeros(n_neg)]
        sc = np.r_[np.where(kind[[not r["negative"] for r in rows]] == "right", acc[[not r["negative"] for r in rows]], -1), neg]
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y, sc)
        print(f"  {name:11s} right goals {len(pos):2d}/{len(pres)} | fit t={t:.4f}: right {int((pos >= t).sum()):2d}, wrong "
              f"{int((wr >= t).sum())}, absents {int((neg >= t).sum())} | at 0.072: right {int((pos >= 0.072).sum()):2d}, wrong "
              f"{int((wr >= 0.072).sum())}, absents {int((neg >= 0.072).sum())} | AUROC {auc:.3f}")


def replay(path):
    rows = json.loads(Path(path).read_text())
    dev = [r for r in rows if r["set"] in ("folded", "absent2")]
    names = ["default", "group0", "group1", "group2", "pool@0.50", "pool@0.45", "bestacc@0.50", "bestacc@0.45"]
    n_neg = sum(r["negative"] for r in dev)
    table(dev, names, n_neg, label="dev (folded + absent2)")
    p2 = [r for r in rows if r["set"] == "pool2"]
    if p2:
        table(p2, names, sum(r["negative"] for r in p2), label="pool2 (seen; report apart)")
    # per-query changes against the default on dev present queries
    print("\nchanges vs default (dev present), pool@0.50:")
    for r in dev:
        if r["negative"]:
            continue
        a, b = rule(r, "default"), rule(r, "pool@0.50")
        ha = a is not None and a[0]["hit_box"]
        hb = b is not None and b[0]["hit_box"]
        if ha != hb:
            print(f"  {r['scene']:10s} {r['text']:26s} default {'hit' if ha else 'miss'} ({a[1] if a else None and 0}) -> "
                  f"{'hit' if hb else 'miss'} ({round(b[1], 4) if b else None})")
    print("\nabsents accepted at 0.072, pool@0.50 vs default:")
    for r in dev:
        if not r["negative"]:
            continue
        a, b = rule(r, "default"), rule(r, "pool@0.50")
        if (a and a[1] >= 0.072) or (b and b[1] >= 0.072):
            print(f"  {r['scene']:10s} {r['text']:20s} default {round(a[1], 4) if a else None}  pool {round(b[1], 4) if b else None}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--sets", nargs="+", default=["folded", "absent2", "pool2"])
    d.add_argument("--out", required=True)
    r = sub.add_parser("replay")
    r.add_argument("path")
    a = ap.parse_args(argv)
    if a.cmd == "dump":
        dump(a.sets, a.out)
    else:
        replay(a.path)


if __name__ == "__main__":
    main()
