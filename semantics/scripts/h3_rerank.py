"""H3 (11 Dec 2026): wrong goals are a candidate-choice problem — the right instance is among the top 5, and the OWLv2
re-rank (or the relevancy order) picks a look-alike.

  dump:   run the default query + goal check on every query of the given sets and keep all candidates (relevancy score,
          OWLv2 score, contrast, box-rule hit of that candidate alone).   CPU, ~5 min for folded + absent2.
  replay: re-choose the goal with  argmax (score / top score) ** beta x OWLv2  for a grid of beta (0.5 = default;
          "rel" = relevancy order only, no re-rank), accept with peak x OWLv2 x sigmoid(contrast), re-fit the threshold at
          <= 2 % of the dev absents, and list every wrong goal with where the right instance was.

  python scripts/h3_rerank.py dump --sets folded absent2 --out h3_dev.json
  python scripts/h3_rerank.py replay h3_dev.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROJECT = Path.home() / "Radiance/figs"


def dump(sets, out, scenes=("backroom", "flightroom", "mid_gate")):
    from dataclasses import replace
    from radiance_semantics.annotations import instance_boxes, instances, load, path_for
    from radiance_semantics.evaluate import load_scene, parse_variant, score_instances, select_queries
    from radiance_semantics.paths import find_scene_run
    from radiance_semantics.query import Settings, TextEncoder, run_query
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
        s = replace(Settings(), verify=True, **over)
        for set_name in sets:
            for q in select_queries(data["queries"], set_name):
                res = run_query(table, sc, q["text"], enc, s)
                res = qv.apply(res, run.scene_dir, q["text"], s)
                cands = sorted(res["candidates"], key=lambda c: c.get("relevancy_rank", c["rank"]))
                out_c = []
                for c in cands:
                    cc = {k: c.get(k) for k in ("score", "owl", "contrast", "relevancy_rank", "centroid", "n")}
                    if not q.get("negative"):
                        one = dict(res, candidates=[dict(c, rank=1)])
                        sc1 = score_instances(one, instances(q), instance_boxes(q))
                        cc.update(hit_box=bool(sc1["hit_box"]), error_box=sc1["error_box"])
                    out_c.append(cc)
                rows.append(dict(scene=scene, set=set_name, text=q["text"], negative=bool(q.get("negative")),
                                 peak=res["peak"], accept_score=(res.get("verify") or {}).get("accept_score"),
                                 cands=out_c))
                print(scene, set_name, q["text"], len(out_c), flush=True)
    Path(out).write_text(json.dumps(rows, default=float))
    print("wrote", out, len(rows))


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def choose(r, beta):
    C = r["cands"]
    if not C:
        return None
    if beta == "rel":
        return 0
    s0 = max(C[0]["score"], 1e-12)
    return int(np.argmax([(c["score"] / s0) ** beta * (c["owl"] or 0.0) for c in C]))


def replay(path, n_neg=None, fa=0.02):
    rows = json.loads(Path(path).read_text())
    dev = [r for r in rows if r["set"] in ("folded", "absent2")]
    n_neg = n_neg or sum(r["negative"] for r in dev)
    print(f"{len(dev)} dev queries ({sum(not r['negative'] for r in dev)} present, {n_neg} absent)")
    pres = [r for r in dev if not r["negative"]]
    in5 = [r for r in pres if any(c.get("hit_box") for c in r["cands"])]
    print(f"present queries with the right instance anywhere in the top 5: {len(in5)}/{len(pres)}")
    for beta in ("rel", 0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        acc, kind, wrongs = [], [], []
        for r in dev:
            j = choose(r, beta)
            if j is None:
                acc.append(-1.0); kind.append("absent" if r["negative"] else "none"); continue
            c = r["cands"][j]
            a = r["peak"] * (c["owl"] or 0) * float(sig(c["contrast"] or 0.0))
            acc.append(a)
            if r["negative"]:
                kind.append("absent")
            else:
                kind.append("right" if c["hit_box"] else "wrong")
                if not c["hit_box"]:
                    k = next((i for i, cc in enumerate(r["cands"]) if cc.get("hit_box")), None)
                    wrongs.append((r["scene"], r["text"], round(a, 4), j + 1, None if k is None else k + 1,
                                   None if k is None else (round(r["cands"][k]["owl"], 3), round(r["cands"][k]["score"] / r["cands"][0]["score"], 2)),
                                   round(c["owl"], 3), round(c["score"] / r["cands"][0]["score"], 2)))
        acc = np.array(acc)
        neg = np.sort(acc[[k == "absent" for k in kind]])[::-1]
        neg = np.concatenate([neg, -np.ones(max(0, n_neg - len(neg)))])
        t = neg[int(np.floor(fa * n_neg))] + 1e-6
        pos = acc[[k == "right" for k in kind]]
        wr = acc[[k == "wrong" for k in kind]]
        allpos = acc[[k in ("right", "wrong", "none") for k in kind]]
        print(f"beta={beta!s:4s} right goals {len(pos)}/{len(pres)}  at t={t:.4f} (<= {fa:.0%} absents): accepted right "
              f"{int((pos >= t).sum())}, wrong {int((wr >= t).sum())}, absents {int((neg >= t).sum())}  | at 0.072: right "
              f"{int((pos >= 0.072).sum())}, wrong {int((wr >= 0.072).sum())}, absents {int((neg >= 0.072).sum())}")
        if beta in ("rel", 0.5):
            for w in wrongs:
                print(f"      wrong: {w[0]:10s} {w[1]:22s} acc {w[2]:.4f} chose #{w[3]} (owl {w[6]}, rel {w[7]}); right instance "
                      + (f"#{w[4]} (owl {w[5][0]}, rel {w[5][1]})" if w[4] else "not in the top 5"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--sets", nargs="+", default=["folded", "absent2"])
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
