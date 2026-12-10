"""H1 (11 Dec 2026): absent false accepts are look-alikes whose real name is missing from the contrast vocabulary.

Input: margin_diag.py output over the dev sets (folded + absent2). The scene "inventory" is the names of the annotated
dev objects (phase5 + pool, present); two names are one object if their annotated positions are within 0.5 m.

  1. The test: on each candidate's goal-check boxes (best box per view by the query, best two views), compare the
     query's OWLv2 logit with the logit of the names of the annotated object nearest the candidate (within 0.75 m).
     H1 predicts: on absents the nearest object's own name wins; on right goals it doesn't (it *is* the query object).
  2. M1 (an upper bound: the inventory comes from annotations): contrast against the inventory, two exclusion rules:
       text — drop inventory names whose OWLv2 text embedding is within syn_cos of the query (deployable form);
       object — drop the names of the query's own annotated object (oracle).
     Scored as peak x OWLv2 x sigmoid(contrast) with contrast = COCO-80 contrast (current), inventory contrast, or the
     smaller of the two. Threshold re-fitted to let at most 2 % of dev absents through.

  python scripts/h1_lookalike.py margin_diag2.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.verify import VOCAB_FILE, OwlTextEncoder  # noqa: E402
from margin_sim import load, sig  # noqa: E402

WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"
SAME_OBJ = 0.5
NEAR = 0.75


def positions(q):
    ps = [q["position"]]
    for inst in q.get("instances") or []:
        p = inst.get("position") if isinstance(inst, dict) else inst
        if p is not None and len(p) == 3:
            ps.append(p)
    return np.array(ps, float)


def inventory(scene):
    Q = json.loads((WS / scene / "semantics" / "queries.json").read_text())["queries"]
    P = [q for q in Q if q.get("set") in ("phase5", "pool") and not q.get("negative") and q.get("position") is not None]
    names = [q["text"] for q in P]
    pos = [positions(q) for q in P]
    obj = list(range(len(P)))                       # union names whose positions are within SAME_OBJ
    for i in range(len(P)):
        for j in range(i):
            if min(np.linalg.norm(a - b) for a in pos[i] for b in pos[j]) < SAME_OBJ:
                oi, oj = obj[i], obj[j]
                obj = [oj if o == oi else o for o in obj]
    return names, pos, obj


def best_views(d, i, q, top=2):
    """Indices (into d arrays) of the best box per view by the query, best `top` views."""
    sel = np.flatnonzero(d["owner"] == i)
    if not len(sel):
        return []
    lq = (d["emb"][sel] @ q + d["shift"][sel]) * d["scale"][sel]
    per = []
    for k in np.unique(d["view"][sel]):
        idx = np.flatnonzero(d["view"][sel] == k)
        j = idx[np.argmax(lq[idx])]
        per.append((lq[j], sel[j]))
    per.sort(key=lambda t: -t[0])
    return [j for _, j in per[:top]]


def logits(d, J, E):
    return (d["emb"][J] @ E.T + d["shift"][J, None]) * d["scale"][J, None]


def n_absents(sets=("folded", "absent2")):
    """All dev absents, with or without a candidate (one without is never accepted)."""
    import glob
    return sum(r["negative"] for s in sets for f in glob.glob(str(WS / f"*/semantics/*/eval/{s}/L-C.json"))
               for r in json.loads(Path(f).read_text())["records"])


def fit(acc, kind, n_neg, fa=0.02):
    neg = np.sort([a for a, k in zip(acc, kind) if k == "absent"])[::-1]
    k = int(np.floor(fa * n_neg))
    t = neg[k] + 1e-6
    pos = np.array([a for a, k in zip(acc, kind) if k == "right"])
    wr = [a for a, k in zip(acc, kind) if k == "wrong"]
    return dict(t=round(float(t), 4), right=int((pos >= t).sum()), wrong=int(sum(w >= t for w in wr)),
                absents=int((neg >= t).sum()), auroc=round(float(np.mean(pos[:, None] > neg[None, :])), 4),
                right_at_072=int((pos >= 0.072).sum()), absents_at_072=int((neg >= 0.072).sum()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diag")
    ap.add_argument("--syn-cos", type=float, default=0.8)
    ap.add_argument("--show", type=float, default=0.03, help="list absents whose accept score is at least this")
    a = ap.parse_args(argv)
    d = load(a.diag)
    enc = OwlTextEncoder()
    coco = [w.strip() for w in VOCAB_FILE.read_text().splitlines() if w.strip()]
    C = enc.encode(coco)
    inv = {s: inventory(s) for s in {m["scene"] for m in d["meta"]}}
    invE = {s: enc.encode(v[0]) for s, v in inv.items()}

    rows = []
    for i, m in enumerate(d["meta"]):
        q = d["T"][m["text"]]
        qn = q / np.linalg.norm(q)
        J = best_views(d, i, q)
        names, pos, obj = inv[m["scene"]]
        E = invE[m["scene"]]
        c = np.array(m["centroid"])
        dist = np.array([np.min(np.linalg.norm(p - c, axis=1)) for p in pos])
        own = {obj[k] for k, n in enumerate(names) if n == m["text"]}       # the query's own object (present queries)
        if not J:
            rows.append(dict(m, c_coco=0.0, c_text=0.0, c_obj=0.0, near=None)); continue
        lq = logits(d, J, q[None])[:, 0]
        lc = logits(d, J, C)
        keepc = C @ qn < a.syn_cos
        c_coco = float(np.mean(lq - lc[:, keepc].max(1)))
        li = logits(d, J, E)
        keep_text = E @ qn < a.syn_cos
        keep_obj = np.array([obj[k] not in own and n != m["text"] for k, n in enumerate(names)])
        c_text = float(np.mean(lq - li[:, keep_text].max(1))) if keep_text.any() else 0.0
        c_obj = float(np.mean(lq - li[:, keep_obj].max(1))) if keep_obj.any() else 0.0
        k0 = int(np.argmin(dist))
        near = None
        if dist[k0] < NEAR:
            same = [k for k in range(len(names)) if obj[k] == obj[k0]]
            ln = li[:, same].mean(0)
            kb = int(np.argmax(ln))
            near = dict(name=names[same[kb]], dist=round(float(dist[k0]), 2),
                        margin=round(float(ln[kb] - lq.mean()), 3),     # > 0: the object's own name beats the query
                        same_as_query=bool(obj[k0] in own))
        rows.append(dict(m, c_coco=c_coco, c_text=c_text, c_obj=c_obj, near=near))

    # ---- 1. the H1 test
    print("== H1: does the nearest annotated object's own name beat the query on the candidate's boxes?")
    for kind in ("absent", "wrong", "right"):
        R = [r for r in rows if r["kind"] == kind]
        withn = [r for r in R if r["near"] and not r["near"]["same_as_query"]]
        wins = [r for r in withn if r["near"]["margin"] > 0]
        print(f"  {kind}: {len(R)} candidates, {len(withn)} sit on another annotated object, its name wins on {len(wins)}")
    print("  absents with accept score >= %.2f (sorted):" % a.show)
    for r in sorted([r for r in rows if r["kind"] == "absent" and (r["accept"] or 0) >= a.show],
                    key=lambda r: -r["accept"]):
        n = r["near"]
        print(f"    {r['text']:16s} {r['scene']:10s} acc {r['accept']:.4f}  c_coco {r['c_coco']:+.2f} "
              f"c_inv(text) {r['c_text']:+.2f}  near: " + (f"{n['name']} @{n['dist']} m, margin {n['margin']:+.2f}" if n else "none"))
    R = [r for r in rows if r["kind"] == "right"]
    beat = [r for r in R if r["c_text"] < 0]
    print(f"  right goals where another inventory name beats the query (text exclusion): {len(beat)}/{len(R)}:",
          ", ".join(f"{r['text']} ({r['c_text']:+.2f})" for r in sorted(beat, key=lambda r: r["c_text"])[:12]))

    # ---- 2. M1
    print("\n== M1: contrast against the scene inventory (threshold re-fitted at <= 2 % dev absents)")
    kind = [r["kind"] for r in rows]
    peak = np.array([r["peak"] for r in rows]); owl = np.array([r["owl"] for r in rows])
    cc = np.array([r["c_coco"] for r in rows]); ct = np.array([r["c_text"] for r in rows]); co = np.array([r["c_obj"] for r in rows])
    rec = np.array([r["accept"] if r["accept"] is not None else -1 for r in rows])
    variants = {"recorded (current)": rec, "current, replayed": peak * owl * sig(cc),
                "inventory (text)": peak * owl * sig(ct), "min(COCO, inventory text)": peak * owl * sig(np.minimum(cc, ct)),
                "inventory (object, oracle)": peak * owl * sig(co),
                "min(COCO, inventory object)": peak * owl * sig(np.minimum(cc, co))}
    nn = n_absents()
    print(f"  ({nn} dev absents, {sum(k == 'absent' for k in kind)} with a candidate; <= 2 % = {int(0.02 * nn)} accepted)")
    for n, acc in variants.items():
        print(f"  {n:30s} {fit(acc, kind, nn)}")
    out = Path(a.diag).with_suffix(".h1.json")
    out.write_text(json.dumps(rows, default=float))
    print("rows →", out)


if __name__ == "__main__":
    main()
