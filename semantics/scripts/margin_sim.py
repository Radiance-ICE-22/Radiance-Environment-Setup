"""Replay contrast vocabularies and acceptance rules over margin_diag.py output (dev only, 10 Dec 2026).

The goal check's views and boxes are as stored; per view the best box by the query's logit gives the OWLv2 score and the
contrast (query logit minus the best non-synonym vocabulary logit on that box); the candidate uses the mean of its best
two views. Reports right goals above the highest absent (= accepted with no absent, threshold re-fitted), above the
second highest, and the right-vs-absent AUROC.

  python scripts/margin_sim.py margin_diag.npz --vocab coco80=baselines/vocab_coco80.txt imagenet=vocab_imagenet1k.txt
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.verify import OwlTextEncoder  # noqa: E402

sig = lambda x: 1.0 / (1.0 + np.exp(-x))  # noqa: E731


def load(p):
    z = np.load(p, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    d["emb"] = d["emb"].astype(np.float32)
    d["T"] = dict(zip([str(t) for t in d["texts"]], d["text_emb"]))
    return d


def candidate_scores(d, V, syn_cos, top=2):
    """[(owl, contrast)] per candidate with vocabulary embeddings V (unit rows)."""
    out = []
    for i, m in enumerate(d["meta"]):
        sel = np.flatnonzero(d["owner"] == i)
        if not len(sel):
            out.append((0.0, 0.0)); continue
        q = d["T"][m["text"]]
        E, sh, sc = d["emb"][sel], d["shift"][sel], d["scale"][sel]
        lq = (E @ q + sh) * sc
        keep = V @ (q / np.linalg.norm(q)) < syn_cos
        lv = ((E @ V[keep].T) + sh[:, None]) * sc[:, None] if keep.any() else None
        per = []
        for k in np.unique(d["view"][sel]):
            idx = np.flatnonzero(d["view"][sel] == k)
            j = idx[np.argmax(lq[idx])]
            c = float(lq[j] - lv[j].max()) if lv is not None else 0.0
            per.append((float(sig(lq[j])), c))
        per.sort(key=lambda t: -t[0])
        per = per[:top]
        out.append((float(np.mean([p[0] for p in per])), float(np.mean([p[1] for p in per]))))
    return out


def metrics(d, acc):
    kind = [m["kind"] for m in d["meta"]]
    pos = np.array([a for a, k in zip(acc, kind) if k == "right"])
    neg = np.sort([a for a, k in zip(acc, kind) if k == "absent"])
    wr = [a for a, k in zip(acc, kind) if k == "wrong"]
    return dict(above_max_absent=int((pos > neg[-1]).sum()), above_2nd_absent=int((pos > neg[-2]).sum()),
                wrong_above_max_absent=int(sum(w > neg[-1] for w in wr)),
                auroc=round(float(np.mean(pos[:, None] > neg[None, :])), 4), n_pos=len(pos), n_neg=len(neg))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diag")
    ap.add_argument("--vocab", nargs="+", required=True, help="name=path.txt")
    a = ap.parse_args(argv)
    d = load(a.diag)
    enc = OwlTextEncoder()
    vocabs = {}
    for spec in a.vocab:
        n, p = spec.split("=", 1)
        words = [w.strip() for w in Path(p).read_text().splitlines() if w.strip()]
        vocabs[n] = enc.encode(words)
    if len(vocabs) > 1:
        vocabs["+".join(vocabs)] = np.concatenate(list(vocabs.values()))
    peak = np.array([m["peak"] for m in d["meta"]])
    rows = []
    for (vn, V), syn in itertools.product(vocabs.items(), [0.7, 0.8, 0.9]):
        S = candidate_scores(d, V, syn)
        owl = np.array([s[0] for s in S]); con = np.array([s[1] for s in S])
        for rn, acc in {"peak*owl*sig(c)": peak * owl * sig(con), "peak*owl*sig(2c)": peak * owl * sig(2 * con),
                        "peak*owl*sig(c/2)": peak * owl * sig(con / 2), "owl*sig(c)": owl * sig(con),
                        "peak*sig(c)": peak * sig(con)}.items():
            rows.append((f"{vn} syn<{syn} {rn}", metrics(d, acc)))
    rec = np.array([m["accept"] for m in d["meta"]])
    print(f"{'recorded accept scores':45s} {metrics(d, rec)}")
    rows.sort(key=lambda t: (-t[1]["above_max_absent"], -t[1]["auroc"]))
    for n, m in rows:
        print(f"{n:45s} {m}")


if __name__ == "__main__":
    main()
