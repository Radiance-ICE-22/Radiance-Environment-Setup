"""VLM judge, part 3 (any env; 24 Dec 2026): the rule fixed in docs/SEMANTIC_ARCHITECTURE_REVIEW.md.
  python scripts/vlm_eval.py DEV_DIR [--pools POOL_DIR] [--list]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(d):
    man = json.loads((Path(d) / "scores.json").read_text())
    for m in man:
        for k in ("box", "plain"):
            v = sorted((x["p_" + k] for x in m["views"]), reverse=True)[:2]
            m[k] = float(np.mean(v)) if v else 0.0
        m["kind"] = "absent" if m["negative"] else ("right" if m["hit_box"] else "wrong")
    return man


def none(f):
    return lambda m: f(m) if m["accept_score"] is not None else -1.0


RULES = {"default goal check": none(lambda m: m["accept_score"]),
         "PRIMARY accept x VLM (box)": none(lambda m: m["accept_score"] * m["box"]),
         "VLM alone (box)": none(lambda m: m["box"]), "peak x VLM (box)": none(lambda m: m["peak"] * m["box"]),
         "accept x VLM (plain)": none(lambda m: m["accept_score"] * m["plain"]),
         "VLM alone (plain)": none(lambda m: m["plain"]), "peak x VLM (plain)": none(lambda m: m["peak"] * m["plain"])}


def counts(man, f, t):
    return " · ".join(str(sum(m["kind"] == k and f(m) >= t for m in man)) for k in ("right", "wrong", "absent"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dev")
    ap.add_argument("--pools")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    dev = load(a.dev)
    pools = load(a.pools) if a.pools else None
    print({k: sum(m["kind"] == k for m in dev) for k in ("right", "wrong", "absent")}, "right · wrong · absents")
    for name, f in RULES.items():
        neg = np.sort([f(m) for m in dev if m["negative"]])[::-1]
        pos = np.array([f(m) for m in dev if m["kind"] == "right"])
        auc = np.mean((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None]))
        line = f"{name:28s} AUROC {auc:.4f}"
        for fa in (0, 0.01, 0.02, 0.05):
            t = max(np.nextafter(neg[int(fa * len(neg))], 9), 0.0)          # just above the first absent to reject
            line += f" | {fa:.0%}: {counts(dev, f, t)}"
            if fa == 0.02:
                line += f" (t {t:.4g})"
                t2 = t
        if name.startswith("default"):
            line += f" | at 0.072: {counts(dev, f, 0.072)}"
            t2 = 0.072
        print(line)
        if pools:
            print(" " * 28, f"pools at t {t2:.4g}: all {counts(pools, f, t2)}", "|", ", ".join(
                f"{s} {counts([m for m in pools if m['set'] == s], f, t2)}" for s in ("pool2", "pool3")))
    if a.list:
        for m in sorted(dev, key=lambda m: (m["kind"], -(m["accept_score"] or 0))):
            if m["views"] and ((m["kind"] == "right" and (m["accept_score"] < 0.072 or m["box"] < 0.5)) or m["kind"] != "right"):
                print(f"{m['kind']:6s} {m['scene']:10s} {m['text']:28s} accept {m['accept_score']:.4f} box {m['box']:.3f} plain {m['plain']:.3f}")


if __name__ == "__main__":
    main()
