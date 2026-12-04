#!/usr/bin/env python3
"""Add the OWLv2 vocabulary contrast to stored owl_eval.py records (CPU, no relevancy recomputed).

For every record's top-k candidates (centroid + box are stored), re-score with OwlVerifier(vocab=...) and store
"contrast" next to "owl". Then recalibrate.py can use it (--contrast).

  CUDA_VISIBLE_DEVICES= python scripts/owl_contrast.py owl_devtest.json --vocab vocab_coco80.npz --out owl_devtest_c.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.paths import find_scene_run  # noqa: E402
from radiance_semantics.verify import OwlVerifier  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--syn-cos", type=float, default=0.8)
    ap.add_argument("--project-root", default=str(Path.home() / "Radiance/figs"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = json.loads(Path(a.input).read_text())
    vers = {}
    for key, recs in d["records"].items():
        for r in recs:
            if r["scene"] not in vers:
                run = find_scene_run(Path(a.project_root), r["scene"])
                vers[r["scene"]] = OwlVerifier(run.scene_dir, vocab=a.vocab, syn_cos=a.syn_cos)
            v = vers[r["scene"]]
            sc = [v.score(c, r["text"]) for c in r["cands"]]
            r["owl"] = [s["score"] for s in sc]
            r["contrast"] = [s.get("contrast") for s in sc]
        print(key, "done", flush=True)
    d["contrast"] = {"vocab": a.vocab, "syn_cos": a.syn_cos}
    Path(a.out).write_text(json.dumps(d) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
