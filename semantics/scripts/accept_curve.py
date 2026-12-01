#!/usr/bin/env python3
"""Operating curves of the "is it there?" decision, pooled over scenes, from existing eval files (CPU, no query).

Reads <run>/eval[/<set>]/<variant>.json per scene (written by `python -m radiance_semantics.evaluate`), pools the
records and prints, per variant: hits at the evaluation floor, hits at 0 and at <= 10 % absent firing, hit_auc
(radiance_semantics.evaluate.accept_curve), and with --curve every operating point.

  python scripts/accept_curve.py --scenes backroom flightroom --variants L-C@occamfull L-C@ls L-C
  python scripts/accept_curve.py --variants L-C@ls --curve --json /tmp/curve.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.evaluate import DEFAULT_SET, accept_curve, eval_dir  # noqa: E402
from radiance_semantics.paths import find_scene_run  # noqa: E402


def pooled(project_root, scenes, variant, set_name=DEFAULT_SET):
    recs, have = [], []
    for scene in scenes:
        p = eval_dir(find_scene_run(project_root, scene), set_name) / f"{variant}.json"
        if p.exists():
            recs += [dict(r, scene=scene) for r in json.loads(p.read_text())["records"]]
            have.append(scene)
    return recs, have


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", default=str(Path.home() / "Radiance/figs"))
    ap.add_argument("--scenes", nargs="+", default=["backroom", "flightroom"])
    ap.add_argument("--set", default=DEFAULT_SET)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--score", default="peak", help="record field used as the acceptance score")
    ap.add_argument("--hit-key", default="hit", choices=["hit", "hit_box"], help="old rule (hit) or box rule (hit_box)")
    ap.add_argument("--split", choices=["dev", "test"], help="only this split of the enlarged pool (records carry 'split')")
    ap.add_argument("--curve", action="store_true", help="print every operating point")
    ap.add_argument("--json", help="write the curves here")
    a = ap.parse_args(argv)
    out = {}
    print(f"{'variant':<22} {'scenes':<22} {'pos':>4} {'abs':>4} {'hits':>5} {'fire':>5} "
          f"{'@0abs':>6} {'@10%':>5} {'hitAUC':>7}")
    for v in a.variants:
        recs, have = pooled(Path(a.project_root), a.scenes, v, a.set)
        if a.split:
            recs = [r for r in recs if r.get("split") == a.split]
        if not recs:
            print(f"{v:<22} (no eval files)")
            continue
        pts, s = accept_curve(recs, a.score, a.hit_key)
        full = pts[-1]
        print(f"{v:<22} {','.join(have):<22} {s['n_pos']:>4} {s['n_neg']:>4} {full['hits']:>5} {full['fire']:>5} "
              f"{s.get('hits_at_0_absent', ''):>6} {str(s.get('hits_at_10pct_absent', '')):>5} {str(s.get('hit_auc', '')):>7}")
        if a.curve:
            for p in pts[1:]:
                print(f"    t {p['t']:.4f}: hits {p['hits']:>3}  wrong {p['wrong']:>3}  absent firing {p['fire']:>3}")
        out[v] = {"scenes": have, "summary": s, "points": pts}
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
