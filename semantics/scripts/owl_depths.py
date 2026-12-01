#!/usr/bin/env python3
"""Low-resolution splat depth per training view, for the OWLv2 verifier's occlusion test (kitchen env, GPU).

  python scripts/owl_depths.py --scene mid_gate            # RADIANCE_POSES=raw for mid_gate (HANDOVER §10)
Writes gsplats/workspace/<scene>/semantics/owlv2/depth/<stem>.npy (float16, metres, 320 px wide; 0 where empty).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--project-root")
    ap.add_argument("--width", type=int, default=320)
    a = ap.parse_args(argv)
    from annot_tools import Frames, render_depths
    from radiance_semantics.paths import find_scene_run, resolve_project_root
    run = find_scene_run(resolve_project_root(a.project_root), a.scene)
    fr = Frames(a.scene)
    out = run.semantics_dir / "owlv2" / "depth"
    out.mkdir(parents=True, exist_ok=True)
    D = render_depths(run, list(fr.by_stem), width=a.width)
    for stem, (depth, alpha, *_rest) in D.items():
        np.save(out / f"{stem}.npy", np.where(alpha >= 0.5, depth, 0).astype(np.float16))
    print(f"{a.scene}: {len(D)} depth maps → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
