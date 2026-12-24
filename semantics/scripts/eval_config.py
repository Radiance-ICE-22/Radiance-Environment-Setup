"""Score a query set with a named goal-check configuration and keep the result next to the default's eval file as
<variant>.<config>.json, leaving the default's file as it was (11 Dec 2026: pool3 compared the two).
  default_1207  no enclosing boxes, threshold 0.072 (the default)
  enclose       enclosing OWLv2 boxes (verify.ENCLOSE), threshold 0.0815 fitted on dev (SEMANTICS.md §30-31)
  samgrow       projected boxes also grown to the cached SAM ViT-H mask under them (scripts/sam_grow.py), 0.072

  python scripts/eval_config.py --config enclose --set pool3 --scenes backroom flightroom mid_gate
"""
import argparse
import shutil
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import radiance_semantics.evaluate as E  # noqa: E402
from radiance_semantics.paths import find_scene_run  # noqa: E402
from radiance_semantics.query import Settings  # noqa: E402
from radiance_semantics.verify import QueryVerifier  # noqa: E402

PROJECT = Path.home() / "Radiance/figs"
CONFIGS = {"default_1207": dict(enclose=None, accept_threshold=0.072),
           "enclose": dict(enclose=(0.8, 16.0), accept_threshold=0.0815),
           "samgrow": dict(enclose=None, accept_threshold=0.072, sam=True)}   # scripts/sam_grow.py (12 Dec)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=list(CONFIGS), required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--variant", default="L-C")
    a = ap.parse_args(argv)
    c = CONFIGS[a.config]
    if c.get("sam"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import sam_grow
        sam_grow.install()
    E.Settings = lambda: replace(Settings(), accept_threshold=c["accept_threshold"])   # run_variants calls Settings()
    for scene in a.scenes:
        run = find_scene_run(PROJECT, scene)
        out = E.eval_dir(run, a.set) / f"{a.variant}.json"
        keep = out.read_bytes() if out.exists() else None                 # the default's file, if any, is restored
        E.run_variants(PROJECT, scene, [a.variant], a.set, verifier=QueryVerifier(enclose=c["enclose"]), judge=False)
        shutil.move(out, out.with_name(f"{a.variant}.{a.config}.json"))
        if keep is not None:
            out.write_bytes(keep)
        print(scene, "->", out.with_name(f"{a.variant}.{a.config}.json"))


if __name__ == "__main__":
    main()
