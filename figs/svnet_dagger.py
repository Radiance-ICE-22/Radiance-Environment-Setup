#!/usr/bin/env python3
"""histNet training data from student-flown trajectories (DAgger-style, histNet only).

histNet's labels are the frame parameters, which the simulator knows for any flight, so the histories a student sees
in flight can be labelled without the expert. The student flies upstream's data method (e.g. data_beta_wide: 2 s
segments starting all along the course, randomised starts and frames) through `svnet_eval.py --method
data_beta_wide --tag-suffix __dagger`; this script runs those trajectories through upstream's observation generator
(the same history window and labels as the expert's rollouts) and writes histNet observations for --dst.

  --flights   <cohort>/deployment_data/evals/<course>__<method><suffix>/<pilot>.pt (a list of trajectories)
  --dst       pilot to write for (its histNet must predict ["c"] or the same parameters as its config)
  --base      pilot whose histNet observations of the expert rollouts are copied in as well (same labels)
  --holdout   trajectories kept out of training and written to observation_data/<dst>/histNet_holdout/

Files are named observations00sNN.pt so that they sort before the expert's last file, which upstream uses as the test
set (get_data_paths: sorted, last file = test); test losses stay comparable with the base pilot.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figs_pipeline import resolve_project_root  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--course", required=True)
    ap.add_argument("--flights", required=True, help="path to the flown trajectories (.pt)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--base", help="copy this pilot's histNet observations (expert rollouts) in too")
    ap.add_argument("--chunk", type=int, default=50, help="trajectories per file (default 50, as nro_ds)")
    ap.add_argument("--holdout", type=int, default=50, help="trajectories kept out for checking (default 50)")
    ap.add_argument("--project-root")
    a = ap.parse_args()

    root = resolve_project_root(a.project_root).resolve()
    build(root / "SousVide", a.cohort, a.course, a.flights, a.dst, a.base, a.chunk, a.holdout)
    return 0


def build(repo, cohort_name, course, flights, dst, base=None, chunk=50, holdout=50, log=print):
    """Write histNet observations for dst from flown trajectories (see the module docstring). Returns sample counts."""
    import numpy as np
    import torch
    repo = Path(repo)
    os.chdir(repo)
    import sousvide.synthesize.observation_generator as og
    from sousvide.control.pilot import Pilot

    cohort = repo / "cohorts" / cohort_name
    out = cohort / "observation_data" / dst / "histNet" / course
    hold = cohort / "observation_data" / dst / "histNet_holdout" / course
    out.mkdir(parents=True, exist_ok=True)
    hold.mkdir(parents=True, exist_ok=True)
    for f in [*out.glob("observations00s*.pt"), *hold.glob("observations*.pt")]:
        f.unlink()                                     # a re-run replaces the student files, never mixes them

    if base:
        src = cohort / "observation_data" / base / "histNet" / course
        files = sorted(src.glob("observations*.pt"))
        for f in files:
            shutil.copy2(f, out / f.name)
        log(f"copied {len(files)} expert histNet files from {base}")

    trajs = torch.load(flights, map_location="cpu")
    rng = np.random.default_rng(0)
    order = rng.permutation(len(trajs))
    held = [trajs[i] for i in order[:holdout]]
    train = [trajs[i] for i in order[holdout:]]
    log(f"{len(trajs)} flown trajectories: {len(train)} for training, {len(held)} held out")

    pilot = Pilot(cohort_name, dst)                    # only the history window and labels are used, not its weights

    def write(group, path):
        imgs = [{"rgb": np.zeros((t["Ndata"], 360, 640, 3), np.uint8)} for t in group]   # raw shape, as the rollouts
        obs, n = og.generate_observations(pilot, group, imgs, 1, None)
        Xnn, Ynn = [], []
        for o in obs:
            for x, y in zip(o["Xnn"], o["Ynn"]):
                Xnn.append({k: v.cpu() for k, v in x["histNet"].items()})
                Ynn.append({k: v.cpu() for k, v in y["histNet"].items()})
        torch.save({"Xnn": Xnn, "Ynn": Ynn, "Ndata": len(Ynn)}, path)
        return len(Ynn)

    n_train = 0
    for i in range(0, len(train), chunk):
        f = out / f"observations00s{i // chunk + 1:02d}.pt"
        n = write(train[i:i + chunk], f)
        n_train += n
        log(f"{f.name}: {n} histNet samples")
    n_hold = write(held, hold / "observations001.pt")
    log(f"held out: {n_hold} histNet samples → {hold}")
    return {"flights": len(trajs), "train_samples": n_train, "holdout_samples": n_hold}


if __name__ == "__main__":
    sys.exit(main())
