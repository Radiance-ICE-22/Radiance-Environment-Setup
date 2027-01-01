#!/usr/bin/env python3
"""The whiteboard students flown past the end of their course (30 Dec portfolio update; GALLEY_UI.md §6, 25 Dec).

  source ~/Radiance/figs/figs_env.sh; cd ~/Radiance/Radiance-Environment-Setup
  python docs/portfolio/svnet_student/fly_past_end.py old OUT_DIR      # p6_sem_whiteboard (Viper, 3.5 s course)
  python docs/portfolio/svnet_student/fly_past_end.py new OUT_DIR      # p6_whiteboard_hold (Viper_fixed, 12.1 s, 2 s hover)
  python docs/portfolio/svnet_student/fly_past_end.py fly_swivel_chair OUT_DIR 5      # any Fly to run in backroom, 5 s past the end

GPU, ~1.5 min each. svnet_eval.py's clean flight and its 20 nominal flights (seeds 0 and 1), same starts and frames, but the
simulation runs EXTRA s past the end of the course. Writes OUT_DIR/<which>.pt (states) and <which>.mp4 (the clean flight's
onboard video). Trains nothing and writes nothing into the cohorts.
"""
import os
import sys
from pathlib import Path

import numpy as np

EXTRA = float(sys.argv[3]) if len(sys.argv) > 3 else 2.5
WHICH = {"old": ("p6_sem_whiteboard", "sem_whiteboard", "Viper"),
         "new": ("p6_whiteboard_hold", "sem_whiteboard_hold", "Viper_fixed")}
which, out = sys.argv[1], Path(sys.argv[2]).resolve()
cohort, course, expert = WHICH.get(which, (which, which, "Viper_fixed"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "figs"))
os.chdir(Path.home() / "Radiance/figs/SousVide")
import torch  # noqa: E402
import figs.utilities.config_helper as ch  # noqa: E402
import figs.utilities.transform_helper as th  # noqa: E402
import figs.visualize.generate_videos as gv  # noqa: E402
import sousvide.synthesize.synthesize_helper as sh  # noqa: E402
from figs.dynamics.external_forces import ExternalForces  # noqa: E402
from figs.simulator import Simulator  # noqa: E402
from figs.tsplines.min_time_snap import MinTimeSnap  # noqa: E402
from sousvide.control.pilot import Pilot  # noqa: E402
import svnet_patches as sp  # noqa: E402

sp.install()                                            # thrust gain measured in flight, the default
ex, fr0, c = ch.get_config(expert, "pilots"), ch.get_config("carl", "frames"), ch.get_config(course, "courses")
T, FO = MinTimeSnap(c["waypoints"], ex["track"]["hz"], ex["plan"]["kT"], ex["plan"]["use_l2_time"]).get_desired_trajectory()
D = th.TsFO_to_tXU(T, FO, fr0["mass"], fr0["motor_thrust_coeff"], ExternalForces(c["forces"]))
pilot = Pilot(cohort, "Maverick_cn")
pilot.set_mode("deploy")
sim, rows = None, []
t0, tf = D[0, 0], D[-1, 0]
for seed, m in ((0, "eval_single"), (0, "eval_nominal"), (1, "eval_nominal")):
    M = ch.get_config(m, "methods")
    np.random.seed(seed)
    ts = sh.compute_Tsp_batches(t0, tf, M["duration"] or tf - t0, M["rate"] or 1 / (tf - t0), M["reps"] or 1)[0]
    frames = sh.generate_frames(ts, fr0, M["randomization"]["parameters"])
    perts = sh.generate_perturbations(ts, D, M["randomization"]["initial"])
    if sim is None:
        sim = Simulator(ch.get_gsplat("backroom"), M)
    else:
        sim.conFiG["rollout"] = M["rollout"]
    sim.update_forces(c["forces"])
    for f, q in zip(frames, perts):
        sim.update_frame(f)
        pilot.reset_memory(q["x0"])
        pilot.update_frame(f)
        a = float(q["t0"])
        t, X, _u, _w, rgb, *_ = sim.simulate(pilot, a, a + (tf - t0) + EXTRA, q["x0"])
        rows.append({"method": m, "seed": seed, "T": t - a, "X": X, "c": 4 * f["motor_thrust_coeff"] / f["mass"]})
        if m == "eval_single":
            gv.images_to_mp4(rgb, str(out / f"{which}.mp4"), 20)
torch.save({"D": D, "rows": rows, "cohort": cohort, "course": course, "expert": expert, "extra_s": EXTRA}, out / f"{which}.pt")
g = D[-1, 1:4]
for x in (0, 1, 2, EXTRA):
    d = [np.linalg.norm(r["X"][int(np.argmin(abs(r["T"] - (tf - t0) - x))), :3] - g) for r in rows if r["method"] == "eval_nominal"]
    print(f"{which} +{x} s: {len(d)} nominal flights, distance from the goal median {np.median(d):.2f} worst {max(d):.2f} m")
