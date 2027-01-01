#!/usr/bin/env python3
"""
svnet_sequence.py — fly a course with stops as a sequence of students, one per leg.

A student has no clock and no goal input, so it cannot learn how long to wait at a stop: one student trained on a
whole loop cut a 1 s stop to 0.25 s and flew on early (GALLEY_UI.md §6, 23 Dec). Here every leg between stops has
its own student, trained on a course that ends at rest, and a sequencer decides when the next one takes over:

  * the current student flies its leg and hovers at the stop (its training course ends with a hold);
  * the pause starts when the measured speed (0.5 s mean) falls below 0.2 m/s, once the leg is at least 60 % of
    its planned time old (so rest at the start of the leg does not count), and restarts if the drone moves again;
  * after --pause s at rest the next student takes over. It has been fed the sensor readings since the pause began,
    so its history is real. If the drone never settles, the handover happens --patience s after the planned end of
    the pause and the flight is marked as a timeout.

q and -q are the same attitude, and the simulator keeps the sign continuous through a flight, so a leg can begin with
the opposite sign to the one its student was trained on. Each student gets the attitude in its own training sign.

The rule uses only what the students already get (velocity and time since the handover), no position or goal.

Same frames and starts as svnet_eval.py on the same course, method and seed (the sensor noise differs). Scores go to
<project_root>/.svnet_pipeline_state/<cohort>/evals.json in svnet_eval.py's format. Time-aligned error restarts with
each leg's clock at its handover. A flight succeeds when every leg stays within --ok-m of its own schedule, every
stop is held (no timeout, within --goal-m of the stop at the handover) and it ends within --goal-m of the goal.
"ok_own" is the same pass with each leg on its own clock (svnet_timing.own_clock), "touch" whether the flight meets the
scenery (svnet_contact.py; neither pass looks at that).

    source ~/Radiance/figs/figs_env.sh
    python figs/svnet_sequence.py --cohort fly_x --course fly_x --legs fly_x_leg1,fly_x_leg2 --method eval_nominal

Needs the GPU (splat + one commNet per leg).
"""
import argparse
import json
import math
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svnet_timing import own_clock  # noqa: E402

SLOW = 0.2          # m/s: at rest below this
WINDOW_S = 0.5      # s: speed is averaged over this
MIN_FRAC = 0.6      # of a leg's planned flying time before a rest can count


class Sequencer:
    """Controller with the Pilot interface that flies pilots[0], pilots[1], ... in turn. move_s: planned flying time
    of each leg (without its hold). q0: attitude quaternion at the start of each leg's training course; each pilot
    sees the attitude with the sign that matches it when its memory is reset."""

    def __init__(self, pilots, move_s, pause, patience=3.0, slow=SLOW, q0=None):
        assert len(pilots) == len(move_s) and pilots
        self.pilots, self.move_s, self.pause, self.patience, self.slow = pilots, move_s, pause, patience, slow
        assert q0 is None or len(q0) == len(pilots)
        self.q0 = q0
        self.hz, self.name = pilots[0].hz, "sequence"
        self._start()

    def _start(self):
        self.k, self.t_leg, self.t_rest, self.handovers = 0, None, None, []
        self.v = deque(maxlen=max(1, round(WINDOW_S * self.hz)))
        self.listening = False
        self.sign = [1.0] * len(self.pilots)

    def _seen(self, k, x):
        """State x as pilot k is given it."""
        if self.sign[k] > 0:
            return x
        x = x.copy()
        x[6:10] = -x[6:10]
        return x

    def _reset(self, k, x, *a, **kw):
        if self.q0 is not None:
            self.sign[k] = -1.0 if sum(float(p) * float(q) for p, q in zip(x[6:10], self.q0[k])) < 0 else 1.0
        self.pilots[k].reset_memory(self._seen(k, x), *a, **kw)

    def reset_memory(self, x0, *a, **kw):
        self._start()
        self._reset(0, x0, *a, **kw)

    def update_frame(self, frame):
        for p in self.pilots:
            p.update_frame(frame)

    def max_time(self):
        """The longest a flight can take."""
        return sum(m + self.pause + self.patience for m in self.move_s[:-1]) + self.move_s[-1]

    def control(self, t, x, u, rgb, dpt, fts):
        if self.t_leg is None:
            self.t_leg = t
        self.v.append([float(q) for q in x[3:6]])
        if self.k < len(self.pilots) - 1:
            n = len(self.v)
            speed = sum((sum(q[i] for q in self.v) / n) ** 2 for i in range(3)) ** 0.5
            age, move = t - self.t_leg, self.move_s[self.k]
            if age >= MIN_FRAC * move and n == self.v.maxlen and speed < self.slow:
                self.t_rest = t if self.t_rest is None else self.t_rest
            else:
                self.t_rest = None
            held = self.t_rest is not None and t - self.t_rest >= self.pause - 1e-6
            late = age >= move + self.pause + self.patience - 1e-6
            nxt = self.pilots[self.k + 1]
            if held or late:
                if not self.listening:
                    self._reset(self.k + 1, x)
                self.handovers.append({"t": float(t), "timeout": not held,
                                       "rest_s": 0.0 if self.t_rest is None else round(float(t - self.t_rest), 3)})
                self.k, self.t_leg, self.t_rest, self.listening = self.k + 1, t, None, False
            elif self.t_rest is not None or self.listening:
                if not self.listening:
                    self._reset(self.k + 1, x)
                    self.listening = True
                nxt.control(t, self._seen(self.k + 1, x), u, rgb, dpt, fts)    # builds its history; the command is not used
        return self.pilots[self.k].control(t, self._seen(self.k, x), u, rgb, dpt, fts)


def leg_segments(T, handovers):
    """[(first, last + 1)] indices of each leg in T, split at the handover times."""
    import numpy as np
    cut = [0] + [int(np.searchsorted(T, h["t"] - 1e-6)) for h in handovers] + [len(T)]
    return [(cut[i], min(cut[i + 1] + 1, len(T))) for i in range(len(cut) - 1)]


def score_sequence(tr, refs, ok_m, goal_m):
    """tr: {"Tro", "Xro", "handovers"}; refs: each leg's desired trajectory (time from 0, position in 1:4)."""
    import numpy as np
    T, X, hs = tr["Tro"], tr["Xro"], tr["handovers"]
    legs, pps, tas = [], [], []
    for k, (a, b) in enumerate(leg_segments(T, hs)):
        R, P = refs[k], X[a:b, 0:3]
        Q = np.stack([np.interp(T[a:b] - T[a], R[:, 0], R[:, j]) for j in (1, 2, 3)], axis=1)
        ta = np.linalg.norm(P - Q, axis=1)
        pp = np.linalg.norm(P[:, None, :] - R[None, :, 1:4], axis=2).min(axis=1)
        d = float(np.linalg.norm(P[-1] - R[-1, 1:4]))
        own, lead = own_clock({"Tro": T[a:b] - T[a], "Xro": X[a:b], "tXUd": R})
        legs.append({"ta_max": float(ta.max()), "pp_max": float(pp.max()), "end_dist_m": d,
                     "own_ta_max": own, "lead_s": round(lead, 2),
                     "duration_s": round(float(T[b - 1] - T[a]), 2),
                     **({"timeout": hs[k]["timeout"], "rest_s": hs[k]["rest_s"],
                         "held": bool(not hs[k]["timeout"] and d < goal_m)} if k < len(hs) else {})})
        pps.append(pp)
        tas.append(ta)
    pp, ta = np.concatenate(pps), np.concatenate(tas)
    done = len(hs) == len(refs) - 1
    end = float(np.linalg.norm(X[-1, 0:3] - refs[-1][-1, 1:4]))
    own = max(g["own_ta_max"] for g in legs)                 # each leg on its own clock
    arrived = done and end < goal_m and all(g.get("held", True) for g in legs)
    return {"t0": round(float(T[0]), 3), "duration_s": round(float(T[-1] - T[0]), 2),
            "pp_mean": float(pp.mean()), "pp_max": float(pp.max()), "pp_within_0.3": float((pp < 0.3).mean()),
            "ta_mean": float(ta.mean()), "ta_max": float(ta.max()), "end_dist_m": end,
            "end_speed": float(np.linalg.norm(X[-1, 3:6])),
            "z_max": float(X[:, 2].max()), "z_min": float(X[:, 2].min()),
            "x0_offset_m": float(np.linalg.norm(X[0, 0:3] - refs[0][0, 1:4])),
            "legs": legs, "stops_held": sum(bool(g.get("held")) for g in legs),
            "ok": bool(arrived and ta.max() < ok_m),
            "own_ta_max": own, "lead_s": legs[-1]["lead_s"], "ok_own": bool(arrived and own < ok_m)}


def desired(name, expert, frame0):
    """A course's config and the desired trajectory of its flights (as deploy_roster builds it)."""
    import figs.utilities.config_helper as ch
    import figs.utilities.transform_helper as th
    from figs.dynamics.external_forces import ExternalForces
    from figs.tsplines.min_time_snap import MinTimeSnap
    c = ch.get_config(name, "courses")
    T, FO = MinTimeSnap(c["waypoints"], expert["track"]["hz"], expert["plan"]["kT"],
                        expert["plan"]["use_l2_time"]).get_desired_trajectory()
    return c, th.TsFO_to_tXU(T, FO, frame0["mass"], frame0["motor_thrust_coeff"], ExternalForces(c["forces"]))


def references(repo, legs, expert="Viper_fixed", frame="carl"):
    """The desired trajectory of each leg, for scoring saved flights."""
    os.chdir(repo)                                     # upstream resolves configs from the repo
    import figs.utilities.config_helper as ch
    e, f = ch.get_config(expert, "pilots"), ch.get_config(frame, "frames")
    return [desired(n, e, f)[1] for n in legs]


def run(a, root, repo):
    import numpy as np
    import torch
    os.chdir(repo)                                     # upstream resolves configs from the repo
    import figs.utilities.config_helper as ch
    import figs.visualize.generate_videos as gv
    import sousvide.synthesize.synthesize_helper as sh
    from figs.simulator import Simulator
    from sousvide.control.pilot import Pilot
    import svnet_patches
    from svnet_contact import contact, scenery
    from svnet_eval import aggregate
    svnet_patches.C_EST = a.c_est
    svnet_patches.install()

    expert, frame0 = ch.get_config(a.expert, "pilots"), ch.get_config(a.frame, "frames")
    method = ch.get_config(a.method, "methods")

    course, full = desired(a.course, expert, frame0)
    legs = [desired(n, expert, frame0) for n in a.legs]
    move = []
    for c, ref in legs:
        kf = c["waypoints"]["keyframes"]
        hold = [k for k in kf if k.endswith("_hold")]
        move.append(float(kf[hold[-1][:-5]]["t"] if hold else ref[-1, 0]))

    np.random.seed(a.seed)                             # the same draws, in the same order, as deploy_roster
    t0, tf = full[0, 0], full[-1, 0]
    Tsp = sh.compute_Tsp_batches(t0, tf, method["duration"] or tf - t0, method["rate"] or 1 / (tf - t0),
                                 method["reps"] or 1)[0]
    frames = sh.generate_frames(Tsp, frame0, method["randomization"]["parameters"])
    perts = sh.generate_perturbations(Tsp, full, method["randomization"]["initial"])
    if a.limit:
        frames, perts = frames[:a.limit], perts[:a.limit]

    wall = time.time()
    sim = Simulator(ch.get_gsplat(a.scene), method)
    sim.update_forces(course["forces"])
    pilots = []
    for n in a.legs:
        p = Pilot(n, a.pilot)
        p.set_mode("deploy")
        pilots.append(p)
    seq = Sequencer(pilots, move, a.pause, a.patience, q0=[ref[0, 7:11] for _, ref in legs])
    trs, rows, rgb, tree = [], [], None, scenery(root, a.scene)
    for i, (fr, pert) in enumerate(zip(frames, perts)):
        sim.update_frame(fr)
        seq.reset_memory(pert["x0"])
        seq.update_frame(fr)
        start = float(pert["t0"])
        T, X, U, _W, rgb, _d, tsol = sim.simulate(seq, start, start + math.ceil(seq.max_time()), pert["x0"])  # whole s: the simulator floors its step counts
        last = seq.handovers[-1]["t"] if seq.handovers else start      # the last leg ends with its own course
        n = min(len(T), int(np.searchsorted(T, last + legs[len(seq.handovers)][1][-1, 0] - 1e-6)) + 1)
        T, X, U, rgb = T[:n], X[:n], U[:n - 1], rgb[:n - 1]
        tr = {"Tro": T, "Xro": X, "Uro": U, "tXUd": full, "handovers": seq.handovers, "frame": fr,
              "Tsol": tsol[:n - 1], "rollout_id": f"seq{i:03d}"}
        trs.append(tr)
        rows.append({**score_sequence(tr, [r for _, r in legs], a.ok_m, a.goal_m), **contact(tr, tree)})
        r = rows[-1]
        print(f"flight {i + 1}/{len(frames)}: {'ok  ' if r['ok'] else 'FAIL'} end {r['end_dist_m']:.2f} m, "
              + "; ".join(f"leg {k + 1} worst {g['ta_max']:.2f} m" + (
                  f", rest {g['rest_s']:.2f} s{' TIMEOUT' if g['timeout'] else ''}" if "rest_s" in g else "")
                  for k, g in enumerate(r["legs"])), flush=True)
    wall = time.time() - wall

    tag = f"{a.course}__{a.method}{a.tag_suffix}"
    data = repo / "cohorts" / a.cohort / "deployment_data"
    out = data / "evals" / tag
    out.mkdir(parents=True, exist_ok=True)
    torch.save(trs, out / f"{a.pilot}.pt")
    if not a.no_video:
        gv.images_to_mp4(rgb, str(out / f"{a.pilot}_rgb.mp4"), seq.hz)
        if a.method == "eval_single":
            gv.images_to_mp4(rgb, str(data / f"sim_{a.course}_{a.pilot}_rgb.mp4"), seq.hz)   # Galley's clean flight

    clean = lambda v: round(v, 4) if isinstance(v, float) else (     # noqa: E731
        [clean(q) for q in v] if isinstance(v, list) else {k: clean(q) for k, q in v.items()} if isinstance(v, dict) else v)
    entry = {"course": a.course, "method": a.method, "scene": a.scene, "seed": a.seed, "sequence": a.legs,
             "pause_s": a.pause, "c_est": svnet_patches.c_est(), "ok_m": a.ok_m, "goal_m": a.goal_m, "wallclock_s": round(wall, 1),
             "finished": datetime.now().isoformat(timespec="seconds"), "dir": str(out.relative_to(repo)),
             "pilots": {a.pilot: {"role": "student", "summary": aggregate(rows), "rollouts": clean(rows)}}}
    f = root / ".svnet_pipeline_state" / a.cohort / "evals.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    evals = json.loads(f.read_text()) if f.exists() else {}
    evals[tag] = entry
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(evals, indent=1) + "\n")
    tmp.replace(f)
    print(f"{tag}: {sum(r['ok'] for r in rows)}/{len(rows)} ok, {sum(r['ok_own'] for r in rows)} on its own clock, {sum(r.get('touch', False) for r in rows)} touch the scenery  ({wall / 60:.1f} min)\nscores: {f}")


def main():
    from figs_pipeline import resolve_project_root
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, help="where the flights and scores go (no student is trained in it)")
    ap.add_argument("--course", required=True, help="the whole course (starts and frames as in svnet_eval.py)")
    ap.add_argument("--legs", required=True, help="comma-separated leg names, in order: each a course and its cohort")
    ap.add_argument("--project-root")
    ap.add_argument("--scene", default="backroom")
    ap.add_argument("--pilot", default="Maverick_cn")
    ap.add_argument("--expert", default="Viper_fixed", help="its planner settings give the desired trajectories")
    ap.add_argument("--frame", default="carl")
    ap.add_argument("--method", default="eval_nominal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pause", type=float, default=1.0, help="seconds at rest at each stop")
    ap.add_argument("--patience", type=float, default=3.0, help="hand over this long after the planned end of the pause")
    ap.add_argument("--c-est", choices=["velocity", "histnet"], default="velocity",
                    help="thrust gain at flight time: measured from the velocity (steady hover) or histNet's alone")
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--ok-m", type=float, default=1.0)
    ap.add_argument("--goal-m", type=float, default=0.5)
    ap.add_argument("--limit", type=int, help="fly only the first N flights (check)")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    a.legs = [x.strip() for x in a.legs.split(",") if x.strip()]
    root = resolve_project_root(a.project_root).resolve()
    repo = root / "SousVide"
    for n in a.legs:
        if not (repo / "cohorts" / n / "roster" / a.pilot).is_dir():
            ap.error(f"no trained {a.pilot} in cohort {n}")
    for n in [a.course] + a.legs:
        if not (repo / "configs" / "courses" / f"{n}.json").exists():
            ap.error(f"course {n} not found")
    run(a, root, repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
