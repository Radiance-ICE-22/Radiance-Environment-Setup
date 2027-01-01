#!/usr/bin/env python3
"""
svnet_eval.py — robustness evaluation of a trained SV-Net cohort: fly the expert and the students
on any course with any upstream eval method, without touching the cohort's pipeline state.

svnet_pipeline.py's deploy step flies one course with one method and writes
deployment_data/sim_<course>_<pilot>.{pt,mp4} (overwritten on every run). This script calls the
same upstream deploy_roster, but:

  * saves every rollout and the last flight's videos under
    deployment_data/evals/<course>__<method>/ (the pipeline's own deploy files are left alone);
  * seeds numpy first (--seed), so expert and students fly from the same perturbed starts and a
    rerun gives the same starts;
  * scores each rollout two ways and writes them to
    <project_root>/.svnet_pipeline_state/<cohort>/evals.json (one entry per course__method):
      per-point     distance to the nearest point of the desired path (the pipeline's figure)
      time-aligned  distance to where the desired trajectory is at the same time (stricter)
    plus the end: distance to the last desired point and speed. A rollout "succeeds" when its
    time-aligned error stays under --ok-m (default 1 m) and it ends within --goal-m (0.5 m) of
    the goal.
  * next to that pass, gives the same pass on the flight's own clock ("ok_own"): the time-aligned
    error after the one constant time shift (up to 3 s) that suits the flight best, "lead_s" (+ = early).
    It forgives an early or late flight, not a wrong path, a wrong end or a stop cut short.
  * measures each flight's smallest gap to the scenery and whether it touches ("touch", svnet_contact.py). FiGS has
    no collisions, so a flight through an object still passes: read the passes together with the contacts.

The student's inputs are the camera image, height, velocity and attitude (no goal or course), so
on a course other than its training course it can only fly what it learned; such runs show how it
behaves from unseen views, not whether it generalises to a new goal.

    source ~/Radiance/figs/figs_env.sh
    python figs/svnet_eval.py --cohort p4_beta_wide --course circuit --method eval_nominal
    python figs/svnet_eval.py --cohort p4_beta_wide --summary          # table of all evals so far
    python figs/svnet_eval.py --cohort p4_beta_wide --rescore          # add ok_own and the contacts to older scores (CPU)

GPU: one deploy (splat + commNet), ~1.3 min per rollout pair on circuit. Upstream is only called.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figs_pipeline import resolve_project_root  # noqa: E402
from svnet_contact import FIELDS as CONTACT, aggregate_contact, contact, scenery  # noqa: E402
from svnet_timing import own_clock  # noqa: E402


def desired_at(tXUd, T):
    import numpy as np
    t = tXUd[:, 0]
    return np.stack([np.interp(T, t, tXUd[:, j]) for j in range(1, tXUd.shape[1])], axis=1)


def score_rollout(tr, ok_m, goal_m):
    import numpy as np
    T, X, tXUd = tr["Tro"], tr["Xro"], tr["tXUd"]
    P = X[:, 0:3]
    pp = np.linalg.norm(P[:, None, :] - tXUd[None, :, 1:4], axis=2).min(axis=1)
    ta = np.linalg.norm(P - desired_at(tXUd, T)[:, 0:3], axis=1)
    goal = tXUd[-1, 1:4]
    end_d = float(np.linalg.norm(P[-1] - goal))
    end_v = float(np.linalg.norm(X[-1, 3:6]))
    first = {f"{th}m": (round(float(T[np.argmax(ta > th)] - T[0]), 2) if (ta > th).any() else None)
             for th in (0.3, 0.5, 1, 2)}
    own, lead = own_clock(tr)
    return {
        "t0": round(float(T[0]), 3), "duration_s": round(float(T[-1] - T[0]), 2),
        "pp_mean": float(pp.mean()), "pp_max": float(pp.max()), "pp_within_0.3": float((pp < 0.3).mean()),
        "ta_mean": float(ta.mean()), "ta_max": float(ta.max()), "first_ta_above": first,
        "end_dist_m": end_d, "end_speed": end_v, "z_max": float(P[:, 2].max()), "z_min": float(P[:, 2].min()),
        "ok": bool(ta.max() < ok_m and end_d < goal_m),
        "own_ta_max": own, "lead_s": round(lead, 2), "ok_own": bool(own < ok_m and end_d < goal_m),
        "x0_offset_m": float(np.linalg.norm(X[0, 0:3] - desired_at(tXUd, T[:1])[0, 0:3])),
    }


def aggregate(rows):
    import numpy as np
    out = {"rollouts": len(rows), "success": sum(r["ok"] for r in rows)}
    for k in ("pp_mean", "pp_max", "ta_mean", "ta_max", "end_dist_m", "end_speed", "pp_within_0.3"):
        v = np.array([r[k] for r in rows])
        out[k] = {"median": round(float(np.median(v)), 4), "mean": round(float(v.mean()), 4),
                  "worst": round(float(v.min() if k == "pp_within_0.3" else v.max()), 4)}
    return {**out, **aggregate_own(rows), **aggregate_contact(rows)}


def aggregate_own(rows):
    """The own-clock part of the summary; empty for flights scored before it existed. The lead is that of the flights
    that pass on their own clock (None if none does): for a flight somewhere else it means nothing."""
    import numpy as np
    if not rows or any("ok_own" not in r for r in rows):
        return {}
    v, lead = np.array([r["own_ta_max"] for r in rows]), np.array([r["lead_s"] for r in rows if r["ok_own"]])
    return {"success_own": sum(r["ok_own"] for r in rows),
            "own_ta_max": {"median": round(float(np.median(v)), 4), "mean": round(float(v.mean()), 4),
                           "worst": round(float(v.max()), 4)},
            "lead_s": {"median": round(float(np.median(lead)), 2), "sd": round(float(lead.std()), 2)} if len(lead) else None}


OWN = ("own_ta_max", "lead_s", "ok_own")


def add_own(old, new):
    """Copy the own-clock and contact fields of freshly scored rollouts into the stored ones. Nothing else may differ:
    if the pass or an error does, the trajectories are not the ones that were scored, and this raises."""
    if len(old) != len(new):
        raise ValueError(f"{len(old)} flights scored, {len(new)} saved")
    out = []
    for i, (o, n) in enumerate(zip(old, new)):
        for k in ("ok", "ta_max", "end_dist_m"):
            if abs(float(o[k]) - float(n[k])) > 1e-3:
                raise ValueError(f"flight {i}: {k} was {o[k]}, the saved trajectory gives {n[k]}")
        out.append({**o, **{k: (round(n[k], 4) if isinstance(n[k], float) else n[k]) for k in OWN + CONTACT if k in n},
                    **({"legs": [{**a, "own_ta_max": round(b["own_ta_max"], 4), "lead_s": b["lead_s"]}
                                 for a, b in zip(o["legs"], n["legs"])]} if "legs" in o else {})})
    return out


def rescore(root, repo, cohort):
    """Add the own-clock pass and the contacts to a cohort's stored scores, from the saved trajectories. Other fields stay as they are."""
    import torch
    ev_f = root / ".svnet_pipeline_state" / cohort / "evals.json"
    evals, bad, trees = json.loads(ev_f.read_text()), 0, {}
    for tag, e in evals.items():
        if e["scene"] not in trees:
            trees[e["scene"]] = scenery(root, e["scene"])
        for name, d in e["pilots"].items():
            f = repo / e["dir"] / f"{'expert' if d['role'] == 'expert' else name}.pt"
            try:
                trs = torch.load(f, map_location="cpu")
                if "sequence" in e:
                    from svnet_sequence import references, score_sequence
                    refs = references(repo, e["sequence"])
                    new = [score_sequence(tr, refs, e["ok_m"], e["goal_m"]) for tr in trs]
                else:
                    new = [score_rollout(tr, e["ok_m"], e["goal_m"]) for tr in trs]
                new = [{**n, **contact(tr, trees[e["scene"]])} for n, tr in zip(new, trs)]
                d["rollouts"] = add_own(d["rollouts"], new)
                d["summary"] = {**aggregate_own(d["rollouts"]), **d["summary"], **aggregate_contact(d["rollouts"])}
            except (OSError, ValueError) as err:
                bad += 1
                print(f"! {tag} {name}: not rescored ({err})")
    tmp = ev_f.with_suffix(".tmp")
    tmp.write_text(json.dumps(evals, indent=1) + "\n")
    tmp.replace(ev_f)
    return evals, bad


def offset_perturbations(upstream, dist):
    """Wrap upstream's generate_perturbations: keep the method's velocity and attitude perturbations,
    but put the start position exactly `dist` metres from the desired start, in a random horizontal
    direction (height unchanged, so the drone is not started in the floor or the ceiling)."""
    import numpy as np

    def perturb(Tsps, tXUd, initial_bounds, rng_seed=None):
        out = upstream(Tsps, tXUd, initial_bounds, rng_seed)
        for p in out:
            idx = np.where(tXUd[:, 0] <= p["t0"])[0][-1]
            ang = np.random.uniform(0.0, 2.0 * np.pi)
            p["x0"][0:3] = tXUd[idx, 1:4] + dist * np.array([np.cos(ang), np.sin(ang), 0.0])
        return out
    return perturb


def run(a, root, repo, cohort_dir):
    import numpy as np
    import torch
    os.chdir(repo)                                     # upstream resolves configs from the repo
    import sousvide.flight.deploy_figs as df
    import figs.visualize.generate_videos as gv
    from svnet_pipeline import _release_after_deploy
    _release_after_deploy()                            # free the splat after the call (as the pipeline does)
    import svnet_patches                               # our runtime patches (pilot-config opt-in)
    svnet_patches.C_EST = a.c_est
    svnet_patches.install()

    tag = f"{a.course}__{a.method}{a.tag_suffix}"
    out_dir = cohort_dir / "deployment_data" / "evals" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {}

    def save_here(cohort_name, course_name, pilot_name, data, is_generate=False):
        trs = data["trajectories"]
        torch.save(trs, out_dir / f"{pilot_name}.pt")
        if not a.no_video:
            gv.images_to_mp4(data["video"]["rgb"], str(out_dir / f"{pilot_name}_rgb.mp4"), data["video"]["hz"])
        saved[pilot_name] = trs

    upstream_save = df.save_deployments
    df.save_deployments = save_here
    upstream_perturb = df.sh.generate_perturbations
    if a.start_offset is not None:
        df.sh.generate_perturbations = offset_perturbations(upstream_perturb, a.start_offset)
    np.random.seed(a.seed)
    t0 = time.time()
    try:
        df.deploy_roster(a.cohort, a.course, a.scene, a.method, a.roster, expert_name=a.expert,
                         bframe_name=a.frame, mode="visualize", show_table=True)
    finally:
        df.save_deployments = upstream_save
        df.sh.generate_perturbations = upstream_perturb
    wall = time.time() - t0

    entry = {"course": a.course, "method": a.method, "scene": a.scene, "seed": a.seed,
             **({} if a.start_offset is None else {"start_offset_m": a.start_offset}),
             "ok_m": a.ok_m, "goal_m": a.goal_m, "wallclock_s": round(wall, 1),
             "finished": datetime.now().isoformat(timespec="seconds"), "dir": str(out_dir.relative_to(repo)),
             "pilots": {}}
    tree = scenery(root, a.scene)
    for name, trs in saved.items():
        pilot = a.expert if name == "expert" else name
        rows = [{**score_rollout(tr, a.ok_m, a.goal_m), **contact(tr, tree)} for tr in trs]
        entry["pilots"][pilot] = {"role": "expert" if name == "expert" else "student",
                                  **({} if name == "expert" or svnet_patches.thrust_label(pilot) != "nf_c"
                                     else {"c_hat_scale": svnet_patches.c_hat_scale(pilot),
                                           "c_est": svnet_patches.c_est()}),
                                  "summary": aggregate(rows),
                                  "rollouts": [{k: (round(v, 4) if isinstance(v, float) else v)
                                                for k, v in r.items()} for r in rows]}
    ev_f = root / ".svnet_pipeline_state" / a.cohort / "evals.json"
    evals = json.loads(ev_f.read_text()) if ev_f.exists() else {}
    old = evals.get(tag)
    if old and old.get("seed") == a.seed and old.get("scene") == a.scene:
        # same starts: keep pilots flown earlier (e.g. a cohort re-trained with another roster)
        entry["pilots"] = {**old.get("pilots", {}), **entry["pilots"]}
    evals[tag] = entry
    tmp = ev_f.with_suffix(".tmp")
    tmp.write_text(json.dumps(evals, indent=1) + "\n")
    tmp.replace(ev_f)
    print_summary({tag: entry})
    print(f"\nsaved: {out_dir}\nscores: {ev_f}  ({wall / 60:.1f} min)")


def print_summary(evals):
    hdr = (f"{'course__method':<34} {'pilot':<9} {'n':>3} {'ok':>4}  {'own':>5}  {'pp mean':>8} {'pp max':>7}  "
           f"{'ta mean':>8} {'ta max':>7}  {'end d':>6} {'end v':>6} {'lead':>6}  {'touch':>5} {'gap':>6}   (medians; max = worst rollout; "
           f"own = ok on the flight's own clock; lead in s, + = early; touch = flights that meet the scenery, gap = smallest, m)")
    print(hdr)
    print("-" * len(hdr))
    for tag, e in evals.items():
        for p, d in e["pilots"].items():
            s = d["summary"]
            own = f"{s['success_own']:>2}/{s['rollouts']:<2}" if "success_own" in s else f"{'-':>5}"
            lead = f"{s['lead_s']['median']:>+6.1f}" if s.get("lead_s") else f"{'-':>6}"
            touch = f"{s['touch']:>2}/{s['rollouts']:<2} {s['gap_min_m']['worst']:>+6.2f}" if "touch" in s else f"{'-':>5} {'-':>6}"
            print(f"{tag:<34} {p:<9} {s['rollouts']:>3} {s['success']:>2}/{s['rollouts']:<2} {own} "
                  f"{s['pp_mean']['median']:>7.3f} {s['pp_max']['worst']:>7.2f}  "
                  f"{s['ta_mean']['median']:>8.3f} {s['ta_max']['worst']:>7.2f}  "
                  f"{s['end_dist_m']['median']:>6.2f} {s['end_speed']['median']:>6.2f} {lead}  {touch}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--project-root")
    ap.add_argument("--course", help="course to fly (default: the cohort's deploy course)")
    ap.add_argument("--method", default="eval_nominal", help="upstream eval method (default eval_nominal)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c-est", choices=["velocity", "histnet"], default="velocity",
                    help="thrust gain at flight time (Maverick_cn/_cnd): measured from the vertical speed "
                         "(svnet_patches.VelocityC, default) or histNet's alone (scores before 24 Dec)")
    ap.add_argument("--tag-suffix", default="", help="appended to <course>__<method> (diagnostic variants)")
    ap.add_argument("--ok-m", type=float, default=1.0, help="success: time-aligned error stays below this")
    ap.add_argument("--goal-m", type=float, default=0.5, help="success: ends this close to the goal")
    ap.add_argument("--start-offset", type=float, metavar="M",
                    help="start every flight exactly M metres from the desired start, in a random horizontal "
                         "direction (the method's other perturbations kept); use with --tag-suffix")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--pilots", help="comma-separated pilots to fly (default: the cohort's roster)")
    ap.add_argument("--summary", action="store_true", help="print the table of evals so far and exit")
    ap.add_argument("--rescore", action="store_true",
                    help="add the own-clock pass and the contacts to the stored scores from the saved trajectories (CPU) and exit")
    a = ap.parse_args()

    root = resolve_project_root(a.project_root).resolve()
    repo = root / "SousVide"
    cohort_dir = repo / "cohorts" / a.cohort
    state = root / ".svnet_pipeline_state" / a.cohort
    if a.summary:
        ev_f = state / "evals.json"
        print_summary(json.loads(ev_f.read_text()) if ev_f.exists() else {})
        return 0
    if a.rescore:
        evals, bad = rescore(root, repo, a.cohort)
        print_summary(evals)
        return 1 if bad else 0
    cfg = json.loads((state / "config.json").read_text())
    if not (cohort_dir / "roster").is_dir():
        ap.error(f"no trained roster in {cohort_dir}")
    a.scene, a.roster, a.expert, a.frame = cfg["scene"], cfg["roster"], cfg["expert"], cfg["frame"]
    if a.pilots:
        a.roster = [p.strip() for p in a.pilots.split(",") if p.strip()]
    a.course = a.course or cfg.get("deploy_course") or cfg["courses"][0]
    for k in ("course", "method"):
        f = repo / "configs" / ("courses" if k == "course" else "methods") / f"{getattr(a, k)}.json"
        if not f.exists():
            ap.error(f"--{k}: {f} not found")
    run(a, root, repo, cohort_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
