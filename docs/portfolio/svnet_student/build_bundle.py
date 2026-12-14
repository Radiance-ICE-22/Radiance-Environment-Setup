#!/usr/bin/env python3
"""Builds the SV-Net student bundle for the portfolio page (see BRIEF.md next to this file).

Reads the three Phase 4 cohorts on intellisense08 (p4_smoke, p4_wide, p4_beta_wide) and writes:
  video/*.mp4, video/*.jpg      the deploy flights' onboard videos (re-muxed with faststart) and poster frames
  data/flights.json             the deploy flights: expert, desired path and the three students, 20 Hz
  data/training.json            loss curves, training-data coverage histograms, a sample of training rollouts
  data/metrics.json             one row of numbers per cohort
  data/content.json             the page's text (build_content.py), data/papers.json
  img/frames_compare.jpg        one onboard frame every 2 s of the expert and the three students

  source ~/Radiance/figs/figs_env.sh && cd ~/Radiance/Radiance-Environment-Setup
  CUDA_VISIBLE_DEVICES= python docs/portfolio/svnet_student/build_bundle.py      # CPU; ~10 min (reads 60 GB of rollouts)

Every number is computed here from the cohorts' files, or quoted from docs/GALLEY_UI.md §6.
"""
import argparse
import glob
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FIGS = Path.home() / "Radiance" / "figs"
SV = FIGS / "SousVide"
STATE = FIGS / ".svnet_pipeline_state"
COURSE = "circuit"
COHORTS = ["p4_smoke", "p4_wide", "p4_beta_wide"]
LABEL = {"p4_smoke": "Narrow data", "p4_wide": "Wide starts", "p4_beta_wide": "Wide starts + 11× data"}
HIST_BINS = np.round(np.arange(0.0, 2.55, 0.05), 2)          # coverage histogram edges, metres
N_SAMPLE_ROLLOUTS = 120


def r(x, n=3):
    if isinstance(x, dict):
        return {k: r(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r(v, n) for v in x]
    if isinstance(x, np.ndarray):
        return r(x.tolist(), n)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), n)
    if isinstance(x, np.integer):
        return int(x)
    return x


def to_three(p):
    """Course frame (z down) → the backroom point cloud's three.js frame (y up).
    Course = (x, −y, −z) of the splat frame; three.js = (x, z, −y) of the splat frame; so three.js = (x, −z, y)."""
    p = np.asarray(p)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1)


def desired_at(tXUd, T):
    t = tXUd[:, 0]
    return np.stack([np.interp(T, t, tXUd[:, j]) for j in range(1, tXUd.shape[1])], axis=1)


def load_flight(cohort, pilot):
    tr = torch.load(SV / "cohorts" / cohort / "deployment_data" / f"sim_{COURSE}_{pilot}.pt", map_location="cpu")[-1]
    return tr["Tro"], tr["Xro"], tr["Uro"], tr["tXUd"]


def flight_metrics(T, X, tXUd):
    D = desired_at(tXUd, T)
    e = np.linalg.norm(X[:, :3] - D[:, :3], axis=1)
    first = {f"{th}": (float(T[np.argmax(e > th)]) if (e > th).any() else None) for th in (0.3, 0.5, 1.0, 2.0)}
    end = tXUd[-1, 1:4]
    return {"time_aligned_mean_m": e.mean(), "time_aligned_max_m": e.max(), "first_time_off_by_s": first,
            "end_distance_to_goal_m": np.linalg.norm(X[-1, :3] - end), "end_speed_mps": np.linalg.norm(X[-1, 3:6]),
            "max_speed_mps": np.linalg.norm(X[:, 3:6], axis=1).max(), "mean_height_m": -X[:, 2].mean()}, e


def videos():
    out = HERE / "video"
    out.mkdir(exist_ok=True)
    src = {"expert_rgb": ("p4_beta_wide", "expert_rgb"), "expert_depth": ("p4_beta_wide", "expert_dpt")}
    for c in COHORTS:
        src[f"{c}_rgb"] = (c, "Maverick_rgb")
    src["p4_beta_wide_depth"] = ("p4_beta_wide", "Maverick_dpt")
    info = {}
    for name, (c, stem) in src.items():
        f = SV / "cohorts" / c / "deployment_data" / f"sim_{COURSE}_{stem}.mp4"
        dst = out / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(f), "-c", "copy", "-an", "-movflags", "+faststart",
                        str(dst)], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0.5", "-i", str(dst), "-frames:v", "1", "-q:v", "4",
                        str(out / f"{name}.jpg")], check=True)
        info[name] = {"src": f"video/{name}.mp4", "poster": f"video/{name}.jpg", "bytes": dst.stat().st_size,
                      "from": str(f.relative_to(SV))}
    return info


def contact_sheet(vids):
    """img/frames_compare.jpg: one frame every 2 s (0, 2, …, 12 s) of the expert and the three students, one row each."""
    out = HERE / "img"
    out.mkdir(exist_ok=True)
    font = subprocess.run(["fc-match", "-f", "%{file}", "DejaVu Sans:bold"], capture_output=True, text=True).stdout.strip()
    rows = [("expert_rgb", "Expert"), ("p4_smoke_rgb", LABEL["p4_smoke"]), ("p4_wide_rgb", LABEL["p4_wide"]),
            ("p4_beta_wide_rgb", LABEL["p4_beta_wide"])]
    tmp = []
    for name, label in rows:
        t = out / f"_row_{name}.jpg"
        txt = label.replace(":", "\\:")
        vf = (f"select='not(mod(n\\,40))',scale=320:-1,tile=7x1,"
              f"drawtext=fontfile={font}:text='{txt}':x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(HERE / vids[name]["src"]), "-vf", vf, "-frames:v", "1",
                        "-q:v", "3", str(t)], check=True)
        tmp.append(t)
    args = ["ffmpeg", "-v", "error", "-y"]
    for t in tmp:
        args += ["-i", str(t)]
    args += ["-filter_complex", f"vstack={len(tmp)}", "-q:v", "3", str(out / "frames_compare.jpg")]
    subprocess.run(args, check=True)
    for t in tmp:
        t.unlink()


def coverage_and_samples(cohort, tXUd, rng):
    files = sorted(glob.glob(str(SV / "cohorts" / cohort / "rollout_data" / COURSE / "trajectories" / "*.pt")))
    devs, rolls = [], []
    for f in files:
        for ro in torch.load(f, map_location="cpu"):
            T, X = ro["Tro"], ro["Xro"]
            devs.append(np.linalg.norm(X[:, :3] - desired_at(tXUd, T)[:, :3], axis=1))
            step = max(1, int(round(0.05 / float(T[1] - T[0]))))         # 20 Hz
            rolls.append({"t0": float(T[0]), "p": to_three(X[::step, :3])})
    d = np.concatenate(devs)
    hist, _ = np.histogram(np.clip(d, 0, HIST_BINS[-1] - 1e-6), bins=HIST_BINS)
    pick = rng.choice(len(rolls), size=min(N_SAMPLE_ROLLOUTS, len(rolls)), replace=False)
    sample = [{"t0": rolls[i]["t0"], "p": r(rolls[i]["p"], 3)} for i in sorted(pick)]
    return {"rollouts": len(rolls), "states": int(d.size),
            "percentiles_m": {"p50": np.median(d), "p90": np.percentile(d, 90), "p99": np.percentile(d, 99), "max": d.max()},
            "frac_beyond": {"0.3": (d > 0.3).mean(), "0.5": (d > 0.5).mean(), "1.0": (d > 1).mean()},
            "hist": {"edges_m": HIST_BINS.tolist(), "fraction": hist / d.size}}, sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-coverage", action="store_true", help="keep coverage and rollout samples from data/training.json")
    a = ap.parse_args()
    (HERE / "data").mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    vids = videos()
    contact_sheet(vids)

    # flights ---------------------------------------------------------------------------------------------------
    T, X, U, tXUd = load_flight("p4_beta_wide", "expert")
    step = 1                                                           # deploy runs at 20 Hz already (dt 0.05 s)
    course = json.load(open(SV / "configs" / "courses" / f"{COURSE}.json"))
    kf = course["waypoints"]["keyframes"]
    waypoints = []
    for k, v in kf.items():
        p = [v["fo"][i][0] for i in range(3)]
        if None not in p:
            waypoints.append({"id": k, "t": v["t"], "course": p, "three": to_three(np.array(p)).tolist()})
    Dd = desired_at(tXUd, T)
    flights = {"course": COURSE, "scene": "backroom", "dt_s": float(T[1] - T[0]), "t": r(T[::step], 2),
               "frames": {"course": "FiGS course frame, metres, z down",
                          "three": "the backroom point cloud's three.js frame (y up) of the semantic bundle: (x, -z, y) of the course frame"},
               "desired": {"three": r(to_three(Dd[::step, :3]), 3), "speed_mps": r(np.linalg.norm(Dd[::step, 3:6], axis=1), 3)},
               "waypoints": r(waypoints, 3), "pilots": {}}
    em, ee = flight_metrics(T, X, tXUd)
    flights["pilots"]["expert"] = {"label": "Expert (MPC)", "video": vids["expert_rgb"]["src"],
                                   "three": r(to_three(X[::step, :3]), 3), "err_m": r(ee[::step], 3),
                                   "speed_mps": r(np.linalg.norm(X[::step, 3:6], axis=1), 3), "metrics": r(em)}
    metrics = {"expert": r(em), "cohorts": {}}
    for c in COHORTS:
        Tc, Xc, Uc, tXUdc = load_flight(c, "Maverick")
        m, e = flight_metrics(Tc, Xc, tXUdc)
        res = json.load(open(STATE / c / "results.json"))
        dep = res["deploy"]["pilots"]["Maverick"]["tte"]
        m.update({"per_point_mean_m": dep["mean_m"], "per_point_max_m": dep["max_m"], "per_point_within_0.3m": dep["within_0.3m"]})
        flights["pilots"][c] = {"label": LABEL[c], "video": vids[f"{c}_rgb"]["src"], "three": r(to_three(Xc[::step, :3]), 3),
                                "err_m": r(e[::step], 3), "speed_mps": r(np.linalg.norm(Xc[::step, 3:6], axis=1), 3),
                                "metrics": r(m)}
        cfg = res["config"]
        meth = json.load(open(SV / "configs" / "methods" / f"{cfg['method']}.json"))
        ro = res["rollout"]["courses"][COURSE]
        tc = res["train_commNet"]["pilots"]["Maverick"]
        th = res["train_histNet"]["pilots"]["Maverick"]
        metrics["cohorts"][c] = r({
            "label": LABEL[c], "method": cfg["method"], "reps": meth["reps"], "rate": meth["rate"],
            "start_bounds": {"pos_xy_m": meth["randomization"]["initial"][0], "pos_z_m": meth["randomization"]["initial"][2],
                             "vel_xy_mps": meth["randomization"]["initial"][3], "vel_z_mps": meth["randomization"]["initial"][5],
                             "quat": meth["randomization"]["initial"][6]},
            "rollouts": ro["rollouts"], "samples": ro["samples"], "rollout_gb": ro["gb"],
            "wallclock": {"rollout": res["rollout"]["wallclock"], "observe": res["observe"]["wallclock"],
                          "histNet": res["train_histNet"]["wallclock"], "commNet": res["train_commNet"]["wallclock"],
                          "deploy": res["deploy"]["wallclock"]},
            "commNet_peak_vram_mib": res["train_commNet"]["peak_vram_mib"], "n_train": tc["n_train"], "n_test": tc["n_test"],
            "commNet_final_loss": {"train": tc["loss_train"][-1][1], "test": tc["loss_test"][-1][1]},
            "histNet_final_loss": {"train": th["loss_train"][-1][1], "test": th["loss_test"][-1][1]},
            "flight": m}, 4)
    metrics["notes"] = [
        "Losses are upstream's logged MSE with dropout on (its test pass never calls eval()), summed over the four command channels.",
        "per_point_* = distance from each flown point to the nearest point of the expert's path (the pipeline's tracking error).",
        "time_aligned_* = distance to where the expert's path is at the same moment (stricter: it also counts being early or late).",
        "One deploy flight per cohort, on the training course (circuit), method eval_single.",
        "p4_beta_wide: upstream kept the commNet checkpoint of epoch 50 (lowest in-loop error); epochs 51-300 did not improve the flight."]

    # training --------------------------------------------------------------------------------------------------
    old = json.load(open(HERE / "data" / "training.json")) if a.skip_coverage else None
    training = {"cohorts": {}}
    for c in COHORTS:
        res = json.load(open(STATE / c / "results.json"))
        tc = res["train_commNet"]["pilots"]["Maverick"]
        th = res["train_histNet"]["pilots"]["Maverick"]
        entry = {"label": LABEL[c],
                 "commNet_loss": {"train": r([v for _, v in tc["loss_train"]], 5), "test": r([v for _, v in tc["loss_test"]], 5)},
                 "histNet_loss": {"train": r([v for _, v in th["loss_train"]], 4), "test": r([v for _, v in th["loss_test"]], 4)}}
        if old:
            entry["coverage"] = old["cohorts"][c]["coverage"]
            entry["sample_rollouts"] = old["cohorts"][c]["sample_rollouts"]
        else:
            cov, sample = coverage_and_samples(c, tXUd, rng)
            entry["coverage"] = r(cov, 4)
            entry["sample_rollouts"] = sample
            print(c, "coverage", entry["coverage"]["percentiles_m"])
        training["cohorts"][c] = entry
    training["notes"] = ["coverage: distance of every training state to the expert's desired path at the same moment.",
                         f"sample_rollouts: up to {N_SAMPLE_ROLLOUTS} randomly chosen training rollouts per cohort (seed 0; all of them if fewer), "
                         "positions at 20 Hz in the three.js frame; t0 = where on the course (seconds) the rollout starts."]

    json.dump(flights, open(HERE / "data" / "flights.json", "w"), separators=(",", ":"))
    json.dump(training, open(HERE / "data" / "training.json", "w"), separators=(",", ":"))
    json.dump(metrics, open(HERE / "data" / "metrics.json", "w"), indent=1)
    json.dump(r(vids), open(HERE / "data" / "videos.json", "w"), indent=1)
    subprocess.run(["python3", str(HERE / "build_content.py")], check=True)
    for f in sorted((HERE / "data").glob("*.json")) + sorted((HERE / "video").glob("*")) + sorted((HERE / "img").glob("*")):
        print(f"{f.relative_to(HERE)}  {f.stat().st_size:,} B")


if __name__ == "__main__":
    main()
