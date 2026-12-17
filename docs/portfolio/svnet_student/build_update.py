#!/usr/bin/env python3
"""Builds the 17 Dec update of the SV-Net portfolio bundle (BRIEF.md §7, PROMPT_17DEC.md).

Reads the eval flights of the robustness and Phase 6 work (14–17 Dec) on intellisense08 and writes:
  data/courses.json       the five courses the students fly (circuit + four semantic courses): phrase, object, goal,
                          waypoints, expert path and the clean flight of expert / Maverick_cn / Maverick_cnd, 20 Hz,
                          in the backroom point cloud's three.js frame
  data/robustness.json    every evaluation (single, 10 nominal, 10 challenged, 1 extreme; seeds 0 and 1) per course
                          and pilot: success, medians, worst, and one row per flight (frame c, ok, errors)
  data/frame.json         sem_cart, 10 nominal frames: height over time for Maverick / Maverick_c / Maverick_cn
                          (the "overpowered frames climb away" chart) and histNet's c estimate quality
  video/u_*.mp4, *.jpg    onboard videos of those flights (re-muxed, faststart), posters
  img/courses_sheet.jpg   six onboard frames of each course's Maverick_cnd clean flight, one row per course

  source ~/Radiance/figs/figs_env.sh && cd ~/Radiance/Radiance-Environment-Setup
  CUDA_VISIBLE_DEVICES= python docs/portfolio/svnet_student/build_update.py     # CPU, ~1 min

Every number is computed here from the eval files, or quoted from docs/GALLEY_UI.md §6 (marked "quoted").
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from build_bundle import HERE, SV, STATE, r, to_three, desired_at

EVALS = "deployment_data/evals"

COURSES = [  # name, cohort, expert key in evals.json, label
    ("circuit", "p4_beta_wide", "Viper", "Circuit (hand-made loop)"),
    ("sem_cart", "p6_sem_cart", "Viper", "“cart”"),
    ("sem_whiteboard", "p6_sem_whiteboard", "Viper", "“whiteboard”"),
    ("sem_tool_box", "p6_sem_tool_box", "Viper_fixed", "“tool box” (2.4 m hop)"),
    ("sem_gate_red_tool_chest_6s", "p6_sem_gate_red_tool_chest_6s", "Viper_fixed", "“red tool chest” (8 m hop)"),
]
PILOT_LABEL = {
    "expert": "Expert (MPC)",
    "Maverick": "Student v1 (predicts mass and thrust)",
    "Maverick_c": "Student v2 (predicts c)",
    "Maverick_cn": "Student v3 (thrust × c)",
    "Maverick_cnd": "Student v4 (+ its own flights)",
}
EVAL_ORDER = [("eval_single", 0, ""), ("eval_nominal", 0, ""), ("eval_challenged", 0, ""), ("eval_extreme", 0, ""),
              ("eval_nominal", 1, "__seed1_s1"), ("eval_challenged", 1, "__seed1_s1"), ("eval_extreme", 1, "__seed1_s1")]
STUDENTS = ["Maverick", "Maverick_c", "Maverick_cn", "Maverick_cnd"]


def remux(src, name):
    out = HERE / "video"
    dst = out / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-c", "copy", "-an", "-movflags", "+faststart",
                    str(dst)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0.5", "-i", str(dst), "-frames:v", "1", "-q:v", "4",
                    str(out / f"{name}.jpg")], check=True)
    n = int(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(dst)],
                           capture_output=True, text=True).stdout.strip())
    return {"src": f"video/{name}.mp4", "poster": f"video/{name}.jpg", "bytes": dst.stat().st_size, "frames": n,
            "seconds": n / 20, "from": str(Path(src).relative_to(SV))}


def course_json(name):
    return json.load(open(SV / "configs" / "courses" / f"{name}.json"))


def waypoints(course):
    out = []
    for k, v in course["waypoints"]["keyframes"].items():
        p = [v["fo"][i][0] for i in range(3)]
        if None not in p:
            out.append({"id": k, "t": v["t"], "three": to_three(np.array(p)).tolist()})
    return out


def flight(T, X, tXUd):
    D = desired_at(tXUd, T)
    e = np.linalg.norm(X[:, :3] - D[:, :3], axis=1)
    return {"three": r(to_three(X[:, :3]), 3), "err_m": r(e, 3), "height_m": r(-X[:, 2], 3),
            "speed_mps": r(np.linalg.norm(X[:, 3:6], axis=1), 3)}


def summary(s):
    return r({"ok": s["success"], "n": s["rollouts"], "per_point_median_m": s["pp_mean"]["median"],
              "per_point_worst_m": s["pp_max"]["worst"], "time_aligned_worst_m": s["ta_max"]["worst"],
              "end_median_m": s["end_dist_m"]["median"], "end_worst_m": s["end_dist_m"]["worst"]})


def main():
    (HERE / "video").mkdir(exist_ok=True)
    (HERE / "img").mkdir(exist_ok=True)
    vids = {}
    courses_out, robust = [], {"courses": {}}

    for name, cohort, ekey, label in COURSES:
        cj = course_json(name)
        ev = json.load(open(STATE / cohort / "evals.json"))
        d = SV / "cohorts" / cohort / EVALS / f"{name}__eval_single"
        ex = torch.load(d / "expert.pt", map_location="cpu")[0]
        T, X, tXUd = ex["Tro"], ex["Xro"], ex["tXUd"]
        Dd = desired_at(tXUd, T)
        sg = cj.get("semantic_goal")
        entry = {"course": name, "cohort": cohort, "label": label, "expert": ekey,
                 "query": sg["query"] if sg else None,
                 "object": ({"three": r(to_three(np.array(sg["position"])), 3),
                             "extent_three": {"lo": r(to_three(np.array(sg["extent"]["lo"])), 3),
                                              "hi": r(to_three(np.array(sg["extent"]["hi"])), 3)},
                             "approach_three": r(to_three(np.array(sg["approach"])), 3)} if sg else None),
                 "duration_s": r(float(tXUd[-1, 0] - tXUd[0, 0]), 2),
                 "path_length_m": r(float(np.linalg.norm(np.diff(Dd[:, :3], axis=0), axis=1).sum()), 2),
                 "mean_speed_mps": r(float(np.linalg.norm(Dd[:, 3:6], axis=1).mean()), 2),
                 "max_speed_mps": r(float(np.linalg.norm(Dd[:, 3:6], axis=1).max()), 2),
                 "t": r(T, 2), "desired_three": r(to_three(Dd[:, :3]), 3), "waypoints": r(waypoints(cj), 3),
                 "flights": {"expert": flight(T, X, tXUd)}, "videos": {}}
        vids[f"u_{name}_expert"] = remux(d / "expert_rgb.mp4", f"u_{name}_expert")
        entry["videos"]["expert"] = f"u_{name}_expert"
        for p in ["Maverick_cn", "Maverick_cnd"]:
            tr = torch.load(d / f"{p}.pt", map_location="cpu")[0]
            entry["flights"][p] = flight(tr["Tro"], tr["Xro"], tr["tXUd"])
            entry["flights"][p]["summary"] = summary(ev[f"{name}__eval_single"]["pilots"][p]["summary"])
            vids[f"u_{name}_{p}"] = remux(d / f"{p}_rgb.mp4", f"u_{name}_{p}")
            entry["videos"][p] = f"u_{name}_{p}"
        courses_out.append(entry)

        # robustness: every eval at c_hat_scale 1 ------------------------------------------------------------------
        rc = {"label": label, "evals": []}
        for meth, seed, suf in EVAL_ORDER:
            tag = f"{name}__{meth}{suf}"
            if tag not in ev:
                continue
            row = {"method": meth, "seed": seed, "pilots": {}}
            for p, x in ev[tag]["pilots"].items():
                key = "expert" if p == ekey else p
                if key != "expert" and key not in STUDENTS:
                    continue
                flights = torch.load(SV / "cohorts" / cohort / EVALS / tag / f"{'expert' if key == 'expert' else p}.pt",
                                     map_location="cpu")
                per = []
                for fr, ro in zip(flights, x["rollouts"]):
                    per.append(r({"c": float(fr["params"][2]), "ok": ro["ok"], "per_point_max_m": ro["pp_max"],
                                  "time_aligned_max_m": ro["ta_max"], "end_m": ro["end_dist_m"],
                                  "max_height_m": -float(fr["Xro"][:, 2].min())}))
                row["pilots"][key] = {**summary(x["summary"]), "flights": per}
            rc["evals"].append(row)
        tot = {}
        for row in rc["evals"]:
            for p, s in row["pilots"].items():
                t = tot.setdefault(p, [0, 0])
                t[0] += s["ok"]
                t[1] += s["n"]
        rc["totals"] = {p: {"ok": v[0], "n": v[1]} for p, v in tot.items()}
        robust["courses"][name] = rc

    # the circuit student off its course (14 Dec) ----------------------------------------------------------------
    ev = json.load(open(STATE / "p4_beta_wide" / "evals.json"))
    robust["off_course"] = {c: {"expert": summary(ev[f"{c}__eval_single"]["pilots"]["Viper"]["summary"]),
                                "Maverick": summary(ev[f"{c}__eval_single"]["pilots"]["Maverick"]["summary"])}
                            for c in ["backroom_loop", "traverse", "sem_cart"]}
    robust["methods"] = {
        "eval_single": "one flight from the course start, nominal frame, no noise",
        "eval_nominal": "10 flights: starts within ±0.2 m / ±0.2 m/s / ±0.1 attitude, frame mass and thrust drawn at random "
                        "(c = 4·kt/m from about 14 to 50), no noise",
        "eval_challenged": "10 flights: starts twice as far off (±0.4), the same random frames, sensor noise with "
                           "3 m standard deviation on x and y position",
        "eval_extreme": "1 flight: challenged starts, 5–10× more sensor noise on height, velocity and attitude, plus "
                        "noise in the dynamics model",
    }
    robust["success_rule"] = "ok = never more than 1 m from where the expert's path is at that moment, and ends within 0.5 m of the goal"
    robust["pilots"] = PILOT_LABEL
    robust["notes"] = [
        "Seeds 0 and 1 give different starts and frames; the same seed gives the same frames to every pilot.",
        "The expert MPC uses the noisy x/y position, so it diverges under 3 m noise; the students use no x/y position "
        "(image, height, velocity, attitude) and keep flying.",
        "sem_cart seed 0 extreme has no Maverick_cn flight (that run was only made for Maverick_cnd).",
        "Expert = Viper (re-times the course) on circuit, sem_cart and sem_whiteboard; Viper_fixed (keeps the course's "
        "times) on sem_tool_box and the gate, where re-timing gave a 7.4 m/s dash the MPC could not fly.",
    ]

    # frame chart: sem_cart nominal, seed 0 ---------------------------------------------------------------------------
    d = SV / "cohorts" / "p6_sem_cart" / EVALS / "sem_cart__eval_nominal"
    ev = json.load(open(STATE / "p6_sem_cart" / "evals.json"))
    ex = torch.load(d / "expert.pt", map_location="cpu")
    frame = {"course": "sem_cart", "method": "eval_nominal", "seed": 0,
             "desired_height_m": r(-desired_at(ex[0]["tXUd"], ex[0]["Tro"])[:, 2], 3), "t": r(ex[0]["Tro"], 2),
             "frames": [r({"c": float(f["params"][2]), "mass_kg": float(f["params"][0]),
                           "thrust_coeff": float(f["params"][1])}) for f in ex],
             "pilots": {}}
    for p in ["Maverick", "Maverick_c", "Maverick_cn", "Maverick_cnd"]:
        fl = torch.load(d / f"{p}.pt", map_location="cpu")
        frame["pilots"][p] = {"label": PILOT_LABEL[p], "summary": summary(ev["sem_cart__eval_nominal"]["pilots"][p]["summary"]),
                              "height_m": [r(-f["Xro"][:, 2], 3) for f in fl],
                              "ok": [ro["ok"] for ro in ev["sem_cart__eval_nominal"]["pilots"][p]["rollouts"]]}
    frame["histnet_r2"] = {"quoted": "GALLEY_UI.md §6, 15 Dec", "Maverick": {"m": 0.43, "kt": 0.19}, "Maverick_c": {"c": 0.91}}
    frame["c_hat_over_c"] = {"quoted": "GALLEY_UI.md §6, 16 Dec; held-out student-flown histories on sem_cart",
                             "Maverick_cn": 0.983, "Maverick_cnd": 1.003}
    frame["why"] = ("With body-rate commands the motion depends only on c = 4·kt/m (thrust gain per kg), so mass and "
                    "thrust coefficient apart can't be read from the history. The expert's thrust command is about −g/c, "
                    "a division commNet couldn't learn; v3 learns thrust × c and the flight divides by histNet's estimate.")
    for nm, p in [("u_frame_maverick", "Maverick"), ("u_frame_maverick_c", "Maverick_c"), ("u_frame_maverick_cn", "Maverick_cn")]:
        vids[nm] = remux(d / f"{p}_rgb.mp4", nm)
    frame["videos"] = {"Maverick": "u_frame_maverick", "Maverick_c": "u_frame_maverick_c", "Maverick_cn": "u_frame_maverick_cn",
                       "note": "flight 0 of the 10 (c 31.6): v1 and v2 climb away above the course, v3 holds it"}

    # robustness videos: circuit under 3 m position noise -------------------------------------------------------------
    d = SV / "cohorts" / "p4_beta_wide" / EVALS / "circuit__eval_challenged"
    vids["u_noise_expert"] = remux(d / "expert_rgb.mp4", "u_noise_expert")
    vids["u_noise_student"] = remux(d / "Maverick_cnd_rgb.mp4", "u_noise_student")
    robust["videos"] = {"expert": "u_noise_expert", "Maverick_cnd": "u_noise_student",
                        "note": "circuit, eval_challenged flight 0: the expert diverges, the student flies the circuit"}

    # contact sheet ---------------------------------------------------------------------------------------------------
    font = subprocess.run(["fc-match", "-f", "%{file}", "DejaVu Sans:bold"], capture_output=True, text=True).stdout.strip()
    rows = []
    for c in courses_out:
        v = vids[c["videos"]["Maverick_cnd"]]
        every = max(1, (v["frames"] - 1) // 5)
        t = HERE / "img" / f"_row_{c['course']}.jpg"
        txt = c["label"].replace(":", "\\:").replace("'", "")
        vf = (f"select='not(mod(n\\,{every}))',scale=320:-1,tile=6x1,"
              f"drawtext=fontfile={font}:text='{txt}':x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(HERE / v["src"]), "-vf", vf, "-frames:v", "1", "-q:v", "3",
                        str(t)], check=True)
        rows.append(t)
    args = ["ffmpeg", "-v", "error", "-y"]
    for t in rows:
        args += ["-i", str(t)]
    args += ["-filter_complex", f"vstack={len(rows)}", "-q:v", "3", str(HERE / "img" / "courses_sheet.jpg")]
    subprocess.run(args, check=True)
    for t in rows:
        t.unlink()

    json.dump({"frames": {"three": "the backroom point cloud's three.js frame (y up), as flights.json"},
               "dt_s": 0.05, "courses": courses_out}, open(HERE / "data" / "courses.json", "w"), separators=(",", ":"))
    json.dump(robust, open(HERE / "data" / "robustness.json", "w"), separators=(",", ":"))
    json.dump(frame, open(HERE / "data" / "frame.json", "w"), separators=(",", ":"))
    allv = json.load(open(HERE / "data" / "videos.json"))
    allv = {k: v for k, v in allv.items() if not k.startswith("u_")}
    allv.update(r(vids))
    json.dump(allv, open(HERE / "data" / "videos.json", "w"), indent=1)
    for k, rc in robust["courses"].items():
        print(k, rc["totals"])
    for f in ["data/courses.json", "data/robustness.json", "data/frame.json", "img/courses_sheet.jpg"]:
        print(f, f"{(HERE / f).stat().st_size:,} B")
    print("videos", len(vids), f"{sum(v['bytes'] for v in vids.values()):,} B")


if __name__ == "__main__":
    main()
