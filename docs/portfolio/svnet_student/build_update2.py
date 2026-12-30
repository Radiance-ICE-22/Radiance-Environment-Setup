#!/usr/bin/env python3
"""Builds the data and videos of the 30 Dec update of the SV-Net portfolio page (BRIEF.md §8, PROMPT_30DEC.md).

Reads the flights of 21-25 Dec on intellisense08 and writes (text: update_30dec.json, written by hand):
  data/loop.json    the three-goal loop: course, objects, the clean flights of one student and of one student per leg,
                    and one row per evaluation flight (43 each)
  data/gain.json    the thrust gain measured in flight against histNet's estimate: the same 257 flights on six students
  data/hover.json   the whiteboard student before and after retraining: distance from the goal over time, flown 2.5 s past
                    the end (needs fly_past_end.py's two files), and the 43 standard flights of each
  data/offset.json  flights started 1, 1.5 and 2 m away from the training start
  video/w_*.mp4     onboard videos (+ posters), listed in videos.json

  source ~/Radiance/figs/figs_env.sh; cd ~/Radiance/Radiance-Environment-Setup
  CUDA_VISIBLE_DEVICES= python docs/portfolio/svnet_student/build_update2.py ~/Radiance/figs/portfolio_past_end
"""
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "figs"))
from fly_to import goal_passes  # noqa: E402
from build_bundle import FIGS, HERE, STATE, SV, desired_at, r, to_three
from build_update import EVAL_ORDER, course_json, waypoints

PAST = Path(sys.argv[1]).expanduser()
P = "Maverick_cn"


def dump(name, d):
    (HERE / "data" / name).write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n")
    print(name, f"{(HERE / 'data' / name).stat().st_size:,} B")


def video(src, name):
    dst = HERE / "video" / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-c", "copy", "-an", "-movflags", "+faststart", str(dst)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0.5", "-i", str(dst), "-frames:v", "1", "-q:v", "4",
                    str(dst.with_suffix(".jpg"))], check=True)
    n = int(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(dst)],
                           capture_output=True, text=True, check=True).stdout.strip())
    return {"src": f"video/{name}.mp4", "poster": f"video/{name}.jpg", "bytes": dst.stat().st_size, "frames": n, "seconds": n / 20,
            "from": str(Path(src).resolve().relative_to(FIGS))}


def evals(cohort, f="evals.json"):
    return json.loads((STATE / cohort / f).read_text())


def tag(course, m, suf, extra=""):
    return f"{course}__{m}{suf}" + ((("_" if suf else "__") + extra) if extra else "")


def rows(ev, course, extra=""):
    """[(method, seed, rollout row)] of the 43 standard flights."""
    out = []
    for m, seed, suf in EVAL_ORDER:
        for x in ev[tag(course, m, suf, extra)]["pilots"][P]["rollouts"]:
            out.append((m, seed, x))
    return out


def flights(cohort, course, extra=""):
    for m, _s, suf in EVAL_ORDER:
        yield from torch.load(SV / "cohorts" / cohort / "deployment_data/evals" / tag(course, m, suf, extra) / f"{P}.pt", map_location="cpu")


def med_worst(v):
    return {"median": round(st.median(v), 3), "worst": round(max(v), 3)}


def loop():
    run = json.loads((FIGS / ".fly_to/fly_loop3_legs/status.json").read_text())
    cj = course_json("fly_loop3")
    cart = np.array(run["goals"][1]["goal"]["approach"])
    out = {"instruction": run["instruction"][:1].upper() + run["instruction"][1:], "length_m": run["course_summary"]["length_m"], "duration_s": run["course_summary"]["duration_s"],
           "v_max_mps": run["course_summary"]["v_max"], "min_gap_m": run["course_summary"]["min_gap_m"], "pause_s": run["pause_s"],
           "waypoints": r(waypoints(cj)), "objects": [], "flights": {}, "evals": {}}
    for g in run["goals"]:
        q = g["goal"]
        lo, hi = to_three(np.array(q["extent"]["lo"])), to_three(np.array(q["extent"]["hi"]))
        out["objects"].append(r({"phrase": g["phrase"], "stop": bool(g["stop"]), "accept_score": round(q["accept_score"], 4),
                                 "three": to_three(np.array(q["position"])), "extent_three": {"lo": np.minimum(lo, hi), "hi": np.maximum(lo, hi)},
                                 "approach_three": to_three(np.array(q["approach"]))}))
    for key, cohort, vid in (("one_student", "fly_loop3", "w_loop_one"), ("per_leg", "fly_loop3_legs", "w_loop_legs")):
        d = SV / "cohorts" / cohort / "deployment_data/evals" / f"{cohort}__eval_single"
        f = torch.load(d / f"{P}.pt", map_location="cpu")[0]
        T, X, D = np.array(f["Tro"]), np.array(f["Xro"]), np.array(f["tXUd"])
        if key == "one_student":
            Q = desired_at(D, T)
            out["planned"] = r({"t": T, "three": to_three(Q[:, :3]), "speed_mps": np.linalg.norm(Q[:, 3:6], axis=1),
                                "dist_to_stop_m": np.linalg.norm(Q[:, :3] - cart, axis=1)})
        out["flights"][key] = r({"t": T, "three": to_three(X[:, :3]), "speed_mps": np.linalg.norm(X[:, 3:6], axis=1),
                                 "dist_to_stop_m": np.linalg.norm(X[:, :3] - cart, axis=1), "video": vid,
                                 "handover_t": [h["t"] for h in f.get("handovers", [])]})
        slow = []
        for g in flights(cohort, cohort):
            x, t = np.array(g["Xro"]), np.array(g["Tro"])
            near = np.linalg.norm(x[:, :3] - cart, axis=1) < 0.5
            slow.append(float((near & (np.linalg.norm(x[:, 3:6], axis=1) < 0.15)).sum() * (t[1] - t[0])))
        rr = rows(evals(cohort), cohort)
        out["evals"][key] = {"n": len(rr), "ok": sum(x["ok"] for *_a, x in rr), "end_m": med_worst([x["end_dist_m"] for *_a, x in rr]),
                             "end_within_0.5m": sum(x["end_dist_m"] < 0.5 for *_a, x in rr),
                             "path_max_m": med_worst([x["pp_max"] for *_a, x in rr]), "slow_at_stop_s_median": round(st.median(slow), 2),
                             "goals_within_0.5m": [g["within"] for g in goal_passes(FIGS, cohort, cohort, run["goals"])],
                             "flights": [r({"method": m, "seed": s, "ok": x["ok"], "end_m": x["end_dist_m"], "path_max_m": x["pp_max"], "slow_at_stop_s": q,
                                            **({"stop_held": x["stops_held"] == 1} if "stops_held" in x else {})})
                                         for (m, s, x), q in zip(rr, slow)]}
    rr = rows(evals("fly_loop3_legs", "evals_histnet_c.json"), "fly_loop3_legs")
    out["evals"]["per_leg_histnet_gain"] = {
        "n": len(rr), "ok": sum(x["ok"] for *_a, x in rr), "end_m": med_worst([x["end_dist_m"] for *_a, x in rr]),
        "end_within_0.5m": sum(x["end_dist_m"] < 0.5 for *_a, x in rr), "path_max_m": med_worst([x["pp_max"] for *_a, x in rr]),
        "flights": [r({"method": m, "seed": s, "ok": x["ok"], "end_m": x["end_dist_m"], "path_max_m": x["pp_max"], "stop_held": x["stops_held"] == 1}) for m, s, x in rr]}
    for k in ("per_leg", "per_leg_histnet_gain"):
        out["evals"][k]["stop_held"] = sum(f["stop_held"] for f in out["evals"][k]["flights"])
    out["notes"] = [
        "one_student and per_leg are scored by different marks, so 0/43 and 35/43 are not a like-for-like comparison: one_student is held to one clock for the whole "
        "course; per_leg restarts the clock at the handover and also needs the stop to be held. Compare goals reached, time at the stop and end distance.",
        "slow_at_stop_s = time within 0.5 m of the cart's approach point at under 0.15 m/s; the plan has ~1.9 s.",
        "goals_within_0.5m: helicopter, cart, tool chest, counted in order."]
    print({k: {q: v for q, v in e.items() if q != "flights"} for k, e in out["evals"].items()})
    return out


def gain():
    out, tot = [], [0, 0, 0, 0, 0]
    for label, co, c in (("Circuit", "p4_beta_wide", "circuit"), ("Cart", "p6_sem_cart", "sem_cart"), ("Whiteboard", "p6_sem_whiteboard", "sem_whiteboard"),
                         ("Tool box, 2.4 m hop", "p6_sem_tool_box", "sem_tool_box"),
                         ("Red tool chest, 8 m hop", "p6_sem_gate_red_tool_chest_6s", "sem_gate_red_tool_chest_6s"),
                         ("Red tool chest, denser early starts", "p6_gate_early", "sem_gate_red_tool_chest_6s")):
        ev, a, b = evals(co), [], []
        for m, _s, suf in EVAL_ORDER:
            old = ev.get(tag(c, m, suf), {}).get("pilots", {}).get(P)
            if old:                                      # the cart's seed-0 extreme flight was never flown with histNet's gain
                a += old["rollouts"]
                b += ev[tag(c, m, suf, "velc")]["pilots"][P]["rollouts"]
        assert len(a) == len(b) and all(abs(x["x0_offset_m"] - y["x0_offset_m"]) < 1e-3 for x, y in zip(a, b)), co
        e = {"course": label, "n": len(a), "ok_histnet": sum(x["ok"] for x in a), "ok_measured": sum(x["ok"] for x in b),
             "end_median_histnet_m": round(st.median(x["end_dist_m"] for x in a), 2), "end_median_measured_m": round(st.median(x["end_dist_m"] for x in b), 2),
             "end_histnet_m": r([x["end_dist_m"] for x in a]), "end_measured_m": r([x["end_dist_m"] for x in b])}
        g, lo = sum(y["ok"] and not x["ok"] for x, y in zip(a, b)), sum(x["ok"] and not y["ok"] for x, y in zip(a, b))
        tot = [p + q for p, q in zip(tot, (e["n"], e["ok_histnet"], e["ok_measured"], g, lo))]
        out.append(e)
        print({k: v for k, v in e.items() if not k.startswith("end_h") and not k.startswith("end_mea")})
    t = dict(zip(("n", "ok_histnet", "ok_measured", "gained", "lost"), tot))
    print(t)
    return {"students": out, "total": t, "note": "same students, frames and starts; only the thrust gain used in flight differs. The change in the pass count is within chance; the stops are closer on five of six."}


def hover():
    out = {}
    for key, cohort, course in (("old", "p6_sem_whiteboard", "sem_whiteboard"), ("new", "p6_whiteboard_hold", "sem_whiteboard_hold")):
        d = torch.load(PAST / f"{key}.pt", map_location="cpu")
        D = np.array(d["D"])
        goal, tf = D[-1, 1:4], D[-1, 0] - D[0, 0]
        nom = [x for x in d["rows"] if x["method"] == "eval_nominal"]
        grid = np.round(np.arange(-3.0, 2.5 + 1e-9, 0.05), 2)
        dist = np.array([np.interp(grid + tf, x["T"], np.linalg.norm(np.array(x["X"])[:, :3] - goal, axis=1)) for x in nom])
        rr = [x for *_a, x in rows(evals(cohort), course, "velc" if key == "old" else "")]
        i0, i1 = int(np.argmin(abs(grid))), len(grid) - 1
        out[key] = {"cohort": cohort, "course_s": r(tf, 2), "v_max_mps": r(np.linalg.norm(D[:, 4:7], axis=1).max(), 2),
                    "t_after_end_s": grid.tolist(), "dist_to_goal_m": r(dist), "median_m": r(np.median(dist, axis=0)),
                    "past_end": {"n": len(nom), "at_end": med_worst(dist[:, i0].tolist()), "at_2.5s": med_worst(dist[:, i1].tolist())},
                    "standard_43": {"ok": sum(x["ok"] for x in rr), "n": len(rr), "end_m": med_worst([x["end_dist_m"] for x in rr]),
                                    "end_within_0.5m": sum(x["end_dist_m"] < 0.5 for x in rr), "end_within_0.2m": sum(x["end_dist_m"] < 0.2 for x in rr),
                                    "path_max_m": med_worst([x["pp_max"] for x in rr]), "end_per_flight_m": r([x["end_dist_m"] for x in rr])},
                    "video": f"w_hover_{key}"}
        print(key, out[key]["course_s"], out[key]["v_max_mps"], out[key]["past_end"], {k: v for k, v in out[key]["standard_43"].items() if k != "end_per_flight_m"})
    return out


def offset():
    C = [("Circuit", "p4_beta_wide", "circuit"), ("Cart", "p6_sem_cart", "sem_cart"), ("Whiteboard", "p6_sem_whiteboard", "sem_whiteboard"),
         ("Tool box", "p6_sem_tool_box", "sem_tool_box"), ("Red tool chest, 8 m hop", "p6_gate_early", "sem_gate_red_tool_chest_6s")]
    out = []
    for off in (None, 1.0, 1.5, 2.0):
        row = {"start_offset_m": off or "≤ 0.35", "student": 0, "expert": 0, "n": 0, "by_course": {}}
        for label, co, c in C:
            pl = evals(co)[f"{c}__eval_nominal" + (f"__off{off}" if off else "")]["pilots"]
            hit = {k: sum(x["end_dist_m"] < 0.5 for x in v["rollouts"]) for k, v in pl.items()}
            row["student"] += hit[P]
            row["expert"] += next(v for k, v in hit.items() if k.startswith("Viper"))
            row["n"] += len(pl[P]["rollouts"])
            row["by_course"][label] = hit[P]
        out.append(row)
        print(row)
    return {"rows": out, "reached": "ends within 0.5 m of the goal", "note": "five courses, 10 flights each per distance, random horizontal direction, random drone frames; flown 21 Dec with histNet's "
            "thrust gain and the old whiteboard student. The training starts cover ±0.6 m. The expert's misses are lateness: it only tracks path points within 1 s of the clock."}


def main():
    dump("loop.json", loop())
    dump("gain.json", gain())
    dump("hover.json", hover())
    dump("offset.json", offset())
    ev = SV / "cohorts"
    vids = {"w_loop_one": video(ev / f"fly_loop3/deployment_data/evals/fly_loop3__eval_single/{P}_rgb.mp4", "w_loop_one"),
            "w_loop_legs": video(ev / f"fly_loop3_legs/deployment_data/evals/fly_loop3_legs__eval_single/{P}_rgb.mp4", "w_loop_legs"),
            "w_hover_old": video(PAST / "old.mp4", "w_hover_old"), "w_hover_new": video(PAST / "new.mp4", "w_hover_new")}
    f = HERE / "data/videos.json"
    allv = {k: v for k, v in json.loads(f.read_text()).items() if not k.startswith("w_")}
    allv.update(r(vids))
    f.write_text(json.dumps(allv, indent=1) + "\n")
    print({k: (v["frames"], v["seconds"], v["bytes"]) for k, v in vids.items()})


if __name__ == "__main__":
    main()
