#!/usr/bin/env python3
"""
fly_to.py — Phase 6 end to end: an instruction in words → a semantic goal → a course → a trained SV-Net
student → its evaluation flights.

    source <prefix>/figs_env.sh
    ./fly_to.py --scene backroom "fly to the red tool chest"
    ./fly_to.py --scene backroom "go to the whiteboard" --stop-after course     # CPU only: goal + course
    ./fly_to.py --list                                                         # every run and its stage

Stages (each resumes: re-running the same instruction picks up where it stopped):

  parse   rule-based: drop the command words ("fly to the", "go near", "please", ...) and keep the object
          phrase ("fly to the red tool chest" → "red tool chest"). Rule-based by choice (Suhan, 18 Dec).
  query   semantic_query.py with the default query (per-query-scale CLIP lift + OWLv2 goal check, on the CPU).
          A rejected goal ends the run: the object is not in the scene, so there is nothing to fly to.
  course  two keyframes at rest, as Galley's splat editor writes them (Send to course → New course): from
          where the capture started (inside the waypoint box) to the approach point, facing the object,
          duration max(3 s, distance / 0.8 m/s). semantic_goal is stored in the course. Checked with
          course_tools.py preview (input limits, clearance). Written to SousVide/configs/courses/ and
          mirrored into figs/sousvide_overlay/.
  train   svnet_pipeline.py with the default student recipe (Maverick_cn on data_beta_wide, 100 commNet
          epochs) and the expert Viper_fixed (it keeps the course's times; Viper's re-timing broke short
          hops, GALLEY_UI.md §6, 17 Dec). Cohort fly_<phrase>. GPU, ~2-3.5 h, 15-60 GB.
  eval    svnet_eval.py: the 43 flights of Phase 6 (clean; nominal, challenged, extreme on seeds 0 and 1).

State: <project root>/.fly_to/<name>/status.json (Galley's Fly to page reads it).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figs_pipeline import fail, info, ok, resolve_project_root, section, warn  # noqa: E402

STAGES = ["parse", "query", "course", "train", "eval"]
MARK = "GALLEY_JSON "
SPEED = 0.8                       # m/s, as Galley's courseToGoal
MIN_T = 3.0
GOOD_GAP = 0.15                   # m: the semantic query's min gap; below it a via point is searched
VIA_Z = (-0.7, -1.0, -1.3, -1.6)  # via heights (course z, down): 0.7-1.6 m above the floor
MIN_HOP = 2.0                     # m: auto start falls back to the farthest capture position below this
EXPERT = "Viper_fixed"
PILOT = "Maverick_cn"
EVALS = [(0, "eval_single"), (0, "eval_nominal"), (0, "eval_challenged"), (0, "eval_extreme"),
         (1, "eval_nominal"), (1, "eval_challenged"), (1, "eval_extreme")]

# ── parse ────────────────────────────────────────────────────────────────────────
_POLITE = r"(?:please|kindly|now|then|ok|okay|hey drone)"
_VERB = (r"(?:fly|go|move|head|navigate|travel|steer|take (?:me|us|it)|get|bring (?:me|us|it|the drone)|"
         r"approach|find|reach|visit|land|hover|stop|show me|look at|face)")
_PREP = (r"(?:over to|up to|down to|across to|on to|onto|into|to|towards|toward|near|nearby|next to|beside|by|"
         r"close to|in front of|in the direction of|at|for|over|up|down)")
_DET = r"(?:the|a|an|that|this|those|these|some|my|our)"
_TAIL = (r"(?:please|now|and (?:stop|land|hover|wait|stay)(?: there)?|and stay there|then stop|"
         r"(?:and )?(?:stop|land|hover) (?:there|in front of it|near it)|over there|there|thanks|thank you)")


def parse(instruction: str) -> str:
    """The object phrase of an instruction: command words, prepositions, articles and politeness dropped.
    Returns "" when nothing is left."""
    s = instruction.lower().strip()
    s = re.sub(r"[\"“”‘’'`]", "", s)
    s = re.sub(r"[.!?,;:]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    pat = [rf"^{_POLITE}\b\s*", rf"^(?:can|could|would|will) you\s+", rf"^{_VERB}\b\s*", rf"^{_PREP}\b\s*",
           rf"^{_DET}\b\s*", rf"\s*\b{_TAIL}$", rf"\s*\b{_POLITE}$"]
    for _ in range(4):                     # "please fly over to the ..." needs several passes
        before = s
        for p in pat:
            s = re.sub(p, "", s).strip()
        if s == before:
            break
    return s


def slug(phrase: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", phrase.lower())).strip("_")[:40]


# ── course ───────────────────────────────────────────────────────────────────────
def _r(v, d=3):
    return round(float(v), d)


def course_to_goal(start, approach, centroid, wbox, speed=SPEED, min_t=MIN_T):
    """Galley's courseToGoal (ui/frontend/src/course/model.ts) in Python: start clamped into the waypoint box,
    at rest at both ends, facing the approach point at the start and the object at the end."""
    s = clamp(start, wbox)
    yaw_to = lambda p, q: math.atan2(q[1] - p[1], q[0] - p[0])          # noqa: E731
    wrap = lambda a: math.atan2(math.sin(a), math.cos(a))               # noqa: E731
    y0 = yaw_to(s, approach)
    y1 = y0 + wrap(yaw_to(approach, centroid) - y0)
    dist = math.dist(s, approach)
    rest = lambda p, yaw: [[_r(p[0]), 0.0], [_r(p[1]), 0.0], [_r(p[2]), 0.0], [_r(yaw), 0.0]]  # noqa: E731
    t = round(max(min_t, dist / speed), 2)
    return {"waypoints": {"Nco": 6, "keyframes": {
        "start": {"t": 0.0, "fo": rest(s, y0)},
        "goal": {"t": t, "fo": rest(approach, y1)}}}, "forces": None}, dist, t


def clamp(p, wbox):
    if not wbox:
        return list(p)
    return [min(max(v, wbox["lo"][a]), wbox["hi"][a]) if wbox["lo"][a] <= wbox["hi"][a] else v
            for a, v in enumerate(p)]


def pick_start(mode: str, geo: dict, approach, min_hop: float = MIN_HOP):
    """The course start: the capture start, the capture-path point farthest from the approach point, or x,y,z.
    Points are clamped into the waypoint box (as course_to_goal does)."""
    wbox, path = geo.get("waypoint_box"), geo["camera_path"]
    cap = clamp(path[0], wbox)
    if mode not in ("auto", "capture", "far"):
        xyz = [float(v) for v in mode.split(",")]
        if len(xyz) != 3:
            raise ValueError("--start x,y,z needs three numbers")
        return xyz, "given"
    if mode == "capture" or (mode == "auto" and math.dist(cap, approach) >= min_hop):
        return cap, f"capture start, {math.dist(cap, approach):.2f} m from the approach point"
    far = max((clamp(p, wbox) for p in path), key=lambda p: math.dist(p, approach))
    return far, (f"capture-path point farthest from the approach point ({math.dist(far, approach):.2f} m"
                 + (f"; the capture start is only {math.dist(cap, approach):.2f} m away)" if mode == "auto" else ")"))


def course_via(start, via, approach, centroid, speed=SPEED, min_t=MIN_T):
    """Three keyframes: at rest at start and approach, passing through via (position and yaw only, derivatives
    free, as Galley's pass-through keyframes), timed by segment length."""
    yaw_to = lambda p, q: math.atan2(q[1] - p[1], q[0] - p[0])          # noqa: E731
    wrap = lambda a: math.atan2(math.sin(a), math.cos(a))               # noqa: E731
    y0 = yaw_to(start, via)
    y1 = y0 + wrap(yaw_to(via, approach) - y0)
    y2 = y1 + wrap(yaw_to(approach, centroid) - y1)
    d1, d2 = math.dist(start, via), math.dist(via, approach)
    T = round(max(min_t, (d1 + d2) / speed), 2)
    rest = lambda p, yaw: [[_r(p[0]), 0.0], [_r(p[1]), 0.0], [_r(p[2]), 0.0], [_r(yaw), 0.0]]  # noqa: E731
    return {"waypoints": {"Nco": 6, "keyframes": {
        "start": {"t": 0.0, "fo": rest(start, y0)},
        "via": {"t": round(T * d1 / (d1 + d2), 2), "fo": [[_r(via[0]), None, None, None], [_r(via[1]), None, None, None],
                                                          [_r(via[2]), None, None, None], [_r(y1), None, None, None]]},
        "goal": {"t": T, "fo": rest(approach, y2)}}}, "forces": None}, d1 + d2, T


def route(start, approach, centroid, wbox, check, speed=SPEED):
    """The straight course if its clearance is at least GOOD_GAP, else the one-via-point course with the most
    clearance (via on the segment at 1/3, 1/2, 2/3, moved sideways and to four heights, kept in the waypoint box).
    check(course) -> min gap (m). Returns (course, length, duration, min_gap, n_tried)."""
    best = course_to_goal(start, approach, centroid, wbox, speed)
    best_gap = check(best[0])
    if best_gap is not None and best_gap >= GOOD_GAP:
        return (*best, best_gap, 1)
    dx, dy = approach[0] - start[0], approach[1] - start[1]
    n = math.hypot(dx, dy) or 1.0
    side = (-dy / n, dx / n)
    tried = 1
    for f in (0.5, 1 / 3, 2 / 3):
        mid = [start[i] + f * (approach[i] - start[i]) for i in range(3)]
        for off in (0.0, -0.5, 0.5, -1.0, 1.0):
            for z in VIA_Z:
                via = clamp([mid[0] + off * side[0], mid[1] + off * side[1], z], wbox)
                c = course_via(start, via, approach, centroid, speed)
                g = check(c[0])
                tried += 1
                if g is not None and (best_gap is None or g > best_gap + 1e-3):
                    best, best_gap = c, g
    return (*best, best_gap, tried)


# ── helpers ──────────────────────────────────────────────────────────────────────
class Run:
    def __init__(self, root: Path, name: str):
        self.root, self.name = root, name
        self.dir = root / ".fly_to" / name
        self.path = self.dir / "status.json"
        self.st = json.loads(self.path.read_text()) if self.path.exists() else {}

    def save(self, **kw):
        before = (self.st.get("stage"), self.st.get("state"))
        self.st.update(kw, updated=datetime.now().isoformat(timespec="seconds"))
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.st, indent=2) + "\n")
        os.replace(tmp, self.path)
        if (self.st.get("stage"), self.st.get("state")) == before:
            return
        print(MARK + json.dumps({"fly_to": self.name, "stage": self.st.get("stage"),
                                 "state": self.st.get("state")}), flush=True)


def _json_line(out: str) -> dict:
    for line in reversed(out.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    raise RuntimeError("no GALLEY_JSON line in the output")


def _call(argv, **kw):
    """Run a child with its output streamed to ours (Galley's log); raise on failure."""
    info("$ " + " ".join(str(a) for a in argv))
    rc = subprocess.call([str(a) for a in argv], **kw)
    if rc:
        raise RuntimeError(f"{Path(argv[1]).name} exited with {rc}")


def _evals(root: Path, cohort: str) -> dict:
    p = root / ".svnet_pipeline_state" / cohort / "evals.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def eval_tag(course, seed, method):
    return f"{course}__{method}" + ("__seed1_s1" if seed == 1 else "")


def summarise(root: Path, cohort: str, course: str) -> dict:
    ev = _evals(root, cohort)
    pilots = {}
    for seed, m in EVALS:
        for p, v in ev.get(eval_tag(course, seed, m), {}).get("pilots", {}).items():
            rs = v.get("rollouts", [])
            d = pilots.setdefault(p, {"ok": 0, "n": 0, "by_eval": {}, "end_m": []})
            d["ok"] += sum(bool(r.get("ok")) for r in rs)
            d["n"] += len(rs)
            d["by_eval"][f"{m} s{seed}"] = f"{sum(bool(r.get('ok')) for r in rs)}/{len(rs)}"
            d["end_m"] += [r.get("end_dist_m") for r in rs if r.get("end_dist_m") is not None]
    for d in pilots.values():
        e = sorted(d.pop("end_m"))
        d["median_end_m"] = round(e[len(e) // 2], 3) if e else None
    return pilots


# ── stages ───────────────────────────────────────────────────────────────────────
def run_query(a, run: Run, root: Path):
    out = subprocess.run([sys.executable, str(HERE / "semantic_query.py"), "--scene", a.scene, "--project-root",
                          str(root), "--json", "--standoff", str(a.standoff), run.st["phrase"]],
                         capture_output=True, text=True)
    sys.stdout.write("\n".join(x for x in out.stdout.splitlines() if not x.startswith(MARK))[-4000:] + "\n")
    if out.returncode:
        sys.stdout.write(out.stderr[-4000:])
        raise RuntimeError(f"semantic_query.py exited with {out.returncode}")
    res = _json_line(out.stdout)["results"][0]
    cands = res.get("candidates") or []
    accepted = bool(cands) and res.get("accepted", True)
    top = cands[0] if cands else None
    goal = None
    if top:
        goal = {"label": run.st["phrase"], "query": run.st["phrase"], "backend": "lift",
                "position": top["centroid"], "score": top["score"], "approach": top["approach"],
                "extent": {"lo": top["box"]["lo"], "hi": top["box"]["hi"]}, "gap": top.get("gap"),
                "gap_ok": top.get("gap_ok"), "owl": top.get("owl"),
                "accept_score": (res.get("verify") or {}).get("accept_score"),
                "n_candidates": len(cands), "ambiguous": res.get("ambiguous")}
    return accepted, goal, res


def scene_geometry(root: Path, scene: str) -> dict:
    out = subprocess.run([sys.executable, str(HERE / "course_tools.py"), "geometry", "--project-root", str(root),
                          "--scene", scene, "--max-points", "1"], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError("course_tools.py geometry failed: " + out.stderr[-2000:])
    return _json_line(out.stdout)


def preview(root: Path, course: dict, scene: str) -> dict:
    out = subprocess.run([sys.executable, str(HERE / "course_tools.py"), "preview", "--project-root", str(root),
                          "--scene", scene, "--pilot", EXPERT, "--frame", "carl", "--mode", "fixed",
                          "--body-radius", "0.19", "--clearance", "0.15"],
                         input=json.dumps(course), capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError("course_tools.py preview failed: " + out.stderr[-2000:])
    return _json_line(out.stdout)


def write_course(root: Path, repo_overlay: Path, name: str, course: dict):
    for d in (root / "SousVide" / "configs" / "courses", repo_overlay / "configs" / "courses"):
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.json").write_text(json.dumps(course, indent=4) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instruction", nargs="?", help='e.g. "fly to the red tool chest"')
    ap.add_argument("--scene", default="backroom")
    ap.add_argument("--project-root")
    ap.add_argument("--name", help="run, course and cohort name (default fly_<phrase>)")
    ap.add_argument("--standoff", type=float, default=1.0, help="approach distance from the object (m)")
    ap.add_argument("--speed", type=float, default=SPEED, help="course speed for the duration (m/s)")
    ap.add_argument("--start", default="auto",
                    help="where the course starts: auto (the capture start, or the capture-path point farthest from "
                         "the approach point when the capture start is closer than --min-hop), capture, far, or x,y,z "
                         "(course frame)")
    ap.add_argument("--min-hop", type=float, default=MIN_HOP, help="auto start: shortest hop from the capture start (m)")
    ap.add_argument("--stop-after", choices=STAGES)
    ap.add_argument("--redo", choices=["query", "course"], help="re-run this stage (and the course) even if done")
    ap.add_argument("--force", action="store_true", help="fly even if the preview finds the path too close to "
                                                         "the scenery or over the input limits")
    ap.add_argument("--list", action="store_true", help="print every run and exit")
    a = ap.parse_args(argv)
    root = resolve_project_root(a.project_root).resolve()

    if a.list:
        for p in sorted((root / ".fly_to").glob("*/status.json")):
            st = json.loads(p.read_text())
            print(f"{p.parent.name:32s} {st.get('stage', '?'):7s} {st.get('state', '?'):9s} {st.get('instruction')}")
        return 0
    if not a.instruction:
        ap.error("give an instruction, or --list")

    phrase = parse(a.instruction)
    if not phrase:
        fail(f"no object in {a.instruction!r}: say what to fly to, e.g. \"fly to the whiteboard\"")
        return 2
    name = a.name or f"fly_{slug(phrase)}"
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$", name):
        fail(f"invalid name {name!r}")
        return 2
    run = Run(root, name)
    if run.st.get("phrase") not in (None, phrase):
        fail(f"{name} already exists for {run.st['phrase']!r}: pass --name")
        return 2
    stop = STAGES.index(a.stop_after) if a.stop_after else len(STAGES) - 1
    section(f"Fly to — {a.instruction!r} in {a.scene}")
    run.save(instruction=a.instruction, phrase=phrase, scene=a.scene, name=name, cohort=name, course=name,
             stage="parse", state="running", error=None, started=run.st.get("started") or
             datetime.now().isoformat(timespec="seconds"))
    ok(f"parse: {a.instruction!r} → object {phrase!r}  (run {name})")
    if stop == 0:
        run.save(state="stopped")
        return 0

    try:
        # query ------------------------------------------------------------------------------------------
        if a.redo == "query" or not run.st.get("goal_checked"):
            section("query: the default semantic query (CPU)")
            run.save(stage="query")
            t0 = time.time()
            accepted, goal, res = run_query(a, run, root)
            run.save(goal=goal, accepted=accepted, goal_checked=True, query_s=round(time.time() - t0, 1),
                     course_file=None)
            if not accepted:
                why = "no candidate" if not goal else (f"the goal check rejected the top candidate "
                                                       f"(score {goal.get('accept_score')} < 0.072)")
                warn(f"{phrase!r} is not in {a.scene}: {why}. Nothing to fly to.")
                run.save(state="not_found")
                return 3
            ok(f"goal: {phrase!r} at {goal['position']}, approach {goal['approach']} "
               f"(goal check {goal.get('accept_score')}, gap {goal.get('gap')} m)")
        elif not run.st.get("accepted"):
            warn(f"{phrase!r} was not found in {a.scene} (use --redo query to ask again)")
            return 3
        if stop == 1:
            run.save(state="stopped")
            return 0

        # course -----------------------------------------------------------------------------------------
        if a.redo or not run.st.get("course_file"):
            section("course: capture start → approach point")
            run.save(stage="course")
            geo = scene_geometry(root, a.scene)
            goal = run.st["goal"]
            start, why = pick_start(a.start, geo, goal["approach"], a.min_hop)
            info(f"start {start}: {why}")
            def gap(c):
                return (preview(root, c, a.scene).get("clearance") or {}).get("min")
            course, dist, t, g, tried = route(start, goal["approach"], goal["position"], geo.get("waypoint_box"),
                                              gap, a.speed)
            info(f"route: {'straight' if 'via' not in course['waypoints']['keyframes'] else 'one via point'}, "
                 f"min gap {g} m ({tried} course(s) checked)")
            course["semantic_goal"] = {k: goal[k] for k in ("label", "position", "query", "backend", "score",
                                                             "extent", "approach")}
            course["semantic_goal"]["instruction"] = a.instruction
            pv = preview(root, course, a.scene)
            clr = pv.get("clearance") or {}
            problems = []
            if pv.get("inputs", {}).get("violations"):
                problems.append(f"over the expert's input limits: {pv['inputs']['violations']}")
            if clr.get("min") is not None and clr["min"] < 0:
                problems.append(f"the drone's 0.19 m sphere meets the scenery ({clr['min']} m) at t = "
                                f"{clr.get('at_t')} s, {clr.get('at_pos')}")
            elif clr.get("below"):
                warn(f"closest pass {clr.get('min')} m from the scenery at t = {clr.get('at_t')} s "
                     f"(the query's limit is {GOOD_GAP} m; sem_whiteboard flew at 0.11 m)")
            info(f"course {name}: {dist:.2f} m in {t} s, v max {pv['stats']['v_max']} m/s, "
                 f"min gap {clr.get('min')} m")
            run.save(course_summary={"length_m": round(dist, 2), "duration_s": t, "v_max": pv["stats"]["v_max"],
                                     "min_gap_m": clr.get("min"), "problems": problems,
                                     "start": course["waypoints"]["keyframes"]["start"]["fo"],
                                     "goal": course["waypoints"]["keyframes"]["goal"]["fo"]})
            for p in problems:
                warn(p)
            if problems and not a.force:
                fail("no route found that clears the scenery: edit the course in Galley (move or add a keyframe), "
                     "then re-run with --force")
                run.save(state="blocked", error="; ".join(problems))
                write_course(root, HERE / "sousvide_overlay", name, course)
                return 4
            write_course(root, HERE / "sousvide_overlay", name, course)
            run.save(course_file=f"configs/courses/{name}.json")
            ok(f"wrote SousVide/configs/courses/{name}.json (and the overlay copy)")
        if stop == 2:
            run.save(state="stopped")
            return 0

        # train ------------------------------------------------------------------------------------------
        section(f"train: {PILOT} on {name} (expert {EXPERT}; GPU, hours)")
        run.save(stage="train")
        free = shutil.disk_usage(root).free / 1e9
        if free < 70:
            warn(f"{free:.0f} GB free: a cohort takes 15-60 GB")
        _call([sys.executable, HERE / "svnet_pipeline.py", "--project-root", root, "--cohort", name,
               "--scene", a.scene, "--courses", name, "--expert", EXPERT, "--roster", PILOT,
               "--comm-eval", "eval_single", "--deploy-method", "eval_single"])
        run.save(video=f"sim_{name}_{PILOT}_rgb.mp4", expert_video=f"sim_{name}_expert_rgb.mp4")
        if stop == 3:
            run.save(state="stopped")
            return 0

        # eval -------------------------------------------------------------------------------------------
        section("eval: 43 flights (clean; nominal, challenged, extreme on seeds 0 and 1)")
        run.save(stage="eval")
        for seed, m in EVALS:
            if PILOT in _evals(root, name).get(eval_tag(name, seed, m), {}).get("pilots", {}):
                info(f"{m} seed {seed}: done")
                continue
            _call([sys.executable, HERE / "svnet_eval.py", "--project-root", root, "--cohort", name,
                   "--course", name, "--method", m, "--seed", seed, "--pilots", PILOT]
                  + (["--tag-suffix", "__seed1_s1", "--no-video"] if seed == 1 else []))
            run.save(scores=summarise(root, name, name))
        sc = summarise(root, name, name)
        run.save(scores=sc, state="done")
        for p, d in sc.items():
            ok(f"{p}: {d['ok']}/{d['n']} flights succeed, median end {d['median_end_m']} m from the goal")
        return 0
    except Exception as e:                  # noqa: BLE001 — recorded for Galley, then re-raised as exit 1
        run.save(state="failed", error=str(e))
        fail(str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
