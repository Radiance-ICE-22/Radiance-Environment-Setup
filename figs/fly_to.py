#!/usr/bin/env python3
"""
fly_to.py — Phase 6 end to end: an instruction in words → a semantic goal → a course → a trained SV-Net
student → its evaluation flights.

    source <prefix>/figs_env.sh
    ./fly_to.py --scene backroom "fly to the red tool chest"
    ./fly_to.py --scene backroom "go to the whiteboard" --stop-after course     # CPU only: goal + course
    ./fly_to.py --list                                                         # every run and its stage
    ./fly_to.py "fly past the tool box, stop at the whiteboard, then the red tool chest and come back"

Several goals (21 Dec): the instruction is split at "then", commas, "and <verb/article>" and "after that" into
goals visited in the order spoken. Each goal is flown past at the approach distance, or the drone stops there
for --pause s when its part says so ("stop at the ...", "... and wait") or --stop names it (all, none, 1,3).
"... and come back" / "return to the start" (or --return) ends the course where it started; otherwise it ends
at rest at the last goal.

Stages (each resumes: re-running the same instruction picks up where it stopped):

  parse   (an instruction with an exclusion, a relation between objects, "the second ..." or a distance is refused:
          parse_problem) rule-based: drop the command words ("fly to the", "go near", "please", ...) and keep the object
          phrase ("fly to the red tool chest" → "red tool chest"). Rule-based by choice (Suhan, 18 Dec).
  query   semantic_query.py with the default query (per-query-scale CLIP lift + goal check: OWLv2, VLM judge; on the CPU).
          A rejected goal ends the run: the object is not in the scene, so there is nothing to fly to. So does an
          incomplete goal check (no VLM judge or OWLv2 features; --allow-unjudged goes on with the weaker check).
          Fly to also checks the colour a phrase names ("blue cup" on a red cup is rejected; --no-judge-colour skips it).
  course  one goal: two keyframes at rest, as Galley's splat editor writes them (Send to course → New course): from
          where the capture started (inside the waypoint box) to the approach point, facing the object,
          duration max(3 s, distance / 0.8 m/s), then a 2 s hover there, so the student learns to stay at the
          goal (GALLEY_UI.md §6, 25 Dec). semantic_goal is stored in the course. Checked with
          course_tools.py preview (input limits, clearance). Written to SousVide/configs/courses/ and
          mirrored into figs/sousvide_overlay/.
          Several goals: start (at rest) → each goal's approach point (pass-through keyframe facing the object,
          or two keyframes at rest --pause s apart) → the start again (--return) or at rest at the last goal;
          each hop gets the same via-point search; legs are timed at --speed, at least MIN_LEG s.
  train   svnet_pipeline.py with the default student recipe (Maverick_cn on data_beta_wide, 100 commNet
          epochs) and the expert Viper_fixed (it keeps the course's times; Viper's re-timing broke short
          hops, GALLEY_UI.md §6, 17 Dec). Cohort fly_<phrase>. GPU, ~2-3.5 h, 10-40 GB.
          With a stop: one student per leg between stops (cohorts <name>_leg1, _leg2, ...; the course is split at
          the stops, each leg ends with a 2 s hover), because a student has no clock and cannot time a stop
          (GALLEY_UI.md §6, 23 Dec).
  eval    svnet_eval.py: the 43 flights of Phase 6 (clean; nominal, challenged, extreme on seeds 0 and 1), with the
          flights that touch the scenery counted next to the passes (svnet_contact.py).
          With a stop: svnet_sequence.py flies the legs' students in turn and holds each pause.

State: <project root>/.fly_to/<name>/status.json (Galley's Fly to page reads it).
"""
from __future__ import annotations

import argparse
import copy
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
_VERB = (r"(?:fly|go|pass|move|head|navigate|travel|steer|take (?:me|us|it)|get|bring (?:me|us|it|the drone)|"
         r"approach|find|reach|visit|land|hover|stop(?!\s+signs?\b)|show me|look at|face)")
_PREP = (r"(?:past|around|over to|up to|down to|across to|on to|onto|into|to|towards|toward|near|nearby|next to|beside|by|"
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


_SPLIT = re.compile(r"\s*(?:,|;|\bthen\b|\bafter that\b|\band then\b|\bnext\b(?!\s+to\b)|"
                    rf"\band\b(?=\s+(?:{_VERB}|{_PREP}|{_DET}|come|return|back)\b))\s*")
_RETURN = re.compile(r"^(?:and\s+)?(?:please\s+)?(?:(?:come|fly|go|head|get|move|turn)\s+)?(?:back|return|home)\b"
                     r"(?:\s+(?:to\s+)?(?:the\s+)?(?:start|starting point|beginning|home|base|where (?:you|it|we) started))?"
                     r"(?:\s+(?:please|now))?$|^return(?:\s+.*)?$|^(?:back )?to (?:the )?(?:start|starting point)$")
_STOP = re.compile(r"\b(?:stop(?!\s+signs?\b)|pause|wait|hover|halt|stay)\b")


def parse_plan(instruction: str) -> dict:
    """Split an instruction into goals in the order spoken: {"goals": [{"phrase", "stop"}], "return": bool}.
    A part asks to stop when it has stop / pause / wait / hover / halt / stay ("stop at the whiteboard",
    "the bin and wait"); a part like "come back" / "return to the start" closes the loop."""
    s = re.sub(r"[\"“”‘’'`]", "", instruction.lower().strip())
    s = re.sub(r"[.!?:]+", " ", s)
    parts = [p.strip() for p in _SPLIT.split(s) if p and p.strip()]
    goals, ret = [], False
    for part in parts:
        if _RETURN.match(part):
            ret = True
            continue
        phrase = parse(part)
        if goals and (not phrase or _STOP.fullmatch(phrase)) and _STOP.search(part):
            goals[-1]["stop"] = True                   # "..., then stop" / "... and stop there": the goal before
            continue
        if not phrase:
            continue
        goals.append({"phrase": phrase, "stop": bool(_STOP.search(part))})
    return {"goals": goals, "return": ret}


# Words the pipeline cannot honour. CLIP and OWLv2 read a phrase as a bag of words ("anything but the microwave" finds the
# microwave), and each goal is looked up on its own, so these would fly somewhere the words did not ask for.
_EXCLUDE = re.compile(r"\b(?:not|never|dont|avoid(?:ing)?|without|except|excluding|(?:any|every)thing but|other than|"
                      r"rather than|instead of)\b")
_RELATION = re.compile(r"\b(?:next to|beside|behind|beneath|underneath|under|below|above|between|near|close to|closest to|"
                       r"nearest to|in front of|(?:left|right)(?: side)? of|on (?:the|my|your) (?:left|right)|opposite|"
                       r"across from|through|after|before)\b")
_PICK = re.compile(r"^(?:first(?!.?aid)|second|third|fourth|fifth|last|other|nearest|closest|farthest|furthest|largest|"
                   r"biggest|smallest|tallest|shortest|leftmost|rightmost|both|all|every|each)(?![\w-])")
_DISTANCE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:m|cm|met(?:er|re)s?|feet|foot|ft)\b")


def parse_problem(instruction: str) -> str | None:
    """Why this instruction cannot be flown as worded, or None. Refusing beats dropping the word and training for hours
    towards the wrong place. Relations and exclusions need the 3D boxes of several objects (not built)."""
    s = re.sub(r"[\"“”‘’'`]", "", instruction.lower())
    m = _EXCLUDE.search(s)
    if m:
        return f"{m.group(0)!r}: exclusions are not understood; name only what to fly to"
    m = _DISTANCE.search(s)
    if m:
        return f"{m.group(0)!r}: distances are not read from the words; use --standoff (metres from the object)"
    for g in parse_plan(instruction)["goals"]:
        p = g["phrase"]
        m = _RELATION.search(p)
        if m:
            return f"{m.group(0)!r} in {p!r}: relations between objects are not understood; name one object by its looks"
        m = _PICK.search(p)
        if m:
            return f"{m.group(0)!r} in {p!r}: choosing among several is not understood; name the object by its looks"
        if p.startswith("no "):
            return f"{p!r}: exclusions are not understood; name only what to fly to"
    return None


def run_name(goals: list, ret: bool) -> str:
    """Default run / course / cohort name: fly_<phrase>, or fly_<phrase>_<phrase>... (40 chars) + _loop."""
    if len(goals) == 1 and not ret:
        return f"fly_{slug(goals[0]['phrase'])}"
    base = "_".join(slug(g["phrase"]) for g in goals)
    return f"fly_{base}"[:40].rstrip("_") + ("_loop" if ret else "")


def apply_stop_flag(goals: list, flag: str | None) -> None:
    """--stop all | none | 1,3 (1-based): overrides what the words said."""
    if not flag:
        return
    f = flag.strip().lower()
    if f in ("all", "none"):
        for g in goals:
            g["stop"] = f == "all"
        return
    idx = {int(x) for x in f.split(",") if x.strip()}
    if any(i < 1 or i > len(goals) for i in idx):
        raise ValueError(f"--stop {flag}: goals are numbered 1..{len(goals)}")
    for i, g in enumerate(goals, 1):
        g["stop"] = i in idx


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


def pick_start(mode: str, geo: dict, approach, min_hop: float = MIN_HOP, compact: bool = False):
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
    if compact and mode == "auto":                # several goals: stay near the capture start (a short loop)
        pts = [clamp(p, wbox) for p in path]
        far_enough = [p for p in pts if math.dist(p, approach) >= min_hop]
        if far_enough:
            near = min(far_enough, key=lambda p: math.dist(p, cap))
            return near, (f"capture-path point nearest the capture start that is at least {min_hop} m from the first "
                          f"goal ({math.dist(near, approach):.2f} m; the capture start is only "
                          f"{math.dist(cap, approach):.2f} m away)")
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


MIN_LEG = 1.5      # s: shortest leg between two keyframes of a several-goal course
PAUSE = 1.0        # s: default stop at a goal
END_HOLD = 2.0     # s: hover at the end of a single-goal course and of each leg's training course (runs with a stop)


def _yaw_to(p, q):
    return math.atan2(q[1] - p[1], q[0] - p[0])


def loop_course(points, speed=SPEED, min_leg=MIN_LEG):
    """points: [{"name", "p": xyz, "kind": "rest" | "pass" | "via", "face": xyz or None, "pause": s}] in order.
    rest = at rest (zero derivatives), held "pause" s with a second keyframe; pass = position and yaw fixed,
    derivatives free (Galley's pass-through); via = like pass. Yaw faces "face" when given, else the next
    point; unwrapped so it never jumps by 2π. Legs are timed by length at speed, at least min_leg s."""
    kf, t, yaw = {}, 0.0, None
    wrap = lambda a: math.atan2(math.sin(a), math.cos(a))               # noqa: E731
    for i, pt in enumerate(points):
        p = pt["p"]
        if i:
            t += max(min_leg, math.dist(points[i - 1]["p"], p) / speed)
        if pt.get("face") is not None:
            y = _yaw_to(p, pt["face"])
        elif i + 1 < len(points) and math.dist(p, points[i + 1]["p"]) > 1e-6:
            y = _yaw_to(p, points[i + 1]["p"])
        else:
            y = yaw if yaw is not None else 0.0
        yaw = y if yaw is None else yaw + wrap(y - yaw)
        if pt["kind"] == "rest":
            fo = [[_r(p[0]), 0.0], [_r(p[1]), 0.0], [_r(p[2]), 0.0], [_r(yaw), 0.0]]
            kf[pt["name"]] = {"t": round(t, 2), "fo": fo}
            if pt.get("pause"):
                t += pt["pause"]
                kf[pt["name"] + "_hold"] = {"t": round(t, 2), "fo": [r[:] for r in fo]}
        else:
            kf[pt["name"]] = {"t": round(t, 2), "fo": [[_r(p[0]), None, None, None], [_r(p[1]), None, None, None],
                                                       [_r(p[2]), None, None, None], [_r(yaw), None, None, None]]}
    length = sum(math.dist(points[i]["p"], points[i + 1]["p"]) for i in range(len(points) - 1))
    return {"waypoints": {"Nco": 6, "keyframes": kf}, "forces": None}, length, round(t, 2)


def add_hold(keyframes, hold=END_HOLD):
    """Repeat the last keyframe (at rest) `hold` s later as "<name>_hold": the course ends hovering there."""
    name, k = list(keyframes.items())[-1]
    keyframes[name + "_hold"] = {"t": round(k["t"] + hold, 2), "fo": [r[:] for r in k["fo"]]}


def with_hold(check):
    """route()'s check on the course that is flown: the end hover reshapes the smoothed path before it. With the hover
    added only after the route was chosen, 12 of 97 routes met the scenery; checked with it, 1 does (31 Dec 2026)."""
    def held(c):
        c = copy.deepcopy(c)
        add_hold(c["waypoints"]["keyframes"])
        return check(c)
    return held


def split_legs(course, hold=END_HOLD):
    """One course per leg of a several-goal course, split at its stops (the "<name>_hold" keyframes). Every leg starts
    at t = 0 and ends at rest with a "<name>_hold" keyframe `hold` s later, so its student also learns to hover
    there; yaw is shifted by whole turns to start in (-π, π]. A course without stops gives one leg."""
    legs, cur, t0 = [], {}, 0.0

    def close():
        add_hold(cur, hold)
        y0 = next(iter(cur.values()))["fo"][3][0]
        turn = 2 * math.pi * round(y0 / (2 * math.pi))
        for q in cur.values():
            q["fo"][3][0] = _r(q["fo"][3][0] - turn)
        legs.append({"waypoints": {"Nco": course["waypoints"]["Nco"], "keyframes": dict(cur)}, "forces": None})

    for name, k in course["waypoints"]["keyframes"].items():
        if name.endswith("_hold"):
            close()
            cur, t0, name = {}, k["t"], "start"
        cur[name] = {"t": round(k["t"] - t0, 2), "fo": [r[:] for r in k["fo"]]}
    close()
    return legs


def hop_via(a, b, face, wbox, check, speed=SPEED):
    """The via point (or None) that route() picks for one hop a → b, checked as its own rest-to-rest course."""
    course, *_rest, g, tried = route(a, b, face or b, wbox, check, speed)
    v = course["waypoints"]["keyframes"].get("via")
    return ([v["fo"][i][0] for i in range(3)] if v else None), g, tried


def via_candidates(a, b, wbox):
    """route()'s via points for a hop a → b: on the segment at 1/2, 1/3, 2/3, moved sideways and to four heights."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy) or 1.0
    side = (-dy / n, dx / n)
    for f in (0.5, 1 / 3, 2 / 3):
        mid = [a[i] + f * (b[i] - a[i]) for i in range(3)]
        for off in (0.0, -0.5, 0.5, -1.0, 1.0):
            for z in VIA_Z:
                yield clamp([mid[0] + off * side[0], mid[1] + off * side[1], z], wbox)


def refine_points(pts, check_full, wbox, speed=SPEED, rounds=4):
    """Whole-course pass: pass-through goals bend the legs next to them, so a hop that clears the scenery on its
    own can touch it in the full course. While the full course's min gap is below GOOD_GAP, take the hop where it
    happens and search its via point again (none, or route()'s candidates) on the full course. check_full(course)
    -> (min gap, at_t). Returns (pts, min gap, courses checked)."""
    pts = [dict(p) for p in pts]
    gap, at_t = check_full(loop_course(pts, speed)[0])
    n = 1
    for _ in range(rounds):
        if gap is None or gap >= GOOD_GAP or at_t is None:
            break
        kf = loop_course(pts, speed)[0]["waypoints"]["keyframes"]
        times = [kf[p["name"]]["t"] for p in pts]
        j = next((i for i, t in enumerate(times) if t >= at_t and pts[i]["kind"] != "via"), len(pts) - 1)
        i = j - 1
        while i > 0 and pts[i]["kind"] == "via":
            i -= 1
        base = pts[:i + 1] + pts[j:]                 # the hop without its via point(s)
        best = (gap, at_t, pts)
        trials = [base] + [base[:i + 1] + [{"name": f"via{j}", "p": v, "kind": "via"}] + base[i + 1:]
                           for v in via_candidates(pts[i]["p"], pts[j]["p"], wbox)]
        for cand in trials:
            g, t = check_full(loop_course(cand, speed)[0])
            n += 1
            if g is not None and g > best[0] + 1e-3:
                best = (g, t, cand)
        if best[2] is pts:
            break
        gap, at_t, pts = best
    return pts, gap, n


def plan_points(start, goals, ret, pause, wbox, check, speed=SPEED):
    """The keyframe points of a several-goal course: start → (via) → goal 1 → ... → (start | last goal at rest)."""
    pts = [{"name": "start", "p": start, "kind": "rest"}]
    hops, cur = [], start
    stops = goals + ([{"phrase": "start", "goal": {"approach": start, "position": None}, "end": True}] if ret else [])
    for i, g in enumerate(stops):
        tgt, face = g["goal"]["approach"], g["goal"].get("position")
        via, gap, tried = hop_via(cur, tgt, face, wbox, check, speed)
        hops.append({"to": g["phrase"], "via": via, "min_gap_m": gap, "checked": tried})
        if via:
            pts.append({"name": f"via{i + 1}", "p": via, "kind": "via"})
        last = i == len(stops) - 1
        if g.get("end"):
            pts.append({"name": "end", "p": tgt, "kind": "rest"})
        else:
            rest = g.get("stop") or last
            pts.append({"name": f"goal{i + 1}", "p": tgt, "face": face, "kind": "rest" if rest else "pass",
                        "pause": pause if (g.get("stop") and not last) else 0.0})
        cur = tgt
    return pts, hops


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
            d = pilots.setdefault(p, {"ok": 0, "ok_own": 0, "n": 0, "by_eval": {}, "by_eval_own": {}, "end_m": [],
                                      "touch": 0, "ok_clear": 0, "by_eval_touch": {}, "gap_min_m": []})
            d["ok"] += sum(bool(r.get("ok")) for r in rs)
            d["n"] += len(rs)
            d["by_eval"][f"{m} s{seed}"] = f"{sum(bool(r.get('ok')) for r in rs)}/{len(rs)}"
            if all("ok_own" in r for r in rs):           # the same pass on each flight's own clock (svnet_eval.py)
                d["ok_own"] += sum(bool(r["ok_own"]) for r in rs)
                d["by_eval_own"][f"{m} s{seed}"] = f"{sum(bool(r['ok_own']) for r in rs)}/{len(rs)}"
            if all("touch" in r for r in rs):            # contacts with the scenery (svnet_contact.py): no pass sees them
                d["touch"] += sum(bool(r["touch"]) for r in rs)
                d["ok_clear"] += sum(bool(r.get("ok")) and not r["touch"] for r in rs)
                d["by_eval_touch"][f"{m} s{seed}"] = f"{sum(bool(r['touch']) for r in rs)}/{len(rs)}"
                d["gap_min_m"] += [r["gap_min_m"] for r in rs]
            d["end_m"] += [r.get("end_dist_m") for r in rs if r.get("end_dist_m") is not None]
    for d in pilots.values():
        if len(d["by_eval_own"]) < len(d["by_eval"]):    # some flights scored before 1 Jan 2027: no half counts
            del d["ok_own"], d["by_eval_own"]
        if len(d["by_eval_touch"]) < len(d["by_eval"]) or not d["gap_min_m"]:    # not measured (older scores, no sparse points)
            del d["touch"], d["ok_clear"], d["by_eval_touch"], d["gap_min_m"]
        else:
            d["gap_min_m"] = round(min(d["gap_min_m"]), 3)
        e = sorted(d.pop("end_m"))
        d["median_end_m"] = round(e[len(e) // 2], 3) if e else None
    return pilots


def goal_passes(root: Path, cohort: str, course: str, goals: list, pilot=PILOT, near=0.5) -> list:
    """For each goal: in how many of the pilot's evaluation flights the drone came within `near` m of its approach
    point, and the median closest distance (several-goal runs; needs torch, i.e. the kitchen env). Goals count in
    order: only what follows the closest pass of the goal before (a loop starts next to its last goal)."""
    import numpy as np
    import torch
    d = root / "SousVide" / "cohorts" / cohort / "deployment_data" / "evals"
    closest = [[] for _ in goals]
    for seed, m in EVALS:
        f = d / eval_tag(course, seed, m) / f"{pilot}.pt"
        if not f.exists():
            continue
        for tr in torch.load(f, weights_only=False):
            P = np.asarray(tr["Xro"])[:, 0:3]
            k = 0
            for i, g in enumerate(goals):
                d_i = np.linalg.norm(P[k:] - np.asarray(g["goal"]["approach"]), axis=1)
                closest[i].append(float(d_i.min()))
                k += int(d_i.argmin())
    out = []
    for g, c in zip(goals, closest):
        c = sorted(c)
        out.append({"phrase": g["phrase"], "stop": g.get("stop", False), "n": len(c),
                    "within": sum(x < near for x in c), "near_m": near,
                    "median_m": round(c[len(c) // 2], 3) if c else None})
    return out


# ── stages ───────────────────────────────────────────────────────────────────────
def weak_check(res: dict) -> str | None:
    """Why this answer was decided by less than the full goal check (OWLv2 + VLM judge), or None. The query falls back to
    a weaker check with a warning, which is fine for looking around but not for hours of training: without the judge
    16 of 164 absent objects pass on pool4 instead of 7, without OWLv2 features every candidate does."""
    v = res.get("verify") or {}
    if not v.get("available"):
        return v.get("reason") or "no OWLv2 check"
    j = v.get("judge") or {}
    return f"VLM judge not used: {j.get('reason')}" if j.get("available") is False else None


def run_query(a, phrase: str, root: Path):
    out = subprocess.run([sys.executable, str(HERE / "semantic_query.py"), "--scene", a.scene, "--project-root",
                          str(root), "--json", "--standoff", str(a.standoff),
                          *(["--judge-colour"] if a.judge_colour else []), phrase],
                         capture_output=True, text=True)
    sys.stdout.write("\n".join(x for x in out.stdout.splitlines() if not x.startswith(MARK))[-4000:] + "\n")
    if out.returncode:
        sys.stdout.write(out.stderr[-4000:])
        raise RuntimeError(f"semantic_query.py exited with {out.returncode}")
    res = _json_line(out.stdout)["results"][0]
    weak = weak_check(res)
    if weak and not a.allow_unjudged:
        raise RuntimeError(f"the goal check for {phrase!r} was incomplete ({weak}): not training on it. Run it again, "
                           "or accept the weaker check with --allow-unjudged")
    cands = res.get("candidates") or []
    accepted = bool(cands) and res.get("accepted", True)
    top = cands[0] if cands else None
    goal = None
    if top:
        goal = {"label": phrase, "query": phrase, "backend": "lift",
                "position": top["centroid"], "score": top["score"], "approach": top["approach"],
                "extent": {"lo": top["box"]["lo"], "hi": top["box"]["hi"]}, "gap": top.get("gap"),
                "gap_ok": top.get("gap_ok"), "view": top.get("view"), "owl": top.get("owl"),
                "accept_score": (res.get("verify") or {}).get("accept_score"),
                "accept_threshold": (res.get("verify") or {}).get("threshold"),
                "n_candidates": len(cands), "ambiguous": res.get("ambiguous")}
        if accepted and top.get("sees_goal") is False:
            warn(f"no approach point has {phrase!r} properly in the drone's image: only {100 * top['view']:.0f} % of it is in "
                 "view from the best one, so the flight ends near it without looking at it")
        colour = ((res.get("verify") or {}).get("judge") or {}).get("colour")
        if colour:
            goal["colour"] = colour
    return accepted, goal, res


def rejected_by(goal: dict) -> str:
    c = goal.get("colour")
    if c and c["share"] < c["min"]:
        return (f"it does not look {c['word']}: {c['share']} < {c['min']}; if it is the right object, leave the colour out "
                "or pass --no-judge-colour")
    return f"score {goal.get('accept_score')} < {goal.get('accept_threshold') or 0.072}"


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
    ap.add_argument("--stop", help="several goals: stop at these goals for --pause s: all, none or 1,3 (1-based); "
                                   "default: where the words say so (\"stop at the ...\", \"... and wait\")")
    ap.add_argument("--pause", type=float, default=PAUSE, help="several goals: seconds at rest at a stop")
    ap.add_argument("--return", dest="return_", action="store_true",
                    help="end the course where it started (also from words: \"... and come back\")")
    ap.add_argument("--stop-after", choices=STAGES)
    ap.add_argument("--redo", choices=["query", "course"], help="re-run this stage (and the course) even if done")
    ap.add_argument("--force", action="store_true", help="fly even if the preview finds the path too close to "
                                                         "the scenery or over the input limits")
    ap.add_argument("--judge-colour", action=argparse.BooleanOptionalAction, default=True,
                    help="reject a goal that does not have the colour its phrase names (on here, off in semantic_query.py: a "
                         "wrong goal costs hours of training; Suhan, 30 Dec)")
    ap.add_argument("--allow-unjudged", action="store_true", help="go on when the VLM judge or the OWLv2 features are "
                                                                  "missing (default: stop, state failed)")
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

    plan = parse_plan(a.instruction)
    goals_in = plan["goals"]
    if not goals_in:
        fail(f"no object in {a.instruction!r}: say what to fly to, e.g. \"fly to the whiteboard\"")
        return 2
    problem = parse_problem(a.instruction)
    if problem:
        fail(f"cannot fly {a.instruction!r} as worded — {problem}")
        return 2
    try:
        apply_stop_flag(goals_in, a.stop)
    except ValueError as e:
        fail(str(e))
        return 2
    ret = plan["return"] or a.return_
    multi = len(goals_in) > 1 or ret
    phrase = goals_in[0]["phrase"] if not multi else " → ".join(g["phrase"] for g in goals_in) + (" → start" if ret else "")
    name = a.name or run_name(goals_in, ret)
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$", name):
        fail(f"invalid name {name!r}")
        return 2
    run = Run(root, name)
    if run.st.get("phrase") not in (None, phrase):
        fail(f"{name} already exists for {run.st['phrase']!r}: pass --name")
        return 2
    stop = STAGES.index(a.stop_after) if a.stop_after else len(STAGES) - 1
    section(f"Fly to — {a.instruction!r} in {a.scene}")
    extra = {}
    if multi:
        old = {g["phrase"]: g for g in run.st.get("goals") or []}
        goals = [{**old.get(g["phrase"], {}), **g} for g in goals_in]
        if [(g["phrase"], g["stop"]) for g in goals] != [(g["phrase"], g.get("stop")) for g in run.st.get("goals") or []] \
                or run.st.get("return_to_start") not in (None, ret) or run.st.get("pause_s") not in (None, a.pause):
            run.st["course_file"] = None               # the plan changed: the course is rebuilt
        extra = {"goals": goals, "return_to_start": ret, "pause_s": a.pause}
    run.save(instruction=a.instruction, phrase=phrase, scene=a.scene, name=name, cohort=name, course=name,
             stage="parse", state="running", error=None, multi=multi, **extra,
             started=run.st.get("started") or datetime.now().isoformat(timespec="seconds"))
    if multi:
        ok(f"parse: {a.instruction!r} → " + ", then ".join(
            f"{g['phrase']!r} ({'stop' if g['stop'] else 'fly past'})" for g in goals)
           + (", then back to the start" if ret else "") + f"  (run {name})")
    else:
        ok(f"parse: {a.instruction!r} → object {phrase!r}  (run {name})")
    if stop == 0:
        run.save(state="stopped")
        return 0

    try:
        # query ------------------------------------------------------------------------------------------
        if multi:
            section(f"query: {len(goals)} goals, the default semantic query each (CPU)")
            run.save(stage="query")
            for g in goals:
                if a.redo == "query" or not g.get("goal_checked"):
                    t0 = time.time()
                    accepted, goal, _res = run_query(a, g["phrase"], root)
                    g.update(goal=goal, accepted=accepted, goal_checked=True, query_s=round(time.time() - t0, 1))
                    run.save(goals=goals, course_file=None)
                if not g.get("accepted"):
                    why = "no candidate" if not g.get("goal") else (
                        f"the goal check rejected the top candidate ({rejected_by(g['goal'])})")
                    warn(f"{g['phrase']!r} is not in {a.scene}: {why}. Nothing to fly to.")
                    run.save(state="not_found", error=f"{g['phrase']!r} not found ({why})")
                    return 3
                ok(f"goal {g['phrase']!r} at {g['goal']['position']}, approach {g['goal']['approach']} "
                   f"(goal check {g['goal'].get('accept_score')})")
            run.save(goal=goals[0]["goal"], accepted=True, goal_checked=True)
        elif a.redo == "query" or not run.st.get("goal_checked"):
            section("query: the default semantic query (CPU)")
            run.save(stage="query")
            t0 = time.time()
            accepted, goal, res = run_query(a, phrase, root)
            run.save(goal=goal, accepted=accepted, goal_checked=True, query_s=round(time.time() - t0, 1),
                     course_file=None)
            if not accepted:
                why = "no candidate" if not goal else (f"the goal check rejected the top candidate ({rejected_by(goal)})")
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
            section("course: capture start → " + ("the goals in order" if multi else "approach point"))
            run.save(stage="course")
            geo = scene_geometry(root, a.scene)
            goal = run.st["goal"]
            start, why = pick_start(a.start, geo, goal["approach"], a.min_hop, compact=multi)
            info(f"start {start}: {why}")
            def gap(c):
                return (preview(root, c, a.scene).get("clearance") or {}).get("min")
            hops = None
            if multi:
                pts, hops = plan_points(start, goals, ret, a.pause, geo.get("waypoint_box"), gap, a.speed)
                for h in hops:
                    info(f"hop to {h['to']!r}: {'one via point' if h['via'] else 'straight'}, min gap "
                         f"{h['min_gap_m']} m ({h['checked']} checked)")

                def gap_full(c):
                    clr = preview(root, c, a.scene).get("clearance") or {}
                    return clr.get("min"), clr.get("at_t")
                pts, g_full, n_full = refine_points(pts, gap_full, geo.get("waypoint_box"), a.speed)
                info(f"whole course: min gap {g_full} m after {n_full} full-course check(s)")
                course, dist, t = loop_course(pts, a.speed)
                course["semantic_goals"] = [{**{k: g["goal"][k] for k in ("label", "position", "query", "backend",
                                                                          "score", "extent", "approach")},
                                             "stop": g["stop"]} for g in goals]
                course["return_to_start"] = ret
            else:
                course, dist, t, g, tried = route(start, goal["approach"], goal["position"],
                                                  geo.get("waypoint_box"), with_hold(gap), a.speed)
                info(f"route: {'straight' if 'via' not in course['waypoints']['keyframes'] else 'one via point'}, "
                     f"min gap {g} m ({tried} course(s) checked); {END_HOLD} s hover at the goal")
                add_hold(course["waypoints"]["keyframes"])
                t = round(t + END_HOLD, 2)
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
            kfs = course["waypoints"]["keyframes"]
            last = list(kfs.values())[-1]
            run.save(course_summary={"length_m": round(dist, 2), "duration_s": t, "v_max": pv["stats"]["v_max"],
                                     "min_gap_m": clr.get("min"), "problems": problems,
                                     "start": kfs["start"]["fo"], "goal": last["fo"],
                                     **({"hops": hops, "keyframes": [
                                         {"name": n, "t": k["t"], "p": [r[0] for r in k["fo"][:3]],
                                          "rest": k["fo"][0][1] is not None} for n, k in kfs.items()]}
                                        if multi else {})})
            for p in problems:
                warn(p)
            if problems and not a.force:
                fail("no route found that clears the scenery: edit the course in Galley (move or add a keyframe), "
                     "then re-run with --force")
                run.save(state="blocked", error="; ".join(problems))
                write_course(root, HERE / "sousvide_overlay", name, course)
                return 4
            write_course(root, HERE / "sousvide_overlay", name, course)
            legs = []
            if multi and any(k.endswith("_hold") for k in kfs):
                for i, leg in enumerate(split_legs(course), 1):
                    lp = preview(root, leg, a.scene)
                    lgap = (lp.get("clearance") or {}).get("min")
                    lt = list(leg["waypoints"]["keyframes"].values())[-1]["t"]
                    if lp.get("inputs", {}).get("violations") or (lgap is not None and lgap < 0 and not a.force):
                        raise RuntimeError(f"leg {i} does not clear on its own: gap {lgap} m, "
                                           f"{lp.get('inputs', {}).get('violations')}")
                    write_course(root, HERE / "sousvide_overlay", f"{name}_leg{i}", leg)
                    legs.append({"name": f"{name}_leg{i}", "duration_s": lt, "min_gap_m": lgap})
                    info(f"leg {i}: {name}_leg{i}, {lt} s with a {END_HOLD} s hold, min gap {lgap} m")
            run.save(course_file=f"configs/courses/{name}.json", legs=legs)
            ok(f"wrote SousVide/configs/courses/{name}.json (and the overlay copy)")
        if stop == 2:
            run.save(state="stopped")
            return 0

        # train ------------------------------------------------------------------------------------------
        legs = [g["name"] for g in run.st.get("legs") or []]
        section(f"train: {PILOT} on {', '.join(legs) or name} (expert {EXPERT}; GPU, hours)")
        run.save(stage="train")
        free = shutil.disk_usage(root).free / 1e9
        if free < 45:
            warn(f"{free:.0f} GB free: a cohort takes 10-40 GB")
        for c in legs or [name]:                        # with stops: one student per leg
            _call([sys.executable, HERE / "svnet_pipeline.py", "--project-root", root, "--cohort", c,
                   "--scene", a.scene, "--courses", c, "--expert", EXPERT, "--roster", PILOT,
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
            how = (["svnet_sequence.py", "--legs", ",".join(legs), "--scene", a.scene, "--pause", a.pause,
                    "--expert", EXPERT, "--pilot", PILOT] if legs else ["svnet_eval.py", "--pilots", PILOT])
            _call([sys.executable, HERE / how[0], *how[1:], "--project-root", root, "--cohort", name,
                   "--course", name, "--method", m, "--seed", seed]
                  + (["--tag-suffix", "__seed1_s1", "--no-video"] if seed == 1 else []))
            run.save(scores=summarise(root, name, name))
        sc = summarise(root, name, name)
        passes = goal_passes(root, name, name, run.st["goals"]) if multi else None
        run.save(scores=sc, goal_passes=passes, state="done")
        for p, d in sc.items():
            ok(f"{p}: {d['ok']}/{d['n']} flights succeed, median end {d['median_end_m']} m from the "
               + ("end" if multi else "goal")
               + (f", {d['touch']} touch the scenery ({d['ok_clear']} succeed without)" if "touch" in d else ""))
        for g in passes or []:
            ok(f"  {g['phrase']!r} ({'stop' if g['stop'] else 'fly past'}): within {g['near_m']} m in "
               f"{g['within']}/{g['n']} flights, median closest {g['median_m']} m")
        return 0
    except Exception as e:                  # noqa: BLE001 — recorded for Galley, then re-raised as exit 1
        run.save(state="failed", error=str(e))
        fail(str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
