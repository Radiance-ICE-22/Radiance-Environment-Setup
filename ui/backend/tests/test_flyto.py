"""Phase 6 end to end: Fly to jobs and run readers, with a fake fly_to.py; the real parser from figs/fly_to.py."""
from __future__ import annotations

import json
import shutil
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from galley import flyto as ft

FIGS = Path(__file__).resolve().parents[3] / "figs"

FAKE_FLYTO = textwrap.dedent('''
    import argparse, json, re, sys
    from pathlib import Path

    def parse(t):
        t = t.lower().strip(" .!?")
        return re.sub(r"^(fly|go) (to|near)( the| a)?\s*", "", t)

    def slug(p):
        return re.sub(r"[^a-z0-9]+", "_", p).strip("_")

    if __name__ == "__main__":
        ap = argparse.ArgumentParser()
        for f in ("--project-root", "--scene", "--name", "--start", "--standoff", "--stop-after", "--redo"):
            ap.add_argument(f)
        ap.add_argument("--force", action="store_true")
        ap.add_argument("instruction")
        a = ap.parse_args()
        print("argv:", json.dumps(sys.argv[1:]), flush=True)
        phrase = parse(a.instruction)
        name = a.name or "fly_" + slug(phrase)
        d = Path(a.project_root) / ".fly_to" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "status.json").write_text(json.dumps({"name": name, "instruction": a.instruction, "phrase": phrase,
            "cohort": name, "stage": a.stop_after or "eval", "state": "done", "updated": "2026-12-18T10:00:00",
            "scores": {"Maverick_cn": {"ok": 40, "n": 43}}}))
        st = Path(a.project_root) / ".svnet_pipeline_state" / name
        st.mkdir(parents=True, exist_ok=True)
        (st / "rollout.done").write_text("x\\n2026-12-18T09:00:00\\n")
        dep = Path(a.project_root) / "SousVide" / "cohorts" / name / "deployment_data"
        dep.mkdir(parents=True, exist_ok=True)
        (dep / f"sim_{name}_Maverick_cn_rgb.mp4").write_bytes(b"\\0" * 10)
        print("Done", flush=True)
''')


@pytest.fixture
def fake(project):
    (project / "fly_to.py").write_text(FAKE_FLYTO)
    return project


def _wait(client, jid, t=20):
    for _ in range(int(t / 0.1)):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] not in ("queued", "running"):
            return j
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_argv(settings):
    r = ft.FlyToRun(instruction="  fly to   the cart ", scene="backroom", start="1.0, -2,0.7", stop_after="course",
                    force=True)
    a = ft.build_argv(settings, r)
    assert a[1].endswith("fly_to.py") and a[a.index("--scene") + 1] == "backroom"
    assert a[a.index("--start") + 1] == "1.0,-2,0.7" and a[a.index("--stop-after") + 1] == "course"
    assert "--force" in a and a[-2:] == ["--", "fly to the cart"]


@pytest.mark.parametrize("bad", [{"instruction": ""}, {"instruction": "x\x07y"}, {"start": "here"},
                                 {"name": "../x"}, {"scene": "a b"}, {"standoff": 0}])
def test_validation(bad):
    with pytest.raises(ValueError):
        ft.FlyToRun(**{"instruction": "fly to the cart", "scene": "backroom", **bad})


def test_job_and_readers(client, fake):
    r = client.post("/api/jobs/flyto", json={"instruction": "Fly to the red tool chest!", "scene": "backroom"})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["name"] == "fly_red_tool_chest" and body["phrase"] == "red tool chest"
    j = _wait(client, body["id"])
    assert j["status"] == "succeeded" and j["kind"] == "flyto" and j["params"]["name"] == "fly_red_tool_chest"
    runs = client.get("/api/flyto").json()
    assert [x["name"] for x in runs] == ["fly_red_tool_chest"]
    one = client.get("/api/flyto/fly_red_tool_chest").json()
    assert one["train_steps"] == ["rollout"] and one["videos"] == ["sim_fly_red_tool_chest_Maverick_cn_rgb.mp4"]
    assert one["scores"]["Maverick_cn"] == {"ok": 40, "n": 43}
    v = client.get("/api/cohorts/fly_red_tool_chest/video/sim_fly_red_tool_chest_Maverick_cn_rgb.mp4")
    assert v.status_code == 200
    assert client.get("/api/flyto/nope").status_code == 404
    assert client.get("/api/flyto/..%2Fx").status_code in (400, 404)


def test_parse_endpoint_and_empty(client, fake):
    assert client.get("/api/flyto/parse", params={"text": "go near a whiteboard"}).json() == \
        {"instruction": "go near a whiteboard", "phrase": "whiteboard", "goals": [{"phrase": "whiteboard", "stop": False}],
         "return": False, "name": "fly_whiteboard"}
    r = client.post("/api/jobs/flyto", json={"instruction": "fly to the", "scene": "backroom"})
    assert r.status_code == 400


def test_stop_out_of_range(client, fake):
    r = client.post("/api/jobs/flyto", json={"instruction": "fly to the cart", "scene": "backroom", "stop": "2"})
    assert r.status_code == 400 and "1..1" in r.json()["detail"]


def test_argv_several_goals(settings):
    r = ft.FlyToRun(instruction="fly past the cart, then the bin", scene="backroom", stop="1, 2", pause=2,
                    return_to_start=True)
    a = ft.build_argv(settings, r)
    assert a[a.index("--stop") + 1] == "1,2" and a[a.index("--pause") + 1] == "2.0" and "--return" in a
    for bad in ({"stop": "first"}, {"pause": -1}, {"pause": 11}):
        with pytest.raises(ValueError):
            ft.FlyToRun(**{"instruction": "fly to the cart", "scene": "backroom", **bad})


def test_missing_script(client):
    r = client.post("/api/jobs/flyto", json={"instruction": "fly to the cart", "scene": "backroom"})
    assert r.status_code == 400 and "fly_to.py" in r.json()["detail"]


@pytest.mark.skipif(not (FIGS / "fly_to.py").exists(), reason="figs/fly_to.py not in this checkout")
def test_real_parser(tmp_path):
    for f in ("fly_to.py", "figs_pipeline.py"):
        shutil.copy(FIGS / f, tmp_path / f)
    mod = ft._module(str(tmp_path / "fly_to.py"), 0.0)
    cases = {"fly to the red tool chest": "red tool chest", "Please go over to the whiteboard.": "whiteboard",
             "Can you fly near the tool box and stop there?": "tool box", "go to a cart": "cart",
             "Head towards that shop vacuum please": "shop vacuum", "land in front of the drone gate": "drone gate",
             "hey drone, fly to the cart": "cart", "red tool chest": "red tool chest", "fly to the": ""}
    assert {k: mod.parse(k) for k in cases} == cases
    assert mod.slug("red tool-chest!") == "red_tool_chest"
    json.dumps(cases)


@pytest.mark.skipif(not (FIGS / "fly_to.py").exists(), reason="figs/fly_to.py not in this checkout")
def test_real_plan_parser(tmp_path):
    for f in ("fly_to.py", "figs_pipeline.py"):
        shutil.copy(FIGS / f, tmp_path / f)
    mod = ft._module(str(tmp_path / "fly_to.py"), 1.0)
    P = lambda *gs, r=False: {"goals": [{"phrase": p, "stop": st} for p, st in gs], "return": r}  # noqa: E731
    cases = {
        "fly to the red tool chest": P(("red tool chest", False)),
        "fly past the tool box, stop at the whiteboard, then the red tool chest and come back":
            P(("tool box", False), ("whiteboard", True), ("red tool chest", False), r=True),
        "please fly over to the shop vacuum and stop there": P(("shop vacuum", True)),
        "fly to the whiteboard, then stop": P(("whiteboard", True)),
        "fly to the black and white chair then the bin": P(("black and white chair", False), ("bin", False)),
        "go to the cart and the tool box and come back home": P(("cart", False), ("tool box", False), r=True),
        "visit the bin and wait, then the shop vacuum": P(("bin", True), ("shop vacuum", False)),
        "fly to the drone gate, then back to start": P(("drone gate", False), r=True),
        "fly to the": P(),
    }
    assert {k: mod.parse_plan(k) for k in cases} == cases
    assert mod.run_name([{"phrase": "cart"}], False) == "fly_cart"
    assert mod.run_name([{"phrase": "cart"}, {"phrase": "red tool chest"}], True) == "fly_cart_red_tool_chest_loop"
    gs = [{"phrase": "a", "stop": False}, {"phrase": "b", "stop": True}]
    mod.apply_stop_flag(gs, "1")
    assert [g["stop"] for g in gs] == [True, False]
    mod.apply_stop_flag(gs, "all")
    assert all(g["stop"] for g in gs)
    with pytest.raises(ValueError):
        mod.apply_stop_flag(gs, "3")


@pytest.mark.skipif(not (FIGS / "fly_to.py").exists(), reason="figs/fly_to.py not in this checkout")
def test_real_parser_refuses_what_it_cannot_honour(tmp_path):
    for f in ("fly_to.py", "figs_pipeline.py"):
        shutil.copy(FIGS / f, tmp_path / f)
    mod = ft._module(str(tmp_path / "fly_to.py"), 1.5)
    for t in ("fly to the whiteboard but avoid the red cart", "fly to the whiteboard, not the red cart", "don't go to the cart",
              "go to the red tool chest without passing the ladder", "fly to anything but the microwave", "no red cup",
              "go to the chair next to the red tool chest", "fly between the tripod and the box", "go through the drone gate",
              "go to the left of the tool chest", "before the cart, visit the whiteboard", "fly to the second office chair",
              "fly to the largest box", "go 2 metres above the garden cart"):
        assert mod.parse_problem(t), t
    for t in ("fly to the red tool chest", "land in front of the drone gate", "fly next to the cart", "fly to the stop sign",
              "fly past the tool box, stop at the whiteboard, then the red tool chest and come back",
              "go to the three-legged camera stand", "fly to the first aid kit", "go to the TV on the wall",
              "the bin with a recycling symbol", "fly to the cart, next the whiteboard"):
        assert mod.parse_problem(t) is None, (t, mod.parse_problem(t))
    assert mod.parse_plan("fly to the stop sign") == {"goals": [{"phrase": "stop sign", "stop": False}], "return": False}
    assert mod.parse_plan("stop at the stop sign")["goals"] == [{"phrase": "stop sign", "stop": True}]
    assert [g["phrase"] for g in mod.parse_plan("fly to the cart, next the whiteboard")["goals"]] == ["cart", "whiteboard"]
    r = ft.parse(type("S", (), {"pipeline": tmp_path / "x"})(), "fly to the whiteboard, not the cart")
    assert "exclusions" in r["problem"]


@pytest.mark.skipif(not (FIGS / "fly_to.py").exists(), reason="figs/fly_to.py not in this checkout")
def test_real_summary_has_both_passes(tmp_path):
    """The usual pass and the own-clock pass (svnet_eval.py's ok_own) side by side; no half counts for older scores."""
    src = Path(__file__).resolve().parents[3] / "figs" / "fly_to.py"
    if not src.exists():
        pytest.skip("figs/fly_to.py not in this checkout")
    mod = ft._module(str(src), src.stat().st_mtime)
    f = tmp_path / ".svnet_pipeline_state" / "c" / "evals.json"
    f.parent.mkdir(parents=True)
    late, good = {"ok": False, "ok_own": True, "end_dist_m": 0.1}, {"ok": True, "ok_own": True, "end_dist_m": 0.2}
    lost = {"ok": False, "ok_own": False, "end_dist_m": 3.0}
    evals = {"c__eval_single": {"pilots": {"S": {"rollouts": [good]}}},
             "c__eval_nominal__seed1_s1": {"pilots": {"S": {"rollouts": [late, good, lost]}}}}
    f.write_text(json.dumps(evals))
    s = mod.summarise(tmp_path, "c", "c")["S"]
    assert (s["ok"], s["ok_own"], s["n"], s["median_end_m"]) == (2, 3, 4, 0.2)
    assert s["by_eval"] == {"eval_single s0": "1/1", "eval_nominal s1": "1/3"}
    assert s["by_eval_own"] == {"eval_single s0": "1/1", "eval_nominal s1": "2/3"}
    del evals["c__eval_single"]["pilots"]["S"]["rollouts"][0]["ok_own"]
    f.write_text(json.dumps(evals))
    s = mod.summarise(tmp_path, "c", "c")["S"]
    assert s["ok"] == 2 and "ok_own" not in s and "by_eval_own" not in s
    assert "touch" not in s and "gap_min_m" not in s                           # no contacts measured: none claimed
    for v in evals.values():                                                   # "good" flies through something, twice
        for r in v["pilots"]["S"]["rollouts"]:
            r.update(touch=r["ok"], gap_min_m=-0.05 if r["ok"] else 0.3)
    f.write_text(json.dumps(evals))
    s = mod.summarise(tmp_path, "c", "c")["S"]
    assert (s["ok"], s["touch"], s["ok_clear"], s["gap_min_m"]) == (2, 2, 0, -0.05)
    assert s["by_eval_touch"] == {"eval_single s0": "1/1", "eval_nominal s1": "1/3"}
    del evals["c__eval_nominal__seed1_s1"]["pilots"]["S"]["rollouts"][1]["touch"]
    f.write_text(json.dumps(evals))
    s = mod.summarise(tmp_path, "c", "c")["S"]
    assert s["ok"] == 2 and not {"touch", "ok_clear", "by_eval_touch", "gap_min_m"} & set(s)


def test_real_run_stops_on_an_incomplete_goal_check(tmp_path, capsys):
    for f in ("fly_to.py", "figs_pipeline.py"):
        shutil.copy(FIGS / f, tmp_path / f)
    mod = ft._module(str(tmp_path / "fly_to.py"), 1.6)
    assert mod.weak_check({"verify": {"available": True, "judge": {"available": True, "asked": True, "p": 0.9}}}) is None
    assert mod.weak_check({"verify": {"available": True, "accepted": False}}) is None          # no candidate: nothing to judge
    assert "timed out" in mod.weak_check({"verify": {"available": True, "judge": {"available": False, "reason": "timed out"}}})
    assert mod.weak_check({"verify": {"available": False, "reason": "no OWLv2 frame features"}}) == "no OWLv2 frame features"
    assert mod.weak_check({}) == "no OWLv2 check"
    assert mod.rejected_by({"accept_score": 0.17, "accept_threshold": 0.037, "colour": {"word": "blue", "share": 0.0, "min": 0.2}}) \
        .startswith("it does not look blue: 0.0 < 0.2; if it is the right object, leave the colour out")
    assert mod.rejected_by({"accept_score": 0.01, "accept_threshold": None}) == "score 0.01 < 0.072"
    root = tmp_path / "root"
    (root / "SousVide").mkdir(parents=True)
    ans = {"results": [{"accepted": True, "candidates": [{"centroid": [0, 0, 0], "score": 1, "approach": [1, 0, 0],
           "box": {"lo": [0, 0, 0], "hi": [0, 0, 0]}}], "verify": {"available": True, "judge": {"available": False, "reason": "timed out"}}}]}
    (tmp_path / "semantic_query.py").write_text(f"import sys\nprint('ARGS', *sys.argv[1:])\nprint({mod.MARK + json.dumps(ans)!r})\n")
    argv = ["--project-root", str(root), "--stop-after", "query", "fly to the cart"]
    assert mod.main(argv) == 1
    st = json.loads((root / ".fly_to" / "fly_cart" / "status.json").read_text())
    assert st["state"] == "failed" and "timed out" in st["error"] and not st.get("goal_checked")
    capsys.readouterr()
    assert mod.main(["--allow-unjudged", *argv]) == 0
    assert "--judge-colour" in capsys.readouterr().out                       # on by default in Fly to
    assert mod.main(["--allow-unjudged", "--no-judge-colour", "--redo", "query", *argv]) == 0
    out = capsys.readouterr().out
    assert "ARGS" in out and "--judge-colour" not in out


@pytest.mark.skipif(not (FIGS / "fly_to.py").exists(), reason="figs/fly_to.py not in this checkout")
def test_real_loop_course(tmp_path):
    for f in ("fly_to.py", "figs_pipeline.py"):
        shutil.copy(FIGS / f, tmp_path / f)
    mod = ft._module(str(tmp_path / "fly_to.py"), 2.0)
    goals = [{"phrase": "a", "stop": False, "goal": {"approach": [2.0, 0.0, -1.0], "position": [3.0, 0.0, -1.0]}},
             {"phrase": "b", "stop": True, "goal": {"approach": [2.0, 2.0, -1.0], "position": [2.0, 3.0, -1.0]}}]
    pts = mod.plan_points([0.0, 0.0, -1.0], goals, True, 1.5, None)
    assert [p["name"] for p in pts] == ["start", "goal1", "goal2", "end"]
    assert mod.hop_summary(pts, goals, None) == [{"to": x, "vias": [], "min_gap_m": None} for x in ("a", "b", "start")]
    course, length, t = mod.loop_course(pts)
    kf = course["waypoints"]["keyframes"]
    assert list(kf) == ["start", "goal1", "goal2", "goal2_hold", "end"]
    assert kf["goal1"]["fo"][0][1] is None and kf["goal2"]["fo"][0][1] == 0.0           # fly past / at rest
    assert kf["goal2_hold"]["t"] - kf["goal2"]["t"] == pytest.approx(1.5)
    assert kf["end"]["fo"][0][0] == 0.0 and length == pytest.approx(2 + 2 + 8 ** 0.5)
    ts = [k["t"] for k in kf.values()]
    assert ts == sorted(ts) and t == ts[-1]
    # facing: goal1 looks at its object (+x), goal2 at its object (+y)
    assert kf["goal1"]["fo"][3][0] == pytest.approx(0.0) and kf["goal2"]["fo"][3][0] == pytest.approx(1.5708, abs=1e-3)


@pytest.mark.skipif(not (FIGS / "fly_to.py").exists(), reason="figs/fly_to.py not in this checkout")
def test_real_split_legs(tmp_path):
    for f in ("fly_to.py", "figs_pipeline.py"):
        shutil.copy(FIGS / f, tmp_path / f)
    mod = ft._module(str(tmp_path / "fly_to.py"), 3.0)
    pts = [{"name": "start", "p": [0.0, 0.0, -1.0], "kind": "rest"},
           {"name": "goal1", "p": [2.0, 0.0, -1.0], "kind": "rest", "face": [-9.0, -0.1, -1.0], "pause": 1.0},
           {"name": "via2", "p": [3.0, 2.0, -1.0], "kind": "via"},
           {"name": "goal2", "p": [0.0, 2.0, -1.0], "kind": "rest"}]
    course = mod.loop_course(pts)[0]
    before = json.dumps(course)
    a, b = (leg["waypoints"]["keyframes"] for leg in mod.split_legs(course, 2.0))
    assert json.dumps(course) == before                                     # the whole course is not changed
    assert list(a) == ["start", "goal1", "goal1_hold"] and list(b) == ["start", "via2", "goal2", "goal2_hold"]
    assert a["goal1_hold"]["t"] - a["goal1"]["t"] == pytest.approx(2.0)
    full = course["waypoints"]["keyframes"]
    assert b["start"]["t"] == 0.0 and b["start"]["fo"][0] == a["goal1"]["fo"][0]
    assert b["goal2"]["t"] == pytest.approx(full["goal2"]["t"] - full["goal1_hold"]["t"])
    turn = (b["start"]["fo"][3][0] - full["goal1"]["fo"][3][0]) / 6.283185
    assert turn == pytest.approx(round(turn), abs=1e-3) and abs(b["start"]["fo"][3][0]) <= 3.1417
    del full["goal1_hold"]                                                  # no stop: one leg
    assert len(mod.split_legs(course)) == 1


def test_run_with_legs(client, fake, settings):
    d = fake / ".fly_to" / "fly_ab"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"name": "fly_ab", "cohort": "fly_ab", "state": "running",
                                               "legs": [{"name": "fly_ab_leg1"}, {"name": "fly_ab_leg2"}]}))
    for n, steps in (("fly_ab_leg1", ("rollout", "observe")), ("fly_ab_leg2", ("rollout",))):
        st = fake / ".svnet_pipeline_state" / n
        st.mkdir(parents=True)
        for x in steps:
            (st / f"{x}.done").write_text("x\n2026-12-23T09:00:00\n")
    r = client.get("/api/flyto/fly_ab").json()
    assert r["train_steps"] == ["leg 1 rollout", "leg 1 observe", "leg 2 rollout"]


@pytest.mark.skipif(not (FIGS / "fly_to.py").exists(), reason="figs/fly_to.py not in this checkout")
def test_route_is_checked_with_the_end_hover(tmp_path):
    """The hover reshapes the path before it, so the route must be chosen on the course that is flown (31 Dec)."""
    for f in ("fly_to.py", "figs_pipeline.py"):
        (tmp_path / f).write_text((FIGS / f).read_text())
    mod = ft._module(str(tmp_path / "fly_to.py"), 5.0)
    seen, vias = [], []

    class Planner:
        """Stands in for route_plan.Planner (numpy and scipy: tested in figs/tests)."""
        def anchors(self, points):
            return points

        def plan(self, a, b, build, anchors):
            seen.extend(build(np.array(vias).reshape(-1, 3)))
            return np.array(vias).reshape(-1, 3), {}
    for vias, names in (([], []), ([[2.0, 0.5, -1.6]], ["via"]), ([[1.0, 0.5, -1.6], [3.0, 0.5, -1.2]], ["via1", "via2"])):
        course, _d, t, v = mod.route([0.0, 0.0, -1.0], [4.0, 0.0, -1.0], [5.0, 0.0, -1.0], None, Planner())
        kf = course["waypoints"]["keyframes"]
        assert list(kf) == ["start", *names, "goal", "goal_hold"] and v == vias and kf["goal_hold"]["t"] == t
        assert seen[-1] == course                                            # measured as it is flown
        ts = [k["t"] for k in kf.values()]
        assert ts == sorted(ts) and all(kf[n]["fo"][0][1:] == [None] * 3 for n in names)


@pytest.mark.skipif(not (FIGS / "fly_to.py").exists(), reason="figs/fly_to.py not in this checkout")
def test_real_single_goal_ends_with_a_hover(tmp_path):
    for f in ("fly_to.py", "figs_pipeline.py"):
        (tmp_path / f).write_text((FIGS / f).read_text())
    mod = ft._module(str(tmp_path / "fly_to.py"), 4.0)
    course, dist, t, vias = mod.route([0.0, 0.0, -1.0], [4.0, 0.0, -1.0], [5.0, 0.0, -1.0], None, None)
    kf = course["waypoints"]["keyframes"]
    assert list(kf) == ["start", "goal", "goal_hold"] and vias == [] and dist == 4.0       # no sparse points: straight
    assert kf["goal_hold"]["t"] == t == pytest.approx(kf["goal"]["t"] + 2.0)
    assert kf["goal_hold"]["fo"] == kf["goal"]["fo"] and kf["goal"]["fo"][0][1] == 0.0
    assert kf["goal_hold"]["fo"] is not kf["goal"]["fo"]
