"""Phase 6 end to end: Fly to jobs and run readers, with a fake fly_to.py; the real parser from figs/fly_to.py."""
from __future__ import annotations

import json
import shutil
import textwrap
import time
from pathlib import Path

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
        {"instruction": "go near a whiteboard", "phrase": "whiteboard", "name": "fly_whiteboard"}
    r = client.post("/api/jobs/flyto", json={"instruction": "fly to the", "scene": "backroom"})
    assert r.status_code == 400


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
