"""VLM judge in the goal check (radiance_semantics/judge.py), with a stand-in server: no model needed."""
import sys

import numpy as np
import pytest
from PIL import Image

from radiance_semantics import judge as J
from radiance_semantics.query import Settings

FAKE = '''import json, sys
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    if r["text"] == "die": sys.exit(3)
    if r["text"] == "bad": print(json.dumps({"id": r["id"], "error": "ValueError: x"}), flush=True); continue
    if r.get("colour"): print(json.dumps({"id": r["id"], "p": [{"red": 0.9}.get(r["colour"], 0.05)] * len(r["crops"])}), flush=True); continue
    print(json.dumps({"id": r["id"], "p": [0.2, 0.9, 0.7][:len(r["crops"])]}), flush=True)
'''


@pytest.fixture
def fake(tmp_path):
    p = tmp_path / "server.py"
    p.write_text(FAKE)
    j = J.VlmJudge(python=sys.executable, cache="x", server=p)
    yield j
    j.close()


def result(acc, t=0.072):
    return {"candidates": [{"id": 0}] if acc is not None else [], "accepted": bool(acc is not None and acc >= t),
            "verify": {"available": True, "accept_score": acc, "threshold": t, "accepted": bool(acc is not None and acc >= t), "ms": 1}}


def test_the_judge_decides_on_the_mean_of_the_best_two_views(fake, monkeypatch):
    monkeypatch.setattr(J, "goal_crops", lambda v, c: [b"a", b"b", b"c"])
    r = J.judge_result(result(0.06), None, fake, "cart", Settings())           # 0.06 × 0.8 ≥ 0.03725, though under 0.072
    v = r["verify"]
    assert r["accepted"] and v["accepted"] and v["judge"]["p"] == 0.8 and v["accept_score"] == 0.048
    assert v["owl_score"] == 0.06 and v["threshold"] == 0.03725
    monkeypatch.setattr(J, "goal_crops", lambda v, c: [b"a"])                  # P(yes) 0.2 rejects what OWLv2 accepted
    assert not J.judge_result(result(0.15), None, fake, "cart", Settings())["accepted"]
    monkeypatch.setattr(J, "goal_crops", lambda v, c: [])                      # no view of it: no evidence
    assert not J.judge_result(result(0.5), None, fake, "cart", Settings())["accepted"]


def test_a_hopeless_goal_is_rejected_without_asking():
    r = J.judge_result(result(0.03), None, None, "cart", Settings())
    assert not r["accepted"] and r["verify"]["judge"] == {"available": True, "asked": False} and r["verify"]["accept_score"] == 0.03
    assert not J.judge_result(result(None), None, None, "cart", Settings())["accepted"]


def test_without_the_judge_the_owlv2_check_decides_and_says_so(fake, monkeypatch):
    monkeypatch.setattr(J, "goal_crops", lambda v, c: [b"a"])
    none = J.VlmJudge(python="/nonexistent/python", cache="x")
    for j, text, why in ((none, "cart", "not installed"), (fake, "bad", "ValueError")):
        for acc, ok in ((0.08, True), (0.06, False)):
            r = J.judge_result(result(acc), None, j, text, Settings())
            assert r["accepted"] is ok and r["verify"]["threshold"] == 0.072 and r["verify"]["accept_score"] == acc
            assert r["verify"]["judge"]["available"] is False and why in r["verify"]["judge"]["reason"]


def test_a_crashed_judge_is_restarted_after_a_pause(fake, monkeypatch):
    with pytest.raises(J.JudgeUnavailable, match="code 3"):
        fake.ask("die", [b"a"])
    with pytest.raises(J.JudgeUnavailable, match="code 3"):                    # still paused
        fake.ask("cart", [b"a"])
    monkeypatch.setattr(J, "RETRY_AFTER", 0.0)
    assert fake.ask("cart", [b"a"]) == [0.2]


def test_a_judge_that_does_not_answer_in_time_is_dropped(tmp_path, monkeypatch):
    p = tmp_path / "slow.py"
    p.write_text("import time\ntime.sleep(30)\n")
    monkeypatch.setattr(J, "LOAD_TIMEOUT", 0.3)
    j = J.VlmJudge(python=sys.executable, cache="x", server=p)
    with pytest.raises(J.JudgeUnavailable, match="no answer"):
        j.ask("cart", [b"a"])
    assert j._p is None


def test_crop_is_square_around_the_box_and_outlined():
    im = Image.fromarray(np.zeros((480, 640, 3), np.uint8))
    c = J.crop(im, [300, 200, 340, 220])
    assert c.size == (512, 512)                                              # 80 px → 512
    a = np.asarray(c)
    assert tuple(a[256, 129]) == (255, 0, 0) and tuple(a[256, 256]) == (0, 0, 0)


def test_split_colour_takes_only_the_colour_of_the_object_itself():
    assert J.split_colour("red tool chest") == ("red", "tool chest") and J.split_colour("tall Gray box") == ("grey", "tall box")
    assert J.split_colour("black shelf on wheels") == ("black", "shelf on wheels")
    for t in ("whiteboard", "black and white marker", "table with a white cloth", "an orange", "cart", "blackboard"):
        assert J.split_colour(t) is None, t


def test_colour_check_rejects_a_wrong_colour_and_is_off_by_default(fake, monkeypatch):
    seen = []
    monkeypatch.setattr(J, "goal_crops", lambda v, c, pad=J.PAD, outline=True: seen.append((pad, outline)) or [b"a", b"b", b"c"])
    assert J.judge_result(result(0.2), None, fake, "blue cup", Settings())["accepted"] and seen == [(J.PAD, True)]
    s = Settings(judge_colour=True)
    r = J.judge_result(result(0.2), None, fake, "blue cup", s)
    assert not r["accepted"] and not r["verify"]["accepted"] and seen[-1] == (1.0, False)
    assert r["verify"]["judge"]["colour"] == {"word": "blue", "share": 0.05, "min": J.COLOUR_MIN}
    r = J.judge_result(result(0.2), None, fake, "red cup", s)
    assert r["accepted"] and r["verify"]["judge"]["colour"]["share"] == 0.9
    n = len(seen)
    assert "colour" not in J.judge_result(result(0.2), None, fake, "cup", s)["verify"]["judge"]          # no colour named
    assert "colour" not in J.judge_result(result(0.04), None, fake, "blue cup", s)["verify"]["judge"] and len(seen) == n + 2   # rejected already
