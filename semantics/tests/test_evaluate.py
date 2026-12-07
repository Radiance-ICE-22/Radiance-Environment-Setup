"""Phase 5 evaluation: multi-instance scoring, failure kinds, aggregation, AUROC, CSV and LaTeX writers."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics import evaluate as E  # noqa: E402


def cand(c, half=0.2, rank=1):
    c = np.asarray(c, float)
    return {"rank": rank, "centroid": c.tolist(), "box": {"lo": (c - half).tolist(), "hi": (c + half).tolist()}}


def test_a_hit_on_any_instance_counts():
    res = {"candidates": [cand([5, 0, 0]), cand([0, 0, 0], rank=2)]}
    sc = E.score_instances(res, [[0, 0, 0], [5.1, 0, 0]])
    assert sc["hit"] and sc["instance"] == 1 and abs(sc["error"] - 0.1) < 1e-9 and sc["rank_of_hit"] == 1
    miss = E.score_instances({"candidates": [cand([3, 0, 0])]}, [[0, 0, 0], [6, 0, 0]])
    assert not miss["hit"] and miss["error"] == 3.0
    assert E.score_instances({"candidates": []}, [[0, 0, 0]])["error"] is None


def test_failure_kinds():
    assert E.failure_kind({"hit": True, "error": 0.1}) is None
    assert E.failure_kind({"hit": False, "error": None}) == "no candidate"
    assert E.failure_kind({"hit": False, "error": 1.2}) == "bad position"
    assert E.failure_kind({"hit": False, "error": 4.0}) == "wrong object"


def test_auroc():
    assert E.auroc([0.9, 0.8], [0.6, 0.5]) == 1.0
    assert E.auroc([0.5], [0.5]) == 0.5
    assert E.auroc([0.6, 0.4], [0.5]) == 0.5
    assert E.auroc([], [0.5]) is None


def recs():
    return [
        {"text": "a", "negative": False, "hit": True, "error": 0.2, "ambiguous": False, "gap_ok": True, "peak": 0.80, "n_candidates": 2, "ms": 700},
        {"text": "b", "negative": False, "hit": True, "error": 0.4, "ambiguous": True, "gap_ok": False, "peak": 0.70, "n_candidates": 1, "ms": 800},
        {"text": "c", "negative": False, "hit": False, "error": 3.0, "ambiguous": False, "gap_ok": True, "peak": 0.65, "n_candidates": 3, "ms": 750},
        {"text": "d", "negative": False, "hit": False, "error": None, "ambiguous": False, "gap_ok": None, "peak": 0.60, "n_candidates": 0, "ms": 760},
        {"text": "n1", "negative": True, "peak": 0.62, "n_candidates": 1, "ambiguous": False, "gap_ok": None, "ms": 740},
        {"text": "n2", "negative": True, "peak": 0.58, "n_candidates": 0, "ambiguous": False, "gap_ok": None, "ms": 720},
    ]


def test_aggregate():
    m = E.aggregate(recs())
    assert m["n_pos"] == 4 and m["n_neg"] == 2 and m["hits"] == 2 and m["hit_rate"] == 0.5
    assert m["error_median_m"] == 0.4                     # over the three with a candidate
    assert m["ambiguous_rate"] == 0.25 and m["feasible_rate"] == 0.5 and m["neg_fp_rate"] == 0.5
    assert m["neg_auroc"] == round((2 + 2 + 2 + 0.0 + 1) / 8, 3)   # 0.8,0.7,0.65 beat both; 0.60 beats 0.58 only
    assert m["failures"] == {"wrong object": 1, "no candidate": 1} and m["query_ms_median"] == 745


def test_csv_and_latex(tmp_path):
    rows = [{"scene": "backroom", "variant": "L-C", **E.aggregate(recs()), "build_min": 3.0, "peak_vram_gb": 7.4, "table_mb": 924.0},
            {"scene": "GTN_lab_v1", "variant": "F-CD", **E.aggregate(recs()), "build_min": None}]
    E.write_csv(rows, tmp_path / "v.csv")
    got = list(csv.reader(open(tmp_path / "v.csv")))
    assert got[0][:3] == ["scene", "variant", "hit_rate"] and got[1][1] == "L-C" and len(got) == 3
    E.write_latex(rows, tmp_path / "v.tex")
    tex = (tmp_path / "v.tex").read_text()
    assert r"\toprule" in tex and "GTN\\_lab\\_v1" in tex and tex.count(r"\midrule") == 2 and "--" in tex


def test_build_cost_of_a_resumed_fmgs_run(tmp_path):
    class T:
        path = tmp_path
        index = {"metrics": {"fmgs": {"steps": 4200, "it_per_s": 2.0, "seconds": 600.0, "peak_vram_mib_device": 7680}}}
    (tmp_path / "clip.f16").write_bytes(b"\0" * 2 ** 20)
    c = E.build_cost(T)
    assert c["build_min"] == 35.0 and c["peak_vram_gb"] == 7.5 and c["table_mb"] == 1.0


def test_parse_variant():
    assert E.parse_variant("L-C") == ("lift", {}, "")
    assert E.parse_variant("L-CD@480") == ("lift", {"dino_diffuse": True, "dino_split": True}, "_w480")
    import pytest
    assert E.parse_variant("F-CD@ms") == ("fmgs", {}, "_ms")
    for bad in ("X", "L-C@Wide!", "L-C@" + "a" * 17):
        with pytest.raises(ValueError):
            E.parse_variant(bad)


def test_eval_dir_keeps_other_sets_out_of_the_phase5_path(tmp_path):
    from types import SimpleNamespace
    import pytest
    run = SimpleNamespace(semantics_dir=tmp_path, run="r1")
    assert E.eval_dir(run) == E.eval_dir(run, "phase5") == tmp_path / "r1" / "eval"
    assert E.eval_dir(run, "phase1_gate") == tmp_path / "r1" / "eval" / "phase1_gate"
    for bad in ("", "..", "a/b", "../x"):
        with pytest.raises(ValueError):
            E.eval_dir(run, bad)


def test_run_variants_on_another_set_leaves_phase5_files_alone(tmp_path, monkeypatch):
    """--set phase1_gate writes eval/phase1_gate/<variant>.json; eval/<variant>.json and --report are untouched."""
    import json
    from types import SimpleNamespace
    from radiance_semantics import annotations, paths, query, store
    run = SimpleNamespace(semantics_dir=tmp_path, run="r1", key="k1", scene_dir=tmp_path,
                          backend_dir=lambda b, s="": tmp_path / "r1" / f"{b}{s}")
    (tmp_path / "r1" / "lift").mkdir(parents=True)
    (tmp_path / "r1" / "lift" / "index.json").write_text("{}")
    phase5 = tmp_path / "r1" / "eval" / "L-C.json"
    phase5.parent.mkdir(parents=True)
    phase5.write_text(json.dumps({"set": "phase5", "metrics": {"hits": 22}}))
    qs = [{"text": "chair", "set": "phase1_gate", "position": [0, 0, 0]},
          {"text": "sofa", "set": "phase5", "position": [1, 1, 1]}]
    monkeypatch.setattr(paths, "find_scene_run", lambda root, scene: run)
    monkeypatch.setattr(annotations, "path_for", lambda r: tmp_path / "queries.json")
    monkeypatch.setattr(annotations, "load", lambda p: {"queries": qs})
    monkeypatch.setattr(store, "read_table", lambda d: SimpleNamespace(index={"key": "k1"}))
    monkeypatch.setattr(query, "TextEncoder", lambda: SimpleNamespace(_key=(None, None)))
    monkeypatch.setattr(E, "load_scene", lambda d: None)
    seen = []
    monkeypatch.setattr(E, "evaluate", lambda t, sc, q, enc, s, log, **kw: seen.extend(x["text"] for x in q) or recs())
    monkeypatch.setattr(E, "build_cost", lambda t, m: {})
    E.run_variants(tmp_path, "backroom", ["L-C"], "phase1_gate", log=lambda _: None)
    assert seen == ["chair"]
    out = json.loads((tmp_path / "r1" / "eval" / "phase1_gate" / "L-C.json").read_text())
    assert out["set"] == "phase1_gate"
    assert json.loads(phase5.read_text())["metrics"]["hits"] == 22                 # the Phase 5 result survives
    assert E.report_rows(tmp_path, ["backroom"], ["L-C"])[0]["hits"] == 22
    assert E.report_rows(tmp_path, ["backroom"], ["L-C"], "phase1_gate")[0]["hits"] == out["metrics"]["hits"]


def test_accept_curve_counts_hits_wrong_goals_and_absent_firing():
    R = lambda neg, peak, hit=False, n=1: {"negative": neg, "peak": peak, "hit": hit, "n_candidates": n}  # noqa: E731
    recs = [R(False, 0.80, True), R(False, 0.70, True), R(False, 0.65, False), R(False, 0.60, True),
            R(False, 0.90, False, n=0),                                   # no candidate: never accepted
            R(True, 0.68), R(True, 0.58), R(True, 0.95, n=0)]
    pts, s = E.accept_curve(recs)
    assert [p["t"] for p in pts] == [None, 0.8, 0.7, 0.68, 0.65, 0.6, 0.58]
    assert pts[-1] == {"t": 0.58, "hits": 3, "wrong": 1, "fire": 2}
    assert s["hits_at_0_absent"] == 2 and s["hits_at_10pct_absent"] == 2      # floor(0.3) = 0 firing allowed
    # hit rate vs absent rate: (0, 0.4) → (1/3, 0.4) → (1/3, 0.6) → (2/3, 0.6) → (1, 0.6)
    assert abs(s["hit_auc"] - (0.4 / 3 + 0.6 * 2 / 3)) < 1e-3
    perfect = [R(False, 0.9, True), R(True, 0.6)]
    assert E.accept_curve(perfect)[1]["hit_auc"] == 1.0


def test_aggregate_reports_the_curve_summary():
    m = E.aggregate([dict(r, error=0.1, ambiguous=False, gap_ok=True, ms=1) if not r["negative"] else dict(r, ms=1)
                     for r in [{"negative": False, "peak": 0.7, "hit": True, "n_candidates": 1},
                               {"negative": True, "peak": 0.6, "n_candidates": 1}]])
    assert m["hits_at_0_absent"] == 1 and m["hit_auc"] == 1.0


def test_pool_splits_keep_synonyms_together_and_cover_both_kinds():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import pool_freeze as PF
    qs = [{"group": g} for g in "abcdefghi"] + [{"group": "a"}] + [{"group": n, "negative": True} for n in "xyz"]
    sp = PF.assign_splits(qs, "scene")
    assert sp == PF.assign_splits(qs, "scene")                                  # deterministic
    assert sum(sp[g] == "dev" for g in "abcdefghi") == 3 and sum(sp[g] == "dev" for g in "xyz") == 1


def test_install_replaces_only_its_own_set_and_needs_a_frozen_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import pool_freeze as PF
    data = {"queries": [{"text": "a", "set": "phase5"}, {"text": "b", "set": "pool"}, {"text": "old", "set": "pool2"}]}
    doc = {"pool2": {"status": "frozen 2026-12-08"}, "queries": [{"text": "c", "set": "pool2"}, {"text": "a", "set": "pool2"}]}
    out = PF.install_set(data, doc, "pool2")
    assert [(q["text"], q["set"]) for q in out["queries"]] == [("a", "phase5"), ("b", "pool"), ("c", "pool2"), ("a", "pool2")]
    with pytest.raises(SystemExit):
        PF.install_set(data, {"pool2": {"status": "draft"}, "queries": []}, "pool2")
    with pytest.raises(SystemExit):
        PF.install_set(data, {"pool2": {"status": "frozen"}, "queries": [{"text": "x", "set": "pool"}]}, "pool2")


def test_box_rule_is_a_superset_of_the_old_rule():
    box = {"lo": [-0.2, -1.0, -1.0], "hi": [0.2, 1.0, 0.0]}           # a 2 m long object annotated at its middle
    far_end = {"candidates": [cand([0.0, 0.95, -0.5])]}                 # centroid on its far end: 0.95 m from the point
    sc = E.score_instances(far_end, [[0, 0, -0.5]], [box])
    assert not sc["hit"] and sc["hit_box"] and sc["error_box"] == 0.0 and sc["rank_of_hit_box"] == 1
    just_off = {"candidates": [cand([0.0, 1.7, -0.5])]}                 # 0.7 m beyond the box end
    sc = E.score_instances(just_off, [[0, 0, -0.5]], [box])
    assert not sc["hit"] and sc["hit_box"] and abs(sc["error_box"] - 0.7) < 1e-9
    assert not E.score_instances({"candidates": [cand([0.0, 1.9, -0.5])]}, [[0, 0, -0.5]], [box])["hit_box"]
    near = {"candidates": [cand([0.1, 0, -0.5])]}                       # old hit stays a box hit; no box = old rule
    assert E.score_instances(near, [[0, 0, -0.5]], [box])["hit_box"]
    assert E.score_instances(far_end, [[0, 0, -0.5]])["hit_box"] is False


def test_accept_curve_can_count_box_hits():
    R = [{"negative": False, "peak": 0.7, "hit": False, "hit_box": True, "n_candidates": 1},
         {"negative": True, "peak": 0.6, "n_candidates": 1}]
    assert E.accept_curve(R)[0][-1]["hits"] == 0 and E.accept_curve(R, hit_key="hit_box")[0][-1]["hits"] == 1


def test_select_queries_folded_is_phase5_plus_both_pool_splits():
    qs = [{"text": "a", "set": "phase5", "position": [0, 0, 0]}, {"text": "b", "set": "pool", "split": "dev", "position": [0, 0, 0]},
          {"text": "c", "set": "pool", "split": "test", "negative": True}, {"text": "d", "set": "pool", "split": "dev", "position": None},
          {"text": "e", "set": "phase1_gate", "position": [0, 0, 0]}]
    assert [q["text"] for q in E.select_queries(qs, "folded")] == ["a", "b", "c"]          # d is not placed
    assert [q["text"] for q in E.select_queries(qs, "pool", "test")] == ["c"]
    assert [q["text"] for q in E.select_queries(qs)] == ["a"]


def test_evaluate_with_the_goal_check_scores_the_reranked_goal_and_counts_rejections(monkeypatch):
    """The verifier re-ranks (relevancy #2 becomes the goal) and accepts or rejects; the record and the metrics follow it."""
    def fake_query(table, scene, text, enc, s):
        c = lambda x, r, sc: dict(cand([x, 0, 0], rank=r), approach=[0, 0, 0], gap=1.0, gap_ok=True, n=10, score=sc)  # noqa: E731
        cs = [] if text == "nothing" else [c(5, 1, 1.0), c(0, 2, 0.9)]
        return {"candidates": cs, "peak": 0.6, "tau": 0.55, "ambiguous": False, "margin": None}

    class FakeVerifier:
        def apply(self, res, scene_dir, text, s):
            assert scene_dir == "SCENE" and s.verify
            if res["candidates"] and text != "toaster":
                res["candidates"] = res["candidates"][::-1]
                for r, c in enumerate(res["candidates"]):
                    c["rank"], c["owl"] = r + 1, 0.5
            acc = text not in ("tripod", "toaster")
            res["verify"] = {"available": True, "accepted": acc, "accept_score": 0.2 if acc else 0.01,
                             "chosen_relevancy_rank": 2 if text != "toaster" else 1}
            res["accepted"] = acc
            return res
    monkeypatch.setattr(E, "run_query", fake_query)
    qs = [{"text": "chest", "position": [0, 0, 0]},                   # re-ranked to the right object, accepted
          {"text": "tripod", "position": [0, 0, 0]},                  # right goal, rejected
          {"text": "toaster", "negative": True},                      # absent, rejected (clean)
          {"text": "fan", "negative": True},                          # absent, accepted (fires)
          {"text": "lamp", "position": [5, 0, 0]}]                    # re-ranked away from the right object, accepted: wrong
    recs = E.evaluate(None, None, qs, None, E.Settings(), log=lambda _: None, verifier=FakeVerifier(), scene_dir="SCENE")
    r = {x["text"]: x for x in recs}
    assert r["chest"]["hit_box"] and r["chest"]["accepted"] and r["chest"]["relevancy_rank"] == 2
    assert r["chest"]["top"]["owl"] == 0.5
    assert r["tripod"]["hit_box"] and not r["tripod"]["accepted"]
    assert not r["lamp"]["hit_box"] and r["lamp"]["accepted"]
    v = E.aggregate(recs)["verified"]
    assert (v["right_goals"], v["accepted_right"], v["accepted_wrong"], v["rejected_right"], v["absent_accepted"]) == (2, 1, 1, 1, 1)
    assert v["n_pos"] == 3 and v["n_neg"] == 2 and v["reranked"] == 4
    assert v["hits_at_0_absent"] == 0                                 # the absent "fan" (0.2) ties the only accepted hit


def test_evaluate_without_a_verifier_accepts_every_candidate(monkeypatch):
    monkeypatch.setattr(E, "run_query", lambda t, sc, text, enc, s: {"candidates": [dict(cand([0, 0, 0]), approach=[0, 0, 0], gap=1.0,
                        gap_ok=True, n=3, score=1.0)], "peak": 0.6, "tau": 0.55, "ambiguous": False, "margin": None})
    recs = E.evaluate(None, None, [{"text": "x", "position": [0, 0, 0]}, {"text": "y", "negative": True}], None, E.Settings(),
                      log=lambda _: None)
    assert all(r["accepted"] and not r["verified"] for r in recs)
    assert E.aggregate(recs)["verified"] is None
