"""OWLv2 verifier (CPU): projection of a course-frame box, matching of precomputed OWLv2 boxes, scoring."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.verify import ENCLOSE, OwlVerifier, iou_many, match_boxes  # noqa: E402


def scene(tmp_path, boxes, emb, shift=0.0, scale=10.0, depth=None):
    """One 640x480 camera at the origin looking down splat −z (course +z is 'down', so course z>0 is in front)."""
    tf = {"fl_x": 500.0, "fl_y": 500.0, "cx": 320.0, "cy": 240.0, "w": 640, "h": 480,
          "frames": [{"file_path": "images/f0.png", "transform_matrix": np.eye(4).tolist()}]}
    (tmp_path / "transforms.json").write_text(json.dumps(tf))
    d = tmp_path / "semantics" / "owlv2" / "frames"
    d.mkdir(parents=True)
    n = len(boxes)
    np.savez(d / "f0.npz", boxes=np.asarray(boxes, np.float32), emb=np.asarray(emb, np.float16),
             shift=np.full(n, shift, np.float32), scale=np.full(n, scale, np.float32), objectness=np.zeros(n, np.float32))
    if depth is not None:
        (tmp_path / "semantics" / "owlv2" / "depth").mkdir()
        np.save(tmp_path / "semantics" / "owlv2" / "depth" / "f0.npy", np.full((120, 160), depth, np.float16))
    return OwlVerifier(tmp_path, max_views=2)


def test_iou_many():
    iou, inside, rel = iou_many(np.array([0, 0, 10, 10.]), np.array([[0, 0, 10, 10.], [5, 5, 15, 15.], [2, 2, 4, 4.]]))
    assert abs(iou[0] - 1) < 1e-9 and abs(iou[1] - 25 / 175) < 1e-9 and inside[2] == 1.0 and abs(rel[2] - 0.04) < 1e-9


def test_enclosing_owl_box_matches_a_fragment_unless_off_or_too_large():
    """A fragment (a lamp pole's top) projects to a small box inside the OWLv2 box of the whole object: IoU is low and
    the OWLv2 box is not inside the projected one, so only the enclosing clause (11 Dec 2026, off by default) matches it."""
    frag = np.array([300, 200, 340, 240.])                          # 40 x 40
    B = np.array([[280, 180, 400, 330.],                            # contains it, 6.2 x its area
                  [0, 0, 640, 480.],                                # contains it, but 192 x its area (whole frame)
                  [330, 230, 380, 280.]])                           # overlaps a corner only
    assert list(match_boxes(frag, B, enclose=ENCLOSE)) == [0]
    assert list(match_boxes(frag, B)) == []


def test_score_matches_the_owl_box_over_the_projected_candidate(tmp_path):
    q = np.zeros(4, np.float32); q[0] = 1.0
    # a 0.4 m cube 4 m in front, centred: projects to about x 295..345, y 215..265 (box spans z 3.8..4.2)
    cand = {"centroid": [0.0, 0.0, 4.0], "box": {"lo": [-0.2, -0.2, 3.8], "hi": [0.2, 0.2, 4.2]}}
    good = [[290, 210, 350, 270], [0, 0, 60, 60]]
    v = scene(tmp_path, good, [[1, 0, 0, 0], [0, 1, 0, 0]], shift=-0.5, scale=10.0)
    r = v.score(cand, q)
    assert len(r["views"]) == 1 and abs(r["score"] - 1 / (1 + np.exp(-5.0))) < 1e-3   # sigmoid((1 - 0.5) * 10)


def test_unmatched_or_occluded_views_score_zero_or_are_skipped(tmp_path):
    q = np.array([1, 0, 0, 0], np.float32)
    cand = {"centroid": [0.0, 0.0, 4.0], "box": {"lo": [-0.2, -0.2, 3.8], "hi": [0.2, 0.2, 4.2]}}
    v = scene(tmp_path, [[0, 0, 60, 60]], [[1, 0, 0, 0]])                         # the only box is elsewhere
    assert v.score(cand, q)["score"] == 0.0
    v2 = scene(tmp_path / "occ", [[290, 210, 350, 270]], [[1, 0, 0, 0]], depth=1.0) if (tmp_path / "occ").mkdir() is None else None
    assert v2.score(cand, q)["views"] == []                                        # splat surface 1 m away hides it


def test_contrast_against_a_vocabulary_ignores_synonyms(tmp_path):
    """The box looks like e1 ("microwave"); the query e0 ("toaster") is partly similar. Against a vocabulary holding
    e1 the contrast is negative; a vocabulary label that is a near-synonym of the query is ignored."""
    q = np.array([1, 0, 0, 0], np.float32)
    cand = {"centroid": [0.0, 0.0, 4.0], "box": {"lo": [-0.2, -0.2, 3.8], "hi": [0.2, 0.2, 4.2]}}
    e = np.array([0.6, 0.8, 0, 0], np.float32)                      # box embedding: closer to e1 than to e0
    v = scene(tmp_path, [[290, 210, 350, 270]], [e], shift=0.0, scale=10.0)
    assert "contrast" not in v.score(cand, q)                       # no vocabulary: plain score
    vocab = tmp_path / "vocab.npz"
    np.savez(vocab, texts=np.array(["microwave", "toaster oven"]),
             emb=np.array([[0, 1, 0, 0], [0.95, 0.31, 0, 0]], np.float32))     # second is a synonym of the query
    v = OwlVerifier(tmp_path, max_views=2, vocab=vocab, syn_cos=0.8)
    r = v.score(cand, q)
    assert abs(r["contrast"] - (6.0 - 8.0)) < 0.05                  # 10·0.6 − 10·0.8 (fp16 box embedding)
    assert r["score"] == v.score(cand, q)["score"]


def test_verify_result_reranks_and_accepts():
    """The default query path: the candidate with the best (score ratio)^0.5 × OWLv2 becomes rank 1, and the goal is
    accepted only if peak × OWLv2 × σ(contrast) clears the threshold."""
    from radiance_semantics.query import Settings
    from radiance_semantics.verify import QueryVerifier, verify_result

    class FakeVer:
        vocab = ["a"]

        def __init__(self, table):
            self.t = table

        def score(self, c, q):
            owl, con = self.t[c["id"]]
            return {"score": owl, "contrast": con, "views": [1, 2]}

    def res(peak):
        return {"peak": peak, "candidates": [{"id": 0, "rank": 1, "score": 10.0}, {"id": 1, "rank": 2, "score": 4.0}]}

    s = Settings()
    r = verify_result(res(0.6), FakeVer({0: (0.01, -2.0), 1: (0.4, 1.5)}), None, s)
    assert [c["id"] for c in r["candidates"]] == [1, 0] and r["candidates"][0]["relevancy_rank"] == 2
    acc = 0.6 * 0.4 / (1 + np.exp(-1.5))
    assert r["verify"]["chosen_relevancy_rank"] == 2 and abs(r["verify"]["accept_score"] - acc) < 1e-4 and r["accepted"]
    r = verify_result(res(0.6), FakeVer({0: (0.30, -2.0), 1: (0.05, 0.0)}), None, s)   # look-alike: loses to the vocabulary
    assert r["candidates"][0]["id"] == 0 and not r["accepted"]
    r = verify_result({"peak": 0.5, "candidates": []}, FakeVer({}), None, s)
    assert r["accepted"] is False and r["verify"]["accept_score"] is None
    off = QueryVerifier().apply(res(0.6), "/nonexistent", "x", Settings(verify=False))
    assert off["verify"]["available"] is False and off["accepted"] is True
    none = QueryVerifier().apply(res(0.6), "/nonexistent", "x", s)                   # no OWLv2 features: unverified
    assert none["verify"]["available"] is False and "owlv2" in none["verify"]["reason"]


def test_a_phrase_longer_than_owlv2_reads_is_cut_not_an_error():
    """Until 24 Dec 2026 a phrase over 16 tokens crashed the default query (CLI, Galley, Fly to)."""
    torch = pytest.importorskip("torch")
    from radiance_semantics import verify as V
    seen = {}

    class Tower:
        def get_text_features(self, input_ids, attention_mask):
            seen["shape"] = tuple(input_ids.shape)
            return torch.ones(len(input_ids), 4)

    def proc(text, return_tensors, padding, truncation, max_length):
        ids = [t.split()[:max_length] for t in text]
        n = max(map(len, ids))
        return {k: torch.ones(len(ids), n, dtype=torch.long) for k in ("input_ids", "attention_mask")}
    enc = V.OwlTextEncoder()
    enc._m = (proc, type("M", (), {"owlv2": Tower()})())
    assert enc.encode(["word " * 40]).shape == (1, 4) and seen["shape"][1] == V.MAX_TOKENS
