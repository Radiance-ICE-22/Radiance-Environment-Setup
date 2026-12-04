"""OWLv2 verifier (CPU): projection of a course-frame box, matching of precomputed OWLv2 boxes, scoring."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_semantics.verify import OwlVerifier, iou_many  # noqa: E402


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
