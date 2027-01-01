import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from radiance_semantics import annotations as A
from radiance_semantics import query as Q
from radiance_semantics.lift import normalise_rows

pytest.importorskip("scipy")


def test_relevancy_matches_lerf_formula():
    rng = np.random.default_rng(0)
    f = normalise_rows(rng.normal(size=(20, 8)))
    q = normalise_rows(rng.normal(size=(1, 8)))[0]
    negs = normalise_rows(rng.normal(size=(3, 8)))
    w = np.ones(20)
    w[5] = 0
    rel = Q.relevancy(f.astype(np.float16), w, q, negs, chunk=7)
    sq = f @ q
    sn = f @ negs.T
    soft = np.exp(10 * sq)[:, None] / (np.exp(10 * sq)[:, None] + np.exp(10 * sn))
    exp = soft.min(1)
    exp[5] = 0
    assert np.allclose(rel, exp, atol=2e-3)                 # fp16 input


def test_voxel_labels_split_two_blobs():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 0.05, size=(100, 3))
    b = rng.normal(0, 0.05, size=(100, 3)) + [1.0, 0, 0]
    lab, k, vox = Q.voxel_labels(np.vstack([a, b]), voxel=0.1)
    assert k >= 2 and len(set(lab[:100])) == 1 and len(set(lab[100:])) == 1 and lab[0] != lab[150]


class FakeEncoder:
    """Text → fixed unit vectors: the query vector is e0, negatives e1..e7 (any further negatives repeat e7,
    which nothing in the synthetic tables matches)."""

    def encode(self, texts):
        out = np.zeros((len(texts), 8), np.float32)
        for i in range(len(texts)):
            out[i, min(i, 7)] = 1.0
        return out


class Tab:
    def __init__(self, clip, weight, geom):
        self.clip, self.weight, self.geom = clip, weight, geom
        self.n = len(clip)


def synthetic_table():
    """Two objects that match the query (a big one at x=2, a small one at x=-2) and background."""
    rng = np.random.default_rng(2)
    big = rng.normal(0, 0.08, (300, 3)) + [2.0, 0.0, 0.5]
    small = rng.normal(0, 0.05, (60, 3)) + [-2.0, 1.0, 0.5]
    bg = rng.uniform(-3, 3, (2000, 3))
    pts = np.vstack([big, small, bg])
    clip = np.zeros((len(pts), 8), np.float32)
    clip[:360, 0] = 1.0                                    # matches the query (e0)
    clip[360:, 1] = 1.0                                    # looks like "object"
    clip = normalise_rows(clip + rng.normal(0, 0.05, clip.shape))
    geom = np.hstack([pts, np.full((len(pts), 1), 0.9), np.full((len(pts), 1), 0.02)]).astype(np.float32)
    return Tab(clip.astype(np.float16), np.ones(len(pts), np.float32), geom)


def cams(h=1.5):
    """Cameras on a ring at z=h looking at the origin."""
    c2w = []
    for t in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        pos = np.array([4 * np.cos(t), 4 * np.sin(t), h])
        back = pos / np.linalg.norm(pos)                  # OpenGL: camera z axis points away from the target
        right = np.cross([0, 0, 1.0], back)
        right /= np.linalg.norm(right)
        up = np.cross(back, right)
        c2w.append(np.column_stack([right, up, back, pos]))
    return np.array(c2w)


def test_run_query_ranks_big_object_first_with_feasible_approach():
    tab = synthetic_table()
    sparse = np.random.default_rng(3).uniform(-3, 3, (3000, 3)) * [1, 1, 0] + [0, 0, -0.5]   # floor-ish points
    scene = Q.Scene(cam_c2w=cams(), sparse_xyz=sparse)
    s = Q.Settings(standoff=1.0, margin=0.5, approach_search=False)          # the point before the search (tested below)
    res = Q.run_query(tab, scene, "big thing", FakeEncoder(), s)
    c = res["candidates"]
    assert len(c) == 2 and c[0]["n"] > c[1]["n"]
    assert np.allclose(c[0]["centroid"], [2.0, 0.0, -0.5], atol=0.05)          # course frame: y, z flipped
    assert np.allclose(c[1]["centroid"], [-2.0, -1.0, -0.5], atol=0.05)
    a = Q.to_splat(np.array(c[0]["approach"]))
    lo, hi = scene.camera_box(s.margin)
    assert np.all(a >= lo - 1e-9) and np.all(a <= hi + 1e-9)
    horiz = np.linalg.norm(a[:2] - np.array(c[0]["centroid_splat"])[:2])
    assert 0.3 < horiz <= 1.0 + 1e-6 and abs(a[2] - 1.5) < 1e-9     # towards the cameras, at their height
    assert np.allclose(lo[2], 1.5) and np.allclose(hi[2], 1.5)       # flat capture: z falls back to the cameras
    assert c[0]["gap"] is not None and res["margin"] > 0.5 and not res["ambiguous"]
    sc = Q.score_against(res, [2.1, 0.05, -0.45])
    assert sc["hit"] and sc["rank_of_hit"] == 1
    miss = Q.score_against(res, [-2.0, -1.0, -0.5])
    assert not miss["hit"] and miss["rank_of_hit"] == 2


def test_approach_point_moves_only_when_it_is_tight_or_blocked():
    tab, s = synthetic_table(), Q.Settings()
    tab.geom = tab.geom[:360].copy()                        # the two objects, nothing else solid
    tab.clip, tab.weight = tab.clip[:360], tab.weight[:360]
    far = np.array([[50.0, 50.0, 0.0]] * 5)
    run = lambda sparse, tab=tab, s=s: Q.run_query(tab, Q.Scene(cam_c2w=cams(0.6), sparse_xyz=sparse), "big thing",  # noqa: E731
                                                   FakeEncoder(), s)["candidates"][0]
    free = run(far)
    assert free["approach_moved"] == 0 and free["sees_goal"] and free["gap_ok"]
    assert free["approach"] == run(far, s=Q.Settings(approach_search=False))["approach"]
    a = Q.to_splat(np.array(free["approach"]))
    tight = np.vstack([far, a + np.random.default_rng(1).normal(0, 0.05, (40, 3))])        # clutter where it would hover
    assert run(tight, s=Q.Settings(approach_search=False))["gap_ok"] is False
    c = run(tight)
    assert c["gap"] >= 2 * s.min_gap and c["sees_goal"] and 0 < c["approach_moved"] < 1.5
    b = Q.to_splat(np.array(c["approach"]))
    lo, hi = Q.Scene(cam_c2w=cams(0.6)).camera_box(s.margin)
    assert np.all(b >= lo - 1e-3) and np.all(b <= hi + 1e-3)
    cen = np.array(free["centroid_splat"])                  # a solid board between the hover point and the object
    y, z = np.meshgrid(np.arange(-0.6, 0.6, 0.02), np.arange(-0.6, 0.6, 0.02))
    board = np.column_stack([np.full(y.size, (0.6 * cen + 0.4 * a)[0]), cen[1] + y.ravel(), (0.6 * cen + 0.4 * a)[2] + z.ravel()])
    clip = np.zeros((len(board), 8), np.float16)
    clip[:, 1] = 1
    wall = Tab(np.vstack([tab.clip, clip]), np.ones(360 + len(board), np.float32), np.vstack([
        tab.geom, np.hstack([board, np.full((len(board), 1), 0.9), np.full((len(board), 1), 0.02)])]).astype(np.float32))
    c = run(far, tab=wall)
    assert c["approach_moved"] > 0 and c["sees_goal"]
    assert free["view"] >= s.good_view
    crowded = Q.run_query(tab, Q.Scene(cam_c2w=cams(0.6), sparse_xyz=np.random.default_rng(2).uniform(-5, 5, (200000, 3))),
                          "big thing", FakeEncoder(), s)["candidates"][0]
    assert crowded["approach"] == free["approach"] and crowded["gap_ok"] is False       # nowhere to go: unchanged, still flagged


def test_approach_point_prefers_clearance_in_small_steps():
    """A usable point with little clearance moves to a clearer one; a point a few mm short of a step still beats one that
    is much tighter (the cart, 1 Jan 2027: 0.291 m lost to 0.154 m because the step was 0.30 m)."""
    s, solid, cen = Q.Settings(), Q.SolidGrid(np.zeros((0, 5))), np.array([0.0, 0.0, 1.0])
    box, a = (cen - 0.1, cen + 0.1), np.array([1.0, 0.0, 1.0])
    cam = np.tile(np.eye(4), (4, 1, 1))
    cam[:, :3, 3] = [[-4, -4, 1], [4, 4, 1], [-4, 4, 1], [4, -4, 1]]

    class Near:                                             # clearance as a function of the place
        n = 99

        def __init__(self, f):
            self.f = f

        def query(self, P, k):
            d = np.array([self.f(p) for p in np.atleast_2d(P)]) + s.body_radius
            return (np.repeat(d[:, None], k, 1) if np.ndim(P) == 2 else np.full(k, d[0])), None

    def run(f, **k):
        sc = Q.Scene(cam_c2w=cam, sparse_xyz=np.zeros((9, 3)))
        sc.kdtree = lambda: Near(f)
        return Q.find_approach(a, cen, box, sc, solid, Q.Settings(**k))

    for g in (0.25, 0.29, 1.0):                             # enough clearance: it stays
        assert run(lambda p: g)[2] == 0
    assert run(lambda p: 0.16)[2] == 0                      # nowhere better: it stays, still usable
    p, v, m = run(lambda p: 0.16 + 0.5 * p[1])              # clearer towards +y: as far as 0.30 m, not further
    assert 0.30 <= 0.16 + 0.5 * p[1] < 0.40 and v >= s.good_view and 0.2 < m < 0.6
    assert run(lambda p: 0.16 + 0.5 * p[1], good_gap=0.15)[2] == 0
    p, _, m = run(lambda p: 0.291 if p[1] > 0.5 else 0.10)  # too tight, and the best there is misses 0.30 m by 9 mm
    assert p[1] > 0.5 and m > 0.4
    p, _, _ = run(lambda p: 0.291 if p[1] > 0.5 else 0.154)
    assert p[1] > 0.5
    p, _, _ = run(lambda p: 0.22 if p[1] > 0.5 else 0.10)   # only 0.22 m anywhere: taken, above min_gap
    assert p[1] > 0.5
    assert run(lambda p: 0.10)[2] == 0                      # nothing usable: unchanged


def test_approach_point_keeps_the_object_in_the_level_camera():
    tab, s, far = synthetic_table(), Q.Settings(), np.array([[50.0, 50.0, 0.0]] * 5)
    tab.geom, tab.clip, tab.weight = tab.geom[:360].copy(), tab.clip[:360], tab.weight[:360]
    run = lambda h, **k: Q.run_query(tab, Q.Scene(cam_c2w=cams(h), sparse_xyz=far), "big thing", FakeEncoder(),  # noqa: E731
                                     Q.Settings(**k))["candidates"][0]
    low = run(1.2)                                          # the drone must stay at 1.2 m, the object is at 0.5 m
    a, cen = Q.to_splat(np.array(low["approach"])), np.array(low["centroid_splat"])
    ahead = np.linalg.norm((cen - a)[:2]) - Q.CAMERA_FORWARD
    assert low["approach_moved"] > 0.5 and low["sees_goal"] and low["view"] >= s.good_view
    assert abs(cen[2] - a[2]) <= Q.CAMERA_TAN[1] * ahead    # its centre is inside the frame, and it was not from 1 m
    before = Q.to_splat(np.array(run(1.2, approach_search=False)["approach"]))
    box = (Q.to_splat(np.array([low["box"]["lo"], low["box"]["hi"]])).min(0), Q.to_splat(np.array([low["box"]["lo"], low["box"]["hi"]])).max(0))
    assert Q.view_share(before, cen, box, Q.solid_grid(tab))[0] == 0
    high = run(4.0)                                         # 3.5 m above it: never in the frame, so it stays and is flagged
    assert high["sees_goal"] is False and high["view"] == 0 and high["approach_moved"] == 0
    assert high["approach"] == run(4.0, approach_search=False)["approach"]


def test_solid_grid_blocks_only_where_gaussians_are_opaque_and_small():
    g = np.array([[0, 0, 0, 0.9, 0.02], [1, 0, 0, 0.1, 0.02], [2, 0, 0, 0.9, 3.0], [3, 0, 0, 0.9, 0.02]], np.float32)
    grid = Q.SolidGrid(g)
    assert grid(g[:, :3].astype(float)).tolist() == [True, False, False, True]
    assert not grid(np.array([[0.5, 0.0, 0.0], [99.0, 0.0, 0.0], [-99.0, 5.0, 5.0]])).any()       # empty, or outside the grid
    assert not Q.SolidGrid(np.zeros((0, 5)))(np.zeros((2, 3))).any()


def test_unseen_and_low_opacity_are_ignored():
    tab = synthetic_table()
    tab.weight[:300] = 0                                   # the big object was never seen
    res = Q.run_query(tab, Q.Scene(cam_c2w=cams()), "x", FakeEncoder())
    assert len(res["candidates"]) == 1 and res["candidates"][0]["gap"] is None
    tab.geom[:, 3] = 0.05
    assert Q.run_query(tab, Q.Scene(cam_c2w=cams()), "x", FakeEncoder())["candidates"] == []


def test_relative_threshold_drops_a_moderately_relevant_wall():
    """A large wall at relevancy ~0.6 and a small object at ~0.8: with a fixed threshold (alpha 0) the
    wall's summed score wins; relative to the query's peak (alpha 0.5, τ ≈ 0.675) only the object is
    left — the "whiteboard vs white walls" case from backroom (5 Oct)."""
    rng = np.random.default_rng(6)
    wall = np.column_stack([rng.uniform(-3, 3, 5000), np.full(5000, 2.5), rng.uniform(0, 2.5, 5000)])
    obj = rng.normal(0, 0.08, (200, 3)) + [0.0, 0.0, 1.0]
    pts = np.vstack([wall, obj])

    def feat(a):                                           # rel = sigmoid(10·a) with e0 = query, e5 unrelated
        v = np.zeros(8)
        v[0], v[5] = a, np.sqrt(1 - a * a)
        return v
    clip = np.array([feat(0.0405)] * len(wall) + [feat(0.1386)] * len(obj), np.float32)
    geom = np.hstack([pts, np.full((len(pts), 1), 0.9), np.full((len(pts), 1), 0.02)]).astype(np.float32)
    tab = Tab(clip, np.ones(len(pts), np.float32), geom)
    sc = Q.Scene(cam_c2w=cams())
    old = dict(threshold=0.55, negatives=list(Q.LERF_NEGATIVES))    # the pre-7 Dec defaults this case was built on
    fixed = Q.run_query(tab, sc, "x", FakeEncoder(), Q.Settings(rel_alpha=0.0, **old))
    assert fixed["candidates"][0]["large"] and fixed["candidates"][0]["n"] > 1000      # the wall wins
    rel = Q.run_query(tab, sc, "x", FakeEncoder(), Q.Settings(rel_alpha=0.5, **old))
    assert abs(rel["peak"] - 0.8) < 0.01 and abs(rel["tau"] - 0.675) < 0.01
    assert len(rel["candidates"]) == 1 and not rel["candidates"][0]["large"]
    assert np.allclose(rel["candidates"][0]["centroid"], [0.0, 0.0, -1.0], atol=0.05)


def test_annotations_init_set_ready(tmp_path):
    p = tmp_path / "semantics" / "queries.json"
    d = A.init(A.load(p), "backroom")
    assert [q["text"] for q in d["queries"]] == ["red tool chest", "shop vacuum", "green foam mats",
                                                 "garden cart", "whiteboard"]
    A.set_position(d, "shop vacuum", (1, -2, -0.5))
    A.save(p, d)
    done, missing = A.ready(A.load(p), "phase1_gate")
    assert [q["text"] for q in done] == ["shop vacuum"] and len(missing) == 4
    A.init(d, "backroom")
    assert len(d["queries"]) == 5                          # init is idempotent
    assert json.loads(p.read_text())["frame"].startswith("course")


def test_splat_order_matches_the_previous_inline_selection():
    """course_tools.splat_order must reproduce exactly the order cmd_splat used before the refactor,
    or semantic rows and Galley's cached .splat records would disagree."""
    figs = Path(__file__).resolve().parents[2] / "figs"
    if not (figs / "course_tools.py").exists():
        pytest.skip("figs/ not next to semantics/")
    sys.path.insert(0, str(figs))
    spec = importlib.util.spec_from_file_location("course_tools", figs / "course_tools.py")
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    rng = np.random.default_rng(5)
    n = 5000
    means = rng.normal(size=(n, 3))
    means[7] = np.nan
    scales = rng.normal(-4, 1, size=(n, 3))
    opac = rng.normal(0, 2, size=(n, 1))
    alpha = 1.0 / (1.0 + np.exp(-opac.reshape(-1)))       # the pre-refactor code, verbatim
    keep = (alpha >= 0.05) & np.isfinite(means).all(1) & np.isfinite(scales).all(1)
    idx = np.nonzero(keep)[0]
    importance = np.exp(scales[idx].sum(1)) * alpha[idx]
    old = idx[np.argsort(-importance)][:1000]
    assert np.array_equal(ct.splat_order(means, scales, opac, 0.05, 1000), old)
    assert 7 not in ct.splat_order(means, scales, opac)


def test_pose_outliers_are_dropped_from_the_camera_box():
    """GTN_lab_v1: 3 of 600 cameras registered 100–219 m away from an 11 × 8 m lab."""
    rng = np.random.default_rng(0)
    P = rng.uniform([-5, -4, 0], [5, 4, 1.5], (200, 3))
    assert Q.pose_inliers(P).all()                                  # a clean capture keeps every camera
    P[[3, 50]] = [[168.0, 120.0, -60.0], [-150.0, 2.0, 1.0]]
    keep = Q.pose_inliers(P)
    assert (~keep).sum() == 2 and not keep[3] and not keep[50]
    c2w = np.tile(np.eye(4), (len(P), 1, 1))
    c2w[:, :3, 3] = P
    sc = Q.Scene(cam_c2w=c2w)
    lo, hi = sc.camera_box(0.5)
    assert sc.dropped_cameras == 2 and hi[0] < 5 and lo[0] > -5


def test_dino_split_separates_two_touching_objects():
    rng = np.random.default_rng(1)
    a, b = np.eye(8)[0], np.eye(8)[1]
    X = np.concatenate([a + 0.05 * rng.standard_normal((40, 8)), b + 0.05 * rng.standard_normal((30, 8))])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    g = Q.dino_split(X, 15, 0.5)
    assert g is not None and sorted([g.sum(), (~g).sum()]) == [30, 40] and len(set(g[:40])) == 1
    same = a + 0.05 * rng.standard_normal((70, 8))
    assert Q.dino_split(same / np.linalg.norm(same, axis=1, keepdims=True), 15, 0.5) is None   # one object: no split
    assert Q.dino_split(X[:20], 15, 0.5) is None                                              # too few rows


def test_diffusion_spreads_relevancy_within_dino_similar_neighbours_only():
    rel = np.array([0.9, 0.5, 0.5, 0.0], np.float32)
    idx = np.array([[1, 2], [0, 2], [0, 1], [0, 1]], np.int32)
    w = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]], np.float32)   # 1 is like 0; 2 is unlike both
    r = Q.diffuse(rel, idx, w, 0.5, 1)
    assert r[1] > 0.5 and np.isclose(r[2], 0.5) and r[3] == 0.0                  # unseen rows (rel 0) stay 0
    assert np.isclose(r[0], 0.5 * 0.9 + 0.5 * 0.5)


def test_scale_select_uses_the_group_where_the_query_peaks():
    """Variant A: a table with clip_scales; the object is only visible in the small-scale group."""
    from types import SimpleNamespace
    rng = np.random.default_rng(3)
    n, D = 400, 8
    xyz = rng.uniform(-2, 2, (n, 3)); xyz[:40] = rng.normal([1.0, 1.0, 0.5], 0.05, (40, 3))
    geom = np.concatenate([xyz, np.full((n, 1), 0.9), np.full((n, 1), 0.02)], 1).astype(np.float32)
    q, neg = np.eye(D)[0], np.eye(D)[1]
    bg = neg + 0.1 * rng.standard_normal((n, D))
    small = bg.copy(); small[:40] = q + 0.05 * rng.standard_normal((40, D))     # only the small scale sees it
    unit = lambda x: (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)
    mean = unit(bg + small)
    cs = np.stack([unit(small), unit(bg), unit(bg)], 1)
    enc = SimpleNamespace(encode=lambda t: np.stack([q] + [neg] * (len(t) - 1)).astype(np.float32))
    tab = SimpleNamespace(clip=mean, weight=np.ones(n, np.float32), geom=geom, dino=None, clip_scales=cs)
    res = Q.run_query(tab, Q.Scene(cam_c2w=np.tile(np.eye(4), (5, 1, 1))), "x", enc, Q.Settings(min_gaussians=10))
    assert res["scale_group"] == 0 and res["scale_peaks"][0] > max(res["scale_peaks"][1:])
    assert res["candidates"] and np.linalg.norm(np.asarray(res["candidates"][0]["centroid_splat"]) - [1, 1, 0.5]) < 0.2


def test_fused_relevancy_is_the_row_mean_and_drives_run_query():
    """Two tables of one splat: each sees a different object; the fused query sees both, ranked by their mean."""
    tab = synthetic_table()
    other = Tab(tab.clip.copy(), tab.weight, tab.geom)
    other.clip[:300] = other.clip[400]                     # the second table does not see the big object
    enc = FakeEncoder()
    s = Q.Settings()
    r1, _, _ = Q.table_relevancy(tab, "x", enc, s)
    r2, _, _ = Q.table_relevancy(other, "x", enc, s)
    rel, info = Q.fused_relevancy([tab, other], "x", [enc, enc], s)
    assert np.allclose(rel, (r1 + r2) / 2) and len(info) == 2
    assert np.allclose(Q.fused_relevancy([tab, other], "x", [enc, enc], s, mode="max")[0], np.maximum(r1, r2))
    scene = Q.Scene(cam_c2w=cams())
    res = Q.run_query(tab, scene, "x", enc, Q.Settings(threshold=0.3), rel=rel)
    assert res["candidates"] and res["peak"] == round(float(np.sort(rel[rel > 0])[-100:].mean()), 4)
    with pytest.raises(ValueError):
        Q.fused_relevancy([tab, Tab(tab.clip[:10], tab.weight[:10], tab.geom[:10])], "x", [enc, enc], s)


def test_negative_similarity_is_cached_and_scale_rows_match_the_plain_relevancy():
    """The per-table negative cache changes nothing: the chosen group's rows equal relevancy() on that group, a second
    query reuses the cache, and other negatives get their own entry."""
    from types import SimpleNamespace
    rng = np.random.default_rng(3)
    cs = rng.normal(size=(500, 3, 16)).astype(np.float32)
    cs = (cs / np.linalg.norm(cs, axis=2, keepdims=True)).astype(np.float16)
    geom = np.concatenate([rng.normal(size=(500, 3)), np.ones((500, 2))], 1).astype(np.float32)
    w = np.ones(500, np.float32)
    w[:5] = 0
    t = SimpleNamespace(clip=cs[:, 0], clip_scales=cs, weight=w, geom=geom)

    class Enc16:
        def encode(self, texts):
            e = np.stack([np.random.default_rng(sum(map(ord, x))).normal(size=16) for x in texts]).astype(np.float32)
            return e / np.linalg.norm(e, axis=1, keepdims=True)
    enc, s = Enc16(), Q.Settings()
    for text in ("cart", "vacuum"):
        rel, g, peaks = Q.table_relevancy(t, text, enc, s)
        E = enc.encode([text] + s.negatives)
        ref = [Q.relevancy(cs[:, k], w, E[0], E[1:]) for k in range(3)]
        assert np.allclose(rel, ref[g], atol=1e-6) and (rel[:5] == 0).all()
        assert g == int(np.argmax(peaks))
        assert len(t._neg_sim) == 1
    Q.table_relevancy(t, "cart", enc, Q.Settings(negatives=["object"]))
    assert len(t._neg_sim) == 2
