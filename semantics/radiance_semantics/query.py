"""Text query → ranked 3D candidates → an approach point a drone can fly to.

1. Encode the query and LERF's canonical negatives with the CLIP text tower.
2. Relevancy per Gaussian (LERF): rel_i = min_j softmax(T·[s_q, s_neg_j])_0 with s = cosine
   similarity and temperature T = 10, i.e. min_j sigmoid(T (s_q − s_neg_j)). 0.5 = no
   preference; never-seen Gaussians (weight 0) get 0.
3. Select relative to the query's own peak: τ = threshold + rel_alpha · (peak − threshold), where
   peak = mean of the top `peak_k` relevancies (robust to a single odd Gaussian). Keep Gaussians with
   rel ≥ τ and opacity ≥ min_opacity; score = (rel − τ) · opacity. A fixed τ = 0.55 let every white
   flat surface into "whiteboard" (75 k Gaussians, room-long clusters; backroom, 5 Oct); relative to
   the peak, only what is close to the query's best match survives. rel_alpha = 0 restores the fixed
   threshold.
4. Cluster the selected centres by voxel connected components (26-neighbourhood, `voxel` m),
   so separate instances become separate candidates. Deterministic, scipy only.
5. Rank clusters by summed score; each gets a weighted centroid, a 5–95 % box, and the margin of
   the top score over the runner-up (small margin = ambiguous).
6. Approach point: `standoff` m from the centroid, horizontally, towards the training cameras that
   looked at it; clipped into the waypoint box (camera box inset by `margin`); its gap = distance
   to the k-th nearest sparse point minus the drone's body radius (course_tools' clearance). When that point has less
   than good_gap of clearance, or less than half of the object would be in the drone's level camera image (outside the
   frame, or behind something solid), the nearest clearer point around the object is taken instead (find_approach,
   SEMANTICS.md §40).

Defaults since 7 Dec 2026 (Suhan; SEMANTIC_EXPERIMENTS.md §4h): floor 0.50, LERF's negatives + scene structure
("ceiling", "wall", "floor", "ceiling light", "window"). The callers (CLI, Galley worker) then pass the result
through verify.QueryVerifier: OWLv2 re-ranks the candidates and accepts or rejects the goal (Settings.verify).

Everything here is in the SPLAT frame (transforms.json, z up). Galley's course frame is
(x, −y, −z); `to_course` converts. Inputs are plain arrays so the CLI and the Phase 2 worker share it.
"""

import time
from dataclasses import dataclass, field

import numpy as np

LERF_NEGATIVES = ["object", "things", "stuff", "texture"]      # LERF's canonical phrases
# default since 7 Dec 2026 (Suhan): LERF's four + scene structure, so bare ceilings, walls and lights stop firing
# (SEMANTIC_EXPERIMENTS.md §4d, "struct+")
NEGATIVES = LERF_NEGATIVES + ["ceiling", "wall", "floor", "ceiling light", "window"]
TEMPERATURE = 10.0
# the drone's camera (FiGS frames/carl.json): level, 640 × 360 at 463 px, 0.1 m ahead of the body centre
CAMERA_TAN = (320 / 463.0, 180 / 463.0)                         # half width and half height at 1 m
CAMERA_FORWARD = 0.1


def to_course(p):
    p = np.asarray(p, dtype=float)
    return p * np.array([1.0, -1.0, -1.0])


to_splat = to_course                                       # 180° about x, self-inverse


class TextEncoder:
    """CLIP text tower (CPU by default — a query must never compete with a GPU job)."""

    def __init__(self, device="cpu", loader=None, model_name=None, pretrained=None):
        self.device = device
        self._loader = loader
        self.model_name, self.pretrained = model_name, pretrained       # None: the pinned ViT-B/16
        self._m = None

    @classmethod
    def for_table(cls, table, device="cpu"):
        """The text tower of the CLIP model that made the table (index.json "clip"; older tables: the default)."""
        c = (getattr(table, "index", None) or {}).get("clip") or {}
        return cls(device, model_name=c.get("model"), pretrained=c.get("pretrained"))

    def encode(self, texts):
        import torch
        if self._m is None:
            if self._loader is not None:
                self._m = self._loader()
            else:
                from .models import load_clip
                m, _, tok = load_clip(self.device, self.model_name, self.pretrained)
                self._m = (m, tok)
        m, tok = self._m
        with torch.no_grad():
            e = m.encode_text(tok(list(texts)).to(self.device)).float()
        e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return e.cpu().numpy()


def dots(feats, P, chunk=2048):
    """feats [..., D] (any float dtype, may be a memmap) · P [D, k] → float32 [..., k]. The float16 → float32 conversion
    is the cost of a query, and numpy does it one value at a time; torch does it with SIMD on every core. Small chunks
    stay in cache (2,048 rows: 0.28 s for 532k × 3 × 512 on intellisense08; 65,536 rows: 0.52 s; numpy: 2.0 s)."""
    import warnings

    import torch
    P = torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32))
    out = np.empty(feats.shape[:-1] + (P.shape[1],), np.float32)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*not writable.*")        # a read-only memmap; never written to
        for a in range(0, len(feats), chunk):
            out[a:a + chunk] = (torch.from_numpy(np.asarray(feats[a:a + chunk])).float() @ P).numpy()
    return out


def _rel(s_q, s_neg, weight, temperature=TEMPERATURE):
    """LERF relevancy from the query's similarity and the best negative's: the sigmoid is monotonic, so
    min_j sigmoid(T (s_q − s_neg_j)) = sigmoid(T (s_q − max_j s_neg_j))."""
    rel = 1.0 / (1.0 + np.exp(-temperature * (s_q - s_neg)))
    rel[np.asarray(weight) <= 0] = 0.0
    return rel


def relevancy(feats, weight, q, negs, temperature=TEMPERATURE, chunk=2048):
    """feats [n, D] (unit rows, any float dtype, may be a memmap), q [D], negs [k, D] → rel [n]."""
    P = np.concatenate([np.asarray(q, np.float32)[None], np.atleast_2d(np.asarray(negs, np.float32))]).T    # [D, 1 + k]
    s = dots(feats, P, chunk)
    return _rel(s[:, 0], s[:, 1:].max(axis=1), weight, temperature)


def negative_similarity(table, rows, negs):
    """Per row of table.<rows> ("clip" or "clip_scales"), the similarity to the closest negative. It does not depend on
    the query, so it is kept on the table object for the last few negative sets (4 bytes per row and scale group)."""
    cache = table.__dict__.setdefault("_neg_sim", {})
    key = (rows, np.asarray(negs, np.float32).tobytes())
    if key not in cache:
        while len(cache) >= 4:
            cache.pop(next(iter(cache)))
        cache[key] = dots(getattr(table, rows), np.asarray(negs, np.float32).T).max(axis=-1)
    return cache[key]


def voxel_labels(points, voxel=0.1, max_cells=20_000_000):
    """Connected-component label (1..k) per point on a voxel grid (26-connectivity)."""
    from scipy import ndimage
    if len(points) == 0:
        return np.zeros(0, int), 0, voxel
    lo = points.min(0)
    while True:
        idx = np.floor((points - lo) / voxel).astype(np.int64)
        dims = idx.max(0) + 1
        if int(np.prod(dims)) <= max_cells:
            break
        voxel *= 2.0
    occ = np.zeros(tuple(int(d) for d in dims), dtype=bool)
    occ[tuple(idx.T)] = True
    lab, k = ndimage.label(occ, structure=np.ones((3, 3, 3), dtype=int))
    return lab[tuple(idx.T)], int(k), voxel


@dataclass
class Settings:
    threshold: float = 0.50       # floor: below this a Gaussian never counts (0.55 until 7 Dec 2026)
    rel_alpha: float = 0.5        # τ = threshold + rel_alpha · (peak − threshold); 0 = fixed threshold
    peak_k: int = 100             # peak = mean of the top-k relevancies
    large_diag: float = 4.0       # m: candidates with a larger box diagonal are flagged "large" (walls, ceilings)
    min_opacity: float = 0.1
    voxel: float = 0.1
    min_gaussians: int = 15
    top: int = 5
    standoff: float = 1.0
    margin: float = 0.5           # waypoint box inset from the camera box (course editor default)
    body_radius: float = 0.19     # drone bounding sphere incl. prop guards
    min_gap: float = 0.15         # usable from here on (gap_ok)
    good_gap: float = 0.25        # an approach point with less is moved if a clearer one exists: 99 % of 520 student
                                  # flights came at most 0.24 m closer to the scenery than their end point (1 Jan 2027)
    clearance_k: int = 5
    view_cos: float = 0.82        # camera counts as "looking at" the target within ~35°
    approach_search: bool = True  # move an approach point that is tight or has the object out of view (find_approach)
    min_view: float = 0.5         # share of the object the drone's camera must see from the approach point (view_share)
    good_view: float = 0.75       # preferred when the point has to move anyway
    ambiguous_margin: float = 0.25
    negatives: list = field(default_factory=lambda: list(NEGATIVES))
    # DINO at query time (the L-CD variant, Phase 5); both off = the CLIP-only query (L-C, F-C, F-CD)
    dino_diffuse: bool = False    # smooth relevancy over the spatial kNN graph, edges weighted by DINO similarity
    diffuse_k: int = 16
    diffuse_alpha: float = 0.5    # rel ← (1 − α)·rel + α·(DINO-weighted neighbour mean), diffuse_iters times
    diffuse_iters: int = 2
    dino_split: bool = False      # split a candidate whose DINO features form two clearly different groups
    split_cos: float = 0.5        # split when the two groups' mean DINO directions have cosine below this
    # variant A (tables with clip_scales): use the crop-scale group whose relevancy peaks highest for this
    # query (LERF picks the scale per query the same way); False = the scale-averaged 'clip' rows
    scale_select: bool = True
    # OWLv2 verification (verify.QueryVerifier, default since 7 Dec 2026; recalibrated_config_2026-12-05.json):
    # re-rank the candidates by (cluster score ratio) ** rerank_beta × OWLv2 and accept the goal only if
    # peak × OWLv2 × sigmoid(contrast) ≥ accept_threshold. run_query itself never verifies.
    # (11 Dec 2026: enclosing boxes with a threshold of 0.0815 gained on dev but not on the held-out pool3; not adopted)
    # Then the VLM judge (judge.py, default since 24 Dec 2026, confirmed on the held-out pool4): accept if that score ×
    # P(yes) ≥ judge_threshold; accept_threshold decides only without the judge (off, not installed, or failed).
    verify: bool = True
    accept_threshold: float = 0.072
    judge: bool = True
    judge_threshold: float = 0.03725
    judge_colour: bool = False    # also ask the judge for the colour when the phrase names one (judge.split_colour); Fly to turns it on. It rejects
    # 69 of 71 swapped colours the yes/no question lets through, and 3 of 48 right goals (seen pools, 30 Dec 2026)
    rerank_beta: float = 0.5


def pose_inliers(P, k=4.0):
    """Mask of camera positions [m, 3] that are not SfM registration outliers: a camera more than
    k × the 90th-percentile distance from the median camera is dropped. GTN_lab_v1 (4 Oct) has 3 of
    600 cameras registered 100–219 m away in an 11 × 8 m lab; they blew the camera box up to ±168 m
    and would project garbage features. A capture without such outliers keeps every camera."""
    P = np.asarray(P, dtype=float)
    if len(P) < 5:
        return np.ones(len(P), bool)
    d = np.linalg.norm(P - np.median(P, 0), axis=1)
    return d <= k * max(np.percentile(d, 90), 1e-6)


@dataclass
class Scene:
    """What a query needs besides the table. All splat frame. Camera-pose outliers are dropped."""
    cam_c2w: np.ndarray           # [m, 3, 4] or [m, 4, 4] training camera-to-world (OpenGL)
    sparse_xyz: np.ndarray = None # [p, 3] SfM points for the gap check (None → no gap check)

    def __post_init__(self):
        c = np.asarray(self.cam_c2w, dtype=float)
        keep = pose_inliers(c[:, :3, 3])
        self.dropped_cameras = int((~keep).sum())
        self.cam_c2w = c[keep]

    def camera_box(self, margin):
        """Waypoint box: the camera box inset by `margin`. On an axis the cameras spanned less than
        2·margin (typically height, for a capture filmed at one steady height) the inset box would be
        empty, so that axis falls back to the cameras' own range — the drone stays where the camera flew."""
        P = self.cam_c2w[:, :3, 3]
        lo, hi = P.min(0) + margin, P.max(0) - margin
        flat = lo > hi
        lo[flat], hi[flat] = P.min(0)[flat], P.max(0)[flat]
        return lo, hi

    def kdtree(self):
        if self.sparse_xyz is None or len(self.sparse_xyz) == 0:
            return None
        if not hasattr(self, "_tree"):
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self.sparse_xyz)
        return self._tree


def _cluster(points, w):
    c = (points * w[:, None]).sum(0) / max(w.sum(), 1e-12)
    lo, hi = np.percentile(points, [5, 95], axis=0)
    return {"score": float(w.sum()), "centroid": c, "box_lo": lo, "box_hi": hi, "n": int(len(points))}


def dino_split(dino, min_n, split_cos, iters=10):
    """Two-group split of a cluster's unit DINO rows [m, D] (spherical 2-means, deterministic start:
    the row farthest from the mean, then the row farthest from that). Returns a boolean mask of the
    second group, or None when the groups are too small or their mean directions too similar."""
    X = np.asarray(dino, np.float32)
    if len(X) < 2 * min_n:
        return None
    mean = X.mean(0)
    a = X[np.argmin(X @ mean)]
    b = X[np.argmin(X @ a)]
    C = np.stack([a, b])
    for _ in range(iters):
        g = (X @ C.T).argmax(1).astype(bool)
        if g.all() or not g.any():
            return None
        C = np.stack([X[~g].mean(0), X[g].mean(0)])
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
    if min(g.sum(), (~g).sum()) < min_n or float(C[0] @ C[1]) >= split_cos:
        return None
    return g


def cluster_candidates(points, scores, s, dino=None):
    """Ranked clusters: list of dicts (splat frame), best first, at most s.top. With s.dino_split and
    the selected rows' DINO features, a cluster whose DINO features form two clearly different groups
    becomes two candidates (two objects touching in space, e.g. a box on a table)."""
    labels, k, vox = voxel_labels(points, s.voxel)
    out = []
    for lab in range(1, k + 1):
        m = labels == lab
        if m.sum() < s.min_gaussians:
            continue
        g = dino_split(dino[m], s.min_gaussians, s.split_cos) if (s.dino_split and dino is not None) else None
        if g is None:
            out.append(_cluster(points[m], scores[m]))
        else:
            P, W = points[m], scores[m]
            out += [_cluster(P[~g], W[~g]), _cluster(P[g], W[g])]
    out.sort(key=lambda d: -d["score"])
    return out[:s.top], vox


def dino_graph(table, k):
    """(idx [n, k] int32, w [n, k] float32) for the table: each row's k nearest Gaussians in space and
    the clipped cosine similarity of their DINO rows (0 for unseen rows). Static per table, so it is
    built once per process and cached on the table object (~5 s for 532k rows)."""
    cached = getattr(table, "_dino_graph", None)
    if cached is not None and cached[0].shape[1] == k:
        return cached
    if table.dino is None:
        raise ValueError("this table has no DINO rows: the L-CD query needs a lift or FMGS table with dino.f16")
    from scipy.spatial import cKDTree
    xyz = np.asarray(table.geom, np.float32)[:, :3]
    _, idx = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    idx = idx[:, 1:].astype(np.int32)                          # drop self
    D = table.dino
    seen = np.asarray(table.weight) > 0
    w = np.zeros(idx.shape, np.float32)
    for i in range(0, len(idx), 65536):
        a = np.asarray(D[i:i + 65536], np.float32)
        b = np.asarray(D[idx[i:i + 65536].ravel()], np.float32).reshape(len(a), k, -1)
        w[i:i + 65536] = np.clip(np.einsum("nd,nkd->nk", a, b), 0, 1)
    w *= seen[:, None] & seen[idx]
    try:
        object.__setattr__(table, "_dino_graph", (idx, w))
    except Exception:                                              # noqa: BLE001  (an immutable table: no cache)
        pass
    return idx, w


def diffuse(rel, idx, w, alpha, iters):
    """rel ← (1 − α)·rel + α·(Σ_j w_ij rel_j / Σ_j w_ij), iters times; rows without DINO neighbours keep rel."""
    r = np.asarray(rel, np.float32).copy()
    ws = w.sum(1)
    has = ws > 1e-6
    for _ in range(iters):
        nb = (w * r[idx]).sum(1) / np.maximum(ws, 1e-6)
        r = np.where(has & (r > 0), (1 - alpha) * r + alpha * nb, r)
    return r


def approach_point(centroid, scene, s):
    """(point, n_cameras_used): standoff m from the centroid, horizontally towards the cameras
    that looked at it, clipped into the waypoint box. Splat frame (z up)."""
    C = scene.cam_c2w[:, :3, 3]
    fwd = -scene.cam_c2w[:, :3, 2]                        # OpenGL camera looks along −z
    to_t = centroid[None] - C
    dist = np.linalg.norm(to_t, axis=1)
    cos = (fwd * to_t).sum(1) / np.maximum(dist, 1e-9)
    sel = cos >= s.view_cos
    if not sel.any():
        sel = np.ones(len(C), bool)
    d = (C[sel] - centroid[None]) / np.maximum(dist[sel], 1e-9)[:, None] ** 2   # nearer cameras weigh more
    d = d.sum(0)
    d[2] = 0.0
    if np.linalg.norm(d) < 1e-9:
        d = C[sel][np.argmin(dist[sel])] - centroid
        d[2] = 0.0
    d = d / max(np.linalg.norm(d), 1e-9)
    p = centroid + s.standoff * d
    lo, hi = scene.camera_box(s.margin)
    return np.clip(p, lo, hi), int(sel.sum())


def gap(point, scene, s):
    t = scene.kdtree()
    if t is None:
        return None
    k = max(1, min(s.clearance_k, t.n))
    dk, _ = t.query(point, k=k)
    return float(np.atleast_1d(dk)[-1] - s.body_radius)


class SolidGrid:
    """Which `cell`-sized voxels hold a solid Gaussian (opaque, not a large background blob). Outside the grid: free."""
    def __init__(self, geom, cell=0.04, max_cells=200_000_000):
        g = np.asarray(geom, np.float32)
        p = g[(g[:, 3] >= 0.5) & (g[:, 4] < 0.3), :3].astype(np.float64)
        self.cell, self.lo, self.dims, self.full = cell, np.zeros(3), np.ones(3, int), np.zeros(1, bool)
        if len(p):
            lo, hi = np.percentile(p, [0.5, 99.5], axis=0) + [[-1.0], [1.0]]
            self.cell = max(cell, float(np.prod(hi - lo) / max_cells) ** (1 / 3))
            self.lo, self.dims = lo, ((hi - lo) / self.cell).astype(int) + 1
            self.full = np.zeros(int(np.prod(self.dims)), bool)
            i, ok = self._index(p)
            self.full[i[ok]] = True

    def _index(self, p):
        k = np.floor((p - self.lo) / self.cell).astype(np.int64)
        ok = ((k >= 0) & (k < self.dims)).all(-1)
        return (k[..., 0] * self.dims[1] + k[..., 1]) * self.dims[2] + k[..., 2], ok

    def __call__(self, p):
        i, ok = self._index(p)
        return ok & self.full[np.where(ok, i, 0)]


def solid_grid(table):
    """The table's SolidGrid, built once."""
    if "_solid" not in table.__dict__:
        table.__dict__["_solid"] = SolidGrid(table.geom)
    return table.__dict__["_solid"]


def view_share(A, centroid, box, solid, step=0.04):
    """Share of the object that the drone's camera sees from each point of A [n, 3] when it faces the object: 27 points of
    the central half of the box, counted when they are inside the level camera's frame and the line to them is free of
    solid Gaussians until it enters the box (grown by 3 cm). Whether that share is at least half agrees with rendered
    depth on 94 % of 2,978 views (SEMANTICS.md §40)."""
    A, lo, hi = np.atleast_2d(A), np.asarray(box[0]) - 0.03, np.asarray(box[1]) + 0.03
    u = np.array([-0.25, 0.0, 0.25])
    Q = centroid + np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3) * (np.asarray(box[1]) - np.asarray(box[0]))
    b = (centroid - A) * [1.0, 1.0, 0.0]
    b /= np.maximum(np.linalg.norm(b, axis=1), 1e-9)[:, None]
    cam = A + CAMERA_FORWARD * b
    v = Q[None] - cam[:, None]                                                            # [n, 27, 3]
    ahead = (v * b[:, None]).sum(2)
    side = v[..., 0] * b[:, None, 1] - v[..., 1] * b[:, None, 0]
    seen = (ahead > 0.05) & (np.abs(side) <= CAMERA_TAN[0] * ahead) & (np.abs(v[..., 2]) <= CAMERA_TAN[1] * ahead)
    i, j = np.nonzero(seen)
    if len(i):
        w = v[i, j]
        t = np.linspace(0, 1, int(np.linalg.norm(w, axis=1).max() / step) + 2)
        P = cam[i][:, None] + w[:, None] * t[None, :, None]                               # [rays, steps, 3]
        inside = np.logical_or.accumulate(np.all((P >= lo) & (P <= hi), axis=2), axis=1)
        seen[i, j] = ~(solid(P) & ~inside).any(1)
    return seen.mean(1)


def find_approach(a, centroid, box, scene, solid, s):
    """(point, share of the object in the drone's image, m moved). `a` itself when it is good: gap ≥ good_gap and at least
    min_view of the object in view. Else the nearest point on rings of 0.8–2.5 × standoff around the centroid, at five
    heights, inside the waypoint box, that has 5 cm more than good_gap and a good view; if there is none, the same with
    min_view, then with 5 cm less gap at a time, down to min_gap (`a` competes, at 0 m). In steps, because a point that
    misses one by a few mm must not lose to one that is much tighter. Nothing usable: the point with the best view among
    those with min_gap, or `a` if that is no better."""
    v0 = float(view_share(a, centroid, box, solid)[0])
    t = scene.kdtree()
    ga = gap(a, scene, s)
    if t is None or (v0 >= s.min_view and ga >= max(s.good_gap, s.min_gap)):
        return a, v0, 0.0
    lo, hi = scene.camera_box(s.margin)
    th = np.arange(0, 2 * np.pi, np.pi / 18)
    r = s.standoff * np.arange(0.8, 2.51, 0.1)
    z = np.unique(np.append(np.linspace(lo[2], hi[2], 5), np.clip(a[2], lo[2], hi[2])))
    R, T, Z = (v.ravel() for v in np.meshgrid(r, th, z, indexing="ij"))
    P = np.column_stack([centroid[0] + R * np.cos(T), centroid[1] + R * np.sin(T), Z])
    P = P[np.all((P >= lo - 1e-9) & (P <= hi + 1e-9), axis=1)]
    if len(P):
        k = max(1, min(s.clearance_k, t.n))
        gaps = t.query(P, k=k)[0].reshape(len(P), k)[:, -1] - s.body_radius
        P, gaps = P[gaps >= s.min_gap], gaps[gaps >= s.min_gap]
    if len(P):
        view = np.concatenate([view_share(p, centroid, box, solid) for p in np.array_split(P, len(P) // 256 + 1)])
        P, gaps, view = np.vstack([a, P]), np.append(ga, gaps), np.append(v0, view)
        move = np.linalg.norm(P - a, axis=1)
        best = max(s.good_gap + 0.05, s.min_gap)
        steps = np.append(np.arange(best, s.min_gap + 1e-6, -0.05), s.min_gap)
        for need_gap, need_view in [(best, s.good_view)] + [(g, s.min_view) for g in steps]:
            ok = (gaps >= need_gap - 1e-9) & (view >= need_view)
            if ok.any():
                i = int(np.argmin(np.where(ok, move, np.inf)))
                return P[i], float(view[i]), float(move[i])
        i = 1 + int(np.lexsort((move[1:], -view[1:]))[0])
        if view[i] > v0 or ga < s.min_gap:
            return P[i], float(view[i]), float(move[i])
    return a, v0, 0.0


def table_relevancy(table, text, encoder, s=None):
    """Per-row relevancy of one table for one query (scale group chosen per query, DINO diffusion if set).
    Returns (rel, scale_group, scale_peaks)."""
    s = s or Settings()
    E = encoder.encode([text] + list(s.negatives))
    scale_group, scale_peaks = None, None
    by_scale = getattr(table, "clip_scales", None) is not None and s.scale_select
    rows = "clip_scales" if by_scale else "clip"
    s_q = dots(getattr(table, rows), E[0][:, None])[..., 0]                     # [n, groups] or [n]
    s_neg = negative_similarity(table, rows, E[1:])
    if by_scale:
        opaque = np.asarray(table.geom[:, 3], np.float32) >= s.min_opacity
        best = None
        scale_peaks = []
        for g in range(s_q.shape[1]):
            rg = _rel(s_q[:, g], s_neg[:, g], table.weight)
            v = rg[opaque & (rg > 0)]
            k = min(s.peak_k, len(v))
            pk = float(np.partition(v, len(v) - k)[len(v) - k:].mean()) if k else 0.0
            scale_peaks.append(round(pk, 4))
            if best is None or pk > best[0]:
                best = (pk, g, rg)
        _, scale_group, rel = best
    else:
        rel = _rel(s_q, s_neg, table.weight)
    if s.dino_diffuse:
        idx, w = dino_graph(table, s.diffuse_k)
        rel = diffuse(rel, idx, w, s.diffuse_alpha, s.diffuse_iters)
    return rel, scale_group, scale_peaks


def fused_relevancy(tables, text, encoders, s=None, mode="mean"):
    """Relevancy of several tables of the SAME splat (rows in .splat order, checked by row count), fused per row:
    "mean" or "max". Each table keeps its own scale-group choice. Returns (rel, info)."""
    rels, info = [], []
    for t, e in zip(tables, encoders):
        r, g, pk = table_relevancy(t, text, e, s)
        rels.append(r)
        info.append({"scale_group": g, "scale_peaks": pk})
    if len({len(r) for r in rels}) != 1:
        raise ValueError("fused tables differ in row count: not the same splat")
    R = np.stack(rels)
    return (R.max(0) if mode == "max" else R.mean(0)).astype(np.float32), info


def run_query(table, scene, text, encoder, s=None, return_relevancy=False, rel=None):
    """Full query. Returns a JSON-ready dict; positions in the course frame unless noted.
    With return_relevancy, returns (dict, rel) where rel is the per-row relevancy array.
    rel: a precomputed per-row relevancy (e.g. fused_relevancy over several tables); table then gives geometry only."""
    s = s or Settings()
    t0 = time.time()
    geom = np.asarray(table.geom, dtype=np.float32)
    scale_group, scale_peaks = None, None
    if rel is None:
        rel, scale_group, scale_peaks = table_relevancy(table, text, encoder, s)
    t_enc = 0.0
    t_rel = time.time() - t0
    opac = geom[:, 3]
    valid = (opac >= s.min_opacity) & (rel > 0)
    rv = rel[valid]
    k = min(s.peak_k, len(rv))
    peak = float(np.partition(rv, len(rv) - k)[len(rv) - k:].mean()) if k else 0.0
    tau = s.threshold + s.rel_alpha * max(0.0, peak - s.threshold)
    sel = valid & (rel >= tau)
    pts = geom[sel, :3].astype(np.float64)
    scores = ((rel[sel] - tau) * opac[sel]).astype(np.float64)
    dsel = np.asarray(table.dino[np.flatnonzero(sel)], np.float32) if (s.dino_split and table.dino is not None) else None
    cands, vox = cluster_candidates(pts, scores, s, dsel)
    res = []
    for r, c in enumerate(cands):
        a, ncam = approach_point(c["centroid"], scene, s)
        view, moved = None, 0.0
        if s.approach_search:
            a, view, moved = find_approach(a, c["centroid"], (c["box_lo"], c["box_hi"]), scene, solid_grid(table), s)
        g = gap(a, scene, s)
        lo_c, hi_c = to_course(c["box_lo"]), to_course(c["box_hi"])
        diag = float(np.linalg.norm(c["box_hi"] - c["box_lo"]))
        res.append({"rank": r + 1, "score": round(c["score"], 4), "n": c["n"], "large": diag > s.large_diag,
                    "centroid": [round(float(v), 3) for v in to_course(c["centroid"])],
                    "box": {"lo": [round(float(v), 3) for v in np.minimum(lo_c, hi_c)],
                            "hi": [round(float(v), 3) for v in np.maximum(lo_c, hi_c)]},
                    "approach": [round(float(v), 3) for v in to_course(a)], "cameras": ncam,
                    "sees_goal": None if view is None else view >= s.min_view,
                    "view": None if view is None else round(view, 2), "approach_moved": round(moved, 3),
                    "gap": None if g is None else round(g, 3), "gap_ok": None if g is None else g >= s.min_gap,
                    "centroid_splat": [round(float(v), 4) for v in c["centroid"]]})
    margin = None
    if len(res) >= 2:
        margin = round((res[0]["score"] - res[1]["score"]) / max(res[0]["score"], 1e-12), 3)
    elif len(res) == 1:
        margin = 1.0
    qs = np.percentile(rv, [50, 90, 99, 99.9]) if len(rv) else np.zeros(4)
    out = {"text": text, "negatives": list(s.negatives), "threshold": s.threshold, "tau": round(tau, 4),
            "peak": round(peak, 4), "rel_alpha": s.rel_alpha,
            "rel_pct": {"p50": round(float(qs[0]), 4), "p90": round(float(qs[1]), 4), "p99": round(float(qs[2]), 4),
                        "p99.9": round(float(qs[3]), 4)},
            "n_selected": int(sel.sum()), "rel_max": round(float(rel.max()) if len(rel) else 0.0, 4),
            "rel_p99": round(float(np.percentile(rel[rel > 0], 99)) if (rel > 0).any() else 0.0, 4),
            "voxel": vox, "candidates": res, "margin": margin,
            "scale_group": scale_group, "scale_peaks": scale_peaks,
            "ambiguous": margin is not None and margin < s.ambiguous_margin,
            "frame": "course (x, -y, -z), z down",
            "ms": {"encode": round(t_enc * 1000), "relevancy": round(t_rel * 1000),
                   "total": round((time.time() - t0) * 1000)}}
    return (out, rel) if return_relevancy else out


def box_distance(p, lo, hi):
    """Euclidean distance from point p to the axis-aligned box [lo, hi] (0 inside)."""
    p, lo, hi = (np.asarray(v, float) for v in (p, lo, hi))
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(lo - p, p - hi))))


def score_against(result, position_course, hit_radius=0.75, box_pad=0.3, gt_box=None):
    """Gate metric for one annotated query: is the TOP candidate the annotated object?
    Old rule (kept, reported as "hit"): annotation inside the top box grown by box_pad, or within hit_radius of its centroid.
    Box rule ("hit_box", 1 Dec 2026), when the instance has an annotated extent gt_box {"lo", "hi"} (course frame):
    the old rule OR the top centroid within hit_radius of that box (inside = 0). Without gt_box, hit_box = hit."""
    if not result["candidates"]:
        return {"hit": False, "error": None, "inside_box": False, "rank_of_hit": None,
                "hit_box": False, "error_box": None, "rank_of_hit_box": None}
    p = np.asarray(position_course, float)

    def check(c):
        e = float(np.linalg.norm(np.asarray(c["centroid"]) - p))
        lo, hi = np.asarray(c["box"]["lo"]) - box_pad, np.asarray(c["box"]["hi"]) + box_pad
        inside = bool(np.all(p >= lo) and np.all(p <= hi))
        hit = inside or e <= hit_radius
        eb = box_distance(c["centroid"], gt_box["lo"], gt_box["hi"]) if gt_box else e
        return e, inside, hit, eb, hit or (gt_box is not None and eb <= hit_radius)
    e, inside, hit, eb, hitb = check(result["candidates"][0])
    rank = next((c["rank"] for c in result["candidates"] if check(c)[2]), None)
    rankb = next((c["rank"] for c in result["candidates"] if check(c)[4]), None)
    return {"hit": hit, "error": round(e, 3), "inside_box": inside, "rank_of_hit": rank,
            "hit_box": hitb, "error_box": round(eb, 3), "rank_of_hit_box": rankb}
