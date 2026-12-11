#!/usr/bin/env python3
"""SAM-grown boxes for the goal check (12 Dec 2026 experiment, CPU only, no new extraction).

Why: under the goal check the per-query-scale CLIP pyramid picks the right object more often than the SAM region methods
(65 vs 61 of 67), but for some objects it finds only a fragment (camera tripod: a 0.32 m box on a 1 m tripod; black
storage bin), so the projected box doesn't match OWLv2's whole-object box and a right goal is rejected. The SAM region
methods light up the whole mask and accept those (scripts/sam_vs_pyramid.py).

What: keep the pyramid's candidates; in each verification view also try the projected box grown to the SAM mask under
it. The masks are the SAM ViT-H automatic masks LangSplat's extraction already cached for every training photo
(teachers/4f4bdb1a08/langsplat/<stem>_s.npy, [4 levels, H, W] mask ids, -1 = none). Per level, the mask that covers
most of the central window of the projected box is taken if it covers at least `min_cover` of the window, is no larger
than `max_rel` x the box and `max_img` of the image; the grown box is the union of the box and the mask's box. An
OWLv2 box counts if it matches the projected box or any grown box (verify.match_boxes). Nothing else changes.

  install()  swaps verify.OwlVerifier for SamGrowVerifier (eval_config.py --config samgrow does this)
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import radiance_semantics.verify as V  # noqa: E402

LS_TAG = "4f4bdb1a08"


class SamGrowVerifier(V.OwlVerifier):
    def __init__(self, scene_dir, *a, levels=(0, 1, 2, 3), window=0.4, min_cover=0.3, max_rel=16.0, max_img=0.25,
                 step=4, **k):
        super().__init__(scene_dir, *a, **k)
        self.ls = Path(scene_dir) / "semantics" / "teachers" / LS_TAG / "langsplat"
        self.levels, self.window, self.min_cover, self.max_rel, self.max_img, self.step = \
            levels, window, min_cover, max_rel, max_img, step
        self.n_grown = [0, 0]                     # views with at least one grown box, views tried

    @lru_cache(maxsize=48)
    def seg(self, stem):
        p = self.ls / f"{stem}_s.npy"
        if not p.exists():
            return None
        return np.ascontiguousarray(np.load(p, mmap_mode="r")[:, ::self.step, ::self.step]).astype(np.int16)

    def grown(self, stem, b):
        S = self.seg(stem)
        if S is None:
            return []
        W, H = self.cams[stem][5], self.cams[stem][6]
        sx, sy = S.shape[2] / W, S.shape[1] / H
        cx, cy, hw, hh = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) * self.window / 2, (b[3] - b[1]) * self.window / 2
        x0, x1 = int((cx - hw) * sx), max(int((cx + hw) * sx), int((cx - hw) * sx) + 1)
        y0, y1 = int((cy - hh) * sy), max(int((cy + hh) * sy), int((cy - hh) * sy) + 1)
        area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
        out = []
        for lv in self.levels:
            L = S[lv]
            win = L[y0:y1, x0:x1].ravel()
            win = win[win >= 0]
            if not win.size:
                continue
            ids, cnt = np.unique(win, return_counts=True)
            j = int(np.argmax(cnt))
            if cnt[j] / ((y1 - y0) * (x1 - x0)) < self.min_cover:
                continue
            ys, xs = np.nonzero(L == ids[j])
            M = np.array([xs.min() / sx, ys.min() / sy, (xs.max() + 1) / sx, (ys.max() + 1) / sy])
            area_m = (M[2] - M[0]) * (M[3] - M[1])
            if area_m > self.max_rel * area_b or len(xs) > self.max_img * L.size:
                continue
            g = np.array([min(b[0], M[0]), min(b[1], M[1]), max(b[2], M[2]), max(b[3], M[3])])
            if (g[2] - g[0]) * (g[3] - g[1]) > 1.1 * area_b and not any(np.allclose(g, o) for o in out):
                out.append(g)
        return out

    def view_score(self, stem, box2d, q, contrast=False):
        f = self.frame(stem)
        G = self.grown(stem, box2d)
        self.n_grown[0] += bool(G)
        self.n_grown[1] += 1
        m = V.match_boxes(box2d, f["boxes"], self.enclose)
        for g in G:
            m = np.union1d(m, V.match_boxes(g, f["boxes"], self.enclose))
        m = m.astype(int)
        if not len(m):
            return (0.0, None) if contrast else 0.0
        logit = (f["emb"][m].astype(np.float32) @ q + f["shift"][m]) * f["scale"][m]
        k = int(np.argmax(logit))
        sc = float(1.0 / (1.0 + np.exp(-logit[k])))
        if not contrast:
            return sc
        Vc = self._contrast_vocab(q)
        if Vc is None:
            return sc, None
        j = m[k]
        lv = (Vc @ f["emb"][j].astype(np.float32) + f["shift"][j]) * f["scale"][j]
        return sc, float(logit[k] - lv.max())


def install(**kw):
    V.OwlVerifier = (lambda scene_dir, **k: SamGrowVerifier(scene_dir, **{**kw, **k}))
