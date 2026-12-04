"""2D verification of 3D query candidates with OWLv2 (CPU, numpy only at query time).

A candidate from query.run_query (centroid + 5–95 % box, course frame) is projected into the training photos that see
it best (in front, inside the image, not occluded by the splat when a depth cache exists, views ≥ 20° apart). In each
photo, OWLv2's precomputed boxes (semantics/baselines/owl_features.py, owlv2 env) that match the projected box are
scored against the query's text embedding:  score = sigmoid((<ê_img, ê_txt> + shift) · scale). The candidate's score
is the mean of its best two views (one view: that view). Uses:
  * acceptance — report the top candidate only if its OWLv2 score clears a threshold (replaces the peak relevancy);
  * re-ranking — among the top-k candidates, prefer the one OWLv2 scores highest.

  from radiance_semantics.verify import OwlVerifier
  v = OwlVerifier(scene_dir)                          # loads transforms.json, owlv2/frames, owlv2/texts.npz
  v.score(candidate, "red cup")  → {"score": 0.41, "views": [...]}

Contrast (5 Dec 2026): with a contrast vocabulary (owlv2/vocab.npz, or vocab= an .npz from owl_features.py
--texts-file baselines/vocab_coco80.txt), each view also reports how far the query's logit on its best box lies above
the best vocabulary label's logit on that same box, ignoring labels whose OWLv2 text embedding is within syn_cos of the
query (synonyms, hypernyms). A look-alike ("toaster" on a microwave) scores well in absolute terms but loses to
"microwave"; the candidate's contrast is the mean over the views its score uses.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np


def course_to_splat(p):
    return np.asarray(p, float) * np.array([1.0, -1.0, -1.0])


def box_corners(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[(hi if i & 1 else lo)[0], (hi if i & 2 else lo)[1], (hi if i & 4 else lo)[2]] for i in range(8)])


def iou_many(b, B):
    """IoU of box b [4] (x0 y0 x1 y1) with boxes B [n, 4]; also intersection / area(B)."""
    ix = np.clip(np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
    inter = ix * iy
    ab = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    aB = np.clip((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]), 1e-6, None)
    return inter / (ab + aB - inter), inter / aB, aB / ab


class OwlVerifier:
    def __init__(self, scene_dir, owl_dir=None, max_views=4, min_px=20, min_sep_deg=20.0, z_range=(0.5, 9.0),
                 vocab=None, syn_cos=0.8):
        self.scene_dir = Path(scene_dir)
        self.owl = Path(owl_dir) if owl_dir else self.scene_dir / "semantics" / "owlv2"
        tf = json.loads((self.scene_dir / "transforms.json").read_text())
        self.cams = {}
        for f in tf["frames"]:
            stem = Path(f["file_path"]).stem
            if not (self.owl / "frames" / f"{stem}.npz").exists():
                continue
            g = lambda k: float(f.get(k, tf.get(k)))          # noqa: E731
            self.cams[stem] = (np.array(f["transform_matrix"], float), g("fl_x"), g("fl_y"), g("cx"), g("cy"),
                               int(g("w")), int(g("h")))
        if not self.cams:
            raise FileNotFoundError(f"no OWLv2 frame features in {self.owl / 'frames'}")
        self.depth_dir = self.owl / "depth"
        self.max_views, self.min_px, self.min_sep, self.z_range = max_views, min_px, np.radians(min_sep_deg), z_range
        tp = self.owl / "texts.npz"
        self._texts = {}
        if tp.exists():
            z = np.load(tp, allow_pickle=False)
            self._texts = {str(t): e for t, e in zip(z["texts"], z["emb"])}
        self.syn_cos = syn_cos
        self.vocab, self.vocab_emb = [], None
        vp = Path(vocab) if vocab else self.owl / "vocab.npz"
        if vp.exists():
            z = np.load(vp, allow_pickle=False)
            self.vocab, self.vocab_emb = [str(t) for t in z["texts"]], z["emb"].astype(np.float32)

    # ---------------------------------------------------------------- data
    @lru_cache(maxsize=256)
    def frame(self, stem):
        z = np.load(self.owl / "frames" / f"{stem}.npz")
        return {k: z[k] for k in ("boxes", "emb", "shift", "scale")}

    @lru_cache(maxsize=512)
    def depth(self, stem):
        p = self.depth_dir / f"{stem}.npy"
        return np.load(p).astype(np.float32) if p.exists() else None

    def text(self, t):
        if t not in self._texts:
            raise KeyError(f"no OWLv2 text embedding for {t!r}: add it with owl_features.py --text-out")
        return self._texts[t]

    # ---------------------------------------------------------------- geometry
    def project(self, stem, P):
        c2w, fx, fy, cx, cy, W, H = self.cams[stem]
        pc = (np.atleast_2d(P) - c2w[:3, 3]) @ c2w[:3, :3]
        z = -pc[:, 2]
        zz = np.where(z > 1e-6, z, np.nan)
        return cx + fx * pc[:, 0] / zz, cy - fy * pc[:, 1] / zz, z

    def views_for(self, centroid, lo, hi):
        """[(stem, box2d)] — the best views of a course-frame box, angularly spread."""
        Pc = course_to_splat(centroid)
        C = course_to_splat(box_corners(lo, hi))
        cands = []
        for stem, (c2w, fx, fy, cx, cy, W, H) in self.cams.items():
            u, v, z = self.project(stem, Pc[None])
            if not (self.z_range[0] <= z[0] <= self.z_range[1] and 0 <= u[0] < W and 0 <= v[0] < H):
                continue
            uc, vc, zc = self.project(stem, C)
            if np.any(zc <= 0.1):
                continue
            b = np.array([uc.min(), vc.min(), uc.max(), vc.max()])
            bc = np.array([max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H)])
            if (bc[2] - bc[0]) < self.min_px or (bc[3] - bc[1]) < self.min_px:
                continue
            inside = ((bc[2] - bc[0]) * (bc[3] - bc[1])) / max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
            if inside < 0.6:
                continue
            D = self.depth(stem)
            if D is None and self.depth_dir.exists():          # depth cache present: views without depth are skipped
                continue
            if D is not None:                                 # occlusion: splat depth at the centroid's pixel
                sy, sx = D.shape[0] / H, D.shape[1] / W
                y, x = int(v[0] * sy), int(u[0] * sx)
                patch = D[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
                if np.median(patch) < 0.8 * z[0]:
                    continue
            off = np.hypot((u[0] - cx) / W, (v[0] - cy) / H)
            cands.append((off + 0.03 * z[0], stem, bc, c2w[:3, 3] - Pc))
        cands.sort(key=lambda t: t[0])
        out, dirs = [], []
        for _, stem, bc, d in cands:
            d = d / np.linalg.norm(d)
            if all(np.arccos(np.clip(np.dot(d, e), -1, 1)) >= self.min_sep for e in dirs):
                out.append((stem, bc))
                dirs.append(d)
            if len(out) == self.max_views:
                break
        return out

    # ---------------------------------------------------------------- scoring
    def view_score(self, stem, box2d, q, contrast=False):
        """Best OWLv2 score among the boxes that match the projected box: IoU ≥ 0.2, or mostly inside it and at least
        10 % of its area (the projected AABB is looser than the object). With contrast, returns (score, contrast):
        the query's logit on that box minus the best non-synonym vocabulary logit there (None without a vocabulary)."""
        f = self.frame(stem)
        iou, inside, rel = iou_many(box2d, f["boxes"])
        m = np.flatnonzero((iou >= 0.2) | ((inside >= 0.8) & (rel >= 0.10)))
        if not len(m):
            return (0.0, None) if contrast else 0.0
        logit = (f["emb"][m].astype(np.float32) @ q + f["shift"][m]) * f["scale"][m]
        k = int(np.argmax(logit))
        sc = float(1.0 / (1.0 + np.exp(-logit[k])))
        if not contrast:
            return sc
        V = self._contrast_vocab(q)
        if V is None:
            return sc, None
        j = m[k]
        lv = (V @ f["emb"][j].astype(np.float32) + f["shift"][j]) * f["scale"][j]
        return sc, float(logit[k] - lv.max())

    def _contrast_vocab(self, q):
        if self.vocab_emb is None:
            return None
        qn = q / max(np.linalg.norm(q), 1e-12)
        Vn = self.vocab_emb / np.linalg.norm(self.vocab_emb, axis=1, keepdims=True)
        keep = Vn @ qn < self.syn_cos
        return self.vocab_emb[keep] if keep.any() else None

    def explain(self, cand, text_or_emb):
        """Per view: the projected box, the best matching OWLv2 box and its score (for figures)."""
        q = self.text(text_or_emb) if isinstance(text_or_emb, str) else np.asarray(text_or_emb, np.float32)
        out = []
        for stem, b in self.views_for(cand["centroid"], cand["box"]["lo"], cand["box"]["hi"]):
            f = self.frame(stem)
            iou, inside, rel = iou_many(b, f["boxes"])
            m = np.flatnonzero((iou >= 0.2) | ((inside >= 0.8) & (rel >= 0.10)))
            best, sc = None, 0.0
            if len(m):
                logit = (f["emb"][m].astype(np.float32) @ q + f["shift"][m]) * f["scale"][m]
                k = int(np.argmax(logit))
                best, sc = f["boxes"][m[k]].tolist(), float(1.0 / (1.0 + np.exp(-logit[k])))
            out.append({"frame": stem, "projected": b.tolist(), "owl_box": best, "score": round(sc, 4)})
        return out

    def score(self, cand, text_or_emb):
        q = self.text(text_or_emb) if isinstance(text_or_emb, str) else np.asarray(text_or_emb, np.float32)
        box = cand["box"]
        views = self.views_for(cand["centroid"], box["lo"], box["hi"])
        per = [(s,) + self.view_score(s, b, q, contrast=True) for s, b in views]
        top = sorted(per, key=lambda t: t[1], reverse=True)[:2]
        sc = float(np.mean([t[1] for t in top])) if top else 0.0
        cs = [t[2] for t in top if t[2] is not None]
        out = {"score": round(sc, 4), "views": [{"frame": s, "score": round(v, 4)} for s, v, _ in per]}
        if self.vocab_emb is not None:
            out["contrast"] = round(float(np.mean(cs)), 4) if cs else None
        return out
