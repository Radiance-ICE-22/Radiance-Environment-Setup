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

Enclosing boxes (11 Dec 2026, SEMANTICS.md §30): an OWLv2 box also matches a projected box when it contains ≥ 80 % of it
and is at most 16 × its area, so a fragment of a thin object (a lamp pole, a gate's base pipes, tripod legs) is scored
on the OWLv2 box of the whole object. An option, OFF by default (enclose=ENCLOSE turns it on): it gained on dev (62 vs 60
right goals at 2 % absents, threshold 0.0815) but not on the held-out pool3 (42 vs 42 right, 5 vs 4 of 168 absents).
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np


ENCLOSE = (0.8, 16.0)           # (share of the projected box inside the OWLv2 box, max OWLv2 / projected area)


def match_boxes(box2d, boxes, enclose=None):
    """Indices of the OWLv2 boxes that match a projected box: IoU ≥ 0.2, or mostly inside it and at least 10 % of its
    area (the projected AABB is looser than the object), or (enclose) containing most of it and not too large."""
    iou, inside, rel = iou_many(box2d, boxes)
    ok = (iou >= 0.2) | ((inside >= 0.8) & (rel >= 0.10))
    if enclose is not None:
        ok |= (inside * rel >= enclose[0]) & (rel <= enclose[1])     # intersection / projected area; OWLv2 / projected
    return np.flatnonzero(ok)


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
                 vocab=None, syn_cos=0.8, enclose=None):
        self.scene_dir = Path(scene_dir)
        self.enclose = enclose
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
        """Best OWLv2 score among the boxes that match the projected box (match_boxes). With contrast, returns (score, contrast):
        the query's logit on that box minus the best non-synonym vocabulary logit there (None without a vocabulary)."""
        f = self.frame(stem)
        m = match_boxes(box2d, f["boxes"], self.enclose)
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
            m = match_boxes(b, f["boxes"], self.enclose)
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


# ──────────────────────────────────────────────────────────────── the default query path (7 Dec 2026)
MODEL = "google/owlv2-base-patch16-ensemble"
PROMPT = "a photo of a {}"
MAX_TOKENS = 16
VOCAB_FILE = Path(__file__).resolve().parents[1] / "baselines" / "vocab_coco80.txt"


def default_hf_cache():
    import os
    return os.environ.get("RADIANCE_HF_CACHE", str(Path.home() / "Radiance" / "third_party" / "hf_cache" / "hub"))


class OwlTextEncoder:
    """OWLv2's text tower on the CPU (transformers is already in kitchen; weights from the local HF cache, offline).
    Unit text embeddings for "a photo of a {text}", memoised. ~10 s to load, then ~0.1–0.5 s per new phrase.
    Equal to the owlv2 env's owl_features.py --text-out output to 2e-7."""

    def __init__(self, cache_dir=None, device="cpu", prompt=PROMPT):
        self.cache_dir, self.device, self.prompt = cache_dir or default_hf_cache(), device, prompt
        self._m = None
        self._memo = {}

    def _load(self):
        if self._m is None:
            import os
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
            proc = Owlv2Processor.from_pretrained(MODEL, cache_dir=self.cache_dir)
            model = Owlv2ForObjectDetection.from_pretrained(MODEL, cache_dir=self.cache_dir).to(self.device).eval()
            self._m = (proc, model)
        return self._m

    def seed(self, texts, emb):
        for t, e in zip(texts, emb):
            self._memo.setdefault(str(t), np.asarray(e, np.float32))

    def encode(self, texts):
        new = [t for t in dict.fromkeys(texts) if t not in self._memo]
        if new:
            import torch
            proc, model = self._load()
            # OWLv2 reads 16 tokens (~11 words after the prompt); a longer phrase is cut there instead of failing
            tok = proc(text=[self.prompt.format(t) for t in new], return_tensors="pt", padding=True,
                       truncation=True, max_length=MAX_TOKENS)
            with torch.no_grad():
                q = model.owlv2.get_text_features(input_ids=tok["input_ids"].to(self.device),
                                                  attention_mask=tok["attention_mask"].to(self.device))
            q = (q / (q.norm(dim=-1, keepdim=True) + 1e-6)).float().cpu().numpy()
            self.seed(new, q)
        return np.stack([self._memo[t] for t in texts])


def sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-x)))


def verify_result(res, verifier, q_emb, s):
    """Apply the default verification to a query.run_query result, in place, and return it.

    Goal choice: among the candidates, the argmax of (cluster score / top cluster score) ** s.rerank_beta × OWLv2 score
    becomes rank 1 (the others keep their relevancy order; each keeps "relevancy_rank"). Acceptance: the chosen
    candidate is reported as the goal only if peak × OWLv2 × sigmoid(contrast) ≥ s.accept_threshold
    (0.072, SEMANTIC_EXPERIMENTS.md §4h; with enclosing boxes it would be 0.0815, §4r, not adopted)."""
    import time
    t0 = time.time()
    cands = res["candidates"]
    if not cands:
        res["verify"] = {"available": True, "accepted": False, "accept_score": None, "threshold": s.accept_threshold,
                         "chosen_relevancy_rank": None, "reason": "no candidate above the relevancy threshold"}
        res["accepted"] = False
        return res
    for c in cands:
        v = verifier.score(c, q_emb)
        c["owl"], c["contrast"] = v["score"], v.get("contrast")
        c["owl_views"] = len(v["views"])
    s0 = max(cands[0]["score"], 1e-12)
    j = int(np.argmax([(c["score"] / s0) ** s.rerank_beta * c["owl"] for c in cands]))
    for i, c in enumerate(cands):
        c["relevancy_rank"] = i + 1
    order = [cands[j]] + [c for i, c in enumerate(cands) if i != j]
    for r, c in enumerate(order):
        c["rank"] = r + 1
    res["candidates"] = order
    top = order[0]
    acc = res["peak"] * top["owl"] * sigmoid(top["contrast"] or 0.0)
    res["verify"] = {"available": True, "model": MODEL, "vocabulary": len(verifier.vocab),
                     "chosen_relevancy_rank": j + 1, "accept_score": round(acc, 4), "threshold": s.accept_threshold,
                     "accepted": bool(acc >= s.accept_threshold), "ms": round((time.time() - t0) * 1000)}
    res["accepted"] = res["verify"]["accepted"]
    return res


class QueryVerifier:
    """One OWLv2 text encoder and one OwlVerifier per scene directory, for the query worker and the CLI.
    With s.judge the VLM judge (judge.py) then decides on the chosen goal.
    A scene without OWLv2 frame features (semantics/owlv2/frames) is answered unverified, with the reason."""

    def __init__(self, text_encoder=None, vocab_file=VOCAB_FILE, enclose=None, judge=None):
        self._judge = judge
        self.text = text_encoder or OwlTextEncoder()
        self.enclose = enclose
        self.vocab_file = Path(vocab_file)
        self._v = {}

    def verifier(self, scene_dir):
        scene_dir = Path(scene_dir)
        if scene_dir not in self._v:
            try:
                v = OwlVerifier(scene_dir, enclose=self.enclose)
            except FileNotFoundError:
                v = None
            if v is not None:
                if v._texts:
                    self.text.seed(list(v._texts), list(v._texts.values()))
                if v.vocab_emb is None and self.vocab_file.exists():
                    vocab = [ln.strip() for ln in self.vocab_file.read_text().splitlines() if ln.strip()]
                    v.vocab, v.vocab_emb = vocab, self.text.encode(vocab)
            self._v[scene_dir] = v
        return self._v[scene_dir]

    def apply(self, res, scene_dir, text, s):
        if not getattr(s, "verify", True):
            res["verify"] = {"available": False, "reason": "verification off"}
            res["accepted"] = bool(res["candidates"])
            return res
        v = self.verifier(scene_dir)
        if v is None:
            res["verify"] = {"available": False, "reason": f"no OWLv2 frame features in {Path(scene_dir) / 'semantics' / 'owlv2'}"
                                                             " (semantics/baselines/owl_features.py --scene, owlv2 env, GPU)"}
            res["accepted"] = bool(res["candidates"])
            return res
        verify_result(res, v, self.text.encode([text])[0], s)
        if getattr(s, "judge", False):
            from .judge import VlmJudge, judge_result
            if self._judge is None:
                self._judge = VlmJudge()
            judge_result(res, v, self._judge, text, s)
        return res
