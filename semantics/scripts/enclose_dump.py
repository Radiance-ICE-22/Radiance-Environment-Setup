"""Drone gate (11 Dec 2026): OWLv2 boxes that ENCLOSE a candidate's projected box.

The goal check matches an OWLv2 box to a candidate's projected box by IoU >= 0.2, or by the OWLv2 box lying mostly
inside the projected box. A fragment of a thin object (the drone gate's base pipes, a lamp pole) projects to a small box
inside the OWLv2 box of the whole object, so neither clause matches. Rule fixed before any result: an OWLv2 box also
matches when it contains >= 80 % of the projected box and is at most 16 x its area.

This runs the H3 dump (h3_rerank.dump: default query + goal check, all candidates kept) with that clause added to
OwlVerifier.view_score. Replay with h3_rerank.py replay.
  python scripts/enclose_dump.py enclose_dev.json folded absent2 pool2
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import radiance_semantics.verify as V  # noqa: E402

CONTAIN, MAX_RATIO = 0.8, 16.0


def view_score(self, stem, box2d, q, contrast=False):
    f = self.frame(stem)
    iou, inside, rel = V.iou_many(box2d, f["boxes"])
    enclose = (inside * rel >= CONTAIN) & (rel <= MAX_RATIO)          # intersection / projected area, OWLv2 / projected
    m = np.flatnonzero((iou >= 0.2) | ((inside >= 0.8) & (rel >= 0.10)) | enclose)
    if not len(m):
        return (0.0, None) if contrast else 0.0
    logit = (f["emb"][m].astype(np.float32) @ q + f["shift"][m]) * f["scale"][m]
    k = int(np.argmax(logit))
    sc = float(1.0 / (1.0 + np.exp(-logit[k])))
    if not contrast:
        return sc
    Vv = self._contrast_vocab(q)
    if Vv is None:
        return sc, None
    j = m[k]
    lv = (Vv @ f["emb"][j].astype(np.float32) + f["shift"][j]) * f["scale"][j]
    return sc, float(logit[k] - lv.max())


V.OwlVerifier.view_score = view_score

if __name__ == "__main__":
    import h3_rerank
    h3_rerank.dump(sys.argv[2:], sys.argv[1])
