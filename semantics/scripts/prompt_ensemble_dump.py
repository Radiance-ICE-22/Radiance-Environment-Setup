"""Prompt ensembling (11 Dec 2026): the H3 dump (h3_rerank.dump: default query + goal check, all candidates kept) with the
CLIP text embedding of the query and of every negative averaged over 5 templates fixed in advance. Replay with h3_rerank.py replay.
  python scripts/prompt_ensemble_dump.py ens_dev.json folded absent2 pool2"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path.home()/"Radiance/Radiance-Environment-Setup/semantics"))
sys.path.insert(0, str(Path.home()/"Radiance/Radiance-Environment-Setup/semantics/scripts"))
import radiance_semantics.query as Q
T = ["{}", "a photo of a {}.", "a photo of the {}.", "a cropped photo of a {}.", "a photo of a {} in a room."]
_enc = Q.TextEncoder.encode
def encode(self, texts):
    texts = list(texts)
    E = _enc(self, [t.format(x) for x in texts for t in T]).reshape(len(texts), len(T), -1).mean(1)
    return E / np.linalg.norm(E, axis=1, keepdims=True)
Q.TextEncoder.encode = encode
import h3_rerank
h3_rerank.dump(sys.argv[2:], sys.argv[1])
