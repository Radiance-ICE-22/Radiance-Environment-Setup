"""Third-scorer probe, part 2 (owlv2 env, CPU; 11 Dec 2026): SigLIP scores of the crops from siglip_crops.py.

Each crop gets SigLIP's own pairwise probability sigmoid(scale * cos + bias) for "a photo of a {text}" (no other labels
involved, unlike CLIP's softmax). google/siglip-base-patch16-224 from the local HF cache, offline. Writes the manifest
back with "siglip" per crop.

  HF_HUB_OFFLINE=1 ~/Radiance/figs/miniconda3/envs/owlv2/bin/python scripts/siglip_score.py <dir>
"""
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, SiglipModel

MODEL = "google/siglip-base-patch16-224"
CACHE = os.environ.get("RADIANCE_HF_CACHE", str(Path.home() / "Radiance/third_party/hf_cache/hub"))


def main(d):
    d = Path(d)
    man = json.loads((d / "manifest.json").read_text())
    proc = AutoProcessor.from_pretrained(MODEL, cache_dir=CACHE)
    model = SiglipModel.from_pretrained(MODEL, cache_dir=CACHE).eval()
    texts = sorted({m["text"] for m in man})
    with torch.no_grad():
        tok = proc(text=[f"a photo of a {t}" for t in texts], padding="max_length", return_tensors="pt")
        T = model.get_text_features(**tok)
        T = T / T.norm(dim=-1, keepdim=True)
        temb = dict(zip(texts, T))
        scale, bias = model.logit_scale.exp(), model.logit_bias
        n = 0
        for m in man:
            for c in m["crops"]:
                im = Image.open(d / "crops" / c["file"]).convert("RGB")
                x = proc(images=im, return_tensors="pt")
                e = model.get_image_features(**x)
                e = e / e.norm(dim=-1, keepdim=True)
                logit = float((e[0] @ temb[m["text"]]) * scale + bias)
                c["siglip_logit"] = logit
                c["siglip"] = float(torch.sigmoid(torch.tensor(logit)))
                n += 1
            if n and n % 200 < len(m["crops"]):
                print(n, "crops", flush=True)
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    print("scored", n, "crops")


if __name__ == "__main__":
    main(sys.argv[1])
