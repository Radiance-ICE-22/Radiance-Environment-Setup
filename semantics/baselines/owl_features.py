"""OWLv2 per-frame box features for the 2D verifier (radiance_semantics/verify.py) — `owlv2` conda env, GPU, offline.

OWLv2 (google/owlv2-base-patch16-ensemble) predicts, for every one of its 60 × 60 image patches, a box and a class
embedding that is compared with a text embedding:  logit = (<ê_img, ê_txt> + shift) · scale,  score = sigmoid(logit),
where ê are unit vectors and shift / scale come from the image side only. Everything on the image side is therefore
query-independent, so it is computed here once per scene, and a query only needs its text embedding and dot products
(CPU). Per frame we keep the `--keep` boxes with the highest objectness.

  ~/Radiance/figs/miniconda3/envs/owlv2/bin/python semantics/baselines/owl_features.py --scene mid_gate
  ~/Radiance/figs/miniconda3/envs/owlv2/bin/python semantics/baselines/owl_features.py --texts-from <query json> ... \
      --text-out <workspace>/<scene>/semantics/owlv2/texts.npz

Output: gsplats/workspace/<scene>/semantics/owlv2/frames/<stem>.npz with
  boxes  [k, 4] float32  x0 y0 x1 y1 in ORIGINAL image pixels
  emb    [k, 512] float16 unit class embeddings
  shift, scale, objectness  [k] float32
and owlv2/meta.json (model, image size, keep, time). --check compares the manual score with the model's own logits.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MODEL = "google/owlv2-base-patch16-ensemble"
WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"
PROMPT = "a photo of a {}"


def load(device):
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    proc = Owlv2Processor.from_pretrained(MODEL)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL).to(device).eval()
    return torch, proc, model


def image_side(torch, proc, model, img, device):
    """Per-patch boxes (normalised to the padded square), unit class embeddings, shift, scale, objectness."""
    px = proc(images=img, return_tensors="pt")["pixel_values"].to(device)
    with torch.no_grad():                    # fp32: fp16 autocast moved logits by up to 3 (checked 1 Dec 2026)
        feat_map = model.image_embedder(pixel_values=px)[0]                    # [1, 60, 60, 768]
        b, h, w, d = feat_map.shape
        feats = feat_map.reshape(b, h * w, d)
        boxes = model.box_predictor(feats, feat_map)                            # [1, n, 4] cx cy w h in [0, 1]
        head = model.class_head
        e = head.dense0(feats)
        e = e / (torch.linalg.norm(e, dim=-1, keepdim=True) + 1e-6)
        shift = head.logit_shift(feats)[..., 0]
        scale = (head.elu(head.logit_scale(feats)) + 1)[..., 0]
        obj = model.objectness_predictor(feats)
    return [t[0].float().cpu().numpy() for t in (boxes, e, shift, scale, obj)]


def text_side(torch, proc, model, texts, device, prompt=PROMPT):
    tok = proc(text=[prompt.format(t) for t in texts], return_tensors="pt", padding=True)
    with torch.no_grad():
        q = model.owlv2.get_text_features(input_ids=tok["input_ids"].to(device),
                                          attention_mask=tok["attention_mask"].to(device))
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
    return q.float().cpu().numpy()


def frames_of(scene, ws=WS):
    ws = Path(ws)
    tf = json.loads((ws / scene / "transforms.json").read_text())
    return [(Path(f["file_path"]).stem, ws / scene / f["file_path"]) for f in sorted(tf["frames"], key=lambda f: f["file_path"])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene")
    ap.add_argument("--workspace", default=str(WS), help=f"gsplats workspace holding <scene>/ (default {WS})")
    ap.add_argument("--keep", type=int, default=1500, help="boxes kept per frame, by objectness")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="verify the manual score against the model's logits")
    ap.add_argument("--texts-from", nargs="*", default=[], help="query JSON files whose texts to encode")
    ap.add_argument("--texts", nargs="*", default=[])
    ap.add_argument("--texts-file", help="one text per line (e.g. baselines/vocab_coco80.txt, the verifier's contrast vocabulary)")
    ap.add_argument("--text-out")
    ap.add_argument("--prompt", default=PROMPT)
    a = ap.parse_args(argv)
    from PIL import Image
    device = "cuda"
    torch, proc, model = load(device)

    if a.text_out:
        texts = list(a.texts)
        if a.texts_file:
            texts += [ln.strip() for ln in Path(a.texts_file).read_text().splitlines() if ln.strip()]
        for p in a.texts_from:
            texts += [q["text"] for q in json.loads(Path(p).read_text())["queries"]]
        texts = sorted(set(texts))
        emb = text_side(torch, proc, model, texts, device, a.prompt)
        Path(a.text_out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.text_out, texts=np.array(texts), emb=emb.astype(np.float32), prompt=a.prompt, model=MODEL)
        print(f"{len(texts)} texts → {a.text_out}")
        if not a.scene:
            return 0

    out = Path(a.workspace) / a.scene / "semantics" / "owlv2" / "frames"
    out.mkdir(parents=True, exist_ok=True)
    frames = frames_of(a.scene, a.workspace)[: a.limit or None]
    t0 = time.time()
    done = 0
    for stem, path in frames:
        dst = out / f"{stem}.npz"
        if dst.exists() and not a.check:
            continue
        img = Image.open(path).convert("RGB")
        W, H = img.size
        boxes, e, shift, scale, obj = image_side(torch, proc, model, img, device)
        if a.check:                                           # manual score == model logits for one text
            q = text_side(torch, proc, model, ["chair"], device, a.prompt)
            manual = (e @ q[0] + shift) * scale
            inp = proc(text=[[a.prompt.format("chair")]], images=img, return_tensors="pt").to(device)
            with torch.no_grad():
                ref = model(**inp).logits[0, :, 0].float().cpu().numpy()
            print(f"check {stem}: max |manual - model| = {np.abs(manual - ref).max():.4f} "
                  f"(logit range {ref.min():.1f} .. {ref.max():.1f})")
            return 0
        k = min(a.keep, len(obj))
        top = np.argsort(-obj)[:k]
        S = max(W, H)                                         # the processor pads to a square, then resizes
        cx, cy, bw, bh = (boxes[top].T * S)
        xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1).astype(np.float32)
        np.savez(dst, boxes=xyxy, emb=e[top].astype(np.float16), shift=shift[top].astype(np.float32),
                 scale=scale[top].astype(np.float32), objectness=obj[top].astype(np.float32), size=np.array([W, H]))
        done += 1
        if done % 25 == 0:
            print(f"  {done}/{len(frames)} frames, {(time.time() - t0) / done:.2f} s/frame", flush=True)
    meta = {"model": MODEL, "keep": a.keep, "frames": len(frames), "seconds": round(time.time() - t0, 1),
            "prompt": a.prompt, "score": "sigmoid((<e_img, e_txt> + shift) * scale)"}
    mp = out.parent / "meta.json"
    if done or not mp.exists():        # a resumed run with nothing new keeps the extraction's own record
        if done < len(frames) and mp.exists():
            meta["seconds"] = round(json.loads(mp.read_text()).get("seconds", 0) + meta["seconds"], 1)
        mp.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{a.scene}: {done} new frames in {meta['seconds']} s → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
