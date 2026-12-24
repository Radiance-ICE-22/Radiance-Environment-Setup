"""VLM judge, part 2 (~/Radiance/third_party/vlm_venv, GPU; 24 Dec 2026): P(yes) of Qwen3-VL-2B for every crop of vlm_crops.py.

  vlm_venv/bin/python scripts/vlm_score.py DIR            # writes DIR/scores.json
  vlm_venv/bin/python scripts/vlm_score.py DIR --check    # fp16 GPU vs fp32 CPU, free-running answers, CPU time
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402

MODEL, REV = "Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"
CACHE = Path.home() / "Radiance/third_party/hf_cache/hub"
PROMPTS = {"box": 'Does the phrase "{}" correctly describe the main object inside the red box? Answer yes or no.',
           "plain": 'Does this image show an object that the phrase "{}" correctly describes? Answer yes or no.'}


class Judge:
    def __init__(self, device):
        self.device = device
        self.proc = AutoProcessor.from_pretrained(MODEL, revision=REV, cache_dir=CACHE)
        self.m = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REV, cache_dir=CACHE, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
        ids = lambda ws: sorted({t[0] for t in (self.proc.tokenizer.encode(w, add_special_tokens=False) for w in ws) if len(t) == 1})  # noqa: E731
        self.yes, self.no = ids(["yes", "Yes", " yes", " Yes"]), ids(["no", "No", " no", " No"])
        assert self.yes and self.no

    def inputs(self, path, kind, text):
        msg = [{"role": "user", "content": [{"type": "image", "image": Image.open(path).convert("RGB")},
                                            {"type": "text", "text": PROMPTS[kind].format(text)}]}]
        return self.proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True,
                                             return_tensors="pt").to(self.device)

    @torch.no_grad()
    def __call__(self, path, kind, text):
        """(yes share of yes + no, probability mass on yes + no)"""
        p = self.m(**self.inputs(path, kind, text), logits_to_keep=1).logits[0, -1].float().softmax(-1)
        y, n = p[self.yes].sum().item(), p[self.no].sum().item()
        return y / (y + n), y + n

    @torch.no_grad()
    def say(self, path, kind, text):
        x = self.inputs(path, kind, text)
        o = self.m.generate(**x, max_new_tokens=6, do_sample=False)
        return self.proc.tokenizer.decode(o[0, x["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    d = Path(a.dir)
    man = json.loads((d / "manifest.json").read_text())
    if a.check:
        withv = [m for m in man if m["views"]]
        jobs = [(d / "crops" / m["views"][0][k], k, m["text"]) for m in withv[::max(1, len(withv) // 6)][:6] for k in PROMPTS]
        res = {}
        for dev in ("cuda", "cpu"):
            j = Judge(dev)
            t0 = time.time()
            res[dev] = [j(*x) for x in jobs]
            print(dev, f"{(time.time() - t0) / len(jobs):.2f} s per view")
            if dev == "cuda":
                said = [j.say(*x) for x in jobs]
                print("VRAM peak", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GB")
        print("largest fp16-fp32 difference", max(abs(x[0] - y[0]) for x, y in zip(res["cuda"], res["cpu"])))
        print("smallest yes + no mass", min(x[1] for x in res["cuda"]), "| answers", sorted(set(said)))
        return
    j, t0, n = Judge("cuda"), time.time(), 0
    for i, m in enumerate(man):
        for v in m["views"]:
            for k in PROMPTS:
                v["p_" + k], v["mass_" + k] = j(d / "crops" / v[k], k, m["text"])
                n += 1
        if i % 50 == 0:
            print(i, len(man), f"{(time.time() - t0) / max(n, 1):.2f} s per view", flush=True)
    (d / "scores.json").write_text(json.dumps(man, indent=1))
    print("done", n, "views,", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
