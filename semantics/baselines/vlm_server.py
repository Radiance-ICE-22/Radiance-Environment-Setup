"""VLM judge server: P(yes) of Qwen3-VL-2B that a phrase describes the red-boxed object in a crop (default query since 24 Dec 2026).

Runs in ~/Radiance/third_party/vlm_venv (scripts/setup_vlm_env.sh; kitchen's transformers is too old), started and stopped by
radiance_semantics.judge.VlmJudge. One JSON line in, one out; exits when stdin closes, i.e. with the process that started it.
    ← {"ready": true, "load_s": 5.1}
    → {"id": 1, "text": "red tool chest", "crops": ["<base64 JPEG>", ...]}
    ← {"id": 1, "p": [0.98, ...]}   or   {"id": 1, "error": "..."}
With "colour": "red" in the request, text is the phrase without its colour word and p is red's share of the answer to "What color is
the <text>?" among COLOURS (judge.split_colour, Settings.judge_colour).
"""
import argparse
import base64
import io
import json
import os
import sys
import time

sys.path[0:1] = []                                      # nothing next to this file may shadow a library
os.environ.setdefault("HF_HUB_OFFLINE", "1")
MODEL, REV = "Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"
PROMPT = 'Does the phrase "{}" correctly describe the main object inside the red box? Answer yes or no.'
COLOUR_PROMPT = "What color is the {} in this image? Answer with one word."
COLOURS = "red orange yellow green blue purple pink white black grey brown".split()


class Judge:
    def __init__(self, cache, device):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch, self.device = torch, device
        self.proc = AutoProcessor.from_pretrained(MODEL, revision=REV, cache_dir=cache)
        self.m = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REV, cache_dir=cache, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
        tok = self.proc.tokenizer
        ids = lambda ws: sorted({t[0] for t in (tok.encode(w, add_special_tokens=False) for w in ws) if len(t) == 1})  # noqa: E731
        self.yes, self.no = ids(["yes", "Yes", " yes", " Yes"]), ids(["no", "No", " no", " No"])
        assert self.yes and self.no
        first = lambda w: {tok.encode(v, add_special_tokens=False)[0] for v in (w, w.capitalize(), " " + w, " " + w.capitalize())}  # noqa: E731
        self.colours = {c: sorted(first(c) | (first("gray") if c == "grey" else set())) for c in COLOURS}

    def __call__(self, jpeg, text, colour=None):
        """yes / (yes + no) of the first answer token; with a colour, that colour's share of the answer."""
        if colour:
            p = self.answer(jpeg, COLOUR_PROMPT.format(text))
            m = {c: p[i].sum().item() for c, i in self.colours.items()}
            return m[colour] / sum(m.values())
        p = self.answer(jpeg, PROMPT.format(text))
        y, n = p[self.yes].sum().item(), p[self.no].sum().item()
        return y / (y + n)

    def answer(self, jpeg, prompt):
        """Probabilities of the first answer token."""
        from PIL import Image
        im = Image.open(io.BytesIO(jpeg)).convert("RGB")
        msg = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        x = self.proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True,
                                          return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            return self.m(**x, logits_to_keep=1).logits[0, -1].float().softmax(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = ap.parse_args()
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)                                       # stray prints from libraries → stderr
    t0 = time.time()
    j = Judge(a.cache, a.device)
    out.write(json.dumps({"ready": True, "load_s": round(time.time() - t0, 1)}) + "\n")
    for line in sys.stdin:
        r = {}
        try:
            r = json.loads(line)
            reply = {"p": [round(j(base64.b64decode(c), r["text"], r.get("colour")), 6) for c in r["crops"]]}
        except Exception as e:                          # the caller falls back to the check without the judge
            reply = {"error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps({"id": r.get("id"), **reply}) + "\n")


if __name__ == "__main__":
    main()
