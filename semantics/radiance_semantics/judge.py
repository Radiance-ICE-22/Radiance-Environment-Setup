"""VLM judge of the goal check (default since 24 Dec 2026, SEMANTICS.md §38–39).

The chosen goal is cropped from the photos the OWLv2 check uses (2 × the projected box, outlined in red), and Qwen3-VL-2B is asked whether
the phrase describes the boxed object. Goal accepted if  accept_score × mean P(yes) of the best two views ≥ Settings.judge_threshold.
P(yes) ≤ 1, so a goal whose accept score is already below that threshold is rejected without asking.

The model needs a newer transformers than kitchen's, so it runs in its own process and venv (baselines/vlm_server.py), on the CPU
unless RADIANCE_JUDGE_DEVICE=cuda. With Settings.judge_colour (off by default) an accepted goal whose phrase names a colour is also asked
"What color is the <noun>?" on unmarked close crops, and rejected if the phrase's colour gets under COLOUR_MIN of the answer: the yes/no
question lets "blue cup" pass on a red cup. If it is not installed or fails, the query is decided by the check without it
(accept_score ≥ Settings.accept_threshold) and the result says so. RADIANCE_VLM_PYTHON overrides the interpreter.
"""
import base64
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

SIDE, PAD = 512, 2.0
SERVER = Path(__file__).resolve().parents[1] / "baselines" / "vlm_server.py"
LOAD_TIMEOUT, REPLY_TIMEOUT = 180.0, 80.0               # together under Galley's 300 s for one query; a load from a cold disk
                                                        # (first query after a reboot) takes 80-98 s on intellisense08, a warm one 5 s
RETRY_AFTER = 300.0                                     # s without the judge after a failure, so a broken one doesn't stall every query


COLOUR_MIN = 0.2                                        # chosen on the 11 dev colour phrases (30 Dec 2026)
_COLOUR = re.compile(r"\b(red|orange|yellow|green|blue|purple|pink|white|black|grey|gray|brown)\b", re.I)
_JOIN = re.compile(r"\b(?:with|on|in|of|for|by|and)\b", re.I)


class JudgeUnavailable(RuntimeError):
    pass


def split_colour(text):
    """(colour, phrase without it) when exactly one colour word describes the object itself, else None: not for "black and
    white marker", "table with a white cloth" (the cloth's colour) or a bare "orange"."""
    m = _COLOUR.findall(text)
    if len(m) != 1:
        return None
    at, j = _COLOUR.search(text), _JOIN.search(text)
    noun = " ".join((text[:at.start()] + text[at.end():]).split())
    if not text[at.end():].strip() or (j and j.start() < at.start()):
        return None
    return m[0].lower().replace("gray", "grey"), noun


def crop(im, b, pad=PAD, outline=True):
    """Square crop of pad × the box's longer side, clipped to the image, resized to SIDE on its longer side."""
    from PIL import Image, ImageDraw
    W, H = im.size
    cx, cy, half = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) * pad / 2
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(round(min(W, cx + half))), int(round(min(H, cy + half)))
    f = SIDE / max(x1 - x0, y1 - y0)
    out = im.crop((x0, y0, x1, y1)).resize((max(1, round((x1 - x0) * f)), max(1, round((y1 - y0) * f))), Image.BICUBIC)
    if outline:
        ImageDraw.Draw(out).rectangle([(b[0] - x0) * f, (b[1] - y0) * f, (b[2] - x0) * f - 1, (b[3] - y0) * f - 1],
                                      outline=(255, 0, 0), width=4)
    return out


def goal_crops(verifier, cand, pad=PAD, outline=True):
    """JPEG crops of a candidate in the views the OWLv2 check scores."""
    from PIL import Image
    if not hasattr(verifier, "photos"):
        tf = json.loads((verifier.scene_dir / "transforms.json").read_text())
        verifier.photos = {Path(f["file_path"]).stem: verifier.scene_dir / f["file_path"] for f in tf["frames"]}
    out = []
    for stem, b in verifier.views_for(cand["centroid"], cand["box"]["lo"], cand["box"]["hi"]):
        im = Image.open(verifier.photos[stem]).convert("RGB")
        sx, sy = im.size[0] / verifier.cams[stem][5], im.size[1] / verifier.cams[stem][6]
        f = io.BytesIO()
        crop(im, [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], pad, outline).save(f, "JPEG", quality=95)
        out.append(f.getvalue())
    return out


class VlmJudge:
    """Client of vlm_server.py: started on first use (~10 s), kept until close() or this process ends."""

    def __init__(self, python=None, device=None, cache=None, server=SERVER, log=None):
        from .verify import default_hf_cache
        self.python = str(python or os.environ.get("RADIANCE_VLM_PYTHON") or Path.home() / "Radiance/third_party/vlm_venv/bin/python")
        self.device = device or os.environ.get("RADIANCE_JUDGE_DEVICE") or "cpu"
        self.cache, self.server, self.log = cache or default_hf_cache(), server, log
        self._p, self._lines, self._id = None, None, 0
        self._failed = None                             # (time, reason) of the last failure

    def _start(self):
        if not Path(self.python).exists():
            raise JudgeUnavailable(f"not installed: no {self.python} (semantics/scripts/setup_vlm_env.sh)")
        env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
        env["PYTHONNOUSERSITE"] = "1"
        if self.device == "cuda":
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        err = self.log or (sys.stderr if hasattr(sys.stderr, "fileno") else None)
        try:
            err and err.fileno()
        except (OSError, ValueError):                   # a captured stderr (tests)
            err = subprocess.DEVNULL
        self._p = subprocess.Popen([self.python, "-W", "ignore", str(self.server), "--cache", str(self.cache), "--device", self.device],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env, text=True, bufsize=1)
        self._lines = queue.Queue()

        def pump(p=self._p, lines=self._lines):
            for line in p.stdout:
                lines.put(line)
            lines.put(None)
        threading.Thread(target=pump, daemon=True).start()
        self._read(LOAD_TIMEOUT)

    def _read(self, timeout):
        try:
            line = self._lines.get(timeout=timeout)
            if line is None:
                raise JudgeUnavailable(f"the judge process ended (code {self._p.wait()})")
            return json.loads(line)
        except queue.Empty:
            raise JudgeUnavailable(f"no answer within {timeout:.0f} s")
        except ValueError:
            raise JudgeUnavailable("unreadable answer")

    def ask(self, text, crops, colour=None):
        """[P(yes)] per crop, or that colour's share of the answer to "what color is the <text>?"; raises JudgeUnavailable. After a failure it stays unavailable for RETRY_AFTER s, then starts anew."""
        if self._failed and time.time() - self._failed[0] < RETRY_AFTER:
            raise JudgeUnavailable(self._failed[1])
        try:
            if self._p is None or self._p.poll() is not None:
                self._start()
            self._id += 1
            self._p.stdin.write(json.dumps({"id": self._id, "text": text, **({"colour": colour} if colour else {}),
                                            "crops": [base64.b64encode(c).decode() for c in crops]}) + "\n")
            self._p.stdin.flush()
            r = self._read(REPLY_TIMEOUT)
            if r.get("error") or r.get("id") != self._id or len(r.get("p", [])) != len(crops):
                raise JudgeUnavailable(r.get("error") or "unexpected answer")
            self._failed = None
            return r["p"]
        except OSError as e:
            self.close()
            self._failed = (time.time(), f"{type(e).__name__}: {e}")
            raise JudgeUnavailable(self._failed[1])
        except JudgeUnavailable as e:
            self.close()
            self._failed = (time.time(), str(e))
            raise

    def close(self):
        p, self._p = self._p, None
        if p is not None:
            if p.poll() is None:
                p.kill()
            p.wait()


def judge_result(res, verifier, judge, text, s):
    """Apply the judge to a verify.verify_result result, in place. verify gains owl_score (the accept score without the judge)
    and judge {available, asked, p, views, ms}; accept_score and threshold become the ones the decision used."""
    v = res["verify"]
    acc = v["owl_score"] = v["accept_score"]
    if acc is None:                                     # no candidate
        return res
    if acc < s.judge_threshold:                         # P(yes) ≤ 1 cannot lift it over the threshold
        v.update(threshold=s.judge_threshold, accepted=False, judge={"available": True, "asked": False})
        res["accepted"] = False
        return res
    t0 = time.time()
    try:
        crops = goal_crops(verifier, res["candidates"][0])
        p = judge.ask(text, crops) if crops else []
        m = float(np.mean(sorted(p, reverse=True)[:2])) if p else 0.0
        col = split_colour(text) if getattr(s, "judge_colour", False) and acc * m >= s.judge_threshold else None
        share = float(np.mean(judge.ask(col[1], goal_crops(verifier, res["candidates"][0], 1.0, False)[:2], col[0]))) if col else None
    except (JudgeUnavailable, OSError) as e:
        v["judge"] = {"available": False, "reason": str(e)}      # decided at accept_threshold by verify_result
        return res
    ms = round((time.time() - t0) * 1000)
    v.update(accept_score=round(acc * m, 4), threshold=s.judge_threshold, accepted=bool(acc * m >= s.judge_threshold),
             judge={"available": True, "asked": True, "p": round(m, 4), "views": [round(x, 4) for x in p], "ms": ms}, ms=v["ms"] + ms)
    if col:
        v["judge"]["colour"] = {"word": col[0], "share": round(share, 4), "min": COLOUR_MIN}
        v["accepted"] = share >= COLOUR_MIN
    res["accepted"] = v["accepted"]
    return res
