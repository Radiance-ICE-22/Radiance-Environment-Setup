#!/usr/bin/env python3
"""The VLM judge's data and figures for the portfolio page (30 Dec 2026 update, BRIEF.md §8), from the real pool4 records.

  python3 docs/portfolio/semantic_architecture/build_judge.py      # any python with Pillow; intellisense08 only (reads the records)

Reads ~/Radiance/sem_arch_2026-12-24/vlm_pool4 (scores.json, crops/; SEMANTIC_EXPERIMENTS.md §4z) and writes
data/judge.json (one point per pool4 query, counts, examples), img/judge_*.jpg (the crops the judge saw) and img/inputs_src_open_fixed.jpg.
"""
import json
import shutil
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
REC = Path.home() / "Radiance/sem_arch_2026-12-24/vlm_pool4"
SCENE = Path.home() / "Radiance/figs/SousVide/gsplats/workspace/src_open_fixed"
OLD, NEW = 0.072, 0.03725
SHOW = [  # scene, phrase, view, file, what the box really shows
    ("backroom", "chainsaw", 2, "judge_chainsaw", "a toy helicopter", "caught"),
    ("mid_gate", "tricycle", 1, "judge_tricycle", "a garden cart", "caught"),
    ("src_open_fixed", "black and white marker on the floor", 1, "judge_marker", "the floor marker", "recovered"),
    ("backroom", "green foam tiles", 0, "judge_foam", "the green foam tiles", "recovered"),
    ("mid_gate", "shopping cart", 2, "judge_shopping_cart", "a garden cart", "fooled"),
]


def main():
    pts = []
    recs = json.loads((REC / "scores.json").read_text())
    for m in recs:
        v = sorted((x["p_box"] for x in m["views"]), reverse=True)[:2]
        p, a = (sum(v) / len(v) if v else None), m["accept_score"]
        before, after = bool(v and a >= OLD), bool(v and a * p >= NEW)
        pts.append({"text": m["text"], "scene": m["scene"], "tier": m["tier"], "kind": "absent" if m["negative"] else "right" if m["hit_box"] else "wrong",
                    "accept_score": a, "p_yes": None if p is None else round(p, 3), "asked": bool(v and a >= NEW), "accepted_before": before, "accepted": after})
    n = lambda k, key: sum(x["kind"] == k and x[key] for x in pts)                      # noqa: E731
    cnt = {key: {k: n(k, key) for k in ("right", "wrong", "absent")} for key in ("accepted_before", "accepted")}
    assert cnt == {"accepted_before": {"right": 69, "wrong": 3, "absent": 16}, "accepted": {"right": 72, "wrong": 2, "absent": 7}}, cnt
    ex = []
    for scene, text, i, name, shows, role in SHOW:
        m = next(m for m in recs if m["scene"] == scene and m["text"] == text)
        q = next(x for x in pts if x["scene"] == scene and x["text"] == text)
        shutil.copyfile(REC / "crops" / m["views"][i]["box"], HERE / "img" / f"{name}.jpg")
        ex.append({"phrase": text, "scene": scene, "img": f"img/{name}.jpg", "box_shows": shows, "role": role, "p_yes_this_view": round(m["views"][i]["p_box"], 3),
                   "p_yes": q["p_yes"], "accept_score": q["accept_score"], "final_score": round(q["accept_score"] * q["p_yes"], 4),
                   "accepted_before": q["accepted_before"], "accepted": q["accepted"], "in_room": q["kind"] != "absent"})
    out = {"source": "pool4, held out, frozen in f1a4877 and scored once on 24 Dec 2026 (SEMANTIC_EXPERIMENTS.md §4z)", "present": 92, "absent": 164,
           "thresholds": {"without_judge": OLD, "with_judge": NEW}, "counts": cnt, "asked": sum(x["asked"] for x in pts), "n": len(pts),
           "auroc": {"without_judge": 0.961, "with_judge": 0.989}, "better": 14, "worse": 1, "p_one_sided_sign_test": 0.0005, "points": pts, "examples": ex,
           "note": "accept_score is null where the search found no candidate. Accepted with the judge when accept_score × p_yes ≥ 0.03725; asked only when accept_score alone reaches it."}
    (HERE / "data/judge.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    fr = sorted(f["file_path"] for f in json.loads((SCENE / "transforms.json").read_text())["frames"])
    im = Image.open(SCENE / fr[len(fr) // 3]).convert("RGB")
    im.thumbnail((1280, 1280))
    im.save(HERE / "img/inputs_src_open_fixed.jpg", quality=85)
    print(cnt, "asked", out["asked"])
    for e in ex:
        print({k: e[k] for k in ("phrase", "p_yes_this_view", "p_yes", "accept_score", "final_score", "accepted_before", "accepted")})


if __name__ == "__main__":
    main()
