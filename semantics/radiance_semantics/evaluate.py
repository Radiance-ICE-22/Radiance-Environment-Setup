"""Phase 5 evaluation: every variant × the frozen query set of a scene → per-query records and metrics.

Variants (docs/SEMANTICS_PLAN.md, Phase 5):
    L-C   lift table, CLIP query
    L-CD  lift table, CLIP query + DINO at query time (relevancy diffused over the DINO-weighted kNN
          graph, candidates split where their DINO features form two groups; query.Settings)
    F-C   FMGS trained on CLIP alone (DINO loss and pixel alignment off) — the fmgs_c table
    F-CD  FMGS with its paper weights — the fmgs table

Per positive query: the top candidate is scored against EVERY annotated instance (hit = query.score_against
for any instance), the error is the distance from its centroid to the nearest instance. Failures are sorted
into "no candidate", "bad position" (missed, but the top centroid within `near` m of an instance: the right
object, badly localised) and "wrong object".
Negatives (objects not in the scene): the relative threshold always keeps the best-matching Gaussians, so
a fixed false-positive rate says little; we report it at the fixed relevancy floor (any candidate = false
positive) AND a threshold-free separation: the AUROC of the query's peak relevancy, positives vs negatives.

The OWLv2 goal check (verify.QueryVerifier, the default query since 7 Dec 2026) runs here too, so this is the one
scorer: it re-ranks the candidates (the hit is scored on the re-ranked top) and accepts or rejects the goal. Each record
carries accepted / accept_score / verified; the metrics add the default system's numbers under the box rule
("verified": accepted right goals, accepted wrong goals, absent objects accepted) and the acceptance curve over the
accept score. A scene without OWLv2 frame features (semantic_pipeline.py's owl step) is scored unverified: every
candidate is accepted, as the query does. --no-verify scores relevancy alone (the pre-7 Dec numbers).
The VLM judge (judge.py, default since 24 Dec) is part of it: accept_score includes it, owl_score is the score without it; --no-judge
turns it off.

    python -m radiance_semantics.evaluate --scene backroom                    # all four variants, set phase5
    python -m radiance_semantics.evaluate --report out/ --scenes backroom GTN_lab_v1   # CSV + LaTeX table
    python -m radiance_semantics.evaluate --scene flightroom --set folded --variants L-C  # the folded dev set (67/31)

Writes semantics/<run>/eval/<variant>.json (records + metrics) per scene for the phase5 set, and
semantics/<run>/eval/<set>/<variant>.json for any other --set (e.g. phase1_gate), so a run on another set never
overwrites a Phase 5 result; Galley and --report read only the phase5 files. Settings are the query defaults,
never tuned on this set (the five Phase 1 queries were the development set).
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from .query import Scene, Settings, run_query, score_against

VARIANTS = {
    "L-C": ("lift", {}),
    "L-CD": ("lift", {"dino_diffuse": True, "dino_split": True}),
    "F-C": ("fmgs_c", {}),
    "F-CD": ("fmgs", {}),
}
def parse_variant(v):
    """"L-C" → ("lift", {}, ""); "L-C@480" → the lift_w480 table (feature-width sweep); "F-CD@ms" → the
    fmgs_ms table (a teacher variant built with --table-suffix _ms)."""
    import re
    name, _, tag = v.partition("@")
    if name not in VARIANTS or (tag and not re.fullmatch(r"[a-z0-9]{1,16}", tag)):
        raise ValueError(f"unknown variant {v!r} ({', '.join(VARIANTS)}, optionally @<width> or @<suffix>)")
    backend, over = VARIANTS[name]
    return backend, over, (f"_w{tag}" if tag.isdigit() else f"_{tag}") if tag else ""


DEFAULT_SET = "phase5"
FOLDED = "folded"           # phase5 + both splits of the enlarged pool (the 1 Dec test split was folded into dev on 5 Dec)


def select_queries(queries, set_name=DEFAULT_SET, split=None):
    """The annotated queries (placed, or absent) of a query set. "folded" = the folded dev set of 5 Dec 2026:
    phase5 plus the pool (scripts/neg_sweep.split_queries "devtest"); --split picks one split of the pool."""
    ok = [q for q in queries if q.get("negative") or q.get("position") is not None]
    sets = ("phase5", "pool") if set_name == FOLDED else (set_name,)
    out = [q for q in ok if q.get("set") in sets]
    if split:                     # enlarged pool: run ONLY this split, so the other one is never looked at
        out = [q for q in out if q.get("split") == split]
    return out


def eval_dir(run, set_name=DEFAULT_SET):
    """Where the eval files of `set_name` live: <run>/eval for phase5 (the path Galley and --report read),
    <run>/eval/<set> for any other set (the readers glob eval/*.json, so they never see these)."""
    import re
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", set_name) or set_name in (".", ".."):
        raise ValueError(f"bad query set name {set_name!r}")
    d = run.semantics_dir / run.run / "eval"
    return d if set_name == DEFAULT_SET else d / set_name


NEAR = 1.5          # m: a miss whose top centroid is this close to an instance is "bad position"


def score_instances(result, instances, boxes=None):
    """Best score_against over the annotated instances, under both rules (old: hit/error/rank_of_hit; box rule:
    hit_box/error_box/rank_of_hit_box, see query.score_against), plus the nearest-instance error."""
    boxes = list(boxes or []) + [None] * (len(instances) - len(boxes or []))
    if not result["candidates"]:
        return {"hit": False, "error": None, "rank_of_hit": None, "instance": None,
                "hit_box": False, "error_box": None, "rank_of_hit_box": None}
    scs = [dict(score_against(result, p, gt_box=b), instance=i) for i, (p, b) in enumerate(zip(instances, boxes))]
    big = 1e9
    sc = dict(max(scs, key=lambda c: (c["hit"], -(c["error"] if c["error"] is not None else big))))
    sb = max(scs, key=lambda c: (c["hit_box"], -(c["error_box"] if c["error_box"] is not None else big)))
    sc.update(hit_box=sb["hit_box"], error_box=sb["error_box"], instance_box=sb["instance"])
    r = [c["rank_of_hit"] for c in scs if c["rank_of_hit"] is not None]
    rb = [c["rank_of_hit_box"] for c in scs if c["rank_of_hit_box"] is not None]
    sc["rank_of_hit"], sc["rank_of_hit_box"] = (min(r) if r else None), (min(rb) if rb else None)
    return sc


def failure_kind(rec):
    if rec["hit"]:
        return None
    if rec["error"] is None:
        return "no candidate"
    return "bad position" if rec["error"] <= NEAR else "wrong object"


def auroc(pos, neg):
    """P(score of a random positive > score of a random negative), ties count half. None if a side is empty."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    gt = (pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()
    return float(gt / (len(pos) * len(neg)))


def accept_curve(records, score="peak", hit_key="hit"):
    """Operating curve of the "is it there?" decision, threshold-free.

    Every query has a top candidate (or none) fixed by the evaluation floor; a second, stricter acceptance
    threshold t on `score` (the peak relevancy today; any per-query confidence later) decides whether that
    candidate is reported at all. Sweeping t gives, per operating point:
        hits     present queries accepted AND hit (correct goal)
        wrong    present queries accepted but missed (a confident wrong goal: as bad as a false positive)
        fire     absent queries accepted (false positives)
    A query without a candidate is never accepted. t only rises above the floor, so the curve is exact for the
    candidates the evaluation produced (a stricter floor would also raise τ and could reshape clusters; the
    floor sweep in scripts/floor_sweep.py measures that).
    Returns (points, summary): points sorted from strict to permissive, summary = hits at 0 absent firing,
    hits at ≤ 10 % absent firing, and hit_auc = area under hit-rate vs absent-firing-rate (its maximum is the
    hit rate; equal to hit_rate × AUROC-of-hits-vs-absents)."""
    pos = [r for r in records if not r["negative"]]
    neg = [r for r in records if r["negative"]]
    acc = lambda r: r["n_candidates"] > 0                                      # noqa: E731
    s = lambda r: float(r.get(score) if r.get(score) is not None else -np.inf)  # noqa: E731
    ts = sorted({s(r) for r in records if acc(r)}, reverse=True)
    pts = [{"t": None, "hits": 0, "wrong": 0, "fire": 0}]
    for t in ts:
        pts.append({"t": round(t, 4),
                    "hits": sum(acc(r) and bool(r.get(hit_key)) and s(r) >= t for r in pos),
                    "wrong": sum(acc(r) and not r.get(hit_key) and s(r) >= t for r in pos),
                    "fire": sum(acc(r) and s(r) >= t for r in neg)})
    n_pos, n_neg = len(pos), len(neg)
    summ = {"n_pos": n_pos, "n_neg": n_neg}
    if n_pos:
        best_at = lambda fmax: max(p["hits"] for p in pts if p["fire"] <= fmax)   # noqa: E731
        summ["hits_at_0_absent"] = best_at(0)
        summ["hits_at_10pct_absent"] = best_at(int(np.floor(0.10 * n_neg))) if n_neg else None
        if n_neg:
            x = [p["fire"] / n_neg for p in pts] + [1.0]
            y = [p["hits"] / n_pos for p in pts] + [pts[-1]["hits"] / n_pos]
            summ["hit_auc"] = round(float(np.sum(np.diff(x) * (np.array(y[1:]) + np.array(y[:-1])) / 2)), 3)
    return pts, summ


def aggregate(records):
    pos = [r for r in records if not r["negative"]]
    neg = [r for r in records if r["negative"]]
    errs = [r["error"] for r in pos if r["error"] is not None]
    hits = [r for r in pos if r["hit"]]
    kinds = {}
    for r in pos:
        k = failure_kind(r)
        if k:
            kinds[k] = kinds.get(k, 0) + 1
    m = {
        "n_pos": len(pos), "n_neg": len(neg),
        "hit_rate": round(len(hits) / len(pos), 3) if pos else None,
        "hits": len(hits),
        "error_median_m": round(float(np.median(errs)), 3) if errs else None,
        "error_p90_m": round(float(np.percentile(errs, 90)), 3) if errs else None,
        "ambiguous_rate": round(sum(r["ambiguous"] for r in pos) / len(pos), 3) if pos else None,
        "feasible_rate": round(sum(bool(r["gap_ok"]) for r in hits) / len(hits), 3) if hits else None,
        "neg_fp_rate": round(sum(r["n_candidates"] > 0 for r in neg) / len(neg), 3) if neg else None,
        "neg_auroc": auroc([r["peak"] for r in pos], [r["peak"] for r in neg]),
        "query_ms_median": int(np.median([r["ms"] for r in records])) if records else None,
        "failures": kinds,
    }
    if m["neg_auroc"] is not None:
        m["neg_auroc"] = round(m["neg_auroc"], 3)
    _, c = accept_curve(records)
    m.update({k: c.get(k) for k in ("hits_at_0_absent", "hits_at_10pct_absent", "hit_auc")})
    hb = [r for r in pos if r.get("hit_box")]                       # box rule (1 Dec 2026), reported alongside
    m["hits_box"] = len(hb)
    m["hit_rate_box"] = round(len(hb) / len(pos), 3) if pos else None
    _, cb = accept_curve(records, hit_key="hit_box")
    m.update({k + "_box": cb.get(k) for k in ("hits_at_0_absent", "hit_auc")})
    m["verified"] = verified_metrics(records)
    return m


def verified_metrics(records):
    """The default system's numbers (OWLv2 goal check): a present query counts only if its goal is accepted AND right
    (box rule; old rule alongside), an accepted wrong goal is as bad as an absent object accepted. None when no record
    was verified (no OWLv2 features, or --no-verify)."""
    if not any(r.get("verified") for r in records):
        return None
    pos = [r for r in records if not r["negative"]]
    neg = [r for r in records if r["negative"]]
    acc = [r for r in pos if r.get("accepted")]
    v = {"n_pos": len(pos), "n_neg": len(neg), "n_verified": sum(bool(r.get("verified")) for r in records),
         "right_goals": sum(bool(r.get("hit_box")) for r in pos),
         "accepted_right": sum(bool(r.get("hit_box")) for r in acc),
         "accepted_wrong": sum(not r.get("hit_box") for r in acc),
         "rejected_right": sum(bool(r.get("hit_box")) and not r.get("accepted") for r in pos),
         "absent_accepted": sum(bool(r.get("accepted")) for r in neg),
         "accepted_right_old": sum(bool(r.get("hit")) for r in acc),
         "reranked": sum((r.get("relevancy_rank") or 1) > 1 for r in records)}
    _, c = accept_curve(records, score="accept_score", hit_key="hit_box")
    v.update(hits_at_0_absent=c.get("hits_at_0_absent"), hit_auc=c.get("hit_auc"))
    return v


def build_cost(table, teachers_meta=None):
    """Build time (min), peak VRAM (GB), table size (MB) of a table, from its index.json metrics."""
    met = table.index.get("metrics", {})
    part = met.get("fmgs") or met.get("lift") or {}
    secs = part.get("seconds")
    if part.get("steps") and part.get("it_per_s"):          # FMGS: a run resumed after an interruption
        secs = part["steps"] / part["it_per_s"]                # records only its last leg in "seconds"
    vram = part.get("peak_vram_mib_device") or part.get("peak_vram_mib")
    size = sum(f.stat().st_size for f in Path(table.path).iterdir() if f.is_file()) / 2 ** 20
    out = {"build_min": round(secs / 60, 1) if secs else None, "peak_vram_gb": round(vram / 1024, 2) if vram else None,
           "table_mb": round(size, 1)}
    if teachers_meta:
        out["teachers_min"] = round(teachers_meta.get("seconds", 0) / 60, 1) or None
    return out


def load_scene(scene_dir):
    from .annotations import _read_ply_xyz
    tf = json.loads((Path(scene_dir) / "transforms.json").read_text())
    c2w = np.array([f["transform_matrix"] for f in sorted(tf["frames"], key=lambda f: f.get("file_path", ""))], float)
    ply = Path(scene_dir) / "sparse_pc.ply"
    return Scene(cam_c2w=c2w, sparse_xyz=_read_ply_xyz(ply) if ply.exists() else None)


def evaluate(table, scene, queries, encoder, settings=None, log=print, verifier=None, scene_dir=None):
    """Run every query; return the records (one per query). With verifier (a verify.QueryVerifier) and scene_dir, the
    OWLv2 goal check re-ranks the candidates and accepts or rejects the goal, as the default query does."""
    s = settings or Settings()
    recs = []
    for q in queries:
        t0 = time.time()
        res = run_query(table, scene, q["text"], encoder, s)
        if verifier is not None:
            res = verifier.apply(res, scene_dir, q["text"], s)
        ms = int((time.time() - t0) * 1000)
        top = res["candidates"][0] if res["candidates"] else None
        v = res.get("verify") or {}
        rec = {"text": q["text"], "negative": bool(q.get("negative")), "n_candidates": len(res["candidates"]),
               "peak": res["peak"], "tau": res["tau"], "ambiguous": bool(res["ambiguous"]), "margin": res["margin"],
               "top": top and {k: top[k] for k in ("centroid", "box", "approach", "gap", "gap_ok", "n", "score")},
               "gap_ok": top and top["gap_ok"], "ms": ms,
               "verified": bool(v.get("available")), "accepted": bool(res.get("accepted", top is not None)),
               "accept_score": v.get("accept_score"), "owl_score": v.get("owl_score", v.get("accept_score")),
               "judge": v.get("judge"), "relevancy_rank": v.get("chosen_relevancy_rank")}
        if top is not None and "owl" in top:
            rec["top"].update(owl=top["owl"], contrast=top.get("contrast"))
        rec.update({k: q[k] for k in ("split", "kind", "group") if k in q})         # enlarged pool (pool_freeze.py)
        if not rec["negative"]:
            from .annotations import instance_boxes, instances
            rec.update(score_instances(res, instances(q), instance_boxes(q)))
            rec["failure"] = failure_kind(rec)
        recs.append(rec)
        tag = ("NEG " + ("fp" if rec["n_candidates"] else "ok")) if rec["negative"] else \
              ("HIT " if rec["hit"] else "MISS") + (f" {rec['error']:.2f} m" if rec.get("error") is not None else "")
        ver = ""
        if rec["verified"]:
            ver = f"  goal {'accepted' if rec['accepted'] else 'rejected'} {rec['accept_score']}"
            if rec["relevancy_rank"] and rec["relevancy_rank"] > 1:
                ver += f" (relevancy #{rec['relevancy_rank']})"
        log(f"    {q['text']:<28} {tag:<14} peak {res['peak']:.3f}  {ms} ms{ver}")
    return recs


def run_variants(project_root, scene, variants, set_name=DEFAULT_SET, log=print, split=None, verify=True, verifier=None,
                 out=None, judge=True):
    from .annotations import load, path_for
    from .paths import find_scene_run
    from .query import TextEncoder
    from .store import read_table
    run = find_scene_run(project_root, scene)
    data = load(path_for(run))
    queries = select_queries(data["queries"], set_name, split)
    if not queries:
        raise SystemExit(f"no annotated '{set_name}' queries in {path_for(run)}")
    sc = load_scene(run.scene_dir)
    enc = TextEncoder()
    sub = set_name if not split else f"{set_name}_{split}"
    outdir = eval_dir(run, sub) if out is None else Path(out) / scene / sub
    outdir.mkdir(parents=True, exist_ok=True)
    tmeta = None
    tdirs = sorted((run.semantics_dir / "teachers").glob("*/meta.json"), key=lambda p: p.stat().st_mtime)
    if tdirs:
        tmeta = json.loads(tdirs[-1].read_text())
    if verify and verifier is None:
        from .verify import QueryVerifier
        verifier = QueryVerifier()
    if verify and verifier.verifier(run.scene_dir) is None:
        log(f"  no OWLv2 frame features in {run.semantics_dir / 'owlv2'}: scored UNVERIFIED (every candidate accepted); "
            f"build them with semantic_pipeline.py --scene {scene} --only owl")
    summary = {}
    for v in variants:
        backend, over, suffix = parse_variant(v)
        bdir = run.backend_dir(backend, suffix)
        if not (bdir / "index.json").exists():
            log(f"  {v}: no {backend} table at {bdir} — skipped")
            continue
        table = read_table(bdir)
        if table.index.get("key") != run.key:
            log(f"  {v}: the {backend} table is for another checkpoint — skipped (rebuild it)")
            continue
        s = replace(Settings(), verify=bool(verify), judge=bool(judge), **over)
        log(f"  {v} ({backend}{', DINO at query time' if over else ''}{', OWLv2 goal check' if verify else ''}{' + VLM judge' if verify and judge else ''}): "
            f"{len(queries)} queries")
        c = table.index.get("clip") or {}
        key = (c.get("model"), c.get("pretrained"))
        if key != getattr(enc, "_key", (None, None)) and key != (None, None):
            enc = TextEncoder.for_table(table)                      # e.g. a ViT-L/14 teacher variant
            enc._key = key
        recs = evaluate(table, sc, queries, enc, s, log, verifier=verifier if verify else None, scene_dir=run.scene_dir)
        m = aggregate(recs)
        m.update(build_cost(table, tmeta))
        doc = {"scene": scene, "run": run.run, "key": run.key, "variant": v, "backend": backend, "set": set_name,
               "settings": asdict(s), "metrics": m, "records": recs,
               "evaluated": datetime.now().isoformat(timespec="seconds")}
        (outdir / f"{v}.json").write_text(json.dumps(doc, indent=2) + "\n")
        summary[v] = m
        log(f"  {v}: hits {m['hits']}/{m['n_pos']}, median error {m['error_median_m']} m, "
            f"negatives fp {m['neg_fp_rate']}, AUROC {m['neg_auroc']} → {outdir / (v + '.json')}")
        vm = m["verified"]
        if vm:
            log(f"  {v} with the goal check (box rule): {vm['right_goals']}/{vm['n_pos']} right goals, "
                f"{vm['accepted_right']} accepted, {vm['accepted_wrong']} wrong accepted, "
                f"{vm['absent_accepted']}/{vm['n_neg']} absents accepted")
    return summary


SWEEPS = {"threshold": [0.50, 0.525, 0.55, 0.575, 0.60],
          "rel_alpha": [0.0, 0.25, 0.5, 0.75],
          "voxel": [0.05, 0.1, 0.2, 0.3]}


def sweep(project_root, scene, variant="L-C", set_name=DEFAULT_SET, sweeps=None, log=print):
    """Sensitivity of one variant to the query settings, one parameter at a time around the defaults.
    Reported as sensitivity only: the defaults were fixed on the development set and stay fixed. Relevancy only
    (no OWLv2 goal check)."""
    from .annotations import load, path_for
    from .paths import find_scene_run
    from .query import TextEncoder
    from .store import read_table
    run = find_scene_run(project_root, scene)
    queries = select_queries(load(path_for(run))["queries"], set_name)
    backend, over, suffix = parse_variant(variant)
    table = read_table(run.backend_dir(backend, suffix))
    sc, enc = load_scene(run.scene_dir), TextEncoder.for_table(table)
    base = replace(Settings(), **over)
    rows = []
    for param, values in (sweeps or SWEEPS).items():
        for val in values:
            m = aggregate(evaluate(table, sc, queries, enc, replace(base, **{param: val}), log=lambda _: None))
            rows.append({"scene": scene, "variant": variant, "param": param, "value": val,
                         "default": getattr(base, param) == val, **{k: m[k] for k in (
                             "hit_rate", "hits", "n_pos", "error_median_m", "ambiguous_rate", "neg_fp_rate")}})
            log(f"  {variant} {param}={val}{' (default)' if rows[-1]['default'] else ''}: hits {m['hits']}/{m['n_pos']}, "
                f"median {m['error_median_m']} m, neg FP {m['neg_fp_rate']}, ambiguous {m['ambiguous_rate']}")
    out = eval_dir(run, set_name) / f"sweep_{variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    return rows


COLUMNS = [("scene", "Scene"), ("variant", "Variant"), ("hit_rate", "Top-1 hit"), ("error_median_m", "Err. med. (m)"),
           ("error_p90_m", "Err. p90 (m)"), ("ambiguous_rate", "Ambig."), ("feasible_rate", "Feasible"),
           ("neg_fp_rate", "Neg. FP"), ("neg_auroc", "Neg. AUROC"), ("build_min", "Build (min)"),
           ("peak_vram_gb", "VRAM (GB)"), ("table_mb", "Table (MB)"), ("query_ms_median", "Query (ms)")]


def report_rows(project_root, scenes, variants=tuple(VARIANTS), set_name=DEFAULT_SET):
    from .paths import find_scene_run
    rows = []
    for scene in scenes:
        run = find_scene_run(project_root, scene)
        for v in variants:
            p = eval_dir(run, set_name) / f"{v}.json"
            if p.exists():
                m = json.loads(p.read_text())["metrics"]
                rows.append({"scene": scene, "variant": v, **m})
    return rows


def write_csv(rows, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([k for k, _ in COLUMNS] + ["n_pos", "n_neg", "failures"])
        for r in rows:
            w.writerow([r.get(k) for k, _ in COLUMNS] + [r.get("n_pos"), r.get("n_neg"), json.dumps(r.get("failures", {}))])


def _tex(v):
    if v is None:
        return "--"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v).replace("_", r"\_")


def write_latex(rows, path, caption="Goal localisation by variant (frozen query sets).", label="tab:sem-variants"):
    cols = COLUMNS
    lines = [r"\begin{table}[ht]", r"\centering\small", r"\begin{tabular}{@{}ll" + "r" * (len(cols) - 2) + "@{}}",
             r"\toprule", " & ".join(h for _, h in cols) + r" \\", r"\midrule"]
    last = None
    for r in rows:
        if last is not None and r["scene"] != last:
            lines.append(r"\midrule")
        last = r["scene"]
        lines.append(" & ".join(_tex(r.get(k)) for k, _ in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    Path(path).write_text("\n".join(lines) + "\n")


def main(argv=None):
    from .paths import resolve_project_root
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root")
    ap.add_argument("--scene", help="evaluate this scene's variants")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), help="L-C L-CD F-C F-CD, optionally @<width> (e.g. L-C@480)")
    ap.add_argument("--split", choices=["dev", "test"],
                    help="enlarged pool only: evaluate just this split (writes eval/<set>_<split>/); report test once, at the end")
    ap.add_argument("--set", default=DEFAULT_SET,
                    help="query set in queries.json (default phase5; other sets write and read eval/<set>/; "
                         "'folded' = phase5 + the pool, the folded dev set)")
    ap.add_argument("--no-verify", action="store_true",
                    help="score relevancy alone, without the OWLv2 goal check (re-rank + acceptance)")
    ap.add_argument("--no-judge", action="store_true",
                    help="goal check without the VLM judge (the 7–24 Dec default, threshold 0.072); with the judge a query takes "
                         "up to ~15 s on the CPU, RADIANCE_JUDGE_DEVICE=cuda ~0.4 s and 4 GB of GPU memory")
    ap.add_argument("--out", metavar="DIR", help="write DIR/<scene>/<set>/<variant>.json instead of the run's eval folder "
                                                 "(an experiment then leaves the default's records alone)")
    ap.add_argument("--report", metavar="DIR", help="write variants.csv and variants.tex from the eval files")
    ap.add_argument("--sweep", metavar="VARIANT", choices=list(VARIANTS),
                    help="sensitivity of VARIANT to threshold / rel_alpha / voxel (with --scene)")
    ap.add_argument("--scenes", nargs="+", help="scenes for --report")
    a = ap.parse_args(argv)
    root = resolve_project_root(a.project_root)
    if a.scene and a.sweep:
        sweep(root, a.scene, a.sweep, a.set)
    elif a.scene:
        run_variants(root, a.scene, a.variants, a.set, split=a.split, verify=not a.no_verify, out=a.out, judge=not a.no_judge)
    if a.report:
        rows = report_rows(root, a.scenes or ([a.scene] if a.scene else []), a.variants, a.set)
        out = Path(a.report)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(rows, out / "variants.csv")
        write_latex(rows, out / "variants.tex")
        print(f"  {len(rows)} rows → {out / 'variants.csv'}, {out / 'variants.tex'}")
    if a.report and a.sweep:
        import csv
        rows = []
        for sc_ in a.scenes or [a.scene]:
            from .paths import find_scene_run
            r = find_scene_run(root, sc_)
            p = eval_dir(r, a.set) / f"sweep_{a.sweep}.json"
            rows += json.loads(p.read_text()) if p.exists() else []
        with open(Path(a.report) / f"sweep_{a.sweep}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["scene"])
            w.writeheader(); w.writerows(rows)
        print(f"  {len(rows)} sweep rows → {Path(a.report) / f'sweep_{a.sweep}.csv'}")
    if not (a.scene or a.report):
        ap.error("give --scene and/or --report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
