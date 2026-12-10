"""Drone gate (11 Dec 2026): CLIP relevancy and OWLv2 scores of the real gate (PVC frame) and the drone rack it goes to,
for parts and rewordings of the phrase; then OWLv2 on a candidate spanning the whole annotated gate.   CPU.
  python scripts/drone_gate_words.py"""
import sys, numpy as np
from pathlib import Path
from dataclasses import replace
sys.path.insert(0, str(Path.home()/"Radiance/Radiance-Environment-Setup/semantics"))
from radiance_semantics.annotations import instance_boxes, instances, load, path_for
from radiance_semantics.evaluate import load_scene, parse_variant, score_instances
from radiance_semantics.paths import find_scene_run
from radiance_semantics.query import Settings, TextEncoder, run_query
from radiance_semantics.store import read_table
from radiance_semantics.verify import QueryVerifier
run = find_scene_run(Path.home()/"Radiance/figs", "flightroom")
b, over, suf = parse_variant("L-C"); t = read_table(run.backend_dir(b, suf)); sc = load_scene(run.scene_dir); enc = TextEncoder()
qv = QueryVerifier(); ver = qv.verifier(run.scene_dir)
q = next(q for q in load(path_for(run))["queries"] if q["text"] == "drone gate")
s = replace(Settings(), verify=False, **over)
g = np.asarray(t.geom, np.float32); P = g[:, :3]*np.array([1,-1,-1])
boxes = {"gate": (np.array(q["boxes"][0]["lo"]), np.array(q["boxes"][0]["hi"])),
         "rack": (np.array([-8.172, 2.926, -2.049]), np.array([-6.861, 4.043, -1.01]))}
inb = {k: np.all((P>=lo)&(P<=hi),1)&(g[:,3]>=0.1) for k,(lo,hi) in boxes.items()}
texts = ["drone gate","gate","drone","racing gate","drone racing gate","PVC gate","PVC pipe frame","hurdle","frame","drone stand","metal rack"]
# OWLv2 on the two reference candidates (from the default query)
res = run_query(t, sc, "drone gate", enc, s)
ref = {}
for c in res["candidates"]:
    one = dict(res, candidates=[dict(c, rank=1)])
    if score_instances(one, instances(q), instance_boxes(q))["hit_box"]: ref.setdefault("gate", c)
    elif c["rank"] == 1: ref["rack"] = c
print("text                 | CLIP in-box max  gate / rack | rank of gate cand | OWLv2 gate / rack")
for x in texts:
    out, rel = run_query(t, sc, x, enc, s, return_relevancy=True)
    rk = None
    for c in out["candidates"]:
        one = dict(out, candidates=[dict(c, rank=1)])
        if score_instances(one, instances(q), instance_boxes(q))["hit_box"]: rk = c["rank"]; break
    e = qv.text.encode([x])[0]
    print(f"{x:20s} | peak {out['peak']:.3f}  {rel[inb['gate']].max():.3f} / {rel[inb['rack']].max():.3f} | {rk} of {len(out['candidates'])} | "
          f"{ver.score(ref['gate'], e)['score']:.3f} / {ver.score(ref['rack'], e)['score']:.3f}")

print("\nwhole-gate candidate from the annotated box:")
lo, hi = boxes["gate"]
whole = dict(ref["gate"]); whole["centroid"] = list(((lo+hi)/2).round(3)); whole["box"] = {"lo": list(lo), "hi": list(hi)}
whole["centroid_splat"] = list(((lo+hi)/2*np.array([1,-1,-1])).round(4))
for x in texts:
    e = qv.text.encode([x])[0]; v = ver.score(whole, e); r = ver.score(ref["rack"], e)
    print(f"  {x:20s} OWLv2 whole gate {v['score']:.3f} (contrast {v.get('contrast') or 0:+.2f})  rack {r['score']:.3f} (contrast {r.get('contrast') or 0:+.2f})")
