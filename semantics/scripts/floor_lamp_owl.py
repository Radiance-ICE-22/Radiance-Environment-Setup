"""Floor lamp (11 Dec 2026): OWLv2 scores, under several phrases, of the candidates that different phrasings, crop-scale groups
and floors give in flightroom. Shows that OWLv2 finds the lamp when a candidate spans its pole, but the CLIP relevancy of
"floor lamp" only gives 3-13 cm fragments of it.   CPU.  python scripts/floor_lamp_owl.py"""
import sys, numpy as np
from pathlib import Path
from dataclasses import replace
sys.path.insert(0, str(Path.home()/"Radiance/Radiance-Environment-Setup/semantics"))
from radiance_semantics.annotations import instance_boxes, instances, load, path_for
from radiance_semantics.evaluate import load_scene, parse_variant, score_instances, select_queries
from radiance_semantics.paths import find_scene_run
from radiance_semantics.query import Settings, TextEncoder, run_query, relevancy
from radiance_semantics.store import read_table
from radiance_semantics.verify import QueryVerifier
run = find_scene_run(Path.home()/"Radiance/figs", "flightroom")
b, over, suf = parse_variant("L-C"); t = read_table(run.backend_dir(b, suf)); sc = load_scene(run.scene_dir); enc = TextEncoder()
qv = QueryVerifier(); ver = qv.verifier(run.scene_dir)
q = next(q for q in load(path_for(run))["queries"] if q["text"] == "floor lamp")
s = replace(Settings(), verify=False, **over)
texts = ["floor lamp", "standing lamp", "lamp", "torchiere lamp", "light stand", "tripod"]
embs = {x: qv.text.encode([x])[0] for x in texts}
for src, g, f in [("standing lamp", 0, 0.45), ("standing lamp", 2, 0.45), ("floor lamp", 0, 0.45), ("floor lamp", 2, 0.45), ("lamp", 1, 0.5), ("torchiere lamp", 0, 0.5)]:
    E = enc.encode([src] + list(s.negatives))
    rel = relevancy(t.clip_scales[:, g, :], t.weight, E[0], E[1:])
    res = run_query(t, sc, src, enc, replace(s, threshold=f), rel=rel)
    for c in res["candidates"]:
        one = dict(res, candidates=[dict(c, rank=1)])
        h = score_instances(one, instances(q), instance_boxes(q))["hit_box"]
        sz = np.subtract(c["box"]["hi"], c["box"]["lo"]).round(2)
        line = " ".join(f"{x[:10]}={ver.score(c, embs[x])['score']:.3f}" for x in texts)
        print(f"{src:14s} g{g} f{f} n={c['n']:5d} hit={h!s:5s} size={sz} c={c['centroid']}  {line}")
