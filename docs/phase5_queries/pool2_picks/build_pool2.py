"""Build docs/phase5_queries/<scene>_pool2.json (held-out test, 8 Dec 2026) from the placed/boxed new objects,
new phrasings of annotated dev objects (positions and boxes copied from the scene's queries.json) and new absents."""
import json, sys
from pathlib import Path
S = Path(sys.argv[1]); REPO = Path(sys.argv[2]); WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"
NOW = "2026-12-08T03:00:00"
AUTH = "claude (photo picks, splat depth; annot_tools check in 4 unused views; boxes from 2 views via annot_tools box)"

NEW = {   # scene: {group: [(text, kind), ...], note}
 "backroom": {
  "white sacks": ([("white sacks", "object"), ("white bags", "synonym")],
                  "two white paper sacks with red print on the floor beside the lab cabinets, far end"),
  "yellow box": ([("yellow box", "object"), ("yellow cardboard box", "synonym")],
                 "yellow-green Ryobi product box standing under the bench by the white moving box (phase5 'moving box' is next to it)"),
  "rc helicopter": ([("toy helicopter", "object"), ("RC helicopter", "synonym")],
                    "orange-white RC helicopter on the back bench, next to the second (dev) model airplane"),
 },
 "flightroom": {
  "laptop": ([("laptop", "object"), ("notebook computer", "synonym")],
             "black laptop open on the floor under the tall round table, in front of the water jug (dev 'water bottle' instance 2 is ~0.5 m away)"),
 },
 "mid_gate": {
  "computer monitor": ([("computer monitor", "object"), ("computer screen", "synonym")],
                       "black monitor on the round table by the floor lamp; monitors seen through the glass walls are outside the room and not instances"),
 },
}
PHRASE = {   # scene: [(new text, existing text whose annotation it copies)]
 "backroom": [("rolling tool cabinet", "red tool chest"), ("wet dry vacuum", "shop vacuum"), ("black utility wagon", "garden cart"),
              ("dry erase board", "whiteboard"), ("bin with a recycling symbol", "recycling bin"), ("desk chair", "office chair"),
              ("pendulum clock", "grandfather clock"), ("toy car rug", "children's road play mat"), ("tripod stand", "camera tripod"),
              ("plastic pail", "white bucket"), ("glass-fronted cupboard", "glass door cabinet"), ("toy plane", "model airplane"),
              ("inflatable beach ball", "beach ball")],
 "flightroom": [("lounge chair", "armchair"), ("dry erase board", "whiteboard"), ("computer screen", "computer monitor"),
                ("computer keyboard", "keyboard"), ("standing lamp", "floor lamp"), ("red plastic cup", "red cup"),
                ("bottle of water", "water bottle"), ("water cooler bottle", "water jug"), ("small round table", "round table"),
                ("research poster", "poster"), ("yard wagon", "garden cart"), ("black microwave", "microwave"),
                ("plate", "paper plate"), ("multirotor", "drone"), ("wooden log", "log stump"), ("black tote bag", "black bag")],
 "mid_gate": [("yellow cereal box", "cereal box"), ("white draped table", "table with a white tablecloth"),
              ("penguin figurine", "toy penguin"), ("water cooler bottle", "water jug"), ("yard wagon", "garden cart"),
              ("orange panel", "orange board"), ("black plastic tote", "black storage bin"), ("photography light", "softbox light"),
              ("tripod stand", "camera tripod"), ("lounge chair", "armchair"), ("plush toy", "stuffed animal"),
              ("desk chair", "office chair"), ("dry erase board", "whiteboard"), ("standing lamp", "floor lamp"),
              ("red plastic cup", "red cup"), ("colorful ball", "beach ball")],
}
ABSENT = {
 "backroom": [("piano", ""), ("bathtub", ""), ("fire hydrant", ""), ("teapot", ""), ("toilet", ""),
              ("rocking chair", "hard negative: many swivel and office chairs")],
 "flightroom": [("dog", ""), ("toilet", ""), ("christmas tree", ""), ("motorcycle", ""), ("bathtub", ""), ("piano", ""),
                ("sofa", "hard negative: grey armchair")],
 "mid_gate": [("dog", ""), ("toilet", ""), ("christmas tree", ""), ("motorcycle", ""), ("bathtub", ""), ("fire hydrant", ""),
              ("sofa", "hard negative: grey armchair")],
}
CHECK = {"backroom": "every 12th frame (two offsets, so every 6th) on 8 Dec 2026",
         "flightroom": "every 12th frame (two offsets, so every 6th) on 8 Dec 2026",
         "mid_gate": "every 12th frame (two offsets, so every 6th) on 8 Dec 2026"}

def main():
    for scene in ("backroom", "flightroom", "mid_gate"):
        placed = json.loads((S / "p" / f"{scene}_placed.json").read_text())
        boxed = json.loads((S / "p" / f"{scene}_boxed.json").read_text())
        dev = {q["text"]: q for q in json.loads((WS / scene / "semantics/queries.json").read_text())["queries"]}
        qs = []
        for group, (texts, note) in NEW.get(scene, {}).items():
            pl, bx = placed[group], boxed[group]
            for text, kind in texts:
                qs.append({"text": text, "set": "pool2", "group": group, "kind": kind, "tier": "new_object",
                           "position": pl["course"], "instances": [pl["course"]],
                           "boxes": [{"lo": bx["lo"], "hi": bx["hi"]}],
                           "note": f"{note}; picks " + ", ".join(p["frame"] for p in pl["picks"])
                                   + f" (spread {pl['spread_m']} m); box from {', '.join(bx['views'])}",
                           "updated": NOW, "author": AUTH, "split": "test"})
        for text, src in PHRASE[scene]:
            q0 = dev[src]
            assert q0.get("position") is not None and not q0.get("negative"), (scene, src)
            assert text not in dev, (scene, text)
            q = {"text": text, "set": "pool2", "group": q0.get("group", src), "kind": "phrasing", "tier": "new_phrasing",
                 "phrasing_of": src, "position": q0["position"]}
            for k in ("instances", "boxes"):
                if q0.get(k):
                    q[k] = q0[k]
            q.update(note=f"new wording for the dev object '{src}' ({q0.get('set')}); annotation copied from it on 8 Dec 2026. "
                          "The object and the thresholds are in-sample, only the wording is new: report this tier apart",
                     updated=NOW, author="claude (wording; annotation copied)", split="test")
            qs.append(q)
        for text, why in ABSENT[scene]:
            assert text not in dev or dev[text].get("negative"), (scene, text)
            qs.append({"text": text, "set": "pool2", "group": text, "kind": "absent", "tier": "absent", "negative": True,
                       "position": None,
                       "note": f"absent: not in the room, nor seen through its doors or windows (contact sheets, {CHECK[scene]})"
                               + (f"; {why}" if why else ""),
                       "updated": NOW, "author": "claude", "split": "test"})
        texts = [q["text"] for q in qs]
        assert len(texts) == len(set(texts)), scene
        out = {"version": 1, "frame": "course (x, -y, -z), z down", "queries": qs,
               "pool2": {"status": "frozen 2026-12-08, before any method was run on it",
                         "role": "held-out TEST (all of it); the folded dev set (phase5 + pool) stays the dev set",
                         "method": "new objects: splat-depth picks (scripts/annot_tools.py batch), checked in 4 views they were not "
                                   "picked in (annot_tools check), boxes from 2D boxes in 2 views (annot_tools box); picks and box "
                                   "specs in pool2_picks/",
                         "tiers": {"new_object": "objects never queried before", "new_phrasing": "new wording of a dev object; "
                                   "report apart, the object is in-sample", "absent": "new absent names"},
                         "left_out": "thin or see-through objects with unverified instance counts (stepladders, tripods, PVC gates), "
                                     "stools and foam pillars (many instances), objects without a confident name (round metal tin, "
                                     "ceiling box, grey cabinet behind the netting), ceiling ductwork (extent); objects of one scene "
                                     "that can be seen from another through doors/windows are not used as absents",
                         "config": "score once with the default of 7 Dec (docs/phase5_queries/recalibrated_config_2026-12-05.json): "
                                   "radiance_semantics.evaluate --set pool2"}}
        p = REPO / "docs/phase5_queries" / f"{scene}_pool2.json"
        p.write_text(json.dumps(out, indent=2) + "\n")
        n = {t: sum(q["tier"] == t for q in qs) for t in ("new_object", "new_phrasing", "absent")}
        print(scene, n, p)
main()
