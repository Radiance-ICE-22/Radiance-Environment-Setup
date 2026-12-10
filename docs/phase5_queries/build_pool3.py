"""Build the held-out test set "pool3" (11 Dec 2026), frozen before any method was run on it. Its job: confirm the
"enclosing boxes" goal check (SEMANTICS.md §30), whose threshold (0.0815) was fitted on dev, against the default.

Two tiers, all test:
  absent        names drawn mechanically: a fixed random sample (seed 20261211) of 130 ImageNet-1k class names from
                the artifact and food range (classes 398-969) that are not COCO-80 names and not already queries in any
                scene; then names left out by rule, each with its reason (EXCLUDED). The same names in every scene.
  new_phrasing  one new wording per annotated dev object (folded set), never used as a query; annotation copied from the
                dev query. The object is in-sample, only the wording is new. For the floor lamp and the drone gate the
                wordings tried in the 11 Dec diagnostics are avoided.
No new objects: the scenes are nearly exhausted (SEMANTICS.md §21).

  python docs/phase5_queries/build_pool3.py && python semantics/scripts/pool_freeze.py install --set pool3 --scenes backroom flightroom mid_gate
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"
SCENES = ("backroom", "flightroom", "mid_gate")
SEED = 20261211
NOW = "2026-12-11T12:00:00"

# reason for leaving each sampled name out (rules fixed before checking the scenes; presence checked on contact sheets of
# every 9th training photo of each scene, 11 Dec 2026)
PLACE = "a place or structure, not an object in a room"
VEHICLE = "full-size vehicle (backroom has a toy-car rug; car/bus/truck were left out of absent2 for it)"
NONOBJ = "not an object, or a compound label"
WORN = "clothing or footwear: people are seen in the photos and through the windows"
BENCH = "small item that could be on the cluttered backroom benches, unverified"
EXCLUDED = {
    "container ship": PLACE, "radio telescope": PLACE, "dam": PLACE, "stupa": PLACE, "boathouse": PLACE, "yurt": PLACE,
    "movie theater": PLACE, "palace": PLACE, "shipwreck": PLACE, "fountain": PLACE, "stone wall": PLACE,
    "megalith": PLACE, "construction crane": PLACE, "flagpole": PLACE,
    "fire truck": VEHICLE, "railroad car": VEHICLE, "pirate ship": VEHICLE, "catamaran": VEHICLE, "minivan": VEHICLE,
    "convertible": VEHICLE, "rickshaw": VEHICLE, "golf cart": VEHICLE, "gondola": VEHICLE, "half-track": VEHICLE,
    "schooner": VEHICLE, "tow truck": VEHICLE, "race car": VEHICLE, "sports car": VEHICLE, "jeep": VEHICLE,
    "bobsleigh": VEHICLE,
    "website": NONOBJ, "knot": NONOBJ, "velvet fabric": NONOBJ, "product packet / packaging": NONOBJ,
    "keyboard space bar": NONOBJ + " (keyboards present)",
    "suit": WORN, "sarong": WORN, "hoop skirt": WORN, "military uniform": WORN, "gown": WORN, "jeans": WORN,
    "sneaker": WORN, "sock": WORN, "sandal": WORN, "clogs": WORN, "cowboy hat": WORN, "academic gown": WORN,
    "lab coat": WORN + "; a lab",
    "lighter": BENCH, "metal nail": BENCH, "letter opener": BENCH, "combination lock": BENCH, "envelope": BENCH,
    "matchstick": BENCH,
    "desk": "present (tables used as desks)", "computer mouse": "computers present",
    "spotlight": "lights present (softbox, lamps)", "crate": "present (cardboard crates, bins)",
    "tea cup": "cups present", "beer glass": "cups present", "soda bottle": "bottles present",
    "drink pitcher": "water jugs present", "shovel": "long-handled item in the flightroom cart, unverified",
    "space heater": "small black appliances on the flightroom tables, unverified",
    "pedestal": "stands and stools present (the log stump on a stand)", "entertainment center": "cabinets present",
    "Polaroid camera": "cameras present (mocap and tripod cameras)", "rotary dial telephone": "telephones unverified",
    "park bench": "workbenches (bench was left out of absent2)", "comic book": "books unverified (book left out of absent2)",
    "dishwasher": "lab casework, unverified", "car wheel": "cart and shop-vac wheels present",
    "prayer rug": "rugs and floor mats present", "airplane wing": "present (backroom model airplane)",
}

# one new wording per dev object: (new text, dev query it rewords)
PHRASE = {
    "backroom": [
        ("blue recycling container", "recycling bin"), ("computer chair", "office chair"),
        ("longcase clock", "grandfather clock"), ("play mat with roads", "children's road play mat"),
        ("three-legged camera stand", "camera tripod"), ("purple foam tile", "purple foam mat"),
        ("white pail", "white bucket"), ("lab cabinet with glass doors", "glass door cabinet"),
        ("retractable hose reel", "hose reel"), ("printed moving carton", "moving box"),
        ("foam model aircraft", "model airplane"), ("inflatable toy ball", "beach ball"),
    ],
    "flightroom": [
        ("grey armchair", "armchair"), ("white marker board", "whiteboard"), ("flat screen monitor", "computer monitor"),
        ("PC keyboard", "keyboard"), ("floor light", "floor lamp"), ("red party cup", "red cup"),
        ("plastic water bottle", "water bottle"), ("large water jug", "water jug"), ("circular table", "round table"),
        ("white pipe gate", "drone gate"), ("poster on a stand", "poster"), ("utility cart", "garden cart"),
        ("tall cardboard box", "cardboard box"), ("countertop microwave", "microwave"),
        ("disposable plate", "paper plate"), ("quadrotor", "drone"), ("black tool bag", "black bag"),
        ("tree stump", "log stump"),
    ],
    "mid_gate": [
        ("striped beach ball", "beach ball"), ("Cheerios box", "cereal box"), ("countertop microwave", "microwave"),
        ("covered table", "table with a white tablecloth"), ("stuffed penguin", "toy penguin"),
        ("large water jug", "water jug"), ("tree stump", "log stump"), ("utility cart", "garden cart"),
        ("orange foam board", "orange board"), ("black storage tote", "black storage bin"),
        ("studio softbox", "softbox light"), ("three-legged camera stand", "camera tripod"),
        ("circular table", "round table"), ("red party cup", "red cup"), ("plastic water bottle", "water bottle"),
        ("disposable plate", "paper plate"), ("PC keyboard", "keyboard"), ("floor light", "floor lamp"),
        ("grey armchair", "armchair"), ("plush bear", "stuffed animal"), ("computer chair", "office chair"),
        ("white marker board", "whiteboard"),
    ],
}

STATUS = {
    "status": "frozen 2026-12-11, before any method was run on it",
    "role": "TEST: confirm the enclosing-boxes goal check (threshold fitted on dev) against the default; report the "
            "absent and new_phrasing tiers apart",
    "method": "absents: fixed random sample of ImageNet-1k artifact/food names minus EXCLUDED (build_pool3.py); "
              "phrasings: one new wording per dev object, annotation copied",
    "config": "radiance_semantics.evaluate --set pool3 --variants L-C",
}


def all_query_texts():
    out = set()
    for s in SCENES:
        for q in json.loads((WS / s / "semantics/queries.json").read_text())["queries"]:
            out.add(q["text"].lower())
    return out


def absent_names():
    from open_clip import zero_shot_metadata as z            # kitchen env
    coco = set((HERE.parents[1] / "semantics/baselines/vocab_coco80.txt").read_text().split("\n"))
    used = all_query_texts()
    pool = list(dict.fromkeys(n for n in z.IMAGENET_CLASSNAMES[398:970] if n.lower() not in coco and n.lower() not in used))
    sample = random.Random(SEED).sample(pool, 130)
    assert set(EXCLUDED) <= set(sample), sorted(set(EXCLUDED) - set(sample))
    return [n for n in sample if n not in EXCLUDED]


def main():
    names = absent_names()
    used = all_query_texts()
    for scene in SCENES:
        dev = {q["text"]: q for q in json.loads((WS / scene / "semantics/queries.json").read_text())["queries"]
               if q.get("set") in ("phase5", "pool")}
        qs = []
        for text, src in PHRASE[scene]:
            q0 = dev[src]
            assert q0.get("position") is not None and not q0.get("negative"), (scene, src)
            assert text.lower() not in used, (scene, text)
            q = {"text": text, "set": "pool3", "group": q0.get("group") or src, "kind": "phrasing",
                 "tier": "new_phrasing", "phrasing_of": src, "position": q0["position"]}
            for k in ("instances", "boxes"):
                if q0.get(k):
                    q[k] = q0[k]
            q.update(note=f"new wording for the dev object '{src}' ({q0.get('set')}); annotation copied from it on 11 Dec "
                          "2026. The object and thresholds are in-sample, only the wording is new",
                     updated=NOW, author="claude (wording; annotation copied)", split="test")
            qs.append(q)
        for n in names:
            qs.append({"text": n, "set": "pool3", "group": n, "kind": "absent", "tier": "absent", "negative": True,
                       "position": None,
                       "note": "absent: ImageNet-1k name (fixed random sample), not in the room nor seen through its doors "
                               "or windows (contact sheets of every 9th training photo, 11 Dec 2026)",
                       "updated": NOW, "author": "claude", "split": "test"})
        texts = [q["text"] for q in qs]
        assert len(texts) == len(set(texts)), scene
        doc = {"version": 1, "frame": "course (x, -y, -z), z down", "queries": qs, "pool3": STATUS}
        (HERE / f"{scene}_pool3.json").write_text(json.dumps(doc, indent=2) + "\n")
        print(scene, len(PHRASE[scene]), "phrasings,", len(names), "absents")
    print("absents:", names)


if __name__ == "__main__":
    main()
