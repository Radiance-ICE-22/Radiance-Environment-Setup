"""Build the held-out test set "pool4" (24 Dec 2026), frozen before any method was run on it. Its job: decide between the
default goal check (accept score >= 0.072) and the default x VLM judge (accept score x P(yes) >= 0.03725, SEMANTIC_EXPERIMENTS.md §4y).

Tiers, all test, reported apart:
  new_object    src_open_fixed (14 objects) and the floor marker in backroom. src_open_fixed is src_open with its camera poses
                repaired (the shipped poses put 60 % of the photos one bay, 6.7 m, along the corridor) and a splat trained on them;
                no query had been run on either. Left out: folding chairs (more instances than placed), a boulder (box missed it)
  new_phrasing  one new wording per annotated object of backroom, flightroom and mid_gate (annotation copied; the object is seen)
  absent        a fixed random sample (seed 20261224) of 140 ImageNet-1k artifact/food names, not COCO-80, not queries of any
                scene, not left out in pool3; then names left out by rule (EXCLUDED). The same names in all four scenes

Decision rule, fixed here before scoring. Each query scores +1 (right goal accepted), 0 (nothing accepted) or -1 (wrong goal or an
absent accepted), under both checks, thresholds as above, no re-fit. Over all tiers:
  confirmed      the judge accepts at least as many right goals and no more false goals (wrong + absent), and it is better on
                 significantly more queries than it is worse on (one-sided sign test, p <= 0.05)
  not confirmed  the same two counts hold but p > 0.05: the default stays, the gain is unproven
  refuted        it accepts fewer right goals or more false goals
Reported beside it: every tier and scene, AUROC. Read once.

  python docs/phase5_queries/build_pool4.py     # kitchen env; reads pool4_picks/{src_open_fixed,backroom}_boxes.json
  python semantics/scripts/pool_freeze.py install --set pool4 --scenes backroom flightroom mid_gate src_open_fixed
"""
import json
import random
from pathlib import Path

import build_pool3 as p3

HERE, WS = p3.HERE, p3.WS
SCENES = ("backroom", "flightroom", "mid_gate", "src_open_fixed")
SEED, NOW = 20261224, "2026-12-24T17:10:00"
PLACE, VEHICLE, NONOBJ, WORN, BENCH = p3.PLACE, p3.VEHICLE, p3.NONOBJ, p3.WORN, p3.BENCH
KITCHEN = "a kitchen is visible at the end of src_open, unverified"


def group(why, names):
    return {n: why for n in names}


EXCLUDED = {
    **group(PLACE, ["stage", "dock", "split-rail fence", "tobacco shop", "picket fence", "barbershop", "church", "grocery store",
                    "tile roof", "castle", "bell tower", "through arch bridge", "baluster / handrail", "home theater", "carousel"]),
    **group(VEHICLE, ["taxicab", "recreational vehicle", "sailboat", "motorboat", "semi-trailer truck", "ocean liner", "tram", "lifeboat",
                      "amphibious vehicle", "airliner", "vespa", "ford model t", "pickup truck"]),
    **group(NONOBJ, ["paddle wheel", "radiator grille", "disc brake"]),
    **group(WORN, ["kimono", "cloak", "abaya", "poke bonnet", "cardigan", "scarf", "fur coat", "cowboy boot", "swim trunks / shorts",
                   "bolo tie", "crash helmet", "overskirt", "military hat (bearskin or shako)", "sweatshirt", "balaclava ski mask", "tights",
                   "shower cap", "digital watch", "baby bib", "cuirass"]),
    **group(BENCH, ["hand-held computer", "power drill", "whistle", "spindle", "screw", "sunscreen", "safety pin", "cassette", "ring binder",
                    "Band-Aid", "microphone", "block plane", "loupe magnifying glass", "tape player", "hair spray", "wallet", "slide rule",
                    "pill bottle", "plastic bag", "padlock", "golf ball", "baby pacifier", "clothes iron"]),
    **group(KITCHEN, ["ladle", "spatula", "wooden spoon", "weighing scale", "plate rack", "vending machine"]),
    "tripod": "present", "folding chair": "present (src_open)", "cardboard box / carton": "present", "monitor": "present",
    "typewriter keyboard": "keyboards present", "filing cabinet": "cabinets present", "medicine cabinet": "cabinets present",
    "window shade": "windows present, shades unverified", "table lamp": "lamps present", "lampshade": "lamps present",
    "CRT monitor": "monitors present", "traffic or street sign": "signs present", "reflex camera": "cameras present",
    "mosquito net": "netting present", "goblet": "cups present", "whiskey jug": "water jugs present",
    "safe": "a black cabinet behind the glass in src_open, unverified", "quilt": "a blue cloth cover present (src_open)",
    "gymnastic horizontal bar": "pipe gates and metal frames present",
}

NEW = {  # scene: [(texts, [instance names in pool4_picks/<scene>_boxes.json], note)]
    "src_open_fixed": [
        (["fiducial marker", "black and white marker on the floor"], ["marker"], "printed ArUco marker on the floor"),
        (["blue sofa", "blue couch"], ["blue sofa", "blue chair"],
         "two-seat blue sofa behind the tables; the matching single seat by the glass doors counts too"),
        (["orange robot", "orange machine on wheels"], ["orange robot"], "orange wheeled machine by the cardboard boxes"),
        (["television", "flat screen TV", "TV on the wall"],
         ["tv round table", "tv blue cover", "tv blue chair", "tv far wall", "tv glass room 1", "tv glass room 2"],
         "every large TV; computer monitors on desks are not instances"),
        (["white standing desk", "tall white table"], ["white standing desk"], "white pedestal table on casters"),
        (["blue cloth", "blue fabric cover"], ["blue cloth"], "blue cloth draped over equipment on a desk"),
        (["recycling bin", "blue recycle bin"], ["recycling bins"], "two blue recycling bins side by side behind the glass wall"),
        (["lockers", "grey metal lockers"], ["lockers"], "bank of grey lockers in the side corridor"),
        (["whiteboard", "large dry erase board"], ["whiteboard"], "whiteboard on the wall behind the orange machine"),
        (["skylight", "ceiling window with blue sky"], ["skylight 0", "skylight 1", "skylight 2", "skylight 3"], "lit sky panels in the ceiling"),
        (["desktop computer tower", "black PC case"], ["pc tower"], "black computer tower(s) on the floor under the desk"),
        (["black partition wall", "black backdrop"], ["black partition"], "black partition across the end of the space"),
        (["backpack", "rucksack"], ["backpack"], "dark backpack under the small round table"),
        (["paper notice on the door", "sign taped to a glass door"], ["notice 1", "notice 2"], "notices taped to two glass doors"),
    ],
    "backroom": [(["fiducial marker", "black and white marker on the floor"], ["marker"], "printed ArUco marker on the floor")],
}

PHRASE = {
    "backroom": [
        ("red tool cabinet on wheels", "red tool chest"), ("workshop vacuum cleaner", "shop vacuum"), ("green foam tiles", "green foam mats"),
        ("pull-along garden wagon", "garden cart"), ("white marker board", "whiteboard"), ("blue bin for recycling", "recycling bin"),
        ("rolling desk chair", "office chair"), ("tall wooden pendulum clock", "grandfather clock"),
        ("kids' carpet with roads", "children's road play mat"), ("photo tripod", "camera tripod"), ("purple puzzle mat", "purple foam mat"),
        ("white plastic bucket", "white bucket"), ("display cabinet with glass doors", "glass door cabinet"),
        ("coiled hose on a reel", "hose reel"), ("RC airplane", "model airplane"), ("blow-up beach ball", "beach ball"),
        ("white paper sacks", "white sacks"), ("yellow product box", "yellow box"), ("remote control helicopter", "toy helicopter"),
    ],
    "flightroom": [
        ("padded armchair", "armchair"), ("big whiteboard", "whiteboard"), ("desktop monitor", "computer monitor"),
        ("computer typing keyboard", "keyboard"), ("tall floor lamp", "floor lamp"), ("red solo cup", "red cup"),
        ("bottled water", "water bottle"), ("five gallon water jug", "water jug"), ("table with a round top", "round table"),
        ("drone racing gate", "drone gate"), ("scientific poster", "poster"), ("black garden wagon", "garden cart"),
        ("tall brown box", "cardboard box"), ("small microwave oven", "microwave"), ("paper dinner plate", "paper plate"),
        ("small drone with propellers", "drone"), ("soft black bag", "black bag"), ("cut tree log", "log stump"),
        ("open laptop computer", "laptop"),
    ],
    "mid_gate": [
        ("colorful inflatable ball", "beach ball"), ("Cheerios cereal package", "cereal box"), ("small microwave oven", "microwave"),
        ("table covered with a white cloth", "table with a white tablecloth"), ("penguin toy", "toy penguin"),
        ("five gallon water jug", "water jug"), ("cut tree log", "log stump"), ("black garden wagon", "garden cart"),
        ("orange foam panel", "orange board"), ("black plastic storage box", "black storage bin"), ("photo studio light", "softbox light"),
        ("photo tripod", "camera tripod"), ("table with a round top", "round table"), ("red solo cup", "red cup"),
        ("bottled water", "water bottle"), ("paper dinner plate", "paper plate"), ("computer typing keyboard", "keyboard"),
        ("tall floor lamp", "floor lamp"), ("padded armchair", "armchair"), ("stuffed toy bear", "stuffed animal"),
        ("rolling desk chair", "office chair"), ("big whiteboard", "whiteboard"), ("desktop monitor", "computer monitor"),
    ],
}


def absent_names(used):
    from open_clip import zero_shot_metadata as z            # kitchen env
    coco = set((HERE.parents[1] / "semantics/baselines/vocab_coco80.txt").read_text().split("\n"))
    pool = [n for n in dict.fromkeys(z.IMAGENET_CLASSNAMES[398:970])
            if n.lower() not in coco and n.lower() not in used and n not in p3.EXCLUDED]
    sample = random.Random(SEED).sample(pool, 140)
    assert set(EXCLUDED) <= set(sample), sorted(set(EXCLUDED) - set(sample))
    return [n for n in sample if n not in EXCLUDED]


def main():
    qj = {s: [q for q in json.loads((WS / s / "semantics/queries.json").read_text())["queries"] if q.get("set") != "pool4"]
          for s in SCENES[:3]}
    used = {q["text"].lower() for qs in qj.values() for q in qs}
    names = absent_names(used)
    for scene in SCENES:
        qs = []
        if scene in NEW:
            box = json.loads((HERE / f"pool4_picks/{scene}_boxes.json").read_text())
            for texts, inst, note in NEW[scene]:
                keep = [i for i in inst if i in box]
                missing = [i for i in inst if i not in box]
                assert keep, (scene, texts)
                for k, t in enumerate(texts):
                    qs.append({"text": t, "set": "pool4", "group": texts[0], "kind": "object" if k == 0 else "synonym", "tier": "new_object",
                               "position": box[keep[0]]["center"], "instances": [box[i]["center"] for i in keep],
                               "boxes": [{"lo": box[i]["lo"], "hi": box[i]["hi"]} for i in keep],
                               "note": note + (f"; not placed: {', '.join(missing)}" if missing else ""), "updated": NOW,
                               "author": "claude (photo picks, splat depth, annot_tools box + check)", "split": "test"})
        dev = {q["text"]: q for q in qj.get(scene, []) if not q.get("negative")}
        for text, src in PHRASE.get(scene, []):
            q0 = dev[src]
            assert text.lower() not in {q["text"].lower() for q in qj[scene]}, (scene, text)
            q = {"text": text, "set": "pool4", "group": q0.get("group") or src, "kind": "phrasing", "tier": "new_phrasing",
                 "phrasing_of": src, "position": q0["position"]}
            q.update({k: q0[k] for k in ("instances", "boxes") if q0.get(k)})
            q.update(note=f"new wording for '{src}' ({q0.get('set')}); annotation copied 24 Dec 2026", updated=NOW,
                     author="claude (wording; annotation copied)", split="test")
            qs.append(q)
        for n in names:
            qs.append({"text": n, "set": "pool4", "group": n, "kind": "absent", "tier": "absent", "negative": True, "position": None,
                       "note": "absent: ImageNet-1k name (fixed random sample), not seen on contact sheets (24 Dec 2026)", "updated": NOW,
                       "author": "claude", "split": "test"})
        texts = [q["text"] for q in qs]
        assert len(texts) == len(set(texts)), scene
        doc = {"version": 1, "frame": "course (x, -y, -z), z down", "queries": qs,
               "pool4": {"status": "frozen 2026-12-24, before any method was run on it", "role": __doc__.split("Decision rule")[0].strip(),
                         "decision_rule": "Decision rule" + __doc__.split("Decision rule")[1].split("  python docs")[0].rstrip()}}
        (HERE / f"{scene}_pool4.json").write_text(json.dumps(doc, indent=2) + "\n")
        print(scene, {t: sum(q["tier"] == t for q in qs) for t in ("new_object", "new_phrasing", "absent")})
    print(len(names), "absents:", ", ".join(names))


if __name__ == "__main__":
    main()
