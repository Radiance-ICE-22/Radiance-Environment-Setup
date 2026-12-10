"""Build the dev absent set "absent2" (10 Dec 2026): the COCO-80 class names minus every name that is already a query in any
scene, or that could be present (or arguably is) in any scene. The same 36 names in all three scenes. Frozen before any
method was run on it.

  python docs/phase5_queries/build_absent2.py && python semantics/scripts/pool_freeze.py install --set absent2 --scenes backroom flightroom mid_gate
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COCO80 = (HERE.parents[1] / "semantics" / "baselines" / "vocab_coco80.txt").read_text().split("\n")

# why each COCO-80 name is left out (checked against contact sheets of every 12th training photo of each scene, 10 Dec)
EXCLUDED = {
    # already queries (present or absent, any set) in some scene
    "bicycle": "query", "motorcycle": "query (pool2 test absent)", "airplane": "present (backroom model airplane)",
    "fire hydrant": "query (pool2)", "dog": "query (pool2)", "couch": "query (sofa, pool2)", "toilet": "query (pool2)",
    "potted plant": "query", "microwave": "present", "refrigerator": "query", "toaster": "query",
    "teddy bear": "present (mid_gate)", "clock": "present (backroom)", "keyboard": "present", "laptop": "present",
    "tv": "present (monitors)", "chair": "present", "cup": "present", "bottle": "present", "sports ball": "present (balls)",
    "dining table": "present (tables)",
    # could be present, or arguably is
    "person": "people seen through the windows (flightroom, mid_gate)", "bench": "workbenches (backroom)",
    "backpack": "bags present", "handbag": "bags present", "suitcase": "bags/boxes, unverified",
    "book": "unverified on the backroom shelves", "cell phone": "unverified", "mouse": "computers present",
    "remote": "RC transmitters (backroom)", "scissors": "tools (backroom)", "knife": "tools (backroom)",
    "bowl": "round tins and plates", "fork": "plates present, unverified", "spoon": "plates present, unverified",
    "car": "toy car rug (backroom)", "bus": "toy car rug", "truck": "toy car rug", "train": "toy car rug",
    "oven": "toaster oven / microwave (flightroom)", "sink": "lab casework (backroom), unverified",
    "bird": "toy penguin", "bear": "teddy bear", "orange": "orange panel (mid_gate): colour vs fruit",
}
RENAME = {"hair drier": "hair dryer"}
NOTE = ("absent: COCO-80 name, not in the room nor seen through its doors or windows (contact sheets of every 12th "
        "training photo, 10 Dec 2026)")
STATUS = {
    "status": "frozen 2026-12-10, before any method was run on it",
    "role": "DEV absents, to fit the goal check's acceptance threshold on (the folded dev set has only 31 absents, 22 "
            "with a candidate); pool2 stays the (seen) test",
    "method": "COCO-80 minus names already queried or possibly present in any scene (build_absent2.py lists each with "
              "its reason); the same names in every scene",
    "config": "radiance_semantics.evaluate --set absent2 --variants L-C",
}


def names():
    out = [RENAME.get(n, n) for n in (w.strip() for w in COCO80) if n and n not in EXCLUDED]
    assert len(out) == 36, len(out)
    return out


def main():
    for scene in ("backroom", "flightroom", "mid_gate"):
        qs = [{"text": n, "set": "absent2", "group": n, "kind": "absent", "tier": "absent", "negative": True,
               "position": None, "note": NOTE, "updated": "2026-12-10T00:00:00", "author": "claude", "split": "dev"}
              for n in names()]
        doc = {"version": 1, "frame": "course (x, -y, -z), z down", "queries": qs, "absent2": STATUS}
        (HERE / f"{scene}_absent2.json").write_text(json.dumps(doc, indent=2) + "\n")
        print(scene, len(qs))


if __name__ == "__main__":
    main()
