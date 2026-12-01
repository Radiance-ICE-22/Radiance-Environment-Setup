#!/usr/bin/env python3
"""Apply dated ground-truth amendments to the query sets: the docs copy (docs/phase5_queries/…) AND the scene's
gsplats/workspace/<scene>/semantics/queries.json, matched by (text, set). Every change appends a dated note.

Amendments file (kept in docs/phase5_queries/amendments_<date>.json as the record):
  [{"scene": "backroom", "set": "phase5", "texts": ["white bucket"], "op": "set_position", "value": [x, y, z],
    "note": "…"},
   {"scene": …, "op": "add_instance", "value": [x, y, z], "note": …},
   {"scene": …, "op": "set_boxes", "value": [{"lo": […], "hi": […]} | null, …], "note": …}]   # parallel to instances

  python scripts/gt_amend.py docs/phase5_queries/amendments_2026-12-01.json [--dry-run]
"""
import argparse
import json
import shutil
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs" / "phase5_queries"
WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"
# the docs file that holds each (scene, set) as it is evaluated today
DOC_FILES = {("backroom", "phase5"): "backroom_amended_2026-10-07.json", ("flightroom", "phase5"): "flightroom.json"}


def doc_file(scene, set_name):
    return DOCS / (DOC_FILES.get((scene, set_name)) or f"{scene}_{set_name}.json")


def apply(q, am, today):
    op, v = am["op"], am["value"]
    ins = q.get("instances") or ([q["position"]] if q.get("position") is not None else [])
    if op == "set_position":                      # replace the (first) annotated point
        i = int(am.get("instance", 0))
        ins[i] = v
    elif op == "add_instance":
        if v in ins:
            return False
        ins.append(v)
    elif op == "set_boxes":
        if len(v) != len(ins):
            raise SystemExit(f"{q['text']}: {len(v)} boxes for {len(ins)} instances")
        q["boxes"] = v
    else:
        raise SystemExit(f"unknown op {op}")
    if op != "set_boxes":
        if len(ins) > 1:
            q["instances"] = ins
        else:
            q.pop("instances", None)
        q["position"] = ins[0]
    q["note"] = q.get("note", "") + f"; AMENDED {today} ({op}): {am['note']}"
    q.setdefault("amended", []).append({"date": today, "op": op, "note": am["note"]})
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("amendments")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    ams = json.loads(Path(a.amendments).read_text())
    today = date.today().isoformat()
    files = {}
    for am in ams:
        for path in (doc_file(am["scene"], am["set"]), WS / am["scene"] / "semantics" / "queries.json"):
            if path not in files:
                files[path] = json.loads(path.read_text())
            data = files[path]
            for t in am["texts"]:
                qs = [q for q in data["queries"] if q["text"] == t and q.get("set") == am["set"]]
                if len(qs) != 1:
                    raise SystemExit(f"{path}: {len(qs)} queries '{t}' in set {am['set']}")
                changed = apply(qs[0], am, today)
                print(f"  {'✔' if changed else '·'} {am['scene']}/{am['set']} {t!r}: {am['op']} → {path.name}")
    if a.dry_run:
        print("dry run: nothing written")
        return 0
    for path, data in files.items():
        if path.parent.name == "semantics":
            shutil.copy2(path, path.with_name(f"queries.before_amend_{today}.json"))
        if path.parent == DOCS:
            data.setdefault("pool" if "pool" in data else "phase5", {}).setdefault("amended_log", []).append(
                f"{today}: {Path(a.amendments).name}")
        path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
