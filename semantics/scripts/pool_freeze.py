#!/usr/bin/env python3
"""Freeze the enlarged query pool (docs/HANDOVER.md §3) and install it where evaluate.py reads it.

  split    give every query in docs/phase5_queries/<scene>_pool.json a "split" (dev / test): per scene, the object
           groups (a query and its synonyms share a group) are shuffled with a fixed seed and about a third become
           dev, separately for present and absent groups; then mark the file frozen. Refuses a file already frozen.
  install  copy the pool queries (set "pool") into gsplats/workspace/<scene>/semantics/queries.json, replacing earlier
           pool entries and leaving every other set alone (a dated backup is written first)

  python scripts/pool_freeze.py split   --scenes mid_gate flightroom backroom
  python scripts/pool_freeze.py install --scenes mid_gate flightroom backroom
"""
import argparse
import json
import math
import random
import shutil
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs" / "phase5_queries"
WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"
SEED = 20261130
DEV_FRACTION = 1 / 3


def assign_splits(queries, scene, seed=SEED, frac=DEV_FRACTION):
    """{group: split}; present and absent groups are split separately so both kinds appear in dev and test."""
    out = {}
    for absent in (False, True):
        groups = sorted({q["group"] for q in queries if bool(q.get("negative")) == absent})
        rng = random.Random(f"{seed}:{scene}:{absent}")
        rng.shuffle(groups)
        n_dev = math.ceil(len(groups) * frac) if groups else 0
        out.update({g: ("dev" if i < n_dev else "test") for i, g in enumerate(groups)})
    return out


def cmd_split(scenes, today):
    for scene in scenes:
        p = DOCS / f"{scene}_pool.json"
        doc = json.loads(p.read_text())
        if doc.get("pool", {}).get("status", "").startswith("frozen"):
            raise SystemExit(f"{p} is already frozen — amend it with a dated note instead")
        sp = assign_splits(doc["queries"], scene)
        for q in doc["queries"]:
            q["split"] = sp[q["group"]]
        doc["pool"]["status"] = f"frozen {today}"
        doc["pool"]["split"] = (f"by object group, seed {SEED}, ~{DEV_FRACTION:.2f} dev, present and absent groups "
                                "separately (scripts/pool_freeze.py)")
        p.write_text(json.dumps(doc, indent=2) + "\n")
        n = lambda s, neg: sum(q["split"] == s and bool(q.get("negative")) == neg for q in doc["queries"])  # noqa: E731
        print(f"{scene}: dev {n('dev', False)} present + {n('dev', True)} absent, "
              f"test {n('test', False)} present + {n('test', True)} absent")


def cmd_install(scenes, today):
    for scene in scenes:
        pool = json.loads((DOCS / f"{scene}_pool.json").read_text())
        if not pool.get("pool", {}).get("status", "").startswith("frozen"):
            raise SystemExit(f"{scene}: freeze the pool first (split)")
        qp = WS / scene / "semantics" / "queries.json"
        if qp.exists():
            shutil.copy2(qp, qp.with_name(f"queries.before_pool_{today}.json"))
            data = json.loads(qp.read_text())
        else:
            qp.parent.mkdir(parents=True, exist_ok=True)
            data = {"version": 1, "frame": pool["frame"], "queries": []}
        have = {q["text"] for q in data["queries"] if q.get("set") != "pool"}
        clash = [q["text"] for q in pool["queries"] if q["text"] in have]
        if clash:
            print(f"  {scene}: texts also in other sets (kept apart by 'set'): {clash}")
        data["queries"] = [q for q in data["queries"] if q.get("set") != "pool"] + pool["queries"]
        qp.write_text(json.dumps(data, indent=2) + "\n")
        print(f"{scene}: {len(pool['queries'])} pool queries → {qp}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["split", "install"])
    ap.add_argument("--scenes", nargs="+", required=True)
    a = ap.parse_args(argv)
    today = date.today().isoformat()
    (cmd_split if a.cmd == "split" else cmd_install)(a.scenes, today)
    return 0


if __name__ == "__main__":
    sys.exit(main())
