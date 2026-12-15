#!/usr/bin/env python3
"""Relabel a cohort's saved observations for another pilot, without its rollouts.

Use when a cohort's rollouts are gone (e.g. p4_beta_wide, deleted 14 Dec) and a pilot that differs only in its labels
(histNet's frame parameters, commNet's thrust label) should be trained on the same data. Observation files keep the
samples of both networks in the same order (upstream save_observations), so sample i of histNet's file k and sample i
of commNet's file k come from the same rollout step.

  --part hist   histNet observations of --src → --dst, with the frame-parameter labels recomputed for --dst's
                parameters from --src's (c = n_rotors·kt/m; needs m and kt in --src's labels)
  --part comm   commNet observations of --src → --dst: feature_vector recomputed by --dst's trained histNet (eval mode)
                from the matching histNet sample, and the thrust label multiplied by c/g when --dst has
                "thrust_label": "nf_c" (figs/svnet_patches.py)

Run hist, train --dst's histNet (svnet_pipeline.py --only train_hist), then comm, then train commNet (train_comm uses
the existing observations when the cohort has no rollouts). Kitchen env; --part comm uses the GPU if there is one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figs_pipeline import resolve_project_root  # noqa: E402

G = 9.81


def hist_names(repo: Path, pilot: str) -> list[str]:
    prof = json.loads((repo / "configs" / "pilots" / f"{pilot}.json").read_text())
    return prof["networks"]["histNet"]["outputs"]["prediction"]["parameters"][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--src", required=True, help="pilot whose observations exist (e.g. Maverick)")
    ap.add_argument("--dst", required=True, help="pilot to write observations for (e.g. Maverick_cn)")
    ap.add_argument("--part", required=True, choices=["hist", "comm"])
    ap.add_argument("--project-root")
    a = ap.parse_args()

    import torch
    root = resolve_project_root(a.project_root).resolve()
    repo = root / "SousVide"
    cohort = repo / "cohorts" / a.cohort
    cfg = json.loads((root / ".svnet_pipeline_state" / a.cohort / "config.json").read_text())
    n_rot = json.loads((repo / "configs" / "frames" / f"{cfg['frame']}.json").read_text())["number_of_rotors"]
    src_names = hist_names(repo, a.src)
    if not {"m", "kt"} <= set(src_names) and "c" not in src_names:
        sys.exit(f"{a.src}'s histNet labels {src_names} give no c")
    dst_names = hist_names(repo, a.dst)

    def params(lab):                                   # lab: (1, len(src_names)) → {m, kt, c} as available
        v = dict(zip(src_names, lab[0].tolist()))
        if "c" not in v:
            v["c"] = n_rot * v["kt"] / v["m"]
        return v

    src_h = cohort / "observation_data" / a.src / "histNet"
    courses = sorted(p.name for p in src_h.iterdir())

    if a.part == "hist":
        for course in courses:
            out = cohort / "observation_data" / a.dst / "histNet" / course
            out.mkdir(parents=True, exist_ok=True)
            for f in sorted((src_h / course).glob("observations*.pt")):
                d = torch.load(f, map_location="cpu")
                d["Ynn"] = [{"parameters": torch.tensor([[params(y["parameters"])[n] for n in dst_names]],
                                                        dtype=torch.float32)} for y in d["Ynn"]]
                torch.save(d, out / f.name)
                print(f"{course}/{f.name}: {d['Ndata']} histNet samples → {dst_names}", flush=True)
        return 0

    # --part comm
    import os
    os.chdir(repo)
    from sousvide.control.pilot import Pilot
    import svnet_patches
    pilot = Pilot(a.cohort, a.dst)
    pilot.set_mode("deploy")                           # eval mode: no dropout, as in flight
    hist = pilot.policy.networks["histNet"]
    dev = next(hist.parameters()).device
    nf_c = svnet_patches.thrust_label(a.dst) == "nf_c"
    src_c = cohort / "observation_data" / a.src / "commNet"
    for course in courses:
        out = cohort / "observation_data" / a.dst / "commNet" / course
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted((src_c / course).glob("observations*.pt")):
            h = torch.load(src_h / course / f.name, map_location="cpu")
            d = torch.load(f, map_location="cpu")
            assert h["Ndata"] == d["Ndata"], f"{f.name}: {h['Ndata']} histNet vs {d['Ndata']} commNet samples"
            dyn = torch.cat([x["dynamics"] for x in h["Xnn"]]).to(dev)
            with torch.no_grad():
                fv = torch.cat([hist({"dynamics": dyn[i:i + 4096]})["feature_vector"]
                                for i in range(0, len(dyn), 4096)]).cpu()
            for i, (x, y) in enumerate(zip(d["Xnn"], d["Ynn"])):
                x["feature_vector"] = fv[i:i + 1].clone()
                if nf_c:
                    y["command"] = y["command"].clone()
                    y["command"][0, 0] *= params(h["Ynn"][i]["parameters"])["c"] / G
            torch.save(d, out / f.name)
            print(f"{course}/{f.name}: {d['Ndata']} commNet samples (feature_vector from {a.dst}'s histNet"
                  f"{', thrust label × c/g' if nf_c else ''})", flush=True)
            del d, h
    return 0


if __name__ == "__main__":
    sys.exit(main())
