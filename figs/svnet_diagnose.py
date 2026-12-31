#!/usr/bin/env python3
"""
svnet_diagnose.py — why does a cohort's SV-Net student fly (or not)? CPU only, read-only.

Four checks on a cohort made by svnet_pipeline.py, so that cohorts can be compared on the same
numbers (written for p4_smoke, 11 Dec 2026; GALLEY_UI.md §6):

  coverage  how far the expert's training rollouts stray from the desired trajectory of the
            deploy course (time-aligned distance). The student has seen nothing beyond this.
  commnet   the saved commNet replayed on its own observation files (the test file and the first
            --train-files training files): per-channel RMS, bias and R² of the command, split into
            the first Nhy steps of each rollout and the rest. Reproducing the logged test loss shows
            the observation path and the saved network are the ones training used.
  histnet   the saved histNet on its observation files: R² of the frame parameters (m, kt) it is
            trained to predict. Near 0 means its feature vector tells commNet nothing about the frame.
  deploy    each pilot's last deploy flight (deployment_data/sim_<course>_<pilot>.pt) against the
            desired trajectory, time-aligned: first time the error passes 0.3 / 0.5 / 1 / 2 m, mean
            error up to each time, and command error against the desired command while on course.
            (The pipeline's own figure is the distance to the nearest point of the path, not
            time-aligned, so it is smaller once the student is lost.)

    source ~/Radiance/figs/figs_env.sh
    CUDA_VISIBLE_DEVICES= python figs/svnet_diagnose.py --cohort p4_smoke [--json out.json]

Upstream code is only imported (Dataset loader, network classes for torch.load), never changed.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figs_pipeline import resolve_project_root  # noqa: E402

CHANNELS = ["nf", "wx", "wy", "wz"]


def _r2(P, L):
    import numpy as np
    var = L.var(0)
    return np.where(var > 0, 1 - ((P - L) ** 2).mean(0) / np.where(var > 0, var, 1), np.nan)


def _round(x, n=4):
    import numpy as np
    if isinstance(x, dict):
        return {k: _round(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, n) for v in x]
    if isinstance(x, np.ndarray):
        return _round(x.tolist(), n)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), n)
    if isinstance(x, np.integer):
        return int(x)
    return x


def desired_at(tXUd, T):
    """Desired state (rows of tXUd[:, 1:]) at times T, linearly interpolated, clamped at the ends."""
    import numpy as np
    t = tXUd[:, 0]
    return np.stack([np.interp(T, t, tXUd[:, j]) for j in range(1, tXUd.shape[1])], axis=1)


def load_desired(cohort_dir, course):
    import torch
    f = cohort_dir / "deployment_data" / f"sim_{course}_expert.pt"
    if not f.exists():
        return None
    return torch.load(f, map_location="cpu")[0]["tXUd"]


def check_coverage(cohort_dir, course, tXUd):
    import numpy as np
    import torch
    files = sorted(glob.glob(str(cohort_dir / "rollout_data" / course / "trajectories" / "*.pt")))
    devs, lengths = [], []                          # lengths: samples per rollout, one list per file
    for f in files:
        lengths.append([])
        for r in torch.load(f, map_location="cpu"):
            T, X = r["Tro"], r["Xro"]
            devs.append(np.linalg.norm(X[:, :3] - desired_at(tXUd, T)[:, :3], axis=1))
            lengths[-1].append(int(r["Ndata"]))
    d = np.concatenate(devs)
    return {
        "course": course, "rollouts": len(devs), "samples_per_rollout": sorted({n for f in lengths for n in f}),
        "dist_to_desired_m": {"median": np.median(d), "p90": np.percentile(d, 90),
                              "p99": np.percentile(d, 99), "max": d.max()},
        "frac_states_beyond": {"0.3m": (d > 0.3).mean(), "0.5m": (d > 0.5).mean(), "1m": (d > 1).mean()},
    }, lengths


def _replay(net, path, batch=64):
    import numpy as np
    import torch
    from svnet_patches import generate_dataset         # upstream's, also for 8-bit images
    ds = generate_dataset(path, torch.device("cpu"))
    P, L = [], []
    with torch.no_grad():
        for i in range(0, len(ds), batch):
            items = [ds[j] for j in range(i, min(i + batch, len(ds)))]
            X = {k: torch.stack([x[k] for x, _ in items]) for k in items[0][0]}
            Y = {k: torch.stack([y[k] for _, y in items]) for k in items[0][1]}
            out = net(X)
            P.append(next(iter(out.values())).numpy())
            L.append(next(iter(Y.values())).numpy())
    return np.concatenate(P), np.concatenate(L)


def check_commnet(cohort_dir, pilot, course, lengths, nhy, n_train_files):
    import numpy as np
    import torch
    net = torch.load(cohort_dir / "roster" / pilot / "commNet.pt", map_location="cpu")
    net.eval()
    files = sorted(glob.glob(str(cohort_dir / "observation_data" / pilot / "commNet" / course / "*.pt")))
    if not files:
        return None
    # upstream's split: the last file is the test set (or the only file is both)
    picks = [("test", files[-1])] + [("train", f) for f in (files[:-1] or files)[:n_train_files]]
    res = {}
    for split, f in picks:
        P, L = _replay(net, f)
        E = P - L
        idx = files.index(f)
        r = {"file": os.path.basename(f), "n": len(E), "mse_loss": (E ** 2).mean(),
             "rms": dict(zip(CHANNELS, np.sqrt((E ** 2).mean(0)))), "bias": dict(zip(CHANNELS, E.mean(0))),
             "label_std": dict(zip(CHANNELS, L.std(0))), "r2": dict(zip(CHANNELS, _r2(P, L)))}
        # step-in-rollout index: observation file i holds trajectory file i's rollouts, in order
        if idx < len(lengths) and sum(lengths[idx]) == len(E):
            k = np.concatenate([np.arange(n) for n in lengths[idx]])
            for name, m in [(f"rms_steps_0-{nhy}", k < nhy), (f"rms_steps_{nhy}+", k >= nhy)]:
                r[name] = dict(zip(CHANNELS, np.sqrt((E[m] ** 2).mean(0))))
        res[split] = r
    return res


def check_histnet(cohort_dir, pilot, course, n_train_files):
    import numpy as np
    import torch
    from svnet_patches import generate_dataset
    netf = cohort_dir / "roster" / pilot / "histNet.pt"
    files = sorted(glob.glob(str(cohort_dir / "observation_data" / pilot / "histNet" / course / "*.pt")))
    if not netf.exists() or not files:
        return None
    net = torch.load(netf, map_location="cpu")
    net.eval()
    res = {}
    for split, f in [("test", files[-1])] + [("train", f) for f in (files[:-1] or files)[:n_train_files]]:
        ds = generate_dataset(f, torch.device("cpu"))
        X = {k: torch.stack([ds[j][0][k] for j in range(len(ds))]) for k in ds[0][0]}
        Y = {k: torch.stack([ds[j][1][k] for j in range(len(ds))]) for k in ds[0][1]}
        with torch.no_grad():
            out = net(X)
        yk = next(iter(Y))
        L = Y[yk].numpy()
        P = out[yk].numpy() if yk in out else next(v for k, v in out.items() if v.shape == Y[yk].shape).numpy()
        names = ["m", "kt", "c"][:L.shape[1]]
        try:                                   # the pilot's own label names (e.g. ["c"] for Maverick_c)
            prof = json.loads((cohort_dir.parent.parent / "configs" / "pilots" / f"{pilot}.json").read_text())
            names = prof["networks"]["histNet"]["outputs"]["prediction"]["parameters"][0]
        except Exception:
            pass
        res[split] = {"file": os.path.basename(f), "n": len(L), "label_std": dict(zip(names, L.std(0))),
                      "pred_std": dict(zip(names, P.std(0))), "r2": dict(zip(names, _r2(P, L)))}
    return res


def check_deploy(cohort_dir, course):
    import numpy as np
    import torch
    res = {}
    for f in sorted(glob.glob(str(cohort_dir / "deployment_data" / f"sim_{course}_*.pt"))):
        pilot = Path(f).stem[len(f"sim_{course}_"):]
        tr = torch.load(f, map_location="cpu")[-1]
        T, X, U, tXUd = tr["Tro"], tr["Xro"], tr["Uro"], tr["tXUd"]
        D = desired_at(tXUd, T)
        e = np.linalg.norm(X[:, :3] - D[:, :3], axis=1)
        exy = np.linalg.norm(X[:, :2] - D[:, :2], axis=1)
        first = {f"{th}m": (float(T[np.argmax(e > th)]) if (e > th).any() else None) for th in (0.3, 0.5, 1, 2)}
        mean_to = {}
        for th, t in first.items():
            m = T <= (t if t is not None else T[-1])
            mean_to[f"until_{th}"] = {"err": e[m].mean(), "xy": exy[m].mean(), "z_down": (X[m, 2] - D[m, 2]).mean()}
        # command error against the desired command while still within 0.5 m
        Ud = D[:-1, 10:14] if D.shape[1] >= 14 else None      # D = X (10) + U (4)
        on = (e[:-1] <= 0.5)
        cmd = None
        if Ud is not None and on.any():
            dU = U[on] - Ud[on]
            cmd = {"rms": dict(zip(CHANNELS, np.sqrt((dU ** 2).mean(0)))), "bias": dict(zip(CHANNELS, dU.mean(0)))}
        res[pilot] = {"duration_s": T[-1] - T[0], "first_time_err_above": first, "mean_err_overall": e.mean(),
                      "max_err": e.max(), "mean_until": mean_to, "cmd_err_within_0.5m": cmd}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--project-root")
    ap.add_argument("--pilot", help="student (default: the cohort's roster)")
    ap.add_argument("--course", help="deploy course (default: the cohort's deploy_course)")
    ap.add_argument("--train-files", type=int, default=1, help="training observation files to replay (each ~1.2 GB)")
    ap.add_argument("--skip", nargs="*", default=[], choices=["coverage", "commnet", "histnet", "deploy"])
    ap.add_argument("--json", help="write the full report here")
    a = ap.parse_args()

    root = resolve_project_root(a.project_root).resolve()
    repo = root / "SousVide"
    cohort_dir = repo / "cohorts" / a.cohort
    cfg_f = root / ".svnet_pipeline_state" / a.cohort / "config.json"
    cfg = json.loads(cfg_f.read_text()) if cfg_f.exists() else {}
    cfg = cfg.get("config", cfg)
    course = a.course or cfg.get("deploy_course") or (cfg.get("courses") or [None])[0]
    pilots = [a.pilot] if a.pilot else cfg.get("roster", ["Maverick"])
    os.chdir(repo)                                   # upstream resolves configs from the repo
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

    report = {"cohort": a.cohort, "course": course, "pilots": pilots}
    tXUd = load_desired(cohort_dir, course)
    lengths = []
    if "coverage" not in a.skip and tXUd is not None:
        report["coverage"], lengths = check_coverage(cohort_dir, course, tXUd)
    for p in pilots:
        if "histnet" not in a.skip:
            report.setdefault("histnet", {})[p] = check_histnet(cohort_dir, p, course, a.train_files)
        if "commnet" not in a.skip:
            nhy = 5
            try:
                from sousvide.control.policy import Policy  # noqa: F401  (network classes for torch.load)
                prof = json.loads((repo / "configs" / "pilots" / f"{p}.json").read_text())
                nhy = max(max(v[0]) + 1 for n in prof["networks"].values()
                          for k, v in n["inputs"].items() if k == "dynamics")
            except Exception:
                pass
            report.setdefault("commnet", {})[p] = check_commnet(cohort_dir, p, course, lengths, nhy, a.train_files)
    if "deploy" not in a.skip:
        report["deploy"] = check_deploy(cohort_dir, course)

    report = _round(report)
    print(json.dumps(report, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
