#!/usr/bin/env python3
"""Store the commNet images of existing cohorts as 8 bit (svnet_patches.pack_images): 4 times smaller, no loss.

Cohorts trained before 31 Dec 2026 hold their images as float32. For each observation file this writes the 8-bit copy next
to the cohort's data, reads it back from the disk, compares every tensor with the original, and only then replaces the
original (atomically, modification time kept). A file that does not match exactly is left as it is. Safe to stop and run
again: converted files are skipped. <cohort>/shrink_manifest.json keeps a fingerprint of every original's content, and
--check reads the converted files again the way training does and compares them with it. Not while the cohort is training. CPU only, about 3 GB of memory per worker.

    source ~/Radiance/figs/figs_env.sh
    CUDA_VISIBLE_DEVICES= python figs/svnet_shrink.py --cohort p4_beta_wide [more ...] [--dry-run | --check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import svnet_patches as sp  # noqa: E402

MANIFEST = "shrink_manifest.json"
TMP = ".shrink_tmp"            # in the cohort folder: training loads every file it finds in a course folder


def same(a, b) -> bool:
    """Equal structure, key order, dtypes, shapes and bits."""
    import torch
    if type(a) is not type(b):
        return False
    if torch.is_tensor(a):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


def fingerprint(data) -> str:
    """Hash of the structure, dtypes, shapes and bits of a loaded observation file (images as float32)."""
    import torch
    h = hashlib.blake2b(digest_size=20)

    def walk(x):
        if torch.is_tensor(x):
            h.update(f"T{x.dtype}{tuple(x.shape)}".encode())
            h.update(memoryview(x.contiguous().numpy()).cast("B"))
        elif isinstance(x, dict):
            h.update(f"D{len(x)}".encode())
            for k, v in x.items():
                h.update(repr(k).encode())
                walk(v)
        elif isinstance(x, (list, tuple)):
            h.update(f"L{len(x)}".encode())
            for v in x:
                walk(v)
        else:
            h.update(repr(x).encode())
    walk(data)
    return h.hexdigest()


def check(path: str, want: str) -> dict:
    """Does the file on disk still hold the original's content?"""
    import torch
    torch.set_num_threads(2)
    size = os.path.getsize(path)
    data = torch.load(path, map_location="cpu")
    left = float_images(data["Xnn"])
    sp.unpack_images(data["Xnn"])
    ok = fingerprint(data) == want
    return {"file": path, "state": "identical" if ok and not left else "DIFFERENT" if not ok else "kept", "before": size,
            "after": size, "images": len(data["Xnn"])}


def float_images(samples) -> int:
    import torch
    return sum(torch.is_tensor(x.get("rgb_image")) and x["rgb_image"].dtype == torch.float32 for x in samples)


def convert(path: str, cohort: str) -> dict:
    """One file. Returns {"file", "state": converted | already | kept, "before", "after", "images"}."""
    import torch
    torch.set_num_threads(2)
    path, before = Path(path), os.path.getsize(path)
    out = {"file": str(path), "before": before, "after": before, "images": 0}
    data = torch.load(path, map_location="cpu")
    if not float_images(data["Xnn"]):
        return {**out, "state": "already"}
    new = {**data, "Xnn": [dict(x) for x in data["Xnn"]]}               # the original's tensors stay in `data`
    n = sp.pack_images(new["Xnn"])
    if not n:
        return {**out, "state": "kept"}
    tmp = Path(cohort) / TMP / "__".join(path.relative_to(cohort).parts)
    tmp.parent.mkdir(exist_ok=True)
    try:
        with open(tmp, "wb") as fh:
            torch.save(new, fh)
            fh.flush()
            os.fsync(fh.fileno())
            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)  # so the check reads the disk, not memory
        del new
        back = torch.load(tmp, map_location="cpu")
        sp.unpack_images(back["Xnn"])
        digest = fingerprint(data)
        if not same(data, back) or fingerprint(back) != digest:
            return {**out, "state": "kept"}
        shutil.copystat(path, tmp)
        after = tmp.stat().st_size
        os.replace(tmp, path)
        return {**out, "state": "converted", "after": after, "images": n, "fingerprint": digest}
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", nargs="+", required=True)
    ap.add_argument("--project-root", default=os.environ.get("FIGS_ROOT", "~/Radiance/figs"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="list the files only")
    ap.add_argument("--check", action="store_true", help="compare converted files with the manifest; changes nothing")
    a = ap.parse_args()
    root = Path(a.project_root).expanduser() / "SousVide" / "cohorts"
    jobs, manifests = [], {}
    for c in a.cohort:
        mf = root / c / MANIFEST
        manifests[c] = json.loads(mf.read_text()) if mf.exists() else {}
        files = sorted((root / c / "observation_data").glob("*/commNet/*/observations*.pt"))
        print(f"{c}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e9:.1f} GB", flush=True)
        if not files:
            ap.error(f"no commNet observations in {root / c}")
        jobs += [(str(f), str(root / c)) for f in files if not f.is_symlink()]
    if a.dry_run:
        return 0
    if a.check:
        known = {str(root / c / f): m["fingerprint"] for c in a.cohort for f, m in manifests[c].items()}
        if any(j[0] not in known for j in jobs):
            ap.error("not every file is in the manifest: convert first")
        jobs = [(j[0], known[j[0]]) for j in jobs]
    elif shutil.disk_usage(root).free < 2e9 * a.workers:
        ap.error("needs 2 GB of free disk per worker")
    t0, res = time.time(), []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(check if a.check else convert, *j): j[0] for j in jobs}
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                r = fu.result()
            except Exception as e:                      # the original is untouched
                r = {"file": futs[fu], "state": f"FAILED {type(e).__name__}: {e}", "before": 0, "after": 0, "images": 0}
            res.append(r)
            if r["state"] == "converted":
                rel = Path(r["file"]).relative_to(root)
                m = manifests[rel.parts[0]]
                m[str(Path(*rel.parts[1:]))] = {k: r[k] for k in ("fingerprint", "images", "before", "after")}
                part = root / rel.parts[0] / (MANIFEST + ".part")
                part.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
                os.replace(part, root / rel.parts[0] / MANIFEST)
            print(f"[{k}/{len(jobs)}] {time.time() - t0:5.0f} s  {r['state']:9s} {r['before'] / 1e9:.2f} -> {r['after'] / 1e9:.2f} GB  "
                  f"{Path(r['file']).relative_to(root)}", flush=True)
    for c in a.cohort:
        if (root / c / TMP).is_dir() and not any((root / c / TMP).iterdir()):
            (root / c / TMP).rmdir()
    states = [r["state"].split()[0] for r in res]
    print(f"done in {time.time() - t0:.0f} s: " + ", ".join(f"{states.count(s)} {s}" for s in sorted(set(states))) +
          f"; {sum(r['images'] for r in res):,} images; {sum(r['before'] for r in res) / 1e9:.1f} -> {sum(r['after'] for r in res) / 1e9:.1f} GB")
    return 1 if any(s in ("FAILED", "kept", "DIFFERENT") for s in states) else 0


if __name__ == "__main__":
    sys.exit(main())
