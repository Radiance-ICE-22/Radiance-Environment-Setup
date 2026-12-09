"""Per-view OWLv2 scores of every top candidate on the folded dev set, for the view-selection study (9 Dec 2026)."""
import glob, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.home() / "Radiance/Radiance-Environment-Setup/semantics"))
from radiance_semantics.verify import OwlVerifier, OwlTextEncoder, VOCAB_FILE, course_to_splat, box_corners

WS = Path.home() / "Radiance/figs/SousVide/gsplats/workspace"
enc = OwlTextEncoder()
vocab = [l.strip() for l in VOCAB_FILE.read_text().splitlines() if l.strip()]


def all_views(v, cent, lo, hi):
    """Every camera that sees the box at all, with geometry features (no ranking, no spread)."""
    Pc = course_to_splat(cent)
    C = course_to_splat(box_corners(lo, hi))
    # sample points inside the box for a visible fraction
    g = np.linspace(0.15, 0.85, 4)
    S = np.array([[a, b, c] for a in g for b in g for c in g])
    S = course_to_splat(np.asarray(lo) + S * (np.asarray(hi) - np.asarray(lo)))
    out = []
    for stem, (c2w, fx, fy, cx, cy, W, H) in v.cams.items():
        u, vv, z = v.project(stem, Pc[None])
        if not (0.3 <= z[0] <= 12 and 0 <= u[0] < W and 0 <= vv[0] < H):
            continue
        uc, vc, zc = v.project(stem, C)
        if np.any(zc <= 0.1):
            continue
        b = np.array([uc.min(), vc.min(), uc.max(), vc.max()])
        bc = np.array([max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H)])
        if (bc[2] - bc[0]) < 8 or (bc[3] - bc[1]) < 8:
            continue
        inside = ((bc[2] - bc[0]) * (bc[3] - bc[1])) / max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        D = v.depth(stem)
        if D is None:
            continue
        sy, sx = D.shape[0] / H, D.shape[1] / W
        y, x = int(vv[0] * sy), int(u[0] * sx)
        cen_ok = np.median(D[max(0, y - 1):y + 2, max(0, x - 1):x + 2]) >= 0.8 * z[0]
        us, vs, zs = v.project(stem, S)
        ok = (zs > 0.1) & (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
        vis = 0.0
        if ok.any():
            yy = np.clip((vs[ok] * sy).astype(int), 0, D.shape[0] - 1)
            xx = np.clip((us[ok] * sx).astype(int), 0, D.shape[1] - 1)
            vis = float(np.mean(D[yy, xx] >= zs[ok] - 0.15)) * ok.mean()
        area = (bc[2] - bc[0]) * (bc[3] - bc[1]) / (W * H)
        off = np.hypot((u[0] - cx) / W, (vv[0] - cy) / H)
        out.append(dict(stem=stem, box=bc, z=float(z[0]), inside=float(inside), cen_ok=bool(cen_ok), vis=vis,
                        area=float(area), off=float(off)))
    return out


rows = []
for f in sorted(glob.glob(str(WS / "*/semantics/*/eval/folded/L-C.json"))):
    d = json.load(open(f))
    scene = d["scene"]
    v = OwlVerifier(WS / scene)
    v.vocab, v.vocab_emb = vocab, enc.encode(vocab)
    for r in d["records"]:
        t = r.get("top")
        if not t:
            continue
        kind = "absent" if r["negative"] else ("right" if r["hit_box"] else "wrong")
        q = enc.encode([r["text"]])[0]
        chosen = [s for s, _ in v.views_for(t["centroid"], t["box"]["lo"], t["box"]["hi"])]
        views = all_views(v, t["centroid"], t["box"]["lo"], t["box"]["hi"])
        for w in views:
            w["score"], w["contrast"] = v.view_score(w["stem"], w["box"], q, contrast=True)
            w["chosen"] = w["stem"] in chosen
            del w["box"]
        rows.append(dict(scene=scene, text=r["text"], kind=kind, accepted=r["accepted"], peak=r["peak"],
                         owl=t.get("owl"), contrast=t.get("contrast"), accept=r["accept_score"], views=views))
        print(scene, kind, r["text"], len(views), "views", flush=True)

out = Path(sys.argv[1] if len(sys.argv) > 1 else "view_diag.json")
out.write_text(json.dumps(rows))
print("wrote", out)
