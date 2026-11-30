# Semantic Gaussian splats as a source of 3D game assets

What our splats are, how they are made, what the semantic layer adds, and how to turn a scanned room into
game-ready objects. Written 11 Nov 2026 from the pipeline on intellisense08 (backroom run
`2026-09-26_190524`, flightroom run `2026-09-29_163855`). Paths are relative to `~/Radiance/figs/SousVide/`
unless stated otherwise.

**In short:** a splat is a cloud of ~0.4–0.5 M coloured, semi-transparent 3D Gaussians fitted to ~300 photos
of a real room, in metres (an ArUco marker fixes the scale). The semantic phase leaves the splat untouched.
It adds a per-Gaussian table of CLIP and DINOv2 features, so a phrase such as "office chair" selects the
Gaussians of that object. For game assets this gives (1) **text-driven segmentation** of a scanned scene
into objects, (2) **true metric size** for every object, and (3) **render-ready Gaussians** for engines that
support splats. Meshes, collision, relighting and unseen back sides are not provided and need extra steps
(§6–§8).

---

## 1. How a splat is made (`figs/figs_pipeline.py`)

```
phone video (4K60 HEVC, ~3 min walk-through with a printed ArUco marker in view)
  └─ transcode     → 1080p30 H.264
  └─ aruco         → checks the marker (DICT_4X4_50, given ID and side length in metres) is detected
  └─ sfm           → 300 frames → SuperPoint features + SuperGlue matching (hloc) → COLMAP incremental
                     mapping → camera poses + sparse points → ArUco alignment to METRES
                     (gsplats/workspace/<scene>/transforms.json, sparse_pc.ply)
  └─ train         → ns-train splatfacto (nerfstudio 1.1.4, gsplat 1.0.0), 30,000 steps at 960×540,
                     camera optimiser SO3xR3 refines every pose
                     (gsplats/workspace/outputs/<scene>/splatfacto/<run>/nerfstudio_models/step-000029999.ckpt)
  └─ verify/bounds/course/simulate/validate → drone-simulation steps (not needed for assets)
```

Reference numbers (RTX 2080, 8 GB): SfM about 45 min (38 min of it SuperGlue matching), training about 34 min
(peak 5.2 GB; a 4 GB card works in about 60 min). 300/300 frames registered, reprojection error about 1.4 px.
Backroom: 532,361 Gaussians, 375 MB checkpoint. Training views render at about 31 dB PSNR with the refined poses.
Guide: `docs/FiGS_pipeline_script_guide.md`.

**What matters for asset quality.** The splat can only be as good as the photos.
- **Coverage.** Every surface you want in an asset must be seen from several directions. Undersides, backs
  against walls and the tops of high shelves are usually missing (holes or blobs, §8).
- **Sharpness and exposure.** Motion blur and HDR/HLG footage without tone mapping degrade the fit. Our
  GTN_lab_v1 capture rendered at 18 dB because of washed-out HLG frames.
- **Repetitive structure** can fold the reconstruction (GTN_lab_v1: two similar walls merged by SfM).
- **The marker** must be clearly visible (18 cm black square at 1.3–5 m worked). Without it there is no metric
  scale: the intellisense lab footage failed for that reason.

## 2. What is inside a splat

### 2.1 Per Gaussian (the checkpoint, `pipeline._model.gauss_params.*`)

| Parameter | Shape | Stored as | Meaning |
| --- | --- | --- | --- |
| `means` | 3 | float | centre, **metres**, splat frame (§2.3) |
| `scales` | 3 | log | axis lengths of the ellipsoid: σ = exp(value) |
| `quats` | 4 | w, x, y, z, unnormalised | orientation of the ellipsoid |
| `opacities` | 1 | logit | opacity α = sigmoid(value) |
| `features_dc` | 3 | SH degree-0 coefficient | base colour: rgb = 0.5 + 0.28209·dc |
| `features_rest` | 15 × 3 | SH degrees 1–3 | view-dependent colour (highlights, sheen) |

That is 59 numbers per Gaussian. A Gaussian is drawn as an anisotropic 2D splat after projection, and
splats are alpha-blended front to back. There is no surface, no normal, no UV and no material: appearance
is baked radiance, including the lighting, shadows and reflections present during the capture.

### 2.2 File forms we have

| File | Where | Format | Notes |
| --- | --- | --- | --- |
| `step-000029999.ckpt` | `gsplats/workspace/outputs/<scene>/splatfacto/<run>/nerfstudio_models/` | PyTorch checkpoint | Full model plus pose corrections. Read with `torch.load`. |
| Inria `point_cloud.ply` | `~/Radiance/third_party/exports/<scene>/` (from `semantics/baselines/export_scene.py`, branches `semantic/LGS`, `semantic/new`) | binary PLY, 62 floats per vertex: `x y z nx ny nz f_dc_0..2 f_rest_0..44 opacity scale_0..2 rot_0..3` | **The de-facto exchange format for splats.** Raw parameters (log scales, logit opacity, w-x-y-z quaternions, SH channel-major). Backroom: 132 MB. Rows in checkpoint order. `ns-export gaussian-splat` writes the same layout. |
| `.splat` | `~/.local/share/galley/splats/<scene>/<key>.splat` (`figs/course_tools.py splat`) | 32 bytes per Gaussian, no header: position 3×f32, scale 3×f32 (exponentiated), RGBA 4×u8, rotation 4×u8 | Web-viewer format (antimatter15). **Lossy**: SH degree 0 only (no view dependence), 8-bit colour and rotation, Gaussians with α < 0.05 dropped, sorted by volume × opacity. Backroom: 17 MB. |

### 2.3 Units and axes

- **Metres**, true scale. nerfstudio's dataparser applies no auto-scale on our scenes (`dataparser_transforms.json`:
  scale 1.0, only an axis permutation).
- **Splat frame:** right-handed, **z up** (the drone "course" frame is (x, −y, −z), z down).
- For engines: Unity is y-up and left-handed; Unreal is z-up, left-handed and in centimetres; Godot and glTF are
  y-up and right-handed. Converting means a swap or flip of axes, the same rotation applied to every quaternion,
  and ×100 for Unreal. A handedness flip also mirrors each Gaussian's rotation, so convert positions and
  orientations together.

## 3. The semantic layer (what "semantic embedded" adds)

The semantic phase (`figs/semantic_pipeline.py`) freezes the splat: the lift checks that the Gaussians' checksum
is unchanged. It writes a **table**: one row per Gaussian, aligned with the `.splat` records. Full description:
`docs/SEMANTICS.md`; file layout: `semantics/radiance_semantics/store.py`.

```
gsplats/workspace/<scene>/semantics/<run>/lift/          (or lift_<variant>/)
  clip.f16          [N, 512]     unit CLIP feature per Gaussian       ← "what is this, in words"
  clip_scales.f16   [N, 3, 512]  per crop-scale group / SAM level      ← lets a query pick object vs part
  dino.f16          [N, 384]     unit DINOv2 feature                   ← visual similarity (same material/part)
  weight.f32        [N]          total blend weight; 0 = never seen
  geom.f32          [N, 5]       x, y, z, opacity, largest scale
  pca_rgb.u8        [N, 3]       CLIP features as a colour (feature view)
  index.json                     shapes, staleness key, order_sha, teacher, CLIP model and mode
```

- **Row i = `.splat` record i**, in `course_tools.splat_order()` order. To reach the checkpoint or the Inria PLY
  (checkpoint order), recompute `order = splat_order(means, scales, opacity_logits)`. Then row i is checkpoint
  Gaussian `order[i]`.
- **How the features are obtained** (training-free "lift"): CLIP and DINOv2 are run on the 2D training photos
  (the *teachers*), and each Gaussian gets the weighted average of the teacher features at every pixel it
  contributes to. The weight is its alpha-blending weight. The result: a 3D Gaussian carries what the photos say
  about the surface it represents.
- **Which teacher.** The default is crop features (variant A). For object selection, **region features** are
  clearly better: `--clip-mode langsplat`, SAM ViT-H masks, one CLIP vector per object or part, on branch
  `semantic/new`. They found 24–25 of 29 test objects against 22, with fewer false detections
  (`Research notes/experiment results/`).
- **Staleness.** The table is keyed to run + checkpoint + modification time. Retraining or re-promoting the splat
  makes every table stale (refused, never silently wrong), and they must be rebuilt.

## 4. From a phrase to the Gaussians of one object

The query (`radiance_semantics/query.py`, `figs/semantic_query.py`, Galley's splat editor):
1. Encode the phrase with the CLIP text tower and score every Gaussian with LERF relevancy against the canonical
   phrases "object / things / stuff / texture". For multi-group tables, use the group where the phrase peaks.
2. Keep Gaussians above a floor (0.55) and a relative threshold τ = 0.55 + 0.5·(peak − 0.55) with opacity ≥ 0.1.
3. Cluster them in 0.1 m voxels (connected components, ≥ 15 Gaussians). Optionally split a cluster whose DINO
   features form two groups (two touching objects).
4. Return ranked clusters: centroid, 5–95 % box, size, and an approach point (drone use).

**Accuracy to expect on our two rooms:** about 80 % of objects found with region teachers. Localisation error is
0.2–0.3 m (median) for the cluster centre. Thin, small or low-contrast objects (keyboard, floor lamp, tripod) are
the hardest. Some "absent" look-alikes fire (a ceiling fixture for "ceiling fan").

**The selected cluster is not a clean object mask.** It is the Gaussians whose relevancy clears the threshold:
- it can **miss parts** (legs, handles, the far side) whose relevancy is lower;
- it can **include neighbours** sharing Gaussians with the object (floor under a chair, wall behind a poster);
- relevancy is soft, so an asset needs a cleanup step (§5.2).

## 5. Extracting an object as a splat asset

### 5.1 Recipe

1. **Build or choose a table.** Region teachers are best for segmentation: `semantic_pipeline.py --scene <s>
   --backend lift --clip-mode langsplat --uncovered skip` (branch `semantic/new`; about 5 GPU-h per scene on the
   2080, cached once).
2. **Query** the phrase and take the top cluster (or pick one in Galley's splat editor).
3. **Select Gaussians**: rows with relevancy ≥ τ inside the cluster's box, then clean up (§5.2).
4. **Map rows to checkpoint indices** with `splat_order()`, and gather all 59 parameters, so the full SH is kept.
5. **Re-centre** on the object (subtract the centroid, or the bottom-centre for props standing on the floor),
   keep metres, and convert axes for the target engine (§2.3).
6. **Write** an Inria-layout PLY (`write_inria_ply` in `semantics/baselines/export_scene.py`), then import or
   convert it for the engine (§6).

A sketch of steps 2–6 using our modules (**not yet run end-to-end**; adapt and test before relying on it):

```python
# kitchen env, from semantics/ ; CPU is enough
import numpy as np, torch
from pathlib import Path
from radiance_semantics.paths import find_scene_run
from radiance_semantics.store import read_table
from radiance_semantics.query import Settings, TextEncoder, run_query
from radiance_semantics.evaluate import load_scene
from course_tools import splat_order                          # figs/ on sys.path
from export_scene import write_inria_ply                      # semantics/baselines/ on sys.path

run = find_scene_run(Path.home() / "Radiance/figs", "backroom")
table = read_table(run.backend_dir("lift", "_ls"))            # region-teacher table
res, rel = run_query(table, load_scene(run.scene_dir), "office chair", TextEncoder(), Settings(),
                     return_relevancy=True)
top = res["candidates"][0]
lo = np.array(top["box"]["lo"]) * [1, -1, -1]; hi = np.array(top["box"]["hi"]) * [1, -1, -1]   # course → splat
lo, hi = np.minimum(lo, hi) - 0.1, np.maximum(lo, hi) + 0.1                                    # 10 cm margin
xyz = np.asarray(table.geom)[:, :3]
rows = np.flatnonzero((rel >= res["tau"]) & np.all((xyz >= lo) & (xyz <= hi), axis=1))

st = torch.load(run.checkpoint, map_location="cpu", weights_only=False)["pipeline"]
P = {k: st[f"_model.gauss_params.{k}"].float().numpy()
     for k in ("means", "scales", "quats", "opacities", "features_dc", "features_rest")}
order = splat_order(P["means"], P["scales"], P["opacities"].reshape(-1))
idx = order[rows]                                            # table rows → checkpoint indices
means = P["means"][idx] - top["centroid_splat"]              # object-centred, metres, z up
write_inria_ply("office_chair.ply", means, P["scales"][idx], P["quats"][idx], P["opacities"][idx].reshape(-1),
                P["features_dc"][idx].reshape(-1, 3), P["features_rest"][idx].reshape(len(idx), -1, 3))
```

### 5.2 Cleanup that an asset usually needs

- **Grow the selection to the whole object.** Add spatial neighbours with similar DINO features. This is what our
  DINO diffusion and LUDVIG's graph diffusion do; LUDVIG's is designed for clean object masks. Or use a lower
  relative threshold inside the box.
- **Cut the support surface.** Drop Gaussians below the object's base plane (floor) or behind it (wall). A plane
  fit to the box's bottom works for most props.
- **Remove floaters.** Discard Gaussians far from the cluster's dense core (statistical outlier removal on
  centres), very large or very flat ones (scale outliers), and near-transparent ones (α < 0.1).
- **Unseen sides stay unseen.** No amount of selection fills a back that was never photographed (§8).
- **Check visually.** Load the PLY in a splat viewer or editor (§6) and trim by hand. A semantic selection gets you
  about 90 % of the way, not 100 %.

### 5.3 Typical sizes

A whole room is 0.4–0.5 M Gaussians (132 MB as PLY). A chair-sized object is roughly 5–30 k Gaussians, about
1–7 MB as PLY, less with SH dropped (§6.2).

## 6. Using splat assets in a game

### 6.1 Rendering splats directly

Splats render well and look photoreal from the captured viewpoints. Engine support comes from plugins and
viewers that change quickly, so check their current status and licences before committing:
- **Unity:** community Gaussian-splatting packages that import Inria-layout PLY (for example aras-p's
  UnityGaussianSplatting).
- **Unreal:** vendor and community plugins (for example Luma AI's).
- **Godot:** community add-ons.
- **Web:** PlayCanvas engine and its SuperSplat editor, three.js-based viewers, antimatter15's `.splat` viewer
  (our Galley uses that format).
- **Standards:** a glTF extension for Gaussian splats is being worked on in Khronos. Check its status before
  relying on it.

Points to plan for:
- **Sorting cost.** Splats must be depth-sorted every frame, so budget the total splat count (hundreds of
  thousands is fine on desktop GPUs; mobile needs far fewer).
- **No lighting interaction.** Lighting is baked; dynamic lights and shadows do not affect splats, and splats do
  not cast shadows on meshes without extra work.
- **Mixing with meshes** needs depth compositing support in the plugin.
- **Collision** needs a proxy (§7).

### 6.2 Making splats lighter

- **Drop the higher SH degrees** (keep `f_dc` only): 4× smaller, loses view-dependent highlights. The `.splat`
  format does exactly this.
- **Quantise or compress**: 8-bit colour and rotation (as `.splat`), or compressed PLY/SPZ-style formats
  supported by some viewers.
- **Prune** by α and by contribution: our lift's `weight` is a direct measure of how much a Gaussian matters in the
  training views.
- **LOD**: keep the largest or most opaque Gaussians for distant views (the `.splat` order is already "most
  visible first", so a prefix is a coarse LOD).

## 7. Getting meshes, collision and physics

Engines expect meshes for collision, physics, lightmaps and most tooling. Options, from cheapest:

| Approach | Effort | Result | Notes |
| --- | --- | --- | --- |
| **Box or convex hull from the selection** | minutes | Collision proxy | Use the query's box or the hull of the selected Gaussian centres. Fine for props. |
| **TSDF fusion of rendered depth** | about an hour to script | Watertight-ish mesh with vertex colours | Render RGB plus depth (gsplat gives expected depth) from the training cameras with refined poses, fuse into a TSDF (Open3D, which kitchen has), run marching cubes, crop to the object box, then decimate (trimesh/Open3D, as `~/Radiance/tools/drone/decimate.py` does) → GLB. Thin parts and unseen sides come out poorly. |
| **Poisson reconstruction from centres** | quick | Rough mesh | Gaussian centres are not on the surface, and normals must be estimated, so it is noisy. Useful only as a proxy. |
| **Surface-aligned splatting methods** (SuGaR, 2D Gaussian Splatting, Gaussian Opacity Fields and similar) | retrain | Best meshes | Research code with its own licences. Retraining produces a **new** splat, so the semantic tables must be rebuilt for it (§3, staleness). |
| **Artist retopology** over a splat or TSDF mesh | manual | Game-ready topology, UVs, PBR | Standard pipeline for hero assets. Use the splat as a metric, photoreal reference. |

Textures: TSDF meshes carry vertex colours. For UV textures, bake from the splat renders (multi-view projection) or
from the original photos with the refined poses (`semantics/radiance_semantics/cameras.py`).

## 8. Limitations to know up front

- **Baked appearance.** Lighting, shadows, reflections and exposure of the capture are in the colours. Moving an
  object to a different scene keeps its old lighting. There is no material separation (albedo or roughness).
- **View dependence.** SH degrees 1–3 encode how colour changes with viewing angle. They look right near the
  captured viewpoints and can look odd from new angles (under tables, close-ups).
- **Unseen surfaces** are missing or filled with large blurry Gaussians. Walk-through captures rarely see backs,
  undersides or tops.
- **Fuzzy boundaries.** Gaussians near contacts belong to both objects (chair foot on floor). The semantic table
  inherits this, because one Gaussian has one feature.
- **Floaters**: semi-transparent Gaussians in free space, worst around glass, mirrors, specular surfaces and
  poorly covered areas.
- **Semantic errors**: about 80 % of objects found; look-alikes can be selected (§4). A human check is needed for
  assets.
- **Resolution**: training at 960×540 limits fine detail (text, small screws). Training at higher resolution needs
  more GPU memory (4K was not attempted on 8 GB).
- **Scale is metric only with the marker.** Without it, sizes are arbitrary.
- **Licences.** Our splats are trained with nerfstudio and gsplat (Apache-2.0). Region teachers use SAM
  (Apache-2.0) and OpenCLIP models; check each model's terms for your use. The LUDVIG and Occam's LGS code in
  `~/Radiance/third_party/` (and Inria's original 3DGS) are **non-commercial research licences**: fine for the FYP,
  not for shipping a commercial game. The baselines are not needed to produce assets; the `semantic/new` pipeline
  uses LangSplat's preprocessing code, whose repository states no licence, so treat it as research-only too.

## 9. Command and file reference

| Task | Command or file |
| --- | --- |
| Make a splat | `figs/figs_pipeline.py --scene <s> --video <file> --marker-id 0 --marker-length 0.18` (guide: `docs/FiGS_pipeline_script_guide.md`) |
| Browser `.splat` | `figs/course_tools.py splat` (Galley does it automatically) |
| Inria PLY + cameras | `semantics/baselines/export_scene.py --scene <s>` (branches `semantic/LGS`, `semantic/new`) |
| Semantic table (default) | `figs/semantic_pipeline.py --scene <s> --backend lift` |
| Semantic table (region teachers) | `... --clip-mode langsplat --uncovered skip` (branch `semantic/new`) |
| Query a phrase | `figs/semantic_query.py --scene <s> --backend lift "office chair"`, or Galley `#/splat/<scene>` |
| Table format | `semantics/radiance_semantics/store.py` |
| `.splat` order | `figs/course_tools.py` → `splat_order()` |
| Lift method, results | `docs/SEMANTICS.md`, `Research notes/` |

## 10. Suggested next steps for an asset pipeline

1. Turn the §5.1 sketch into a tested `figs/semantic_extract.py`: phrase → cleaned, object-centred PLY, with the
   axis convention as a flag (unity / unreal / gltf).
2. Add the TSDF-from-rendered-depth mesher (§7) with a crop box from the query, and export GLB with vertex colours
   plus a convex-hull collider.
3. Use LUDVIG-style graph diffusion on the region table for cleaner object masks. It was built for segmentation;
   it did not help *localisation*, but masks are what assets need.
4. Capture for assets: orbit each object of interest (including low and high passes) in addition to the room
   walk-through, keep the marker in view, and use consistent exposure.
