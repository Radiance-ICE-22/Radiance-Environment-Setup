# Semantic embeddings on the splat: status and handoff

Per-Gaussian CLIP + DINOv2 features attached to a trained (frozen) FiGS splat, so a text query
resolves offline to a 3D goal (`semantic_goal`) that becomes waypoints. The plan, phase by phase,
is `docs/SEMANTICS_PLAN.md` (live copy with tick-boxes:
https://claude.ai/code/artifact/d12ee1d2-3737-424f-bca9-6827f3e195aa). This file records what is
built, how to run it, and the numbers measured.

## 1. Status

**17 Dec: FMGS tables and training folders deleted** for backroom and flightroom (92 GB, Suhan, disk). FMGS was
dropped on 13 Oct; its scores below stand, but `--backend fmgs` queries and Compare need a rebuild (`semantic_pipeline.py --backend fmgs`).

| Phase | What | State |
| --- | --- | --- |
| 0 | Environment and pose check | **DONE.** Gate PASSED on intellisense08, 5 Oct 09:48 (second run; the first found gsplat's 32-channel backward limit). |
| 1 | Teacher features, lift backend, CLI query | **DONE.** Gate PASSED 5 Oct 16:12: 5 of 5 queries hit (second run, after the relative threshold and a corrected red tool chest annotation). |
| 2 | Galley backend | **DONE.** Gate PASSED on intellisense08, 5 Oct 17:24 (second run; the first failed only on a host-dependent test, §9): cold query 5.8 s, warm ≤ 789 ms, 5 of 5 hits. |
| 3 | Splat editor UI | **DONE.** Gate PASSED on intellisense08, 5 Oct: automated half 19:01 (query → course → flight, tracking max 8 mm) and browser half 19:21 (whiteboard sent from the editor, 3-keyframe course flown, tracking max 73 mm); 532 k Gaussians recoloured in 20 ms + 71 ms frame (§10). |
| 4 | FMGS backend | **DONE.** Gate PASSED on intellisense08, 6 Oct 13:31 (run 3, 7344e7a, §11): 4,200 steps in 31.4 min, default config (2^20, faithful, 480×270, tcnn split 2), no fallback; peak 5.5 GB PyTorch / 7.95 GB device; Gaussians and checkpoint unchanged; the dev queries hit 4 of 5 on FMGS vs 5 of 5 on the lift. Runs 1–2 failed on tcnn launch limits and then memory, and a NaN came out with the OOM fix (§3e). Standalone trainer (§3e), editor Compare. |
| 5 | Evaluation and comparison | **DONE** (§13–15). Four backends × backroom + flightroom on frozen (and amended, §14) sets; teacher variants A/B/C compared (§15): **multi-scale CLIP (A) merged and now the default lift** (lift 22/29 vs 20/29). Improved B2 (21/29) and C2 (19/29) do not beat A (§16). |
| 5b | Default query (7 Dec 2026, Suhan) | **The recalibrated system is the default** (SEMANTIC_EXPERIMENTS.md §4h, `docs/phase5_queries/recalibrated_config_2026-12-05.json`): per-query-scale CLIP pyramid lift, floor 0.50, struct+ negatives, then the **OWLv2 goal check** (`verify.QueryVerifier`, CPU, in the CLI and Galley's worker): re-rank the top 5 by (cluster score ratio)^0.5 × OWLv2, accept the goal only if peak × OWLv2 × σ(vocabulary contrast) ≥ 0.072. On the folded dev set (67 present / 31 absent): 65/67 right goals, 60/67 accepted, 1 wrong goal, 0/31 absents. A scene needs OWLv2 frame features (the pipeline's `owl` step, `owlv2` env, GPU, ~0.5 s/frame) or its goals come back unverified. `radiance_semantics.evaluate` scores the verified system (`--set folded`; §20). |
| 6 | Language → waypoints → SV-Net | Not started |

## 2. Phase 0: what was added

| Path | |
| --- | --- |
| `semantics/` | The `radiance_semantics` package (pip-installed into kitchen, editable). Phase 0 modules: `paths.py` (scene/run layout, the active model, Galley's cache key), `env_check.py` (pinned-stack guard, constraints file), `models.py` (OpenCLIP/DINOv2 load, fetch, smoke test), `render.py` (feature rendering: gsplat, plus a CPU reference for tests), `probe.py`, `cameras.py`, `log.py`. Tests in `semantics/tests/`. |
| `setup_scripts/install_semantics.sh` | Installs the above into kitchen without moving anything already there, and caches the weights. |
| `setup_scripts/install_figs.sh` | New soft step `semantics` (13 steps now) after `envfile`; `--relocated` redoes it; verification lists `radiance_semantics`. |
| `setup_scripts/verify_figs.sh` | `--semantics` adds a section: package, open_clip 2.24.0, pinned stack, CLIP + DINOv2 smoke, quick gsplat gradient probe. |
| `ui/deploy/sem0_gate.sh` | The Phase 0 gate (below). |

## 3. Running Phase 0 on a host

```bash
cd ~/Radiance/Radiance-Environment-Setup && git pull
tmux new -d -s sem0 'bash ui/deploy/sem0_gate.sh > ~/sem0_gate.log 2>&1'     # Galley queue idle
```

Or by hand:

```bash
setup_scripts/install_semantics.sh --prefix ~/Radiance/figs          # once; idempotent
setup_scripts/verify_figs.sh --prefix ~/Radiance/figs --quick --semantics
source ~/Radiance/figs/figs_env.sh
python -m radiance_semantics.probe --record                          # synthetic, 1.5 M Gaussians
python -m radiance_semantics.probe --scene backroom --record         # the real splat
python -m radiance_semantics.cameras --scene backroom --save-images --record
```

What each check proves (all must pass for the gate):

- **Pinned stack** — torch 2.1.2, nerfstudio 1.1.4, gsplat 1.0.0, numpy 1.x, unchanged by the install (versions compared before and after).
- **CLIP + DINOv2 smoke** — OpenCLIP ViT-B-16/laion2b_s34b_b88k matches a red image to "red" and a blue one to "blue"; DINOv2 vits14 returns [1, 256, 384] patch tokens.
- **Probe** — four exact identities of gsplat's feature rendering, which the lift backend relies on: linearity, finite differences, blend weights reproducing the alpha image (the lift denominators), channel chunking, and 2C channels WITH gradients through render_features' automatic 32-channel chunking. Plus ms per 32-channel forward + backward, peak VRAM, and a lift-time estimate (CLIP 512 + DINO 384 channels + one weight pass per training image).
- **Cameras** — refined-pose PSNR on training views ≥ raw-pose PSNR (−0.05 dB tolerance); also reports the size of the SO3xR3 corrections and held-out PSNR. Image strips (refined | raw | training image) are written for a visual check.

## 3b. Phase 1: what was added

| Path | |
| --- | --- |
| `figs/semantic_pipeline.py` | Resumable steps `preflight → cameras → teachers → lift → export` (svnet_pipeline's pattern: chained fingerprints incl. the checkpoint key, one child process per step, `--status`, `--from/--only/--redo`). |
| `figs/semantic_query.py` | Phrase → ranked candidates (course frame) with approach point and gap; `--eval` scores queries.json (gate: 4 of 5). |
| `semantics/radiance_semantics/teachers.py` | CLIP pyramid (7 scales 0.05–0.5 of the short side, half-crop stride, averaged on one grid) and DINOv2 (896 px wide) per frame, fp16, cached per tag, resumable. |
| `semantics/radiance_semantics/lift.py` | Blend-weighted average of the teacher maps onto every Gaussian over the training views with refined poses; 32-channel chunks; accumulators on the GPU when ≤ 2.5 GB. |
| `semantics/radiance_semantics/store.py` | The per-Gaussian table (clip.f16, dino.f16, weight.f32, geom.f32, pca_rgb.u8, index.json), atomic swap, order hash. |
| `semantics/radiance_semantics/query.py` | LERF relevancy (T = 10, canonical negatives), voxel connected-component clusters, approach point, gap, hit scoring. |
| `semantics/radiance_semantics/annotations.py` | queries.json (course frame) with the five gate objects. |
| `figs/course_tools.py` | `splat_order()` factored out of `splat` (identical result, tested against the old code) — the one definition of the .splat record order. |
| `ui/deploy/sem1_gate.sh` | The Phase 1 gate. |

```bash
source ~/Radiance/figs/figs_env.sh
python figs/semantic_pipeline.py --scene backroom              # teachers dominate (tens of minutes)
python figs/semantic_query.py --scene backroom "red tool chest"
python figs/semantic_query.py --scene backroom --eval          # after §6
```

## 3c. Phase 2: what was added (Galley backend)

| Path | |
| --- | --- |
| `figs/semantic_worker.py` | Long-lived query server in kitchen, JSON lines on stdin/stdout (`ping`, `query`, `labels`, `unload`). CPU only (`CUDA_VISIBLE_DEVICES=""`). Keeps the CLIP text tower and memory-mapped tables loaded; reloads a table when its `index.json` changes; exits after `--idle` s. Library prints go to stderr, so stdout carries only replies. |
| `ui/backend/galley/semworker.py` | Galley's client: starts the worker through `figs_env.sh` on first use, one request at a time, restarts it after an idle exit or a crash (a crash costs only the request in flight), kills it on a timeout. Log: `<data_dir>/semantic_worker.log`. |
| `ui/backend/galley/semantics.py` | `SemanticRun` → `semantic_pipeline.py` argv (`feat_width` defaults to the profile's `semantic_feat_width`), status (steps for the active run, every table with stale/fresh by checkpoint key), `queries.json` read/write, relevancy cache. |
| `ui/backend/galley/app.py` | `POST /api/jobs/semantics`; `/api/scenes/{scene}/semantics` (status), `…/query`, `…/relevancy/{id}`, `…/{backend}/pca`, `…/labels`, `…/queries` (GET/PUT); `/api/semantics/worker` (+ `/stop`). Listed in `ui/README.md`. |
| `semantics/radiance_semantics/query.py` | `run_query(..., return_relevancy=True)` so the worker sends the heatmap without computing relevancy twice. |
| `ui/machines/*.toml` | `semantic_feat_width` (intellisense08 960, dummy 480), `semantic_worker_idle_s` 600. |
| `ui/deploy/sem2_gate.sh` | The Phase 2 gate. |

Design points:
- **Stale means "built for another checkpoint"**: the table key (run + checkpoint stem + mtime) is the same string as Galley's `.splat` cache key, so a retrain or a promote makes both stale together, and the relevancy/pca bytes of a stale table are never painted on a splat they do not match (the API says `stale` and sends `X-Table-Stale`).
- **No new course endpoint**: `semantic_goal` with the extra fields (`query`, `backend`, `score`, `extent`, `approach`) already round-trips through `PUT /api/configs/courses/{name}` (tested).
- **Archive/Promote wait for semantic jobs** like figs and SV-Net jobs (the job carries the scene).
- In the cloud end-to-end run (50 k rows, stand-in text encoder): cold query 1.4 s, warm 0.19 s. backroom has 532 k rows; Phase 1's CLI measured ~0.72 s warm per query there.

## 3d. Phase 3: what was added (splat editor)

`#/splat/<scene>` (Explorer ▸ Scenes ▸ a scene ▸ Semantics) with the contextual **Semantics** ribbon tab:
Build (features job, Continue, stop the worker) · Query (backend, candidates, standoff, threshold, relative,
negatives) · View (colour / relevancy / PCA, floor, candidates only, pins, camera path, key speed) · Goal
(Send to course, approach keyframe) · Annotate (label, save, Query all).

| Path | |
| --- | --- |
| `ui/frontend/src/splat/format.ts` | Parses the browser `.splat` (32-byte records; course frame (x, −y, −z)); positions, largest scale, opacity, colours. |
| `ui/frontend/src/splat/SplatMesh.tsx` | The splat renderer, vendored from drei 10.7.9's `<Splat>` (same shaders, covariance packing and worker sort) but fed a parsed buffer, with a `colors` prop that rewrites only the colour words and re-uploads that texture. Sorts only when the view changed. |
| `ui/frontend/src/splat/recolor.ts` | Colour modes: rgb, relevancy (heat from the floor up, the rest a dimmed grey), PCA; *candidates only* greys everything outside a box. |
| `ui/frontend/src/splat/pick.ts` | Click → the Gaussian with the largest blend weight T·α along the ray (what the pixel mostly shows). A plain pass over all centres. |
| `ui/frontend/src/splat/load.tsx` | `useSplat(scene)`: export (cached on the host) → download with progress → parse; one parsed copy per URL shared by the course editor and the splat editor. `SplatLayer` = renderer + error boundary. |
| `ui/frontend/src/splat/SplatScene.tsx` | The editor's 3D view: splat, candidate boxes, goal, approach point with the drone's sphere, annotation pins, picked Gaussian. |
| `ui/frontend/src/three/common.tsx` | `Label`, `boxEdges`, `Frame`, `KeyNav` moved out of `course/Scene3D.tsx`, shared by both views. |
| `ui/frontend/src/pages/SplatEditor.tsx` | The page: query bar, Candidates / Features / Annotations tiles, Properties (picked Gaussian + best labels, candidate, query and table), Send to course and Build dialogs. |
| `ui/frontend/src/course/model.ts` | `SemanticGoal` gains `query`, `backend`, `score`, `extent`, `approach`; `withGoalAt` (moving the goal drops `score`); `appendApproach`, `courseToGoal`. |
| `ui/frontend/src/pages/Course.tsx`, `course/Scene3D.tsx` | Splat through the shared loader; goal tile shows the query with *open in splat editor*; the approach point is drawn; the course reloads when the splat editor saved it. |
| `ui/frontend/src/pages/Scene.tsx` | Semantics tile: lift / fmgs state, rows, size, lift time, peak VRAM. |
| `ui/frontend/src/api.ts`, `shell/*`, `main.tsx` | `semApi`; the Semantics tab; route; Explorer entry; `semantics` jobs re-run and filter; 4 icons. Ribbon fix: a contextual tab asked for by a lazily loaded document is no longer reset to Home before the document registers. |
| `ui/frontend/tests/` | `*.test.ts` (`npm test`, Node ≥ 22.6); `compare/` (drei vs SplatMesh pixel diff); `e2e/` (Galley + stand-in tools over a synthetic room, Playwright). Cloud checks; nothing here ships. |
| `ui/deploy/sem3_gate.sh` | The Phase 3 gate. |

**Send to course.** New course: two keyframes at rest — the first camera position (kept inside the
waypoint box) and the approach point facing the object — plus `semantic_goal`. Existing course: the
approach point is appended as the final keyframe (at rest, yaw facing the object, unwrapped to within π
of the previous one; the old last keyframe becomes a pass-through); only the goal changes if the option is
off. The course editor then opens it for Fly.

**Cloud measurements (5 Oct).** Renderer vs drei on 3,000 random anisotropic Gaussians: mean |Δ| 0.18/255,
max 8 (normalised vs raw quantised quaternions), identical coverage. Recolour CPU time (colour build +
colour-word rewrite): 1 M Gaussians 27 ms in node; 60 k in Chromium 3–12 ms; the texture upload happens in
the next frame (software GL in the cloud, so its time there means nothing — read it on the host). Pick:
1 M Gaussians within the 200 ms test budget in node.

**Not in Phase 3:** *Compare* (lift | FMGS side by side) waits for an FMGS table (Phase 4); the command is
there, disabled.

## 3e. Phase 4: what was added (FMGS backend)

Decisions (Suhan, 5 Oct): a **standalone trainer** instead of the planned `ns-train splatfacto-sem`
plugin — the splat is frozen, so training needs only the cameras and the Phase 1 teacher maps, not the
RGB images a nerfstudio datamanager would load, and it shares the lift's refined cameras and gsplat
rendering path exactly (a fair Phase 5 comparison); **faithful FMGS at 480×270** by default (the teacher
grids are only ~71 × 40 CLIP and 64 × 36 DINO cells); the editor's **Compare** view in this phase.

| Path | |
| --- | --- |
| `semantics/radiance_semantics/fmgs/field.py` | `FeatureField`: Instant-NGP hash grid (24 levels, 16 → 512, 2^20, 8 features = 192-d) on centres normalised by the scene's 1st–99th percentile box (+5 %), CLIP 512 and DINO 384 heads (2 × 256 ReLU). Implementation per part, `"<encoding>/<heads>"`: `tcnn` (HashGrid, CutlassMLP) or a PyTorch twin `torch` (same hashing and level resolutions; each level checkpointed under autograd, so 262k points do not keep 2 GB of gathers). `field.pt` records which. |
| `.../fmgs/losses.py` | 0.2 · CLIP Huber (δ 1.25) + 0.8 · DINO L2 + 0.01 · pixel alignment, means over pixels with rendered alpha ≥ 0.5. Pixel alignment (our reading): mean \|cos(clip_p, clip_q) − cos(dino_p, dino_q)\| over sampled pixels and 3 × 3 neighbours at dilation 2, DINO = the fixed teacher map. |
| `.../fmgs/train.py` | The trainer. Per step: one training view (refined pose), the trainable Gaussians in its frustum (the most opaque 40 %, picked once), field → features, gsplat render in 32-channel chunks, **divided by the rendered alpha** (so dropping the untrained 60 % does not darken the maps), losses against the upsampled teachers. Adam 1e-2 → 1e-3 exponential, eps 1e-15 (LERF's hash-field settings). Checkpoints every 1,000 steps (resume on the same settings), TensorBoard in `tb/`, `train.json`. Out-of-memory ladder (variant auto): hash table 2^19 → half the visible Gaussians per step → B-lite (render the 192-d encoding, heads per pixel; labelled as a variant); restarts from step 0, recorded. Gaussian checksum before/after. `python -m radiance_semantics.fmgs.train … --steps 200` is the smoke run (exit 0 = loss fell and Gaussians unchanged). |
| `.../fmgs/diag.py` | tiny-cuda-nn probes (incl. the split grid), each in its own process with `CUDA_LAUNCH_BLOCKING=1`: a matrix of hash-grid and MLP configurations, then the field the trainer will build. `resolve()` is the trainer's `impl auto` (the default): tcnn for each part that passes its probe at 262,144 points, else PyTorch; CPU → torch/torch. `train.json` records the choice and the probe results. |
| `.../fmgs/bake.py` | Field at every Gaussian → unit rows. |
| `.../lift.py` | `blend_weights()`: the lift's denominator pass on its own, so both tables agree on unseen rows. |
| `figs/semantic_pipeline.py` | `--backend fmgs`: steps `fmgs` (train into `semantics/<run>/fmgs_train/`, checkpoint-file SHA before/after) and `bake` (table in `semantics/<run>/fmgs/`, `field.pt` copied in; unseen rows from the lift table when it is for the same checkpoint, else a blend-weight pass). `--fmgs-steps/-width/-variant/-impl/-table`. Backend is no longer sticky in `config.json` (a bare run is the lift). |
| `ui/backend/galley/semantics.py` | `SemanticRun.backend` lift \| fmgs with per-backend step validation and `fmgs_*` options; profile key `semantic_fmgs_width` (480 on both hosts); status lists all seven steps and an fmgs summary per table. |
| `ui/frontend/src/pages/SplatEditor.tsx`, `SplatCompare.tsx`, `splat/SplatScene.tsx` | Build dialog: backend choice and FMGS options. **View ▸ Compare**: the right view runs every query on the other backend with its own colours, candidates and picked labels, can send its own candidate to a course, and follows the left view's camera (`CamLink`). Features tile and scene tile: fmgs variant, fallback, loss, VRAM. |
| `ui/deploy/sem4_gate.sh` | The Phase 4 gate. |

Cloud checks (5 Oct): 60 semantics tests (12 new: losses by hand, hash grid, subset/frustum, faithful and
B-lite training on a synthetic scene whose teacher maps are rendered from known features — loss falls,
Gaussians unchanged, resume, the OOM ladder, bake); the real pipeline `--backend fmgs` on the CPU
splatfacto run (torch field, reference renderer): trained, checkpoint unchanged, baked 50,000 rows, and
both tables answer through the query worker; 113 Galley tests; browser runs 26/26 (Phase 3 regression)
and 12/12 (Phase 4: build fmgs from the editor, Compare with a linked camera, send the FMGS candidate).
Not checkable in the cloud: tiny-cuda-nn, GPU memory and speed — the gate's first two steps.

**Gate run 1 (73e7968) failed** at the tiny-cuda-nn smoke on intellisense08: the HashGrid forward
(24 × 8, 2^20, 200k points) raised `CUDA error: invalid configuration argument` in the kitchen build.
Response: `fmgs/diag.py` (which configurations fail), `impl auto` with a per-part PyTorch fallback, and the
gate's step 2 now runs the diag and fails only if the chosen field does not run.

**Diag on intellisense08** (tinycudann 2.0, CUDA 11.8, sm_75): every hash grid up to 96 output dims runs
(16 × 2, 12 × 8, 24 × 4, 24 × 2, at 2^19 and 2^20); every 24 × 8 = 192-dim grid fails to launch, at any
table size and point count. Both head types run. So the limit is the grid's width, not memory. The PyTorch
encoding works (262k points forward + backward 2.8 s, 4.4 GB) but is ~20× slower than tcnn.
Fix: `FieldConfig.split` — the 24 levels as consecutive tcnn grids of 12 × 8 (96 dims each), concatenated
in level order. Same capacity (24 levels × 8 features, 2^20 entries per level) and the same ladder except
that the second grid's base resolution is an integer (tcnn's `base_resolution` is): levels 16 → 84 and
98 → 512 instead of one ladder 16 → 512 (every level within 1 %). The PyTorch twin computes the same split
grid. `resolve()` tries the configured grid, then split 2, 3, 4, 6, then PyTorch; the choice (split in
`field.pt`'s cfg and `train.json`) is recorded and is a reported deviation from FMGS.

**Gate run 2 (70d2178, 5 Oct 21:55) failed** in the smoke run and in the queue (job 21):
`tiny-cuda-nn/gpu_memory.h:563 cuMemCreate(...) failed: CUDA_ERROR_OUT_OF_MEMORY` in tcnn's backward.
Diagnosed on intellisense08 on 6 Oct (Claude Code on the host) with a one-step profile at 480 × 270, split 2,
2^20, over the views with the most trainable Gaussians in frustum (of 212,944 trainable: median 66,563 per
view, p90 120,550, max 140,374):

| Stage (worst view, 140k Gaussians) | PyTorch live | Device in use |
| --- | --- | --- |
| field + Adam state, persistent (2^20) | 2.2 GB | |
| + teachers upsampled, field forward, 28 render chunks, losses | 5.9 GB peak | 7.3–7.9 GB |
| tcnn backward needs its own `cuMemCreate` | | **OOM** |
| after `torch.cuda.empty_cache()` | 2.6 GB | 4.0 GB |

So the live tensors fit; what failed was the split between two allocators. PyTorch's caching allocator kept
1–3 GB of free but fragmented blocks reserved, which tiny-cuda-nn's own arena cannot use. Without
expandable segments even a 2^19 table failed on its first step. On top of that, the OOM ladder in `train()`
caught only `torch.cuda.OutOfMemoryError`, and tcnn raises a plain `RuntimeError`, so the ladder never ran.

Fixes (7344e7a):
- `train()` switches PyTorch's allocator to **expandable segments**.
- tcnn's `RuntimeError` counts as out of memory (`is_oom`). A step that runs out is **retried once** with
  the cache emptied and the same random state. A second failure goes down the ladder (which now works for
  tcnn's error too; seen in a debug run).
- Shorter tensor lifetimes: the fp32 head outputs and the un-normalised render are dropped once used
  (−1 GB at 140k). The losses no longer keep full-map products for backward: `masked_mean` sums the
  channels first, and pixel alignment normalises only the sampled pixels (same values and gradients to
  1e-14, checked on CPU and GPU).

**Then the loss went NaN at step 11.** The default 2^20 config fits once the OOM is fixed, and that exposed a
second, older bug. tiny-cuda-nn gets the gradient of its fp16 outputs already cast to fp16; its own ×128
loss scale comes after the cast. The CLIP Huber term is ~4 orders below the DINO term (0.0008 vs 4–5), so
its gradients (~1e-8) underflowed: only 1–2 % of the CLIP-output gradient was nonzero, and the CLIP head
hardly learned (CLIP loss flat at 0.0008). Pixel alignment then normalised those ~0 CLIP vectors. The
gradient of x/‖x‖ is ~1/‖x‖, which made per-Gaussian gradients of 2.25e4, and ×128 overflowed fp16 in the
CLIP head's backward (`torch.autograd.detect_anomaly` points at tcnn's `_module_functionBackward`).
Fixes (same commit):
- **Dynamic loss scaling** (`torch.cuda.amp.GradScaler`, initial 2^10, growth every 200 steps) whenever a
  field part is tcnn. Adam's update does not depend on the scale. Steps whose gradients overflow are
  skipped and counted (`overflow_skipped_steps` and `loss_scale` in `train.json`).
- Pixel alignment normalises the CLIP vectors with a **floor of 1e-3 on the norm**. The teacher vectors
  have norm 1, so this only matters while the render is still ~0. A numerical guard, not a change to the
  term; recorded here as part of our reading of it.

Smoke after the fixes (200 steps, backroom, default config, no fallback): loss 3.43 → 2.70, CLIP 0.0020 →
0.0001, 2.2 it/s, PyTorch peak 5.5 GB, device 7.95 GB including the desktop's 0.4 GB (with expandable
segments PyTorch keeps its high-water mark reserved), loss scale 2048, 0 skipped steps, 0 retries, Gaussian
checksum unchanged. The semantics tests ran on the host for the first time: 68 passed on CPU (pytest from
a scratch `--target` directory on `PYTHONPATH`, nothing added to kitchen).

## 4. Decisions and findings (Phase 0)

- **OpenCLIP is pinned at 2.24.0.** 3.x requires `timm>=1.0.17`; nerfstudio 1.1.4 pins `timm==0.6.7`. 2.24 imports timm only optionally and needs just ftfy, regex, tqdm and huggingface_hub. Verified: under the constraints file, asking for 3.3.0 is refused and nothing moves.
- **huggingface_hub < 1.0.** 1.x replaced requests with httpx; open_clip 2.24 was written against 0.x (0.36.2 installs cleanly).
- **The constraints file is built from package metadata, not `pip freeze`.** `pip freeze` writes conda-installed packages as `name @ file://…`, which cannot constrain anything — numpy among them in kitchen. While setting up the cloud test env, one unconstrained dependency pulled numpy 2.2 and torch 2.1.2 broke at import ("_ARRAY_API not found"): the exact failure this prevents.
- **splatfacto renders the raw pose in eval mode.** The SO3xR3 correction is applied only while training (`get_outputs: if self.training`). `cameras.optimized_c2w` applies `camera_optimizer.apply_to_camera` explicitly; the lift must use it.
- **gsplat 1.0.0: forward ≤ 512 channels, backward ≤ 32.** The forward kernel takes 1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512 channels (others padded up); the backward kernel only 1–4, 8, 16, 32. The first gate died with `RuntimeError: Unsupported number of channels: 64` in `rasterize_to_pixels_bwd`. `render_features` now splits features that require grad into 32-channel chunks; rendering without grad (baking, visualisation) still goes in one call. Consequence: a lift is 16 + 12 + 1 = 29 passes per image; FMGS training renders 28 chunks per step (Phase 4 note).
- **`open-clip-torch 2.24.0 requires sentencepiece` (pip warning) is expected.** sentencepiece is only for Hugging Face-tokenizer models; ViT-B-16 uses open_clip's own tokenizer.
- **DINOv2 code is frozen at fetch time.** The first fetch caches the `facebookresearch/dinov2` hub checkout; later loads use it with `source="local"`, never re-pulling main.
- **pipeline loading needs cwd = `gsplats/workspace`** (ns-train ran there; config.yml paths are relative). `cameras.in_workspace` handles it, and `load_pipeline` forces `cache_images=cpu` to keep VRAM for rendering.

Verified in the cloud (no GPU): 26 tests, against torch 2.1.2 (CPU), gsplat 1.0.0's own projection code, nerfstudio 1.1.4 and open_clip 2.24.0 — our view matrix equals splatfacto's `get_viewmat`, `optimized_c2w` equals nerfstudio's `CameraOptimizer` correction, the probe's identities hold on a dense reference renderer and fail on a deliberately non-linear one. `load_pipeline` was run end to end on a tiny CPU-built splatfacto run in the FiGS layout (checkpoint pose corrections recovered exactly, cwd restored). `install_semantics.sh` was dry-run against a Python 3.10 env. Not verifiable in the cloud: anything on CUDA (gsplat's rasterizer, timings) and the weight downloads.

## 4b. Decisions (Phase 1)

- **Teachers for all 300 frames, lift over the 270 training views.** Frames are keyed by file stem; the 30 held-out frames' features are there for later evaluation.
- **"Unseen" means weight exactly 0** everywhere (lift, table, query). The first end-to-end run counted 10,741 seen Gaussians in the lift and 11,592 in the table: weights in (0, 1e-8] had zeroed features but positive weight. Fixed and tested.
- **Selection score = (relevancy − threshold) × opacity**, not × volume: weighting by volume would favour walls and floor.
- **Flat captures:** when the cameras span less than 2 × margin on an axis (usually height — the phone held at one height), the waypoint box falls back to the cameras' own range on that axis instead of becoming empty, so the approach altitude stays where the camera flew.
- **Hit rule for the gate:** the top candidate's box grown by 0.3 m contains the annotation, or its centroid is within 0.75 m.
- **Probe finite-difference tolerance 5e-3** (others stay 2e-3): single-entry differences carry fp32 atomic noise (1.7e-3 measured).

## 5. Measured on the hosts

To fill from `~/sem0_gate.log` and `SousVide/runs/semantics_p0_*.json`.

First gate, intellisense08 (RTX 2080 8 GB, driver 535), 5 Oct 09:22–09:24, repo d0faa98:

| Check | Result |
| --- | --- |
| install_semantics.sh | PASS. 280 packages frozen; added open_clip_torch 2.24.0 and ftfy 6.3.1 (regex, huggingface_hub 0.36.2, tqdm already present); torch 2.1.2, torchvision 0.16.2, numpy 1.26.4, timm 0.6.7, gsplat 1.0.0, nerfstudio 1.1.4, tinycudann 2.0 unchanged. Weights fetched in 75 s; DINOv2 hub code frozen at that fetch. |
| CLIP + DINOv2 smoke | PASS, peak allocated 602 MiB |
| gsplat N-channel probe | FAIL: backward kernel rejects 64 channels (fixed since; re-run) |
| Camera check, backroom 2026-09-26_190524 | PASS. 532,361 Gaussians, 270 training cameras. Refined-pose PSNR 31.68 dB vs raw 27.46 dB (+4.22 dB; every one of 10 views better, +3.3 to +7.0 dB). Corrections: translation mean 4.1 mm (max 39.0 mm), rotation mean 0.108° (max 1.99°). Held-out PSNR 27.06 dB — rendered with raw poses (eval cameras get no correction), so it understates the model like the raw train figure does. |

The camera result settles the design point: features lifted with transforms.json poses would be projected through cameras that render ~4 dB worse — up to 39 mm and 2° off. The lift uses the refined poses.

Second gate, intellisense08, 5 Oct 09:47–09:48 — **all five checks PASS** (records:
`SousVide/runs/semantics_p0_probe_{synthetic,backroom}_2026-10-05_0947.json`,
`semantics_p0_cameras_backroom_2026-10-05_0948.json`). Install re-run changed nothing (weights cached, 4 s);
camera check identical to the first run.

gsplat probe, 32 channels, one forward + backward (lift estimate = 29 passes × 300 transforms.json frames):

| Scene | Resolution | Contributing Gaussians | fwd + bwd | Peak allocated / device | Lift estimate | Worst identity error |
| --- | --- | --- | --- | --- | --- | --- |
| backroom (532,361) | 480×270 | 50,412 (9%) | 8 ms | 242 / 1893 MiB | 1.1 min | finite diff 1.9e-4 |
| backroom (532,361) | 960×540 | 54,086 (10%) | 14 ms | 323 / 2153 MiB | 2.0 min | finite diff 7.5e-4 |
| synthetic (1.5 M) | 480×270 | 3,898 (0.3%) | 22 ms | 633 / 4197 MiB | 3.3 min | finite diff 1.7e-3 |
| synthetic (1.5 M) | 960×540 | 3,917 (0.3%) | 51 ms | 764 / 4565 MiB | 7.5 min | finite diff 1.5e-3 |

Reading it:
- The lift itself is cheap: ~2 min for backroom at 960×540, ~2.2 GB on the device. Teacher extraction (the CLIP pyramid) will dominate Phase 1's time, not the lift.
- The synthetic scene is dense and opaque (mean alpha 1.00), so only the front ~0.3% of Gaussians get any weight; "visible" in the probe means *contributing*, and the warning there is about occlusion, not field of view. Its numbers bound cost for a 1.5 M splat; backroom's are the ones to plan with.
- Chunked gradients (64 channels with grad through two 32-channel calls) match unchunked ones to ≤ 1.1e-6.
- The synthetic finite-difference error (1.7e-3) is close to the shared 2e-3 tolerance — fp32 atomic accumulation on single small gradients, not a bug (linearity over all Gaussians is 4e-5–4e-4). Phase 1 gives that check its own tolerance (5e-3) so it cannot flake.

## 6. Phase 1 gate: annotations

The five objects, chosen 5 Oct from the Phase 0 image strips (`D:\Projects\FYP\semantics_p0\p0_cameras`):
red tool chest, shop vacuum, green foam mats, garden cart, whiteboard. For each: Galley → course editor on
backroom → Show ▸ Splat → place the Goal marker on the object → read its position (course frame), then on
intellisense08:

```bash
source ~/Radiance/figs/figs_env.sh
python -m radiance_semantics.annotations --scene backroom init
python -m radiance_semantics.annotations --scene backroom set "red tool chest" X Y Z    # once per object
python -m radiance_semantics.annotations --scene backroom list
tmux new -d -s sem1 'bash ~/Radiance/Radiance-Environment-Setup/ui/deploy/sem1_gate.sh > ~/sem1_gate.log 2>&1'
```

The gate can run before the annotations: the pipeline completes and the gate reports PENDING; re-run with
`SKIP_PULL=1` once they are set (finished steps are skipped).

## 7. Phase 1, first gate (intellisense08, 5 Oct 10:57–11:32, fc7aed2)

| Step | Time | Peak VRAM (device) | Result |
| --- | --- | --- | --- |
| cameras | 12 s | 1.3 GB | refined 30.64 dB vs raw 25.34 dB (+5.30, 6 views) |
| teachers | 31 min 29 s | 5.6 GB | 300 frames × 3,529 CLIP crops (7 scales), 6.3 s/frame, 1,338 MB |
| lift | 3 min 11 s | **7.6 GB** | 531,951 of 532,361 Gaussians seen, 7,830 render passes |
| export | 10 s | — | 532,361 rows, .splat order 22cd5cc9509bc6e5, 924 MB |

Queries (fixed threshold 0.55; CLIP text tower cold start 5.7 s, then ~0.75 s per query):

| Object | Result | Top candidate | Reading |
| --- | --- | --- | --- |
| shop vacuum | HIT 0.035 m | 0.34 × 0.56 × 0.53 m | clean |
| garden cart | HIT 0.22 m | only 344 Gaussians ≥ 0.55 (max 0.63) | weak but right |
| green foam mats | HIT 0.34 m, ambiguous | box 2.7 m long | runner-up = black rubber floor mats (flat, z ≈ 0) |
| red tool chest | MISS 1.30 m | score 1047 vs 8.8; 1.7 × 0.9 × 1.6 m at 1.0 m height, y = 2.82 | annotation at y = 1.53 is at the edge of where the camera walked — likely a depth error when placing it; **to verify** |
| whiteboard | MISS, right object at rank 2 | 3.2 × 10 m at 2.9 m height; 75,596 Gaussians ≥ 0.55 | every white flat surface (ceiling, walls) passes a fixed 0.55, and connected walls merge |

Changes after this gate:
- **Relative threshold** (query.py): τ = 0.55 + 0.5 · (peak − 0.55), peak = mean of the top 100 relevancies; candidates with a box diagonal > 4 m are flagged LARGE; the CLI prints the relevancy distribution and τ. `--rel-alpha 0` restores the fixed threshold. Tested on a synthetic wall (rel 0.6) vs object (rel 0.8).
- **Per-chunk upsampling in the lift**: the full 512-channel CLIP map at 960×540 (~1 GB float32) was upsampled at once; now only the 32 channels being rendered. Same numbers, lower peak — no need to re-run the lift.
- **Method note:** the five gate queries were used to choose these changes, so they are now a development set. Phase 5's comparison uses a separate, frozen set of ≥ 15 queries per scene annotated before any results are seen.

## 8. Phase 1, second gate (intellisense08, 5 Oct 16:12) — PASSED, 5 of 5

Pipeline steps were cached; only the queries re-ran (8.4 s, CLIP text cold start 5.5 s, then ~0.72 s per
query). Annotations corrected by Suhan after checking in the splat: red tool chest (-0.366, 2.6, -0.931),
whiteboard (-1.8, -8.37, -1.233). The chest correction was checked against the object itself.

| Object | Error | τ (peak) | Selected | Top box (m) | Next best score | Approach gap |
| --- | --- | --- | --- | --- | --- | --- |
| red tool chest | 0.346 m | 0.669 (0.789) | 7,326 | 1.23 × 0.61 × 0.86 | only candidate | +0.40 ok |
| shop vacuum | 0.015 m | 0.589 (0.628) | 1,112 | 0.23 × 0.29 × 0.35 | 0.12 vs 17.4 | +0.20 ok |
| green foam mats | 0.209 m | 0.634 (0.719) | 1,976 | 0.68 × 0.81 × 0.52 | 2.4 vs 41.6 | −0.12 TOO CLOSE |
| garden cart | 0.218 m | 0.570 (0.590) | 131 | 0.07 × 0.24 × 0.11 | 0.33 vs 1.55 | +0.20 ok |
| whiteboard | 0.379 m | 0.623 (0.696) | 1,224 | 0.88 × 1.19 × 0.89 | 0.74 vs 28.9 | +0.26 ok |

What changed between the runs: the relative threshold cut the whiteboard query from 75,596 selected
Gaussians (10 m wall/ceiling clusters) to 1,224 and put the board first; every query is now unambiguous
(runner-up ≤ 6% of the top score; mats were ambiguous before). Mean error 0.23 m, max 0.38 m.

Notes for later phases:
- **Garden cart is weak**: peak relevancy 0.59, only 131 Gaussians, a 7 × 24 × 11 cm cluster — a small part
  of the cart, not the whole object. Right place, fragile. Candidate for the DINO-assisted cluster growth
  (L-CD variant, Phase 5) and a natural first test for the FMGS backend.
- **Approach points** come out at the camera height (z ≈ −0.97, the flat-capture fallback) and the
  mats' one is too close to clutter (gap −0.12 m). Phase 6's feasibility loop (try other directions
  around the object) is the fix; nothing to change in Phase 1.
- The five queries are a development set now (they shaped the threshold). Phase 5 uses a separate frozen
  set of ≥ 15 queries per scene, annotated before results are seen.

## 9. Phase 2 gate (intellisense08, 5 Oct) — PASSED

First run (6a1cb86): the API checks ran against the restarted Galley and called it the same way the splat editor will. All passed:

| Check | Result |
| --- | --- |
| Status | Fresh lift table for the active run; the semantics job had every step cached and succeeded in seconds. |
| Cold query (worker stopped first) | 5.9 s, mostly CLIP text tower load plus mapping the 924 MB table. |
| Warm queries (5 annotated) | 716–754 ms each, mean 737 ms (need < 1 s); **5 of 5 hit**, same as the Phase 1 gate. |
| Relevancy / pca bytes | 532,361 = rows; pca 3 × rows. |
| Labels, worker | Labels for row 0 returned; worker running CPU-only, idle exit after 600 s (seen in `semantic_worker.log`). |
| `.splat` records | `n_written` = table rows, so the heatmap bytes line up with the splat. |

Backend tests: 106 passed and 1 failed, `test_worker_errors_map_to_http`. The test sent
`/api/scenes/../semantics/query`, and httpx normalises that to `/api/semantics/query`. With a built
frontend (`ui/frontend/dist`, present on the host but not in the cloud copy), that path falls through to
the static mount, which answers POST with 405 instead of 404. The fix is in the test, not the API:
it now sends a scene name the route rejects (`bad.name` → 400). The suite was re-checked with and
without a `dist` directory.

Second run (5 Oct 17:24, with the test fix): **PASSED**, backend tests and API checks.

| Query | Warm | Error | Approach (course frame) | Gap |
| --- | --- | --- | --- | --- |
| red tool chest | 737 ms | 0.346 m | (−0.630, 1.111, −1.109) | +0.40 |
| shop vacuum | 730 ms | 0.015 m | (−1.081, −5.628, −0.973) | +0.20 |
| green foam mats | 717 ms | 0.209 m | (−0.171, −5.060, −0.973) | −0.12 |
| garden cart | 721 ms | 0.218 m | (−1.108, −4.910, −0.973) | +0.20 |
| whiteboard | 789 ms | 0.379 m | (−1.108, −7.014, −1.401) | +0.26 |

Cold query 5.8 s (worker 5.47 s); warm max 789 ms, mean 739 ms. Errors are identical to the Phase 1 CLI
gate (§8), so going through Galley and the worker changes nothing in the results. Relevancy max byte 204
(0.80); labels for row 0: floor 0.255, wall 0.218, ceiling 0.217. Worker restarts 0. `.splat` records =
table rows = 532,361.

## 10. Phase 3 gate (intellisense08, 5 Oct, 4e4a5a5) — PASSED

| Check | Result |
| --- | --- |
| Backend tests | 107 passed, 1 skipped (the built-frontend test now runs) |
| `.splat` vs table | 532,361 records, 16.2 MB = 32 × rows: record i is table row i |
| Query “red tool chest” | 1 candidate, 6.3 s (first query after the restart: CLIP load), τ 0.669, 7,384 Gaussians lit; relevancy bytes = rows |
| Top candidate | centroid (−0.599, 2.783, −1.109), 0.35 m from the annotation (same as Phase 1) · approach (−0.63, 1.111, −1.109), gap 0.40 m |
| Course `sem_gate_red_tool_chest` | built exactly as Send to course does for a new course; final keyframe = approach point, yaw 1.552 facing the chest |
| Flight (job 18) | succeeded in 20 s · course: 2 keyframes, 0 outside · tracking mean 0.003 / max 0.008 m · 33 frames · pixel std 47.9 · no dark frames |

In the browser (Suhan's screenshots): “tool box” resolves to the red tool chest (5,297 Gaussians, score
114.9, gap 0.45 m) — a paraphrase, not the annotated phrase; worker 729 ms, 823 ms end to end; **recoloured
in 20 ms + 71 ms for the next frame at 532,361 Gaussians** (gate: about 2 s at 1 M), so the vendored-renderer
route meets the budget with room to spare.

Notes:
- The new-course path is short here: the first camera position, clamped into the waypoint box, is only
  0.2 m from the chest's approach point, so this flight proves the hand-off (goal, final keyframe, yaw,
  through course/simulate/validate/record) more than it exercises flying. Sending to an existing course (the
  approach appended to a loop) gives a real flight; Phase 6's feasibility loop chooses better starts.
- Fixed after the gate (UI text only): the Candidates tile read `margin` as the runner-up's share of the top
  score. `query.py` defines it as (top − runner-up) / top, 1.0 with a single cluster, ambiguous below 0.25, so a
  lone candidate showed "runner-up at 100%". It now says "only one cluster" and shows the runner-up as
  (1 − margin). The cloud stand-in worker had the same misreading, which is why the E2E run missed it.
  The redundant "goal" label (it overlapped the annotation pin) is gone.

**Browser half (5 Oct 19:21) — PASSED.** Whiteboard queried and sent from the splat editor, then flown from
the course editor (job 20), checked with `sem3_gate.sh --check sem_whiteboard`:

| Check | Result |
| --- | --- |
| `semantic_goal` | “whiteboard” · lift · score 28.87 · approach (−1.108, −7.014, −1.401) |
| Final keyframe | the approach point, yaw −2.203 facing the board |
| Course | 3 keyframes (approach appended), 0 outside the captured volume |
| Flight | succeeded · 70 frames at 20 Hz (3.5 s) · tracking mean 0.015 / max 0.073 m · pixel std 47.3 · no dark frames |

With the automated half and the browser recolour figure above, every Phase 3 gate item is met:
query → pick → Send to course → Save and fly passes course, simulate and validate and ends at the approach
point, and recolouring is far under the 2 s budget (no need for further loader work).

## 11. Phase 4 gate, run 3 (intellisense08, 6 Oct 12:55–13:31, 7344e7a) — PASSED

Run by Claude Code on the host (`SKIP_PULL=1 ui/deploy/sem4_gate.sh`, tmux). Log: `~/sem4_gate.log`; run 2's
log is kept as `~/Radiance/sem4_gate_run2.log`. The fixes are in §3e.

| Check | Result |
| --- | --- |
| Galley backend tests | 113 passed, 1 skipped |
| Semantics tests | *skipped by the gate* (pytest was not in kitchen yet). Run by hand before the gate: 68 passed on CPU. pytest was added to kitchen after the gate (6 Oct), so later gates run them |
| Field probes | 24 × 8 grid still fails to launch on sm_75; impl auto → tcnn/tcnn, split 2 (285 ms, 4.7 GB at 262k points) |
| Smoke, 200 steps | loss 3.42 → 2.70, Gaussians unchanged, 91 s |
| Full run (Galley job 22) | succeeded in 32.0 min; **4,200 steps in 31.4 min (2.23 it/s)**, loss 3.51 → 1.60 |
| Config | **default, no fallback**: 2^20 table, faithful (28 chunks), 480 × 270, 113.5 M parameters, 212,944 trainable Gaussians |
| Peak VRAM | **5,480 MiB PyTorch / 7,954 MiB device** (incl. ~0.4 GB desktop and PyTorch's reserved high-water mark) < 8,192 |
| fp16 | final loss scale 2048; 15 of 4,200 steps skipped on overflow (GradScaler growth probes every 200 steps); 0 out-of-memory retries |
| Gaussians | checksum d03b7b5bac0bd434 → d03b7b5bac0bd434; checkpoint file SHA 581ff4a1e53bb8e7 → 581ff4a1e53bb8e7 |
| Table | fresh, 532,361 rows = `.splat` records, 1,356.5 MB |

Development queries (the five Phase 1 annotations; they shaped the lift's threshold, so this is a first look,
not the Phase 5 result):

| Query | Lift | FMGS |
| --- | --- | --- |
| red tool chest | HIT 0.35 m, 802 ms | HIT 0.48 m, 791 ms |
| shop vacuum | HIT 0.01 m, 742 ms | HIT 0.10 m, 752 ms |
| green foam mats | HIT 0.21 m, 723 ms | HIT 0.18 m, 775 ms |
| garden cart | HIT 0.22 m, 738 ms | **MISS**, 730 ms |
| whiteboard | HIT 0.38 m, 731 ms | HIT 0.32 m, 813 ms |

Notes:
- The CLIP loss term flattens at ~1e-4 by step ~250 while DINO keeps falling (4.39 → ~2.0). The CLIP Huber
  term is tiny at this weighting (unit-length 512-d teacher vectors), so DINO drives most of the training.
  That fits FMGS's 0.2 / 0.8 weights, but it is worth checking in Phase 5 whether the CLIP channel of the
  FMGS table is as sharp as the lift's (the garden cart miss is a place to start). Not tuned here: the dev
  queries must not shape FMGS's settings.
- Not checked yet: View ▸ Compare in the browser (lift | FMGS) on the new table.


## 12. Phase 5: decisions and progress (6 Oct, in progress)

**Decisions (Suhan, 6 Oct):**
- Second scene: GTN_lab_v1, diagnosed first rather than recaptured (below).
- **L-CD** = lift table + DINO at query time: relevancy diffused over a spatial 16-NN graph whose edges are the
  clipped DINO cosine (α 0.5, 2 iterations), and a candidate split in two where its DINO rows form two groups
  (spherical 2-means, mean directions with cosine < 0.5, each ≥ 15 Gaussians). No retraining.
- **F-C** = FMGS with the DINO loss **and** pixel alignment off (w_dino = w_pa = 0), so F-C vs F-CD isolates
  everything DINO contributes. `semantic_pipeline.py --backend fmgs_c` (steps `fmgs_c`, `bake_c`; table
  `semantics/<run>/fmgs_c/`, no DINO rows; only the 16 CLIP chunks are rendered).
- **Query sets**: drafted and placed by Claude from the training photos (Suhan reviews). The five Phase 1 queries
  stay out (development set).

**GTN_lab_v1 is metric.** Its run record looked wrong (camera path 1,309 m, splat bounds ±168 m). Checked on the
41 frames where marker 0 is the only marker: splat distance / marker (PnP) distance over 733 camera pairs has
median **1.003** (IQR 0.988–1.015). The scale is right; **3 of 600 cameras** (frames 292, 297, 538) were registered
100–219 m away by SfM. Without them the camera volume is 11.3 × 8.4 × 1.9 m. `query.pose_inliers` (a camera
> 4 × the p90 distance from the median camera) now drops such cameras from the query's camera box and approach
directions and from the training views of lift / FMGS / blend weights (dea2e41). backroom and flightroom lose
none. The GTN splat itself is weaker: training views render at 18.1 dB PSNR (backroom 31.7 dB) — HDR/HLG footage
without tone mapping, many washed-out frames.

**Annotating from photos (`annotations.py locate`).** Pick the object's pixel in a training photo; the SfM sparse
points projecting within 40 px give the nearest depth cluster (20th-percentile depth ± 0.25 m), which is
unprojected through that frame's pose (CPU only, no semantic features involved). Validated against Suhan's dev
annotations: shop vacuum 0.09 m, garden cart 0.37 m, red tool chest 0.42 m (one pick lands on the visible face;
picks from 2+ sides are averaged). Each GTN point is also reprojected into other photos to check it lands on
the object: thin panels (banners) and far walls leak to the background there, so those objects wait for
splat-depth picks (dense) once the GPU is free.

Draft sets (`semantics/queries.json`, set `phase5`; frozen copies go into the repo when complete):
- backroom, 16: recycling bin + "blue trash can" (synonym, one instance seen from 4 sides); office chair +
  "swivel chair" (3 instances); grandfather clock + "clock"; children's road play mat; camera tripod; purple foam
  mat; white bucket; glass door cabinet; hose reel (ceiling); moving box; negatives bicycle, sofa, ceiling fan.
  Dropped as unreliable ground truth: window (no SfM points on glass), stools and a red panel (depth leaks).
- GTN_lab_v1, 9 so far: television + "wall-mounted screen", GTN logo, green bean bag, round table, flower
  planter (2 instances so far); negatives red tool chest, shop vacuum (backroom objects), bicycle. To place:
  ceiling fans, air conditioner, lectern, backpack, the Success / Visualize / MindSET banners, wall mural.

**Evaluator (`radiance_semantics/evaluate.py`, 8bb8b87).** Per variant and query: top candidate vs every annotated
instance (hit by the gate rule on any instance; error to the nearest), failures sorted into no candidate / bad
position (missed, top centroid ≤ 1.5 m from an instance) / wrong object. Negatives: false-positive rate at the
fixed floor (any candidate) and, because the relative threshold always keeps the best match, a threshold-free
AUROC of peak relevancy, positives vs negatives. Build time, VRAM and table size from the table's index;
`--report DIR` writes `variants.csv` and `variants.tex`. 77 semantics tests pass.

Check on the dev set (not the evaluation): L-C reproduces the Phase 1 gate exactly (5/5, same errors); L-CD 5/5,
+90 ms per query, 10 s once per table for the DINO graph. The lifted DINO rows of neighbouring Gaussians are
very alike (mean edge weight 0.945), so diffusion has little contrast to work with — a finding to report, not
a setting to tune.

GPU queue (one job at a time): GTN_lab_v1 lift (job 23, running) → splat-depth picks for GTN → backroom F-C →
GTN F-CD → GTN F-C → evaluate both scenes → report.

**GTN_lab_v1 is folded; second scene is flightroom (Suhan, 6 Oct 16:20).** GTN_lab_v1's lift was built (job 23:
537 of 540 views after the 3 outliers, 714,736 of 714,979 Gaussians seen, peak 3.8 GB, 70 min), but its
geometry is not one consistent room: 395 of 600 cameras face within ±45° of +x (backroom and flightroom spread
over all directions), photos of the slatted TV wall and of the mural wall (each with a GTN logo) register onto
the same wall, the banner row in front of the mural projects onto the TV wall in photos where nothing stands
there, and the splat's own depth is full of floaters (picks at 0.4–0.5 m depth; the same logo 1 m apart from two
views). Most likely SfM fused the two walls (a "doppelganger" failure on repeated structure). Annotating and
scoring a folded room would be weak evidence, so Phase 5 uses **flightroom** (Stanford's sample: mocap poses,
metric without SfM, 499 views in every direction; jobs 25–27 build lift, F-CD, F-C). GTN_lab_v1's workspace,
model and tables were deleted on 6 Oct at Suhan's request (the source video
`~/Radiance/video_captures/GTN_lab_v1.MOV` is kept), together with the failed `intellisense_v1` capture (no ArUco
marker in the footage) and the empty `backroom1` run. Our own second capture remains open: the intellisense lab footage
(Suhan's Drive, 29 Jul) could be added through Galley's New capture as a third scene.

Galley accepts `backend: fmgs_c` (steps fmgs_c / bake_c) since this change; backend tests 114 passed.

flightroom annotation: sparse-point picks are consistent for objects on solid supports (round table + red cup
+ water bottle + floor lamp + water jug within 0.7 m; MSL poster and garden cart from two views within 0.15 m)
but leak to the background on thin ones (monitor, tripods, armchair, ladders), so those wait for splat-depth
picks after the GPU queue (flightroom's mocap-posed splat should not have GTN's floaters).

**Power cuts, 6 Oct 17:47 and ~18:14** (lightning, per Suhan). The host lost power twice: during flightroom
F-CD (job 26, step ~3950 of 4200) and during flightroom F-C (job 29, after step 3000). Galley marks the running
and queued jobs interrupted on restart; no training was lost, because FMGS checkpoints every 1,000 steps and a
re-queued job resumes from the latest one on the same settings (job 28 resumed from step 3000 and finished;
F-C was re-queued the same way).

## 13. Phase 5 results (intellisense08, 6 Oct 18:56–19:20; query sets frozen in f38225b before any run)

Four variants × two scenes, the frozen `phase5` sets (backroom 13 positive + 3 negative; flightroom 16 + 3),
query settings unchanged from Phase 1 (never tuned on these sets). Table: `docs/phase5_results/variants.csv` and
`variants.tex` (for `fyp_report.tex`); per-query records in `semantics/<run>/eval/<variant>.json` on the host.

| Scene | Variant | Top-1 hit | Err. median / p90 (m) | Ambig. | Feasible | Neg. FP | Neg. AUROC | Build (min) | VRAM (GB) | Table (MB) | Query (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| backroom | L-C | **8/13 (0.62)** | 0.19 / 3.70 | 0.08 | 0.88 | 1/3 | 0.85 | 3.0 | 7.4 | 924 | 720–890 |
| backroom | L-CD | **8/13 (0.62)** | 0.19 / 3.91 | 0.00 | 0.75 | 1/3 | 0.85 | 3.0 | 7.4 | 924 | 790 |
| backroom | F-C | 6/13 (0.46) | 0.32 / 2.06 | 0.00 | 0.83 | 1/3 | 0.80 | 13.9 | 5.8 | 967 | 737 |
| backroom | F-CD | 7/13 (0.54) | 0.20 / 1.90 | 0.00 | 0.71 | 1/3 | 0.80 | 31.4 | 7.8 | 1357 | 742 |
| flightroom | L-C | **10/16 (0.63)** | 0.22 / 0.75 | 0.06 | 0.80 | 1/3 | 0.90 | 4.4 | 2.4 | 659 | 537 |
| flightroom | L-CD | **10/16 (0.63)** | 0.21 / 0.76 | 0.06 | 0.90 | 0/3 | 0.90 | 4.4 | 2.4 | 659 | 587 |
| flightroom | F-C | 8/16 (0.50) | **0.11** / 3.58 | 0.00 | 0.75 | 0/3 | 0.81 | 11.5 | 5.1 | 814 | 538 |
| flightroom | F-CD | 4/16 (0.25) | 0.18 / 0.56 | 0.00 | 1.00 | 0/3 | **0.96** | 25.2 | 7.5 | 1092 | 546 |

Build = the backend's own step; the CLIP + DINOv2 teachers are shared by all four variants and cost more than
any of them (backroom 31.5 min, 300 frames; flightroom ≈ 50 min, 499 frames). Error = top candidate to the
nearest annotated instance, over queries that returned a candidate. Feasible = hits whose approach point has
≥ 0.15 m clearance. Flightroom's two FMGS runs resumed from step 3000 after the power cuts; build time is
steps ÷ it/s (eval fix in this commit).

Failures (positives; no candidate / wrong object / bad position):
- backroom: lift 2 / 3 / 0 (no candidate: swivel chair, camera tripod; wrong: purple foam mat, white bucket,
  glass door cabinet); F-C 2 / 2 / 3; F-CD 5 / 1 / 0.
- flightroom: lift 4 / 1 / 1 (no candidate: armchair, upholstered chair, keyboard, floor lamp — peak relevancy
  below the 0.55 floor in every variant; wrong: drone gate; bad position: water jug 0.76 m); F-C 4 / 4 / 0;
  F-CD **12** / 0 / 0.

**Findings (research question 2):**
- **Accuracy.** The training-free lift localises best on both scenes (0.62 and 0.63 top-1), with ~0.2 m median
  error. FMGS on CLIP alone (F-C) finds fewer objects (0.46, 0.50) but localises the ones it finds most
  tightly (0.11 m median on flightroom). FMGS with its paper weights (F-CD) is worst on flightroom (0.25).
- **Why F-CD fails: its CLIP channel is spatially fragmented.** For "red cup" on flightroom, F-CD's Gaussians
  above τ form 61 clusters of ≤ 3 (none reaches the 15-Gaussian minimum), where F-C forms one of 288 and the
  lift one of 379. With unit-norm 512-d CLIP teachers the 0.2-weighted CLIP Huber term is ~4 orders below the
  0.8-weighted DINO L2 (Phase 4: 1e-4 vs ~2), so the shared hash grid is shaped almost only by DINO and the
  CLIP head's output is noisy at Gaussian scale. FMGS's weights presumably assume differently scaled CLIP
  targets; rebalancing is the obvious next experiment, but it was not tuned here (it would need its own
  development set).
- **DINO at query time (L-CD)** changes no hit; it removes the one flightroom false positive ("recycling bin")
  and backroom's one ambiguous result, for +50–70 ms per query. The lifted DINO rows are smooth (mean neighbour
  similarity 0.945), which limits what diffusion and splitting can do.
- **Negatives.** At the fixed floor 1 of 3 negatives returns a candidate in most variants ("ceiling fan" in
  backroom). Separation by peak relevancy is 0.80–0.96 AUROC: the score separates absent objects reasonably,
  but a single global floor does not.
- **Memory.** All variants fit 8 GB: the lift peaked at 7.4 GB on backroom (960 px renders, 532k Gaussians) and
  2.4 GB on flightroom; FMGS 5.1–7.8 GB on the device. Tables 0.66–1.36 GB.
- **Time.** Teachers dominate (31–50 min). Then lift 3–4 min ≪ F-C 12–14 min < F-CD 25–31 min. Queries take
  0.54–0.9 s on the CPU for every variant.
- **Hard queries for all variants**: thin or low-texture objects (tripod, keyboard, floor lamp, armchair) and
  colour + material phrases where a similar object exists (purple foam mat → another mat).

Caveats: 29 positive and 6 negative queries over two scenes, one training seed per FMGS variant; ground truth
placed by Claude from photos (dev-set check 0.09–0.42 m from Suhan's placements; flightroom positions
reprojection-checked); GTN_lab_v1 excluded (folded reconstruction, §12).

**Sensitivity of the lift (L-C) to the query settings** (`evaluate --sweep L-C`, one setting at a time around
the defaults; `docs/phase5_results/sweep_L-C.csv`; reported only, the defaults stay as fixed on the dev set):

| Setting | backroom hits · neg FP | flightroom hits · neg FP |
| --- | --- | --- |
| floor 0.50 / 0.525 / **0.55** / 0.575 / 0.60 | 9·2/3, 9·1/3, **8·1/3**, 7·1/3, 7·1/3 | 12·2/3, 11·1/3, **10·1/3**, 10·0/3, 9·0/3 |
| rel_alpha 0 / 0.25 / **0.5** / 0.75 | 8 each; ambiguous 0.23 → 0.15 → **0.08** → 0 | 10 each; median error 0.18 → 0.20 → **0.22** → 0.25 m |
| voxel 0.05 / **0.1** / 0.2 / 0.3 m | 8 each | 10, **10**, 10, 11 |

- The **relevancy floor is the one setting that matters**: lowering it to 0.50 finds 1–2 more objects per scene
  but doubles the false positives on absent objects (2 of 3); raising it to 0.575 removes flightroom's false
  positive at no cost there but loses one backroom hit. 0.55 sits at the balance point on both scenes.
- rel_alpha trades ambiguity (higher = fewer runner-up clusters) against localisation (higher = tighter
  selection, slightly larger error); hits do not change. The cluster voxel hardly matters (0.05–0.3 m).
- **Feature width (the lift's render width), 6 Oct 19:55–20:15**: re-lifted at 480 and 720 px into variant
  tables (`semantic_pipeline.py --table-suffix _w480`, own step state; the 960 px table untouched) and evaluated
  as `L-C@480` etc. (rows in `variants.csv`):

  | Scene | Width | L-C hits | Median error | Lift time | Peak VRAM |
  | --- | --- | --- | --- | --- | --- |
  | backroom | 480 / 720 / 960 | 8 / 8 / 8 of 13 | 0.19 / 0.19 / 0.19 m | 1.5 / 2.0 / 3.0 min | 3.4 / 2.5 / 7.4 GB |
  | flightroom | 480 / 720 / 960 | 10 / 10 / 10 of 16 | 0.23 / 0.22 / 0.22 m | 1.9 / 2.9 / 4.4 min | 1.8 / 3.1 / 2.4 GB |

  Width does not matter: the same queries hit, errors move by ≤ 0.02 m, L-CD behaves the same. Expected — the
  teacher grids are only ~71 × 40 (CLIP) and 64 × 36 (DINO) cells, so a 480 px render already oversamples them
  ~7×. 480 px halves the lift time and, on backroom, needs under half the VRAM. (Peak VRAM is not monotonic in
  width because the lift's accumulation buffers are sized by a budget, not by the render.)

Galley: `GET /api/scenes/<scene>/semantics` now returns `eval` (each variant's metrics and its failed queries,
stale flag by checkpoint key). The Scene page's table was added and built afterwards (9de0182).

Galley's Scene page shows these results (Semantics tile ▸ Evaluation; misses link into the splat editor), built
with Node 22.23.3 under `~/Radiance/tools/node` (9de0182). Still open in Phase 5: the browser check of
View ▸ Compare (and of the new Evaluation table).

## 14. Where the misses come from (diagnostic, 7 Oct)

Question (Suhan): are the misses caused by using the teachers coarsely? `semantics/scripts/diag_teachers.py`
(GPU, ~5 min) takes, for every Phase 5 positive query, the 3 nearest training photos where an annotated
instance is visible and compares the same LERF relevancy at three stages: **(a)** the cached teacher grid at the
object's pixel (our 7-scale pyramid, scales averaged with equal weight, max over 3 × 3 cells), **(d)** CLIP on
crops *centred* on the object at each of the 7 scales (best scale), **(c)** the lift table's Gaussians within
0.25 m of the annotation (max). Outcomes from the L-C evaluation.

| Group | (a) grid | (d) best centred scale | (c) 3D near |
| --- | --- | --- | --- |
| hits (18) | 0.682 | 0.748 (+0.066) | 0.675 (−0.007) |
| misses (11) | 0.485 | 0.577 (+0.093) | 0.517 |
| no-candidate misses (6) | 0.439 | 0.522 (+0.083) | 0.504 |

- **Lifting into 3D loses almost nothing** (hits: −0.007 from grid to 3D). The loss happens in 2D.
- **The scale-averaged pyramid costs ~0.07–0.09 relevancy everywhere.** `clip_pyramid` averages a 5 % crop
  with crops covering half the image, so small objects are diluted by context (FMGS's choice; LERF keeps the
  scales and picks one per query). Misses where the best centred scale clears 0.6 but the grid does not:
  **swivel chair (0.55 → 0.71), camera tripod (0.56 → 0.61), white bucket (0.52 → 0.64 at the 0.125 scale), glass
  door cabinet (0.60 → 0.69)** — these are coarseness misses.
- **Recognition misses — CLIP does not respond even to a centred crop at its best scale (< 0.55):** keyboard
  (0.50), floor lamp (0.52), armchair / upholstered chair (0.40 / 0.39), purple foam mat (0.54). Finer use of the
  same CLIP will not fix these; a stronger or region-level model might. Two need a ground-truth check first:
  armchair's 2D scores are lower than its 3D score (the nearest photos may show it occluded or from behind),
  and purple foam mat / glass door cabinet may have unannotated second instances (backroom has several glass
  cabinets and purple foam), which would make "wrong object" a correct answer.
- Best scales: large objects peak at the 0.5 scale (bins, mats, gate, cart), small ones at 0.05–0.2 (red cup,
  clock, hose reel, white bucket), so no single fixed scale suits all queries.

**Ground-truth check (D, 7 Oct).** Every Phase 5 miss was re-examined by drawing the annotation and the top
candidate into training photos:
- **purple foam mat — annotation wrong (mine).** The sparse-point pick leaked through to points behind the mat
  (5.2 m vs the mat's 3.1 m in frame_00141); the model's "wrong object" *was* the purple mat. Re-placed with
  splat-depth picks in two photos (spread 0.14 m), 0.3 m from the model's candidate — placed independently of it.
- **glass door cabinet — annotation incomplete.** The upper wall cabinets (x ≈ 2.8 m, 2 m up) also have glass doors;
  8 points along those runs added as instances (splat-depth picks). The model's candidate is 0.2 m from one.
- Genuine misses, annotation verified: armchair (correct, but behind the whiteboard in most photos — occluded),
  keyboard, floor lamp, swivel chair, camera tripod, water jug (candidate on the table, 0.76 m), drone gate
  (candidate on a tripod by the far window), white bucket (candidate on a white ceiling fixture).

The original frozen set and its results are kept (`docs/phase5_queries/backroom.json`,
`semantics/<run>/eval_frozen_2026-10-06/` on the host); the amended set is
`docs/phase5_queries/backroom_amended_2026-10-07.json` (each change in an `amended` field) with results in
`docs/phase5_results/amended_2026-10-07/`. flightroom: no ground-truth error found.

| backroom (13 positives) | frozen set | amended set |
| --- | --- | --- |
| L-C / L-CD | 8 / 8 | **10 / 10** |
| F-C / F-CD | 6 / 7 | 7 / 7 |

With the amended set the lift is at 10/13 (backroom) and 10/16 (flightroom). Of the 9 genuine misses that remain,
4 are coarseness misses (scale averaging: swivel chair, camera tripod, white bucket, and the water jug's near-miss)
and 4–5 are CLIP recognition or occlusion limits (keyboard, floor lamp, armchair, drone gate). Next: variants A
(multi-scale teachers), B (region-level CLIP) and C (larger CLIP), each on its own branch, evaluated on the amended
sets.

## 15. Teacher variants A / B / C (7–8 Oct, intellisense08) — A merged, multi-scale is the default lift

Each variant changes only the CLIP teachers; lift, FMGS (F-CD) and FMGS on CLIP alone (F-C) were rebuilt on both
scenes into suffixed tables and evaluated on the **amended** query sets (§14; 29 positives, 6 negatives). Query
settings unchanged. Table: `docs/phase5_results/teacher_variants_2026-10-08/variants.{csv,tex}`.

- **A — multi-scale** (`sem/variant-a-multiscale`, **merged 8 Oct**): CLIP crops kept in three scale groups
  (small < 15 %, medium 15–40 %, large > 40 % of the short side) instead of one average; lifted per group; the
  query uses the group whose relevancy peaks highest (LERF's rule); FMGS gets one CLIP head per group.
- **B — region-level** (`sem/variant-b-sam`, not merged): SAM ViT-B automatic masks, one CLIP embedding per
  segment (box + 10 % context, background blacked out), painted onto a 2× finer grid (LangSplat-style).
- **C — larger CLIP** (base branch, flags only): OpenCLIP ViT-L/14 (laion2b_s32b_b82k, 768-d); the query encodes
  text with the same model.

| Top-1 hits (backroom /13 + flightroom /16) | Lift L-C | Lift L-CD | FMGS F-C | FMGS F-CD | Teachers (backroom / flightroom) |
| --- | --- | --- | --- | --- | --- |
| baseline (scale-averaged pyramid) | 10 + 10 = **20** | 20 | 7 + 8 = 15 | 7 + 4 = 11 | 31 / 50 min |
| **A multi-scale** | 9 + 13 = **22** | 10 + 12 = 22 | 7 + 8 = 15 | 4 + 4 = 8 | 32 / 53 min |
| B SAM regions | 8 + 11 = 19 | 8 + 7 = 15 | 8 + 1 = 9 | 6 + 0 = 6 | 38 / 45 min |
| C ViT-L/14 | 8 + 10 = 18 | 8 + 9 = 17 | 4 + 4 = 8 | 3 + 1 = 4 | 216 / 363 min |

Per query, lift (L-C) vs baseline: **A** gained armchair, upholstered chair (both heavily occluded behind the
whiteboard) and water jug, lost hose reel; **B** gained the same three, lost office chair, hose reel, round
table, PVC pipe frame; **C** lost office chair and purple foam mat.

Findings:
- **A is the only variant that improves the lift** (+2 net, 3 gained / 1 lost — encouraging, not significant on 29
  queries: sign test p ≈ 0.3). It supports the diagnosis of §14: averaging crop scales dilutes small or partly
  visible objects, and choosing the scale per query recovers some of them. Cost: lift 17–23 min instead of 3–4
  (four 512-channel maps instead of two), tables 1.8–2.5 GB instead of 0.7–0.9 GB; teacher time unchanged
  (same crops). The lift's GPU peak *falls* to 0.8 GB because its larger accumulators live in host RAM.
- **FMGS does not benefit from any variant.** A's per-group heads make F-CD worse (11 → 8). B collapses FMGS on
  flightroom (15 of 16 queries without a candidate): SAM maps leave uncovered cells at 0, which FMGS learns as
  targets, while the lift simply ignores them — a fix would be to mask uncovered pixels out of the loss.
- **C is confounded, not a clean negative.** The relevancy floor (0.55) and temperature were fixed on ViT-B/16;
  ViT-L/14's similarity scale differs, so it is judged with mis-calibrated settings — yet it rejects absent
  objects best (AUROC 0.96 on flightroom). Its FMGS also fell back to PyTorch heads (tiny-cuda-nn ran out of
  memory with 768-wide heads). A fair test needs the floor recalibrated on the development set. Its teachers
  are 6–7× slower.

**Decision (Suhan, 8 Oct):** merge A; `semantic_pipeline.py --backend lift` now defaults to `--clip-mode scales`
(`default_clip_mode`), FMGS keeps the scale-averaged pyramid. `clip_mode` is no longer sticky in `config.json`
(it follows the backend unless given) and is passed to each step's child process. The official `lift` tables
were rebuilt multi-scale on 8 Oct (the pyramid ones kept as `lift_pyr`; their per-query results as
`eval_amended_pyramid_2026-10-07/`). B and C stay on their branches; B needs FMGS to ignore uncovered cells,
C needs a recalibrated floor.

## 16. Improved B and C: variants B2 and C2 (8 Oct, intellisense08)

Both follow §15's diagnosis of why B and C lost. Same amended query sets and query settings, same build steps
(lift, F-CD, F-C on both scenes). Full table and per-query outcomes:
`docs/phase5_results/teacher_variants_final_2026-10-08/{variants,per_query}.csv` (Old = `eval_amended_pyramid_2026-10-07/`
on the host, C = `eval_clipl_uncalibrated/`). Full write-up: `docs/report/semantic_embedding_report.tex`.

- **B2** (`sem/variant-b-sam`, 83e0cc0, `--clip-mode sam2`): SAM segments split by area into three levels (parts < 1 %,
  objects 1–10 %, regions ≥ 10 % of the photo) written as `clip_s0..2`, so the query picks a level as A picks a scale;
  every cell no segment covers takes the photo's pyramid feature instead of 0 (the zeros FMGS learned); SAM masks
  cached per photo (`teachers/sam_masks_vitb_p32`, 18 + 14 MB). `L-Cflat` / `F-Cflat` evaluate the same tables
  without per-query level choice. Teachers 41 / 47 min, 13.8 / 23.0 GB (2× finer grid × four maps).
- **C2** (`sem/variant-c-clipl`, 7ac2cb0): a table can carry its own relevancy floor (`index.json` `query.threshold`).
  `semantics/scripts/calibrate_floor.py` maps ViT-B/16's 0.55 to ViT-L/14 by quantiles of pooled relevancy over a
  neutral 30-word vocabulary (no evaluation or development query): 0.5222 (backroom 0.498, flightroom 0.546).
  Same tables as C, only re-queried.

| Top-1 hits (backroom /13 + flightroom /16) | L-C | L-CD | F-C | F-CD |
| --- | --- | --- | --- | --- |
| Old (scale-averaged pyramid) | 10 + 10 = 20 | 20 | 7 + 8 = 15 | 7 + 4 = 11 |
| **A multi-scale (default lift)** | 9 + 13 = **22** | 10 + 12 = **22** | 7 + 8 = 15 | 4 + 4 = 8 |
| B SAM regions | 8 + 11 = 19 | 15 | 8 + 1 = 9 | 6 |
| **B2** SAM levels + pyramid fallback | 9 + 12 = 21 | 10 + 11 = 21 | 6 + 6 = 12 | 3 + 3 = 6 |
| B2 flat (no level choice) | 10 + 11 = 21 | – | 7 + 4 = 11 | – |
| C ViT-L/14 | 8 + 10 = 18 | 17 | 4 + 4 = 8 | 4 |
| **C2** ViT-L/14 + calibrated floor | 8 + 11 = 19 | 8 + 10 = 18 | 4 + 6 = 10 | 3 + 2 = 5 |

Findings:
- **B2 repairs B** (lift 19 → 21, F-C 9 → 12; flightroom FMGS 1 → 6): the fallback removes the zero targets, and office
  chair, round table and PVC pipe frame come back. It still trails A by one (misses hose reel and water jug). The
  level choice adds nothing (flat 21 = 21): with the fallback, most cells of the part and region maps are pyramid
  features, so the three maps differ less than A's scale groups.
- **C2 helps C slightly** (18 → 19 lift, 8 → 10 F-C; gains armchair, red cup, water bottle, loses nothing) but stays
  below the ViT-B/16 teachers; the larger CLIP is not the bottleneck on these scenes.
- **No variant finds anything A and Old together miss.** The union of all L-C hits is 23/29 (A + hose reel), 24/29
  with L-CD (A's L-CD finds swivel chair). Five queries are missed by every teacher and backend at the default floor:
  camera tripod, keyboard, floor lamp (no candidate: peaks 0.49–0.56, at or under the floor), white bucket and drone gate
  (wrong object).

**Floor sweep (8 Oct, CPU, `semantics/scripts/floor_sweep.py`, `floor_sweep.json` in the results dir).** The default
floor 0.55 was fixed on ViT-B/16's scale-averaged rows. Hits / absent objects with a candidate (of 6), both scenes:

| Floor | 0.46 | 0.48 | 0.50 | 0.51 | 0.53 | 0.55 | 0.575 | 0.60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old | 24/5 | 24/5 | 23/4 | **23/2** | 22/2 | 20/2 | 19/1 | 18/1 |
| A | 24/5 | 24/5 | 24/5 | 24/5 | 23/4 | **22/2** | 21/2 | 19/1 |
| A without scale choice | 24/5 | 24/5 | 23/3 | 22/2 | 22/2 | 20/2 | 19/1 | 18/1 |
| B | 23/5 | 22/4 | 22/2 | 21/2 | 19/1 | 19/1 | 15/1 | 13/1 |
| B2 | 24/5 | 24/4 | 24/4 | **23/2** | 23/2 | 21/2 | 19/2 | 18/1 |
| B2 flat | **24/2** | **24/2** | 23/2 | 23/2 | 22/2 | 21/1 | 17/1 | 14/1 |
| C (ViT-L/14) | 22/3 | **20/1** | 19/1 | 19/1 | 19/1 | 18/1 | 16/1 | 10/1 |

- **A's advantage at 0.55 is a floor effect.** Taking the best of three scale groups raises every query's peak by
  ~0.04–0.05, absent objects included (mean positive peak 0.624 → 0.679, absent 0.511 → 0.547); A without the choice
  is 20/29 like Old, and Old at floor 0.51 reaches 23/29 with the same false positives (2/6) as A at 0.55.
- **At equal false positives the best teacher is B2 flat** (24/29 with 2/6 at floor 0.46–0.48, the only variant that
  finds keyboard), then Old / B2 (23 at 2/6); at 1/6 false positives B2 flat 21, C 20, Old 19, A 19. The spread
  between teachers (1–2 queries) is within noise on 29 queries; the floor matters more than the teacher.
- Two "absent" objects fire for every teacher at every floor: **ceiling fan** (backroom) and **recycling bin**
  (flightroom) — likely look-alikes that are actually in the scenes (light fixture; a bin-like object); to check.
- Floors read off this sweep are tuned on the evaluation set (optimistic). A fair default needs a floor calibrated per
  table and scoring rule without evaluation queries (as C2 did for ViT-L), and more queries.
- **FMGS "no candidate" is not a floor problem.** Its no-candidate peaks average 0.57–0.61 (above the floor), but its
  top-100 relevancies are scattered over the room (spread 5.8–7.5 m, ~⅓ outside the camera volume, flightroom) so no
  0.1 m voxel cluster reaches 15 Gaussians; the lift's top-100 lie within 0.05–0.7 m.

Full analysis and proposals: `docs/report/semantic_embedding_report.pdf` (prerequisites: `docs/report/semantics_primer.pdf`).
Decision pending (Suhan): A stays the default for now; B2 and C2 stay on their branches (pushed 8 Oct). The B2 teacher caches
(`d869f497f5`, 37 GB over both scenes) can be deleted once no further B2 runs are planned.

## 17. Lift baselines: the original LUDVIG and Occam's LGS code (13 Oct, intellisense08)

Decision (Suhan, 13 Oct): FMGS is too heavy for the lab machine; the project continues with the training-free lift.
Branches `semantic/LUDVIG`, `semantic/LGS`, `semantic/new` (the last for our own architecture, later).

Controlled comparison: the authors' own code (naver/ludvig, insait-institute/OccamLGS, cloned unmodified in
`~/Radiance/third_party/`, own conda envs `ludvig` / `occamlgs`, never kitchen) lifted **our** Gaussians, refined
cameras and cached teachers (Old `d7a30d7264`, A `9c437cce68`); our export step, query and evaluator scored the tables
(`lift_{ludvig,occam}{pyr,ms}`, variants `L-C@ludvigpyr` etc.). Code: `semantics/baselines/` on the two branches.
Report and raw results: `Research notes/experiment results/2026-10-13_lift_baselines/`.

| Lift | L-C hits Old / A (of 29) | L-CD Old / A | Lift time backroom (Old / A) |
| --- | --- | --- | --- |
| Ours | 20 / 22 | 20 / 22 | 181 s / 1064 s |
| LUDVIG original | 20 / 22 | 20 / 22 | 369 s / 784 s |
| Occam's LGS original | 21 / 22 | 19 / 20 | 28 s / 124 s |

- **LUDVIG's lift is ours**: per-Gaussian cosine 1.0000 on every row of both scenes; identical outcomes on every query.
  (Its kernel adds the blend weight once per channel, so its normaliser is C·Σw; harmless after normalisation.)
- **Occam's centre-pixel lift**: CLIP cosine median 0.997, DINO 0.98; 4.8 % / 7.3 % of Gaussians never activated
  (all-pixel: 0.1 % / 0.4 %); 6.5–18× faster than ours. ±1–2 queries either way; floor sweep ceiling 24/29 for all;
  at equal false positives it is +1 at 3–4 FP and −1/−2 at 2 FP. Dev set: 4/5 (garden cart cluster 0.99 m off with
  Old; green foam mats → another mat with A) vs 5/5.
- Conclusion: the lift is not the bottleneck; teachers and query are. Next on these branches: the faithful pipelines
  (LUDVIG's DINOv2 ViT-g + logistic-regression graph diffusion; Occam's SAM/LangSplat features).
- Note: `evaluate.py` writes `eval/<variant>.json` without the query set in the name; a dev-set run (`--set
  phase1_gate`) overwrites the Phase 5 file. Backroom `L-C.json` was overwritten once on 13 Oct and regenerated
  (identical to the 8 Oct CSV: 9/13, 0.211 m, AUROC 0.872); dev results are in `eval_dev_baselines_2026-10-13/`.
  **Fixed 13 Oct:** any `--set` other than `phase5` now writes (and `--report` / `--sweep` read)
  `eval/<set>/<variant>.json`; the phase5 path is unchanged. Galley lists only top-level `eval/*.json` with
  `set == phase5`. Tests: `test_evaluate.py` (eval_dir, run_variants on phase1_gate), Galley `test_semantics.py`.

## 18. Full pipelines: LUDVIG (DINOv2 ViT-g + graph diffusion) and Occam's LGS (LangSplat SAM ViT-H) (13–14 Oct)

The papers' whole pipelines with the authors' code (branches `semantic/LUDVIG`, `semantic/LGS`; report and raw results:
`Research notes/experiment results/2026-10-14_full_pipelines/`), scored by our unchanged query and evaluator.

| Configuration | Hits /29 | Absent firing /6 | Best hits at 1 FP (sweep) | Cost per scene |
| --- | --- | --- | --- | --- |
| Ours A (default) | 22 | 2 | 19 | lift 18–23 min (+ teachers 31–53 min) |
| LUDVIG full, L-C / L-CL (its diffusion) | 19 / 18 | 1 | 19 | features 29–37 min, diffusion 2–4 min |
| **Occam's full (LangSplat features, 3 SAM levels)** | **25** | **1** | **25** (floors 0.52–0.55) | LangSplat 5.1 h / 4.7 h, lift 30 s |

- **Occam's full pipeline is the best design measured**: backroom 12/13, flightroom 13/16, AUROC 0.92 / 1.00, dev set 5/5.
  Over A it gains swivel chair, camera tripod, hose reel and loses nothing; occluded chairs' peaks rise (armchair 0.71 vs
  0.58). Per-query level choice adds 2 (flat: 23 at 1 FP). Median localisation error 0.27 / 0.30 m (A: 0.21 / 0.25).
  Still missed by every configuration: white bucket, keyboard, floor lamp, drone gate.
- **LUDVIG's full pipeline does not beat our lift**: its CLIP peaks run 0.01–0.03 lower; its diffusion only reshapes
  selections above the floor (misses are below it) and once sent garden cart 16 m away. Its released code drops the
  DINOv2 checkpoint's register tokens (strict=False load).
- With 13 Oct's controlled result (lift ≈ irrelevant), the 2D features decide the outcome: region-level CLIP on SAM ViT-H
  masks, three granularities, unsegmented pixels skipped. +3 queries over A is not formally significant (3–0, p = 0.25)
  but comes with fewer false positives, higher AUROC and a flat floor curve.
- 8 GB adaptations (execution only, documented in the runners): LUDVIG PCA in host RAM, chunked CLIP upsampling, batched
  crops, CPU sparse diffusion; LangSplat SAM 16 points per batch and a vectorised mask NMS verified identical to upstream's
  on 10 real level sets (10–40× faster).
- Next for `semantic/new`: region-level features as the base; separate which part of LangSplat's recipe beats our B2
  (ViT-H vs ViT-B, SAM levels vs area bins, skip vs fill, NMS — cheap re-lifts on the cached masks); cut extraction cost;
  anchor candidates on visible surfaces. LangSplat cache: `~/Radiance/third_party/langsplat_features/` (15 GB).
- Detailed write-up of the Occam's chain (16 Oct): `…/2026-10-14_full_pipelines/report/occam/occam_full_chain_report.pdf` —
  same lift on our A teachers (13 Oct) vs on LangSplat features: 22 → 25 hits, 3 → 1 absent firing, AUROC 0.87/0.92 →
  0.92/1.00; the query picks SAM level l for 22 of 29 objects and never s; LangSplat 70 s / 37 s per image (median).

## 19. Region-level teachers in our pipeline: `--clip-mode langsplat`, skip vs fill (16 Oct, `semantic/new`)

LangSplat's region features (SAM ViT-H levels s/m/l, one CLIP embedding per masked crop) are a teacher mode of our
pipeline (`--clip-mode langsplat`, cache tag `4f4bdb1a08`; extraction runs LangSplat's preprocessing in the `occamlgs` env
as a subprocess, resumable; the 13–14 Oct cache was moved in, symlinks left at the old path). The lift
(`lift.lift_segment_views`) is our all-pixel gsplat lift per level, with `--uncovered skip` (pixels no mask covers are left
out, as LangSplat/Occam) or `fill` (they take the scale-averaged pyramid feature, as B2). Levels = table scale groups;
query unchanged. Default lift mode unchanged (A). Tests: semantics 89, Galley 116.

| Phase 5 (29 / 6) | Hits @0.55 | Absent firing | Best at 1 FP | AUROC br / fr |
| --- | --- | --- | --- | --- |
| A (default) | 22 | 2 | 19 | 0.87 / 0.90 |
| Occam's full chain | 25 | 1 | 25 | 0.92 / 1.00 |
| **langsplat, skip** (`lift_ls`) | **24** | **1** | 24 (25 flat) | 0.92 / 1.00 |
| langsplat, fill (`lift_lsfill`) | 23 | 1 | 24 | 0.92 / 1.00 |

- Our lift on the region teachers is within one query of Occam's chain (flightroom water jug: cluster offset), as the
  13 Oct controlled comparison predicts; dev set 5/5. Lift 18 / 21 min per scene; extraction ~5 GPU-h per scene (2080).
- **Skip vs fill: one query** (camera tripod, 0.588 vs 0.576); skip is better but the effect is small, so B2's 21 comes from
  its other choices (SAM ViT-B, no crop layer, stricter thresholds, area levels, no LangSplat NMS).
- Level choice per query: +2 with Occam's lift, 0 / −1 with ours — noise on 29 queries; keep configurable.
- Decision for Suhan: make `langsplat` + skip the default lift (one line in `default_clip_mode`). Next: Occam's
  centre-pixel estimator as a fast lift option (30 s vs 20 min); ablate B2's differences.
- Report: `Research notes/experiment results/2026-10-16_langsplat_teacher/report/langsplat_teacher_report.pdf`.

## 20. Small code gaps closed (7 Dec 2026, intellisense08, commit e494aa6)

HANDOVER.md §3 item 3. No change to the query or its numbers; three places now agree with the default system.

| Gap | Change |
| --- | --- |
| Galley's "Query all" used the old centroid hit rule | `ui/frontend/src/splat/hit.ts` `isHit` is the box rule of `query.score_against` (old rule OR the top centroid within 0.75 m of the annotated extent `boxes[i]`; err = `error_box`), and a goal the OWLv2 check rejects counts as no goal (a miss when present, clean when absent; the row says "rejected"). Re-placing a pin drops its stale extent. `api.ts`: `Annotation.boxes`, `annBoxes`. Node tests `tests/hit.test.ts` mirror `test_evaluate.py`'s box-rule cases. `dist` rebuilt (Node 22). |
| No pipeline step built the OWLv2 features | `semantic_pipeline.py` step **`owl`**, the last step of every backend: runs `semantics/baselines/owl_features.py` in the `owlv2` env (`<PROJECT_ROOT>/miniconda3/envs/owlv2/bin/python` or `$RADIANCE_OWLV2_PYTHON`; offline, weights from `~/Radiance/third_party/hf_cache`), resumable per frame, then renders the splat depth per training view (what `scripts/owl_depths.py` did), redone only when the checkpoint key or `--poses` changes (`owlv2/depth/key.txt`). Without the env it fails with the setup hint. `owl_features.py` gained `--workspace` and no longer overwrites `meta.json` on a run with nothing new. The env's setup script is now in the repo: `semantics/baselines/setup_owlv2_env.sh`. Galley knows the step (build dialog, `--only owl`). |
| `evaluate` scored relevancy only | `radiance_semantics.evaluate` runs `verify.QueryVerifier` after each query (default; `--no-verify` for relevancy alone): the hit is scored on the re-ranked goal, records carry `accepted` / `accept_score` / `verified` / `relevancy_rank`, and `metrics.verified` gives right goals, accepted right, accepted wrong, rejected right, absents accepted (box rule) and the acceptance curve over the accept score. `--set folded` = phase5 + both pool splits (the folded dev set). `owl_eval.py` + `recalibrate.py` stay for threshold fitting. |

Checks on intellisense08 (7 Dec):

- `semantic_pipeline.py --scene backroom --only owl`: 300 frames already there (skipped), 270 depth maps re-rendered in
  8 s, **identical** to the 5 Dec ones (max |difference| 0); 24 s in all.
- `python -m radiance_semantics.evaluate --scene <s> --set folded --variants L-C` over backroom / flightroom / mid_gate
  (CPU) gives 16/16 + 22/24 + 27/27 = **65/67 right goals, 60 accepted, 1 wrong accepted, 0/31 absents accepted**, the
  same as the 5 Dec recalibration (§4h of SEMANTIC_EXPERIMENTS.md), with the same seven misses (tripod 0.024, upholstered chair
  0.061, Cheerios 0.060, black storage bin 0.009, softbox 0.044 rejected; floor lamp wrong and rejected; drone gate wrong
  and accepted at 0.103). Outputs: `semantics/<run>/eval/folded/L-C.json` per scene.
- Tests: semantics 108 (was 101), Galley backend 117 + 1 skipped, frontend node tests 22.


## 21. Held-out test set "pool2" (8 Dec 2026, intellisense08; frozen before any method was run on it)

Everything measured since 5 Dec is in-sample (the 1 Dec test split was folded into dev). Suhan chose (8 Dec) a new pool on
the existing scenes ("pool2") rather than `src_open`, and to keep **all of it as test**: the folded dev set
(phase5 + pool, 67 present / 31 absent) stays the dev set. Files: `docs/phase5_queries/<scene>_pool2.json` (set
`pool2`, `split: test`, every query has a `tier`), picks / box specs / the builder in `docs/phase5_queries/pool2_picks/`;
installed into each scene's `semantics/queries.json` with `scripts/pool_freeze.py install --set pool2` (backups
`queries.before_pool2_2026-12-08.json`).

| Tier | backroom | flightroom | mid_gate | All | What it tests |
| --- | --- | --- | --- | --- | --- |
| `new_object` (objects never queried; queries incl. synonyms) | 3 (6) | 1 (2) | 1 (2) | **5 objects, 10 queries** | Truly held out |
| `new_phrasing` (new wording of a dev object; its annotation copied) | 13 | 16 | 16 | **45** | Wording only: the object and thresholds are in-sample, so **report this tier apart** |
| `absent` (new names) | 6 | 7 | 7 | **20** | Absents; 3 hard (rocking chair, sofa ×2), the rest easy |

- **New objects:** white sacks / white bags, yellow box / yellow cardboard box, toy helicopter / RC helicopter (backroom);
  laptop / notebook computer (flightroom); computer monitor / computer screen (mid_gate). Splat-depth picks, each checked
  in 4 views it was not picked in, boxes from 2D boxes in 2 views (`annot_tools box`), wireframes checked in 3 spread views.
- **The scenes are nearly exhausted.** After surveying every 6th training photo of each scene, few distinct, confidently
  nameable, single-instance objects were left: the rest are thin or see-through with unverified instance counts
  (stepladders, tripods, PVC gates), many-instance (stools, foam pillars, floor mats, drones, boxes), unnamed (a round metal
  tin, a ceiling box, a grey cabinet behind the netting) or of unclear extent (ceiling ducts). So the truly held-out part is
  small (10 queries: a 95 % interval of about ±30 points), far from the ~100 present the 30 Nov protocol asks for; a real
  size target needs a new scene (`src_open`, on hold) or a re-shoot.
- **Absents** avoid objects of another scene: mid_gate's doorway sees backroom (red tool chest, white bucket) and the
  flightroom windows look into a lab, so cross-scene names (grandfather clock, shop vacuum, …) were not used.
- **Scored once (8 Dec, commit 609c8ec, default of 7 Dec unchanged; SEMANTIC_EXPERIMENTS.md §4i):** per scene
  `(cd semantics && CUDA_VISIBLE_DEVICES= python -m radiance_semantics.evaluate --scene <s> --set pool2 --variants L-C)`.
  New objects 8/10 accepted right, 0 wrong (the laptop misses under both names and is rejected). New phrasings 36/45
  accepted right, 2 wrong accepted (mid_gate "photography light" and "tripod stand"). Absents 2/20 accepted ("toilet"
  in backroom 0.086 and flightroom 0.089). All: 44/55 (80 %) against 60/67 (90 %) on dev; 2 wrong against 1; 2/20 absents
  against 0/31. The 0.072 acceptance threshold does not hold on held-out absents.
- Code: `pool_freeze.py install --set` (any frozen set; `install_set`), test
  `test_install_replaces_only_its_own_set_and_needs_a_frozen_file`. Semantics tests: 109.

## 22. View selection for the goal check: tried, not adopted (9 Dec 2026, intellisense08)

The first item on the misses list was the five right goals on dev that the OWLv2 goal check rejects. I scored every
training view of all 89 dev top candidates with OWLv2 and replayed other view-selection rules: largest visible views,
6–12 views, top-2 / mean / visibility-weighted combinations. Full numbers are in SEMANTIC_EXPERIMENTS.md §4j; the scripts
are `semantics/scripts/view_diag.py` and `view_sim.py`.

- The current rule does pick some views where the object is hidden, because occlusion is only tested at the centroid's
  pixel. Better views of all five rejected objects exist.
- But better views lift absents as much as right goals. The best alternative accepts 61 right goals instead of 60, only
  with the threshold raised to 0.083, and every alternative has a lower right-vs-absent AUROC (≤ 0.987 vs 0.990).
  **No change to `verify.py`.**
- Next on the misses: separating absents from right goals, and the threshold. A larger absent set would help, as would a
  label-margin rule fitted on dev. After that come the floor lamp (thin/tall localisation) and the drone gate
  (several instances).

## 23. Contrast vocabulary and acceptance rule: no gain on dev (10 Dec 2026, intellisense08)

I replayed COCO-80, ImageNet-1k and their union as contrast vocabularies, with synonym cutoffs 0.7–0.9 and five ways of
combining peak, OWLv2 and contrast, over the 89 dev candidates (SEMANTIC_EXPERIMENTS.md §4k; `semantics/scripts/margin_diag.py`,
`margin_sim.py`). The best variant beats the current rule by one query, and the AUROC stays at 0.99, so the default is
unchanged. The dev set can't separate these rules: it has only 22 absents with a candidate, and the threshold sits on
one of them. **Next: a larger dev absent set** (names only, each checked against the scene photos), then fit the
threshold at a chosen false-accept rate. This needs Suhan's OK (it changes the default's threshold).

## 24. Dev absent set "absent2" and the threshold (10 Dec 2026, intellisense08, frozen in commit 95612c7)

absent2 is 36 COCO-80 names per scene (108), dev split, frozen before any run: COCO-80 minus names already queried or
possibly present (`docs/phase5_queries/build_absent2.py` gives each exclusion and its reason). It is installed with
`pool_freeze.py install --set absent2 --scenes backroom flightroom mid_gate` and scored with
`evaluate --set absent2 --variants L-C`. The default accepts 3/108: umbrella → the mid_gate softbox (0.247),
baseball bat in backroom (0.088), cat → the mid_gate office chair with a plush toy (0.073).

With 139 dev absents (`scripts/absent_threshold.py`), the current 0.072 is a 2.2 % absent false-accept rate (60/67 right
goals). 0.088 gives 1 % at 58/67. The trade is about one for one, and every accepted absent is a look-alike. A threshold
can't fix those; telling an object from its look-alike can. Full table: SEMANTIC_EXPERIMENTS.md §4l. **Suhan decided
(10 Dec) to keep 0.072.**

## 25. False accepts, H1 (look-alikes missing from the contrast vocabulary): refuted (11 Dec 2026, intellisense08)

This is step 1 of the false-accept plan (H1 vocabulary gap, H2 per-query OWLv2 prior, H3 wrong-instance choice). On dev
(folded + absent2), 43 of the 94 absent candidates sit on an annotated object, and on 36 of those the object's real
name beats the query, so the contrast term already rejects them. The accepted absents are the opposite case: OWLv2 scores
"umbrella" above "softbox light" and "cat" above "office chair" on the same box. Contrast against the scene's annotated
names (an upper bound) gives 61/67 right goals at 2 % absents with the oracle exclusion, and 58/67 in the deployable form,
against 60/67 now. Default unchanged; the automatic-inventory method (M2) is dropped. Next: H2 (calibrate each query
against its scene background), then H3 (wrong instances). Details: SEMANTIC_EXPERIMENTS.md §4m; scripts
`semantics/scripts/margin_diag.py --sets folded absent2` and `h1_lookalike.py`.

## 26. False accepts, H2 (word-level OWLv2 prior): real, but calibration doesn't help (11 Dec 2026, intellisense08)

Every dev query was scored on every OWLv2 box of its scene (450k–749k boxes). A word's background level is a property of
the word: the median correlates 0.90–0.97 across scenes. It also tracks absents' accept scores (Spearman +0.40 to +0.63).
But the prior lifts present queries just as much (the same median background), and high percentiles include the object's
own boxes. Calibrating against the background ties at best (60/67 right goals at 2 % absents) and loses as the
calibration gets stronger (AUROC 0.985 → 0.97). Default unchanged. With H1 and H2 out, the absent false accepts that
remain are OWLv2 confusions that no rescoring of its own outputs can separate. Next: H3 (wrong instances). For absents,
a second model with different errors (a CLIP or VLM crop check) is the remaining option. Details:
SEMANTIC_EXPERIMENTS.md §4n; script `semantics/scripts/h2_prior.py`.

## 27. False accepts, H3 (wrong-instance choice) and where H1–H3 leave us (11 Dec 2026, intellisense08)

The right instance is in the top 5 for 66/67 dev present queries. Replaying the goal choice over β (relevancy order,
β = 0 … 4) leaves the default β = 0.5 best (65/67 right goals, 60 accepted, 1 wrong, at 2 % absents). Trusting OWLv2
alone (β = 0) adds 3 wrong goals. Of the three wrong goals accepted (dev drone gate; pool2 photography light and tripod
stand), OWLv2 prefers the wrong instance in two. Only the pool2 tripod stand is a choice problem that OWLv2 gets right.
Details: SEMANTIC_EXPERIMENTS.md §4o; script `semantics/scripts/h3_rerank.py`.

**Where H1–H3 leave us:** what remains is OWLv2 confusions (accepted absents, the drone gate, the photography light) and
localisation misses (floor lamp). Rescoring OWLv2's outputs (views §22, vocabulary §23/§25, calibration §26, re-rank
weight here) can't separate the confusions. **Next (proposed):** a cheap probe of a third scorer whose errors differ
from both OWLv2's and the CLIP relevancy's (e.g. SigLIP, or a small VLM asked yes/no on the crop). Score the crops of
the 3 accepted absents, the drone gate and the 7 rejected right goals; build it into the goal check only if it rejects
the confusions and accepts most of the right goals. The SigLIP weights (~800 MB) and any VLM install need Suhan's OK.

## 28. Third scorer: SigLIP on the goal crops (11 Dec 2026, intellisense08)

SigLIP base (`google/siglip-base-patch16-224`, owlv2 env + `sentencepiece`/`protobuf<5`; kitchen untouched) scored the goal
crops in the OWLv2 check's views. It rejects all three absents that OWLv2 accepts (cat, baseball bat, umbrella ≤ 0.031),
but has its own confusions (skis, ceiling fan) and zeroes some right goals.
- **The AND rule fixed in advance doesn't help at the current ~2 % operating point:** 58/67 right goals against 60, AUROC
  0.978 against 0.990.
- **A SigLIP veto (floor 0.05) moves the strict end of the trade-off** (exploratory: the floor was chosen on dev).
  It gets zero dev absents at 56/67 right goals, where OWLv2 alone needs a threshold of 0.247 and keeps only 36/67.
  On pool2 (seen) it gives 40/55 right, 0 wrong, 0 absents, against 44 / 2 / 2.
- **Default unchanged; decided 11 Dec (Suhan): keep ~2 % false accepts, no SigLIP.** The veto (~0 %, −4 right goals)
  stays an exploratory result and is not built into `verify.py`.
  Scripts: `siglip_crops.py`, `siglip_score.py`, `siglip_eval.py`. Details: SEMANTIC_EXPERIMENTS.md §4p.

## 29. The floor lamp: a CLIP recognition miss, not a choice or scale problem (11 Dec 2026, intellisense08)

flightroom "floor lamp" (a torchiere by the wall, 1.7 m tall) goes to a light stand by the netting and is rejected.
- **Cause.** The per-query-scale pyramid keeps the coarsest crop-scale group (peak 0.551), where the light stand outscores
  the lamp: the lamp's best Gaussian is 0.487, under τ = 0.525. In the finest group the lamp is near the top of the scene
  (13 Gaussians score higher) but that group's peak, 0.467, is under the 0.50 floor. Even there, "floor lamp" lights only
  3–13 cm fragments of the lamp. Other wordings find it: "lamp", "torchiere lamp", "lamp shade" put the right instance
  first, and "standing lamp" (pool2) has it at rank 4.
- **OWLv2 is not the problem.** On a candidate that spans the lamp's pole (0.88 m, from "standing lamp" at the finest scale)
  OWLv2 scores "floor lamp" 0.48, against 0.21 on the light stand, which reads as "light stand"/"tripod" at 0.68. On the
  fragments the words "floor lamp" give, it scores 0.004–0.017.
- **Pooling the candidates of all three crop-scale groups** (rule fixed in advance; the goal check's re-rank chooses across
  them) is worse on dev: 57/67 right goals accepted at ≤ 2 % absents, against 60. It gives absents more chances, the softbox
  becomes a wrong goal, and the floor lamp is still missed. A lower floor (0.45) or keeping the group with the best accept
  score do no better (57–59, more wrong goals).
- **CLIP prompt ensembling** (5 templates fixed in advance, query and negatives alike) is much worse: 47/67 accepted.
  It pulls relevancy peaks down (median of present queries 0.640 → 0.566), so 12 dev queries lose every candidate under
  the 0.50 floor. Re-fitting the floor for it would be a new tuning branch; not pursued.
- **Default unchanged.** The floor lamp is a CLIP recognition limit for these words in this scene. What could still help
  is on the lift side (a teacher that segments thin objects whole), which every lift so far has missed too.
  Scripts: `scale_choice.py`, `floor_lamp_owl.py`, `prompt_ensemble_dump.py`. Details: SEMANTIC_EXPERIMENTS.md §4q.

## 30. The drone gate, and OWLv2 boxes that enclose a fragment (11 Dec 2026, intellisense08)

flightroom "drone gate" (a PVC frame on the floor with a teal crossbar) goes to an aluminium rack with drones mounted on it,
and is accepted (0.103), the one wrong goal on dev.
- **A compositional look-alike.** The rack has drones on it and two uprights with a crossbar. In the CLIP relevancy the
  "drone" half of the phrase fires on the rack (0.655 vs 0.577 on the gate) and outweighs "gate" (0.557 gate vs 0.541 rack).
  Rewordings that drop "drone" find the gate first ("PVC gate", "PVC pipe frame", "hurdle").
- **Only the base of the gate fires**, so its candidate is a 132-Gaussian fragment on the floor (cluster score 1.3 against the
  rack's 78.8). OWLv2 on that fragment gives 0.085 against 0.203 on the rack. **On a candidate spanning the whole annotated
  gate OWLv2 scores 0.319**, so it would prefer the real gate, as with the floor lamp (§29).
- **Why the goal check can't use that:** it matches an OWLv2 box to a candidate by IoU ≥ 0.2, or by the OWLv2 box lying mostly
  inside the projected box. The OWLv2 box of a whole object that contains a fragment's small box matches neither way.
- **Enclosing boxes (rule fixed in advance):** an OWLv2 box also matches if it contains ≥ 80 % of the projected box and is at
  most 16 × its area. On dev it accepts **62/67 right goals at ≤ 2 % absents, against 60** (threshold re-fitted 0.0815;
  1 wrong, 2 absents), 61 vs 58 at ≤ 1 %, AUROC 0.970 vs 0.965. Rescued: camera tripod (backroom) 0.023 → 0.306,
  upholstered chair 0.06 → 0.18, black storage bin 0.009 → 0.22. pool2 (seen) at the same threshold: 43 / 3 / 2 against
  44 / 2 / 2 (plastic pail becomes a wrong accept). At the current 0.072 it would accept 4 dev absents (2.9 %).
- **It doesn't fix the drone gate:** the re-rank weighs relevancy, (1.3 / 78.8)^0.5 × 0.32 = 0.04 against the rack's 0.20.
  Fixing it would need the relevancy to give the whole gate, the same lift-side limit as the floor lamp.
- **Default unchanged.** Enclosing boxes is a candidate for the default (a change to `verify.OwlVerifier.view_score` plus a
  threshold of ~0.0815); that and confirming it on a new held-out set are Suhan's call.
  Scripts: `drone_gate_words.py`, `enclose_dump.py` (+ `h3_rerank.py replay`). Details: SEMANTIC_EXPERIMENTS.md §4r.

## 31. Held-out test "pool3": enclosing boxes not confirmed (11 Dec 2026, intellisense08)

Suhan asked (11 Dec) to make enclosing boxes (§30) the default if a new held-out test confirms it. **pool3** was built and
frozen first (commit `91a99d3`, before any method was run on it; `docs/phase5_queries/build_pool3.py`, installed with
`pool_freeze.py install --set pool3`), all test:
- **absent** (56 names × 3 scenes = 168): a fixed random sample (seed 20261211) of 130 ImageNet-1k artifact/food names that
  are not COCO-80 names nor earlier queries, minus names left out by rule, each with its reason: places and structures,
  full-size vehicles, non-objects, clothing (people are in view), small bench items, and anything present or arguably
  present on contact sheets of every 9th photo (desk, crate, cups, bottles, spotlight, …).
- **new_phrasing** (52): one new wording per dev object, annotation copied. The objects are in-sample. No new objects: the
  scenes are exhausted (§21).

**Scored once each** (`scripts/eval_config.py --config default_1207`, then `evaluate --set pool3`):

| pool3 | Right · wrong accepted (of 52) | Absents accepted (of 168) |
| --- | --- | --- |
| Default (7 Dec: no enclosing boxes, 0.072) | 42 · 0 | 4 (2.4 %) |
| Enclosing boxes, 0.0815 | 42 · 0 | 5 (3.0 %) |

- **Not confirmed.** No present outcome changes; "tent" (mid_gate) becomes a false accept (0.002 → 0.089). The new
  wordings of the objects it rescued on dev don't gain: "three-legged camera stand" and "studio softbox" are still rejected.
- **Default kept (the 7 Dec goal check).** The clause stays in `verify.py` as an option, off by default
  (`OwlVerifier(enclose=verify.ENCLOSE)`); test `test_enclosing_owl_box_matches_a_fragment_unless_off_or_too_large`.
  Semantics tests: 110. Dev re-run with the default: 65 / 60 / 1 / 0 (unchanged).
- **What pool3 says about the default:** at 0.072 it accepts 2.4 % of held-out absents (dev: 2.2 %), so the threshold
  holds on new names. The accepted absents are look-alikes: "rugby ball" on the beach balls (0.12, 0.25), "binoculars"
  (0.11), "assault rifle" in backroom (0.21). New wordings: 42/52 right goals accepted (81 %), 0 wrong; "white pipe gate"
  finds the real drone gate and is accepted.
- Eval files: `eval/pool3/L-C.json` (default) and `L-C.enclose.json`; the same pair for folded, absent2 and pool2.
  **pool3 is now seen**; a further test needs a new set or a new scene.

## 32. Thin objects: the lift is not the bottleneck (11 Dec 2026, intellisense08)

Before changing the lift, `semantics/scripts/thin_diag.py` split each thin-object miss into the 2D teacher and the lift.
In 12 training views per object (object pixels: splat-depth pixels whose back-projected point is in the annotated box), it
scores the teacher's CLIP grid per crop-scale group (is the image's best cell on the object?). In 3D it ranks the
best lifted Gaussian in the box among all Gaussians, per group.

| Object | 2D: image's best cell on the object (fine / middle / coarse crops) | 3D: rank of the best Gaussian in the box (fine / middle / coarse) |
| --- | --- | --- |
| floor lamp (flightroom) | 42 % / 8 % / 8 % | 13 / 2115 / 2955 |
| floor lamp (mid_gate) | 33 % / 42 % / 8 % | 64 / 43 / 2 |
| drone gate (flightroom) | 0 % / 0 % / 17 % | 935 / 109 / 2544 |
| camera tripod (backroom) | 8 % / 50 % / 25 % | 1903 / 0 / 3 |
| camera tripod (mid_gate) | 33 % / 33 % / 25 % | 3 / 4 / 1 |
| keyboard (flightroom) | 83 % / 50 % / 8 % | 0 / 0 / 111 |
| controls: microwave, armchair, garden cart, grandfather clock | 25–75 % | 0–1 at the middle and coarse scales |

- **Wherever the 2D teacher sees a thin object at some crop scale, the lift keeps it near the top of the scene at that
  scale** (flightroom floor lamp: rank 13 at the finest scale; backroom camera tripod: rank 0 at the middle one). Changing
  how features are lifted would not help these.
- **What goes wrong instead:**
  - floor lamp (flightroom): the scale choice. Only the finest crops see it, but that group's peak (0.467) is under the
    0.50 floor and the coarsest group wins (§29). Pooling groups or lowering the floor costs more on dev than it gains.
  - drone gate: the teacher. No fine or middle crop puts the gate first; the drone rack wins in 2D too (§30).
  - camera tripod (backroom): OWLv2 can't match the fragment (enclosing boxes fix it on dev, not confirmed, §31).
- **Default unchanged.** What remains would be teacher-side (crops below 5 % of the image, or mask-based crops that
  segment thin objects whole; LangSplat's SAM levels also missed the lamp and the gate) or a new rule for choosing the
  crop scale. Both are new tuning branches on dev and need a new held-out set afterwards.

## 33. Why the plain CLIP pyramid matches the SAM region methods under the goal check, and what SAM could still add (11 Dec 2026, intellisense08)

Question (Suhan): the per-query-scale CLIP pyramid with the goal check matches or beats the SAM region methods
(LangSplat SAM ViT-H levels with our lift, Occam's LGS), which need hours of SAM ViT-H extraction per scene. Why, and
can SAM still improve the existing pipeline?

**Why** (`semantics/scripts/sam_vs_pyramid.py`, the 5 Dec recalibration records, folded dev 67 present / 31 absent, floor
0.50, 7 Dec rule):

| Method | Right goal | Right object in top 5, not chosen | No top-5 candidate on the object | Accepted right at 0 of 31 absents | AUROC right vs absent |
| --- | --- | --- | --- | --- | --- |
| Per-query-scale CLIP pyramid | **65** | 1 | 1 | **60** | 0.993 |
| LangSplat SAM ViT-H levels | 61 | 2 | 4 | 56 | 0.988 |
| Occam's LGS | 61 | 1 | 5 | 57 | 0.994 |

- **The pyramid wins on goal choice: small objects.** The SAM methods lose the drone, quadcopter, keyboard, paper plate and
  box of Cheerios. These are small, flat, or on a table, and SAM's automatic masks merge them into the surface or miss
  them. The pyramid's 5 % crops still see them. With the goal check in place, which object is chosen matters more than
  how clean its features are.
- **The SAM methods win on acceptance: whole-object extents.** For objects both find, the pyramid sometimes lights only a
  fragment. The backroom camera tripod gives a 0.32 m tall box against 1.04 m (OWLv2 0.053 vs 0.528); the black storage
  bin 0.19 m against 0.51 m (0.026 vs 0.458). The projected fragment then doesn't match OWLv2's whole-object box, and a
  right goal is rejected. This is the "OWLv2 fragment" miss of §32. The SAM methods accept the tripod, the upholstered
  chair and the black bin, which the pyramid rejects.
- **Net:** the two strengths cancel, so the region methods' extraction cost buys nothing on this metric. Fusing the
  relevancies (5 Dec, 65 / 60) didn't combine the strengths either. A score-level upper bound (the pyramid picks, and
  the SAM method's score is used when it chose the same object) gives 63 instead of 60 at 0 of 31 absents. That
  suggested a cheaper combination: SAM only for the box in the goal check.

**Experiment: SAM-grown boxes in the goal check** (`semantics/scripts/sam_grow.py`, `eval_config.py --config samgrow`; CPU
only, no new extraction):
- **Masks:** the SAM ViT-H automatic masks that LangSplat's extraction already cached for every training photo
  (`teachers/4f4bdb1a08/langsplat/<stem>_s.npy`).
- **Grown box:** in each verification view, the projected box is also tried grown to the mask that covers most of its
  central 40 % (per SAM level). The mask must cover ≥ 30 % of that window, be ≤ 16× the box and ≤ 25 % of the image.
- **Matching:** an OWLv2 box counts if it matches the projected box or a grown box.
- **Scored on:** dev (folded + absent2: 67 present / 139 absents), with the threshold re-fitted.

| Goal check | ≤ 1 % of dev absents: right · wrong · absents | **≤ 2 %**: right · wrong · absents | at 0.072 | ≤ 5 % |
| --- | --- | --- | --- | --- |
| Default (7 Dec) | 58 · 1 · 1 (t 0.0876) | **60 · 1 · 2** (t 0.0733) | 60 · 1 · 3 | 62 · 1 · 6 |
| SAM-grown boxes | 58 · 1 · 1 (t 0.1169) | **61 · 2 · 2** (t 0.0876) | 63 · 2 · 6 | 63 · 2 · 6 |

- **It fixes exactly the targeted misses:** camera tripod (backroom) 0.024 → 0.306, upholstered chair 0.060 → 0.177, black
  storage bin 0.009 → 0.224.
- **It also grows look-alikes into whole objects:**
  - absent "armchair" (backroom) 0.009 → 0.117 and "hair dryer" 0.048 → 0.085;
  - the wrong flightroom "floor lamp" goal (a tall light stand) 0.006 → 0.135.
- At equal false accepts it gains 1 right and 1 wrong: no real gain. This is the same pattern as enclosing OWLv2 boxes
  (§30–31, a dev gain that didn't hold up). **Not adopted, and not spent on a held-out test.**

**Feasibility of SAM for the current pipeline:**

| Use of SAM | Cost per new scene | Measured effect | Verdict |
| --- | --- | --- | --- |
| Region teacher instead of the pyramid (LangSplat levels / Occam's LGS) | SAM ViT-H automatic masks + CLIP per mask: 4.7–5.1 h (37–70 s per photo) | 61 vs 65 right, 56–57 vs 60 accepted | worse |
| Fuse region and pyramid relevancy | both extractions | 65 / 60 (= pyramid) | no gain |
| SAM-grown boxes in the goal check (today) | the cached automatic masks; in production, prompted SAM with precomputed image embeddings (≈ 3 min GPU per scene, ≈ 0.6 GB; mask decoder ~ms per box on the CPU) | +1 right, +1 wrong at 2 % | no gain |
| SAM to grow the 3D candidate (mask-consistent Gaussians) | as above + a lift of mask ids | not run; would raise the same look-alikes at the gate | not worth it |

- **SAM is cheap to add** if it's used only for boxes (prompted, not automatic masks): the expensive part of LangSplat is
  automatic mask generation plus CLIP on every mask. Cost is not the obstacle.
- **The obstacle is the bottleneck.** What remains is look-alike confusion in OWLv2 (§25–28: umbrella → softbox, armchair →
  office chair, rugby ball → beach ball), plus the teacher missing the drone gate and the lamp (§29–30, §32). A better
  object extent makes right goals and look-alikes more convincing alike. SAM tells where an object is, not what it is.
- **Default unchanged.** Changes in the repo:
  - `semantics/scripts/sam_vs_pyramid.py` (the analysis) and `semantics/scripts/sam_grow.py` (the verifier);
  - a `samgrow` config in `eval_config.py` and a `--file` option in `absent_threshold.py`;
  - dev eval files `eval/{folded,absent2}/L-C.samgrow.json`.

## 34. Finer teacher crops: GPU pilot, negative (11 Dec 2026, intellisense08)

The idea from §32 was to add CLIP crops finer than the current smallest (5 % of the image's short side) so thin objects
are seen. `semantics/scripts/fine_crops_pilot.py` ran on the GPU for about 35 min, using the same 10 objects as
`thin_diag.py`, in 12 training views each.
- **What it does:** it embeds crops at 2.5 %, 3.5 % and 5 % of the short side, one scale at a time, plus a "fine mix" (the
  mean of the three).
- **What it compares against:** the cached finest group `clip_s0` (5 % and 12.5 % crops averaged).
- **Metrics:**
  - **top:** in what fraction of views the image's best-matching cell lands on the object;
  - **pct:** the best object cell's percentile in the image.

| Object | cached group (5 + 12.5 %) | 2.5 % | 3.5 % | 5 % alone | fine mix |
| --- | --- | --- | --- | --- | --- |
| floor lamp (flightroom) | **0.42** | 0.25 | 0.33 | 0.42 | 0.25 |
| floor lamp (mid_gate) | **0.33** | 0.25 | 0.17 | 0.17 | 0.25 |
| drone gate (flightroom) | 0.00 | 0.08 | 0.08 | 0.00 | 0.08 |
| camera tripod (backroom) | 0.08 | 0.08 | 0.08 | 0.08 | 0.00 |
| camera tripod (mid_gate) | **0.33** | 0.00 | 0.00 | 0.08 | 0.08 |
| keyboard (flightroom) | **0.83** | 0.08 | 0.25 | 0.33 | 0.33 |
| controls: microwave, armchair, garden cart, grandfather clock | **0.25–0.42** | 0.00–0.17 | 0.00–0.08 | 0.00–0.33 | 0.00–0.08 |

(top: fraction of the 12 views where the image's best cell is on the object)

- **Finer crops don't help thin objects, and they hurt everything else.** The floor lamps and the mid_gate tripod are found
  in fewer views at 2.5–3.5 % than with the cached group. The drone gate goes from 0 to 1 view of 12. The keyboard falls
  from 10 views to 1–4. The controls fall from 3–5 views to 0–2.
- **Crops that small lose the context CLIP needs.** Even the 5 % scale alone is worse than the cached group: the 12.5 %
  crops in the same group do much of the work. A 2.5 % crop (27 px on backroom's 1080 px side, upsampled to 224) shows
  a texture, not an object.
- **No full extraction** (it would have cost 4–11 GPU hours). Teacher-side crop scale is closed. Two thin-object options
  remain, both untested: mask-shaped crops (but SAM's levels also missed the lamp and the gate, §18–19, §33) and a
  scale-choice rule (§29).

## 35. A crop-scale choice rule: none beats the default (11 Dec 2026, intellisense08)

The default keeps the crop-scale group with the highest raw relevancy peak. §29 showed this picks the coarse group for
the flightroom floor lamp, while only the finest group sees the lamp. Pooling groups, keeping the best-accept group and a
lower floor were already worse (§29). `semantics/scripts/scale_rule.py` replays three new rules on the per-group dump of
`scale_choice.py`. All three were fixed before any result was looked at:

- **calib:** per scene and group, subtract the group's median peak over the absent2 phrases (36 COCO-80 names per scene,
  a fixed vocabulary), then keep the group with the highest calibrated peak (floor 0.50).
- **calib@0.45:** the same, with floor 0.45 in the chosen group.
- **fallback:** the default; if its goal scores under 0.072, try the other groups and keep the best accept.

Group baselines (median peak on absent phrases, fine / middle / coarse): backroom 0.520 / 0.492 / 0.441, flightroom
0.505 / 0.493 / 0.464, mid_gate 0.516 / 0.497 / 0.468. **The finest crops peak highest on phrases for things that aren't
there.** So the raw peak doesn't favour the coarse group across the board; the floor lamp is a case where that group
genuinely outscores the rest.

| Rule | Right goal (of 67) | ≤ 1 % of 139 dev absents: right · wrong · absents | **≤ 2 %** | ≤ 5 % | Folded absents only, ≤ 2 % of 31 |
| --- | --- | --- | --- | --- | --- |
| Default (highest raw peak) | **65** | 58 · 1 · 1 | **60 · 1 · 2** | 62 · 1 · 6 | 60 · 1 · 0 |
| calib | 62 | 58 · 2 · 1 | 61 · 2 · 2 | 62 · 2 · 6 | 62 · 2 · 0 |
| calib@0.45 | 63 | 58 · 3 · 1 | 60 · 3 · 2 | 62 · 3 · 6 | 58 · 3 · 0 |
| fallback | 64 | 56 · 2 · 1 | 58 · 2 · 2 | 62 · 2 · 6 | 59 · 2 · 0 |

- **calib** gains the upholstered chair (0.060 → 0.176) and the black storage bin (0.009 → 0.079), the same objects that
  enclosing and SAM-grown boxes rescue. It loses the camera tripods (backroom: no candidate; mid_gate: wrong goal) and
  turns the softbox light into a wrong accepted goal. At 2 %: +1 right, +1 wrong.
- **The floor lamp isn't fixed by choosing the scale.** calib@0.45 does pick the fine group for it, but the goal there is
  again the wrong instance, now accepted (0.115). This confirms §29: the words "floor lamp" light only fragments of
  the lamp at any scale.
- **fallback** gives absents a second chance: 7 accepted at 0.072.
- **Default unchanged.** Every lever on the query side has now been tried on dev. Each lands at about +1 right / +1 wrong
  at a 2 % false-accept rate:
  - goal-check view selection, vocabulary and acceptance rule (§22–23);
  - word priors and SigLIP (§26, §28);
  - enclosing boxes and SAM boxes (§30, §33);
  - crop-scale rules (§29, §35) and finer crops (§34).

  The 7 Dec query sits at the dev ceiling. Further gains need different information: a better 2D teacher for thin and
  compositional objects, or a detector that tells look-alikes apart. Then a new held-out set (pool2 and pool3 are seen).

## 36. Occlusion in the goal check, and Depth Anything V2: not worth it (14 Dec 2026, intellisense08)

The question was whether OWLv2's goal check fails on occluded objects, and whether a depth model per photo (Depth Anything
V2) would fix it. It wouldn't. Full numbers: SEMANTIC_EXPERIMENTS.md §4j, addenda 1 and 2; scripts
`semantics/scripts/occl_sim.py`, `gauss_vis.py`, `gauss_sim.py`. All are on dev only, and no default changed.

- **Occlusion explains one of the five rejected right goals.** That's the upholstered chair: 3 of 4 chosen views show
  0–3 % of it. Box of Cheerios and black storage bin are rejected on fully visible views (OWLv2 recognition). The camera
  tripod and softbox light are visible but score low.
- **Exact visibility doesn't help either.** The candidate's own Gaussians were tested against the splat's depth in every
  view (§4j addendum 2). Every rule that uses it ties or loses against the 7 Dec centroid-pixel test: at best 60 right /
  1 absent vs 60 / 0, AUROC ≤ 0.990. Clearer views raise right goals and absents' look-alikes alike, as in §22.
- **Depth Anything V2:** easy to run, but it can't beat what's already there.
  - Setup: the `owlv2` env (torch 2.3.1, transformers 4.44.2) has `DepthAnythingForDepthEstimation`, so kitchen wouldn't
    change. Loading the V2 weights with that version isn't checked.
  - Cost: minutes per scene on the 2080, plus a weights download. Only the Small model is Apache-2.0; Base and Large are
    CC-BY-NC-4.0.
  - Accuracy: it gives relative depth from one photo, so each photo needs a scale and shift fitted to the splat. The
    splat's own rendered depth is already metric, consistent across views and in the candidates' frame, so the depth
    model could at best equal it.
  - Since even exact visibility on that depth gives no gain, it isn't worth adding.
- **What would move it:** unchanged from §35. A detector that tells look-alikes apart, or a better 2D teacher, then a new
  held-out set.

## 37. Architecture review and experiments (24 Dec 2026, intellisense08, from `5d6ae80`)

Review, ranked shortlist and the rules fixed before the runs: `docs/SEMANTIC_ARCHITECTURE_REVIEW.md`. Numbers:
SEMANTIC_EXPERIMENTS.md §4w. **The default query, lift and threshold are unchanged.**

| Idea | Branch | Result | State |
| --- | --- | --- | --- |
| Fast query: torch converts the float16 rows, negatives scored once per table, unused averaged rows skipped | `sem/fast-query` | warm query 2.8 → 0.46 s on backroom; 501 of 501 queries give the same answer | **merged** |
| GPU accumulators in the lift when they fit in the free VRAM (was a fixed 2.5 GB cap) | `sem/gpu-lift` | backroom 1,064 → 383 s (2.8 ×), same features up to float16 rounding | **merged** |
| Compact CLIP features (PCA) | `sem/compact-features` | fails the parity rule at every k | not adopted |
| Goals proposed by OWLv2's boxes over all photos | `sem/detector-proposals` | 56 · 3 · 2 (with CLIP) and 28 · 2 · 2 (alone) vs 60 · 1 · 2 at ≤ 2 % absents | refuted |
| OWLv2-large in the goal check | `sem/owlv2-large` | 59 · 1 · 2 vs 60 · 1 · 2 on dev; pools 82 · 1 · 3 vs 86 · 2 · 6 (SEMANTIC_EXPERIMENTS.md §4x) | not adopted |
| Phrases over OWLv2's 16 tokens (~11 words) crashed the default query; now cut there | `sem/long-phrases` | shorter phrases unchanged | **merged** |
| VLM yes/no judge (Qwen3-VL-2B) × the accept score | `sem/vlm-judge` | 62 · 1 · 2 vs 60 · 1 · 2 on dev; pools 88 · 3 · 5 vs 86 · 2 · 6 (SEMANTIC_EXPERIMENTS.md §4y); ~15 s per query on the CPU | **confirmed on held-out pool4** (72 · 2 · 7 vs 69 · 3 · 16, §38); **adopted as the default, 24 Dec** (§39) |
| SAM 3 | — | not run: gated licence, new environment | waits for Suhan |

- New for experiments: `evaluate --out DIR` and `absent_threshold.py --root DIR` keep a variant's records out of the run's `eval/`
  folder, so the default's records are never overwritten. All 206 dev queries take ~90 s with six processes.
- The LangSplat segment lift keeps the 2.5 GB cap: GPU accumulators were not tested there.
- **After OWLv2-large:** more detector capacity doesn't remove the look-alikes ("umbrella" on the softbox stays the top absent). Its weights and features
  were deleted (Suhan, 24 Dec).
- **After the VLM judge:** a model with different errors does help a little, the first accuracy change of this review to pass, but the gain is within
  noise on dev and "umbrella" on the softbox fools it too. Environment: `~/Radiance/third_party/vlm_venv` (136 MB, borrows torch from the
  `owlv2` env; `semantics/scripts/setup_vlm_env.sh` on the branch).

## 38. Held-out test pool4, and src_open's broken poses (24 Dec 2026, intellisense08)

**The shipped `src_open` splat is broken: don't use it.** Its office bays look alike, and COLMAP registered 164 of the 267 photos one bay (6.7 m) too far
along the corridor, so the splat holds two overlaid copies of the room. Proof: the one ArUco marker on the floor is placed at (0.03, 0.00) by 47 photos
and at (0.25, 6.70) by 18, each to ~3 cm, and the camera path jumps 6.0–6.8 m between consecutive video frames. backroom, flightroom and mid_gate have no
jumps of that kind.

**`src_open_fixed`** is a new scene with those photos moved back by the rigid transform measured from the marker (yaw 2.7°, corners agree to 1 cm; photo 0202 left out),
`semantics/scripts/fix_src_open_poses.py`. Splat trained with the usual settings (run `2026-12-24_162025`, 504,755 Gaussians, 30 min): held-out photos 20.3 dB vs
19.1 dB; picks of one object from different photos now agree to a few cm (were up to 7 m apart). Lifted, with OWLv2 features. `src_open` itself is unchanged.

**pool4** (`docs/phase5_queries/build_pool4.py`, frozen `f1a4877`): 92 present, 164 absent, decision rule frozen with it. Left out: folding chairs (more
instances than were placed) and a boulder (box missed it). **Result: the VLM judge is confirmed**, 72 · 2 · 7 vs 69 · 3 · 16 (SEMANTIC_EXPERIMENTS.md §4z).

**Adopted as the default on 24 Dec (Suhan): §39.**

## 39. The VLM judge is part of the default goal check (24 Dec 2026, intellisense08, Suhan's decision)

**Rule.** OWLv2 re-ranks the top 5 as before. If peak × OWLv2 × σ(contrast) is under 0.0373 the goal is rejected at once. Otherwise Qwen3-VL-2B sees the goal's
crops from the same photos, and the goal is accepted if that score × mean P(yes) of the best two views ≥ 0.0373 (`Settings.judge`, `judge_threshold`).
In the result, `verify.accept_score` and `threshold` are the ones that decided; `owl_score` is the score without the judge; `judge` has P(yes) per view.

**How it runs.** `radiance_semantics/judge.py` (kitchen) makes the crops and starts `semantics/baselines/vlm_server.py` in
`~/Radiance/third_party/vlm_venv` as a child process: CPU only, ~8 GB of RAM, ends with the CLI or Galley's worker. Used by `figs/semantic_query.py`, `evaluate`,
Galley's worker and so by Fly to. The kitchen env is unchanged.

**If it isn't there** (another machine) or fails, the old check decides at 0.072 and the result says so (`judge.available: false`, a warning in the CLI and Galley);
after a failure it is retried after 5 min. Install: `semantics/scripts/setup_vlm_env.sh` (needs the `owlv2` env; 4 GB of weights).

**Switching it off:** `semantic_query.py --no-judge`, `evaluate --no-judge`, Galley ▸ Semantics ▸ Query ▸ VLM judge. An explicit `--accept-threshold` also means without
the judge.

**Checked:** the integrated code reproduces the pool4 experiment exactly (72 · 2 · 7, 0 of 256 decisions differ, 99 asked). CPU time: ~12 s for a goal it is
asked about, 0 s otherwise, plus ~10 s to load once. `evaluate` over many queries: `RADIANCE_JUDGE_DEVICE=cuda` (~0.4 s per query, 4 GB; one GPU job at a time).
"Query all" in Galley takes ~12 s per accepted goal with it on.

## 40. Critical review against the source papers, and the fixes (30 Dec 2026, intellisense08, from `d0a93fc`)

`docs/SEMANTIC_PIPELINE_CRITIQUE.md`: ranked weaknesses, measurements, a self-check of the findings, and suspicions that were checked and dropped.
Accept decisions of the default query are unchanged (folded dev without the judge: 65 / 60 / 1 / 0). Changed:

- **Approach point** (`query.find_approach`, on; `Settings.approach_search`): when the camera-side point has less than 0.15 m clearance or cannot see the object, the nearest usable point is taken.
  Over 215 right goals: tight 53 → 0, overlapping the scenery 26 → 0, object mostly hidden in rendered depth 43 → 12 (exact test; first reported as 36 → 3 with 15 cm of slack). Candidates gain `sees_goal` and `approach_moved`.
  **Flown** (30 Dec, `fly_purple_foam_mat`): 35/43, all 43 end within 0.29 m and none touches the scenery. But the drone's level camera has the object mostly out of its image at the
  approach point on 64 of 215 goals (81 before): below or above the frame on 54, a check `sees` did not make.
- **Object in the drone's image** (31 Dec, `query.view_share`, `Settings.min_view` 0.5, `good_view` 0.75): the approach point must have at least half of the object inside the level camera's frame and unobstructed
  (4 cm grid of solid Gaussians; agrees with rendered depth on 94 to 96 % of 2,978 views, the line test on 73 %). Object mostly not in the image: 84 without a search, 68 with the 30 Dec one, **9 now** of 215; none is tight.
  95 goals move (median 1.08 m, largest 3.3 m) and 57 end more than 1.5 m from the object (37 before): a level camera sees low objects only from further back. Candidates gain `view`. Accept decisions unchanged (65 / 60 / 1 / 0).
  Fly to now also checks each route with the end hover included (refused routes 12 → 1 of 97).
  **Flown** (31 Dec, `fly_purple_foam_mat_view`, the same instruction): all 43 flights end with at least half of the mat in the image (0 of 43 with the 30 Dec point), 0.04 to 0.10 m from the goal, none touches
  the scenery; 30/43 by the usual pass against 35/43, all failures timing (sign test p = 0.30).
- **Clearer approach points** (1 Jan 2027, `Settings.good_gap` 0.25 m): a point with less than 0.25 m of clearance now moves to a clearer one; until then 0.15 m was enough to stay. The search looks for 0.30 m and then gives way
  in steps of 5 cm, not straight to 0.15 m. 0.25 m comes from 520 stored flights: 99 % came at most 0.24 m closer to the scenery than their end point, so 0.15 m would be touched by 19 % of them, 0.25 m by 0.8 %, 0.30 m by 0.6 %.
  Of 215 right goals, **46 → 5** have less than 0.25 m; 41 points moved (median 0.32 m, largest 1.43 m), none lost clearance or the view of its object, and as many as before (57) end more than 1.5 m from it. `gap_ok` still means 0.15 m.
  Accept decisions unchanged (65 / 60 / 1 / 0). Details in `SEMANTIC_PIPELINE_CRITIQUE.md`.
- **Clear routes** (1 Jan 2027, `figs/route_plan.py`, Fly to only): up to three via points, planned so that the smooth path flown keeps 0.30 m where it can. Of 215 goals, **68 → 3** have a route with less than 0.15 m somewhere and 160 → 71 less than 0.25 m, at the same length;
  through solid Gaussians 18 → 1. Flown 2 Jan (`fly_swivel_chair`, three via points): 42/43 on schedule, no contact. `SEMANTIC_PIPELINE_CRITIQUE.md`, "Clear routes".
- **Judge load timeout** 60 → 180 s: a load from a cold disk takes 83 s, so the first query after a reboot silently lost the judge.
- **Fly to** stops on an incomplete goal check and refuses exclusions, relations, picks and distances (GALLEY_UI.md §6).
- **Colour check** (`--judge-colour`; **on in Fly to only**, Suhan, 30 Dec; off in the query CLI and Galley's splat editor): on 48 phrases of pools 2 to 4 it lets 2 of 144 swapped colours reach 0.2 instead of 71, and rejects 3 right phrases.
