# AGENTS.md — Radiance FYP (`Radiance-Environment-Setup`)

> Guide for human teammates and AI coding agents working on **Team Radiance** (CSE, University of Moratuwa):
> **Language-guided goals for simulation-trained visuomotor drone policies**, built on Stanford MSL's **SOUS-VIDE / FiGS**.

For session-specific lab-host rules and the latest day-to-day status log, also read [`CLAUDE.md`](CLAUDE.md) and [`docs/HANDOVER.md`](docs/HANDOVER.md).

---

## 1. Project Overview & Architecture

The system connects **four major pillars** into an end-to-end pipeline from a phone video of a room to language-specified 3D drone navigation and visuomotor policy training:

```text
Phone Video (+ ArUco marker)
   │
   ▼  1. figs/figs_pipeline.py (14 steps; kitchen conda env)
Metric 3D Gaussian Splat (nerfstudio splatfacto + SO3xR3 pose refinement)
   │
   ├──▶ 2. figs/semantic_pipeline.py + semantics/radiance_semantics/
   │        • 2D Teachers: OpenCLIP ViT-B/16 7-scale crop pyramid (3 scale groups) + DINOv2 ViT-S/14
   │        • 3D Lift (default): training-free alpha-blend lifting via gsplat backward pass (32-ch chunks)
   │          (Alternative backend: FMGS hash-grid field — trained & evaluated, dropped as default)
   │        • 2D Verification cache: OWLv2 per-frame box embeddings (owlv2 env) + splat depth maps
   │        • Query (CPU): LERF relevancy (struct+ negatives, floor 0.50) → 0.1 m voxel clustering
   │          → OWLv2 re-rank (top 5) & COCO-80 contrast acceptance (≥ 0.072)
   │          → 3D Goal + horizontal standoff approach point (1.0 m) + clearance check
   │
   ├──▶ 3. ui/ (Galley — FastAPI backend + React/Three.js Win7-ribbon UI)
   │        • Serial single-GPU SQLite job queue (wraps CLI scripts; scripts remain source of truth)
   │        • CPU-only course geometry/MinTimeSnap preview (`figs/course_tools.py`)
   │        • Long-lived CPU semantic query worker (`figs/semantic_worker.py`)
   │        • 3D Course Editor + 3D Splat Editor (relevancy heatmap, picking, Send to course)
   │
   └──▶ 4. figs/svnet_pipeline.py (6 steps; calls upstream sousvide unchanged)
            • Expert Viper MPC rollouts → observe → train histNet → train commNet → deploy Maverick
            • [CURRENT BLOCKER]: Pipeline runs end-to-end, but student Maverick does not fly yet (9.43 m error).
            • Phase 6 (language-generated courses → SV-Net cohorts) waits on a flying student.
```

### Current State (as of 11 Dec 2026)

| Subsystem | Status | Headline Fact |
|---|---|---|
| **FiGS capture → splat → expert flight** (`figs_pipeline.py`) | Working & validated | 14 resumable steps; 4 GB GPU trains with `--cache-images cpu` (2.36 GB peak); Viper expert tracks `backroom/circuit` to 0.034 m max error. |
| **Galley Web Console** (`ui/`) | Working (Phases 0–4 + Sem UI done; Phases 5–6 TODO) | FastAPI + React 19 Win7 ribbon UI (light/dark Aero theme), 3D Course Editor, 3D Splat Editor, chunked uploads + Google Drive import. |
| **Semantic Goal Grounding** (`radiance_semantics`) | **Paused at dev ceiling** (7 Dec default on `main`) | Per-query-scale CLIP pyramid lift + `struct+` negatives + floor `0.50` + OWLv2 goal check (`peak × OWLv2 × σ(contrast) ≥ 0.072`). Dev: 60/67 accepted right, 1 wrong, 2.2% of 139 absents. Held-out `pool2`: 44/55 right (8/10 new objects, 36/45 phrasings), 2/20 absents. Held-out `pool3`: 42/52 phrasings, 4/168 (2.4%) absents. |
| **SV-Net Visuomotor Student** (`svnet_pipeline.py`) | **Pipeline works; policy fails to fly** | `p4_smoke` (1 Oct, `data_alpha`, 49 min): Viper expert 0.001 m mean error; Maverick student **9.43 m mean error** (16% within 0.3 m), 7× commNet train/test loss gap. Next: diagnose videos → observation-path audit → `p4_beta` (`data_beta`). |
| **Phase 6 (Instructions → Courses → SV-Net)** | **Not started** | Gated on SV-Net flying reliably on manual courses first. |

---

## 2. Repository Map

| Path | Role |
|---|---|
| `setup_scripts/` | `install_figs.sh` (12 resumable install steps + final verification), `install_semantics.sh` (adds OpenCLIP 2.24 + `radiance_semantics` to `kitchen` under frozen constraints), `verify_figs.sh` (`--quick`, `--semantics`), `apply_overlay.sh`. |
| `figs/` | Resumable CLI drivers: `figs_pipeline.py` (capture→flight), `svnet_pipeline.py` (SV-Net cohorts), `semantic_pipeline.py` (teachers/lift/FMGS/owl), `semantic_query.py` (CLI query/eval), `semantic_worker.py` (CPU JSON-lines daemon), `course_tools.py` (geometry/MinTimeSnap preview/32-byte `.splat` export). `sousvide_overlay/` holds mirrored configs & `SOUSVIDE_REF` (`a2400aa`). |
| `semantics/radiance_semantics/` | Core semantic Python package: `cameras.py`, `render.py`, `probe.py`, `teachers.py`, `lift.py`, `store.py`, `query.py`, `verify.py`, `evaluate.py`, `annotations.py`, `paths.py`, `models.py`, `env_check.py`, and `fmgs/` (`field.py`, `losses.py`, `train.py`, `bake.py`, `diag.py`). |
| `semantics/baselines/` | Third-party baseline adapters in isolated conda envs (`owlv2`, `occamlgs`, `ludvig`): `export_scene.py`, `owl_features.py`, `langsplat_features.py`, `occam_lift.py`, `vocab_coco80.txt`, env setup scripts. |
| `semantics/scripts/` | 33 diagnostic, annotation, freezing, threshold-fitting, and ablation scripts (`annot_tools.py`, `pool_freeze.py`, `gt_amend.py`, `owl_eval.py`, `recalibrate.py`, `absent_threshold.py`, `h1_lookalike.py`, `h2_prior.py`, `h3_rerank.py`, `siglip_*.py`, `sam_grow.py`, `thin_diag.py`, `fine_crops_pilot.py`, `scale_rule.py`, `eval_config.py`, etc.). |
| `semantics/tests/` | 13 pytest files (110 CPU test cases). |
| `ui/backend/galley/` | FastAPI app (`app.py`), SQLite single-GPU `JobRunner` (`jobs.py`, `db.py`), Pydantic config round-tripper (`configs.py`), `CourseTools` (`course.py`), `SemWorker` client (`semworker.py`), `semantics.py`, `svnet.py`, `pipeline.py`, `tfevents.py`, `videos.py`, `drive.py`, `settings.py`. |
| `ui/backend/tests/` | 10 pytest files + `conftest.py` (118 test cases). |
| `ui/frontend/` | React 19 + Vite 7 + TypeScript + Three.js/R3F UI. `dist/` is **committed** to git (rebuild with Node ≥ 20 after editing `src/`). Pure unit tests in `tests/*.test.ts` (22 tests); headless Chromium E2E in `tests/e2e/`; splat renderer visual diff in `tests/compare/`. |
| `ui/deploy/` | Machine path resolver (`host.sh`), host bring-up (`bringup.sh`), and real-GPU hardware gate scripts (`phase1_gate.sh`–`phase4_gate.sh`, `phase2_train_probe.sh`, `sem0_gate.sh`–`sem4_gate.sh`). |
| `ui/machines/` | Machine profiles (`dummy.toml`, `intellisense08.toml`). |
| `docs/` | Authoritative documentation: `SEMANTICS.md` (status & detailed logs §1–§35), `SEMANTIC_EXPERIMENTS.md` (consolidated tables), `SEMANTICS_PLAN.md` (P0–P6 roadmap), `GALLEY_UI.md` (UI architecture & upstream traps §7), `HANDOVER.md`, `PROJECT_CHRONICLE.md`, `FiGS_pipeline_script_guide.md`, `phase5_queries/` (frozen JSON query sets & builders), `phase5_results/`, `report/` (LaTeX + PDF reports). |
| `Research notes/` | Paper notes (`FMGS.md`, `LUDVIG.md`, `Occams_LGS.md`) and raw experiment bundles (`experiment results/2026-10-*`, `2026-12-*`). |

---

## 3. Environments, Coordinate Frames & Critical Invariants

### Isolated Environments (NEVER mix these!)

| Environment | Location | Purpose | Pinning / Guard Rules |
|---|---|---|---|
| **`kitchen`** (conda, Python 3.10) | `<FIGS_ROOT>/miniconda3/envs/kitchen` | FiGS, SousVide, nerfstudio, `radiance_semantics`, all `figs/*.py` | **ALWAYS activate via `source <FIGS_ROOT>/figs_env.sh`** (sets `ACADOS_SOURCE_DIR`, `LD_LIBRARY_PATH`, `PYTHONNOUSERSITE=1`). Never just `conda activate kitchen`. Pinned ABI: `torch==2.1.2` (cu118), `nerfstudio==1.1.4`, `gsplat==1.0.0`, `tinycudann==2.0`, `numpy<2`, `timm==0.6.7`, `open_clip_torch==2.24.0`, `huggingface_hub<1.0`. **Never `pip install` without `--no-deps` + constraints** (`python -m radiance_semantics.env_check`). |
| **Galley backend** (`uv` venv) | `ui/backend/.venv` | FastAPI + uvicorn + pytest | Completely separate from `kitchen`. Launches `figs/*.py` via `bash -c 'source figs_env.sh; exec ...'`. |
| **`owlv2`** (conda, Python 3.10) | `<FIGS_ROOT>/miniconda3/envs/owlv2` | `semantics/baselines/owl_features.py` (GPU) & `siglip_score.py` | `torch 2.3.1+cu121`, `transformers 4.44.2`, offline HF cache at `~/Radiance/third_party/hf_cache`. Created by `semantics/baselines/setup_owlv2_env.sh`. |
| **`occamlgs`** (conda, Python 3.10) | `<FIGS_ROOT>/miniconda3/envs/occamlgs` | `langsplat_features.py` (SAM ViT-H) & `occam_lift.py` | `torch 2.2.2+cu118`, LangSplat SAM fork, OccamLGS gsplat 1.4.0 fork. |
| **`ludvig`** (conda, Python 3.11) | `<FIGS_ROOT>/miniconda3/envs/ludvig` | LUDVIG baseline (scripts on branch `origin/semantic/LUDVIG`) | `torch 2.4.0+cu118`, `diff-gaussian-rasterization`, `simple-knn`. |

### Critical Technical Invariants & Known Traps

1. **Coordinate frames**:
   - **Splat / `transforms.json` frame**: OpenGL-like world, **z-up**.
   - **Course / FiGS frame**: **z-down** (NED/FRD-style): `course = (x, -y, -z)` (180° rotation about X; self-inverse in `query.to_course` / `figs_pipeline.splat_to_course`). Annotations (`queries.json`) and `semantic_goal` are always in the **course frame**.
   - **gsplat camera convention**: OpenCV (`x` right, `y` down, `z` forward); `render.viewmat_from_c2w` converts nerfstudio OpenGL `c2w` → OpenCV `w2c`.
2. **Refined camera poses**: `splatfacto` trains with `--pipeline.model.camera-optimizer.mode SO3xR3`, which nerfstudio only applies during `self.training`. `cameras.optimized_c2w()` applies it explicitly (+4.22 dB PSNR on `backroom`). Exception: `mid_gate` renders 0.72 dB *worse* with refined poses, so its tables use `--poses raw` (`$RADIANCE_POSES=raw`).
3. **gsplat 1.0.0 channel limit**: Forward accepts ≤ 512 channels, **backward accepts only ≤ 32** (`render.GRAD_CHUNK = 32`). `render_features()` chunks grad-requiring tensors automatically (29 passes/image for CLIP 512 + DINO 384 + 1 weight pass).
4. **Row alignment & staleness key**: Semantic tables (`clip.f16`, `clip_scales.f16`, `dino.f16`, `weight.f32`, `geom.f32`, `pca_rgb.u8`) and Galley's 32-byte `.splat` export both sort Gaussians with `figs/course_tools.py:splat_order()` and verify an `order_sha`. Cache/staleness key is `<run>-<ckpt_stem>-<int_mtime>` across `.splat`, semantic tables, and OWLv2 depth maps.
5. **Single active model per scene**: FiGS fails if more than one `config.yml` exists under `gsplats/workspace/outputs/<scene>/`. Archive older runs to `_archive/<scene>/` (Galley or `--archive-old`).
6. **Course JSON traps**:
   - **No integer cells in `fo`**: FiGS `KF_to_TpFO` silently replaces JSON integers (e.g. `0` from JS `JSON.stringify(0.0)`) with the previous cell's value. Galley writes explicit floats, `figs_pipeline.py` refuses integer cells, and `/api/courses/{name}/lint` flags them.
   - **MinTimeSnap SLSQP stall**: Overly short segment durations blow up snap cost ($1/\Delta t^7$) and cause SLSQP to halt on the initial guess while reporting success (`course_fast_segments` flags legs > 5 m/s).
   - **Keyframes `t` are only a starting guess** when Viper's `kT > 0`.
7. **Upstream SousVide traps**:
   - `compute_flight_metrics` computes `np.linalg.norm(P[i] - Pd, axis=0)` (wrong axis — not a Euclidean distance to the path!). `svnet_pipeline.py` preserves upstream's values as `upstream_tte`/`upstream_pp` and computes true per-point distance (`_tte_per_point`). Note upstream still uses its buggy TTE to pick `commNet`'s best checkpoint during in-loop eval!
   - `Pilot()` resumes existing weights from disk unless `--fresh histNet|commNet` archives them first.
   - `commNet` with in-loop evaluation peaks at **6.8 GB VRAM** (requires an ≥ 8 GB card like `intellisense08`, cannot run on 4 GB `dummy`).
8. **OWLv2 precision**: `owl_features.py` MUST run in **fp32** (fp16 autocast shifted logits by up to 3.0).
9. **tiny-cuda-nn on Turing (`sm_75`, RTX 2080)**: 192-dim single `HashGrid` fails to launch; `FieldConfig.split=2` splits 24 levels into two 12×8 grids (resolved automatically by `fmgs/diag.py`).
10. **GPU & Host Discipline**: One GPU job at a time (check `nvidia-smi` and `curl -s localhost:8800/api/health`). Long runs (> few min) go in `tmux` with redirected logs. Never stop Galley while a job is running. Never commit multi-GB artifacts (`gsplats/`, checkpoints, teachers, tables, videos); **do** rebuild and commit `ui/frontend/dist/` whenever `ui/frontend/src/` changes.

---

## 4. How the Semantic System Works (Default 7 Dec 2026 Pipeline)

1. **2D Teacher Extraction (`teachers.py`, GPU, ~31–53 min/scene)**:
   - OpenCLIP `ViT-B-16` (`laion2b_s34b_b88k`) on a 7-scale sliding crop pyramid (5% to 50% of image short side, 50% stride), resampled onto a common grid (`cell_frac = 0.025`, ~71×40 cells) and grouped into 3 scale groups (`clip_s0`: <15%, `clip_s1`: 15–40%, `clip_s2`: >40%) plus their mean (`clip`).
   - DINOv2 `vits14` dense patch tokens (`dino_width = 896`, 384-d).
   - Cached in `semantics/teachers/<10-char-sha>/` (resumable per frame).
2. **Training-Free Alpha-Blend Lifting (`lift.py`, GPU, ~17–23 min/scene for 3 scale groups + DINO)**:
   - Because Gaussian splat rendering is linear in per-Gaussian features $I(p) = \sum_i w_i(p) f_i$, taking the gradient of $L(f) = \sum_p \langle \text{render}(f)_p, F_{2D}(p) \rangle$ at $f = 0$ computes the exact blend-weighted numerator $\sum_{v,p} w_i(v,p) F_v(p)$ in one backward pass per 32-channel chunk, and $\nabla \sum_p \text{render}(\mathbf{1})_p$ gives the denominator $\sum_{v,p} w_i(v,p)$ (Occam's LGS / LUDVIG estimator).
   - Rows are exported in `splat_order()` and L2-normalised (`store.py`). Unseen Gaussians have exact `weight == 0` and zero vectors.
3. **Offline OWLv2 Cache (`semantic_pipeline.py --only owl`, GPU, ~0.5 s/frame)**:
   - `owl_features.py` (`owlv2` env, fp32) saves top 1,500 boxes by objectness per frame (`boxes`, fp16 unit `emb`, `shift`, `scale`), since image-side features are query-independent.
   - `annot_tools.py:render_depths` saves 320-px splat depth maps per training camera for occlusion filtering.
4. **Online Query & Goal Verification (`query.py` + `verify.py`, CPU, ~1–3 s warm)**:
   - Encode query + `struct+` canonical negatives (`object, things, stuff, texture, ceiling, wall, floor, ceiling light, window`).
   - Compute LERF relevancy per Gaussian: $\text{rel}_i = \min_j \sigma(10 \cdot (s_q - s_{\text{neg}, j}))$. Pick the crop-scale group (`clip_s0..2`) with the highest `peak` (mean of top-100 valid Gaussians with opacity ≥ 0.1).
   - Adaptive threshold: $\tau = 0.50 + 0.5 \cdot \max(0, \text{peak} - 0.50)$. Select Gaussians with $\text{rel} \ge \tau$, score $(\text{rel} - \tau)\cdot\text{opacity}$, cluster with 26-connected 0.1 m voxel components (`min_gaussians = 15`), keep top 5 clusters by summed score.
   - **OWLv2 Goal Check (`verify.QueryVerifier`)**: project each candidate's 3D box into ≤ 4 unoccluded views (≥ 20° apart, centroid depth within `0.8 × z`), match OWLv2 boxes (`IoU ≥ 0.2` or ≥ 80% inside & ≥ 10% area; `enclose` clause exists as an off-by-default option), compute `score = sigmoid((<e_img, e_txt> + shift) * scale)` and **vocabulary contrast** = query logit minus max non-synonym (`cos < 0.8`) COCO-80 logit on that box (mean of best 2 views).
   - **Re-rank**: top goal = $\arg\max_k (\text{score}_k / \text{score}_0)^{0.5} \cdot \text{OWLv2}_k$.
   - **Accept**: report goal iff $\text{peak} \times \text{OWLv2} \times \sigma(\text{contrast}) \ge 0.072$.
   - **Approach & Clearance**: horizontal 1.0 m standoff toward cameras that viewed the cluster, clipped to the inset camera waypoint box; gap = distance to 5th-nearest SfM sparse point minus 0.19 m drone bounding sphere (feasible if ≥ 0.15 m).

---

## 5. How Testing Is Done

Testing is structured in **four layers**, separating fast CPU/mocked tests (runnable on any laptop/CI) from real-GPU hardware gates (run on `intellisense08` / `dummy`):

### Layer 1: Automated Unit & API Test Suites (CPU, No GPU Required)

| Suite | Count | Command | What Is Real vs. Mocked |
|---|---:|---|---|
| **Frontend pure modules** (`ui/frontend/tests/*.test.ts`) | 22 | `cd ui/frontend && npm test` (Node ≥ 22.6 native TS) | **100% real** pure TS modules (`hit.ts`, `model.ts`, `format.ts`, `recolor.ts`, `pick.ts`), incl. 1 M-Gaussian latency checks (<1000 ms recolor, <200 ms pick). |
| **Semantics package** (`semantics/tests/`) | 110 cases (13 files) | `cd semantics && CUDA_VISIBLE_DEVICES= python -m pytest -q tests` (`kitchen` env; 49 pure-numpy/scipy tests run on plain Python 3 without torch) | **Real** math/algorithms (`query`, `verify`, `evaluate`, `store`, `lift` on CPU `reference` renderer, `fmgs` CPU `TorchHashGrid` training + OOM ladder, `semantic_worker.py`, `semantic_pipeline.py` owl plumbing, nerfstudio `SO3xR3` + `get_viewmat` parity). **Mocked**: CLIP/DINO/OWLv2 model weights, gsplat CUDA (`FakeGsplat` enforcing 32-ch grad limit). |
| **Galley backend** (`ui/backend/tests/`) | 118 cases (10 files) | `cd ui/backend && [GALLEY_TEST_CONFIGS=<root>/SousVide/configs] .venv/bin/python -m pytest -q` | **Real** FastAPI `TestClient`, SQLite WAL `DB`, `JobRunner` spawning real `bash` + Python subprocesses, `os.killpg` cancellation, WebSocket streaming, `figs_pipeline.sh()` `\r` progress handling, `tfevents.py` against real `tensorboardX`, real `ffmpeg/ffprobe`, HTTP Range Drive resume against local `ThreadingHTTPServer`, `SemWorker` crash/timeout recovery. **Mocked**: `fake_pipeline.py`, `FAKE_TOOLS`, `FAKE_SVNET`, `FAKE_SEM_PIPELINE`, `FAKE_WORKER`. |

### Layer 2: Browser E2E & Visual Renderer Checks (Cloud / Dev Machine with Playwright)
- `ui/frontend/tests/compare/compare_splat.py`: renders 3,000 synthetic anisotropic Gaussians in headless Chromium (SwiftShader) and pixel-diffs vendored `SplatMesh` against `@react-three/drei` `<Splat>`.
- `ui/frontend/tests/e2e/run_e2e.py` & `run_e2e_p4.py`: boots real Galley backend + built `frontend/dist` against a synthetic 120k-Gaussian room (`synth.py`) with stand-in workers and drives full browser flows (query, heatmap, click-picking, annotate, Send to course, Course 3D splat, Build FMGS, linked-camera Compare).

### Layer 3: Numerical & Environment Verification Probes (GPU Host)
- `radiance_semantics.env_check`: snapshots/compares ABI-sensitive packages (`torch`, `nerfstudio`, `gsplat`, `numpy`, `timm`).
- `radiance_semantics.probe`: verifies 4 exact mathematical identities on real CUDA gsplat (linearity, finite-difference gradients, alpha = blend-weight sum, 32-ch chunked 64-ch backward parity) + benchmarks VRAM/ms.
- `radiance_semantics.cameras`: verifies refined-pose PSNR ≥ raw-pose PSNR (`-0.05` dB tolerance) and writes visual comparison strips.
- `owl_features.py --check`: verifies manual fp32 dot-product logits match `Owlv2ForObjectDetection` to `8e-6`.
- `fmgs/train.py` & `semantic_pipeline.py`: hashes Gaussian tensors AND checkpoint `.ckpt` SHA-256 before/after training to prove the splat is strictly frozen.
- `setup_scripts/verify_figs.sh [--quick] [--semantics]`: 19–25 checks covering imports, binaries, CUDA matmul, tiny-cuda-nn, gsplat, optional CLIP/DINO/probe smoke, and optional full headless flight notebook execution.

### Layer 4: Real-GPU Hardware Gate Scripts (`ui/deploy/`)
Each implementation phase is closed by an automated end-to-end GPU gate script (run in `tmux`; pass `SKIP_PULL=1` when testing local edits):
- **Galley / FiGS / SV-Net**: `bringup.sh`, `phase1_gate.sh` (API/queue/cancel), `phase2_train_probe.sh` (4 GB GPU splat training probe), `phase3_gate.sh` (course geometry/MinTimeSnap/lint/browser-JSON flight), `phase4_gate.sh` (end-to-end `p4_smoke` SV-Net cohort via Galley queue).
- **Semantics**: `sem0_gate.sh` (env/probe/cameras), `sem1_gate.sh` (teachers+lift+5 dev queries ≥ 4/5), `sem2_gate.sh` (API + warm query latency + `.splat` parity), `sem3_gate.sh` (phrase → course → real GPU expert flight < 0.3 m error + `--check` browser half), `sem4_gate.sh` (FMGS probes + 200-step smoke + 4,200-step GPU run < 8 GB + checksum parity).

### Known Testing & Pipeline Caveats (Verified in Code Audit)
- `sem2_gate.sh:108` still asserts warm query latency `< 1000 ms`, which can fail now that OWLv2 verification is on by default (~1–3 s/query); `sem2`/`sem3`/`sem4_gate.sh` still inline the older centroid+candidate-box hit rule rather than `hit_box`.
- `phase1_gate.sh` and `phase2_train_probe.sh` hardcode `dummy` paths instead of sourcing `host.sh`.
- `install_figs.sh` has subtle `--redo` gotchas (`do_acados` and `do_tcnn` return early if `libacados.so` exists / `import tinycudann` succeeds), and `sousvide` + `transformers` are installed manually outside `install_figs.sh`.
- `figs_pipeline.py` does not chain step markers (unlike `svnet_pipeline.py` and `semantic_pipeline.py`); `semantic_pipeline.py` does not hash `--poses` in markers, and switching backends re-triggers the `owl` step.
- `ui/machines/dummy.toml` binds `host = "0.0.0.0"` (despite `docs/GALLEY_UI.md` saying both profiles bind loopback).
- Backend caches `RelevancyCache` (`app.py`) and `_geo` (`course.py`) lack thread locks under concurrent requests.

---

## 6. How Experimentations Are Done

All semantic experiments are documented in [`docs/SEMANTIC_EXPERIMENTS.md`](docs/SEMANTIC_EXPERIMENTS.md) (always name methods by technique, **never** by legacy A/B/C shorthand) and logged chronologically in [`docs/SEMANTICS.md`](docs/SEMANTICS.md) §12–§35, with raw JSON/CSV/LaTeX bundles in `docs/phase5_results/` and `Research notes/experiment results/`.

### Experimental Protocol & Tooling
1. **Annotation**: 3D ground-truth centroids placed from training photos via `annotations.py locate` (initially SfM sparse points; later dense splat-depth picks via `scripts/annot_tools.py` checked across 4 unused views). 40 objects ≥ ~0.5 m also carry 3D bounding-box extents (`boxes`) verified as wireframes in 3 spread views.
2. **Dataset Freezing**: Query pools live in `docs/phase5_queries/<scene>_<set>.json`, split deterministically by object group (keeping synonyms together) via `scripts/pool_freeze.py split`, committed to git with a `"status": "frozen <date>"` header *before* any model runs on them, and installed into each scene's `semantics/queries.json` via `pool_freeze.py install --set <name>`.
3. **One Canonical Scorer**: `python -m radiance_semantics.evaluate --scene <s> --set <set> [--split dev|test] --variants <V> [--no-verify]`.
   - Writes `semantics/<run>/eval/<set>/<variant>.json` (never overwrites `phase5` results).
   - Scores both **old rule** (`hit`: GT point inside candidate box + 0.3 m pad, OR centroid ≤ 0.75 m from GT point) and **box rule** (`hit_box`: old rule OR centroid ≤ 0.75 m from GT 3D box, inside = 0), across all annotated instances.
   - Reports failure taxonomy (`no candidate`, `bad position` ≤ 1.5 m, `wrong object` > 1.5 m), threshold-free `neg_auroc`, `accept_curve` (`hits_at_0_absent`, `hit_auc`), and `verified` metrics (`right_goals`, `accepted_right`, `accepted_wrong`, `rejected_right`, `absent_accepted`).
4. **Controlled Comparisons & Hypothesis Testing**:
   - **Lift isolation (13 Oct)**: Our lift, LUDVIG's lift, and Occam's LGS lift were run on the **exact same Gaussians, refined cameras, cached teachers, query code, and evaluator** (proving our lift ≡ LUDVIG at cosine `1.0000` and lift choice moves ≤ 1–2 queries; 2D teachers are the bottleneck).
   - **Pre-specified ablations (9–11 Dec)**: Every post-7-Dec experiment (view selection, ImageNet contrast vocab, H1 scene inventory, H2 word prior calibration, H3 re-rank β, SigLIP AND rule, prompt ensembling, crop-scale pooling/rules, enclosing OWLv2 boxes, SAM-grown boxes, finer 2.5–3.5% teacher crops) fixed its rule on dev before inspecting outcomes, re-fit thresholds at equal false-accept rates (≤ 1%, ≤ 2%, ≤ 5% of 139 dev absents via `scripts/absent_threshold.py`), and required held-out confirmation (`pool3`) before changing defaults.

### Query Set Evolution (Crucial for Interpreting Numbers!)

| Set | Frozen Commit / Date | Composition (3 scenes: `backroom`, `flightroom`, `mid_gate`) | Role / Status |
|---|---|---|---|
| `phase1_gate` | 5 Oct | 5 present (`backroom`) | Original Phase 1 dev set (shaped `rel_alpha` & floor 0.55). Excluded from Phase 5. |
| `phase5` | `f38225b` (6 Oct; amended 7 Oct & 1 Dec) | 29 present (13 br + 16 fr), 6 absent | Original benchmark for lift/FMGS/SAM/LUDVIG/Occam comparison. Later folded into dev. |
| `pool` | `2dbadd3` (1 Dec) | Dev split: 14 present / 9 absent. Test split: 24 present / 16 absent. | **1 Dec held-out test** run once with frozen config (`0.159` threshold): pyramid 20/24 accepted right, 24/24 all-candidates, 0 wrong, 0/16 absents. **Folded into dev on 5 Dec.** |
| `folded` | 5 Dec | `phase5` + all of `pool` = **67 present / 31 absent** | Primary **in-sample dev set** (used to fit 7 Dec default: `prod` re-rank + COCO-80 contrast + `0.072` threshold). |
| `pool2` | `609c8ec` (8 Dec) | 10 `new_object` (5 physical objects × 2 synonyms), 45 `new_phrasing` of dev objects, 20 `absent` | **Held-out test**, scored once on 8 Dec (44/55 right, 2 wrong, 2/20 absents). **Now seen** (referenced during 9–11 Dec diagnostics). |
| `absent2` | `95612c7` (10 Dec) | 108 absent (36 COCO-80 names × 3 scenes) | **Dev absents** (brings dev absents to 139, establishing `0.072` ≈ 2.2% false-accept rate). |
| `pool3` | `91a99d3` (11 Dec) | 52 `new_phrasing` of dev objects + 168 `absent` (56 random ImageNet-1k artifact/food names × 3 scenes) | **Held-out confirmation test** for enclosing boxes vs default: enclosing boxes **not confirmed** (42 vs 42 right, 5 vs 4 absents); default confirmed at 2.4% absent FA. **Now seen.** |

---

## 7. Scientific Validity Assessment (Strengths & Threats to Validity)

### What Is Scientifically Strong
1. **Strict pre-registration & held-out discipline**: Frozen configs and query sets were git-committed before scoring (`f38225b`, `2dbadd3`, `609c8ec`, `95612c7`, `91a99d3`). When enclosing OWLv2 boxes won on dev (+2 right goals) but failed confirmation on `pool3`, the team **rejected the change** and kept the simpler default — textbook anti-overfitting practice.
2. **Controlled variable isolation**: Comparing Our lift vs LUDVIG vs Occam's LGS on identical inputs, isolating DINO via F-C vs F-CD, checking render width (480/720/960 px), and discovering that per-query-scale pyramid's gain at floor 0.55 was partly a floor-shift artifact (~+0.045 on all peaks including absents).
3. **Hypothesis-driven falsification & negative-result reporting**: H1 (vocabulary gap) was refuted via an oracle scene inventory; H2 (word prior) proved the prior exists (cross-scene r = 0.90–0.97) yet lifts positives and absents equally; H3, SigLIP AND, view selection, SAM-grown boxes, finer crops, and scale rules are all reported transparently.
4. **Statistical honesty**: Docs explicitly note non-significance on N=29 (sign test `p ≈ 0.25`) and wide 95% confidence intervals, and separate `new_object` from `new_phrasing` tiers.
5. **Measurement integrity**: Caught and fixed silent upstream/numerical errors before reporting (refined camera poses, OWLv2 fp16 logit drift, SousVide's `axis=0` TTE bug, MinTimeSnap SLSQP stall).

### Critical Threats to Validity & Open Gaps (Must Be Disclosed in Reports/Viva)
1. **Unproven End-to-End Thesis**: The project targets *visuomotor drone policies* (SV-Net), but only **offline 3D semantic grounding** + **2 MPC expert flights** are validated. SV-Net Maverick fails to fly (`9.43 m` error) and Phase 6 has not started.
2. **Low Scene Diversity (External Validity)**: All 3 evaluated scenes (`backroom`, `flightroom`, `mid_gate`) are Stanford MSL shipped scenes, and `flightroom`/`mid_gate` are the **same physical mocap room** with rearranged props (and `mid_gate` looks into `backroom`). **Zero custom phone-captured scenes** were evaluated (`GTN_lab_v1` folded in SfM; `intellisense_v1` had no ArUco marker).
3. **Small Effective Sample Size & Correlated Trials**:
   - In `pool2`, `new_object` contains only **5 physical objects** (10 synonym queries, and `computer monitor` already existed in `flightroom` dev) → 8/10 has a 95% Wilson CI of `[49.0%, 94.3%]`.
   - In `pool3`, **0 objects are truly unseen** (all 52 present queries reword dev objects).
   - In `absent2` (36×3=108) and `pool3` (56×3=168), the **same words repeat across all 3 scenes**. Because H2 proved word-level OWLv2 priors correlate `0.90–0.97` across scenes, these are clustered/correlated trials (e.g., `"toilet"` fired in 2 scenes; `"rugby ball"` fired on beach balls in 2 scenes), not 108 or 168 i.i.d. samples.
   - In the 1 Dec `pool` test split (24 present), 18/24 were from `mid_gate` and 6/15 test object classes overlapped dev classes from other scenes.
4. **No Remaining Unseen Test Set**: `pool` test was folded into dev; `pool2` and `pool3` are now seen. Any future semantic change requires a genuinely new scene (e.g., `src_open` or a properly captured lab room) and fresh held-out annotations.
5. **Single-Annotator & Selective Audit Bias**: Ground truth for Phase 5 / `pool` / `pool2` / `pool3` / `absent2` was largely created by a single AI annotator (`author: "claude"`) without independent inter-annotator verification. Post-hoc GT fixes (7 Oct, 1 Dec), while transparently logged and genuinely correcting SfM depth leaks, resulted from auditing **misses** more thoroughly than **hits** (potential mild upward verification bias). Also, `hit_box` accepts centroids up to **0.75 m outside** an object's 3D box — generous for cluttered benches.
6. **FMGS Loss-Scaling Caveat**: FMGS `F-CD` failed largely because unscaled unit-norm CLIP Huber (`~1e-4`) was 4 orders of magnitude smaller than DINO L2 (`~2`). Re-weighting the loss was not explored (to avoid tuning without a separate dev set), so the negative result is specifically for **FMGS's published loss weights on unit-norm CLIP**.
7. **Sparse-Point Clearance Limitation**: Drone approach clearance checks the 5th-nearest SfM sparse point minus a 0.19 m sphere. Sparse SfM can miss textureless walls, glass, netting, or thin cables; dense splat-based collision checking is not yet implemented.

---

## 8. Next Priority Thread & Working Rules for Agents

### Immediate Next Work (SV-Net — see `docs/HANDOVER.md` §1–3)
1. **Diagnose `p4_smoke` cheaply first**: inspect `SousVide/cohorts/p4_smoke/deployment_data/sim_circuit_{expert,Maverick}_{rgb,dpt}.mp4` and logs (`live_Maverick_*.jsonl`). Early divergence (<1 s) → suspect train-vs-deploy observation mismatch; later drift → suspect data/overfitting (`data_alpha` has only 4,440 samples, 7× train/test commNet loss gap).
2. **Observation-path audit**: compare `observation_generator` / `train_policy` inputs against `deploy_figs` inputs (resolution, normalization, history buffer, state order, frame). Run an offline replay of one rollout through trained `commNet`.
3. **Cohort `p4_beta`** (ask human first — ~7 h GPU, ~90 GB disk; check `198 GB` free on `intellisense08` and whether 95 GB `robustness` cohort can be removed): run `svnet_pipeline.py` with `--method data_beta`.
4. **Phase 6**: once SV-Net flies reliably on manual courses, implement `instruction.py` + `course_tools.py semantic-course` and compare manual vs. language-generated SV-Net cohorts.

### Agent Operating Rules
- **Verify environment before running anything**: never assume `intellisense08` paths exist on a dev laptop; check `hostname` and `ui/deploy/host.sh`.
- **Protect `kitchen`**: never upgrade or unpin `torch 2.1.2` / `numpy 1.x` / `gsplat 1.0.0` / `nerfstudio 1.1.4` / `timm 0.6.7`. Run `python -m radiance_semantics.env_check` after any change.
- **Run tests before committing**:
  - Frontend: `cd ui/frontend && npm test` (and `npm run build` if `src/` changed, committing `dist/`).
  - Backend: `cd ui/backend && .venv/bin/python -m pytest -q`.
  - Semantics: `cd semantics && CUDA_VISIBLE_DEVICES= python -m pytest -q tests`.
- **Keep docs synchronized**: update `docs/SEMANTICS.md` / `docs/GALLEY_UI.md` / `docs/HANDOVER.md` with date, commit hash, host, and measured numbers; always name semantic methods explicitly (never A/B/C).
- **Ask before destructive / expensive actions**: pushing to GitHub, retraining/promoting/archiving models (invalidates semantic tables & `.splat` caches), deleting cohorts/teachers/caches, modifying upstream `SousVide/src/`, or launching multi-hour GPU jobs.
