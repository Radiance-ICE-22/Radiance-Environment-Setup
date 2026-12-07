# Handover — 30 Nov 2026

For the next session (Claude Code on intellisense08, or a human). Read this, then `CLAUDE.md` (rules), then only the
sections of the docs you need. The previous handover (12 Oct) is in git history (`git show d298648:docs/HANDOVER.md`).
Name experiments by **method**, not by the old letters A/B/C (key in `docs/SEMANTIC_EXPERIMENTS.md`).

## 0. The next task

1. **Optimise the top-performing semantic methods to above 90 % accuracy** (top-1 hit rate on present objects).
2. **Enlarge the test pool**, so that "above 90 %" means something. Today it is 29 present + 6 absent objects over two
   scenes, so one query is 3.4 points and nothing measured so far is statistically significant.

Do (2) before tuning anything on (1), and keep the protocol in §3. Otherwise we would tune on the very queries we
report.

## 1. Where things stand

| Area | State |
| --- | --- |
| Semantics P0–P5 | Done. Full results, named by method: **`docs/SEMANTIC_EXPERIMENTS.md`** (one set of tables); history and every measurement: `docs/SEMANTICS.md` §13–19 |
| FMGS | Dropped 13 Oct (too heavy for the RTX 2080). Code and tables are still there; never beat the lift |
| Default lift on `main` | **Per-query-scale CLIP pyramid** (`--clip-mode scales`): 22/29, 2 absent firing |
| Best measured | **Occam's LGS pipeline on LangSplat SAM ViT-H features: 25/29 (86 %), 1 absent firing**; **LangSplat SAM ViT-H levels with our lift, skip uncovered: 24/29 (83 %), 1 absent** |
| Phase 6 (instruction → course → SV-Net) | Not started; its experiment waits on the SV-Net student flying (it doesn't; next cohort `p4_beta`, `docs/GALLEY_UI.md` §6) |
| Unpushed on `main` | `437d7f7` (SEMANTIC_EXPERIMENTS.md), `1ab17bc` (game-assets note) and this handover — **ask Suhan before pushing** |

**Branches, all pushed and none merged into `main`:**

| Branch | What it holds |
| --- | --- |
| `semantic/new` | Our region-teacher mode `--clip-mode langsplat` with `--uncovered skip\|fill`. It also carries the Occam/LangSplat baseline code (`semantics/baselines/{langsplat_features,occam_lift,install_occamlgs}.py`). **Work from here** |
| `semantic/LGS` | Occam's LGS baselines |
| `semantic/LUDVIG` | LUDVIG baselines |
| `sem/variant-b-sam` | SAM ViT-B area levels |
| `sem/variant-c-clipl` | ViT-L/14 with calibrated floor |

Whether to merge `semantic/new` into `main`, and make `langsplat` + skip the default, is Suhan's decision (§6).

## 2. The top methods today: where the misses are

Both scored on the frozen Phase 5 sets, at floor 0.55 (the hit rule is in §3).

| Query (scene) | Occam's LGS on LangSplat | LangSplat levels, our lift | Failure | Detail |
| --- | --- | --- | --- | --- |
| white bucket (backroom) | miss | miss | wrong object | top candidate 1.8 m away; peak 0.63 / 0.62 |
| keyboard (flightroom) | miss | miss | no candidate | peak 0.556 just clears τ 0.553, but no cluster reaches the 15-Gaussian minimum (`Settings.min_gaussians`) |
| floor lamp (flightroom) | miss | miss | **bad position** | centroid 0.87 / 0.83 m from the annotation (rule: 0.75 m) |
| drone gate (flightroom) | miss | miss | **bad position** | 0.97 / 1.06 m |
| water jug (flightroom) | hit | miss | **bad position** | 0.757 m (just over 0.75) |
| absent "ceiling fan" (backroom) | fires | fires | false positive | probably a real look-alike in the room |

**What this means:**
- The top methods already recognise almost everything.
- **Three of the five misses are localisation near-misses** on thin or tall objects (floor lamp, drone gate, water jug). Our annotation is one point, while those objects are 1–1.5 m across.
- One miss is a cluster-size threshold (keyboard).
- Only one is a genuine recognition error (white bucket).

So the cheapest gains are in **ground truth and clustering, not new features**. Fixing the three near-misses alone would
put Occam's pipeline at 27/29 (93 %) and ours at 26–27/29. But that would be tuning on the test set (see §3), so these
fixes must be developed on a dev split and confirmed on fresh queries.

## 3. Evaluation protocol for the next round (keep it)

- **Freeze before tuning.** Annotate the enlarged pool, then commit it to `docs/phase5_queries/` *before* running any
  method on it (as with `f38225b`).
- **Split the pool.** Make about a third of it a dev split, and do all tuning on that (thresholds, clustering, prompts,
  centroid rules). Report the test split once, at the end. The 29 current queries have now been seen many times, so
  treat them as **dev**, not test.
- **Report post-hoc sweeps as post-hoc** (the floor sweeps in SEMANTIC_EXPERIMENTS.md §4 are).
- **Floor calibration without test queries.** Use a neutral vocabulary, as `semantics/scripts/calibrate_floor.py` did
  for ViT-L/14.
- **Hit rule:** the top candidate's box (+0.3 m) holds an annotated instance, or its centroid is within 0.75 m. If you
  change the rule (e.g. boxes, §4.1), keep reporting the old rule alongside.
- **Size target:** at least ~100 present + 20 absent objects in the test split. At 90 % that gives a 95 % interval of
  about ±6 points; 29 queries give ±11.

## 4. Ways to optimise the top methods (ranked by expected gain per effort)

**1. Ground truth and the hit rule** (no GPU)
- Annotate **extents** (a box per instance) instead of one point, for objects larger than ~0.5 m, and score
  "centroid inside the box, or within 0.75 m of it".
- Re-check the floor lamp, drone gate and water jug annotations by reprojection. Their annotation points sit on the
  shade, one bar of the frame, and the jug's near face.
- Verify the absent set: "ceiling fan" (backroom) and "recycling bin" (flightroom) fire for every method.
- Code: `semantics/radiance_semantics/annotations.py` (`instances`, `locate`, `locate_depth`), `evaluate.py`
  (`score_instances`). Galley's editor mirrors the rule in `ui/frontend/src/pages/SplatEditor.tsx` (`isHit`).

**2. Clustering and centroids** (`query.py`, CPU)
- Make `min_gaussians` (15) adaptive to object size or voxel count. The keyboard has selected Gaussians but no cluster
  of 15.
- Compute the centroid on the high-relevancy core (e.g. top 50 % by score), or as a medoid. The current
  score-weighted mean is pulled along thin objects.
- Try DBSCAN or HDBSCAN instead of 0.1 m voxel connected components for thin structures (gates, lamps).
- Fuse candidates across LangSplat's three levels.

**3. Recognition** (CPU at query time, unless noted)
- Prompt ensembles ("a photo of a {}", "a {} in a lab").
- Scene-specific or extended canonical negatives.
- A **CLIP ViT-L/14 crop re-ranker on the top-5 candidates**: render or crop the candidate from the best training view,
  re-score it with a larger CLIP. Small GPU cost.
- Per-level selection rules (Occam gains +2 from level choice; ours gains 0).

**4. Fusion**
- Combine the LangSplat-level table with the per-query-scale pyramid table at query time (max or mean relevancy, or
  rank fusion). They miss different queries (the pyramid hits hose reel and moving box with a higher peak).

**5. Better 2D masks** (GPU-heavy)
- SAM 2 or HQ-SAM masks for LangSplat features, or a finer level split.
- LangSplat extraction already costs ~5 GPU-h per scene on the 2080, so budget for it.

**6. Speed, not accuracy**
- Occam's centre-pixel lift as our fast option: 30 s instead of 20 min, ±1 query (`semantics/baselines/occam_lift.py`).

Measure each change on the dev split, keep a per-query diff, and record every result in `docs/SEMANTIC_EXPERIMENTS.md`,
named by method.

## 5. Enlarging the test pool

**a. More queries on the existing scenes** (backroom, flightroom). Aim for ~30 present + 5 absent per scene. Add:
- small objects;
- more multi-instance classes, now with the splat-depth tool: the ladders, tripods, foam pillars and stools left out
  before;
- more synonyms;
- relational phrases, kept separate.

How to annotate:
- Use `python -m radiance_semantics.annotations --scene <s> locate --depth <frame> <u> <v> …` (GPU, splat depth), with
  2+ views per instance.
- Reproject every point into another photo to check it. The scratch helpers `grid.py` and `reproj.py` were in the old
  scratchpad and are gone; they're about 40 lines each: a labelled pixel grid, and a projection with `frame_camera`.
- Splat depth is reliable on mocap scenes (flightroom), and on SfM scenes only where the splat is clean.
- See-through objects (ladders, tripods) need a pick on a solid part, checked from two views.

**b. Two new scenes already on the host, with trained models but no semantics:**

| Scene | Content | Frames |
| --- | --- | --- |
| `mid_gate` | The MSL flight room (same room as flightroom, another day and layout): office chairs, beach ball, stools, whiteboards, foam pillars, PVC gates, ladders, armchair, round table, floor lamp, red cup, water jug, garden cart, log stumps, tool chest, black bins | 300 |
| `src_open` | An open-plan robotics lab, a different building: TVs, monitors, blue lounge chairs, an orange robot, cardboard boxes, standing desks, whiteboard, backpacks, glass offices | 267 |

- Both are upstream samples, with poses from `post_filter_poses.pt`; Galley reports them loadable.
- **Check first** that their frames are metric (they should be: FiGS flies them) and that `semantic_pipeline.py
  --scene <s> --backend lift` loads them (`cameras` step).
- mid_gate shares objects with flightroom, so report it separately as well as pooled.
- Cost per scene:
  - CLIP pyramid teachers: ~30–50 min.
  - LangSplat features: ~5 GPU-h.
  - Lift: ~20 min.
  - Disk: ~7–10 GB of LangSplat cache, plus 2 GB per table.

**c. Our own scene.** Re-shoot the intellisense lab with the ArUco marker (DICT_4X4 id 0, 0.18 m) visible in 30+
frames spread through the clip. Use linear (not fisheye) lens mode and HDR off. The 29 Jul footage had no marker
(verified on the 4K original).

**Disk: 226 GB free (86 % used).** About 137 GB of old variant teachers and tables could go (SAM ViT-B teachers 37 GB;
the `fmgs*` variant tables and `*_train` dirs), but **ask Suhan first**. Keep the LangSplat caches (`teachers/4f4bdb1a08`:
9.7 / 7.2 GB) and the SAM ViT-B mask cache (`sam_masks_vitb_p32`).

## 6. Decisions waiting for Suhan (don't decide alone)

1. Merge `semantic/new` and make `langsplat` + skip the default lift (one line in `default_clip_mode`), or keep the
   per-query-scale pyramid, or wait for the optimisation round.
2. Adopting box annotations and the new hit rule (keep reporting the old one too).
3. Disk cleanup of the old variant artefacts (§5).
4. Merging or closing the other branches; then remove the worktrees `~/Radiance/rese-b` and `~/Radiance/rese-c`.
5. Phase 6: a rule-based vs LLM instruction parser; whether sparse-point clearance is enough for the collision metric.
6. The intellisense re-shoot as our own scene.

## 7. Where things are on the host

**Tables** in `SousVide/gsplats/workspace/<scene>/semantics/<run>/`
(backroom `2026-09-26_190524`, flightroom `2026-09-29_163855`):

| Table | Method |
| --- | --- |
| `lift` = `lift_ms` | Per-query-scale CLIP pyramid |
| `lift_pyr` | Averaged CLIP pyramid |
| `lift_sam`, `lift_sam2` | SAM ViT-B unfilled; area levels with fallback |
| `lift_clipl` | ViT-L/14 |
| `lift_ls`, `lift_lsfill` | LangSplat SAM ViT-H levels with our lift, skip / fill |
| `lift_occamfull` | Occam's LGS pipeline on LangSplat features |
| `lift_ludvig*`, `lift_occam{pyr,ms}` | Lift baselines |
| `fmgs*` | FMGS (dropped) |

Evaluations are in `<run>/eval/` (Phase 5 set) and `<run>/eval/<set>/` (other sets).

**Teacher caches** in `<scene>/semantics/teachers/<tag>`:

| Tag | Method |
| --- | --- |
| `d7a30d7264` | Averaged pyramid |
| `9c437cce68` | Per-query-scale pyramid |
| `96588ef160` | SAM ViT-B unfilled |
| `d869f497f5` | SAM ViT-B area levels |
| `f38313b31f` | ViT-L/14 |
| `4f4bdb1a08` | LangSplat SAM ViT-H. `~/Radiance/third_party/langsplat_features/<scene>` symlinks here |

**Third-party code and environments**
- `~/Radiance/third_party/{LangSplat,OccamLGS,ludvig,segment-anything-langsplat,checkpoints}`.
- Conda envs `occamlgs` and `ludvig` in `~/Radiance/figs/miniconda3/envs/` (never install into `kitchen`). Activate
  with `source semantics/baselines/env.sh occamlgs` from a `semantic/new` checkout.

**Run scripts** (scratch, not in the repo): `~/Radiance/third_party/run_*.sh`.
- `run_occam_full.sh` covers LangSplat features → Occam lift → export → evaluate.
- `run_ls_teacher.sh` covers `--clip-mode langsplat --table-suffix _ls --uncovered skip|fill`.
- **Never edit a script while it runs.**

**Results and reports**
- `Research notes/experiment results/2026-10-1{3,4,6}_*` (raw, csv, scripts, report each).
- `docs/phase5_results/teacher_variants_final_2026-10-08/`.
- Frozen query sets in `docs/phase5_queries/`.
- Node 22 for frontend builds: `export PATH=~/Radiance/tools/node/bin:$PATH`.

## 8. Commands

```bash
source ~/Radiance/figs/figs_env.sh && cd ~/Radiance/Radiance-Environment-Setup
nvidia-smi; curl -s localhost:8800/api/health                          # before any GPU work (one GPU job at a time)
git checkout semantic/new                                             # region-teacher code + baselines live here
(cd semantics && CUDA_VISIBLE_DEVICES= python -m pytest -q tests)      # semantics tests (CPU)
(cd ui/backend && .venv/bin/python -m pytest -q)                       # Galley tests
# evaluate the top methods (CPU, from semantics/)
python -m radiance_semantics.evaluate --scene flightroom --variants L-C@occamfull L-C@ls L-C@lsfill
# post-hoc floor sweep (CPU)
CUDA_VISIBLE_DEVICES= python semantics/scripts/floor_sweep.py --out /tmp/fs.json --tables Occam=lift_occamfull LS=lift_ls
# a new scene's tables (GPU, in tmux with a log): pyramid teachers + lift, then LangSplat region teachers
python figs/semantic_pipeline.py --scene mid_gate --backend lift
python figs/semantic_pipeline.py --scene mid_gate --backend lift --clip-mode langsplat --table-suffix _ls --uncovered skip
```

## 10. Progress, 30 Nov evening (branch `semantic/pool`, off `semantic/new` + main; nothing pushed)

**Metric for false positives.** `evaluate.accept_curve` and `semantics/scripts/accept_curve.py`: hits vs absent firing
as a stricter acceptance threshold sweeps over each query's fixed top candidate. Reports hits at 0 and at ≤ 10 % absent
firing and hit_auc, and records carry `split` / `kind` / `group`. On the old 29 + 6 the best method keeps only 19–20
hits at 0 absent firing (SEMANTIC_EXPERIMENTS.md §4b). Report this curve, not one floor.

**Enlarged pool, frozen 30 Nov, before any method was run on it** (`docs/phase5_queries/<scene>_pool.json`, set `pool`,
picks in `pool_picks/`, installed into each scene's `queries.json` by `scripts/pool_freeze.py`; backups
`queries.before_pool_2026-11-30.json`):

| Scene | Present | Absent (hard negatives: look-alikes, other scenes' objects) | dev / test (present + absent) |
| --- | --- | --- | --- |
| mid_gate | 27 (incl. 6 synonyms; multi-instance: log stump, black bin, whiteboard) | 8 | 9+3 / 18+5 |
| flightroom | 8 (microwave, paper plate, drone, black bag, log stump + synonyms) | 9 | 3+3 / 5+6 |
| backroom | 3 (model airplane, beach ball + synonym) | 8 | 2+3 / 1+5 |
| **total** | **38** | **25** | 14+9 / **24+16** |

The split is by object group (synonyms share a split), seed 20261130, a third dev. The old 29 + 6 are dev too. **The
test split is still far below the ~100 + 20 target**: next are src_open (the hardest: almost every class also stands
behind the lab glass) and more on the existing scenes, as a second frozen file per scene (`<scene>_pool2.json`).

**How the pool was annotated** (`semantics/scripts/annot_tools.py`, replaces the lost grid/reproj helpers):
`sheet` (contact sheets, also used to verify absence, every 3rd frame), `tile` (four photos with full-resolution pixel
grids), `batch` (splat-depth placement of many objects in one model load, ~25 s; held-out frames are skipped) and
`check` (crops around each placed point in 4 views it was **not** picked in). Every present object was picked in 1–4
views and checked in 4 others. Picks more than ~9 m away, and picks on thin or see-through parts, are unreliable and
were dropped.

**Left out on purpose:** stepladders, PVC gates and tripods (picks through rungs hit the wall; instance counts not
verified), stools (count incomplete), foam pillars, doors. Office chairs, monitors and drones also stand behind
the netting/windows in flightroom and mid_gate, so those classes are never absents there, and the present ones carry a
note.

**Ground-truth problems found in the dev set (old phase5 queries), to verify and amend with dated notes:**
- backroom "white bucket": several white buckets are visible (frames 19, 79, 193/217) but one is annotated, and its
  miss was "wrong object, 1.8 m away". It may be a hit on an unannotated bucket.
- backroom "recycling bin": there seem to be two blue bins (139/265 tall with a bag, 199/223 by a chair).
- backroom "glass door cabinet": glass-door wall cabinets line several walls, but one is annotated.
- flightroom "drone gate": 3+ PVC gates (0240, 0256, 0272), but one is annotated; its miss was "bad position".
- flightroom "computer monitor": a second monitor stands on the workbench behind the netting (out of the flight area).

**mid_gate tables (started 30 Nov 17:3x in tmux `midgate`, log `~/Radiance/third_party/logs/mid_gate_tables.log`,
script `~/Radiance/third_party/run_mid_gate.sh`; a teammate's CIFAR job shares the GPU, ~2.7 GB):** per-query-scale
pyramid teachers (~40 min, 7.7 s/frame) + lift + export, then LangSplat SAM ViT-H region teachers (~5 h) + our lift
(`lift_ls`, skip), then the Occam's LGS lift on the same features (`lift_occamfull`). No evaluation in the script:
score the dev split first.
**Status 30 Nov 18:50:** step 1 done (`lift` table, 265,631 rows, teachers 39 min, lift 7 min). The LangSplat step ran out of memory (SAM ViT-H peaks ~5.1 GB, and the teammate's job holds 2.7 GB of the 8 GB). Steps 2–5 now wait in tmux `midgate_ls` (`run_mid_gate_ls.sh`, log `logs/mid_gate_ls.log`) until that process (pid 149909) has exited and ≥ 6 GB is free. It checks every 5 min, gives up after 36 h, and never touches other processes. **Paused 30 Nov ~19:00 at your request** (the teammate's job needs ~8 h more): the waiting session was stopped before anything ran, so no LangSplat output exists yet. To resume: `tmux new -d -s midgate_ls 'bash ~/Radiance/third_party/run_mid_gate_ls.sh > ~/Radiance/third_party/logs/mid_gate_ls.log 2>&1'` (it still waits for pid 149909 to exit and ≥ 6 GB free). **Resumed 1 Dec 12:14** with the GPU free: LangSplat features at ~42 s/frame (peak 6.2 GB), so 300 frames take ~3.5 h; then our lift, the Occam export and lift, and the table export. Expected done around 16:00–16:30.

**mid_gate uses RAW poses.** Its cameras gate failed: on this 2024 upstream checkpoint the SO3xR3-refined poses render
worse than transforms.json's (60 views: 22.64 vs 23.36 dB; 30 views: 22.77 vs 23.40 dB; corrections 1.6 cm / 0.4°
mean). New `semantic_pipeline.py --poses refined|raw` (default refined, so backroom/flightroom are unchanged) sets
`RADIANCE_POSES` for every step (`lift.views_from_pipeline`, `export_scene.py`, `annotations.locate_depth`). In raw mode
the gate is inverted (raw must render at least as well), and `lift.json` records `poses`. The pool's mid_gate picks
were placed with refined-pose depth renders; the poses differ by ~2 cm, which is negligible against the 0.75 m hit
radius.

**1 Dec, ground truth, box rule and OWLv2 (SEMANTIC_EXPERIMENTS.md §4c–4f; all dev, test still unrun):**
- **Box rule adopted** (Suhan): `hit_box` sits next to the old `hit` everywhere (query, evaluate, accept_curve). 40 extents
  are annotated. Galley's `SplatEditor.tsx` `isHit` still uses the old rule only. To change that, rebuild `ui/frontend/dist`.
- **Ground truth:** backroom "white bucket" moved 1.84 m to the real bucket. The jug is accepted for "water bottle". The
  second model airplane was added to the backroom pool. My 30 Nov suspicions of several bins / gates were wrong (one each).
- **Structure negatives** ("ceiling", "wall", "floor" [+ "ceiling light", "window"]) stop the backroom ceiling-fan false
  positive for every method.
- **Dev now:** all three methods reach **38/43 (88 %)** at floor 0.55 under the box rule, and 40/43 (93 %) at floor 0.50.
  At floor 0.50 the **rank mean of peak relevancy and the OWLv2 verifier score** keeps 35–36 hits with no absent
  object firing, against 25–33 by peak alone.
- **Next:**
  1. Freeze one configuration on dev: floor 0.50, struct+ negatives, peak × OWLv2 or a fixed linear fit of the two.
  2. Run the test split once (`evaluate --split test`, `owl_eval.py` with a test switch) and report it next to dev.
  3. Then the larger pool (src_open, more queries); the test split is still only 24 + 16.
  4. Wire the verifier into Galley's worker: CPU only, but it needs the OWLv2 text tower, i.e. `transformers` in
     Galley's own venv or a small text-embedding service.
- **Envs and artefacts:** conda env `owlv2` (`~/Radiance/third_party/setup_owlv2_env.sh`; caches in
  `~/Radiance/third_party/{hf_cache,pip_cache}`); `<scene>/semantics/owlv2/{frames,depth,texts.npz}` (~0.5–0.8 GB per scene).

**1 Dec, TEST split run once** (config frozen in `2dbadd3`, SEMANTIC_EXPERIMENTS.md §4g; 24 present / 16 absent):
- **Pyramid, floor 0.50:** 24/24 correct goals with every candidate accepted.
- **With the OWLv2 verifier at the frozen dev threshold:** 20/24 (pyramid, LangSplat) and 19/24 (Occam), with 0 wrong goals
  and 0/16 absents accepted.
- **Threshold-free:** 23/24 pyramid hits before the first absent object fires (hit_auc 0.995).
- **Floor 0.55 with peak acceptance** (structure negatives): 22/24, 2/16 absents firing. The old default with LERF's 4 negatives was not run on test.

The test set is still small and mid_gate-heavy. Next:
- enlarge the pool (src_open, more queries per scene) for a second, larger frozen test;
- recalibrate the acceptance threshold on the bigger dev set;
- decide (Suhan) whether floor 0.50 + structure negatives + the verifier become the default query, and the default lift;
- put the verifier and the box rule into Galley.

**Summary report (1 Dec):** before/after comparison tables for this round: https://claude.ai/artifact/FDpFZTQz98CMofDyCFmXQ4 (private until shared).

**Experiment report (4 Dec):** how every method was run, individual and comparative results, with rendered relevancy examples from real training photos: https://claude.ai/artifact/SdtFrZVuHpZ3bonEEPfg7N (private until shared). Figures: `semantics/scripts/report_figures.py` with `docs/report/experiments_2026-12-04/figures_spec.json` (mid_gate needs RADIANCE_POSES=raw).

**7 Dec, the recalibrated system is the default (Suhan), and `semantic/pool` is merged into main.**
- **Defaults:** `query.Settings` uses floor 0.50 and struct+ negatives (LERF's 4 are kept as `query.LERF_NEGATIVES`).
- **The OWLv2 goal check** is `verify.QueryVerifier` (`verify_result`, `OwlTextEncoder`). The encoder is OWLv2's text
  tower, on CPU, from kitchen's transformers 4.45.2 with the local HF cache; it matches the owlv2 env to 2e-7, so no new
  dependencies. The COCO-80 vocabulary is encoded at load. The check runs in `figs/semantic_query.py` (`--no-verify`,
  `--accept-threshold`; in `--eval` a rejected goal counts as a miss) and in `figs/semantic_worker.py`.
- **Galley:** `QueryReq.verify` / `accept_threshold`; the editor shows Goal found / Not found, an OWLv2 column and the
  candidate's contrast; Compare tags accepted / rejected. `dist` is rebuilt.
- **Check:** the default path over the folded dev set gives 65/67 right goals, 60 accepted, 1 wrong, 5 right goals
  rejected and 0/31 absents, identical to §4h.
- **Not done:**
  - Galley not tried in the browser yet;
  - `SplatEditor.tsx` `isHit` still uses the old rule;
  - no semantic_pipeline step for OWLv2 features: run `owl_features.py --scene` (owlv2 env, GPU) for a new scene;
  - `evaluate.py` still scores relevancy only (no verification). (SEMANTIC_EXPERIMENTS.md §4h).** The 1 Dec test split was folded into dev
(Suhan), giving 67 present / 31 absent. There is no held-out test now; leave-one-scene-out (LOSO) gives the transfer
estimate. src_open is on hold.
- **New in code:**
  - `query.fused_relevancy` (per-row mean of several tables);
  - `run_query(..., rel=)`;
  - the verifier's vocabulary contrast (`OwlVerifier(vocab=…)`; COCO-80 list in `baselines/vocab_coco80.txt`, encoded
    with `owl_features.py --texts-file`);
  - `owl_eval.py --split devtest` and fused tables (`pyramid+langsplat`);
  - `scripts/owl_contrast.py` and `scripts/recalibrate.py`.
- **Proposed config** (`docs/phase5_queries/recalibrated_config_2026-12-05.json`):
  - pyramid, floor 0.50, struct+ negatives;
  - goal = argmax over the top 5 of (cluster score ratio)^0.5 × OWLv2;
  - accept when peak × OWLv2 × sigmoid(contrast) ≥ 0.072.
- **Results:**
  - 65/67 right goals (97 %);
  - 60/67 accepted at the threshold, with 1 wrong goal and 0/31 absents;
  - LOSO 60 / 1 wrong / 1 absent;
  - the 1 Dec frozen config scores 53 / 0 / 0 on the same set.
- **Left:**
  - floor lamp → light stand and drone gate → wrong PVC structure (both flightroom);
  - five right goals rejected (tripod, upholstered chair, Cheerios, black bin, softbox).
- **Next:**
  - Suhan's call on the defaults;
  - a new frozen test (pool2 or src_open) to confirm, since everything here is in-sample;
  - Galley integration, which now also needs `vocab.npz` per scene.


## 9. Rules that bit us (all of them are in CLAUDE.md)

- **Pushing.** Ask Suhan before every push. Commit with `git -c user.name="Platinum-Saber" -c user.email="sansikasuhan5@gmail.com"`,
  because the shared account has no git identity.
- **GPU.** One job at a time. Long runs go in tmux with a log file. Don't stop Galley while a job runs. The lab has
  power cuts (lightning, 6 Oct). FMGS checkpoints resume; LangSplat extraction is resumable.
- **Kitchen env.** Nothing goes in without `--no-deps`, the constraints file (`~/Radiance/kitchen_constraints_2026-10-06.txt`)
  and a torch re-check; ask first.
- **Shared account.** Stay inside `~/Radiance` and `~/.local/share/galley`. Ask before deleting runs, caches or captures.
- **Wait loops.** A background wait must also stop if the thing it watches disappears (e.g. its tmux session ends);
  one looped for 1.5 h on 6 Oct.
