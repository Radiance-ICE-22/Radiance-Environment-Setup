# Handover — 7 Dec 2026

For the next session (Claude Code on intellisense08, or a human). Read this, then `CLAUDE.md` (rules), then only the
doc sections you need. The previous handover (30 Nov, with the 1–7 Dec progress log) is `git show 843e27a:docs/HANDOVER.md`.
Name experiments by **method**, never by the old letters A/B/C (key in `docs/SEMANTIC_EXPERIMENTS.md`).

## 0. State in one paragraph

The **recalibrated semantic query is the default on `main`** (Suhan, 7 Dec). It runs the per-query-scale CLIP pyramid
lift, LERF relevancy with struct+ negatives, a relative floor of 0.50, voxel clusters, then the **OWLv2 goal check**.
The check re-ranks the top 5 clusters by (score ratio)^0.5 × OWLv2 and accepts when
peak × OWLv2 × σ(COCO-80 contrast) ≥ 0.072. On the folded dev set (67 present / 31 absent queries over backroom,
flightroom and mid_gate), it finds 65/67 right goals and accepts 60, with 1 wrong goal accepted and 0/31 absent
objects accepted. Leave-one-scene-out gives 60 / 1 wrong / 1 absent. All of this is **in-sample**: the 1 Dec test
split was folded into dev, and there is no held-out test now. A portfolio scrollytelling page about this
architecture is being built on Suhan's laptop from the bundle in `docs/portfolio/semantic_architecture/`.

## 1. Where things stand

| Area | State |
| --- | --- |
| Default query (`main`, `8aa71b6`) | Floor 0.50, struct+ negatives (`query.NEGATIVES`; LERF's 4 kept as `query.LERF_NEGATIVES`), OWLv2 goal check `verify.QueryVerifier`. It runs in the CLI (`figs/semantic_query.py`, `--no-verify`, `--accept-threshold`) and in Galley's worker. Config record: `docs/phase5_queries/recalibrated_config_2026-12-05.json`; results: SEMANTIC_EXPERIMENTS.md §4h |
| Default lift | Still the **per-query-scale CLIP pyramid** (`--clip-mode scales`). LangSplat SAM ViT-H levels (`semantic/new`) are unmerged; that is Suhan's call |
| Galley | The editor shows Goal found / Not found, an OWLv2 column and the contrast; Compare tags accepted / rejected; `dist` is rebuilt. **Not yet tried in a browser** (Galley wasn't running on 7 Dec) |
| Tests | Semantics: 101 pass (CPU, kitchen). Galley backend: 116 pass, 1 skipped |
| Portfolio bundle | Committed and pushed (`843e27a`): BRIEF.md, content, charts, figures, point cloud and papers. **Uncommitted on the host:** the splat view (`build_splat.py`, `data/backroom.splat` 17 MB, `data/backroom_relevancy.bin` 3.2 MB, `data/backroom_splat.json`) and the BRIEF.md section on it. Suhan copies the data with scp; the 17 MB `.splat` stays out of git |
| Phase 6 (instruction → course → SV-Net) | Not started. It waits on the SV-Net student flying (it doesn't; the next cohort is `p4_beta`, `docs/GALLEY_UI.md` §6) |
| Pushed | `main` = `origin/main` at `843e27a`; `semantic/pool` at `8aa71b6` (merged into main) |

**Branches** (pushed, not merged unless noted):

| Branch | What it holds |
| --- | --- |
| `semantic/pool` | Merged into `main` (box rule, extents, OWLv2 verifier, recalibration). Can be deleted once Suhan agrees |
| `semantic/new` | LangSplat region teachers `--clip-mode langsplat --uncovered skip\|fill`, Occam/LangSplat baseline code |
| `semantic/LGS`, `semantic/LUDVIG` | Occam's LGS and LUDVIG baselines |
| `sem/variant-b-sam`, `sem/variant-c-clipl` | SAM ViT-B area levels; ViT-L/14 (worktrees `~/Radiance/rese-b`, `rese-c`) |

## 2. What is left on the default system (the misses)

On the folded dev set, 7 of 67 present queries don't end in an accepted right goal:

| Query (scene) | What happens | Likely fix |
| --- | --- | --- |
| floor lamp (flightroom) | Goal goes to a light stand; rejected | Thin/tall object: localisation. Try the LangSplat lift or fusing with it, or a vertical-extent prior |
| drone gate (flightroom) | Goal goes to the wrong PVC structure, **accepted** (0.103). The only wrong goal | Several near-identical PVC gates; multi-instance answers instead of one goal |
| tripod (backroom), upholstered chair, Cheerios, black storage bin, softbox | Right goal, **rejected** by the goal check | OWLv2 scores the views low (small, occluded or see-through). Better view selection or more views |

- The acceptance threshold 0.072 sits just above the backroom **"ceiling fan"** absent, at 0.0718. One query sets it,
  so it is fragile; a larger set would move it.
- Fused relevancy (pyramid + LangSplat, mean or max) and the `prodc` rule did **not** help (§4h).

## 3. What's left to do (ranked)

1. **A new held-out test.** Everything measured since 5 Dec is in-sample. Annotate a frozen set *before* looking at
   results: more queries on the existing scenes ("pool2"), or `src_open`. **Suhan put src_open on hold (5 Dec)**, so
   ask before starting it. Keep the protocol in HANDOVER 30 Nov §3 (`git show 843e27a:docs/HANDOVER.md`), plus the
   box hit rule.
2. **Galley in the browser.** Start Galley (`./run_ui.sh restart` when no job runs), open the splat editor on backroom
   and check Goal found / Not found for "red tool chest" (accepted 0.234), "toaster" (rejected 0.035) and "hose reel"
   (re-ranked from relevancy #2).
3. **Small code gaps:**
   - `ui/frontend/src/pages/SplatEditor.tsx` `isHit` still uses the old centroid rule. Move it to the box rule
     (`hit_box`), then rebuild `dist` with Node 22.
   - No `semantic_pipeline.py` step builds the OWLv2 frame features. A new scene needs
     `owl_features.py --scene <s>` in the `owlv2` env (GPU). Without them the check reports "unavailable" and the
     query falls back to relevancy only. Add a pipeline step that shells out to the owlv2 env.
   - `radiance_semantics.evaluate` scores relevancy only. The verified numbers come from `scripts/owl_eval.py` +
     `scripts/recalibrate.py`. Fold the verifier into `evaluate` so there is one scorer.
4. **The misses in §2,** in order of gain: the five rejected right goals (view selection), then the floor lamp, then
   the drone gate.
5. **Portfolio page** (Suhan's laptop session): it builds from BRIEF.md. If the host-side data changes, re-run the
   generators in BRIEF.md §5 and copy the outputs again.
   - Decide whether the splat-view files get committed. They are uncommitted now; the 17 MB `.splat` should stay out.
   - Commit `build_splat.py` and the BRIEF.md change.
6. **SV-Net / Phase 6:** cohort `p4_beta` (GALLEY_UI.md §6). The Phase 6 semantic-course experiment waits on it.

## 4. Decisions waiting for Suhan (don't decide alone)

1. The default lift: keep the per-query-scale pyramid, or merge `semantic/new` and use LangSplat levels + skip.
2. The next test pool: src_open (on hold) or pool2 on the existing scenes. Its size and annotation budget.
3. Whether to commit the portfolio splat-view files (`backroom_relevancy.bin` 3.2 MB, json, script). The `.splat` is
   delivered by scp.
4. Branch cleanup: delete `semantic/pool` (merged), and merge or close the variant branches and their worktrees.
5. Disk cleanup of the old variant teachers and tables (~137 GB; **199 GB free, 87 % used, on 7 Dec**).
6. Phase 6: a rule-based vs LLM instruction parser; whether sparse-point clearance is enough for the collision metric.
7. Re-shooting the intellisense lab with the ArUco marker as our own scene.

## 5. Key numbers (folded dev, 67 present / 31 absent)

| Configuration | Right goals | Accepted right | Wrong accepted | Absents accepted |
| --- | --- | --- | --- | --- |
| **Default since 7 Dec** (floor 0.50, struct+, re-rank, contrast, 0.072) | 65 | **60** | 1 | 0 |
| 1 Dec frozen config (floor 0.50, struct+, OWLv2 without contrast) | — | 53 | 0 | 0 |
| Same, LOSO thresholds | — | 60 | 1 | 1 absent |

1 Dec held-out test (24 present / 16 absent, before the fold): pyramid 24/24 right goals; with the verifier, 20/24 at
0 wrong and 0/16 absents. Older method comparisons on the 29-query Phase 5 set: SEMANTIC_EXPERIMENTS.md.

## 6. Where the 5–7 Dec work is

- **Code:**
  - `semantics/radiance_semantics/query.py`: `NEGATIVES`, `LERF_NEGATIVES`, `table_relevancy`, `fused_relevancy`,
    `run_query(rel=)`;
  - `verify.py`: `OwlVerifier(vocab=)`, `OwlTextEncoder`, `verify_result`, `QueryVerifier`;
  - `figs/semantic_query.py`, `figs/semantic_worker.py`;
  - `ui/backend/galley/semantics.py`;
  - `ui/frontend/src/pages/SplatEditor.tsx`, `SplatCompare.tsx`, `ribbonSpec.ts`.
- **Scripts:** `semantics/scripts/{owl_eval,recalibrate,owl_contrast,neg_sweep,report_figures}.py`,
  `semantics/baselines/{owl_features.py,vocab_coco80.txt}`.
- **OWLv2 artefacts:** the `<scene>/semantics/owlv2/{frames,depth,texts.npz,vocab.npz}` per scene. The env is `owlv2`
  (`~/Radiance/third_party/setup_owlv2_env.sh`). The HF cache is `~/Radiance/third_party/hf_cache`; kitchen reads the
  text tower from it with `HF_HUB_OFFLINE=1`.
- **Results:** `Research notes/experiment results/2026-12-05_recalibration/` (owl_devtest_c / fused_c, recal_*.json,
  logs) and `2026-12-01_test_split/`.
- **Reports** (private artefacts until shared):
  - 1 Dec summary: https://claude.ai/artifact/FDpFZTQz98CMofDyCFmXQ4
  - 4 Dec experiment report: https://claude.ai/artifact/SdtFrZVuHpZ3bonEEPfg7N
  - Plan: https://claude.ai/code/artifact/d12ee1d2-3737-424f-bca9-6827f3e195aa
- **Portfolio bundle:** `docs/portfolio/semantic_architecture/` (BRIEF.md is the spec; generators `build_*.py`;
  scratch runner `~/Radiance/third_party/run_portfolio_figs.sh`).

## 7. Commands

```bash
source ~/Radiance/figs/figs_env.sh && cd ~/Radiance/Radiance-Environment-Setup
nvidia-smi; curl -s localhost:8800/api/health                          # before any GPU work (one GPU job at a time)
(cd semantics && CUDA_VISIBLE_DEVICES= python -m pytest -q tests)      # 101 semantics tests (CPU)
(cd ui/backend && .venv/bin/python -m pytest -q)                       # Galley tests
python figs/semantic_query.py --scene backroom "red tool chest"        # default query with the OWLv2 goal check
python figs/semantic_query.py --scene backroom --no-verify "toaster"   # relevancy only
# verified evaluation + threshold fit over the folded dev set (CPU)
CUDA_VISIBLE_DEVICES= python semantics/scripts/owl_eval.py --split devtest --out /tmp/owl.json.gz
CUDA_VISIBLE_DEVICES= python semantics/scripts/owl_contrast.py /tmp/owl.json.gz --vocab <vocab_coco80.npz> --out /tmp/owl_c.json.gz
python semantics/scripts/recalibrate.py /tmp/owl_c.json.gz --rules prod --scores poc
# OWLv2 frame features for a new scene (GPU, owlv2 env, in tmux with a log)
conda activate owlv2 && python semantics/baselines/owl_features.py --scene <scene>
```

Check each script's `--help` before use; the flags above are the ones the 5 Dec runs used.

## 8. Where things are on the host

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

## 10. Rules that bit us (all of them are in CLAUDE.md)

- **Pushing.** Ask Suhan before every push. Commit with `git -c user.name="Platinum-Saber" -c user.email="sansikasuhan5@gmail.com"`,
  because the shared account has no git identity.
- **GPU.** One job at a time. Long runs go in tmux with a log file. Don't stop Galley while a job runs. The lab has
  power cuts (lightning, 6 Oct). FMGS checkpoints resume; LangSplat extraction is resumable.
- **Kitchen env.** Nothing goes in without `--no-deps`, the constraints file (`~/Radiance/kitchen_constraints_2026-10-06.txt`)
  and a torch re-check; ask first.
- **Shared account.** Stay inside `~/Radiance` and `~/.local/share/galley`. Ask before deleting runs, caches or captures.
- **Wait loops.** A background wait must also stop if the thing it watches disappears (e.g. its tmux session ends);
  one looped for 1.5 h on 6 Oct.
