# Handover — 8 Dec 2026 (state after the 7 Dec work)

For the next session (Claude Code on intellisense08, or a human). Read this, then `CLAUDE.md` (rules), then only the
doc sections you need. The previous handovers: 7 Dec morning `git show 358f92b:docs/HANDOVER.md`; 30 Nov (with the
1–7 Dec progress log) `git show 843e27a:docs/HANDOVER.md`.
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

Later on 7 Dec the three small code gaps were closed (SEMANTICS.md §20): `radiance_semantics.evaluate` now runs the goal
check and reproduces 65 / 60 / 1 / 0 on `--set folded`, the pipeline has an `owl` step for a new scene's OWLv2 features,
and Galley's "Query all" uses the box rule. Galley was checked in the browser (goal check as expected) and gained a
**dark Aero theme** (View ▸ Theme, or the title-bar button). Everything is pushed (`main` = `origin/main` at `645ac52`).
The next real work is a **new held-out test** (§3.1) and the **misses** (§2), both waiting on Suhan's choices in §4.

## 1. Where things stand

| Area | State |
| --- | --- |
| Default query (`main`, `8aa71b6`) | Floor 0.50, struct+ negatives (`query.NEGATIVES`; LERF's 4 kept as `query.LERF_NEGATIVES`), OWLv2 goal check `verify.QueryVerifier`. It runs in the CLI (`figs/semantic_query.py`, `--no-verify`, `--accept-threshold`) and in Galley's worker. Config record: `docs/phase5_queries/recalibrated_config_2026-12-05.json`; results: SEMANTIC_EXPERIMENTS.md §4h |
| Default lift | Still the **per-query-scale CLIP pyramid** (`--clip-mode scales`). LangSplat SAM ViT-H levels (`semantic/new`) are unmerged; that is Suhan's call |
| Galley | The editor shows Goal found / Not found, an OWLv2 column and the contrast; Compare tags accepted / rejected; "Query all" scores with the box rule and counts a rejected goal as no goal; the build dialog has the `owl` step. **Checked in a browser 7 Dec** (GALLEY_UI.md §1 row Sem). New: **dark theme** (View ▸ Theme Light / Dark, sun/moon button in the title bar; remembered per browser). Galley was left **running** on intellisense08 (tmux `galley`, no job) |
| Evaluation | One scorer: `python -m radiance_semantics.evaluate --set folded` runs the OWLv2 goal check (`--no-verify` for relevancy alone) and writes `metrics.verified`; `scripts/owl_eval.py` + `recalibrate.py` stay for threshold fitting |
| New scene | `semantic_pipeline.py --scene <s>` now ends with the `owl` step (OWLv2 frame features in the `owlv2` env, splat depth); env setup `semantics/baselines/setup_owlv2_env.sh` |
| Tests | Semantics: 108 pass (CPU, kitchen). Galley backend: 117 pass, 1 skipped. Frontend node tests: 22 |
| Portfolio bundle | Committed and pushed (`843e27a`, `358f92b`): BRIEF.md (with the splat-view section), `build_splat.py`, content, charts, figures, point cloud and papers. **Uncommitted on the host:** the splat-view data only (`data/backroom.splat` 17 MB, `data/backroom_relevancy.bin` 3.2 MB, `data/backroom_splat.json`). Suhan copies it with scp; the 17 MB `.splat` stays out of git |
| Phase 6 (instruction → course → SV-Net) | Not started. It waits on the SV-Net student flying (it doesn't; the next cohort is `p4_beta`, `docs/GALLEY_UI.md` §6) |
| Pushed | `main` = `origin/main` at `645ac52` (8 Dec); `semantic/pool` at `8aa71b6` (merged into main) |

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
| floor lamp (flightroom) | Goal goes to a light stand; rejected | CLIP recognition (§29): "floor lamp" fires only on 3–13 cm fragments; scale pooling and prompt ensembling worse. Lift-side only |
| drone gate (flightroom) | Goal goes to the wrong PVC structure, **accepted** (0.103). The only wrong goal | Several near-identical PVC gates; multi-instance answers instead of one goal |
| tripod (backroom), upholstered chair, Cheerios, black storage bin, softbox | Right goal, **rejected** by the goal check | OWLv2 scores the views low (small, occluded or see-through). **Better view selection tried 9 Dec, no gain**: better views lift absents just as much (SEMANTIC_EXPERIMENTS.md §4j) |

- The acceptance threshold 0.072 sits just above the backroom **"ceiling fan"** absent, at 0.0718. One query sets it,
  so it is fragile; a larger set would move it.
- Fused relevancy (pyramid + LangSplat, mean or max) and the `prodc` rule did **not** help (§4h).

## 3. What's left to do (ranked)

1. **A new held-out test.** **Made, frozen and scored once on 8 Dec ("pool2", SEMANTICS.md §21, SEMANTIC_EXPERIMENTS.md §4i): 44/55 accepted right, 2 wrong accepted, 2/20 absents accepted ("toilet").** Suhan chose pool2
   on the existing scenes, all of it test: 5 new objects (10 queries), 45 new phrasings of dev objects (report apart:
   only the wording is new) and 20 new absents. The scenes are nearly exhausted, so the truly held-out part is small;
   a size target of ~100 present needs a new scene (`src_open`, on hold) or a re-shoot.
2. **The misses in §2.** View selection for the five rejected right goals was tried on 9 Dec and gave no gain (SEMANTICS.md §22). A broader contrast
   vocabulary / other acceptance rules also gave no gain on 10 Dec (§23): dev is at its ceiling with 22 absents. The larger dev absent set
   "absent2" (108, 10 Dec, §24) puts 0.072 at a 2.2 % absent false-accept rate; Suhan kept 0.072 (10 Dec). Accepted absents
   are all look-alikes; on 11 Dec H1 (missing vocabulary) was refuted: they are OWLv2 confusions (§25); H2 (word prior) real but calibration doesn't help (§26); H3 holds for 1 of 3 wrong goals, β = 0.5 stays (§27). SigLIP third scorer (§28): no help at ~2 %, a veto gives ~0 % at −4 right goals; Suhan kept ~2 %, no SigLIP (11 Dec). Floor lamp (§29): a CLIP recognition miss for these words; pooling crop-scale groups (57 vs 60) and prompt ensembling (47) are worse. Drone gate (§30): a compositional look-alike (a rack with drones); not fixed, but OWLv2 boxes that enclose a fragment gain on dev (62 vs 60 at 2 %) but the new held-out test pool3 (§31: 52 new wordings, 168 ImageNet absents) doesn't confirm it (42 vs 42 right, 5 vs 4 absents), so the 7 Dec default stays; it holds 2.4 % false accepts on pool3. pool3 is now seen. Thin objects (§32): the lift is not the bottleneck — where the 2D teacher sees them the lift keeps them; misses come from the crop-scale choice (lamp), the teacher (drone gate) and OWLv2 fragments (tripod). SAM (§33): the pyramid matches the SAM region methods because the pyramid finds small objects (65 vs 61 right) while SAM gives whole-object extents; SAM-grown boxes in the goal check (cached masks, CPU) fix the tripod/chair/bin but lift look-alikes too (61/2 vs 60/1 at 2 %), not adopted. Finer teacher crops (§34, GPU pilot): 2.5–3.5 % crops lose context and don't recover thin objects; no full extraction. Scale-choice rules (§35: calibrated peak, floor 0.45 in the chosen group, fallback): none beats the default; the 7 Dec query is at the dev ceiling. Next:
   the drone gate.
   `evaluate --set folded --variants L-C` per scene is the scorer to use for every change (65 / 60 / 1 / 0 today).
3. **Portfolio page** (Suhan's laptop session): it builds from BRIEF.md. If the host-side data changes, re-run the
   generators in BRIEF.md §5 and copy the outputs again. Only the splat-view data files are uncommitted (§4.3).
4. **SV-Net / Phase 6:** cohort `p4_beta` (GALLEY_UI.md §6). The Phase 6 semantic-course experiment waits on it.

**Done on 7 Dec** (details in SEMANTICS.md §20 and GALLEY_UI.md §1):
- Galley in the browser: red tool chest accepted 0.234, toaster rejected 0.035, hose reel accepted 0.149 re-ranked from
  #2; "Query all" on backroom agrees with `evaluate` (15/16 accepted, 0/11 absents on phase5 + pool).
- Small code gaps: box rule in Galley's `isHit`; `owl` pipeline step; goal check in `evaluate`.
- Galley dark theme (asked for by Suhan; View ▸ Theme).

**Reaching Galley from the laptop:** `ssh -N -L 28800:127.0.0.1:8800 intellisense08`, leave it open, then
http://localhost:28800. A plain `ssh intellisense08` forwards nothing. Claude can drive Suhan's Chrome (Claude in
Chrome) only while that tunnel is up.

## 4. Decisions waiting for Suhan (don't decide alone)

1. The default lift: keep the per-query-scale pyramid, or merge `semantic/new` and use LangSplat levels + skip.
2. ~~The next test pool~~: pool2, all test (decided 8 Dec). Open: whether to start `src_open` for a larger held-out set.
3. Whether to commit the portfolio splat-view files (`backroom_relevancy.bin` 3.2 MB, json, script). The `.splat` is
   delivered by scp.
4. Branch cleanup: delete `semantic/pool` (merged), and merge or close the variant branches and their worktrees.
5. Disk cleanup of the old variant teachers and tables (~137 GB; **199 GB free, 87 % used, on 8 Dec**).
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
  - 7 Dec, later: `radiance_semantics/evaluate.py` (`select_queries`, `verified_metrics`, `--set folded`, `--no-verify`);
    `figs/semantic_pipeline.py` step `owl` (`owl_python`, `owl_command`, `step_owl`); `ui/frontend/src/splat/hit.ts`;
    tests `semantics/tests/test_pipeline_owl.py`, `ui/frontend/tests/hit.test.ts`.
  - Dark theme: `ui/frontend/src/styles.css` (every colour a variable; `:root[data-theme="dark"]` overrides),
    `main.tsx` (`Layout.theme`, `applyTheme`), `shell/Panes.tsx` (title-bar toggle), `ribbonSpec.ts` (View ▸ Theme).
- **Scripts:** `semantics/scripts/{owl_eval,recalibrate,owl_contrast,neg_sweep,report_figures}.py`,
  `semantics/baselines/{owl_features.py,vocab_coco80.txt}`.
- **OWLv2 artefacts:** the `<scene>/semantics/owlv2/{frames,depth,texts.npz,vocab.npz}` per scene. The env is `owlv2`
  (`semantics/baselines/setup_owlv2_env.sh`, moved into the repo 7 Dec). The HF cache is `~/Radiance/third_party/hf_cache`; kitchen reads the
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
(cd semantics && CUDA_VISIBLE_DEVICES= python -m pytest -q tests)      # 108 semantics tests (CPU)
(cd ui/backend && .venv/bin/python -m pytest -q)                       # Galley tests (117)
(cd ui/frontend && PATH=~/Radiance/tools/node/bin:$PATH npm test)     # frontend node tests (22); npm run build after src/ changes
python figs/semantic_query.py --scene backroom "red tool chest"        # default query with the OWLv2 goal check
python figs/semantic_query.py --scene backroom --no-verify "toaster"   # relevancy only
# verified evaluation + threshold fit over the folded dev set (CPU)
CUDA_VISIBLE_DEVICES= python semantics/scripts/owl_eval.py --split devtest --out /tmp/owl.json.gz
CUDA_VISIBLE_DEVICES= python semantics/scripts/owl_contrast.py /tmp/owl.json.gz --vocab <vocab_coco80.npz> --out /tmp/owl_c.json.gz
python semantics/scripts/recalibrate.py /tmp/owl_c.json.gz --rules prod --scores poc
# the default system's numbers (OWLv2 goal check, box rule) per scene: metrics.verified in eval/folded/L-C.json (CPU)
(cd semantics && CUDA_VISIBLE_DEVICES= python -m radiance_semantics.evaluate --scene backroom --set folded --variants L-C)
# OWLv2 frame features + splat depth for a new scene (GPU, owlv2 env via the pipeline; in tmux with a log)
python figs/semantic_pipeline.py --scene <scene> --only owl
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
