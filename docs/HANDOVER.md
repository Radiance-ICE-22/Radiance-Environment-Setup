# Handover — 11 Dec 2026: semantics paused at its dev ceiling; next is the SV-Net student

For the next session (Claude Code on intellisense08, or a human), which **starts the SV-Net thread**. Read this, then
`CLAUDE.md` (rules), then only the doc sections you need: for SV-Net, `docs/GALLEY_UI.md` §6 (Phase 4) and §7 (upstream
traps). Previous handover (8 Dec, semantics-first, with the full misses table and decisions): `git show
2113924:docs/HANDOVER.md`. Name experiments by **method**, never A/B/C (key in `docs/SEMANTIC_EXPERIMENTS.md`).

## 0. State in one paragraph

- **Semantics are done for now.** The 7 Dec default query is on `main`:
  - per-query-scale CLIP pyramid lift, struct+ negatives, floor 0.50;
  - OWLv2 goal check: re-rank the top 5, accept if peak × OWLv2 × σ(contrast) ≥ 0.072.
- **Its numbers:**
  - in-sample dev (67 present): 65 right goals, 60 accepted, 1 wrong;
  - absent objects accepted by mistake: 2.2 % of 139 on dev;
  - held-out tests, each frozen before any run and scored once: pool2 44/55 accepted right, pool3 42/52; pool3 absents
    2.4 % of 168.
- **Every query-side change tried on dev from 9 to 11 Dec lands at about +1 right / +1 wrong at the 2 % false-accept
  rate** (SEMANTICS.md §22–§35). The query is at the dev ceiling.
- **The SV-Net student does not fly.** The pipeline runs end to end through Galley: cohort `p4_smoke`, 1 Oct, 49 min, all
  six steps succeeded. But the student Maverick leaves the circuit course: per-point tracking mean 9.43 m, 16 % within
  0.3 m, against the expert's 1.7 cm max.
- **Phase 6 waits on a flying student.** Phase 6 is the semantic course → SV-Net experiment (the project's hypothesis:
  dynamic and multi-goal).
- **Everything is pushed:** `main` = `origin/main` at `2113924`. The team site radiance-ice-22.github.io was updated and
  pushed on 11 Dec (`dc2a617`).

## 1. SV-Net: where it stands

| Item | State |
| --- | --- |
| Pipeline | `figs/svnet_pipeline.py`: the notebook's steps with upstream `sousvide` unchanged (preflight → rollout → observe → train_hist → train_comm → deploy). Resumable per cohort; each step runs in its own child process |
| Galley | SV-Net pages (`#/svnet`, `#/svnet/<cohort>`): new cohort, steps, loss curves, evaluation table, videos. An SV-Net job is a Galley queue job |
| Cohort `p4_smoke` (1 Oct, intellisense08) | backroom + `circuit`, `data_alpha`, roster Maverick, expert Viper, frame carl, `nro_ds` 50, histNet 200 / commNet 300 epochs, lr 1e-4, batch 64, `comm_eval eval_single`, deploy `eval_single`. Settings: `~/Radiance/figs/.svnet_pipeline_state/p4_smoke/config.json`; results `results.json`, live losses `live_Maverick_*.jsonl`; data and videos `~/Radiance/figs/SousVide/cohorts/p4_smoke/` (7.6 GB) |
| p4_smoke numbers | rollout 3 min (111 rollouts kept, 4,440 samples, 5.41 GB); observe 42 s; histNet train 1.055 / test 1.029; **commNet 41 min, peak 6,785 MiB, train 0.00267 / test 0.0185 (7× gap)**; in-loop TTE erratic 228 → 127 → 77 → 75 → 339 → 61 → 30; deploy: expert mean 0.001 m, **student 9.43 m mean, 79.3 m max, 16 % within 0.3 m** |
| Videos | `cohorts/p4_smoke/deployment_data/sim_circuit_{expert,Maverick}_{rgb,dpt}.mp4` |
| **Diagnosis (11 Dec)** | GALLEY_UI.md §6 "Diagnosis of p4_smoke"; `figs/svnet_diagnose.py --cohort <c>` (CPU) reproduces it. **No observation mismatch** (offline replay reproduces the test loss; in-flight command error on course = test-set level). The student follows the start and drifts: 0.5 m off at 2.35 s, 1 m at 4.55 s, then falls through the floor at 7.3 s (FiGS has no collisions; that fall is most of the 9.43 m). Cause: training rollouts stay within 0.39 m of the path (p99), so it never saw how to recover; commNet overfits (test MSE 9× train, thrust R² 0.29 on test); histNet learned nothing (mass R² −0.2). `data_beta` keeps the same start perturbation (adds density, not coverage) |
| Cohort `robustness` | `cohorts/robustness/` (95 GB, 28 Sep): a pre-pipeline run on `traverse`, histNet only, no pipeline state or deployment. Origin not recorded. **Suhan: keep it (15 Dec)** |
| Disk | **31 Dec: 123 GB free (92 %)** after storing six cohorts' training images as 8 bit (`docs/SVNET_TRAINING_DATA.md`). **24 Dec: 161 GB free (90 %)** after deleting (Suhan) the rollouts and observations of `fly_loop3_legs_leg1/2` and `p6_gate_early` (136 GB) and OWLv2-large (4 GB). Earlier: `/home` 1.6 T, **107 GB free (93 %)** on 17 Dec (morning) after the three Phase 6 per-course cohorts (~120 GB); 217 GB free (86 %) earlier on 17 Dec, after deleting (Suhan) the commNet observations of Maverick_cn and Maverick_cnd in `p4_beta_wide` and `p6_sem_cart` (100 GB; rebuilt by train_comm from `p6_sem_cart`'s rollouts, or `svnet_relabel.py --src Maverick --part comm` for `p4_beta_wide`, whose `Maverick` commNet observations are kept as the source) and every FMGS table and training folder of backroom and flightroom (92 GB; FMGS dropped 13 Oct, scores in SEMANTICS.md; `--backend fmgs` queries no longer work). Kept: `robustness` (95 GB), lift variant tables (84 GB). Earlier: **105 GB free (94 %)** on 15 Dec, after deleting regenerable SV-Net data (59 GB: `p6_sem_cart` commNet observations of Maverick and Maverick_c, rollouts and observations of `p4_smoke` and `p4_wide`; rosters, deployments and results kept). `p4_beta_wide`'s observations (28 GB) are its only training data (rollouts deleted 14 Dec). Was 198 GB free on 11 Dec. `data_beta` with depth was estimated at ~90 GB |
| GPU | RTX 2080 8 GB. commNet with in-loop evaluation peaks at 6.8 GB: one GPU job at a time, and nothing else on the card. The account owner's own jobs (cifar10 under `~/NeuroPulseCo`) sometimes hold the GPU: check `nvidia-smi` and wait, don't touch them |
| Upstream methods | `data_alpha` = reps 3 × rate 3; `data_beta` = reps 10 × rate 10 (≈ 11× the samples); `data_gamma`; eval methods `eval_single`, `eval_nominal` (the notebook's, 10 full-course rollouts per save, ~10× cost), `eval_challenged`, `eval_extreme`, `eval_mocap`. Pilots: Maverick, Iceman, Jester, Rooster (students), Viper (expert) |
| Courses | `circuit`, `traverse`, `infinity`, `backroom_loop`, `flightroom_loop`, `intellisense_loop`, `button_prod`, and the semantic ones made by Galley from phrase goals: `sem_cart`, `sem_gate_red_tool_chest`, `sem_tool_box`, `sem_whiteboard` |

## 2. SV-Net: what to do (ranked; from GALLEY_UI.md §6, still current)

1. ~~Diagnose p4_smoke~~ **done 11 Dec** (table above; GALLEY_UI.md §6). ~~Observation-path audit~~ answered by it:
   no mismatch, no upstream patch needed.
2. ~~Coverage pilot~~ **done 11 Dec: cohort `p4_wide`** (method `data_alpha_wide`: start perturbation ±0.6 m and m/s in x/y,
   ±0.4 in z, ±0.15 quaternion, vs ±0.2/±0.2/±0.1; Galley job 36, 49 min). **The student flies the circuit:** per-point mean
   0.89 m (was 9.43), max 5.8 m (was 79), within 2 m until 10.95 s. It overshoots only the final stop. Per-step precision is
   unchanged (test MSE ~10× train). Table: GALLEY_UI.md §6.
3. ~~`data_beta`-sized wide cohort~~ **done 12 Dec: cohort `p4_beta_wide`** (method `data_beta_wide`, Galley job 38,
   9 h 28 min, 85 GB). **The student flies the circuit and stops:** per-point mean 0.092 m, max 0.19 m, 100 % within
   0.3 m; time-aligned max 0.43 m; ends 0.13 m from the goal at 0.1 m/s. Upstream kept the epoch-50 checkpoint.
   Table: GALLEY_UI.md §6.
3b. ~~Robustness evals~~ **done 14 Dec** (`figs/svnet_eval.py`, GALLEY_UI.md §6): on circuit the student succeeds
   9/10 under `eval_nominal`, 8/10 under `eval_challenged` (3 m position noise; the expert MPC 0/10) and 1/1
   `eval_extreme`, median 0.09 m per-point, 0.12 m from the goal. Failures are the lightest, most overpowered
   random frames (it climbs up to 1 m: histNet learns no m/kt). It fails on backroom_loop, traverse and
   sem_cart: no goal input, so a student is course-specific.
3c. **Phase 6, first semantic-course student: cohort `p6_sem_cart`** (15 Dec, GALLEY_UI.md §6). The host rebooted at
   commNet epoch 69/100; the epoch-50 checkpoint (also p4_beta_wide's best) was flown: clean flight 0.39 m per-point,
   ends 0.53 m from the goal; `eval_nominal` 2/10, `eval_challenged` 3/10 (expert 0/10). Overpowered frames climb
   away; the rest end 0.2–0.8 m off. Next (Suhan): fix histNet, finish commNet, or more data on the course.
   `p4_beta_wide/rollout_data` deleted (Suhan's OK, 57 GB).
3d. **histNet fix, first try: pilot `Maverick_c`** (15 Dec, GALLEY_UI.md §6): histNet predicts `c = 4kt/m` (the only
   observable frame parameter) and learns it (test R² 0.91 vs m 0.43 / kt 0.19). Clean flight 0.27 m vs 0.39 m, but
   `eval_nominal` 2/10 and `eval_challenged` 2/10: high-`c` frames still climb, because the expert's command is
   nf ≈ −g/c and commNet doesn't learn the division. Next (Suhan): commNet predicts nf·c and the deploy divides by ĉ
   (overlay patch), or oversample/narrow high-`c` frames. `/home` 68 GB free.
3e. **Thrust × c: pilot `Maverick_cn`** (15 Dec, GALLEY_UI.md §6): commNet's thrust label is nf·c/g (≈ −1 for every
   frame) and the deploy divides by histNet's ĉ (`figs/svnet_patches.py`, runtime patches, opt-in by the pilot key
   `"thrust_label": "nf_c"`). Same rollouts and histNet as Maverick_c: **`eval_nominal` 9/10, `eval_challenged` 8/10**
   (2/10 and 2/10 before), clean flight 0.155 m per-point (max 0.28), ends 0.25 m from the goal; every flight within
   0.54 m of the path; failures are near-misses (c 50: time-aligned max 1.05 m, end 0.60 m). The student flies
   `sem_cart`. 59 GB of regenerable SV-Net data deleted (Suhan, 15 Dec); `/home` 105 GB free.
3f. **`Maverick_cn` on circuit** (16 Dec, GALLEY_UI.md §6): trained on `p4_beta_wide`'s relabelled observations
   (`figs/svnet_relabel.py`; that cohort has no rollouts): **10/10 nominal, 10/10 challenged, 1/1 extreme** (Maverick
   9/10, 8/10, 1/1); the c 50 flight is fixed (worst 0.48 m vs 1.03 m). But it ends 0.39–0.49 m from the goal on
   every frame (Maverick ~0.1 m): a final-stop offset to diagnose before making it the default student. `/home` ~75 GB free.
3g. **Stop offset diagnosed** (16 Dec, GALLEY_UI.md §6): it is a height offset (0.4 m high on circuit, 0.24 m on
   sem_cart) caused by histNet underestimating `c` by ~5 % in closed loop (unbiased offline; the flown histories differ).
   Flying with ĉ × 1.06 removes it: circuit 10/10, ends 0.27 m from the goal; sem_cart 10/10, 0.13 m. Next (Suhan):
   adopt a calibrated ĉ scale, or train histNet on student-flown histories (DAgger-style).
3h. **Calibrated ĉ scale not adopted** (16 Dec, GALLEY_UI.md §6): on held-out seed 1 (six eval runs on circuit and
   sem_cart), ĉ × 1.06 removes the height offset and improves every median end distance, but the drone lags in turns
   (time-aligned failures 1.0–1.5 m): 38/42 vs 41/42 at ×1. Pilot key `c_hat_scale` kept, Maverick_cn at 1.0. Next:
   histNet on student-flown histories (DAgger-style rollouts; new rollouts, disk ~75 GB free).
3i. **histNet on student-flown histories, `Maverick_cnd`** (16 Dec, night, GALLEY_UI.md §6): `Maverick_cn` flew the
   `data_beta_wide` segments on `sem_cart`; `figs/svnet_dagger.py` adds those histories (labels = the simulator's `c`)
   to histNet's data; histNet and commNet retrained. ĉ/c on held-out student histories 1.00 (was 0.98, 0.89 at c > 40).
   `sem_cart`: more accurate everywhere (median end 0.14–0.19 m vs 0.23–0.26 m, per-point 0.07 m on the clean
   flight), level on success (38/41 vs 37/41); the remaining failures are time lag under 3 m position noise.
   **On circuit** (same recipe, `p4_beta_wide`): the 0.4 m stop offset is gone (median end 0.10–0.18 m vs 0.39–0.47 m),
   42/43 vs 43/43 over seeds 0 and 1 (one challenged flight lags 1.3 m mid-flight, ends 0.09 m from the goal).
   Next (ask Suhan): `Maverick_cnd` as the default recipe (student flights + histNet retrain per course), or the timing
   lag under position noise. **17 Dec: adopted** as pipeline step `student_hist` (§3 commands); disk freed to 217 GB.
3j. **Phase 6, a student per semantic course** (17 Dec, GALLEY_UI.md §6): cohorts `p6_sem_whiteboard`, `p6_sem_tool_box`,
   `p6_sem_gate_red_tool_chest_6s`, each `Maverick_cn` then `Maverick_cnd`. Success over 43 flights (cn / cnd):
   whiteboard 33 / 36, tool box 40 / 39, gate 28 / 21. Gate failures are timing in the 8 m dash (early and late, corrected 23 Dec); the flights end
   within 0.35 m (39 / 40 with a 1.5 m time-aligned limit). The two short courses use `Viper_fixed` (the expert keeps
   course times; Suhan, 17 Dec): re-timed, the gate is a 7.4 m/s dash with 0 segments kept. The gate course is the 6 s
   copy `sem_gate_red_tool_chest_6s`. `Maverick_cnd` stops 0.2–0.3 m high on whiteboard and tool box (course-frame z points down).
   Next (ask Suhan): keep `Maverick_cnd` as the recipe?; the timing errors on long hops; a goal-conditioned student.
3k. **18 Dec (Suhan): `Maverick_cn` is the default** (svnet_pipeline.py: roster Maverick_cn, data_beta_wide, 100
   commNet epochs; `Maverick_cnd` stays opt-in). **Fly to** built (GALLEY_UI.md §6): `figs/fly_to.py "<instruction>"` or
   Galley ▸ SV-Net ▸ Fly to: rule-based parse → semantic goal → course (via point searched for clearance) → Maverick_cn
   with Viper_fixed → 43 flights. Checked up to the course stage (`fly_shop_vacuum` is ready to train); a full run needs
   2–3.5 h of GPU and ~45–60 GB. **8 m hop**: cohort `p6_gate_early` (start density ×2 in the first 3 s, method
   `data_beta_wide_early`) retrained: 33/43 vs 28/43, failures are timing (8 early, 2 late; GALLEY_UI.md §6). **Start offsets** (21 Dec,
   `svnet_eval.py --start-offset`): reaches the goal from 1 m off the training start 48/50, from 1.5 m 32/50, from 2 m 27/50.
   **Several goals** (21 Dec, night, `fly_loop3`: helicopter → stop at cart → red tool chest, 13.5 m loop): flies past
   every goal 43/43, ends at the last 41/43, but 0/43 by the usual pass, because it cuts the 1 s stop short
   (slow for 0.25 s vs 1.9 s) and flies on ~1.75 s early (corrected 23 Dec; first reported as lag). Now (Suhan,
   23 Dec) one student per leg with a sequencer holding the pause (`figs/svnet_sequence.py`); run `fly_loop3_legs` (24 Dec):
   35/43 by the full mark, every goal reached, ends within 0.19 m, after the thrust gain is measured in flight
   (`svnet_patches.VelocityC`; 10/43 with histNet's estimate). On the single-course students it is more
   accurate on 5 of 6 but worse on the whiteboard (33 → 28); total 215 → 220 of 257; the default everywhere since 24 Dec (Suhan).
   The whiteboard student is not late: it stops ~0.36 m short and drifts away
   (25 Dec). Retrained with `Viper_fixed` and a 2 s hover (`p6_whiteboard_hold`): 43/43 end within 0.15 m and it stays there; 25/43 by the
   usual pass, because it runs ~1 s ahead of schedule (GALLEY_UI.md §6). Every single-goal Fly to course now ends with that hover (Suhan, 25 Dec).
   **31 Dec:** training images are 8 bit (a run's commNet step 1 h 56 min instead of 5 h 12 min on the longer mat course), and histNet input without
   dropout noise (`Maverick_cnq`) brings nothing: 89 vs 92 of 127 flights; the default students ignore that input (`docs/SVNET_TRAINING_DATA.md` §5, §10).
   **1 Jan 2027, timing:** the time error is set in the first half metre, mostly by the random tilt at the start, and nothing corrects it: the student has no clock and the expert follows the nearest
   course state, not the clock. With each flight's own clock all 115 schedule failures of 555 flights disappear (`figs/svnet_timing.py`, GALLEY_UI.md §6). Since then every
   evaluation gives an own-clock pass (`ok_own`) next to the usual one, which is unchanged (Suhan); all stored scores were extended (`svnet_eval.py --rescore`).
   **1 Jan 2027, contacts:** neither pass checks the scenery (FiGS has no collisions). All 43 flights of the old cart course and of the circuit overlap sparse points. The cart course was redone with a clear route (`fly_cart`, smallest gap 0.27 m, end point
   set by hand): 43/43, no contact, ends ≤ 0.17 m (GALLEY_UI.md §6). Since then every evaluation counts the
   flights that touch (`touch`, `gap_min_m`; `figs/svnet_contact.py`) next to both passes, which are unchanged; all stored scores were extended. The approach search now finds
   clear end points by itself (`Settings.good_gap` 0.25 m; under 0.25 m on 5 of 215 goals, 46 before). Fly to now also plans the route
   around the scenery (`figs/route_plan.py`, up to three via points per hop): under 0.15 m on 3 of 215 routes, 68 before (SEMANTIC_PIPELINE_CRITIQUE.md, "Clear routes"). **First student on one (2 Jan, `fly_swivel_chair`,
   three via points, gap 0.22 m):** 42/43 on schedule, 43/43 on its own clock, no contact, ends ≤ 0.26 m. Open: on 12 of 215 goals the route passes the object and ends farther away from it, on its far side.
4. **Then:** the depth-dropping overlay patch and `use_compress` (storage), `data_gamma`, more students. After that,
   Phase 6: a semantic course (Galley's phrase → goal → course) as SV-Net training data, then dynamic and multi-goal
   tests.

## 3. SV-Net commands

```bash
source ~/Radiance/figs/figs_env.sh && cd ~/Radiance/Radiance-Environment-Setup
nvidia-smi; curl -s localhost:8800/api/health                       # GPU free and no Galley job before any GPU work
python figs/svnet_pipeline.py --cohort p4_smoke --status            # steps done, settings
python figs/svnet_pipeline.py --list-steps
# a new cohort (long; in tmux with a log, or New cohort on Galley's SV-Net page, which queues it)
tmux new -d -s p4b 'source ~/Radiance/figs/figs_env.sh && cd ~/Radiance/Radiance-Environment-Setup && \
  python figs/svnet_pipeline.py --cohort p4_beta --scene backroom --courses circuit --method data_beta \
  --roster Maverick --comm-eval eval_single --deploy-method eval_single > ~/Radiance/p4_beta.log 2>&1'
# resume / redo: --cohort only resumes; --redo STEP re-runs STEP and everything after; --fresh commNet retrains from scratch
# the Maverick_cnd recipe (student_hist step; pilot key "student_hist": {"base": "Maverick_cn", ...}):
#   1) train the base:  --cohort C --roster Maverick_cn       2) then:  --cohort C --roster Maverick_cnd --from student_hist
#   student_hist flies the base on the cohort's data method (seed 7, ~25 min a course) and builds Maverick_cnd's histNet
#   data; train_comm regenerates commNet observations from the rollouts (no rollouts: svnet_relabel.py --part comm first)
# Fly to (Phase 6 end to end; GPU from the train stage on; also Galley ▸ SV-Net ▸ Fly to)
python figs/fly_to.py --scene backroom "fly to the shop vacuum" --stop-after course   # CPU: goal + course only
python figs/fly_to.py --scene backroom "fly to the shop vacuum"                       # resumes: train + 43 flights
python figs/fly_to.py --list
# the Phase 4 gate (tests + preflight + p4_smoke through Galley's queue)
tmux new -d -s p4 'bash ui/deploy/phase4_gate.sh > ~/Radiance/phase4_gate.log 2>&1'
(cd ui/backend && .venv/bin/python -m pytest -q)                   # Galley backend tests (128 + 1 skipped on 18 Dec)
```

Upstream traps that bite SV-Net (GALLEY_UI.md §7):
- integer cells in course files;
- Viper re-timing;
- upstream's TTE is not a distance (our deploy step adds a per-point tracking error in metres);
- `Pilot()` resumes from the network on disk (`--fresh` archives it);
- commNet needs ~6.8 GB with in-loop evaluation.

## 4. Semantics: state to keep (no work planned)

| Item | State |
| --- | --- |
| Default query | `radiance_semantics/query.py` + `verify.py` (7 Dec): CLI `figs/semantic_query.py` (`--no-verify`), Galley's worker. Scorer: `python -m radiance_semantics.evaluate --set folded --variants L-C` per scene (65 / 60 / 1 / 0); threshold fit `semantics/scripts/absent_threshold.py [--file L-C.<config>]` |
| Query sets (`queries.json` per scene) | dev: `folded` (67 / 31) + `absent2` (108 COCO absents). Held out, now **seen**: `pool2` (8 Dec), `pool3` (11 Dec). A next test needs a new set, ideally a new scene |
| Tried and not adopted (9–11 Dec, all on dev) | view selection §22; vocabulary and acceptance rules §23; H1–H3 §25–27; SigLIP §28; prompt ensembling and group pooling §29; enclosing OWLv2 boxes §30–31 (option `enclose=`, off); SAM-grown boxes §33 (`scripts/sam_grow.py`); finer teacher crops §34 (GPU pilot); crop-scale rules §35 |
| Architecture review (24 Dec) | `docs/SEMANTIC_ARCHITECTURE_REVIEW.md`, SEMANTICS.md §37: faster query and lift merged (same answers); detector-proposed goals refuted, compact features not adopted (branches `sem/detector-proposals`, `sem/compact-features`). OWLv2-large in the goal check: no gain (`sem/owlv2-large`, §4x). VLM yes/no judge: confirmed on the held-out pool4 (`sem/vlm-judge`, §4z; SEMANTICS.md §38). `src_open` has broken poses; `src_open_fixed` replaces it. The judge is in the default goal check since 24 Dec (§39; `--no-judge` turns it off). Waiting for Suhan: SAM 3 (gated) |
| What would move it | new information, not tuning: a 2D teacher that sees thin and compositional objects whole (floor lamp, drone gate), or a detector that tells look-alikes apart (umbrella → softbox, rugby ball → beach ball); then a new held-out set |
| Portfolio | **30 Dec:** both bundles updated (BRIEF.md §8 in each: VLM judge + pool4; three-goal route, measured thrust, hover, start offsets); prompt for the site's agent: `docs/portfolio/PROMPT_30DEC.md`. **SV-Net page bundle (14 Dec):** `docs/portfolio/svnet_student/` (BRIEF.md, videos, flights, training data) for a new page next to `/open-vocabulary-detection`; built on Suhan's laptop. Team site radiance-ice-22.github.io: December results, pushed. Personal page sansikawaduge.dev/open-vocabulary-detection: **not updated yet**. The bundle `docs/portfolio/semantic_architecture/` has the held-out data and BRIEF.md §6 on how to apply it; this must be done from a session on Suhan's laptop (`D:\Projects\Portfolio\Portfolio`). Uncommitted on the host: the splat-view data files only (`data/backroom.splat`, `backroom_relevancy.bin`, `backroom_splat.json`) |
| Tests | semantics 110 (CPU, kitchen); Galley 128 + 1 skipped; frontend 22 |

## 5. Decisions waiting for Suhan

1. ~~Start the `data_beta_wide` cohort~~ done 12 Dec (it flies); ~~robustness evals~~ done 14 Dec (robust on circuit,
   course-specific). Next: Phase 6 — train a student on a semantic course (e.g. `sem_cart`)? Or first fix histNet
   (m/kt) for overpowered frames? **Done 15 Dec: `Maverick_cn` (3e) flies sem_cart 9/10.** Next: Maverick_cn as the
   default student (re-check on circuit), a student per semantic course, or a goal-conditioned student? Was: robustness evals of `p4_beta_wide` (other eval
   methods and courses, ~minutes each), or straight to Phase 6? `/home` is 94 % full (98 GB free; the cohort is 85 GB).
2. ~~Delete the 95 GB `robustness` cohort?~~ Keep (Suhan, 15 Dec). Old variant data: FMGS tables deleted (92 GB, 17 Dec, Suhan); lift variant tables (84 GB) kept.
3. ~~Upstream changes for SV-Net~~: not needed, the 11 Dec diagnosis found no observation mismatch. Later options:
   DAgger-style data (an overlay around `rollout_generator`), a histNet that learns m/kt (for randomised frames).
4. The default lift (pyramid vs LangSplat levels on `semantic/new`); branch cleanup (`semantic/pool` merged, variant
   branches and worktrees `~/Radiance/rese-b`, `rese-c`).
5. Phase 6: a rule-based vs an LLM instruction parser; whether sparse-point clearance is enough for the collision metric;
   a new scene (`src_open` or a re-shoot of the intellisense lab with the ArUco marker) for a larger held-out set.

## 6. Host

- intellisense08, user `yutharsan` (**a teammate's account**: stay in `~/Radiance` and `~/.local/share/galley`).
- Repo `~/Radiance/Radiance-Environment-Setup`; FiGS `~/Radiance/figs`; SousVide `~/Radiance/figs/SousVide`.
- Galley runs in tmux `galley` (port 8800, no job on 11 Dec). Reach it from the laptop with
  `ssh -N -L 28800:127.0.0.1:8800 intellisense08`, then http://localhost:28800.
- Other tmux sessions on the account (`eafc_e1b`, `x1a`, `x1b`, `x2`) are the owner's: leave them alone.
- Commits: `git -c user.name="Platinum-Saber" -c user.email=…` (Suhan's). Ask before pushing.
