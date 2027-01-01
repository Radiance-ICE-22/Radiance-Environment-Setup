# CLAUDE.md — Radiance FYP (Claude Code running on the GPU hosts)

Final-year project of Suhan (team Radiance, CSE, University of Moratuwa): **language-guided goals for
simulation-trained visuomotor drone policies**. This repo
(github.com/Radiance-ICE-22/Radiance-Environment-Setup) holds the install automation for Stanford MSL's
SOUS-VIDE / FiGS (3D Gaussian Splat simulator + SV-Net visuomotor policy), our pipeline scripts, **Galley**
(FastAPI + React web console in `ui/`) and **radiance_semantics** (per-Gaussian CLIP + DINOv2 features on a
frozen splat, so a phrase resolves offline to a 3D goal that becomes waypoints).

Until 5 Oct 2026 the work was done by Claude in a cloud sandbox with no route to the hosts: it wrote code,
Suhan committed, pulled on the host, ran a gate script and pasted the log back. **You are now running on the
host itself** — run the tests, the probes and the gates yourself, read the logs yourself, and iterate.

## Read these first (they are the source of truth, keep them current)

| File | What it holds |
| --- | --- |
| `docs/SEMANTICS.md` | Semantics status (§1), what each phase added (§2–3e), decisions, every measurement and gate result (§4–10). **Authoritative status.** |
| `docs/SEMANTIC_EXPERIMENTS.md` | Every semantic experiment's results in one set of tables, named by method (key from the old A/B/C labels). |
| `docs/SEMANTICS_PLAN.md` | The phase plan P0–P6 with tasks, tests and gates. Live copy with tick-boxes: https://claude.ai/code/artifact/d12ee1d2-3737-424f-bca9-6827f3e195aa |
| `docs/SVNET_TRAINING_DATA.md` | SV-Net training data: why training was slow (31 Dec), the 8-bit images, converting old cohorts (`figs/svnet_shrink.py`). |
| `docs/GALLEY_UI.md` | Galley status (§1), running it (§2), architecture (§3), next steps (§6), **traps (§7)**. |
| `docs/FiGS_pipeline_script_guide.md` | `figs/figs_pipeline.py` (capture → splat → course → expert flight). |
| `ui/README.md` | Galley's API. |
| `docs/LAB_MACHINE.md` | intellisense05 (campus-only, older paths). Not the current host. |

Read only the sections you need; they are long.

## Where we left off (11 Dec 2026) — start with `docs/HANDOVER.md`

**Handover (11 Dec):** semantics paused at its dev ceiling; **the next thread is the SV-Net student** (it doesn't fly:
cohort `p4_smoke`, 9.43 m mean tracking error). `docs/HANDOVER.md` §1–3 has its state, the ranked steps (diagnose
p4_smoke from its videos first, then an observation-path audit, then cohort `p4_beta`) and commands; §5 has Suhan's
open decisions. The semantics log below is kept for reference.

**SV-Net, 11 Dec (later):** p4_smoke diagnosed (GALLEY_UI.md §6; `figs/svnet_diagnose.py --cohort <c>`, CPU). **No
observation mismatch**: the student follows the start, is 0.5 m off at 2.35 s and 1 m at 4.55 s, then falls through the
floor (FiGS has no collisions). Training rollouts stay within 0.39 m of the path (p99), so it never learned to recover;
commNet overfits (test MSE 9× train); histNet learned nothing (mass R² −0.2). **Coverage pilot `p4_wide`** (method
`data_alpha_wide`, start perturbation ±0.6 vs ±0.2; overlay config) **flies the circuit**: mean 0.89 m vs 9.43 m, within 2 m
until 10.95 s, overshoots the final stop.

**SV-Net, 12 Dec: the student flies.** Cohort `p4_beta_wide` (method `data_beta_wide` = data_beta density + wide starts,
Galley job 38, 9.5 h, 85 GB): per-point mean 0.092 m, max 0.19 m, 100 % within 0.3 m; time-aligned max 0.43 m; stops
0.13 m from the goal (GALLEY_UI.md §6). One flight on the training course. Next (ask Suhan): robustness evals of this
student (other eval methods, other courses), then Phase 6. `/home` is 94 % full.


**SV-Net, 14 Dec: robustness of `p4_beta_wide`** (`figs/svnet_eval.py`, GALLEY_UI.md §6): on circuit 9/10 under
`eval_nominal`, 8/10 under `eval_challenged` (expert MPC 0/10: 3 m position noise), 1/1 `eval_extreme`; failures are
overpowered random frames (histNet learns no m/kt). Fails on every other course (no goal input: a student is
course-specific). Next (ask Suhan): Phase 6 with a student per semantic course, or fix histNet first.

**Phase 6, 15 Dec: first student on a semantic course** (cohort `p6_sem_cart`, GALLEY_UI.md §6): host rebooted at
commNet epoch 69; epoch 50 flown: 0.39 m per-point clean flight (circuit student there 1.5 m), but 2/10 `eval_nominal`
(overpowered frames climb away; others end 0.2–0.8 m off). Next (ask Suhan): fix histNet, finish commNet, or more data.

**15 Dec, later: histNet fix `Maverick_c`** (GALLEY_UI.md §6): histNet now predicts `c = 4kt/m` (R² 0.91; m/kt are not
observable), clean flight 0.27 m, but still 2/10 nominal: high-`c` frames need nf ≈ −g/c and commNet doesn't divide.
Next (ask Suhan): commNet predicts nf·c, deploy divides by ĉ (overlay patch), or oversample high-`c` frames.

**15 Dec, night: thrust × c, `Maverick_cn` flies `sem_cart`** (GALLEY_UI.md §6): commNet predicts nf·c/g and the deploy
divides by histNet's ĉ (`figs/svnet_patches.py`, opt-in pilot key `thrust_label`): 9/10 `eval_nominal`, 8/10
`eval_challenged` (were 2/10), clean flight 0.155 m; no frame climbs away. Next (ask Suhan): Maverick_cn as the default
student, a student per semantic course, or a goal-conditioned student.

**16 Dec: `Maverick_cn` on circuit** (relabelled `p4_beta_wide` observations, `figs/svnet_relabel.py`): 10/10 nominal,
10/10 challenged, 1/1 extreme (Maverick 9/10, 8/10); every frame flies, but it stops ~0.4 m from the goal (Maverick
0.1 m). **Diagnosed** (16 Dec, later): histNet underestimates `c` by ~5 % in closed loop, so it holds 0.2–0.4 m high;
ĉ × 1.06 removes it (circuit end 0.27 m, sem_cart 0.13 m, 10/10). Next (ask Suhan): a calibrated ĉ scale, or
retrain histNet on student-flown histories. **Scale not adopted** (16 Dec, evening): on held-out seeds ĉ × 1.06
removes the offset but lags in turns (38/42 vs 41/42); Maverick_cn stays at 1.0; next is histNet on student-flown histories.

**16 Dec, night: `Maverick_cnd`** (histNet on student-flown histories, `figs/svnet_dagger.py`, GALLEY_UI.md §6): in-flight ĉ
bias mostly gone (ĉ/c 1.00 vs 0.98); on `sem_cart` end 0.14–0.19 m vs 0.23–0.26 m, success level (38/41 vs 37/41);
failures are timing lag under 3 m noise. **On circuit** the 0.4 m stop offset is gone (median end 0.10–0.18 m vs
0.39–0.47 m), 42/43 vs 43/43. **17 Dec:** adopted as the recipe: pipeline step `student_hist` (pilot key
`student_hist`; train the base `Maverick_cn` first, then `--roster Maverick_cnd --from student_hist`). Disk freed
(Suhan): 100 GB of regenerable commNet observations + 92 GB of FMGS folders deleted, `/home` 217 GB free (86 %).

**17 Dec, morning: Phase 6, a student per course** (GALLEY_UI.md §6): `Maverick_cn` / `Maverick_cnd` over 43 flights:
`sem_whiteboard` 33 / 36, `sem_tool_box` 40 / 39, `sem_gate_red_tool_chest_6s` 28 / 21. Gate failures are timing, early and late
(ends within 0.35 m). The short courses use `Viper_fixed` (expert keeps course times; re-timing made the gate
7.4 m/s). `/home` 107 GB free. Next (ask Suhan): keep the cnd recipe?, timing on long hops, a goal-conditioned student.

**18 Dec: `Maverick_cn` is the default student** (svnet_pipeline.py defaults: Maverick_cn, data_beta_wide, 100 epochs)
**and Fly to runs Phase 6 end to end** (`figs/fly_to.py`, Galley ▸ SV-Net ▸ Fly to; GALLEY_UI.md §6): rule-based parse →
semantic goal → course (via point searched for clearance) → Maverick_cn with Viper_fixed → 43 flights; checked to the
course stage. 8 m hop retrained with denser early starts (`p6_gate_early`): 33/43 vs 28/43, failures are timing (8 early, 2 late). Old gate cohort's
rollouts/observations deleted: ~99 GB free, enough for one Fly to run (~50 GB).
**21 Dec: start offsets** (`svnet_eval.py --start-offset`): Maverick_cn reaches the goal from 1 m off the training
start 48/50, 1.5 m 32/50, 2 m 27/50 (GALLEY_UI.md §6): beyond ~1 m a new start needs its own student.
**21 Dec, night: several goals** (`fly_to.py` / Galley, goals in spoken order, fly past or stop; run `fly_loop3`, 13.5 m loop
helicopter → cart (stop) → red tool chest): Maverick_cn passes within 0.5 m of every goal 43/43, ends at the last 41/43,
0/43 by the usual pass: it cuts the cart stop short (0.25 s vs 1.9 s) and flies on ~1.75 s early (corrected 23 Dec, not lag).
**23 Dec (Suhan): one student per leg**
+ a sequencer that holds the pause (`figs/svnet_sequence.py`, automatic for runs with a stop); `fly_loop3_legs` (24 Dec): 35/43, all goals reached, ends ≤ 0.19 m,
with the thrust gain `c` measured in flight from the vertical speed (`svnet_patches.VelocityC`, default in the sequencer; 10/43 with
histNet's ĉ, which drifts at the stop). Single-course students (`svnet_eval.py --c-est velocity`):
more accurate on 5 of 6, whiteboard worse (33 → 28), total 215 → 220 of 257; **the default everywhere since 24 Dec (Suhan)**.
25 Dec: the whiteboard student is not late, it stops ~0.36 m short and drifts
away (other students hold within 0.3 m). Retrained with `Viper_fixed` and a 2 s hover (`p6_whiteboard_hold`): 43/43 end
within 0.15 m and it stays; 25/43 by the usual pass (~1 s ahead of schedule). Every single-goal Fly to course now ends with that hover (Suhan, 25 Dec). Attitude sign (q vs −q) must match each leg's training. Depth dropped + PNG rgb: rollouts ~3.7× smaller.
fly_loop3's regenerable data deleted (Suhan, 23 Dec): `/home` 99 GB free before `fly_loop3_legs` (~70 GB).

**Handover (8 Dec):** `docs/HANDOVER.md` has the state, the ranked to-do (§3: **a new held-out test**, then **the
misses**, portfolio, SV-Net) and Suhan's open decisions (§4: default lift, next test pool, portfolio data files, branch
and disk cleanup). Everything is pushed (`main` = `origin/main` at `645ac52`); only the portfolio splat-view data files
are uncommitted on the host (`docs/portfolio/semantic_architecture/data/`).

**Default query (since 7 Dec, Suhan; the VLM judge added 24 Dec, SEMANTICS.md §39):** per-query-scale CLIP pyramid lift, floor 0.50, struct+ negatives, then the OWLv2
goal check (`verify.QueryVerifier`: re-rank the top 5, accept if peak × OWLv2 × σ(contrast) ≥ 0.072), in the CLI
(`--no-verify` to skip) and Galley's worker. Folded dev (67 present / 31 absent, **all in-sample**): 65/67 right goals,
60 accepted, 1 wrong, 0/31 absents (SEMANTIC_EXPERIMENTS.md §4h).

**7 Dec, later:** `radiance_semantics.evaluate` runs the goal check and is the one scorer (`--set folded` reproduces
65 / 60 / 1 / 0); `semantic_pipeline.py` ends with an `owl` step (OWLv2 features + depth for a new scene, `owlv2` env);
Galley's "Query all" uses the box rule (SEMANTICS.md §20). Galley checked in the browser (goal check as expected) and
gained a dark Aero theme (View ▸ Theme). Tests: semantics 108, Galley 117 + 1 skipped, frontend 22. Galley is running.

**8 Dec:** held-out test **pool2** made and frozen, all test (SEMANTICS.md §21): 5 new objects (10 queries), 45 new
phrasings of dev objects (report apart), 20 new absents; installed (`pool_freeze.py install --set pool2`). **Scored once** (SEMANTIC_EXPERIMENTS.md §4i): new objects 8/10, phrasings
36/45, 2 wrong accepted, 2/20 absents accepted ("toilet" just above 0.072); all 44/55 (80 %) vs 90 % on dev.

**9 Dec:** view selection for the goal check tried on dev (SEMANTICS.md §22, SEMANTIC_EXPERIMENTS.md §4j): better
views lift absents as much as right goals (best rule 61 vs 60, lower AUROC), so `verify.py` is unchanged.

**10 Dec:** broader contrast vocabulary (ImageNet-1k) and other acceptance rules, also no gain (SEMANTICS.md §23, §4k):
dev has only 22 absents with a candidate and is at its ceiling.

**10 Dec, later:** dev absent set **absent2** (108 COCO-80 names, frozen `95612c7`, SEMANTICS.md §24): 3/108 accepted (all
look-alikes); with 139 dev absents 0.072 = 2.2 % false accepts at 60/67 right, 0.088 = 1 % at 58/67. Suhan kept
0.072 (10 Dec).

**11 Dec:** false-accept plan (H1 vocabulary gap, H2 per-query OWLv2 prior, H3 wrong instance). **H1 refuted**
(SEMANTICS.md §25): accepted absents are OWLv2 confusions (umbrella > "softbox light" on the softbox); even an oracle
scene inventory gains 1 right goal.

**H2** (word-level OWLv2 prior) is real but calibration doesn't help (SEMANTICS.md §26): it lifts right goals equally.

**H3** (wrong-instance choice) holds for 1 of 3 wrong goals; β = 0.5 stays (SEMANTICS.md §27). What remains is OWLv2
confusions + localisation misses.

**SigLIP third scorer** (SEMANTICS.md §28): AND rule no help at ~2 %; a SigLIP veto (floor 0.05, exploratory) gives 0 dev
absents at 56/67 right (OWLv2 alone: 36/67). Suhan kept ~2 %, no SigLIP (11 Dec); default unchanged.

**Floor lamp** (SEMANTICS.md §29): a CLIP recognition miss for these words ("lamp", "torchiere lamp" find it); pooling
crop-scale groups (57 vs 60) and prompt ensembling (47) are worse; default unchanged.

**Drone gate** (§30): a rack with drones on it is a compositional look-alike; not fixed ("white pipe gate" finds it). OWLv2 boxes that *enclose* a
candidate's fragment gain on dev (62 vs 60 right at 2 %, threshold 0.0815) but slip on pool2 (43/3/2 vs 44/2/2).

**pool3** (§31, frozen `91a99d3`): held-out test of 52 new wordings + 168 ImageNet absents. Enclosing boxes not confirmed
(42 vs 42 right, 5 vs 4 absents), so the 7 Dec default stays (option `OwlVerifier(enclose=ENCLOSE)`, off). The default
holds 2.4 % absent false accepts on pool3 (2.2 % on dev). pool3 is now seen.

**Thin objects** (§32): the lift is not the bottleneck; where the 2D teacher sees a thin object the lift keeps it. Misses come
from the crop-scale choice (lamp), the teacher (drone gate) and OWLv2 fragment matching (tripod).

**SAM** (§33): the pyramid matches the SAM region methods because the two strengths cancel: the pyramid finds small
objects SAM's masks miss (65 vs 61 right), while SAM gives whole-object boxes where the pyramid has a fragment (tripod, bin).
SAM-grown boxes in the goal check fix those but grow look-alikes too (61/2 vs 60/1 at 2 %); not adopted. SAM tells where,
not what; the bottleneck is OWLv2 look-alike confusion.

**Finer crops** (§34, GPU pilot): 2.5–3.5 % crops lose context; thin objects aren't recovered and the rest get worse. No full extraction.

**Scale-choice rule** (§35): calibrated peaks, a lower floor in the chosen group, and a fallback to other groups: none beats the default
(best 61/2 vs 60/1 at 2 %); the floor lamp stays wrong at every scale. Every query-side lever on dev now lands at ≈ +1 right / +1 wrong:
the 7 Dec query is at the dev ceiling.

**Occlusion** (§36, 14 Dec): only 1 of the 5 rejected right goals is occluded (upholstered chair). Exact visibility from
the candidate's own Gaussians on splat depth doesn't beat the centroid-pixel test (at best 60/1 vs 60/0), so a depth
model per photo (Depth Anything V2) isn't worth adding.

**Architecture review** (§37, 24 Dec; `docs/SEMANTIC_ARCHITECTURE_REVIEW.md`): warm queries 5–6 × faster with the same answers and the
lift's sums kept on the GPU when they fit (both merged). Refuted or not adopted on dev: goals proposed by OWLv2's boxes over all
photos (56/3 vs 60/1 at 2 %), PCA-compacted CLIP features. OWLv2-large in the goal check: no gain (59/1 vs 60/1 on dev, 82/1/3 vs 86/2/6 on the
seen pools). **VLM yes/no judge** (Qwen3-VL-2B × the accept score ≥ 0.0373, `sem/vlm-judge`, §4y–4z):
**confirmed on the held-out pool4** (§38: 72/2/7 vs 69/3/16 of 92 present / 164 absent, p = 0.0005); **in the default goal check since 24 Dec (Suhan)**, SEMANTICS.md §39: `radiance_semantics/judge.py`, own process in
`vlm_venv`, ~12 s per accepted goal on the CPU, falls back to 0.072 without it, `--no-judge` / Galley's VLM judge box turn it off. pool4 is now seen. **The shipped `src_open` splat is broken** (60 % of its poses are one bay off): use `src_open_fixed`. Untried: SAM 3. Phrases over ~11 words no longer crash the query. Experiments: `evaluate --out DIR` leaves the default's records alone.

**Critical review and fixes** (§40, 30 Dec; `docs/SEMANTIC_PIPELINE_CRITIQUE.md`): approach points move to a place with clearance and a view of the object
(tight 53 → 0 of 215 right goals), judge load timeout 60 → 180 s (83 s from a cold disk), Fly to stops on an incomplete goal check and refuses exclusions,
relations, picks and distances. Accept decisions unchanged. The colour check is on in Fly to only (Suhan, 30 Dec): it stops most swapped colours but rejects 3 of 48 right phrases.
Left: relations via 3D boxes, metric crop scales (hours of GPU), a goal-conditioned student. **First student on a moved approach point** (30 Dec, `fly_purple_foam_mat`, purple foam mat): 35/43, all 43 end within
0.29 m, none touches the scenery, failures are timing (early). **31 Dec: approach points keep the object in
the drone's level camera image** (`query.view_share`): mostly out of it on 9 of 215 goals (68 before), at the price of distance (57 end > 1.5 m from the object). Fly to checks routes with the end hover included
(refused 12 → 1 of 97). **Flown the same day** (`fly_purple_foam_mat_view`): all 43 flights end ≤ 0.10 m from the goal with the mat in the image (0 of 43 before); 30/43 by the usual pass
(35 before; p = 0.30), all failures timing. 6.6 h and 44 GB: the previous student's data still filled the memory, so observations came from disk for ~4 h.
**Fixed 31 Dec** (`svnet_patches.pack_images`, `docs/SVNET_TRAINING_DATA.md`): commNet images stored as 8 bit, lossless, 4 × smaller, training bit-identical; such a run now needs ~25 GB. First full run: commNet step 1 h 56 min instead of 5 h 12 min.
**Six old cohorts converted the same way** (`figs/svnet_shrink.py`): 115 files, 135.7 → 34.1 GB, all checked; `/home` has 116 GB free. Seen on the way: upstream keeps the best of epochs 50/100, so both mat students fly
with epoch 50, and it makes `feature_vector` with histNet's dropout on (off in flight). **Noise-free input tested the same day** (`Maverick_cnq`, cohort `p6_mat_quiet`): no gain, 29/43 vs 30/43, 89 vs 92 of 127 with more seeds
(p = 0.75, one training each); the default students ignore that vector, since the deploy scales thrust by ĉ. `Maverick_cn` stays the default.
**1 Jan 2027, timing** (`figs/svnet_timing.py`, GALLEY_UI.md §6): flights run early or late because of the first half metre, mostly the random start tilt (0.3–0.4 s per 10° on the mat), and nothing corrects it: the student has
no clock and the expert tracks the nearest course state, not the clock. With each flight's own clock all 115 schedule failures of 555 flights disappear. **Every evaluation now gives an own-clock pass (`ok_own`) next to the usual one** (Suhan; `svnet_eval.py`, sequencer,
Fly to page; the usual pass is unchanged and stays the main figure; all 12 cohorts' stored scores extended with `--rescore`).
**1 Jan, contacts:** FiGS has no collisions and no pass checks the scenery: all 43 old cart flights and all 43 circuit flights overlap sparse points. **Cart course redone** (`fly_cart`, "fly to the cart", 4.3 m, gap 0.27 m, end point set by hand):
43/43 on schedule, no contact, ends ≤ 0.17 m; 2 h 2 min, 14 GB. **Every score now counts the flights that touch** (Suhan;
`figs/svnet_contact.py`, fields `touch`, `gap_min_m`; passes unchanged; 9,575 stored flights extended; Fly to page). **Approach points with more clearance** (Suhan, `Settings.good_gap` 0.25 m,
from 520 flights: 99 % lose ≤ 0.24 m near their end point): under 0.25 m on 5 of 215 goals (46 before), Fly to finds the cart point by itself; decisions unchanged. **Routes planned around the scenery** (Suhan, `figs/route_plan.py`, Fly to;
up to 3 via points, ~4 s): under 0.15 m on 3 of 215 routes (68 before), same length, within the turning and acceleration students have flown. **First one flown, 2 Jan** (`fly_swivel_chair`, 3 via points, gap 0.22 m;
3 h 11 min, 23 GB): 42/43 on schedule, 43/43 own clock, **no contact** (predicted 1–4), ends ≤ 0.26 m (creeps 0.07 m in the hover, then settles). `figs/svnet_route.py <cohort>`: distance to the route and clearance lost per leg.
Next (ask Suhan): end points on the side the drone comes from (12 of 215 routes pass the object and end farther away, behind a table for the chair).

**Next task:** the SV-Net student (Suhan, 11 Dec): HANDOVER.md §2. Semantics resume only with new information (a better 2D teacher / look-alike detector, then a new held-out set). Tune on dev only; pool2 is now seen, so the next test needs a new set.
All results, named by method (never A/B/C): `docs/SEMANTIC_EXPERIMENTS.md`. Full history: `docs/report/project_chronicle.pdf`
and the dated handovers (`git log -- docs/HANDOVER.md`).

| Semantics phase | State |
| --- | --- |
| P0–P4 | DONE (refined poses, lift, Galley worker, splat editor, FMGS gate 6 Oct) |
| P5 evaluation + teacher study | DONE. Best: **Occam's LGS on LangSplat SAM ViT-H features 25/29** (1/6 absent firing); LangSplat SAM ViT-H levels with our lift 24/29 (`semantic/new`, unmerged); default on main = per-query-scale CLIP pyramid 22/29. FMGS dropped 13 Oct |
| P6 instruction → semantic-course → SV-Net | Not started; SV-Net flies circuit since 12 Dec (`p4_beta_wide`) |

Remaining misses of the top methods are mostly localisation near-misses on thin/tall objects (floor lamp, drone gate,
water jug), one cluster-size miss (keyboard) and one wrong object (white bucket). Work from `semantic/new`. Separate
thread: the SV-Net student (Maverick, cohort `p4_smoke`) does not fly; next is cohort `p4_beta` (`docs/GALLEY_UI.md` §6).
Node 22 for frontend builds: `export PATH=~/Radiance/tools/node/bin:$PATH`.

Open questions for Suhan (don't decide these alone): the default lift (per-query-scale pyramid vs LangSplat levels, skip); rule-based vs
LLM instruction parser in Phase 6; whether sparse-point clearance is good enough for the collision metric; a re-shoot
of the intellisense lab with the ArUco marker as our own scene.

## Machines

| Host | GPU | Repo checkout | FiGS install (`PROJECT_ROOT`) | Role |
| --- | --- | --- | --- | --- |
| **intellisense08** (lab, Ubuntu 22.04, user `yutharsan`, Tailscale) | RTX 2080 8 GB, sm_75, driver 535 | `~/Radiance/Radiance-Environment-Setup` | `~/Radiance/figs` | Main host: semantics gates, SV-Net |
| dummy (home, Ubuntu 24.04, user `hanzo`, Tailscale) | RTX 3050 Ti Laptop 4 GB | `~/FYP-Radiance` | `~/projects/figs_validation` | Galley build/test; too small for commNet |
| RTX 5060 Ti PC (home) | 16 GB, Blackwell | — | — | Future main host; needs CUDA 12.8 / torch ≥ 2.7 (Galley Phase 6 installer, cu128 profile) |
| Suhan's laptop (Windows) | — | `D:\Projects\FYP\FYP-Radiance` (CRLF) | — | Where Suhan reads and commits |

`ui/deploy/host.sh` resolves `FIGS_ROOT`, `RADIANCE_REPO` and `GALLEY_MACHINE` from the hostname;
profiles are `ui/machines/<host>.toml`.

On intellisense08: scene **backroom**, active run `2026-09-26_190524` (532,361 Gaussians, 270 training
cameras); SousVide clone at `~/Radiance/figs/SousVide`; splats in `SousVide/gsplats/workspace/<scene>/`;
semantic artefacts in `gsplats/workspace/<scene>/semantics/`; run records in `SousVide/runs/`; Galley data in
`~/.local/share/galley/` (log `galley.log`, worker log `semantic_worker.log`).

## Rules for working on the host

**Environments**
- Anything FiGS / SousVide / semantics: `source ~/Radiance/figs/figs_env.sh` first (activates conda env
  `kitchen`, sets `ACADOS_SOURCE_DIR`, `LD_LIBRARY_PATH`, `PYTHONNOUSERSITE=1`). Never just `conda activate`.
- Galley has its own uv venv in `ui/backend/.venv`. **Never** install Galley deps into kitchen or kitchen deps
  into Galley's venv.
- The kitchen stack is pinned and compiled against it: torch 2.1.2 (CUDA 11.8), nerfstudio 1.1.4, gsplat
  1.0.0, tinycudann 2.0 (built for `TCNN_CUDA_ARCHITECTURES=75`), numpy 1.x, timm 0.6.7, open_clip 2.24.0,
  huggingface_hub < 1. **Never `pip install` into kitchen without `--no-deps` and the constraints file**
  (`radiance_semantics.env_check`), and re-check torch afterwards. Ask Suhan before adding anything to
  kitchen and before any `sudo`.

**GPU**
- One GPU job at a time. Before any GPU work: `nvidia-smi` and
  `curl -s localhost:8800/api/health` (a `"current_job": <n>` means Galley is running a job — wait).
- The semantic query worker is CPU-only and never takes the GPU.

**Long runs**
- Anything longer than a few minutes runs in **tmux** with output to a log file, then poll the log with
  `tail`/`grep`. Don't hold a foreground command for tens of minutes. The laptop's SSH link goes through
  Tailscale DERP and can drop; tmux keeps the run alive.
- Don't stop or restart Galley while a job runs (`./run_ui.sh stop` refuses; don't pass `--force`): the job's
  log is lost and it's marked interrupted.

**Git**
- `origin` is GitHub. Keep `pull.ff only`. Commit message style:
  `Semantic embedding: Phase 4-commit_4 <what changed>` (or `Galley: …`).
- Commit locally when a coherent step is done **and its tests pass**. **Ask Suhan before pushing.** Never
  force-push, rebase shared history or amend pushed commits.
- Gate scripts `git pull` by default: run them with `SKIP_PULL=1` while testing uncommitted changes.
- Never commit large artefacts: `gsplats/`, checkpoints, teacher caches, tables, `field.pt`, videos
  (see `.gitignore`). `ui/frontend/dist/` **is** committed — rebuild it (`npm ci && npm run build` in
  `ui/frontend`) whenever `ui/frontend/src/` changes. Check `node --version` first; if Node is missing, ask.

**Shared lab account**
- The `yutharsan` account on intellisense08 is a teammate's. Stay inside `~/Radiance` and
  `~/.local/share/galley`, don't touch other files, and don't delete trained runs, archived runs, captures or
  semantic artefacts without asking.

**Ask first before anything that is hard to undo**: retraining or promoting/archiving backroom (changes the
checkpoint key, so every semantic table and the `.splat` cache go stale), deleting runs or caches, changing the
torch stack, re-running teacher extraction (31 min) without need.

## Commands

```bash
# environment + where things are
source ~/Radiance/figs/figs_env.sh
cd ~/Radiance/Radiance-Environment-Setup && source ui/deploy/host.sh   # FIGS_ROOT, RADIANCE_REPO, GALLEY_MACHINE

# tests
(cd ui/backend && .venv/bin/python -m pytest -q)                       # Galley backend
(cd semantics && CUDA_VISIBLE_DEVICES= python -m pytest -q tests)      # 68 tests, CPU
CUDA_VISIBLE_DEVICES= python -m pytest -q figs/tests                   # SV-Net patches, kitchen env, CPU

# Phase 4 pieces
(cd semantics && python -m radiance_semantics.fmgs.diag)               # tcnn probes + the field impl auto picks
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 python -m radiance_semantics.fmgs.train \
    --project-root ~/Radiance/figs --scene backroom --steps 200 --out /tmp/sem4_smoke   # smoke: exit 0 = loss fell, Gaussians unchanged
python figs/semantic_pipeline.py --scene backroom --backend fmgs --status
python figs/semantic_query.py --scene backroom --backend lift "red tool chest"
python figs/semantic_query.py --scene backroom --eval                  # 5 annotated dev queries

# gates (always in tmux, queue idle)
tmux new -d -s sem4 'SKIP_PULL=1 bash ~/Radiance/Radiance-Environment-Setup/ui/deploy/sem4_gate.sh > ~/sem4_gate.log 2>&1'
tail -f ~/sem4_gate.log                                                # or: tmux attach -t sem4

# Galley
./run_ui.sh status | logs | restart        # tmux session "galley", port 8800, loopback only
```

Suhan views Galley from the laptop with a tunnel (Windows reserves 8800, and VS Code may hold 18800):
`ssh -N -L 28800:localhost:8800 intellisense08` → http://localhost:28800.

## Semantics facts worth knowing before touching code

- **gsplat 1.0.0**: forward takes ≤ 512 channels, **backward only ≤ 32**. `render_features` chunks
  grad-requiring features into 32-channel calls (lift = 29 passes per image; FMGS = 28 chunks per step).
- **Refined poses**: splatfacto applies its SO3xR3 camera correction only while training; `cameras.optimized_c2w`
  applies it explicitly. Lift and FMGS must use it.
- **tcnn on sm_75**: any 192-dim hash grid fails to launch; `FieldConfig.split` builds the 24 levels as
  consecutive 12 × 8 grids (levels 16→84, 98→512, each within 1 % of FMGS's ladder). A reported deviation.
- **FMGS trainer** (`fmgs/train.py`): standalone (not an `ns-train` plugin), splat frozen, most opaque 40 %
  trainable, 480 × 270 features, loss 0.2·CLIP Huber + 0.8·DINO L2 + 0.01·pixel alignment, Adam 1e-2→1e-3,
  4,200 steps, checkpoints every 1,000, Gaussian checksum before/after must match.
- **Table rows = `.splat` records**, both in `course_tools.splat_order()` order; table key = run + checkpoint
  stem + mtime = Galley's `.splat` cache key (stale together).
- **Frames**: splat → course is (x, −y, −z). Annotations and goals are in the course frame.
- **Multi-scale lift (default since 8 Oct)**: `--backend lift` uses `--clip-mode scales` — CLIP teachers in three
  crop-scale groups, tables carry `clip_scales`, the query picks the group whose relevancy peaks highest. FMGS keeps
  the scale-averaged pyramid. Variants B/B2 (SAM, `sem/variant-b-sam`) and C/C2 (ViT-L/14, `sem/variant-c-clipl`) are unmerged; B2 21/29 and C2 19/29 vs A 22/29 at the default floor, but a floor sweep shows A's lead is a floor effect (max over scale groups raises all peaks); at equal false positives B2 flat is best (SEMANTICS.md §16, `docs/report/semantic_embedding_report.pdf`).
- **Query** (defaults since 7 Dec): LERF relevancy against LERF's negatives + "ceiling, wall, floor, ceiling light,
  window"; relative threshold τ = 0.50 + 0.5·(peak − 0.50); then the goal check (OWLv2 re-rank, `radiance_semantics/verify.py`; score × VLM judge ≥ 0.0373,
  `judge.py`; 0.072 without the judge; text tower from kitchen's transformers, weights in `~/Radiance/third_party/hf_cache`);
  voxel connected components (0.1 m); approach point at a configurable standoff (default 1.0 m); clearance =
  k-th nearest sparse point minus body radius 0.19 m, min gap 0.15 m (a point under 0.25 m moves to a clearer one).
- **The five backroom queries are a development set** (they shaped the threshold). Phase 5 needs a separate
  frozen set annotated before any results are seen.
- Upstream traps (integer cells in course files, Viper re-timing, upstream's TTE not being a distance,
  `Pilot()` resuming from disk, commNet needing ~6.8 GB): `docs/GALLEY_UI.md` §7.

## Reporting back

Suhan reads progress in the repo docs, not the chat history. After each meaningful step: update
`docs/SEMANTICS.md` / `docs/GALLEY_UI.md` with what changed, the measured numbers (date, commit, host), and
what's next; keep this file's "Where we left off" section short and current.
