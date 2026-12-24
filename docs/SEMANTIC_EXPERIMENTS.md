# Semantic embedding experiments — all results in one place

Every semantic-embedding experiment run on intellisense08 (RTX 2080, 8 GB) between 6 and 16 Oct 2026, named by the
method it actually uses. Sources: `docs/SEMANTICS.md` §13–19, `docs/phase5_results/teacher_variants_final_2026-10-08/`,
`Research notes/experiment results/2026-10-1{3,4,6}_*/csv/`. Compiled 30 Nov 2026; no numbers were re-run.

## How every row was scored

- **Query sets**: the frozen Phase 5 sets, amended 7 Oct (`docs/phase5_queries/`): **backroom 13 + flightroom 16 = 29
  objects present**, and **3 + 3 = 6 absent objects** (negatives). The five Phase 1 dev queries are excluded.
- **Hit**: the top candidate's box (+0.3 m) holds an annotated instance, or its centroid is within 0.75 m.
- **Query**: LERF relevancy with canonical negatives, relative threshold, **floor 0.55** unless stated, 0.1 m voxel
  clusters. Settings were fixed on the dev set and never tuned on these sets.
- **Absent detected**: absent objects that still return a candidate (false positives, of 6).
- **Best at ≤ 1 absent**: the most hits reachable at any floor in the post-hoc floor sweep while at most one absent object
  fires. Read off the evaluation set itself, so optimistic.
- **AUROC**: how well peak relevancy separates present from absent objects (1.0 = perfectly).
- No difference between methods is statistically significant on 29 queries (e.g. 25 vs 22: sign test p ≈ 0.25).

## Name key (old shorthand → method)

| Old label | Method | 2D CLIP teachers | Where |
| --- | --- | --- | --- |
| Old | **Averaged CLIP pyramid** | OpenCLIP ViT-B/16, LERF 7-scale crop pyramid, scales averaged into one map (the FMGS recipe) | main |
| A | **Per-query-scale CLIP pyramid** | Same crops kept in 3 scale groups (< 15 %, 15–40 %, > 40 % of the short side); the query uses the group whose relevancy peaks highest | main (**default lift since 8 Oct**) |
| B | **SAM ViT-B segments (unfilled)** | SAM ViT-B automatic masks, one CLIP embedding per segment; pixels no mask covers left at 0 | `sem/variant-b-sam` |
| B2 | **SAM ViT-B area levels + pyramid fallback** | Segments split by area into parts / objects / regions (3 maps, query picks a level); uncovered pixels take the averaged-pyramid feature | `sem/variant-b-sam` |
| B2 flat | **SAM ViT-B area levels + fallback, no level choice** | Same tables as B2, all levels scored together | `sem/variant-b-sam` |
| C | **CLIP ViT-L/14 pyramid (ViT-B floor)** | OpenCLIP ViT-L/14 (768-d) averaged pyramid; floor 0.55 carried over from ViT-B/16 | flags on main |
| C2 | **CLIP ViT-L/14 pyramid (calibrated floor)** | Same tables; floor recalibrated per model on a neutral vocabulary (0.522) | `sem/variant-c-clipl` |
| langsplat, skip | **LangSplat SAM ViT-H levels, our lift (skip uncovered)** | LangSplat preprocessing: SAM ViT-H masks at 3 levels (s/m/l), one CLIP embedding per masked crop; uncovered pixels left out | `semantic/new` |
| langsplat, fill | **LangSplat SAM ViT-H levels, our lift (pyramid fill)** | Same, uncovered pixels take the averaged-pyramid feature | `semantic/new` |
| LUDVIG full | **LUDVIG pipeline (authors' code)** | LUDVIG's own CLIP crop pyramid + DINOv2 ViT-g/14 (PCA 40) graph diffusion | `semantic/LUDVIG` |
| Occam full | **Occam's LGS pipeline on LangSplat features (authors' code)** | LangSplat SAM ViT-H 3-level features, Occam's centre-pixel lift | `semantic/LGS` |

Ways of turning 2D teachers into per-Gaussian features:

| Old label | Method |
| --- | --- |
| lift / L | **Blend-weight lift** (ours): every pixel's feature averaged onto the Gaussians by their alpha-blending weights; no training |
| LUDVIG lift | **LUDVIG's lift** (authors' code): the same estimator |
| Occam lift | **Occam's LGS centre-pixel lift** (authors' code): each Gaussian takes the feature at its centre pixel, best-weighted view |
| F / FMGS | **FMGS feature field**: hash grid + MLP heads trained against the frozen splat (dropped 13 Oct, too heavy for the lab GPU) |
| -C | CLIP only |
| -CD (lift) | CLIP + **DINO at query time** (relevancy diffused over a DINO-weighted neighbour graph, clusters split by DINO) |
| -CD (FMGS) | CLIP + **DINO in training** (FMGS paper weights 0.2 CLIP / 0.8 DINO / 0.01 pixel alignment) |
| -CL | LUDVIG's own DINOv2 graph diffusion at query time |

## 1. Main comparison — blend-weight lift (or the paper's own lift), CLIP-only query, floor 0.55

Sorted by total hits. Times are per scene (backroom / flightroom); "2D features" is the teacher extraction, shared by
every backend that uses those teachers.

| Method | Backroom /13 | Flightroom /16 | **Total /29** | Absent detected /6 | Best at ≤ 1 absent (floor) | Median error m (br / fr) | AUROC (br / fr) | 2D features | Lift | Table MB (br / fr) | Query ms (br / fr) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Occam's LGS pipeline on LangSplat SAM ViT-H features** | 12 | 13 | **25** | **1** | **25** (0.52–0.55) | 0.27 / 0.30 | 0.92 / **1.00** | 5.1 h / 4.7 h | **34 s / 28 s** | 2093 / 1493 | 2728 / 1965 |
| LangSplat SAM ViT-H levels, our lift, skip uncovered | 12 | 12 | 24 | 1 | 24; 25 without level choice (0.54) | 0.25 / 0.31 | 0.92 / 1.00 | 5.1 h / 4.7 h | 17.6 / 21.4 min | 2483 / 1771 | 2688 / 1955 |
| LangSplat SAM ViT-H levels, our lift, pyramid fill | 11 | 12 | 23 | 1 | 24 (0.575) | 0.24 / 0.30 | 0.92 / 1.00 | 5.1 h / 4.7 h | 18.2 / 19.6 min | 2483 / 1771 | 2718 / 1957 |
| Per-query-scale CLIP pyramid (**default on main**) | 9 | 13 | 22 | 2 | 19 (0.60) | 0.21 / 0.25 | 0.87 / 0.90 | 32 / 53 min | 17.4 / 22.6 min | 2483 / 1771 | 2698 / 1959 |
| SAM ViT-B area levels + pyramid fallback | 9 | 12 | 21 | 2 | 18 (0.60) | 0.19 / 0.20 | 0.87 / 0.94 | 41 / 47 min | 14.7 / 16.8 min | 2483 / 1771 | 2673 / 1944 |
| SAM ViT-B area levels + fallback, no level choice | 10 | 11 | 21 | 1 | 21 (0.55) | 0.17 / 0.19 | 0.87 / 0.94 | 41 / 47 min | 14.7 / 16.8 min | 2483 / 1771 | 712 / 530 |
| Averaged CLIP pyramid (the original) | 10 | 10 | 20 | 2 | 19 (0.575) | 0.19 / 0.22 | 0.85 / 0.90 | 31 / 50 min | 3.0 / 4.4 min | 924 / 659 | 779 / 537 |
| SAM ViT-B segments (unfilled) | 8 | 11 | 19 | 1 | 19 (0.55) | 0.15 / 0.26 | 0.80 / 0.98 | 38 / 45 min | 2.8 / 4.3 min | 924 / 659 | 717 / 533 |
| LUDVIG pipeline (authors' code), CLIP only | 9 | 10 | 19 | 1 | 19 (0.55) | 0.17 / 0.21 | 0.82 / 0.83 | 29 / 37 min (+ CLIP) | — | 616 / 436 | 973 / 590 |
| CLIP ViT-L/14 pyramid (calibrated floor) | 8 | 11 | 19 | 1 | — (same tables as below) | 0.16 / 0.27 | 0.77 / 0.96 | 216 / 363 min | 3.7 / 5.4 min | 1183 / 844 | 1450 / 900 |
| LUDVIG pipeline with its own DINOv2 graph diffusion | 9 | 9 | 18 | 1 | — | 0.22 / 0.19 | 0.82 / 0.83 | 29 / 37 min + 2–4 min diffusion | — | 616 / 436 | 901 / 593 |
| CLIP ViT-L/14 pyramid (ViT-B floor) | 8 | 10 | 18 | 1 | 20 (0.48) | 0.17 / 0.28 | 0.77 / 0.96 | 216 / 363 min | 3.7 / 5.4 min | 1183 / 844 | 1056 / 800 |

Missed by every method: **white bucket, keyboard, floor lamp, drone gate**. "Ceiling fan" (backroom) and "recycling bin"
(flightroom) fire as absent objects for every method at every floor — probably look-alikes that really are there.

## 2. Same teachers, three lift implementations (controlled, 13 Oct)

The authors' code lifted **our** Gaussians, refined cameras and cached teachers; our query and evaluator scored all.

| Lift | Averaged CLIP pyramid: CLIP / CLIP+DINO query, hits /29 | Per-query-scale pyramid: CLIP / CLIP+DINO query | Absent detected (CLIP, pyramid / per-scale) | Lift time backroom (pyramid / per-scale) | Lift time flightroom | Gaussians that get a feature |
| --- | --- | --- | --- | --- | --- | --- |
| Blend-weight lift (ours) | 20 / 20 | 22 / 22 | 2 / 2 | 181 s / 1064 s | 262 s / 1364 s | 99.9 % / 99.6 % |
| LUDVIG's lift (authors' code) | 20 / 20 | 22 / 22 | 2 / 2 | 369 s / 784 s | 633 s / 1352 s | 99.9 % / 99.6 % |
| Occam's LGS centre-pixel lift (authors' code) | 21 / 19 | 22 / 20 | 2 / 3 | 28 s / 124 s | 38 s / 74 s | 95.2 % / 92.7 % |

LUDVIG's lift equals ours (per-Gaussian cosine 1.0000). Occam's is 6.5–18× faster and within ±1–2 queries. **The lift is
not the bottleneck; the 2D teachers are.**

## 3. Every teacher method × backend (hits /29, floor 0.55)

| Teachers | Lift, CLIP | Lift, CLIP + DINO at query time | FMGS, CLIP only | FMGS, paper weights (DINO in training) | FMGS training (CLIP only / paper), br / fr |
| --- | --- | --- | --- | --- | --- |
| Averaged CLIP pyramid | 20 | 20 | 15 | 11 | 13.9 / 11.5 min · 31.4 / 25.2 min |
| Per-query-scale CLIP pyramid | **22** | **22** | 15 | 8 | 13.6 / 11.4 · 30.6 / 25.2 |
| SAM ViT-B segments (unfilled) | 19 | 15 | 9 | 6 | 14.0 / 11.7 · 30.6 / 25.4 |
| SAM ViT-B area levels + pyramid fallback | 21 | 21 | 12 | 6 | 13.6 / 11.3 · 30.3 / 25.2 |
| … no level choice | 21 | — | 11 | — | same tables |
| CLIP ViT-L/14 pyramid (ViT-B floor) | 18 | 17 | 8 | 4 | 21.7 / 17.5 · 43.2 / 34.3 |
| CLIP ViT-L/14 pyramid (calibrated floor) | 19 | 18 | 10 | 5 | same tables |
| LangSplat SAM ViT-H levels, skip uncovered | 24 | 24 | not run | not run | — |
| LangSplat SAM ViT-H levels, pyramid fill | 23 | 23 | not run | not run | — |
| LUDVIG pipeline (its CLIP + DINOv2 ViT-g) | 19 | 19 (18 with its own diffusion) | — | — | — |

- DINO at query time never adds a hit; it sometimes removes a false positive (+50–70 ms per query).
- FMGS never beats the lift. With the paper weights its CLIP channel fragments into scattered Gaussians (the 0.2-weighted
  CLIP term is ~4 orders of magnitude below the DINO term), so many queries return no candidate.

## 4. Floor sweep (post-hoc): hits /29 · absent detected /6

| Floor | 0.46 | 0.48 | 0.50 | 0.52 | 0.54 | **0.55** | 0.575 | 0.60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Occam's LGS on LangSplat SAM ViT-H | 25 · 5 | 25 · 5 | 25 · 2 | 25 · 1 | 25 · 1 | **25 · 1** | 24 · 1 | 22 · 1 |
| LangSplat SAM ViT-H, our lift, skip | 24 · 5 | 24 · 5 | 24 · 2 | 24 · 2 | 24 · 1 | **24 · 1** | 24 · 1 | 23 · 1 |
| … skip, no level choice | 24 · 4 | 25 · 2 | 25 · 2 | 25 · 2 | 25 · 1 | **24 · 1** | 24 · 1 | 18 · 1 |
| LangSplat SAM ViT-H, our lift, fill | 24 · 6 | 24 · 4 | 24 · 2 | 24 · 2 | 24 · 1 | **23 · 1** | 24 · 1 | 22 · 1 |
| Per-query-scale CLIP pyramid | 24 · 5 | 24 · 5 | 24 · 5 | 24 · 5 | 23 · 3 | **22 · 2** | 21 · 2 | 19 · 1 |
| SAM ViT-B area levels + fallback | 24 · 5 | 24 · 4 | 24 · 4 | 23 · 2 | 23 · 2 | **21 · 2** | 19 · 2 | 18 · 1 |
| … no level choice | 24 · 2 | 24 · 2 | 23 · 2 | 22 · 2 | 21 · 1 | **21 · 1** | 17 · 1 | 14 · 1 |
| Averaged CLIP pyramid | 24 · 5 | 24 · 5 | 23 · 4 | 22 · 2 | 22 · 2 | **20 · 2** | 19 · 1 | 18 · 1 |
| SAM ViT-B segments (unfilled) | 23 · 5 | 22 · 4 | 22 · 2 | 20 · 2 | 19 · 1 | **19 · 1** | 15 · 1 | 13 · 1 |
| LUDVIG pipeline (authors' code) | 24 · 5 | 23 · 4 | 23 · 3 | 21 · 2 | 20 · 2 | **19 · 1** | 18 · 1 | 14 · 1 |
| CLIP ViT-L/14 pyramid | 22 · 3 | 20 · 1 | 19 · 1 | 19 · 1 | 18 · 1 | **18 · 1** | 16 · 1 | 10 · 1 |

Every method tops out at 24–25/29 at a low floor; what separates them is **how many absent objects fire on the way**.
The region-level methods (LangSplat SAM ViT-H) keep 24–25 hits with only one absent object over a wide floor range, which
is why they are the most robust choice. The per-query-scale pyramid's lead at 0.55 is a floor effect: taking the
maximum over scale groups raises every peak by ~0.045, including those of absent objects.

### 4b. Acceptance curve (30 Nov, post-hoc, same eval files): how many hits survive when absent objects must stay silent

Each query's top candidate is fixed by the floor-0.55 evaluation; a stricter acceptance threshold on the peak relevancy
then decides whether that candidate is reported (`evaluate.accept_curve`, `semantics/scripts/accept_curve.py`, commit
`7d36ace`, intellisense08). Pooled over backroom + flightroom, 29 present / 6 absent.

| Method | Hits at floor 0.55 · absent firing | Hits with 0 absent firing | hit_auc |
| --- | --- | --- | --- |
| Occam's LGS on LangSplat SAM ViT-H | 25 · 1 | **19** | 0.828 |
| LangSplat SAM ViT-H, our lift, skip | 24 · 1 | **20** | 0.805 |
| LangSplat SAM ViT-H, our lift, fill | 23 · 1 | 19 | 0.770 |
| Per-query-scale CLIP pyramid | 22 · 2 | 13 | 0.695 |
| SAM ViT-B area levels + fallback | 21 · 2 | 11 | 0.655 |
| Averaged CLIP pyramid | 20 · 2 | 10 | 0.632 |
| LUDVIG pipeline | 19 · 1 | 9 | 0.598 |
| CLIP ViT-L/14 pyramid | 19 · 1 | 7 | 0.586 |

hit_auc = area under hit rate vs absent-firing rate (its maximum is the hit rate). With peak height as the only
"is it there?" signal, silencing the one absent object that fires costs the best method 6 hits: the peak of "ceiling
fan" in backroom is higher than the peaks of 6 correctly localised present objects. This is the false-positive gap
the next round has to close with better acceptance signals than the peak (HANDOVER §4, §10).

### 4c. Enlarged pool — DEV split only (1 Dec 2026, intellisense08, branch `semantic/pool`, floor 0.55)

`python -m radiance_semantics.evaluate --scene <s> --set pool --split dev` (runs and writes only dev queries, to
`eval/pool_dev/`; the test split has not been run). 14 present / 9 absent over mid_gate, flightroom and backroom. mid_gate
tables use raw poses (HANDOVER §10). Scores use the backroom ground truth as amended on 1 Dec (second model airplane, see
below). Before the amendment the pyramid had 0 · 2 in backroom and 11/14 pooled (hits at 0 absent firing 7, hit_auc 0.730).

| Method | mid_gate (9 / 3) | flightroom (3 / 3) | backroom (2 / 3) | **Pooled hits · absent firing** | Hits with 0 absent firing | hit_auc |
| --- | --- | --- | --- | --- | --- | --- |
| Per-query-scale CLIP pyramid | 8 · 1 | 3 · 1 | 1 · 2 | **12/14 · 4/9** | — | — |
| LangSplat SAM ViT-H, our lift, skip | 8 · 2 | 1 · 3 | 0 · 2 | 9/14 · 7/9 | 6 | 0.579 |
| Occam's LGS on LangSplat SAM ViT-H | 8 · 1 | 1 · 1 | 0 · 2 | 9/14 · 4/9 | 4 | 0.579 |

Where the misses landed (checked by reprojection, `annot_tools check`):
- **Ceiling.** LangSplat and Occam put "drone", "quadcopter" (flightroom), "model airplane" and "airplane" (backroom) and
  "camera tripod" (mid_gate) on bare ceiling or light fixtures (z ≈ −3.2 to −5.6 m). Large uniform SAM regions seem to carry
  generic embeddings, which probably also drives LangSplat's absent firing (7/9). The pyramid does not do this.
- **Ground truth (my annotation, now fixed):** backroom has a second model airplane on a bench (frames 23–25). The pyramid's
  "model airplane" goes there. Added on 1 Dec as a second instance with a dated note (`backroom_pool.json`, dev split); it is a hit now. "airplane" lands on the annotated plane's wing, 1.7 m from
  the centre point (the large-object extent problem).
- **Ambiguous query:** mid_gate "water bottle" goes to the 5-gallon jug (pyramid), which is literally a water bottle.
- **Look-alike:** Occam's "camera tripod" goes to the stepladder.
- Absent firing comes from the hard negatives: traffic cone (orange board), toaster (microwave), guitar, refrigerator.

### 4d. Scene-structure canonical negatives — DEV only (1 Dec 2026, intellisense08, `semantics/scripts/neg_sweep.py`)

LERF's canonical negatives ("object", "things", "stuff", "texture") are extended with **struct** = + "ceiling", "wall",
"floor", or **struct+** = struct + "ceiling light", "window". Relevancy is the minimum over the pairwise softmaxes, so extra
negatives can only lower it. Everything else stays at default (floor 0.55). The data are all dev queries: the old Phase 5 sets
(29 / 6) + the pool's dev split (14 / 9) = **43 present / 15 absent** over backroom, flightroom and mid_gate. These phrases were
chosen *after* seeing the dev ceiling misses (§4c), so they must be confirmed on test. Raw output:
`Research notes/experiment results/2026-12-01_struct_negatives/neg_sweep.json`.

| Method | Negatives | Hits /43 | Absent firing /15 | **Hits with 0 absent firing** | hit_auc |
| --- | --- | --- | --- | --- | --- |
| Per-query-scale CLIP pyramid | LERF | 34 | 6 | 16 | 0.738 |
| | struct | **36** | **4** | **28** | **0.808** |
| | struct+ | **36** | **4** | **28** | **0.808** |
| LangSplat SAM ViT-H, our lift | LERF | 33 | 8 | 25 | 0.736 |
| | struct | 34 | 5 | 28 | 0.774 |
| | struct+ | 34 | 4 | 29 | 0.777 |
| Occam's LGS | LERF | 34 | 5 | 23 | 0.752 |
| | struct | 35 | 5 | 24 | 0.789 |
| | struct+ | 35 | 4 | 24 | 0.791 |

(With the backroom ground truth amended on 1 Dec. The first run, before the amendment, is
`neg_sweep_before_gt_fix.json`: every method one hit lower, except LangSplat and Occam under LERF, which are unchanged.)

On the old 29 / 6 alone: Occam goes 25 hits · 1 absent → **25 · 0** with struct+ (hits at 0 absent firing 19 → 25), and
LangSplat goes 24 · 1 → 24 · 0 (20 → 24).

What changed per query:
- **The backroom "ceiling fan" (absent) stops firing for every method.** Pyramid 0.686 → 0.530 with struct; LangSplat and Occam
  need struct+ (0.642 → 0.536, 0.647 → 0.540). It was matching the real ceiling and its lights.
- **Pyramid gains 2 hits:** backroom "swivel chair" (0.785 → 0.432 m: the top cluster leaves the floor) and pool "airplane"
  (1.73 → 0.46 m). It also stops firing on backroom "guitar".
- **LangSplat/Occam also stop firing on** "guitar" (flightroom, mid_gate) and "refrigerator" (flightroom). The ceiling misses
  (drone, quadcopter, tripod) turn into "no candidate" or another wrong object, not into hits. Their "model airplane" leaves
  the ceiling for the bench-top second airplane (z ≈ −1.1 m): **+1 hit each** with the amended ground truth.
- **Absents still firing with struct:** pyramid: flightroom "recycling bin" (0.561; a blue bin stands behind the netting),
  mid_gate "traffic cone", flightroom "toaster". Occam struct+ adds mid_gate "traffic cone" at 0.550, exactly on the floor.

**Reading:** a free, query-time change that removes the false positive that cost the most (ceiling fan) for every method.
For the pyramid it is also the largest single gain measured (hits at 0 absent firing 16 → 28 of 43). It is a candidate default
(`query.Settings.negatives`), but changing Galley's query behaviour is Suhan's decision, and the dev-chosen phrases must hold
on test first.

### 4e. Ground-truth fixes and the box hit rule — DEV (1 Dec 2026, intellisense08, commit `d89bce4`)

**Box rule** (Suhan, 1 Dec): an instance can carry an annotated extent. `hit_box` = the old rule OR the top centroid within
0.75 m of that box (inside = 0). It is a superset of the old rule, and the old rule is still reported as `hit`. 40 extents
over the three scenes (every object ≥ ~0.5 m except backroom's 9 wall cabinets, one backroom office chair and the purple
foam mat): `annot_tools.py boxsheet --visible` (unoccluded views ≥ 40° apart) → 2D boxes read off full-resolution grids →
`annot_tools.py box` (splat-depth pixels in a depth band, 2–98th percentile) → wireframe check in 3 other views. Thin
floor-standing objects are extended to the floor; the backroom tripod is manual. Records:
`docs/phase5_queries/amendments_2026-12-01_boxes.json`, specs in `pool_picks/`.

**Ground-truth fixes** (`amendments_2026-12-01.json`, applied by `scripts/gt_amend.py` to the docs copy and the scene's
`queries.json`):
- backroom "white bucket": **moved 1.84 m**. The October point (SfM) sat on a table leg and paper bag; the real bucket is
  placed from 5 views (0.09 m spread), including frame 121, the original reference. This was the "wrong object, 1.8 m"
  miss of every method.
- "water bottle" (mid_gate pool, flightroom phase5): the 5-gallon jug is accepted as a second instance.
- Checked and left as they were: one blue bin in backroom and one PVC gate in flightroom (not several, as suspected on
  30 Nov); the glass-door cabinets already had 9 instances.

All dev queries (43 present / 15 absent), floor 0.55, structure negatives (§4d):

| Method | Hits, old rule | **Hits, box rule** | Absent firing | Hits at 0 absent firing (box) | hit_auc (box) |
| --- | --- | --- | --- | --- | --- |
| Per-query-scale CLIP pyramid | 38 | **38** | 4 | 29 | 0.853 |
| LangSplat SAM ViT-H, our lift (struct+) | 35 | **38** | 4 | 33 | 0.870 |
| Occam's LGS (struct+) | 36 | **38** | 4 | 25 | 0.858 |

The three methods tie at **38/43 = 88 %**. The box rule changes nothing for the pyramid. It gives LangSplat/Occam the
airplane, floor lamp and water jug near-misses.

Left for the pyramid: camera tripod (backroom), keyboard, floor lamp (no candidate above the floor), hose reel, drone gate
(wrong object). Absents firing: traffic cone ×2 (orange board / orange things), toaster (microwave), recycling bin
(flightroom: a real blue bin stands behind the netting, so this is arguably correct).

### 4f. OWLv2 verifier — DEV (1 Dec 2026, intellisense08)

`radiance_semantics/verify.py` + `semantics/baselines/owl_features.py` (conda env `owlv2`: torch 2.3.1 cu121,
transformers 4.44.2, google/owlv2-base-patch16-ensemble).
- **Offline (GPU, per scene, ~0.5 s/frame, fp32):** OWLv2's query-independent per-box outputs (box, unit class embedding,
  logit shift / scale) for the 1,500 most object-like boxes of every photo (~0.5–0.8 GB per scene), plus low-res splat
  depth for occlusion (`scripts/owl_depths.py`).
- **Query time (CPU, numpy):** each 3D candidate is projected into ≤ 4 unoccluded photos ≥ 20° apart. OWLv2 boxes matching
  the projected box are scored as sigmoid((<ê_img, ê_txt> + shift)·scale), with the text "a photo of a {query}". The
  candidate's score is the mean of its best two views.
- **Check:** the manual score equals the model's own logits to 8e-6 in fp32; fp16 autocast moved them by up to 3, so the
  features are fp32.

Evaluation `scripts/owl_eval.py`, all dev queries, structure negatives, box rule. "@0abs" = hits with no absent object
firing.

| Method | Floor | Hits (all accepted) | Absent firing | @0abs by peak | by OWLv2 | by peak × OWLv2 | **by rank mean** | hit_auc peak → rank mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pyramid | 0.55 | 38 | 4 | 29 | 29 | 29 | 30 | 0.853 → 0.863 |
| Pyramid | 0.50 | **40** | 12 | 29 | 31 | 33 | **35** | 0.873 → **0.913** |
| LangSplat levels | 0.55 | 38 | 4 | 33 | 32 | 32 | 35 | 0.870 → 0.876 |
| LangSplat levels | 0.50 | **40** | 10 | 33 | 29 | 33 | **36** | 0.891 → 0.905 |
| Occam's LGS | 0.55 | 38 | 4 | 25 | 32 | 32 | 34 | 0.858 → 0.870 |
| Occam's LGS | 0.50 | 38 | 9 | 25 | 28 | 33 | **36** | 0.857 → 0.876 |

Rank mean = the average of the two scores' ranks over the queries. It is data-dependent, so it needs a fixed calibration
(fitted on dev, frozen before test) before it can be deployed. Peak × OWLv2 is a fixed formula.

What it shows:
- **OWLv2 separates correct goals from absent objects better than peak relevancy for the pyramid** (AUROC 0.963 vs 0.923
  at floor 0.50). The two signals are complementary, so combining them is better than either alone everywhere.
- **Lower floor plus verifier is the useful pairing:** floor 0.50 recovers 2 hits (40/43 = 93 % for the pyramid and
  LangSplat). The combined score then keeps 35–36 hits with no absent object firing, against 29–33 at floor 0.55 by peak.
- **Re-ranking the top 5 by OWLv2** gains at most 1 hit (pyramid at 0.55: hose reel) and loses some at 0.50. Not useful
  as it stands.
- **OWLv2 is fooled by the look-alikes chosen on purpose:** "basketball" scores 0.29 on the beach ball, "toaster" 0.27 on
  the microwave.
- **It also scores some real objects low:** camera tripod (0.05, thin), purple foam mat, drone / quadcopter on the rack,
  "PVC pipe frame".

All of this is dev, with settings chosen after seeing dev. **Confirm on the test split once**, after freezing the floor,
the negatives and the combination.

### 4g. TEST split, run once (1 Dec 2026, intellisense08, config frozen in commit `2dbadd3`)

The configuration was frozen on dev and committed before any method saw the test queries:
`docs/phase5_queries/frozen_test_config_2026-12-01.json`.
- **Query:** floor 0.50, struct+ negatives.
- **Acceptance score:** peak × OWLv2 of the top candidate.
- **Operating thresholds** (just above the highest dev absent object): pyramid 0.1593, LangSplat 0.17, Occam 0.1759.
- **Test set:** the pool's test split, 24 present / 16 absent (mid_gate 18 + 5, flightroom 5 + 6, backroom 1 + 5).
- **Run:** `owl_eval.py --split test --config …`. Raw output:
  `Research notes/experiment results/2026-12-01_test_split/owl_eval_test.json`.

The box rule and the old rule give identical numbers on test.

| Method | **Frozen operating point**: hits · wrong goals · absent firing | All candidates accepted (floor 0.50): hits · absent firing | Threshold-free, peak × OWLv2: hits at 0 absent firing · hit_auc | Floor 0.55, accept by peak (structure negatives; the old default with LERF's 4 negatives was not run on test): hits · absent · @0abs |
| --- | --- | --- | --- | --- |
| Per-query-scale CLIP pyramid | **20/24 (83 %, 95 % CI 63–95) · 0 · 0/16** | **24/24 (100 %, CI 86–100)** · 10/16 | **23/24 · 0.995** | 22/24 · 2/16 · 9 |
| LangSplat SAM ViT-H, our lift | 20/24 · 0 · 0/16 | 22/24 · 11/16 | 21/24 · 0.911 | 22/24 · 3/16 · 13 |
| Occam's LGS | 19/24 · 0 · 0/16 | 23/24 · 4/16 | 21/24 · 0.951 | 21/24 · 3/16 · 10 |

What it shows:
- **Goal choice:** at floor 0.50 the pyramid picks the right object for **every** present test query (24/24). LangSplat
  gets 22 and Occam 23. Dev was 40/43 for the pyramid and LangSplat.
- **False positives:** the verifier holds up on unseen queries. **No absent object is accepted and no wrong goal is
  accepted** at the frozen thresholds, for all three methods. Accepting by peak alone, the pyramid keeps only 9 hits
  before the first absent object fires. With peak × OWLv2 it keeps 23 of 24.
- **The frozen thresholds were conservative:** they rejected 4 correct pyramid goals (box of Cheerios 0.084, black storage
  bin 0.014, softbox light 0.108, paper plate 0.149). Dev's hardest absents (basketball on the beach ball, toaster on the
  microwave) set them at 0.16, while every test absent scored ≤ 0.062 (traffic cone 0.03 for the pyramid). A threshold
  set on a larger, more varied dev set would sit lower.
- **Against floor 0.55 with peak acceptance** (structure negatives; 22/24 hits, 2/16 absents firing, 9 hits at 0 absent firing):
  the pyramid with the verifier is better on both accuracy and false positives. The old default with LERF's 4 negatives was
  not run on test.

Caveats: 24 present queries (one query = 4 points; 100 % has a 95 % interval of 86–100). 18 of them are mid_gate, a clean
mocap room. Object classes overlap with the dev sets of other scenes ("floor lamp", "microwave", "log stump" are dev in
one scene and test in another). The box rule never mattered on test. This is the result to report, with these caveats,
until the larger pool (src_open, more queries) exists.

### 4h. Recalibration on the folded dev set, and the remaining misses (5 Dec 2026, intellisense08, branch `semantic/pool`)

**Set.** On 5 Dec Suhan chose to fold the 1 Dec test split (run once, §4g) into dev. Everything below is fitted and
measured on the same **67 present / 31 absent** queries (old Phase 5 sets + pool dev + pool test, three scenes), so it is
in-sample. **There is no held-out test now.** The transfer estimate is **leave-one-scene-out (LOSO)**: fit the threshold
on two scenes, apply it to the third, and pool the three results. The next frozen test needs new queries (src_open or
`pool2`).

**What was tried** (`scripts/owl_eval.py --split devtest`, `scripts/owl_contrast.py`, `scripts/recalibrate.py`;
floor 0.50 and 0.45, struct+ negatives, box rule):
- **Fused relevancy** (`query.fused_relevancy`): the per-Gaussian mean of two or three methods' relevancies on the same
  splat. The pyramid's goal misses (floor lamp, drone gate, hose reel) and LangSplat's (drone, quadcopter, tripod) do not
  overlap.
- **Goal choice among the top 5:**
  - `top1`: the relevancy top candidate.
  - `owl`: highest OWLv2 score.
  - **`prod`**: (cluster score / top cluster score)^0.5 × OWLv2.
  - `guard`.
  - `prodc` (prod × contrast).
- **Vocabulary contrast** in the verifier (`verify.py`):
  - On the candidate's best OWLv2 box, it measures the query's logit minus the best logit among COCO's 80 class names
    (`baselines/vocab_coco80.txt`, a fixed published list).
  - Labels whose OWLv2 text embedding has cosine ≥ 0.8 with the query (synonyms) are ignored.
  - "toaster" on the microwave and "basketball" on the beach ball now score −2.0 and −1.5, so the look-alikes lose to
    the real name.
- **Acceptance score:**
  - `po`: peak × OWLv2 (the 1 Dec rule).
  - **`poc`**: peak × OWLv2 × sigmoid(contrast).
- **Threshold rules:**
  - `max0`: just above the highest absent object.
  - `cost`: maximise hits − wrong − 2·absent.

Folded dev, floor 0.50. Columns:
- "goals": correct top goals with every candidate accepted;
- "@0abs": threshold-free hits before the first absent object fires;
- "max0": hits / wrong goals / absents firing at the max0 threshold;
- "LOSO": the same, with each scene's threshold fitted on the other two.

| Method · goal choice · acceptance | Goals /67 | @0abs | max0 threshold → h / w / f | LOSO h / w / f | hit_auc |
| --- | --- | --- | --- | --- | --- |
| Pyramid · top1 · peak × OWLv2 (**the 1 Dec frozen config**) | 64 | 53 | 0.159 → 53 / 0 / 0 | 54 / 0 / 1 | 0.939 |
| Pyramid · prod · peak × OWLv2 | 65 | 54 | 0.159 → 54 / 0 / 0 | 54 / 0 / 1 | 0.948 |
| Pyramid · top1 · with contrast | 64 | 59 | 0.072 → 59 / 1 / 0 | 59 / 1 / 1 | 0.949 |
| **Pyramid · prod · with contrast (proposed)** | **65 (97 %)** | **60** | **0.072 → 60 / 1 / 0 (90 %)** | **60 / 1 / 1** | **0.963** |
| LangSplat levels · prod · with contrast | 61 | 56 | 0.081 → 56 / 0 / 0 | 57 / 0 / 2 | 0.899 |
| Occam's LGS · prod · with contrast | 61 | 57 | 0.071 → 57 / 0 / 0 | 58 / 0 / 2 | 0.905 |
| Pyramid + LangSplat fused · prod · with contrast | 65 | 60 | 0.078 → 60 / 0 / 0 | 60 / 0 / 2 | 0.965 |
| Pyramid + LangSplat fused, floor 0.45 · prod · peak × OWLv2 | **66 (98.5 %)** | 57 | 0.167 → 57 / 0 / 0 | 57 / 0 / 1 | 0.961 |

Full grid (every method, fusion, floor, rule, score): `Research notes/experiment results/2026-12-05_recalibration/recal_c.json`.

What it shows:
- **Goal choice is now ≥ 97 %.** The `prod` re-rank fixes the pyramid's hose reel (the right object was 2nd with a
  much higher OWLv2 score) and costs nothing. Fusion at floor 0.45 picks the right object for 66 of 67, but it needs
  LangSplat's 3.5 h tables and does no better once acceptance is applied.
- **Acceptance was the bottleneck, and the contrast fixes most of it.** Two look-alikes (toaster on the microwave,
  basketball on the beach ball) had pinned the 1 Dec threshold at 0.16. With the contrast they fall below 0.02, and the
  threshold drops to 0.072: **+7 correct goals accepted at 0 absents** (53 → 60, 79 % → 90 %). LOSO keeps 60, with one
  absent firing (backroom held out: its fitted threshold is 0.027).
- **`owl` re-ranking alone and `prodc` do not help.** Of the folded test split's four 1 Dec rejections, paper plate is
  now accepted. Cheerios (0.060), softbox (0.044) and black storage bin (0.009) are still rejected.
- **Fusion with Occam, and the three-way fusion, are worse** than the pyramid alone at floor 0.50.

**Remaining misses of the proposed configuration (7 of 67):**
- **Wrong goal (2):**
  - flightroom "floor lamp": picks the tall light stand by the netting, a real look-alike (OWLv2 0.14 on it, and the
    contrast agrees). Rejected by the threshold.
  - flightroom "drone gate": a wrong PVC structure; **accepted** (0.103), the one wrong goal.
- **Right goal, rejected by the threshold (5):**
  - backroom camera tripod (OWLv2 0.04, thin);
  - flightroom upholstered chair (the contrast prefers COCO's "chair" or "couch");
  - mid_gate box of Cheerios, black storage bin, softbox light.
- **The threshold is set by** the backroom "ceiling fan" absent at 0.0718 (a ceiling light fixture), the next is
  backroom "microwave" on a small bench display at ~0.03.

Caveats:
- All of this is fitted on the same 67 / 31 queries. The re-rank exponent (0.5), the contrast vocabulary (COCO-80, not
  tuned) and the synonym cosine (0.8, not tuned) were set once and not swept.
- One wrong goal is accepted. If a wrong goal must cost as much as an absent firing, the operating threshold has to rise
  above the drone gate (0.103), and that costs about 4 hits.
- Proposed config: `docs/phase5_queries/recalibrated_config_2026-12-05.json`. It is **not the default**; Suhan decides.

### 4i. Held-out test pool2, run once (8 Dec 2026, intellisense08, set frozen in commit `609c8ec`)

The 7 Dec default, unchanged (per-query-scale CLIP pyramid, floor 0.50, struct+ negatives, OWLv2 goal check at 0.072),
`evaluate --set pool2 --variants L-C` per scene, box rule. The set is described in SEMANTICS.md §21. Nothing has been tuned on it.

| Tier | Present | Right goals | Accepted right | Accepted wrong | Right but rejected | Absents accepted |
| --- | --- | --- | --- | --- | --- | --- |
| New objects (truly held out) | 10 | 8 | **8** | 0 | 0 | — |
| New phrasings of dev objects (only the wording is new) | 45 | 37 | **36** | 2 | 1 | — |
| New absents | — | — | — | — | — | **2/20** |
| **All** | 55 | 45 | **44 (80 %)** | 2 | 1 | 2/20 |
| *Folded dev, for reference (§4h)* | *67* | *65* | *60 (90 %)* | *1* | *5* | *0/31* |

- **New objects:** white sacks, white bags, yellow box, yellow cardboard box, toy helicopter, RC helicopter and computer
  monitor / computer screen are accepted at the right goal. The **laptop** (flightroom) misses under both names: the goal
  goes 3.5 m away and the check rejects it (0.004, 0.026), so there's no wrong flight.
- **Wrong goals accepted (2):** mid_gate "photography light" (the softbox; goal 4.0 m off, 0.148) and mid_gate "tripod
  stand" (6.5 m off, 0.091). Both are objects the dev set already finds only weakly (the softbox and tripod are among
  the 7 dev misses).
- **Absents accepted (2): "toilet"** in backroom (0.086) and in flightroom (0.089), just above 0.072. This is the fragile
  threshold that §4h warned about, which was set by one dev absent (ceiling fan, 0.0718). 18 of the 20 are rejected.
- **Other phrasing misses (rejected, so safe):** tripod stand and plastic pail (backroom), standing lamp, plate and black
  tote bag (flightroom), black plastic tote (mid_gate). The right goal for "toy car rug" was rejected (0.035).
- Outputs: `<scene>/semantics/<run>/eval/pool2/L-C.json`.

### 4j. View selection for the goal check — DEV, negative (9 Dec 2026, intellisense08, after commit `e3e4bfb`)

Question: the goal check rejects five right goals on dev (camera tripod 0.024, upholstered chair 0.061, box of Cheerios
0.060, black storage bin 0.009, softbox light 0.044). Do better views fix them without letting absents in? Each of the 89
top candidates on the folded dev set (65 right, 2 wrong, 22 absents that have a candidate) was scored by OWLv2 in
**every** training view that sees it (`semantics/scripts/view_diag.py`). Then selection rules were replayed offline
(`view_sim.py`). Re-ranking among the top 5 was not replayed.

What the per-view scores show:
- The current picks (closest to the image centre plus 0.03 × depth; occlusion tested only at the centroid's pixel) include
  views where the object is almost hidden. Three of the chair's four views show 0–3 % of its box.
- Better views exist for every one of the five: chair 0.51 (off-centre views), black bin 0.29 (frame 0233), tripod 0.30.

| Rule (n views ≥ 20° apart, then combine) | Right accepted at 0.072 | Absents accepted at 0.072 | Highest absent | Right above highest absent | AUROC right vs absent |
| --- | --- | --- | --- | --- | --- |
| **Current** (centre offset, 4 views, mean of best 2) | **60** | **0** | 0.072 | **60** | **0.990** |
| Largest visible (area × visible fraction), 6–8 views, mean of best 2 | 61 | 2 | 0.083 | 61 | 0.985 |
| Largest visible, 6–8 views, best 2 for score, contrast over all | 62 | 4 | 0.108 | 60 | 0.984 |
| Largest visible, 6–8 views, mean of all | 60 | 0 | 0.066 | 60 | 0.985 |
| Visible-weighted mean, 6–12 views | 60 | 0 | 0.061 | 60 | 0.985 |
| Centre offset, 6–8 views, mean of best 2 | 61 | 1 | 0.081 | 61 | 0.987 |

- **Better views raise absent scores as much as right ones.** An absent's candidate is a real object (often a look-alike),
  so a clearer view of it raises OWLv2's score too. The best rule gains one right goal, and only after re-fitting the
  threshold above the new highest absent. Every alternative has a lower AUROC than the current rule. That's noise on 65
  queries, so **the goal check is unchanged.**
- What would help instead is something that separates absents from right goals, not something that scores objects more
  clearly: a margin against other text labels on the same box (the contrast term does this, weakly), or a larger set of
  absents to fit the threshold on.
- Reproduce: `python semantics/scripts/view_diag.py <out.json>` (kitchen, CPU, ~10 min), then `view_sim.py <out.json>`.

**Addendum, occlusion (14 Dec 2026, intellisense08, after commit `8741c0b`).** Re-run of `view_diag.py`: the same 89
candidates, and `view_sim.py` reproduces the table (current 60 / 0, AUROC 0.990; best alternative 61 / 2). Two new checks
(`semantics/scripts/occl_sim.py`):
- **Only one of the five rejected right goals is an occlusion case.** The upholstered chair: 3 of its 4 chosen views show
  0–3 % of it, and its best visible view scores 0.51. Box of Cheerios and black storage bin are rejected on fully
  visible views (vis ≥ 0.94), so OWLv2 recognition is the problem there. Camera tripod is thin: its best visible view
  scores only 0.098. Softbox light is half visible, and its best visible view is no better (0.24).
- **A stricter occlusion filter on the current rule doesn't help.**

  | Views kept (visible fraction from splat depth) | Right | Absent | AUROC |
  | --- | --- | --- | --- |
  | Current (centroid-pixel test) | **60** | **0** | **0.990** |
  | vis ≥ 0.25 | 60 | 1 | 0.991 |
  | vis ≥ 0.5 | 55 | 0 | 0.918 |
  | vis ≥ 0.75 | 41 | 0 | 0.725 |

  The visible fraction samples 64 points in the candidate's axis-aligned box. For non-box shapes (chairs, tripods,
  lamps), the empty space in the box reads as occluded, so a strict filter throws away good views. The limit here is
  this proxy, not the depth map.
- Absents' chosen views are less visible than right goals' (mean 0.54 vs 0.60; 46 % vs 34 % below 0.5). So cleaner views
  raise absents as well, as above.

**Addendum 2: visibility from the candidate's own Gaussians (14 Dec 2026).** `semantics/scripts/gauss_vis.py` re-runs
each query and recovers the top candidate's member Gaussians: all 89, every centroid within 1 cm, member counts within
±4 of the evaluated ones because τ is saved rounded. It projects them onto the cached splat depth. A grid cell counts as
visible when the splat's depth there is not in front of the nearest member, within max(5 cm, 3 %), so an object's own
back side is never "occluded". `gauss_sim.py` replays the rules.
- **The measure is right where the box proxy was wrong.** Tripod views go from box vis 0.36 to 0.81, and the softbox from
  0.38–0.42 to 0.64–0.68. The upholstered chair is still the one occlusion case (chosen views 0.24, 0, 0.01, 0.01).
- **Still no gain:**

  | Rule (Gaussian visibility) | Right | Absent | Highest absent | AUROC |
  | --- | --- | --- | --- | --- |
  | Current (centroid-pixel test) | **60** | **0** | 0.0717 | **0.990** |
  | Current rule, vis ≥ 0.25 | 59 | 0 | 0.0717 | 0.990 |
  | Current rule, vis ≥ 0.5 | 60 | 1 | 0.0730 | 0.988 |
  | Current rule, vis ≥ 0.75 | 44 | 0 | 0.0537 | 0.814 |
  | Largest visible, 4–8 views, best 2 | 58 | 1–2 | 0.080 | 0.975 |
  | Largest visible, vis ≥ 0.5, mean of 4–8 | 57 | 0 | 0.0552 | 0.979 |

  Visible views raise the per-object scores (tripod best 0.30 vs 0.05 chosen, softbox 0.31 vs 0.24, chair 0.51). But
  they raise absents' look-alikes just as much, so the 7 Dec rule stays best.
- **So depth quality isn't the limit for occluded objects.** An exact visibility test on the splat's own geometry does
  not beat the centroid-pixel test. A depth model per photo (Depth Anything V2) can at best match this. SEMANTICS.md
  §36 has the feasibility note.

### 4k. Contrast vocabulary and acceptance rule — DEV, no gain (10 Dec 2026, intellisense08, after commit `ba9609d`)

Question: does a broader label vocabulary for the contrast term, or a different combination of peak, OWLv2 score and
contrast, separate absents from right goals better? The OWLv2 boxes that each of the 89 dev top candidates' goal-check
views match were stored (`semantics/scripts/margin_diag.py`) and the rules were replayed offline (`margin_sim.py`).
The ImageNet-1k vocabulary is open_clip's class names, minus one name longer than OWLv2's 16 tokens. It is a fixed list,
not written after seeing the dev absents. The replay of the current rule reproduces the recorded accept scores exactly.

| Vocabulary, synonym cutoff, rule | Right above highest absent | Right above 2nd absent | AUROC |
| --- | --- | --- | --- |
| **Current:** COCO-80, 0.8, peak × OWLv2 × σ(c) | **60** | **63** | 0.990 |
| COCO-80, 0.8–0.9, peak × OWLv2 × σ(c/2) | 61 | 63 | 0.989 |
| COCO-80 + ImageNet-1k, 0.8–0.9, peak × OWLv2 × σ(c) | 61 | 62 | 0.990 |
| ImageNet-1k, 0.8–0.9, peak × OWLv2 × σ(c) | 61 | 61 | 0.989 |
| COCO-80, 0.8, peak × OWLv2 × σ(2c) | 59 | 63 | **0.993** |
| COCO-80 + ImageNet-1k, 0.7 (any rule) | ≤ 60 | ≤ 62 | ≤ 0.992 |
| Without peak (OWLv2 × σ(c)) or without OWLv2 (peak × σ(c)) | ≤ 59 | ≤ 63 | ≤ 0.990 |

- **Dev is at its ceiling for this question.** Only 22 absents produce a candidate, and 60 of the 65 right goals already
  score above all of them. The best of 45 variants gains one query. That's noise, so **nothing changes.**
- **Pool2's failure is the threshold's placement, not the ranking.** The threshold sits on one dev absent ("ceiling fan",
  0.0718), so it doesn't carry over: "toilet" scored 0.086–0.089 on test. A rule can't fix that from 22 absents.
  **More dev absents** can: they need no 3D annotation, only a check that the object isn't in the scene. The threshold
  could then sit at a chosen false-accept rate instead of on a single query.
- Reproduce: `python semantics/scripts/margin_diag.py <out.npz>` (kitchen, CPU, ~5 min), then
  `margin_sim.py <out.npz> --vocab coco80=semantics/baselines/vocab_coco80.txt imagenet=<imagenet names .txt>`.

### 4l. Dev absent set absent2 and the acceptance threshold — DEV (10 Dec 2026, intellisense08, set frozen in commit `95612c7`)

**absent2:** 36 COCO-80 names per scene (108 in total), frozen before any run. These are all of COCO-80 except names
already queried in some scene, or that might be present (or arguably are) in any scene. Each exclusion and its reason is in
`docs/phase5_queries/build_absent2.py`; the scenes were checked on contact sheets of every 12th training photo. Scored with
the default (`evaluate --set absent2 --variants L-C`); the fit is in `semantics/scripts/absent_threshold.py`. Dev absents
now total 139 (31 folded + 108), and 94 of them produce a candidate.

- **absent2 under the default:** 3/108 accepted. "umbrella" in mid_gate goes to the octagonal softbox (an umbrella-style
  light, 0.247; the name is arguable). "baseball bat" in backroom goes to something 1 m from the camera tripod (0.088).
  "cat" in mid_gate goes to the office chair with the plush toy on it (0.073). All three are look-alikes. The rest score
  at most 0.048.

| Threshold | Dev right goals (of 67) | Dev wrong accepted | Dev absents accepted (of 139) | pool2 right (of 55, seen) | pool2 wrong | pool2 absents (of 20) |
| --- | --- | --- | --- | --- | --- | --- |
| **0.072 (current)** | **60** | 1 | **3 (2.2 %)** | 44 | 2 | 2 |
| 0.0733 (≤ 2 % of dev absents) | 60 | 1 | 2 | 44 | 2 | 2 |
| 0.0876 (≤ 1 %) | 58 | 1 | 1 | 43 | 2 | 1 |
| 0.0479 (≤ 5 %) | 62 | 1 | 6 | 44 | 5 | 4 |
| 0.2471 (0 %, above "umbrella") | 36 | 0 | 0 | 22 | 0 | 0 |

- **The current threshold sits at about a 2 % absent false-accept rate on 139 dev absents.** It isn't as fragile as the
  single "ceiling fan" point suggested. Moving it trades right goals for absents at about one for one: 0.0876 rejects
  2 absents and costs 2 right goals on dev; on pool2 it rejects one "toilet" and loses one right goal.
- pool2's 2/20 (10 %) reflects a harder absent mix ("toilet" on look-alikes) and a small count, not a misplaced threshold.
- **No threshold fixes look-alikes.** All the accepted absents (dev and pool2) are look-alikes: umbrella → softbox,
  cat → plush toy, toilet → white bucket-like objects. Rejecting them needs a check that tells the object from its
  look-alike, not a different threshold.
- **Decision (Suhan, 10 Dec): keep 0.072** (≈ 2 % absent false accepts). 0.088 (≈ 1 %) was the alternative, at −2 right goals.

### 4m. H1 — are absent false accepts look-alikes missing from the contrast vocabulary? Refuted (11 Dec 2026, intellisense08, after `5420851`)

The plan of 10 Dec has three hypotheses for false accepts (H1 look-alikes missing from the vocabulary, H2 query-specific
OWLv2 priors, H3 wrong-instance choice). This is H1. Each dev top candidate (folded + absent2: 65 right, 2 wrong, 94 absents
with a candidate) had its goal-check boxes stored (`margin_diag.py --sets folded absent2`). The "inventory" is the names of
the annotated dev objects in that scene; names within 0.5 m of each other are one object. Script: `semantics/scripts/h1_lookalike.py`.

**Test:** on the candidate's boxes, does the name of the annotated object it sits on (within 0.75 m) beat the query?

| Candidates | Sit on another annotated object | Its own name beats the query |
| --- | --- | --- |
| Absents (94) | 43 | **36** |
| Right goals (65) | 0 | — |
| Wrong goals (2) | 1 | 0 |

The absents that get accepted are the other 7: OWLv2 prefers the absent name over the object's real name on the same box.

| Absent (accept score) | Sits on | Real name minus query (logit) |
| --- | --- | --- |
| umbrella, mid_gate (0.247) | softbox light | −1.50 |
| cat, mid_gate (0.073) | office chair | −1.92 |
| ceiling fan, backroom (0.072) | hose reel | −1.10 |
| hot dog, mid_gate (0.044) | box of Cheerios | −1.37 |
| baseball bat ×2, hair dryer (0.071–0.088) | no annotated object within 0.75 m | — |

**M1:** contrast against the scene inventory. This is an upper bound, since the inventory comes from the annotations.
The threshold is re-fitted for each rule so that at most 2 % of the 139 dev absents get through.

| Contrast | Right goals (of 67) | Wrong accepted | AUROC |
| --- | --- | --- | --- |
| **COCO-80 (current)** | **60** | 1 | 0.985 |
| Inventory, synonyms dropped by text similarity (deployable form) | 58 | 1 | 0.983 |
| min(COCO-80, inventory, text) | 56 | 1 | 0.982 |
| Inventory, the query's own object dropped (oracle) | 61 | 1 | 0.988 |
| min(COCO-80, inventory, oracle) | 59 | 1 | 0.986 |

- **H1 is refuted for the false accepts.** Where the real name is available, the contrast term already does its job: on
  36 of the 43 absents sitting on an annotated object, the real name beats the query. The ones accepted are cases where
  OWLv2 itself prefers the absent name (umbrella over softbox light, cat over office chair). That's a detector confusion,
  not a missing label. Even a perfect inventory gains one right goal, which is noise.
- The deployable form is worse than COCO-80. Synonyms of the same object that aren't close in text ("cereal box" vs "box
  of Cheerios", "log stump" vs "tree trunk") beat the query on 8 of 65 right goals.
- **So M2 (an automatic scene inventory) is dropped.** Rejecting the remaining look-alikes needs a second opinion that
  OWLv2 doesn't share (another model), or H2's per-query calibration.

### 4n. H2 — do some words get high OWLv2 scores everywhere? Yes, but calibrating for it doesn't help (11 Dec 2026, intellisense08, after `8b5e923`)

Each dev query (folded + absent2) was scored by OWLv2 on **every** precomputed box of its scene: 450k boxes (backroom,
mid_gate) and 749k (flightroom). The percentiles of those scores are the query's "background". Script:
`semantics/scripts/h2_prior.py` (CPU, ~10 min); inputs from `margin_diag.py --sets folded absent2`.

**Test, part 1: is there a word-level prior?** Yes.
- The median background of the same absent2 word correlates 0.90–0.97 between the three scenes, so the level is a
  property of the word, not of the scene.
- Among absents, the higher a word's background, the higher its accept score (Spearman +0.40 at the median, +0.63 at
  P99.9). The accepted absents sit well above their own background ("umbrella": candidate logit −0.10, P99.9 −2.85).

**Test, part 2: is the prior what separates absents from right goals?** No.
- The median background of right-goal queries and absent queries is the same (−9.04 vs −9.09). The prior lifts both.
- High percentiles are contaminated: a present object's own boxes are in its tail (right goals P99.9 −2.45 vs absents
  −3.48), so subtracting them penalises present objects.

**M3:** calibrated OWLv2 score. The threshold is re-fitted for each rule so that at most 2 % of the 139 dev absents get through.

| OWLv2 term | Right goals (of 67) | AUROC |
| --- | --- | --- |
| **σ(l), current (replayed)** | **60** | **0.985** |
| σ(l − P), P = P50 … P99.9, any offset | 52–57 | 0.966–0.976 |
| σ(l) · σ(l − P) | 59–60 | 0.978–0.985 |
| σ(l − α (P − median P)), P50 or P90, α = 0.25 | 60 | 0.983 |
| same, α = 0.5–0.75 | 58 | 0.974–0.981 |
| same, P99.9, α = 0.5–0.75 | 57–58 (wrong accepted 0) | 0.971–0.977 |

- **H2 is real but not the cause of false accepts.** The word prior lifts right goals as much as absents. Every
  calibration ties or loses, and the AUROC falls steadily with the strength of the calibration. **Default unchanged.**
- The replay of the current rule gives 2 absents at 0.072 rather than the recorded 3: the box choice differs slightly
  from `verify.py` ("ceiling fan" lands at 0.0712 vs 0.0717). The comparison between rules isn't affected.
- With H1 and H2 both ruled out, the remaining absent false accepts are cases where OWLv2 itself is confused
  (umbrella → softbox, cat → office chair). No rescoring of OWLv2's own outputs separates them. Next: H3 (wrong goals);
  for absents, only a second, different model could tell them apart.

### 4o. H3 — are wrong goals a candidate-choice problem? Partly, and the re-rank weight is already right (11 Dec 2026, intellisense08, after `1cb9d98`)

The default query and goal check were re-run on every dev query (folded + absent2), and on pool2 for diagnosis only.
All candidates were kept: relevancy score, OWLv2 score, contrast, and the box-rule hit of each candidate on its own.
The goal choice argmax (score / top score)^β × OWLv2 was then replayed. Script: `semantics/scripts/h3_rerank.py` (dump
~5 min CPU, replay instant). The threshold is re-fitted so that at most 2 % of the 139 dev absents get through.

| Goal choice | Right goals (of 67) | Accepted right | Wrong accepted | Absents accepted |
| --- | --- | --- | --- | --- |
| Relevancy order only (no re-rank) | 64 | 59 | 1 | 2 |
| β = 0 (OWLv2 only) | 62 | 57 | 4 | 2 |
| **β = 0.25 – 1 (default 0.5)** | **65** | **60** | **1** | **2** |
| β = 2 – 4 | 64 | 59 | 1 | 2 |

- On dev the right instance is in the top 5 for 66 of 67 present queries; the floor lamp is the exception
  (localisation, not choice). Re-ranking already gains one goal over relevancy order (hose reel, chosen from #2).
- **Wrong goals accepted, and where the right instance was:**

| Query | Set | Chosen (OWLv2, relevancy / top) | Right instance (OWLv2, relevancy / top) | Cause |
| --- | --- | --- | --- | --- |
| drone gate, flightroom | dev | #1 (0.203, 1.00) | #5 (0.085, 0.02) | OWLv2 prefers the wrong gate |
| photography light, mid_gate | pool2 | #1 (0.270, 1.00) | #2 (0.154, 0.18) | OWLv2 prefers the wrong object |
| tripod stand, mid_gate | pool2 | #1 (0.178, 1.00) | #2 (0.329, 0.03) | OWLv2 is right; the relevancy weight overrules it |

- **H3 holds for one of the three.** In two cases OWLv2 itself prefers the wrong instance, the same confusion as the
  absents. Only the mid_gate tripod stand (and the rejected laptop) would be rescued by trusting OWLv2 more (β → 0), and
  on dev that costs 3 more wrong goals. **β = 0.5 stays.**
- **Summary of H1–H3:** every remaining false accept on dev is either an OWLv2 confusion (absents, drone gate) or a
  localisation miss (floor lamp: the right instance isn't among the candidates). No rescoring of the current signals
  fixes the confusions, so a scorer with independent errors is the remaining lever (see SEMANTICS.md §27).

### 4p. A third scorer: SigLIP on the goal crops (11 Dec 2026, intellisense08, after `8b048e2`)

H1–H3 left OWLv2 confusions as the main cause of false accepts, so the next idea was a scorer whose errors differ from
both OWLv2's and the CLIP relevancy's. Model: `google/siglip-base-patch16-224` (779 MB, in
`~/Radiance/third_party/hf_cache`). It runs in the `owlv2` env, which gained `sentencepiece` and `protobuf<5`
(`--no-deps`; kitchen is untouched; `setup_owlv2_env.sh` updated). Crops: a square of 1.2 × the projected goal box in the
views the OWLv2 check already uses (`siglip_crops.py`, kitchen). Score: SigLIP's own pairwise probability for "a photo of
a {query}" (`siglip_score.py`, CPU, 822 crops). Evaluation: `siglip_eval.py`. Fixed before looking: candidate SigLIP =
mean of its best two views, combined with the current accept score by product (AND), threshold re-fitted at ≤ 2 % of the
139 dev absents.

**The probe cases.**
- SigLIP rejects all three absents that OWLv2 accepts: cat 0.002, baseball bat 0.010, umbrella 0.031.
- It scores several right goals that OWLv2 rejects higher: softbox 0.38, Cheerios 0.27, upholstered chair 0.17.
- But it has confusions of its own: skis 0.23 and ceiling fan 0.17 (absents), drone gate 0.18 (wrong goal).
- It gives near zero to some right goals: camera tripod 0.000, black storage bin 0.000.

| Rule (threshold at ≤ 2 % dev absents) | Dev right (of 67) | Dev wrong | Dev absents | AUROC | pool2 right (of 55) | pool2 wrong | pool2 absents (of 20) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Current accept score** | **60** | 1 | 2 | **0.990** | 44 | 2 | 2 |
| Current × SigLIP (AND, fixed in advance) | 58 | 1 | 2 | 0.978 | 40 | 1 | 2 |
| SigLIP alone | 48 | 0 | 2 | 0.958 | — | — | — |
| Peak × SigLIP (SigLIP instead of OWLv2) | 48 | 0 | 2 | 0.959 | 34 | 1 | 0 |

**Exploratory (the floor was picked after looking, on dev):** keep the current check at 0.072, and also veto any goal
whose SigLIP score is below a floor.

| SigLIP floor | Dev right | Dev wrong | Dev absents (of 139) | pool2 right | pool2 wrong | pool2 absents (of 20) |
| --- | --- | --- | --- | --- | --- | --- |
| none (current) | 60 | 1 | 3 | 44 | 2 | 2 |
| 0.01 | 59 | 1 | 1 | 41 | 1 | 2 |
| **0.05** | **56** | 1 | **0** | **40** | **0** | **0** |
| 0.1 | 50 | 1 | 0 | 37 | 0 | 0 |

- **At the current operating point (about 2 % absents) SigLIP doesn't help.** The rule fixed in advance loses 2 right
  goals, and the AUROC falls. SigLIP base has more errors of its own than OWLv2, and multiplying mixes in its absents
  (skis, ceiling fan, toothbrush). This is a negative result for the AND rule.
- **At a strict operating point it's the first thing that moves the trade-off.** Errors partly independent of OWLv2's
  pay off when the goal is zero false accepts. With OWLv2 alone, zero dev absents needs a threshold of 0.247, which
  keeps 36/67 right goals. The SigLIP veto at 0.05 gets zero dev absents with 56/67. On pool2 the same veto removes
  both wrong goals and both "toilet" accepts (44 → 40 right goals). The floor was chosen on dev and pool2 has been
  seen, so this needs a new held-out set to confirm.
- The drone gate (wrong instance, SigLIP 0.18) survives the veto: both models think the other gate is a drone gate.
- The SigLIP veto costs right goals on small or partly hidden crops: model airplane, cardboard box, drone, cereal box
  on dev; white sacks/bags, wagon, keyboard on pool2.
- Not tried: SigLIP so400m (3.5 GB, stronger), and higher crop resolution (base runs at 224 px).
- **Decision (Suhan, 11 Dec): keep the current ~2 % operating point, no SigLIP.** The veto is not built in.

### 4q. The floor lamp: crop-scale choice and prompt ensembling (11 Dec 2026, intellisense08, after `3360e6b`)

Dev = folded (67 present) + absent2 (139 absents in all); threshold re-fitted at ≤ 2 % dev absents; pool2 (seen) apart.
Scripts: `semantics/scripts/scale_choice.py` (dump/replay), `prompt_ensemble_dump.py` (+ `h3_rerank.py replay`),
`floor_lamp_owl.py`.

| Rule | Right goals (any) | Accepted right · wrong · absents at fit | At 0.072 | pool2 at fit: right · wrong · absents |
| --- | --- | --- | --- | --- |
| Default (group with the highest peak, floor 0.50) | 65/67 | 60 · 1 · 2 | 60 · 1 · 3 | 43 · 2 · 0 |
| Finest crop group only | 41/67 | 28 · 1 · 2 | 28 · 1 · 1 | 21 · 3 · 0 |
| Middle group only | 65/67 | 57 · 0 · 2 | 60 · 0 · 5 | 42 · 0 · 0 |
| Coarsest group only | 55/67 | 54 · 2 · 2 | 54 · 2 · 1 | 41 · 4 · 0 |
| **Pool all groups, floor 0.50 (fixed in advance)** | 64/67 | **57** · 2 · 2 | 61 · 2 · 7 | 46 · 2 · 0 |
| Pool all groups, floor 0.45 | 64/67 | 59 · 3 · 2 | 61 · 3 · 6 | 45 · 4 · 0 |
| Group with the best accept score, floor 0.50 | 64/67 | 58 · 2 · 2 | 62 · 2 · 7 | 45 · 3 · 0 |
| Group with the best accept score, floor 0.45 | 64/67 | 59 · 1 · 2 | 62 · 3 · 7 | 44 · 5 · 0 |
| CLIP prompt ensembling (5 templates), default otherwise | 54/67 | 47 · 1 · 2 | 47 · 1 · 2 | at 0.072: 41 · 1 · 0 |

- **The floor lamp is a CLIP recognition miss.** Under "floor lamp" the lamp's Gaussians peak at 0.487 in the chosen
  (coarsest) group, where the light stand by the netting wins; in the finest group the lamp is near the scene's top but the
  group's peak (0.467) is under the floor, and only 3–13 cm fragments of it fire. "lamp", "torchiere lamp" and "lamp shade"
  find it.
- **OWLv2 would choose it** given a candidate spanning the pole: "floor lamp" 0.48 on the lamp vs 0.21 on the light stand.
- **Pooling crop-scale groups is negative** (57 vs 60): more candidates give absents more chances, and the softbox becomes a
  wrong goal. pool2 moves up (46 vs 43 at fit), but it is seen and dev decides.
- **Prompt ensembling is negative** (47 vs 60): peaks fall (median 0.640 → 0.566) and 12 queries lose every candidate under
  the 0.50 floor, which was set on bare-word relevancy.

### 4r. The drone gate; OWLv2 boxes that enclose a fragment (11 Dec 2026, intellisense08, after `4e0efac`)

Dev = folded (67 present) + absent2 (139 absents); pool2 (seen) apart. Scripts: `semantics/scripts/drone_gate_words.py`,
`enclose_dump.py` (+ `h3_rerank.py replay`).

| "drone gate" phrasing | CLIP relevancy, best in box: gate / rack | Rank of the gate's candidate | OWLv2 gate fragment / rack | OWLv2 whole gate |
| --- | --- | --- | --- | --- |
| drone gate | 0.598 / 0.683 | 5 of 5 | 0.085 / 0.203 | 0.319 |
| gate | 0.557 / 0.541 | 4 of 5 | 0.037 / 0.107 | 0.112 |
| drone | 0.577 / 0.655 | 2 of 5 | 0.006 / 0.056 | 0.029 |
| racing gate | 0.588 / 0.511 | 3 of 4 | 0.078 / 0.110 | 0.179 |
| PVC gate | 0.608 / 0.530 | 1 of 5 | 0.098 / 0.153 | 0.189 |
| PVC pipe frame | 0.811 / 0.638 | 1 of 5 | 0.317 / 0.143 | 0.234 |
| hurdle | 0.667 / 0.548 | 1 of 5 | 0.144 / 0.117 | 0.341 |

**Enclosing boxes** (an OWLv2 box also matches if it contains ≥ 80 % of the projected box and is ≤ 16 × its area; fixed in
advance):

| Goal check | Dev right · wrong · absents at ≤ 2 % (threshold) | at ≤ 1 % | AUROC | pool2 at the dev 2 % threshold |
| --- | --- | --- | --- | --- |
| Default | 60 · 1 · 2 (0.0732) | 58 · 1 · 1 | 0.965 | 44 · 2 · 2 |
| **Enclosing boxes** | **62** · 1 · 2 (0.0815) | **61** · 1 · 1 | 0.970 | 43 · 3 · 2 |

- Rescued right goals: camera tripod (backroom) 0.023 → 0.306, upholstered chair 0.06 → 0.18, black storage bin
  0.009 → 0.22. Rising absents: ceiling fan 0.072 → 0.082, armchair and surfboard to 0.070. pool2: plastic pail becomes a
  wrong accept (0.116), backroom tripod stand 0.06 → 0.068 (still wrong, rejected).
- The drone gate is unchanged (0.103, wrong): its fragment's relevancy share, (1.3 / 78.8)^0.5, keeps the rack first.
- The floor lamp's goal (the light stand) rises to 0.078, under the re-fitted threshold.

### 4s. Held-out pool3: enclosing boxes vs the default (11 Dec 2026, intellisense08, pool3 frozen at `91a99d3`)

pool3 (all test): 52 new wordings of dev objects (in-sample objects) and 168 absents (56 ImageNet-1k names per scene,
drawn at random with exclusions by rule; `docs/phase5_queries/build_pool3.py`). Scored once per configuration.

| Goal check | Dev right · wrong · absents (of 67 / 139) | pool2 (seen) | **pool3: right · wrong (of 52)** | **pool3 absents (of 168)** |
| --- | --- | --- | --- | --- |
| Default (7 Dec, threshold 0.072) | 60 · 1 · 3 | 44 · 2 · 2 | **42 · 0** | **4 (2.4 %)** |
| Enclosing boxes, threshold 0.0815 | 62 · 1 · 3 | 43 · 3 · 2 | **42 · 0** | **5 (3.0 %)** |

- Not confirmed on held-out data: same right goals, one more false accept ("tent", mid_gate, 0.002 → 0.089). Default kept;
  the clause stays as an option, off (`OwlVerifier(enclose=ENCLOSE)`).
- The default holds its false-accept rate on new names: 2.4 % on pool3 vs 2.2 % on dev. Accepted absents: rugby ball
  (backroom 0.12, mid_gate 0.25, on the beach balls), assault rifle (backroom 0.21), binoculars (flightroom 0.11).
- New wordings: 42/52 accepted right goals, 0 wrong. "white pipe gate" finds the real drone gate (0.098, accepted);
  "floor light" still misses the floor lamp.


### 4t. SAM: why the pyramid matches the region methods, and SAM-grown boxes in the goal check (11 Dec 2026, intellisense08, after `9a9c585`)

Folded dev, floor 0.50, 7 Dec rule (5 Dec recalibration records; `semantics/scripts/sam_vs_pyramid.py`):

| Method | Right goal (of 67) | Choice miss | Candidate miss | Accepted right at 0 of 31 absents | AUROC |
| --- | --- | --- | --- | --- | --- |
| Per-query-scale CLIP pyramid | 65 | 1 | 1 | 60 | 0.993 |
| LangSplat SAM ViT-H levels, our lift | 61 | 2 | 4 | 56 | 0.988 |
| Occam's LGS | 61 | 1 | 5 | 57 | 0.994 |

The pyramid finds small objects that SAM's masks miss: drone, quadcopter, keyboard, paper plate, Cheerios. The SAM methods
give whole-object extents where the pyramid has a fragment, so they accept the camera tripod, upholstered chair and black
bin that the pyramid rejects.

SAM-grown boxes in the goal check (`scripts/sam_grow.py`, `eval_config.py --config samgrow`; cached SAM ViT-H automatic
masks; dev 67 present / 139 absents, threshold re-fitted with `absent_threshold.py --file L-C.samgrow`):

| Goal check | ≤ 1 % absents | **≤ 2 % absents** | at 0.072 | ≤ 5 % |
| --- | --- | --- | --- | --- |
| Default (7 Dec) | 58 · 1 · 1 | **60 · 1 · 2** | 60 · 1 · 3 | 62 · 1 · 6 |
| SAM-grown boxes | 58 · 1 · 1 | **61 · 2 · 2** | 63 · 2 · 6 | 63 · 2 · 6 |

(right · wrong · absents accepted). The tripod, chair and bin are fixed, but absent "armchair" (0.117), "hair dryer"
(0.085) and the wrong flightroom floor-lamp goal (0.135) rise too. At 2 % it gains 1 right and 1 wrong: no gain. Not
adopted, no held-out run. SEMANTICS.md §33 has the cost table.


### 4u. Finer teacher crops, GPU pilot — negative (11 Dec 2026, intellisense08, `semantics/scripts/fine_crops_pilot.py`)

Fraction of 12 training views where the image's best CLIP cell is on the object:

| Object | cached group (5 + 12.5 %) | 2.5 % | 3.5 % | 5 % alone | fine mix |
| --- | --- | --- | --- | --- | --- |
| floor lamp (flightroom / mid_gate) | 0.42 / 0.33 | 0.25 / 0.25 | 0.33 / 0.17 | 0.42 / 0.17 | 0.25 / 0.25 |
| drone gate (flightroom) | 0.00 | 0.08 | 0.08 | 0.00 | 0.08 |
| camera tripod (backroom / mid_gate) | 0.08 / 0.33 | 0.08 / 0.00 | 0.08 / 0.00 | 0.08 / 0.08 | 0.00 / 0.08 |
| keyboard (flightroom) | 0.83 | 0.08 | 0.25 | 0.33 | 0.33 |
| 4 controls | 0.25–0.42 | 0.00–0.17 | 0.00–0.08 | 0.00–0.33 | 0.00–0.08 |

Finer crops lose context. They don't recover thin objects, and they hurt the rest. No full extraction. SEMANTICS.md §34.


### 4v. Crop-scale choice rules — DEV, no gain (11 Dec 2026, intellisense08, `semantics/scripts/scale_rule.py`)

Replayed on the `scale_choice.py` dump; rules fixed in advance. Columns: right goal (of 67), then right · wrong · absents
at the threshold re-fitted to ≤ 1 / 2 / 5 % of the 139 dev absents.

| Rule | Right goal | ≤ 1 % | **≤ 2 %** | ≤ 5 % |
| --- | --- | --- | --- | --- |
| Default: highest raw peak | 65 | 58 · 1 · 1 | **60 · 1 · 2** | 62 · 1 · 6 |
| calib: peak minus the group's median absent2 peak | 62 | 58 · 2 · 1 | 61 · 2 · 2 | 62 · 2 · 6 |
| calib@0.45 | 63 | 58 · 3 · 1 | 60 · 3 · 2 | 62 · 3 · 6 |
| fallback: other groups only when the default's goal is rejected | 64 | 56 · 2 · 1 | 58 · 2 · 2 | 62 · 2 · 6 |

The floor lamp stays wrong (calib@0.45 picks the fine group, but the goal there is a fragment of the wrong instance, now
accepted at 0.115). SEMANTICS.md §35.

### 4w. Architecture experiments: faster query and lift, compact features, goals proposed by the detector (24 Dec 2026, intellisense08, from `5d6ae80`)

Rules fixed first in `docs/SEMANTIC_ARCHITECTURE_REVIEW.md` §4 (`4817dd1`). The default was re-run before anything else and
reproduces its record: folded 65 right goals, 60 accepted, 1 wrong, 0/31 absents; 3/139 dev absents at 0.072. Dev = folded
(67 present) + absent2 (139 absents in all). Columns are right · wrong · absents accepted.

**Accuracy**

| Method (branch) | at 0.072 | ≤ 1 % absents | **≤ 2 % absents** | Verdict |
| --- | --- | --- | --- | --- |
| **Default (7 Dec)** | 60 · 1 · 3 | 58 · 1 · 1 | **60 · 1 · 2** | — |
| CLIP top 5 + clusters of OWLv2 boxes (`sem/detector-proposals`) | 60 · 3 · 6 | 52 · 3 · 1 | **56 · 3 · 2** | refuted |
| OWLv2 boxes alone, no CLIP (`sem/detector-proposals`) | 56 · 11 · 37 | 28 · 2 · 1 | **28 · 2 · 2** | refuted |

- The detector's clusters come from its stored boxes in **every** photo (0.4–0.7 million per scene), back-projected with splat
  depth. On its own the detector puts the goal right on 56 of 67. It finds the flightroom floor lamp, which CLIP misses, but
  loses 10 others.
- As extra candidates the clusters fix none of the 2 wrong goals and lose one right one (purple foam mat). The drone gate stays wrong
  both ways. They also give absent phrases more look-alikes to land on (skateboard 0.135 and 0.104).
- So CLIP's 50–75 min of teachers and lift per scene can't be dropped: its peak relevancy is what separates present from absent.
- Neither variant passed on dev, so the pools were not read.

**Compact CLIP features** (`sem/compact-features`, `scripts/compact_table.py`): the lifted rows projected on their top k principal
directions. The lift is linear, so this equals lifting projected teachers. Parity rule: same goal within 0.1 m **and** same
decision on ≥ 98 % (202) of the 206 dev queries.

| Basis | k | Table (backroom) | at 0.072 | Same goal | Same decision |
| --- | --- | --- | --- | --- | --- |
| Full rows | 512 | 1,560 MB | 60 · 1 · 3 | 206 | 206 |
| PCA | 64 / 128 / 256 | 195 / 390 / 780 MB | 53 · 2 · 3 / 58 · 2 · 1 / 61 · 1 · 3 | 119 / 153 / 186 | 192 / 201 / 203 |
| PCA weighted by text spread | 64 / 128 / 192 | 195 / 390 / 585 MB | 56 · 3 · 2 / 59 · 1 · 1 / 60 · 1 · 3 | 128 / 158 / 184 | 197 / 203 / **206** |

- **Every setting fails the rule; not adopted.** 128 directions keep 99.5 % of the energy, yet the 0.5 % that is dropped still
  decides between phrases. The weighted basis (a second try, planned after plain PCA failed) uses ImageNet class names, not dev queries.
- At k = 192 the changed goals are almost all rejected both times: only 3 accepted goals move by more than 0.1 m, and no decision changes. That is
  2.7 × less table and 2.7 × fewer lift channels, but it is a reading made after the rule failed, so it needs its own test before use.

**Speed, same answers**

| Change (branch) | Before | After | Check |
| --- | --- | --- | --- |
| Warm query, relevancy + clusters (`sem/fast-query`) | 2.80 / 2.04 / 1.45 s | **0.46 / 0.39 / 0.31 s** | 501 of 501 queries (dev, pool2, pool3): same goal (≤ 1 mm), decision and accept score |
| Lift on backroom (`sem/gpu-lift`) | 1,064 s | **383 s** (peak 5.2 GB) | against the stored lift: 0.01 % of the float16 values differ, by rounding; cosine > 0.999999 for every seen Gaussian |

(backroom / flightroom / mid_gate, CPU, median of 7 phrases; the goal check adds 0.05–0.1 s.)

### 4x. OWLv2-large in the goal check — no gain (24 Dec 2026, intellisense08, branch `sem/owlv2-large`)

`google/owlv2-large-patch14-ensemble` instead of base, everything else unchanged; settings fixed before extraction
(`SEMANTIC_ARCHITECTURE_REVIEW.md`, last section). Synonym cosine 0.738, matched to base's 0.8 on neutral word pairs. Extraction: 1.45 s
per photo (base ~0.5 s), 7 GB of VRAM, 2.5 GB of features (deleted with the weights on 24 Dec, Suhan; re-extract to re-run). The manual score equals the model's own logits.

Right · wrong · absents accepted:

| Detector | Dev right goals (67) | ≤ 0 % absents | ≤ 1 % | **≤ 2 % (threshold)** | ≤ 5 % | AUROC dev | Seen pools at that threshold (107 / 188) | AUROC pools |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **OWLv2-base (default)** | 65 | 36 · 0 · 0 | 58 · 1 · 1 | **60 · 1 · 2** (0.0733; default 0.072) | 62 · 1 · 6 | 0.990 | **86 · 2 · 6** (at 0.072) | 0.989 |
| OWLv2-large | 65 | 42 · 0 · 0 | 50 · 0 · 1 | **59 · 1 · 2** (0.1115) | 62 · 1 · 6 | 0.987 | **82 · 1 · 3** | 0.993 |

- **Not adopted:** it needed ≥ 62 on dev and ≥ 86 on the pools. With 0.8 as the synonym cosine the ≤ 2 % result is the same (59 · 1 · 2).
- It picks the same number of right goals (65 on dev, 92 on the pools). On the pools it gives up 4 right goals for 1 wrong and 3 absents
  fewer: a stricter operating point, not better separation.
- **A bigger detector of the same family keeps the confusions that matter:** "umbrella" on the softbox (0.21) and "cat" on the
  toy penguin (0.11, was 0.07) are still the top dev absents. It fixes baseball bat, toilet and ceiling fan, and adds surfboard (0.15) and
  cradle (0.11). Box of Cheerios is now accepted; white bucket and black bag are not.

### 4y. VLM yes/no judge on the chosen goal — holds up, narrowly (24 Dec 2026, intellisense08, branch `sem/vlm-judge`)

Qwen3-VL-2B-Instruct, zero-shot, is asked whether the phrase describes the object in the red box, on a crop of each view the goal check uses;
accept score × mean P(yes) of the best two views. Candidates and re-ranking are the default's. Prompt, crop and rule were committed before any score
(`d28d58b`, `SEMANTIC_ARCHITECTURE_REVIEW.md`). fp16 on the GPU equals fp32 on the CPU to 0.005; every answer is yes or no.

Right · wrong · absents accepted (dev 67 present / 139 absent; seen pools 107 / 188):

| Acceptance score | ≤ 0 % absents | ≤ 1 % | **≤ 2 % (threshold)** | ≤ 5 % | AUROC dev | Pools at that threshold | AUROC pools |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Default goal check** | 36 · 0 · 0 | 58 · 1 · 1 | **60 · 1 · 2** (0.0732; default 0.072) | 62 · 1 · 6 | 0.990 | **86 · 2 · 6** (at 0.072) | 0.989 |
| **Default × VLM (primary)** | 36 · 0 · 0 | 61 · 1 · 1 | **62 · 1 · 2** (0.0373) | 63 · 1 · 6 | 0.994 | **88 · 3 · 5** | 0.998 |
| VLM alone | 53 · 0 · 0 | 55 · 0 · 1 | 56 · 0 · 2 | 63 · 0 · 6 | 0.992 | 73 · 0 · 1 | |
| Peak × VLM (VLM for OWLv2) | 47 · 0 · 0 | 54 · 0 · 1 | 57 · 0 · 2 | 64 · 1 · 6 | 0.992 | 77 · 3 · 1 | |
| Default × VLM, plain crop without the red box | 36 · 0 · 0 | 61 · 1 · 1 | 62 · 1 · 2 | 62 · 1 · 6 | 0.991 | 89 · 4 · 5 | |

- **Passes the rule at its edge:** 62 right (needed 62) and 8 false accepts on the pools (allowed 8). The dev gain is 3 gained, 1 lost. In a paired
  bootstrap that refits the ≤ 2 % threshold, the judge is no better in 30 % of the dev resamples and 4 % of dev + pools (95 % interval 0 to +51 right,
  wide because the default's own fit is unstable). Dev and the pools are all seen sets.
- **Its errors do differ from OWLv2's:** it rejects baseball bat, toilet (backroom), assault rifle, binoculars and the wrong tripod stand, and
  recovers upholstered chair, softbox light and box of Cheerios. It loses the water jug.
- **It shares the worst one:** "umbrella" on the softbox gets P(yes) 0.98. It also says yes to "cat" on the toy penguin (0.70) and newly
  accepts "sofa" twice and a wrong tripod stand and pail on the pools. So 0 % absents doesn't move (36).
- **It can't replace OWLv2:** alone it gives fewer right goals at ≤ 2 % (56).
- **Cost:** 4.0 GB of weights; 0.09 s per view on the GPU (4 GB of VRAM), 3.8 s on the CPU, so ~15 s per query there. Since P(yes) ≤ 1, only queries
  whose accept score already reaches 0.0373 need it: 75 of 206 on dev, but nearly every query for a present object.
- **Default unchanged.** Next step if Suhan wants it: a new frozen held-out set, default vs default × VLM at 0.0373, one read.

### 4z. Held-out test pool4: the VLM judge is confirmed (24 Dec 2026, intellisense08)

pool4 was frozen in `f1a4877` before any run on it, with its decision rule (`docs/phase5_queries/build_pool4.py`): 31 queries on 15 new objects
(14 in `src_open_fixed`, SEMANTICS.md §38, and the backroom floor marker), 61 new wordings of known objects, and 41 ImageNet absents in each of 4
scenes. Thresholds unchanged: default 0.072, default × judge 0.0373. Scored once. Right · wrong · absents accepted:

| pool4 | Present / absent | Right goal chosen | Default | Default × VLM judge |
| --- | --- | --- | --- | --- |
| **All** | 92 / 164 | 78 | 69 · 3 · 16 | **72 · 2 · 7** |
| New objects | 31 | 26 | 21 · 1 | 23 · 1 |
| New wordings | 61 | 52 | 48 · 2 | 49 · 1 |
| backroom | 21 / 41 | 19 | 15 · 0 · 5 | 17 · 0 · 2 |
| flightroom | 19 / 41 | 14 | 13 · 1 · 5 | 13 · 0 · 3 |
| mid_gate | 23 / 41 | 21 | 20 · 1 · 5 | 20 · 1 · 2 |
| src_open_fixed | 29 / 41 | 24 | 21 · 1 · 1 | 22 · 1 · 0 |
| AUROC, right goals vs absents | | | 0.961 | 0.989 |

- **Confirmed by the frozen rule:** more right goals, fewer false ones; better on 14 queries, worse on 1 (one-sided sign test p = 0.0005). Checks made
  after scoring: the absent names repeat across scenes, but counting each phrase once still gives 10 better, 0 worse (p = 0.001); and a stricter
  threshold doesn't replace the judge: the default needs 0.149 to get to 9 false accepts and then keeps only 55 right goals (judge: 72).
- **The default's 2 % false-accept rate doesn't hold here:** 16 of 164 absents (9.8 %; judge 7, 4.3 %). This sample has more look-alikes of the rooms' carts,
  ladders and tripods: shopping cart, lawn mower, tricycle, stretcher, crutch, rifle.
- **What the judge misses:** "shopping cart" on the garden cart (0.96 in mid_gate), croquet ball on the beach ball, stretcher and rifle in flightroom.
- **Remaining misses are mostly localisation** (14 of 92): whiteboard on a white wall, black partition, paper plate, drone gate. The judge can't fix those: it
  only sees the goal already chosen.
- All sets together (266 present / 491 absent, dev and seen sets included): default 215 · 6 · 25, judge 222 · 6 · 15.
- **pool4 is now seen.** Script: `semantics/scripts/vlm_decide.py` on `sem/vlm-judge`. **Adopted as the default on 24 Dec (Suhan)**; the integrated code gives the same 256 decisions (SEMANTICS.md §39).

## 5. Other sweeps

| Sweep | Method | Result |
| --- | --- | --- |
| Lift render width 480 / 720 / 960 px (6 Oct, original frozen set) | Averaged CLIP pyramid, blend-weight lift | Same hits at every width (8/13, 10/16); errors move ≤ 0.02 m; 480 px halves lift time (backroom 1.5 vs 3.0 min) and VRAM (3.4 vs 7.4 GB). Teacher grids are only ~71 cells wide. |
| Relative-threshold factor 0 / 0.25 / 0.5 / 0.75 (6 Oct, original set) | same | No change in hits; higher = fewer ambiguous results, slightly larger error |
| Cluster voxel 0.05 / 0.1 / 0.2 / 0.3 m (6 Oct, original set) | same | No material change (±1 query) |
| Uncovered pixels: skip vs pyramid fill (16 Oct) | LangSplat SAM ViT-H levels, our lift | One query apart (24 vs 23: camera tripod) |
| Per-query level/scale choice vs none | Occam / LangSplat / SAM ViT-B / pyramid | +2 for Occam's lift, 0/−1 for ours, 0 for SAM ViT-B area levels — noise on 29 queries |

## 6. Dev set (5 backroom queries, used only to fix settings)

| Method | Hits /5 |
| --- | --- |
| Averaged / per-query-scale CLIP pyramid, blend-weight lift | 5 / 5 |
| LUDVIG's lift (authors' code) on either pyramid | 5 / 5 |
| Occam's centre-pixel lift on either pyramid | 4 / 5 |
| Occam's LGS pipeline on LangSplat features | 5 / 5 |
| LangSplat SAM ViT-H levels, our lift | 5 / 5 |
| LUDVIG pipeline (any query mode) | 4 / 5 (garden cart: no candidate) |

## What the data says

1. **Region-level CLIP teachers win.** CLIP on SAM ViT-H masks at three granularities (LangSplat's features) gives the best
   results with either lift: 25/29 with Occam's, 24/29 with ours, with one absent object firing and AUROC 0.92 / 1.00.
2. **The lift barely matters.** Ours, LUDVIG's and Occam's lifts agree to ±1–2 queries on the same teachers; Occam's is
   6–18× faster.
3. **Averaging crop scales hurts small and occluded objects.** Keeping scales separate (per-query-scale pyramid) recovered
   two occluded chairs and the water jug, but its lead at the default floor is partly a floor effect.
4. **A bigger CLIP or a smaller SAM didn't help.** ViT-L/14 is 6–7× slower and not better; SAM ViT-B regions trail SAM ViT-H
   by 3–4 queries.
5. **FMGS and DINO fusion add nothing here.** No FMGS configuration beats the lift; DINO only trims false positives.
6. **Cost is the trade-off.** The best teachers take ~5 GPU-hours per scene to extract on the 2080, against 31–53 min for
   the CLIP pyramids.
