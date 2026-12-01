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
