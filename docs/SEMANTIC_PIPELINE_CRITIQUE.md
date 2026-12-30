# Semantic pipeline: critical review against its source papers (30 Dec 2026, intellisense08, at `d0a93fc`)

This review covers the code, all recorded results and ten papers. New checks ran on the default query; no default was changed.
**Self-check and fixes, later the same day: see the last section but one; rows 1, 2, 3 and 5 are changed there.**
"Measured" means run for this review, "recorded" means already in `SEMANTIC_EXPERIMENTS.md`, and "untested" is an argument only.

## Main weaknesses, ranked

| # | Weakness | Evidence | Status |
| --- | --- | --- | --- |
| 1 | **Attributes, exclusions and relations are not understood.** | 36 phrases with a swapped colour or material: 16 accepted. On the photo crops, 3 of those really match something in the room; 11 of the other 33 are clearly wrong ("red recycling bin" on the blue one, "blue cup" on a red cup, "metal stump" on a log). "Anything but the microwave" goes to the microwave, and "the object left of the red tool chest" to the chest. | Measured |
| 2 | **The goal may be right but not flyable.** `approach_point` tries one direction and one distance. | 220 right, accepted goals (judge off): 52 (24 %) have less than the 0.15 m clearance, and in 27 (12 %) the drone's sphere overlaps the scenery. Counted once per place: 20 and 11 of 81. A line-of-sight proxy is blocked for 44 of 220. The hit metric never looks at the approach point. | Measured |
| 3 | **The instruction parser drops meaning.** | "the chair next to the red tool chest" becomes two goals. "whiteboard, not the red cart" adds the goal "not the red cart". "stop sign" becomes "sign". "whiteboard but avoid the red cart" is sent whole to CLIP. | Measured |
| 4 | **Language does not reach the policy.** A phrase becomes a point, and each course then needs its own student (hours of GPU). | SOUS VIDE's SV-Net has an objective input, with mixed success for several trajectories. SINGER, from the same lab, feeds language-similarity images to one policy and flies to unseen goals in unseen scenes. Our docs don't mention SINGER. | Papers |
| 5 | **The goal check fails open.** | No judge: falls back to the 0.072 check, which accepted 16 of 164 absents on pool4 instead of 7. No OWLv2 features: every candidate is accepted. A cold judge load with the CPU busy took 98 s against a 60 s timeout, so the whole first attribute run here used the fallback (discarded and re-run). The CLI and Galley show a warning, but Fly to flies on. | Measured |
| 6 | **The evidence is thinner than the query counts suggest.** | The 220 accepted goals are about 81 places. pool4 has 31 queries on 15 new objects: 23 right (74 %, 95 % interval 57–86 %, wider if synonyms are counted once). All scenes are indoor labs. The annotations were made by Claude, and the 1 Dec ground-truth fixes followed up misses. | Measured + recorded |
| 7 | **Crop scale is a fraction of the image, not a physical size.** LERF supervises and queries at a size in metres. | An object's far views are typically 2.9 × as distant as its near ones (90th / 10th percentile; 4.2 × for the worst tenth), so one scale group averages crops covering very different real sizes. | Departure measured, effect **untested** |
| 8 | **The detector and judge can only veto or re-order CLIP's top five.** | Most remaining pool4 misses are localisation (14 of 92). The judge sees only the chosen goal. | Recorded |

## Notes

- **1:** the absent sets contain only object names, so the 2–4 % false-accept rates say nothing about wrong attributes. LERF names both limits: "not red" behaves like
  "red", and spatial relations are not captured. The 36 phrases were hand-picked for this review: a probe, not a rate.
- **2:** the sparse-point clearance is not the problem. At these points it agrees with the dense splat: no goal that passed on sparse points overlapped the
  splat. Fly to does block a course that touches the scenery, but it never tries another approach point.
- **7:** this may explain part of the thin-object and scale-choice misses, which every query-side fix failed to move. It needs a re-lift to know.
- The score multiplies three uncalibrated numbers, so 0.0373 is not a probability, and one threshold serves every kind of phrase.
- DINOv2 is extracted and lifted for every scene but the default query never reads it.

## Suspected, checked and not a problem

| Suspicion | Result (right · wrong · absents accepted, all 271 present / 491 absent, judge off) |
| --- | --- |
| No visibility filter (LERF drops points seen by fewer than 5 views; 26–34 % of our Gaussians are) | 223 · 6 · 26 with it, 220 · 6 · 25 without: no real change |
| Acceptance uses the scene-wide peak even when OWLv2 picks another candidate | 220 · 5 · 24 with the candidate's own peak: no real change |
| Teachers and goal check ignore lens distortion | at most 10 px on flightroom (one CLIP cell is 18 px) and 25 px on src_open_fixed (27 px); medians under 3 px |
| Goal check projects with raw, not refined, poses | about 2–5 px at 2.5 m on backroom and flightroom, 15 px on src_open_fixed (upper bounds) |
| The lift itself | recorded: three implementations agree to 1–2 queries |

## Self-check and fixes (30 Dec 2026, intellisense08, commits `c22eb24`, `afb1552` and the one after)

**What the self-check changed in the findings above**

| Finding | Self-check |
| --- | --- |
| 2, approach point | **Holds.** The doubt was that the nearby points belong to the goal object itself: true for 2 of 51 tight goals. Of 215 right goals (without the 5 gate queries), 64 are tight or blocked and 62 of those have a usable point nearby. The line-of-sight test agrees with rendered depth on 88 % of blocked and 94 % of free views. |
| 2 and 6, "81 places" | **Wrong count.** That came from rounded predictions. By annotated position it is 61 objects: 16 tight, 8 overlapping. |
| 5, judge load | **Holds, and not because the CPU was busy.** On an idle machine a load from a cold disk takes 83 s, a warm one 5 s: the first query after a reboot always lost the judge. |
| 1, attributes | **Softer.** Both garden carts have a yellow latch, so 9 to 11 of 33 are clearly wrong. The phrases were hand-picked; how often people name a wrong colour is unknown. |
| 7, crop scale | Still untested. |

**Fixes, from the least changed code to the most**

| # | Change | Result | Default |
| --- | --- | --- | --- |
| 1 | Judge load timeout 60 → 180 s (Galley's per-query limit 180 → 300 s) | a cold load fits | on |
| 2 | Fly to stops (state `failed`) when the judge or the OWLv2 features are missing; `--allow-unjudged` goes on | tested with a stand-in query | on |
| 3 | Fly to refuses exclusions, relations, "the second ...", "the largest ..." and distances, with the reason; "stop sign" and "next to" are no longer split | 0 of 762 annotated phrases refused | on |
| 4 | `query.find_approach`: a tight or blocked approach point moves to the nearest place with clearance and a view of the object | gap under 0.15 m: 53 → 0 of 215; overlapping: 26 → 0; object mostly hidden in rendered depth: 36 → 3. 65 goals moved (median 0.79 m), 150 did not. Median 5 ms, worst 1.1 s | on |
| 5 | `--judge-colour`: the judge is also asked "What color is the <noun>?" on unmarked close crops; under 0.2 rejects | see below | **on in Fly to only** (Suhan, 30 Dec) |

Folded dev decisions without the judge are unchanged by 1 to 4: 65 of 67 right, 60 accepted, 1 wrong, 0 of 31 absents.

**Colour check.** The wording and the 0.2 were chosen on the 11 dev phrases that name a colour, then run once on the 50 such phrases of pools 2 to 4 (seen pools, but these swaps
were new). It applies to 48 of them. Swapped colours at 0.2 or more: 71 of 144 with the yes/no question, 2 with the colour question. **Cost: 3 of 48 right phrases rejected** ("orange robot" and
"orange machine on wheels", which the model calls yellow, and "black plastic storage box"). On the probe above it rejects 9 of the 11 clearly wrong phrases and keeps all
9 right ones; "red storage bin" and "metal stump" still pass. It trades right goals for wrong ones, so it is on only in Fly to (Suhan, 30 Dec), where a wrong goal costs
hours of training and a wrong rejection only a rewording; `--no-judge-colour` skips it. The CLI query and Galley's splat editor keep it off.

**Not verified:** no student was trained or flown to a moved approach point.

## What is left, from the least changed code to the most

1. **Relations and exclusions** resolved with the 3D boxes ("the chair next to the tool chest"), with a frozen test set. Refused until then.
2. **Metric crop scales:** choose each crop's size from splat depth, re-lift one scene, compare on dev. Hours of GPU.
3. **A goal-conditioned student**, and positioning against SINGER in the report.

## Papers read

Text extracted from the arXiv PDFs; the relevant sections were read, not every page: LERF (2303.09553), FMGS (2401.01970), LangSplat (2312.16084), Occam's LGS (2412.01807),
LUDVIG (2410.14462), OWLv2 (2306.09683), SOUS VIDE (2412.16346), Dr. Splat (2502.16652), OpenGaussian (2406.02058), SINGER (2509.18610).

Reproduce: `semantics/scripts/critique_geometry.py`, `critique_geometry_report.py`, `critique_attributes.py`, `critique_approach_before.py`,
`critique_approach_after.py`, `critique_colour_crops.py`, `critique_colour_ask.py`.
