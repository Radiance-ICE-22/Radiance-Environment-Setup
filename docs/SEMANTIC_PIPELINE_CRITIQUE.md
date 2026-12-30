# Semantic pipeline: critical review against its source papers (30 Dec 2026, intellisense08, at `d0a93fc`)

This review covers the code, all recorded results and ten papers. New checks ran on the default query; no default was changed.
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

## What to do next

1. **Approach search:** sample directions, distances and heights around the goal; keep points with clearance and line of sight. CPU only.
2. **Fail closed in Fly to** when the judge or OWLv2 features are missing, and raise `LOAD_TIMEOUT`.
3. **An attribute and relation test set** (wrong colour, exclusion, "left of", "next to"), frozen before tuning; score the approach point as well.
4. **Structured parsing:** target, attributes, relation, exclusions; relations resolved with the 3D boxes. This reopens the rule-based decision (18 Dec, Suhan).
5. **Metric crop scales:** choose each crop's size from splat depth, re-lift one scene, compare on dev.
6. **Position against SINGER** in the report, and decide on a goal-conditioned student.

## Papers read

Text extracted from the arXiv PDFs; the relevant sections were read, not every page: LERF (2303.09553), FMGS (2401.01970), LangSplat (2312.16084), Occam's LGS (2412.01807),
LUDVIG (2410.14462), OWLv2 (2306.09683), SOUS VIDE (2412.16346), Dr. Splat (2502.16652), OpenGaussian (2406.02058), SINGER (2509.18610).

Reproduce: `semantics/scripts/critique_geometry.py`, `critique_geometry_report.py`, `critique_attributes.py`.
